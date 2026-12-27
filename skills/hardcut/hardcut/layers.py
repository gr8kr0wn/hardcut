"""Layers: pictures, video, text, shapes and adjustments stacked over the cut, each with keyframes, a mask and a blend mode."""
import collections
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from . import colour as tint
from . import looks, vision
from .fx import clamp, vignette
from .grade import Grade
from .keys import Track
from .media import HardcutError, probe, read_layer
from .overlays import KEYS as OVERLAY_KEYS
from .overlays import Overlay
from .text import Text, colour

GRADE = ("wheels", "curve", "lut", "glow", "displace")
STILLS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
# name: low, high, rest value
MOTION = {"x": (-3, 4, .5), "y": (-3, 4, .5), "scale": (0, 20, 1), "rotate": (-7200, 7200, 0), "tilt": (-89, 89, 0),
          "turn": (-7200, 7200, 0), "opacity": (0, 1, 1), "blur": (0, .5, 0)}
TUNE = {"exposure": (-6, 6, 0), "contrast": (0, 4, 1), "saturation": (0, 4, 1), "temperature": (-1, 1, 0),
        "tint": (-1, 1, 0), "vignette": (0, 1, 0)}
MASK = {"x": (-3, 4, .5), "y": (-3, 4, .5), "w": (0, 6, 1), "h": (0, 6, 1), "radius": (0, 1, 0), "rotate": (-7200, 7200, 0),
        "feather": (0, 1, 0), "progress": (0, 1, 1), "angle": (-360, 360, 0), "opacity": (0, 1, 1)}
COMMON = {"start", "end", "dur", "blend", "mask", "matte", "shadow", "glow", "look", "graded", "anchor", "motion_blur", "name",
          "behind", "only", "follow", "outline", "trail", "colors", "wheels", "curve", "lut", "displace",
          *MOTION, *TUNE}
BLENDS = {
    "normal": None,
    "add": lambda b, s: b + s,
    "screen": lambda b, s: 1 - (1 - b) * (1 - s),
    "lighten": np.maximum,
    "multiply": lambda b, s: b * s,
    "darken": np.minimum,
    "overlay": lambda b, s: np.where(b < .5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s)),
    "soft-light": lambda b, s: b + (2 * s - 1) * np.where(s < .5, b - b * b, np.sqrt(b) - b),
    "hard-light": lambda b, s: np.where(s < .5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s)),
    "difference": lambda b, s: np.abs(b - s),
}


def tracks(d, table, name, **kw):
    return {k: Track(d[k], f"{name} {k}", lo, hi, **kw) for k, (lo, hi, _) in table.items() if k in d}


def tune(img, v):
    """Colour on a uint8 RGB frame. v: the TUNE settings that are in use."""
    if v.get("exposure") or v.get("contrast", 1) != 1 or v.get("temperature") or v.get("tint"):
        x = np.arange(256, dtype=np.float32) / 255
        temp, tint = v.get("temperature", 0) * .22, v.get("tint", 0) * .15
        lut = []
        for g in (1 + temp + tint / 2, 1 - tint, 1 - temp + tint / 2):              # tint: + magenta, - green
            y = np.power(np.power(x, 2.2) * 2 ** v.get("exposure", 0) * g, 1 / 2.2)     # light adds up in linear
            y = np.where(y > .8, .8 + .2 * np.tanh((y - .8) / .2), y) if v.get("exposure", 0) > 0 else y
            lut.append((y - .42) * v.get("contrast", 1) + .42)
        img = cv2.LUT(img, np.clip(np.stack(lut, -1)[None] * 255 + .5, 0, 255).astype(np.uint8))
    s = v.get("saturation", 1)
    if s != 1:
        w = np.float32([[.2126, .7152, .0722]] * 3)
        img = cv2.transform(img, w * (1 - s) + np.eye(3, dtype=np.float32) * s)
    if v.get("vignette"):
        img = vignette(img, v["vignette"])
    return img


def shape_map(kind, w, h, v, unit):
    """Float mask of w x h pixels. Places are shares of the box, lengths shares of `unit`."""
    y, x = np.ogrid[0:h, 0:w]
    x, y = (x + .5).astype(np.float32), (y + .5).astype(np.float32)
    soft = max(1.0, v["feather"] * unit)
    if kind == "wipe":
        a = math.radians(v["angle"])
        c, s = math.cos(a), math.sin(a)
        half = (abs(c) * w + abs(s) * h) / 2
        d = (x - w / 2) * c + (y - h / 2) * s
        edge = -half - soft / 2 + (2 * half + soft) * v["progress"]
        return np.clip((edge - d) / soft + .5, 0, 1).astype(np.float32)
    a = math.radians(v["rotate"])
    c, s = math.cos(a), math.sin(a)
    dx, dy = x - v["x"] * w, y - v["y"] * h
    px, py = np.abs(dx * c + dy * s), np.abs(dy * c - dx * s)
    hw, hh = v["w"] * w / 2, v["h"] * h / 2
    if min(hw, hh) < .25:
        return np.zeros((h, w), np.float32)
    if kind == "ellipse":
        k = np.hypot(px / hw, py / hh)
        g = np.hypot(px / hw ** 2, py / hh ** 2)
        d = np.where(g > 1e-9, k * (k - 1) / np.maximum(g, 1e-9), -min(hw, hh))
    else:
        r = min(v["radius"] * unit, hw, hh)
        qx, qy = px - hw + r, py - hh + r
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    m = np.clip(.5 - d / soft, 0, 1)
    return (m * m * (3 - 2 * m) if soft > 2 else m).astype(np.float32)


def subject(v, name):
    """'person', true or {"model": "any", "pick": [0.3, 0.5]} -> (model, pick). {"depth": 0.6} -> ("depth", 0.6)"""
    if isinstance(v, dict) and "depth" in v:
        d = v["depth"]
        spot = isinstance(d, list) and len(d) == 2 and all(isinstance(q, (int, float)) and 0 <= q <= 1 for q in d)
        if set(v) != {"depth"} or not (spot or isinstance(d, (int, float)) and 0 <= d <= 1):
            raise HardcutError(f"{name}: depth is a distance from 0 (far) to 1 (near), or a place in the picture such as [0.4, 0.6].")
        return "depth", tuple(d) if spot else float(d)
    v = {"model": "person" if v is True else v} if not isinstance(v, dict) else dict(v)
    pick = v.pop("pick", None)
    model = v.pop("model", "person")
    if v or model not in vision.MODELS or (pick is not None and not (isinstance(pick, list) and len(pick) == 2)):
        raise HardcutError(f"{name}: say which cutout to use, {', '.join(vision.MODELS)}, or {{\"model\": \"person\", \"pick\": [x, y]}}.")
    return model, tuple(pick) if pick else None


class Follow:
    """Something in the picture that a layer or mask holds on to."""

    def __init__(self, v, name, layer):
        v = {"on": v} if not isinstance(v, dict) else dict(v)
        self.on, self.name, self.layer = v.pop("on", "face"), name, layer
        self.face = self.on == "face"
        if not self.face and not (isinstance(self.on, list) and len(self.on) == 2 and all(isinstance(q, (int, float)) for q in self.on)):
            raise HardcutError(f"{name}: follow \"face\", or a place in the picture such as [0.7, 0.3].")
        self.scale, self.rotate = v.pop("scale", True), v.pop("rotate", False)
        self.steady, self.box = float(v.pop("steady", .08)), float(v.pop("box", .14))
        self.pick, self.at = v.pop("pick", None), v.pop("at", 0)
        if v:
            raise HardcutError(f"{name}: follow has no setting {', '.join(sorted(v))}.")
        self.memo = None

    def track(self):
        if self.memo is None:
            ly = self.layer
            fr = ly.ed.small()[ly.first:ly.first + ly.n]
            if self.face:
                self.memo = vision.follow_face(fr, float(ly.ed.fps), self.pick, self.steady)
                if self.memo is None:
                    raise HardcutError(f"{self.name}: no face found while the layer is up. Follow a place instead, such as [0.5, 0.4].")
            else:
                at = int(round(ly.ed.when(self.at, self.name) * float(ly.ed.fps))) - (ly.first if isinstance(self.at, str) else 0)
                if not 0 <= at < ly.n:
                    raise HardcutError(f"{self.name}: follow's at is outside the layer.")
                self.memo = vision.follow_point(fr, at, self.on, self.box)
        return self.memo

    def __call__(self, k):
        """Frame k, may be fractional: x and y in pixels, one unit in pixels (across, down), size against the start, roll. None if gone."""
        m = self.track()
        i = int(k)
        if self.face and not m["found"][i]:
            return None
        j = min(i + 1, len(m["x"]) - 1)
        if not m["found"][j] or abs(m["x"][j] - m["x"][i]) > .2:                      # it goes, or the shot changes
            j = i
        u = k - i
        v = {q: float(m[q][i] * (1 - u) + m[q][j] * u) for q in ("x", "y", "size", "roll")}
        W, H = self.layer.ed.size
        if self.face:
            first = float(m["size"][np.argmax(m["found"])])
            return v["x"] * W, v["y"] * H, v["size"] * H, v["size"] * H, v["size"] / first, v["roll"]
        return v["x"] * W, v["y"] * H, W * v["size"], H * v["size"], v["size"], v["roll"]


class Mask:
    def __init__(self, d, name, kw, layer):
        d = {"shape": d} if isinstance(d, str) else dict(d)
        self.follow = Follow(d.pop("follow"), f"{name} mask", layer) if d.get("follow") else None
        self.kind, self.invert, self.space = d.pop("shape", "rect"), d.pop("invert", False), d.pop("space", "layer")
        if self.kind not in ("rect", "ellipse", "wipe") or self.space not in ("layer", "frame"):
            raise HardcutError(f"{name} mask: shape is rect, ellipse or wipe, and space is layer or frame.")
        if set(d) - set(MASK):
            raise HardcutError(f"{name} mask has no setting {', '.join(sorted(set(d) - set(MASK)))}. Known: {', '.join(MASK)}")
        self.t = tracks(d, MASK, f"{name} mask", **kw)
        self.rest = {k: r for k, (_, _, r) in MASK.items()}
        if self.follow:
            self.space = "frame"
            self.rest.update(x=0, y=0, w=1.05 if self.follow.face else .2, h=1.35 if self.follow.face else .2)
        self.memo = (None, None)

    def map(self, w, h, t, unit, k=0):
        v = {q: self.t[q](t) if q in self.t else rest for q, rest in self.rest.items()}
        if self.follow:
            f = self.follow(k)
            if f is None:
                return np.zeros((h, w), np.float32) if not self.invert else np.ones((h, w), np.float32)
            v.update(x=(f[0] + v["x"] * f[2]) / w, y=(f[1] + v["y"] * f[3]) / h, w=v["w"] * f[2] / w, h=v["h"] * f[3] / h,
                     rotate=v["rotate"] + (f[5] if self.follow.rotate else 0))
        key = (w, h, tuple(round(x, 5) for x in v.values()))
        if self.memo[0] != key:
            m = shape_map(self.kind, w, h, v, unit)
            self.memo = (key, (1 - m if self.invert else m) * v["opacity"])
        return self.memo[1]


def over(base, x0, y0, spr, mode="normal"):
    """Put premultiplied float RGBA on a uint8 frame, in place."""
    h, w = spr.shape[:2]
    dst = base[y0:y0 + h, x0:x0 + w]
    a = spr[..., 3:]
    if mode == "normal":
        out = dst * (1 - a) + spr[..., :3] * 255
    else:
        b = dst.astype(np.float32) / 255
        s = spr[..., :3] / np.maximum(a, 1e-4)
        out = (b + (np.clip(BLENDS[mode](b, np.clip(s, 0, 1)), 0, 1) - b) * a) * 255
    dst[:] = np.clip(out + .5, 0, 255).astype(np.uint8)


def load_still(path):
    try:
        im = ImageOps.exif_transpose(Image.open(path))
        icc = im.info.get("icc_profile")
        alpha = im.convert("RGBA").getchannel("A") if im.mode in ("RGBA", "LA", "PA", "P") else None
        if icc and im.mode in ("RGB", "RGBA"):
            import io
            im = ImageCms.profileToProfile(im.convert("RGB"), ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"))
        im = im.convert("RGB")
    except (OSError, ImageCms.PyCMSError, ValueError) as e:
        raise HardcutError(f"Cannot read the image {path}: {e}") from None
    rgb = np.asarray(im)
    a = np.asarray(alpha) if alpha is not None else np.full(rgb.shape[:2], 255, np.uint8)
    return np.dstack([rgb, a])


class Layer:
    """One layer. `draw` puts it on a frame; `sprite` gives the layer alone."""

    def __init__(self, i, d, ed, parent=None):
        if not isinstance(d, dict):
            raise HardcutError(f"layer {i + 1}: expected an object, got {d!r}")
        self.d, self.ed = d, ed
        self.name = f"layer {i + 1}" + (f" ({d['name']})" if d.get("name") else "") + (" matte" if parent else "")
        kinds = [k for k in ("src", "text", "shape", "adjust", "overlay") if k in d]
        if len(kinds) != 1:
            raise HardcutError(f"{self.name}: needs exactly one of src, text, shape, overlay or adjust.")
        self.kind = kinds[0]
        own = {"src": {"src", "in", "speed", "loop", "volume", "size", "focus", "cutout", "auto", "match"}, "text": Text.KEYS,
               "shape": {"shape", "color", "w", "h", "radius", "gradient"}, "adjust": {"adjust"}, "overlay": OVERLAY_KEYS}[self.kind]
        bad = set(d) - COMMON - own
        if bad:
            raise HardcutError(f"{self.name}: unknown key {', '.join(sorted(bad))}. A {self.kind} layer takes "
                               f"{', '.join(sorted(own))}; every layer takes {', '.join(sorted(COMMON))}.")
        f, (W, H) = float(ed.fps), ed.size
        total = ed.total / f
        if parent:
            self.first, self.n, start = parent.first, parent.n, parent.first / f
        else:
            start = ed.when(d.get("start", 0), f"{self.name} start")
            info = None
            if self.kind == "src" and "end" not in d and "dur" not in d and not d.get("loop"):
                info = self._info()
            end = ed.when(d["end"], f"{self.name} end") if "end" in d else start + float(d["dur"]) if "dur" in d else \
                min(total, start + (info["duration"] - float(d.get("in", 0))) / float(d.get("speed", 1))) if info else total
            self.first = int(round(start * f))
            self.n = min(int(round(end * f)), ed.total) - self.first
            if start < -1e-6 or self.n < 1:
                raise HardcutError(f"{self.name}: runs from {start:.2f}s to {end:.2f}s, but the edit is {total:.2f}s long.")
        self.length = self.n / f
        clock = lambda v, name: ed.when(v, name) - self.first / f                           # noqa: E731
        kw = {"length": self.length, "clock": clock,
              "sound": lambda band, name: (lambda g: lambda t: g(t + self.first / f))(ed.envelope(band, name))}
        self.t = tracks(d, MOTION, self.name, **kw)
        src = d
        if self.kind == "adjust":
            if not isinstance(d["adjust"], dict):
                raise HardcutError(f"{self.name}: adjust is an object, such as {{\"exposure\": -0.5, \"look\": \"noir\"}}.")
            src = {**d, **d["adjust"]}
            bad = set(d["adjust"]) - set(TUNE) - {"look", "blur", "colors", *GRADE}
            if bad:
                raise HardcutError(f"{self.name}: adjust has no setting {', '.join(sorted(bad))}. "
                                   f"Known: {', '.join(TUNE)}, colors, {', '.join(GRADE)}, blur, look.")
            if "blur" in d["adjust"]:
                self.t["blur"] = Track(d["adjust"]["blur"], f"{self.name} blur", 0, .5, **kw)
        self.tune = tracks(src, TUNE, self.name, **kw)
        self.look = ed.look_of(src["look"], self.name) if src.get("look") else None
        self.colors = tint.check(src["colors"], self.name) if src.get("colors") else None
        self.grade = None                                   # auto and match, worked out when first needed
        self.bench = Grade(src if self.kind != "adjust" else {**{q: d[q] for q in GRADE if q in d}, **d["adjust"]}, self.name, ed.resolve, kw,
                           glow=self.kind == "adjust")      # on any other layer glow is a halo round it
        self.trail, self.past = None, collections.deque()
        if d.get("trail"):
            tr = {} if d["trail"] is True else dict(d["trail"])
            if set(tr) - {"copies", "gap", "fade", "color"}:
                raise HardcutError(f"{self.name}: trail takes copies, gap, fade and color.")
            self.trail = (int(clamp(int(tr.get("copies", 5)), 1, 12)), max(1, int(round(float(tr.get("gap", .06)) * f))),
                          clamp(float(tr.get("fade", .7))), colour(tr["color"], f"{self.name} trail")[:3] if tr.get("color") else None)
        self.blend = d.get("blend", "screen" if self.kind == "overlay" else "normal")
        if self.blend not in BLENDS:
            raise HardcutError(f"{self.name}: unknown blend {self.blend!r}. Use {', '.join(BLENDS)}.")
        self.mask = Mask(d["mask"], self.name, kw, self) if d.get("mask") else None
        if d.get("behind") and d.get("only"):
            raise HardcutError(f"{self.name}: behind keeps it off the subject and only keeps it on the subject. Choose one.")
        self.keep = subject(d.get("behind") or d["only"], self.name) if d.get("behind") or d.get("only") else None
        self.follow = Follow(d["follow"], self.name, self) if d.get("follow") else None
        self.rest = {k: 0 if self.follow and k in "xy" else r for k, (_, _, r) in MOTION.items()}
        o = d.get("outline")
        self.outline = None
        if o:
            o = {"color": o} if isinstance(o, str) else {} if o is True else dict(o)
            if set(o) - {"color", "width"}:
                raise HardcutError(f"{self.name}: outline takes color and width.")
            self.outline = (max(1.0, float(o.get("width", .008)) * min(W, H)), colour(o.get("color", "#ffffff"), f"{self.name} outline"))
        self.matte = Layer(i, d["matte"], ed, self) if d.get("matte") else None
        self.sharp = d.get("motion_blur", True) is False
        self.glow = Track(d["glow"], f"{self.name} glow", 0, 3, **kw) if d.get("glow") else None
        sh = d.get("shadow")
        self.shadow = None
        if sh:
            sh = {} if sh is True else dict(sh)
            if set(sh) - {"x", "y", "blur", "color"}:
                raise HardcutError(f"{self.name}: shadow takes x, y, blur and color.")
            u = min(W, H)
            self.shadow = (float(sh.get("x", 0)) * u, float(sh.get("y", .006)) * u, max(.3, float(sh.get("blur", .012)) * u),
                           colour(sh.get("color", "#000000a0"), f"{self.name} shadow"))
        ax = {"left": 0.0, "right": 1.0}.get(d.get("align"), .5) if self.kind == "text" else .5
        self.anchor = tuple(float(v) for v in d.get("anchor", (ax, .5)))
        self.graded = bool(d.get("graded"))
        self.volume = float(d.get("volume", 0))
        self.kw = kw
        getattr(self, "_open_" + self.kind)(kw)

    def _info(self):
        self.path = self.ed.resolve(self.d["src"])
        if self.path.lower().endswith(STILLS):
            if not os.path.isfile(self.path):
                raise HardcutError(f"No such file: {self.path}")
            return None
        info = probe(self.path)
        if not info["video"]:
            raise HardcutError(f"{self.name}: {self.d['src']} has no picture.")
        self.info = info
        return info

    def _open_adjust(self, kw):
        for k in ("matte", "shadow", "glow", "blend", "turn", "tilt", "x", "y", "scale", "rotate", "follow", "outline", "trail"):
            if k in self.d:
                raise HardcutError(f"{self.name}: an adjust layer covers the frame, so {k} does nothing on it. Use a mask to "
                                   "limit where it works.")

    def _open_shape(self, kw):
        if self.d["shape"] not in ("rect", "ellipse"):
            raise HardcutError(f"{self.name}: shape is rect or ellipse.")
        table = {"w": (0, 4, 1), "h": (0, 4, 1), "radius": (0, 1, 0)}
        self.dims = tracks(self.d, table, self.name, **kw)
        self.fill = colour(self.d.get("color", "#ffffff"), f"{self.name} color")
        g = self.d.get("gradient")
        self.grad = None
        if g:
            if not (isinstance(g, list) and len(g) in (2, 3)):
                raise HardcutError(f"{self.name}: gradient is [\"#from\", \"#to\", angle].")
            self.grad = (colour(g[0]), colour(g[1]), math.radians(float(g[2]) if len(g) > 2 else 0))
        self.memo = (None, None)

    def _open_overlay(self, kw):
        self.over = Overlay(self.d, self.ed.size, self.name)

    def _open_text(self, kw):
        beats = [b - self.first / float(self.ed.fps) for b in self.ed.beat_times()] if "beat" in str(self.d.get("animate")) else []
        self.text = Text(self.d, self.ed.size, self.length, self.ed.base, self.name, beats, kw["clock"])

    def _open_src(self, kw):
        info = self._info()
        W, H = self.ed.size
        self.cutout, self.cuts = subject(self.d["cutout"], self.name) if self.d.get("cutout") else None, None
        self.img = self.reader = None
        self.at = -1
        if info is None:
            self.img = load_still(self.path)
            ih, iw = self.img.shape[:2]
            fit = self.d.get("size", "contain")
        else:
            iw, ih = info["width"], info["height"]
            fit = self.d.get("size", "contain" if info["alpha"] else "cover")
        if fit in ("cover", "contain"):
            k = (max if fit == "cover" else min)(W / iw, H / ih)
        elif isinstance(fit, (int, float)) and 0 < fit <= 10:
            k = fit * W / iw
        else:
            raise HardcutError(f"{self.name}: size is cover, contain, or a share of the frame's width; got {fit!r}")
        focus = self.d.get("focus", .5)
        if not isinstance(focus, (int, float)) or not 0 <= focus <= 1:
            raise HardcutError(f"{self.name}: focus is a number from 0 (left) to 1 (right).")
        self.box = (iw * k, ih * k)
        crop = fit == "cover"
        self.unit = clamp(self.t["scale"].top if "scale" in self.t else 1, .05, max(1, 1 / k))     # keep detail for a zoom
        self.unit = min(self.unit, 4096 / max(self.box))
        bw, bh = self.box
        if crop:
            bw, bh = W, H
        pw, ph = max(2, int(round(bw * self.unit))), max(2, int(round(bh * self.unit)))
        self.px, self.box = (pw, ph), (bw, bh)
        if self.img is not None:
            if crop:
                cw, ch = min(iw, int(round(W / k))), min(ih, int(round(H / k)))
                x, y = int((iw - cw) * focus), (ih - ch) // 2
                self.img = self.img[y:y + ch, x:x + cw]
            rgb, a = self.img[..., :3], self.img[..., 3]
            mode = cv2.INTER_AREA if pw < self.img.shape[1] else cv2.INTER_CUBIC
            if a.min() < 255:                                   # resize premultiplied, or edges pick up hidden colours
                f = self.img.astype(np.float32) / 255
                f[..., :3] *= f[..., 3:]
                f = np.clip(cv2.resize(f, (pw, ph), interpolation=mode), 0, 1)
                rgb = np.clip(f[..., :3] / np.maximum(f[..., 3:], 1e-3) * 255 + .5, 0, 255).astype(np.uint8)
                self.img = np.dstack([rgb, (f[..., 3] * 255 + .5).astype(np.uint8)])
            else:
                self.img = np.dstack([cv2.resize(rgb, (pw, ph), interpolation=mode), np.full((ph, pw), 255, np.uint8)])
            return
        self.crop, self.focus = crop, focus
        self.rate = float(self.d.get("speed", 1))
        if not .1 <= self.rate <= 20:
            raise HardcutError(f"{self.name}: speed must be between 0.1 and 20.")
        self.cin = float(self.d.get("in", 0))
        span = info["duration"] - self.cin
        if self.cin < 0 or span <= 0:
            raise HardcutError(f"{self.name}: in {self.cin:g} is outside a {info['duration']:.2f}s file.")
        need = self.length * self.rate
        self.lap = max(1, int(span / self.rate * float(self.ed.fps)))
        if not self.d.get("loop") and need > span + 1.5 / float(self.ed.fps):
            raise HardcutError(f"{self.name}: needs {need:.2f}s of footage but only {span:.2f}s is left after in. "
                               "Shorten it, or set \"loop\": true.")

    @property
    def sees(self):
        """True when this layer has to study the cut first."""
        return bool(self.keep or self.follow or (self.mask and self.mask.follow) or (self.matte and self.matte.sees))

    def _cut_out(self, img, k):
        """The layer's own subject, lifted off its background."""
        if self.cuts is None:
            model, pick = self.cutout
            pw, ph = self.px
            z = min(1, 640 / max(pw, ph))
            small = (max(16, int(pw * z)), max(16, int(ph * z)))
            if self.img is not None:
                fr = cv2.resize(self.img[..., :3], small, interpolation=cv2.INTER_AREA)[None]
            else:
                n = min(self.n, self.lap)
                fr = np.stack([f[..., :3] for f in read_layer(self.info, self.cin, n, small, self.ed.fps, self.rate, self.crop, self.focus)])
            self.cuts = vision.mattes(fr, model, self.ed.every, pick)
        rgb = np.ascontiguousarray(img[..., :3])
        m = vision.refine(self.cuts[0 if self.img is not None else k % self.lap], rgb)
        return np.dstack([rgb, (img[..., 3] * m + .5).astype(np.uint8)])

    # --- one frame ---

    def _video(self, k):
        if k != self.at:
            if self.reader is None or k != self.at + 1 or (k % self.lap == 0 and k):
                if self.reader:
                    self.reader.close()
                j = k % self.lap
                fps = float(self.ed.fps)
                self.reader = read_layer(self.info, self.cin + j / fps * self.rate, self.lap - j + 1, self.px, self.ed.fps,
                                         self.rate, self.crop, self.focus)
            self.frame, self.at = next(self.reader), k
        return self.frame

    def _source(self, k, t):
        """(straight uint8 RGBA or premultiplied float RGBA, pixels per frame pixel, box in frame pixels, offset)"""
        W, H = self.ed.size
        if self.kind == "text":
            c = self.text.canvas(t, 1 / float(self.ed.fps))
            return c, 1.0, (self.text.w, self.text.h), self.text.pad
        if self.kind == "overlay":
            return self.over.frame(t, 1 / float(self.ed.fps)), self.over.unit, self.over.box, 0
        if self.kind == "shape":
            v = {q: self.dims[q](t) if q in self.dims else None for q in ("w", "h", "radius")}
            w = (1 if v["w"] is None else v["w"]) * W
            h = (H if v["w"] is None else w) if v["h"] is None else v["h"] * H                  # w alone makes a square
            key = (round(w, 1), round(h, 1), v["radius"])
            if self.memo[0] != key:
                pw, ph = max(1, int(math.ceil(w)) + 2), max(1, int(math.ceil(h)) + 2)
                m = shape_map(self.d["shape"], pw, ph, {"x": .5, "y": .5, "w": w / pw, "h": h / ph, "radius": v["radius"] or 0,
                                                         "rotate": 0, "feather": 0}, min(W, H))
                c = np.float32(self.fill)
                if self.grad:
                    a, b, ang = self.grad
                    y, x = np.mgrid[0:ph, 0:pw].astype(np.float32)
                    u = (x / pw - .5) * math.cos(ang) + (y / ph - .5) * math.sin(ang)
                    u = np.clip(u / (abs(math.cos(ang)) + abs(math.sin(ang))) + .5, 0, 1)[..., None]
                    c = np.float32(a) * (1 - u) + np.float32(b) * u
                    al = c[..., 3] * m
                    img = np.dstack([c[..., :3] * al[..., None], al])
                else:
                    al = m * c[3]
                    img = np.dstack([al * c[0], al * c[1], al * c[2], al])
                self.memo = (key, img.astype(np.float32))
            return self.memo[1], 1.0, (w, h), 1
        img = self.img if self.img is not None else self._video(k)
        return (self._cut_out(img, k) if self.cutout else img), self.unit, self.box, 0

    def _place(self, v, unit, box, pad):
        """3x3 matrix: source pixels to frame pixels."""
        W, H = self.ed.size
        ox, oy = self.anchor[0] * box[0], self.anchor[1] * box[1]
        k = v["scale"]
        a = math.radians(v["rotate"])
        c, s = math.cos(a), math.sin(a)
        m = np.array([[1 / unit, 0, (.5 - pad) / unit - ox], [0, 1 / unit, (.5 - pad) / unit - oy], [0, 0, 1]], float)
        m = np.array([[c * k, -s * k, 0], [s * k, c * k, 0], [0, 0, 1]]) @ m
        if v["tilt"] or v["turn"]:
            p, q = math.radians(v["tilt"]), math.radians(v["turn"])
            f = 1.6 * max(W, H)
            # x to the right, y down, z away: turn about the upright axis, then tilt about the level one
            rx, ry, rz = (math.cos(q), 0), (math.sin(p) * math.sin(q), math.cos(p)), (math.cos(p) * math.sin(q), -math.sin(p))
            m = np.array([[rx[0], rx[1], 0], [ry[0], ry[1], 0], [rz[0] / f, rz[1] / f, 1]]) @ m
        return np.array([[1, 0, v["x"] * W - .5], [0, 1, v["y"] * H - .5], [0, 0, 1]]) @ m

    def _graded(self, rgb, k, t):
        """The layer's own colour, in the order an editor works: correct, match, single colours, taste, look."""
        if self.kind == "src" and (self.d.get("auto") or self.d.get("match")):
            if self.grade is None:
                self.grade = self.ed.correction(self.d, self.name, lambda: self._sample())
            for fn in self.grade:
                rgb = fn(rgb)
        if self.colors:
            rgb = tint.recolour(rgb, self.colors)
        rgb = self.bench.colour(tune(rgb, {q: tr(t) for q, tr in self.tune.items()}))
        rgb = self.bench.shine(rgb, t)
        return looks.apply(rgb, *self.look, k) if self.look else rgb

    def _sample(self):
        if self.img is not None:
            px = cv2.resize(self.img, (160, 160), interpolation=cv2.INTER_AREA).reshape(-1, 4)
            return px[px[:, 3] > 128][:, :3].astype(np.float32) / 255
        return tint.sample(self.info, self.cin, self.length * self.rate)

    def sprite(self, k, clean=None):
        """The layer with its trail: (x, y, premultiplied float32 RGBA), or None."""
        s = self._one(k, clean)
        if not self.trail:
            return s
        copies, gap, fade, c = self.trail
        if self.past and self.past[-1][0] != k - 1:
            self.past.clear()                                               # we jumped: old copies no longer belong
        olds = [p for q, p in self.past if p is not None and q in {k - gap * i for i in range(1, copies + 1)}]
        self.past.append((k, s))
        while len(self.past) > copies * gap:
            self.past.popleft()
        W, H = self.ed.size
        out = np.zeros((H, W, 4), np.float32)
        for i, (x, y, p) in enumerate([*olds, *([s] if s else [])]):
            last = s and i == len(olds)
            if not last:
                p = p * (fade * (i + 1) / (len(olds) + 1))
                if c:
                    grey = p[..., :3] @ np.float32([.3, .59, .11])
                    p = np.dstack([grey * .6 + p[..., 3] * .4] * 3 + [p[..., 3]]) * np.float32([*c, 1])
            dst = out[y:y + p.shape[0], x:x + p.shape[1]]
            dst *= 1 - p[..., 3:]
            dst += p
        return (0, 0, out) if out[..., 3].any() else None

    def _one(self, k, clean=None):
        """Layer frame k alone: (x, y, premultiplied float32 RGBA), or None when nothing shows. clean: the cut without layers."""
        W, H = self.ed.size
        dt = 1 / float(self.ed.fps)
        t = k * dt
        a, b = {}, {}
        for q, rest in self.rest.items():
            a[q], b[q] = self.t[q].pair(t, t + dt * .5) if q in self.t else (rest, rest)
        if self.follow:
            for v, at in ((a, k), (b, min(k + .5, self.n - 1))):
                f = self.follow(at)
                if f is None:
                    return None
                r = math.radians(f[5]) if self.follow.rotate else 0
                dx, dy = v["x"] * f[2], v["y"] * f[3]
                v.update(x=(f[0] + dx * math.cos(r) - dy * math.sin(r)) / W, y=(f[1] + dx * math.sin(r) + dy * math.cos(r)) / H,
                         rotate=v["rotate"] + math.degrees(r), scale=v["scale"] * (f[4] if self.follow.scale else 1))
        if self.sharp:
            b = a
        img, unit, box, pad = self._source(k, t)
        op = clamp(a["opacity"])
        if op <= 0 or a["scale"] <= .001 and b["scale"] <= .001:
            return None
        if self.tune or self.look or self.colors or self.bench.curves is not None or self.bench.lut or self.d.get("auto") or self.d.get("match"):
            if img.dtype != np.uint8:
                al = img[..., 3:]
                rgb = np.clip(img[..., :3] / np.maximum(al, 1e-3) * 255 + .5, 0, 255).astype(np.uint8)
                img = np.dstack([rgb, np.clip(al * 255 + .5, 0, 255).astype(np.uint8)])
            rgb = self._graded(np.ascontiguousarray(img[..., :3]), k, t)
            img = np.dstack([rgb, img[..., 3]])
        h, w = img.shape[:2]
        solid = img.dtype == np.uint8 and (self.info["alpha"] is False and not self.cutout if self.kind == "src" and self.img is None else img[..., 3].min() == 255)
        if img.dtype == np.uint8:
            img = img.astype(np.float32) * (1 / 255)
            if not solid:
                img[..., :3] *= img[..., 3:]
        if self.mask and self.mask.space == "layer":
            bw, bh = max(1, int(round(box[0] * unit))), max(1, int(round(box[1] * unit)))
            m = self.mask.map(bw, bh, t, min(W, H) * unit)
            if pad:
                full = np.zeros((h, w), np.float32) if not self.mask.invert else np.ones((h, w), np.float32)
                full[pad:pad + bh, pad:pad + bw] = m[:h - pad, :w - pad]
                m = full
            img = img * m[:h, :w, None]
        m0, m1 = self._place(a, unit, box, pad), self._place(b, unit, box, pad)
        cs = np.array([[-.5, -.5, 1], [w - .5, -.5, 1], [-.5, h - .5, 1], [w - .5, h - .5, 1]], float).T
        p0, p1 = m0 @ cs, m1 @ cs
        if p0[2].min() < .05 or p1[2].min() < .05:
            raise HardcutError(f"{self.name}: turn and tilt bring it through the camera at {t:.2f}s. Use smaller angles or scale.")
        p0, p1 = p0[:2] / p0[2], p1[:2] / p1[2]
        travel = float(np.hypot(*(p1 - p0)).max())
        soft = a["blur"] * min(W, H)
        glow = self.glow(t) if self.glow else 0
        extra = 3 * soft + (3 * .02 * min(W, H) if glow else 0) + (self.outline[0] + 1 if self.outline else 0)
        wave = self.bench.displace[0](t) * min(W, H) if self.bench.displace else 0
        extra += wave
        if self.shadow:
            extra = max(extra, 3 * self.shadow[2] + max(abs(self.shadow[0]), abs(self.shadow[1])))
        lo = np.minimum(p0.min(1), p1.min(1)) - extra - 1
        hi = np.maximum(p0.max(1), p1.max(1)) + extra + 2
        # work a little past the frame when something spreads, so blur at the border is right
        x0, y0 = int(max(-extra, lo[0])), int(max(-extra, lo[1]))
        x1, y1 = int(min(W + extra, hi[0])), int(min(H + extra, hi[1]))
        if x1 <= x0 or y1 <= y0:
            return None
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
        size, ups = max(np.ptp(p0[0]) / w, np.ptp(p0[1]) / h), np.eye(3)
        while size < .55 and min(img.shape[:2]) > 8:                    # shrink first, or fine detail shimmers
            hh, ww = img.shape[0] // 2, img.shape[1] // 2
            sx, sy = img.shape[1] / ww, img.shape[0] / hh
            img = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA)
            up = np.array([[sx, 0, sx / 2 - .5], [0, sy, sy / 2 - .5], [0, 0, 1]])
            m0, ups, size = m0 @ up, ups @ up, size * 2

        def shot(m):
            m = shift @ m
            if abs(m[2, 0]) + abs(m[2, 1]) < 1e-9:
                if np.allclose(m[:2], [[1, 0, round(m[0, 2])], [0, 1, round(m[1, 2])]], atol=1e-3):
                    out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
                    dx, dy = int(round(m[0, 2])), int(round(m[1, 2]))
                    sx, sy = max(0, -dx), max(0, -dy)
                    part = img[sy:sy + y1 - y0 - max(0, dy), sx:sx + x1 - x0 - max(0, dx)]
                    out[max(0, dy):max(0, dy) + part.shape[0], max(0, dx):max(0, dx) + part.shape[1]] = part
                    return out
                return cv2.warpAffine(img, m[:2], (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
            return cv2.warpPerspective(img, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        if travel < 1.5:
            out = shot(m0)
        else:
            n = int(clamp(math.ceil(travel / 3), 3, 28))
            out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
            for i in range(n):
                u = (i + .5) / n
                out += shot(self._place({q: a[q] + (b[q] - a[q]) * u for q in a}, unit, box, pad) @ ups)
            out /= n
        if wave > .05:
            out = self.bench.bend(out, t, (x0, y0), (W, H), pin=False)
        if soft > .3:
            out = cv2.GaussianBlur(out, (0, 0), soft)
        if self.outline:
            ow, c = self.outline
            d = cv2.distanceTransform((out[..., 3] < .5).astype(np.uint8), cv2.DIST_L2, 5)
            ring = np.clip(ow + .5 - d, 0, 1) * c[3]
            out = out + (1 - out[..., 3:]) * np.dstack([ring * c[0], ring * c[1], ring * c[2], ring])
        if glow:
            g = cv2.GaussianBlur(out, (0, 0), .02 * min(W, H)) * glow
            g = np.clip(g, 0, 1)
            out = 1 - (1 - out) * (1 - g)
        if self.shadow:
            dx, dy, s, c = self.shadow
            sh = cv2.GaussianBlur(cv2.warpAffine(out[..., 3], np.float32([[1, 0, dx], [0, 1, dy]]), (x1 - x0, y1 - y0)), (0, 0), s) * c[3]
            out = out + (1 - out[..., 3:]) * np.dstack([sh * c[0], sh * c[1], sh * c[2], sh])
        cx, cy = max(0, -x0), max(0, -y0)                                # back to the frame
        out = out[cy:cy + H - max(0, y0), cx:cx + W - max(0, x0)]
        x0, y0 = max(0, x0), max(0, y0)
        h, w = out.shape[:2]
        if not h or not w:
            return None
        if self.mask and self.mask.space == "frame":
            out = out * self.mask.map(W, H, t, min(W, H), k)[y0:y0 + h, x0:x0 + w, None]
        if self.matte:
            s = self.matte.sprite(k, clean)
            m = np.zeros((H, W), np.float32)
            if s:
                m[s[1]:s[1] + s[2].shape[0], s[0]:s[0] + s[2].shape[1]] = s[2][..., 3]
            out = out * m[y0:y0 + h, x0:x0 + w, None]
        if self.keep and (clean is not None or self.ed.studied):
            out = out * self._stage(k + self.first, clean)[y0:y0 + h, x0:x0 + w, None]
        return x0, y0, (out * op if op < 1 else out)

    def _stage(self, frame, clean):
        """Where this layer may show: off the subject, or only on it."""
        m = self.ed.subject(self.keep, frame, clean)
        return 1 - m if self.d.get("behind") else m

    def draw(self, base, frame, clean=None):
        """Put this layer on timeline frame `frame`. Returns the frame."""
        k = frame - self.first
        if not 0 <= k < self.n:
            return base
        if self.kind != "adjust":
            s = self.sprite(k, clean)
            if s is None:
                return base
            base = base if base.flags.writeable else base.copy()
            over(base, *s, self.blend)
            return base
        t = k / float(self.ed.fps)
        W, H = self.ed.size
        out = self._graded(self.bench.bend(base, t), frame, t)
        soft = self.t["blur"](t) * min(W, H) if "blur" in self.t else 0
        if soft > 14:                                                   # a wide blur looks the same made at quarter size
            q = cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            out = cv2.resize(cv2.GaussianBlur(q, (0, 0), soft / 4), (W, H), interpolation=cv2.INTER_CUBIC)
        elif soft > .3:
            out = cv2.GaussianBlur(out, (0, 0), soft)
        op = clamp(self.t["opacity"](t)) if "opacity" in self.t else 1
        if self.mask or self.keep:
            m = self.mask.map(W, H, t, min(W, H), k) * op if self.mask else np.full((H, W), op, np.float32)
            if self.keep:
                m = m * self._stage(frame, clean)
            m = m.astype(np.float32)
            return cv2.blendLinear(base, out, 1 - m + 1e-6, m + 1e-6)
        return out if op >= 1 else cv2.addWeighted(base, 1 - op, out, op, 0)

    def close(self):
        if getattr(self, "reader", None):
            self.reader.close()
            self.reader = None
        if self.kind == "text":
            self.text.cache = None
        self.past.clear()
        if self.matte:
            self.matte.close()


