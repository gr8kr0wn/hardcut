"""Text that moves. Letters, words or lines come in one after another, on time or on the beat."""
import os
import random
import shutil
import subprocess
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fx import clamp, ease_out, smooth
from .keys import EASES
from .media import HardcutError

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
BUILT_IN = {"anton": "Anton-Regular.ttf", "montserrat": "Montserrat-ExtraBold.ttf"}
# u: 0 hidden .. 1 in place. -> x, y (in letter heights), scale, opacity, blur (in letter heights), clip to its line
MOVES = {
    "none": lambda u: (0, 0, 1, 1, 0, 0),
    "fade": lambda u: (0, 0, 1, smooth(u), 0, 0),
    "type": lambda u: (0, 0, 1, 1 if u > 0 else 0, 0, 0),
    "pop": lambda u: (0, 0, max(.01, EASES["back"](clamp(u))), smooth(u * 3), 0, 0),
    "slam": lambda u: (0, 0, 1 + 1.8 * (1 - ease_out(u, 4)), smooth(u * 2.5), 0, 0),
    "rise": lambda u: (0, .7 * (1 - ease_out(u, 4)), 1, smooth(u * 1.8), 0, 0),
    "drop": lambda u: (0, -.7 * (1 - ease_out(u, 4)), 1, smooth(u * 1.8), 0, 0),
    "slide": lambda u: (-1.4 * (1 - ease_out(u, 4)), 0, 1, smooth(u * 1.8), 0, 0),
    "reveal": lambda u: (0, 1.25 * (1 - ease_out(u, 4)), 1, 1, 0, 1),
    "blur": lambda u: (0, 0, 1.12 - .12 * ease_out(u), smooth(u * 1.4), .3 * (1 - ease_out(u, 2)), 0),
}
STAGGER = {"letter": .03, "word": .09, "line": .14, "all": 0}


def colour(c, name="color"):
    """'#ff8800', '#ff880080', 'white' -> r, g, b, a in 0..1"""
    names = {"white": "#ffffff", "black": "#000000"}
    s = names.get(c, c) if isinstance(c, str) else ""
    h = s.lstrip("#")
    if s.startswith("#") and len(h) == 3:
        h = "".join(x * 2 for x in h)
    try:
        if s.startswith("#") and len(h) in (6, 8):
            return tuple(int(h[i:i + 2], 16) / 255 for i in range(0, len(h), 2)) + ((1.0,) if len(h) == 6 else ())
    except ValueError:
        pass
    raise HardcutError(f"{name}: write colours as #rrggbb or #rrggbbaa; got {c!r}")


def find_font(name, base):
    if str(name).lower() in BUILT_IN:
        return os.path.join(HERE, BUILT_IN[str(name).lower()])
    for p in (os.path.expanduser(name), os.path.join(base, name)):
        if os.path.isfile(p):
            return p
    if shutil.which("fc-match"):
        r = subprocess.run(["fc-match", "-f", "%{family}|%{fullname}|%{file}", name], capture_output=True, text=True).stdout
        family, full, path = (r.split("|") + ["", ""])[:3]
        want = str(name).split(":")[0].strip().lower()
        if want in family.lower() or want in full.lower():      # fc-match always answers; only take the font we asked for
            return path
    raise HardcutError(f"No font called {name!r}. Give a path to a .ttf or .otf, or use {' or '.join(BUILT_IN)}.")


def _simple(ch):
    """Scripts whose letters can stand apart. Arabic, Hindi and others join up, so they move by the word."""
    return unicodedata.name(ch, "LATIN").split()[0] not in (
        "ARABIC", "HEBREW", "SYRIAC", "THAANA", "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "TAMIL", "TELUGU",
        "KANNADA", "MALAYALAM", "SINHALA", "THAI", "LAO", "TIBETAN", "MYANMAR", "KHMER", "COMBINING", "NKO")


class Text:
    KEYS = {"text", "font", "size", "color", "accent", "stroke", "box", "align", "width", "tracking", "leading", "case",
            "animate"}

    def __init__(self, d, size, length, base, name, beats, clock):
        """beats: seconds into the layer where the music's beats fall."""
        self.name = name
        W, H = size
        ref = min(W, H)
        a = d.get("animate", {})
        a = {"in": a} if isinstance(a, str) else dict(a)
        bad = set(a) - {"in", "out", "by", "stagger", "dur", "order", "times"}
        if bad:
            raise HardcutError(f"{name}: animate has no setting {', '.join(sorted(bad))}.")
        for k in ("in", "out"):
            if a.get(k, "none") not in MOVES:
                raise HardcutError(f"{name}: unknown text move {a[k]!r}. Use {', '.join(MOVES)}.")
        self.by = a.get("by", "word")
        if self.by not in STAGGER:
            raise HardcutError(f"{name}: animate by letter, word, line or all.")
        s = str(d["text"])
        s = s.upper() if d.get("case") == "upper" else s
        if not s.strip():
            raise HardcutError(f"{name}: the text is empty.")
        self.words = len(s.split())
        path = find_font(d.get("font", "montserrat"), base)
        px = float(d.get("size", .09)) * ref
        if not .01 <= px / ref <= 1:
            raise HardcutError(f"{name} size is a share of the frame's short side, 0.01 to 1; got {px / ref:g}")
        room = float(d.get("width", .86)) * W
        for _ in range(8):                                                      # shrink until the longest word fits
            font = ImageFont.truetype(path, max(6, int(round(px))))
            track = float(d.get("tracking", 0)) * px
            lines = self._wrap(s, font, track, room)
            wide = max(self._len(ln, font, track) for ln in lines)
            if wide <= room * 1.001:
                break
            px *= min(.97, room / wide)
        self.px, self.font = px, font
        self._glyphs(path, s)
        asc, desc = font.getmetrics()
        step = float(d.get("leading", 1.12)) * px
        st = d.get("stroke") or {}
        st = {"width": st} if isinstance(st, (int, float)) else st
        sw = int(round(float(st.get("width", .08 if st else 0)) * px))
        sc = colour(st.get("color", "#000000"), f"{name} stroke")
        fill, accent = colour(d.get("color", "#ffffff"), f"{name} color"), colour(d.get("accent", "#ffd400"), f"{name} accent")
        align = d.get("align", "center")
        if align not in ("left", "center", "right"):
            raise HardcutError(f"{name}: align is left, center or right.")
        box = d.get("box")
        box = {"color": box} if isinstance(box, str) else box
        bp = float(box.get("pad", .3)) * px if box else 0
        self.pad = int(px * 1.6 + sw + bp)                                      # room for units to fly in from
        cap = font.getbbox("H")
        top, bottom = cap[1], cap[3]                                            # the block is measured by its capitals
        self.w, self.h = int(round(wide)), int(round(step * (len(lines) - 1) + bottom - top))
        self.units = []
        for li, ln in enumerate(lines):
            x = {"left": 0, "center": (wide - self._len(ln, font, track)) / 2, "right": wide - self._len(ln, font, track)}[align]
            y = li * step - top
            joined = not all(_simple(c) for c, _ in ln)
            unit = "line" if joined and any(unicodedata.bidirectional(c) in ("R", "AL") for c, _ in ln) else \
                "word" if joined and self.by == "letter" else self.by
            for chars, off in self._pieces(ln, unit, font, track):
                spr = self._draw(chars, font, track, sw, sc, fill, accent, asc + desc)
                if spr is not None:
                    m = sw + 4
                    self.units.append({"img": spr, "x": x + off - m, "y": y - m, "line": li,
                                       "clip": (y + top - .12 * px, y + bottom + .22 * px)})
        if self.by == "all":
            for u in self.units:
                u["line"] = 0
        self.box = None
        if box:
            c = colour(box.get("color", "#000000c0"), f"{name} box")
            bw, bh = int(self.w + 2 * bp * 1.25), int(self.h + 2 * bp)
            r = float(box.get("radius", .25)) * px
            y, x = np.mgrid[0:bh, 0:bw].astype(np.float32) + .5
            rr = min(r, bw / 2, bh / 2)
            qx, qy = np.abs(x - bw / 2) - bw / 2 + rr, np.abs(y - bh / 2) - bh / 2 + rr
            dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rr
            al = np.clip(.5 - dist, 0, 1) * c[3]
            self.box = (np.dstack([al * c[0], al * c[1], al * c[2], al]).astype(np.float32),
                        int(self.pad - bp * 1.25), int(self.pad - bp))
        self._times(a, length, beats, clock)
        self.cache = None

    @staticmethod
    def _chars(s):
        """*starred* words take the accent colour. -> [(char, accented)]"""
        out, on = [], False
        for i, c in enumerate(s):
            if c == "*" and (on or "*" in s[i + 1:]):
                on = not on
            else:
                out.append((c, on))
        return out

    @staticmethod
    def _len(chars, font, track):
        s = "".join(c for c, _ in chars)
        return font.getlength(s) + track * max(0, len(s) - 1)

    def _wrap(self, s, font, track, room):
        lines = []
        chars, para = self._chars(s), []
        paras = [para]
        for c in chars:
            if c[0] == "\n":
                para = []
                paras.append(para)
            else:
                para.append(c)
        for p in paras:
            line = []
            word = []
            for c in p + [(" ", False)]:
                if c[0] != " ":
                    word.append(c)
                    continue
                if line and self._len(line + [c] + word, font, track) > room:
                    lines.append(line)
                    line = word
                else:
                    line = line + ([(" ", False)] if line else []) + word
                word = []
            lines.append(line)
        return [ln for ln in lines if ln]

    def _pieces(self, ln, unit, font, track):
        s = "".join(c for c, _ in ln)
        if unit in ("line", "all"):
            return [(ln, 0)]
        out, i = [], 0
        while i < len(ln):
            if ln[i][0] == " ":
                i += 1
                continue
            j = i + 1
            while unit == "word" and j < len(ln) and ln[j][0] != " ":
                j += 1
            out.append((ln[i:j], font.getlength(s[:j]) - font.getlength(s[i:j]) + track * i))
            i = j
        return out

    def _draw(self, chars, font, track, sw, sc, fill, accent, height):
        """Premultiplied float RGBA with a small margin."""
        m = sw + 4
        w, h = int(self._len(chars, font, track)) + 2 * m + int(self.px * .3), height + 2 * m
        masks = {}
        runs, i = [], 0
        s = "".join(c for c, _ in chars)
        while i < len(chars):
            j = i + 1
            while j < len(chars) and chars[j][1] == chars[i][1] and not track:
                j += 1
            runs.append((s[i:j], font.getlength(s[:j]) - font.getlength(s[i:j]) + track * i, chars[i][1]))
            i = j
        for kind in (["stroke"] if sw else []) + [False, True]:
            im = Image.new("L", (w, h))
            dr = ImageDraw.Draw(im)
            for t, x, acc in runs:
                if kind == "stroke" or acc == kind:
                    dr.text((m + x, m), t, 255, font=font, stroke_width=sw if kind == "stroke" else 0)
            masks[kind] = np.asarray(im, np.float32) / 255
        out = np.zeros((h, w, 4), np.float32)
        for kind, c in (("stroke", sc), (False, fill), (True, accent)):
            if kind in masks and masks[kind].any():
                al = (masks[kind] * c[3])[..., None]
                out = out * (1 - al) + al * np.float32([c[0], c[1], c[2], 1])
        return out if out[..., 3].any() else None

    def _glyphs(self, path, s):
        blank = self.font.getmask("\U0010fffe")
        for c in sorted(set(s) - set(" \n*")):
            m = self.font.getmask(c)
            if m.size == blank.size and bytes(m) == bytes(blank) and m.getbbox():
                raise HardcutError(f"{self.name}: the font {os.path.basename(path)} has no {c!r}. Pick another font"
                                   + (", or add the emoji as an image layer." if ord(c) > 0x2190 else "."))

    def _times(self, a, length, beats, clock):
        n = len(self.units)
        group = list(range(n)) if self.by != "all" else [0] * n
        if self.by == "line":
            group = [u["line"] for u in self.units]
        count = max(group) + 1
        rank = list(range(count))
        order = a.get("order", "first")
        if order == "center":
            rank = [r for r, _ in sorted(enumerate(sorted(range(count), key=lambda i: abs(i - (count - 1) / 2))), key=lambda x: x[1])]
        elif order == "random":
            random.Random(count).shuffle(rank)
        elif order != "first":
            raise HardcutError(f"{self.name}: order is first, center or random.")
        self.move_in, self.move_out = a.get("in", "none"), a.get("out", "none")
        dur = float(a.get("dur", .35))
        st = a.get("stagger", STAGGER[self.by])
        if a.get("times"):
            t = [clock(x, self.name) if isinstance(x, str) else float(x) for x in a["times"]]
            if len(t) != count:
                raise HardcutError(f"{self.name}: times lists {len(t)} moments for {count} {self.by}s.")
            start = t
        elif st == "beat":
            start = [b for b in beats if b >= -.02][:count]
            if len(start) < count:
                raise HardcutError(f"{self.name}: {count} {self.by}s but only {len(start)} beats while the layer is up.")
        else:
            start = [r * float(st) for r in rank]
        late = max(start) + (dur if self.move_in != "none" else 0)
        gap = .4 * (STAGGER[self.by] if st == "beat" or a.get("times") else float(st))
        out0 = length - dur - gap * (count - 1) if self.move_out != "none" else length
        if late > out0 + 1e-6:
            raise HardcutError(f"{self.name}: its {count} {self.by}s need {late + length - out0:.2f}s to come and go, but the "
                               f"layer lasts {length:.2f}s. Make it longer, or lower dur or stagger.")
        self.dur, self.settled = dur, (late, out0)
        for u, g in zip(self.units, group):
            u["in"], u["out"] = start[g], out0 + gap * rank[g] if self.move_out != "none" else 1e9

    # --- drawing ---

    def moving(self, t):
        return not self.settled[0] <= t < self.settled[1]

    def canvas(self, t, dt):
        """Premultiplied float RGBA, the block padded by self.pad on every side."""
        if not self.moving(t):
            if self.cache is None:
                self.cache = self._compose(self.settled[0])
            return self.cache
        if self.move_in in ("none", "type", "fade") and self.move_out in ("none", "type", "fade"):
            return self._compose(t)
        n = 5
        return sum(self._compose(t + dt * .5 * i / n) for i in range(n)) / n

    def _state(self, u, t):
        if self.move_in == "none" and t < u["in"]:
            return None
        if t >= u["out"]:
            if self.move_out == "type":
                return None
            return MOVES[self.move_out](1 - clamp((t - u["out"]) / self.dur))
        p = clamp((t - u["in"]) / self.dur) if self.move_in != "none" else 1
        if p <= 0 and self.move_in != "none" and not (self.move_in == "type" and t >= u["in"] - 1e-9):
            return None
        return MOVES[self.move_in](max(p, 1e-3))

    def _compose(self, t):
        P, px = self.pad, self.px
        H, W = self.h + 2 * P, self.w + 2 * P
        out = np.zeros((H, W, 4), np.float32)
        states = [self._state(u, t) for u in self.units]
        if self.box is not None:
            img, x, y = self.box
            first = min(u["in"] for u in self.units)
            a = smooth((t - first) / .12 + .3) if self.move_in != "none" else float(t >= first)
            a *= 1 - smooth((t - self.settled[1]) / max(.05, self.dur)) if self.move_out != "none" else 1
            h, w = img.shape[:2]
            out[y:y + h, x:x + w] += img[:H - y, :W - x] * a
        for u, s in zip(self.units, states):
            if s is None or s[3] <= 0:
                continue
            dx, dy, z, alpha, blur, clip = s
            img = u["img"]
            h, w = img.shape[:2]
            cx, cy = P + u["x"] + w / 2 + dx * px, P + u["y"] + h / 2 + dy * px
            grow = 3 * blur * px + 2
            x0, y0 = int(max(0, cx - w / 2 * z - grow)), int(max(0, cy - h / 2 * z - grow))
            x1, y1 = int(min(W, cx + w / 2 * z + grow + 1)), int(min(H, cy + h / 2 * z + grow + 1))
            if clip:
                y0, y1 = max(y0, int(P + u["clip"][0])), min(y1, int(P + u["clip"][1]))
            if x1 <= x0 or y1 <= y0:
                continue
            m = np.float32([[z, 0, cx - z * w / 2 - x0 + (z - 1) / 2], [0, z, cy - z * h / 2 - y0 + (z - 1) / 2]])
            r = cv2.warpAffine(img, m, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA if z < .5 else cv2.INTER_LINEAR)
            if blur * px > .4:
                r = cv2.GaussianBlur(r, (0, 0), blur * px)
            r = r * alpha
            dst = out[y0:y1, x0:x1]
            dst *= 1 - r[..., 3:]
            dst += r
        return out
