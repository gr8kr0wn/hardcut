"""Colour that depends on what is in the picture: match two shots, correct one, or change a single colour."""
import json
import math
from functools import lru_cache

import cv2
import numpy as np

from .fx import clamp
from .media import HardcutError, read_frames
from .text import colour as rgba

WARM = ("red", "orange", "yellow", "pink")                                # names whose hues run into skin
LUMA = np.float32([.2126, .7152, .0722])
# hue in degrees of OKLCh, and how strong a clean example of it is
HUES = {"red": (27, .2), "orange": (55, .17), "yellow": (103, .18), "green": (142, .2), "cyan": (200, .13), "blue": (262, .2),
        "purple": (302, .2), "pink": (352, .2), "skin": (52, .09)}


def sample(info, start, seconds, size=(192, 108), count=8):
    """A few small frames spread over a shot, as float RGB rows."""
    out = []
    for i in range(count):
        t = start + seconds * (i + .5) / count
        out.append(next(read_frames(info, min(t, max(0, info["duration"] - .1)), 1, size, 24)).reshape(-1, 3))
    return np.concatenate(out).astype(np.float32) / 255


def _lut(img, curves):
    return cv2.LUT(img, np.clip(np.stack(curves, -1)[None] * 255 + .5, 0, 255).astype(np.uint8))


def auto(px, strength=1.0):
    """Correct a shot: black and white points, white balance, brightness. It stops well short of flattening a mood."""
    y = px @ LUMA
    lo, hi = np.percentile(px.min(1), 1), np.percentile(px.max(1), 99.3)
    lo, hi = min(lo, .1) * .85, max(hi, .72)
    hi = hi + (1 - hi) * (.15 + .5 * float(_smooth((.3 - np.percentile(y, 55)) / .2)))
    c = np.clip((px - lo) / (hi - lo), 0, 1)
    use = c[(c.max(1) < .97) & (c.max(1) > .06)]
    gains = np.ones(3)
    if len(use) > 200:
        m = np.power(np.power(use, 6).mean(0), 1 / 6)                       # brighter parts say more about the light
        gains = np.clip(m.mean() / np.maximum(m, 1e-3), .8, 1.25) ** .75
    mid = float(np.percentile(np.clip(c * gains, 0, 1) @ LUMA, 55))
    gamma = clamp(math.log(.40) / math.log(clamp(mid, .02, .95)), .62, 1.3)
    night = float(_smooth((.3 - np.percentile(y, 55)) / .2))                 # a dark scene is usually dark on purpose
    gamma = 1 + (gamma - 1) * (.6 - .42 * night)
    x = np.arange(256) / 255
    curves = [x + (np.clip((x - lo) / (hi - lo) * g, 0, 1) ** gamma - x) * strength for g in gains]
    return lambda img: _lut(img, curves)


def _root(m):
    w, v = np.linalg.eigh(m)
    return v @ np.diag(np.sqrt(np.maximum(w, 1e-8))) @ v.T


def match(a, b, strength=.85):
    """Make pixels like `a` sit like pixels `b`: first the brightness curve, then the balance of colours."""
    q = [1, 8, 25, 50, 75, 92, 99]
    ya, yb = np.percentile(a @ LUMA, q), np.percentile(b @ LUMA, q)
    xs, ys = [0.0], [0.0]
    for p, r in zip(ya, yb):
        if p - xs[-1] < .012:
            continue
        slope = clamp((r - ys[-1]) / (p - xs[-1]), .35, 2.6)
        ys.append(min(1, ys[-1] + slope * (p - xs[-1])))
        xs.append(float(p))
    if xs[-1] < .995:
        xs.append(1.0)
        ys.append(max(ys[-1], min(1.0, ys[-1] + (1 - xs[-2]) * 1.0)))
    grid = np.arange(256) / 255
    curve = np.convolve(np.pad(np.interp(grid, xs, ys), 8, "edge"), np.ones(17) / 17, "valid")
    c = np.stack([np.interp(a[:, i], grid, curve) for i in range(3)], 1)
    ca, cb = np.cov(c.T) + np.eye(3) * 4e-4, np.cov(b.T) + np.eye(3) * 4e-4
    r = _root(ca)
    ri = np.linalg.inv(r)
    m = ri @ _root(r @ cb @ r) @ ri                                          # the smallest move from one spread to the other
    w, v = np.linalg.eigh((m + m.T) / 2)
    m = v @ np.diag(np.clip(w, .6, 1.6)) @ v.T
    m = np.eye(3) + (m - np.eye(3)) * strength
    move = c.mean(0) + np.clip(b.mean(0) - c.mean(0), -.2, .2) * strength - m @ c.mean(0)
    curves = [grid + (curve - grid) * strength] * 3
    full = np.float32(np.hstack([m, move[:, None] * 255]))
    return lambda img: cv2.transform(_lut(img, curves), full)


# --- one colour at a time ---

def _to_lab(c):
    c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    lms = np.cbrt(c @ np.array([[.4122214708, .2119034982, .0883024619], [.5363325363, .6806995451, .2817188376],
                                [.0514459929, .1073969566, .6299787005]]))
    return lms @ np.array([[.2104542553, 1.9779984951, .0259040371], [.7936177850, -2.4285922050, .7827717662],
                           [-.0040720468, .4505937099, -.8086757660]])


def _to_rgb(x):
    lms = (x @ np.array([[1, 1, 1], [.3963377774, -.1055613458, -.0894841775], [.2158037573, -.0638541728, -1.2914855480]])) ** 3
    c = lms @ np.array([[4.0767416621, -1.2684380046, -.0041960863], [-3.3077115913, 2.6097574011, -.7034186147],
                        [.2309699292, -.3413193965, 1.7076147010]])
    c = np.maximum(c, 0)
    return np.where(c > .0031308, 1.055 * c ** (1 / 2.4) - .055, c * 12.92)


def lch(hexed, name):
    x = _to_lab(np.array(rgba(hexed, name)[:3])[None])[0]
    return x[0], math.hypot(x[1], x[2]), math.degrees(math.atan2(x[2], x[1])) % 360


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _weight(h, c, hue, width, soft):
    d = np.abs((h - hue + 180) % 360 - 180)
    return _smooth((width + soft - d) / soft) * _smooth((c - .018) / .035)


def check(rules, name):
    """Read the plan's list of colour rules and complain early."""
    rules = [rules] if isinstance(rules, dict) else rules
    if not isinstance(rules, list) or not rules or not all(isinstance(r, dict) for r in rules):
        raise HardcutError(f"{name}: colors is a list, such as [{{\"pick\": \"red\", \"to\": \"#2060ff\"}}].")
    out = []
    for r in rules:
        r = dict(r)
        bad = set(r) - {"pick", "keep", "to", "hue", "saturation", "light", "range", "soft", "protect_skin"}
        if bad or ("pick" in r) == ("keep" in r):
            raise HardcutError(f"{name}: a colour rule has pick or keep, then to, hue, saturation, light, range, soft or protect_skin"
                               + (f"; not {', '.join(sorted(bad))}." if bad else "."))
        who = r.get("pick", r.get("keep"))
        for one in who if isinstance(who, list) else [who]:
            if one not in HUES and not (isinstance(one, str) and one.startswith("#")):
                raise HardcutError(f"{name}: pick a colour by name ({', '.join(HUES)}) or as #rrggbb; got {one!r}")
            if one not in HUES and lch(one, name)[1] < .03:
                raise HardcutError(f"{name}: {one} is nearly grey, so it cannot be picked by its colour.")
        if "to" in r:
            lch(r["to"], name)
        if "pick" in r and not set(r) & {"to", "hue", "saturation", "light"}:
            raise HardcutError(f"{name}: say what to do with it: to, hue, saturation or light.")
        out.append(r)
    return json.dumps(out, sort_keys=True)


def _apply(rgb, rules):
    lab = _to_lab(rgb)
    for r in rules:
        L, c = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
        h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
        who = r.get("pick", r.get("keep"))
        w, first = np.zeros_like(L), None
        for one in who if isinstance(who, list) else [who]:
            hue, strong = HUES[one] if one in HUES else lch(one, "")[2:0:-1]
            first = first or (hue, strong, lch(one, "")[0] if one not in HUES else None)
            one_w = _weight(h, c, hue, float(r.get("range", 20 if one in ("skin", "red") else 24)), float(r.get("soft", 16)))
            if one == "skin":
                one_w = one_w * _smooth((L - .18) / .15) * _smooth((.2 - c) / .05)
            w = np.maximum(w, one_w)
        if r.get("protect_skin", any(one in WARM for one in (who if isinstance(who, list) else [who]))):
            w = w * (1 - _weight(h, c, 52, 18, 12) * _smooth((L - .18) / .15) * _smooth((.17 - c) / .05))
        if "keep" in r:
            lab = np.stack([L, lab[..., 1] * w, lab[..., 2] * w], -1)
            continue
        nh, nc, nl = h, c, L
        if "to" in r:
            tl, tc, th = lch(r["to"], "")
            off = (h - first[0] + 180) % 360 - 180
            nh = th + off * .5                                              # keep some of the variety it had
            nc = c * clamp(tc / max(first[1], .03), 0, 2.5)
            if first[2] is not None:
                nl = L + (tl - first[2]) * .8 * _smooth(L / .35)
        nh = nh + float(r.get("hue", 0))
        nc = nc * float(r.get("saturation", 1))
        nl = nl * (1 + .5 * float(r.get("light", 0)))
        a = np.radians(nh)
        new = np.stack([np.clip(nl, 0, 1), nc * np.cos(a), nc * np.sin(a)], -1)
        lab = lab + (new - lab) * w[..., None]
    return np.clip(_to_rgb(lab), 0, 1)


@lru_cache(3)
def table(rules):
    """Every 8-bit colour after the rules, packed for one lookup a pixel."""
    n = 86                                                                  # worked out every third value, then filled in
    g = np.arange(n) * 3 / 255
    r, gr, b = np.meshgrid(g, g, g, indexing="ij")
    t = _apply(np.stack([r, gr, b], -1), json.loads(rules)).astype(np.float32) * 255
    at = np.arange(256) / 3
    lo = np.minimum(at.astype(int), n - 2)
    u = (at - lo).astype(np.float32)
    t = t[lo] * (1 - u)[:, None, None, None] + t[lo + 1] * u[:, None, None, None]
    t = t[:, lo] * (1 - u)[None, :, None, None] + t[:, lo + 1] * u[None, :, None, None]
    out = np.zeros((256, 256, 256), np.uint32)
    for i in range(256):
        c = (t[i][:, lo] * (1 - u)[None, :, None] + t[i][:, lo + 1] * u[None, :, None] + .5).astype(np.uint32)       # green, blue
        out[:, :, i] = (c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16).T
    return out.ravel()


def recolour(img, rules):
    px = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)).view(np.uint32)[..., 0] & 0xFFFFFF
    return np.ascontiguousarray(np.ascontiguousarray(table(rules)[px]).view(np.uint8).reshape(*img.shape[:2], 4)[..., :3])
