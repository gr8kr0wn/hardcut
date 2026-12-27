"""The colourist's bench: wheels, curves, LUT files, glow from the highlights, and air that bends the picture."""
import os
from functools import lru_cache

import cv2
import numpy as np

from .keys import Track
from .media import HardcutError
from .text import colour as parse

RANGES = ("shadows", "midtones", "highlights")
LUMA = np.float32([.2126, .7152, .0722])


def _step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _fields(v, known, name, short=None):
    if not isinstance(v, dict):
        if short is None:
            raise HardcutError(f"{name} is an object with {', '.join(known)}.")
        v = {short: v}
    if set(v) - set(known):
        raise HardcutError(f"{name} has no setting {', '.join(sorted(set(v) - set(known)))}. Known: {', '.join(known)}.")
    return v


def _num(v, lo, hi, name):
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi:
        raise HardcutError(f"{name} is a number from {lo:g} to {hi:g}; got {v!r}")
    return float(v)


def _wheels(v, name):
    """Three curves over 0..1. Pure black and white never move, so a tint cannot fog the picture."""
    x = np.arange(256) / 255
    guard = _step(x / .1) * _step((1 - x) / .06)
    weight = {"shadows": (1 - x) ** 2.2 * _step(x / .1), "midtones": 4 * x * (1 - x) * guard, "highlights": x ** 1.8 * _step((1 - x) / .06)}
    out = np.stack([x] * 3)
    for k, one in _fields(v, RANGES, f"{name} wheels").items():
        one = _fields(one, ("color", "strength", "light"), f"{name} {k}", "color")
        push = np.zeros(3)
        if one.get("color"):
            c = np.array(parse(one["color"], f"{name} {k}")[:3], float)
            c = c - c @ LUMA
            top = np.abs(c).max()
            push = c / top * .16 * _num(one.get("strength", .5), 0, 1, f"{name} {k} strength") if top > .02 else push
        push = push + _num(one.get("light", 0), -1, 1, f"{name} {k} light") * .3
        out += push[:, None] * weight[k]
    return np.maximum.accumulate(np.clip(out, 0, 1), 1)


def _through(points, name):
    """A smooth curve through the points that never overshoots between them."""
    ok = isinstance(points, list) and len(points) >= 2 and all(
        isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(q, (int, float)) and 0 <= q <= 1 for q in p) for p in points)
    if not ok or any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise HardcutError(f"{name} is two or more points [in, out] from 0 to 1, from left to right, such as [[0, 0.03], [0.3, 0.22], [1, 0.97]].")
    px, py = np.array(points, float).T
    h, d = np.diff(px), np.diff(py) / np.diff(px)
    m = np.concatenate([d[:1], np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / np.where(d[:-1] + d[1:] == 0, 1, d[:-1] + d[1:]), 0), d[-1:]])
    x = np.clip(np.arange(256) / 255, px[0], px[-1])
    i = np.clip(np.searchsorted(px, x, "right") - 1, 0, len(d) - 1)
    t = (x - px[i]) / h[i]
    return np.clip((2 * t ** 3 - 3 * t ** 2 + 1) * py[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i]
                   + (3 * t ** 2 - 2 * t ** 3) * py[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1], 0, 1)


def _curves(v, name):
    if isinstance(v, list):
        v = {"all": v}
    v = _fields(v, ("all", "red", "green", "blue"), f"{name} curve")
    straight = np.arange(256) / 255
    every = _through(v["all"], f"{name} curve") if "all" in v else straight
    return np.stack([np.interp(every, straight, _through(v[c], f"{name} {c} curve")) if c in v else every for c in ("red", "green", "blue")])


@lru_cache(3)
def cube(path, stamp):
    """A .cube file, spread over every 8-bit colour."""
    size, one, lo, hi, rows = 0, False, [0, 0, 0], [1, 1, 1], []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                w = line.split("#")[0].split()
                if not w:
                    continue
                if w[0] in ("LUT_3D_SIZE", "LUT_1D_SIZE"):
                    size, one = int(w[1]), w[0] == "LUT_1D_SIZE"
                elif w[0] in ("DOMAIN_MIN", "DOMAIN_MAX"):
                    (lo if w[0] == "DOMAIN_MIN" else hi)[:] = map(float, w[1:4])
                elif w[0][0] in "-.0123456789":
                    rows.append([float(q) for q in w[:3]])
        t = np.array(rows, np.float32)
        if size < 2 or t.shape != ((size if one else size ** 3), 3) or min(b - a for a, b in zip(lo, hi)) <= 0:
            raise ValueError("size")
    except (OSError, ValueError, IndexError):
        raise HardcutError(f"{path} is not a LUT I can read. It must be a .cube file.") from None
    at = [np.clip((np.arange(256) / 255 - a) / (b - a), 0, 1) * (size - 1) for a, b in zip(lo, hi)]
    if one:
        t = np.stack([np.interp(at[c], np.arange(size), t[:, c]) for c in range(3)], -1)
        t = np.clip(t * 255 + .5, 0, 255).astype(np.uint32)
        b, g, r = np.ix_(t[:, 2], t[:, 1], t[:, 0])
        return (r | g << 8 | b << 16).ravel()
    t = t.reshape(size, size, size, 3) * 255                                # blue, green, red
    n = [np.minimum(a.astype(int), size - 2) for a in at]
    u = [(a - i).astype(np.float32) for a, i in zip(at, n)]
    t = t[:, n[1]] * (1 - u[1])[None, :, None, None] + t[:, n[1] + 1] * u[1][None, :, None, None]
    t = t[:, :, n[0]] * (1 - u[0])[None, None, :, None] + t[:, :, n[0] + 1] * u[0][None, None, :, None]
    out = np.zeros((256, 256, 256), np.uint32)
    for i in range(256):
        c = np.clip(t[n[2][i]] * (1 - u[2][i]) + t[n[2][i] + 1] * u[2][i] + .5, 0, 255).astype(np.uint32)
        out[i] = c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16
    return out.ravel()


@lru_cache(64)
def _grid(seed, z, rows, cols):
    return np.random.default_rng([seed, z & 0xffffffff]).uniform(-1, 1, (rows, cols, 2)).astype(np.float32)


def field(w, h, size, seed, z):
    """Slow turbulence: two numbers a pixel, about -1 to 1, that drift smoothly as z grows."""
    out = 0
    for o, amp in ((0, .68), (1, .32)):
        cell = max(4.0, size * min(w, h) / 2 ** o)
        rows, cols = int(h / cell) + 4, int(w / cell) + 4
        zz = z * (1 + .7 * o)
        i = int(np.floor(zz))
        u = float(_step(zz - i))
        g = _grid(seed * 2 + o, i, rows, cols) * (1 - u) + _grid(seed * 2 + o, i + 1, rows, cols) * u
        m = np.float32([[1 / cell, 0, 1.5], [0, 1 / cell, 1.5]])
        # worked out at quarter size: it is smooth
        q = (w // 4 + 2, h // 4 + 2)
        m[:, :2] *= 4
        s = cv2.warpAffine(cv2.resize(g, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC), np.float32([[8 * m[0, 0], 0, 8 * m[0, 2]], [0, 8 * m[1, 1], 8 * m[1, 2]]]),
                           q, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        out = out + s * amp
    big = cv2.warpAffine(out, np.float32([[.25, 0, 0], [0, .25, 0]]), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return big


@lru_cache(2)
def _pinned(w, h):
    """1 in the picture, 0 at its border: nothing from outside the frame may bend in."""
    x = np.minimum(np.arange(w) + .5, w - .5 - np.arange(w)) / (.06 * min(w, h))
    y = np.minimum(np.arange(h) + .5, h - .5 - np.arange(h)) / (.06 * min(w, h))
    return (_step(x)[None] * _step(y)[:, None]).astype(np.float32)[..., None]


@lru_cache(2)
def _where(w, h):
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return np.dstack([x, y])


class Grade:
    """Everything of this file that one clip or layer asks for."""

    def __init__(self, d, name, resolve, kw, glow=True):
        self.curves = None
        for key, make in (("wheels", _wheels), ("curve", _curves)):
            if d.get(key):
                c = make(d[key], name)
                self.curves = c if self.curves is None else np.stack([np.interp(self.curves[i], np.arange(256) / 255, c[i]) for i in range(3)])
        if self.curves is not None:
            self.curves = np.clip(self.curves.T[None] * 255 + .5, 0, 255).astype(np.uint8)
        self.lut = self.glow = self.displace = None
        if d.get("lut"):
            v = _fields(d["lut"], ("src", "strength"), f"{name} lut", "src")
            path = resolve(v.get("src", ""))
            if not str(path).lower().endswith(".cube"):
                raise HardcutError(f"{name}: lut takes a .cube file; got {v.get('src')!r}")
            if not os.path.isfile(path):
                raise HardcutError(f"No such file: {path}")
            self.lut = path, os.path.getmtime(path), _num(v.get("strength", 1), 0, 1, f"{name} lut strength")
            cube(*self.lut[:2])                                             # say now if it cannot be read
        if glow and d.get("glow"):
            v = d["glow"] if isinstance(d["glow"], dict) and "sound" not in d["glow"] and "wiggle" not in d["glow"] else {"amount": d["glow"]}
            v = _fields(v, ("amount", "threshold", "radius", "color"), f"{name} glow")
            c = np.float32(parse(v.get("color", "#ffffff"), f"{name} glow")[:3])
            self.glow = (Track(v.get("amount", .6), f"{name} glow", 0, 3, **kw), _num(v.get("threshold", .6), 0, 1, f"{name} glow threshold"),
                         _num(v.get("radius", .035), .002, .3, f"{name} glow radius"), c / max(float(c.max()), 1e-3))
        if d.get("displace"):
            v = d["displace"] if isinstance(d["displace"], dict) and "sound" not in d["displace"] and "wiggle" not in d["displace"] else {"amount": d["displace"]}
            v = _fields(v, ("amount", "size", "speed", "seed"), f"{name} displace")
            self.displace = (Track(v.get("amount", .01), f"{name} displace", 0, .3, **kw), _num(v.get("size", .25), .02, 2, f"{name} displace size"),
                             _num(v.get("speed", 1), 0, 20, f"{name} displace speed"), int(v.get("seed", 1)))

    def __bool__(self):
        return self.curves is not None or bool(self.lut or self.glow or self.displace)

    def bend(self, img, t, at=(0, 0), frame=None, pin=True):
        """Push the pixels about. at and frame: where img sits, so that a layer bends in place."""
        if not self.displace:
            return img
        amount, size, speed, seed = self.displace
        a = amount(t)
        if a <= 1e-5:
            return img
        h, w = img.shape[:2]
        W, H = frame or (w, h)
        f = field(W, H, size, abs(seed), t * speed)
        if pin:
            f = f * _pinned(W, H)
        if frame:
            f = cv2.warpAffine(f, np.float32([[1, 0, at[0]], [0, 1, at[1]]]), (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        m = _where(w, h) + f * (a * min(W, H))
        return cv2.remap(img, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101 if pin else cv2.BORDER_CONSTANT)

    def colour(self, img):
        if self.curves is not None:
            img = cv2.LUT(img, self.curves)
        if self.lut:
            px = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)).view(np.uint32)[..., 0] & 0xFFFFFF
            out = np.ascontiguousarray(np.ascontiguousarray(cube(*self.lut[:2])[px]).view(np.uint8).reshape(*img.shape[:2], 4)[..., :3])
            img = cv2.addWeighted(img, 1 - self.lut[2], out, self.lut[2], 0) if self.lut[2] < 1 else out
        return img

    def shine(self, img, t):
        """Light spills out of the highlights: a tight core and a wide veil, added as light is."""
        if not self.glow:
            return img
        amount, edge, radius, c = self.glow
        a = amount(t)
        if a <= 1e-3:
            return img
        h, w = img.shape[:2]
        s = cv2.resize(img, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        s *= _step((s.max(-1) * .5 + s @ LUMA * .5 - edge + .12) / .24)[..., None].astype(np.float32)
        r = radius * min(w, h) / 4
        tight = cv2.GaussianBlur(s, (0, 0), max(.8, r * .3))
        q = cv2.resize(s, (max(4, s.shape[1] // 4), max(4, s.shape[0] // 4)), interpolation=cv2.INTER_AREA)
        wide = cv2.resize(cv2.GaussianBlur(q, (0, 0), max(.8, r * 1.4 / 4)), (s.shape[1], s.shape[0]), interpolation=cv2.INTER_CUBIC)
        g = np.clip((tight * .55 + wide * .9) * c * a, 0, 1)
        g = (cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR) * 255 + .5).astype(np.uint8)
        return 255 - cv2.multiply(255 - img, 255 - g, scale=1 / 255)
