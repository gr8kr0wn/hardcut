"""How far away everything is, from one flat picture: camera moves through a photo, and focus after the fact."""
import math

import cv2
import numpy as np

from . import vision
from .colour import _smooth as smooth
from .fx import clamp
from .media import HardcutError

MOVES = {"push": (0, 1, 0), "x": (-1, 1, 0), "y": (-1, 1, 0), "aperture": (0, 1, 0)}
PIVOT = .4


def maps(frames, every=1):
    """uint8 RGB (n, h, w, 3), small -> float32 nearness (n, h, w), 0 far to 1 near, steady over each shot."""
    n, h, w = frames.shape[:3]
    out = np.zeros((n, h, w), np.float32)
    for a, b in vision.split(frames):
        keys = sorted({*range(a, b, every), b - 1})
        raw = {}
        for k in keys:
            m = vision.nearness(np.ascontiguousarray(frames[k])).astype(np.float32)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
            if raw:                                         # the model has no fixed scale: hold it to the frame before
                p = raw[last][::4, ::4].ravel()
                q = m[::4, ::4].ravel()
                s, o = np.polyfit(q, p, 1)
                keep = np.abs(q * s + o - p) < 2 * np.median(np.abs(q * s + o - p)) + 1e-6
                s, o = np.polyfit(q[keep], p[keep], 1)
                if .5 < s < 2:
                    m = m * s + o
            raw[k], last = m, k
        every_one = [raw.get(k) for k in range(a, b)]
        grey = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames[a:b]]
        got = np.stack(vision.settle(every_one, [True] + [False] * (b - a - 1), grey, .7)) if b - a > 1 else np.stack(every_one)
        lo, hi = np.percentile(got[:: max(1, (b - a) // 12), ::4, ::4], [.5, 99.5])
        out[a:b] = np.clip((got - lo) / max(1e-6, hi - lo), 0, 1)
    return out


class Scene:
    """One frame with its depth, ready to be looked at from somewhere else."""

    def __init__(self, img, near, reach):
        """reach: the furthest, in pixels, that near and far will slide apart."""
        self.img = img
        h, w = img.shape[:2]
        u = min(h, w)
        d = cv2.resize(near, (w, h), interpolation=cv2.INTER_CUBIC)
        # pull soft depth edges onto the edges of the picture, then make them steep
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        r = max(2, int(u * .006))
        box = lambda x: cv2.blur(x, (2 * r + 1,) * 2)                                # noqa: E731
        mg, md = box(g), box(d)
        a = (box(g * d) - mg * md) / (box(g * g) - mg * mg + 1e-3)
        d = np.clip(box(a) * g + box(md - a * mg), 0, 1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
        hi, lo = cv2.dilate(d, k), cv2.erode(d, k)
        gap = hi - lo
        t = np.clip((d - lo) / np.maximum(gap, 1e-4), 0, 1)
        t = smooth((t - .5) * 2.4 + .5)
        d = np.where(gap > .05, lo + gap * t, d).astype(np.float32)
        # the mixed pixels on an outline go with the thing itself, never with the wall behind it
        e = max(1, int(round(u * .0028)))
        grown = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2))
        self.d = np.where(grown - d > .035, cv2.GaussianBlur(grown, (0, 0), .8), d).astype(np.float32)
        k3 = np.ones((5, 5), np.uint8)
        self.hi, self.lo = cv2.dilate(self.d, k3), cv2.erode(self.d, k3)
        self.reach = reach
        self.back = None
        if reach > 1:
            self._behind(int(clamp(reach * 1.15 + 4, 6, .14 * u)))

    def _behind(self, r):
        """What the near things hide, guessed from the far side of their edges."""
        h, w = self.d.shape
        z = 2 if min(h, w) > 500 else 1
        d = cv2.resize(self.d, (w // z, h // z), interpolation=cv2.INTER_AREA)
        img = cv2.resize(self.img, (w // z, h // z), interpolation=cv2.INTER_AREA).astype(np.float32)
        k = np.ones((2 * (r // z) + 1,) * 2, np.uint8)
        floor = cv2.blur(cv2.erode(d, k), (r // z | 1,) * 2)
        sure = np.exp(-(np.maximum(0, d - floor - .03) / .035) ** 2)
        sure = cv2.erode(sure.astype(np.float32), np.ones((3, 3), np.uint8))[..., None]
        # sums that shrink and grow back: every hole takes the colour of the nearest sure ground
        levels = [(img * sure, sure)]
        while min(levels[-1][0].shape[:2]) > 4:
            c, s = levels[-1]
            size = (max(1, c.shape[1] // 2), max(1, c.shape[0] // 2))
            levels.append((cv2.resize(c, size, interpolation=cv2.INTER_AREA), cv2.resize(s, size, interpolation=cv2.INTER_AREA)[..., None]))
        fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)
        for c, s in reversed(levels[:-1]):
            up = cv2.resize(fill, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
            m = np.clip(s * 1.5, 0, 1)
            fill = np.where(s > 1e-4, c / np.maximum(s, 1e-4), up) * m + up * (1 - m)
        self.back = cv2.resize(np.clip(fill, 0, 255), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        whole = cv2.resize(np.clip(1 - sure[..., 0], 0, 1), (w, h))[..., None]
        self.back = (self.img * (1 - whole) + self.back * whole).astype(np.uint8)      # untouched ground keeps its detail
        self.floor = cv2.resize(np.minimum(d, floor + .03), (w, h)).astype(np.float32)

    def view(self, push, x, y, zoom):
        """-> (picture, nearness) from a camera moved by push, x and y. zoom hides the borders."""
        h, w = self.d.shape
        u = min(h, w)
        if self.back is None or abs(push) + abs(x) + abs(y) < 1e-6:
            if zoom <= 1.0001:
                return self.img, self.d
            m = np.float32([[zoom, 0, (1 - zoom) * (w - 1) / 2], [0, zoom, (1 - zoom) * (h - 1) / 2]])
            return cv2.warpAffine(self.img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), \
                cv2.warpAffine(self.d, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        px, py = np.meshgrid(np.arange(w, dtype=np.float32) - (w - 1) / 2, np.arange(h, dtype=np.float32) - (h - 1) / 2)
        ax, ay = x * .16 * u, y * .16 * u

        def source(d):
            """Where a thing this near, seen at p now, sits in the picture."""
            z = 1 / (zoom * (1 + push * (.06 + .5 * d)))
            return (px * z - ax * (d - PIVOT) + (w - 1) / 2).astype(np.float32), (py * z - ay * (d - PIVOT) + (h - 1) / 2).astype(np.float32)
        look = lambda m, s, f=cv2.INTER_LINEAR: cv2.remap(m, s[0], s[1], f, borderMode=cv2.BORDER_REPLICATE)    # noqa: E731
        # walk from the camera into the scene until something is in the way
        n = int(clamp(self.reach / 1.5, 10, 44))
        hit = np.zeros((h, w), np.float32)
        open_, before = np.ones((h, w), bool), None
        for i in range(n + 1):
            d = 1 - i / n
            z = 1 / (zoom * (1 + push * (.06 + .5 * d)))                    # one distance at a time is a plain shift and scale
            m = np.float32([[z, 0, (w - 1) / 2 * (1 - z) - ax * (d - PIVOT)], [0, z, (h - 1) / 2 * (1 - z) - ay * (d - PIVOT)]])
            over = cv2.warpAffine(self.d, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) - d
            now = open_ & (over >= 0)
            if before is None:
                hit[now] = d
            else:
                f = np.clip(over / np.maximum(over - before, 1e-6), 0, 1)
                hit = np.where(now, d + f / n, hit)
            open_ &= ~now
            before = over
            if not open_.any():
                break
        lo, hi = hit - 1 / n, np.minimum(1, hit + 1 / n)                    # close in on the exact edge
        for _ in range(4):
            mid = (lo + hi) / 2
            inside = look(self.d, source(mid)) >= mid
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        hit = np.maximum(0, lo).astype(np.float32)
        s = source(hit)
        front, dn = look(self.img, s, cv2.INTER_CUBIC), look(self.d, s)
        hi, lo = look(self.hi, s), look(self.lo, s)
        gap = hi - lo
        # on the steep side of an edge there is nothing to see but a smear: show what lies behind instead
        wall = smooth(((hi - np.minimum(dn, hit)) / np.maximum(gap, 1e-4) - .12) / .3) * smooth((gap - .04) / .06)
        g = np.full((h, w), .2, np.float32)
        for _ in range(3):
            g = look(self.floor, source(g))
        back = look(self.back, source(g), cv2.INTER_CUBIC)
        wall = cv2.GaussianBlur(wall.astype(np.float32), (0, 0), .7)[..., None]
        out = front * (1 - wall) + back * wall
        return np.clip(out + .5, 0, 255).astype(np.uint8), (hit * (1 - wall[..., 0]) + g * wall[..., 0]).astype(np.float32)


def _disc(r):
    n = int(math.ceil(r))
    y, x = np.ogrid[-n:n + 1, -n:n + 1]
    k = np.clip(r + .5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return k / k.sum()


def _fill(img, keep):
    """The picture with everything outside `keep` guessed from what surrounds it."""
    h, w = keep.shape
    num, den = [img * keep[..., None]], [keep]
    while min(num[-1].shape[:2]) > 4:
        num.append(cv2.pyrDown(num[-1]))
        den.append(cv2.pyrDown(den[-1]))
    out = num[-1] / np.maximum(den[-1], 1e-3)[..., None]
    for n, d in zip(num[-2::-1], den[-2::-1]):
        up = cv2.resize(out, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR)
        t = np.clip(d * 2, 0, 1)[..., None]
        out = up * (1 - t) + n / np.maximum(d, 1e-3)[..., None] * t
    return out


def defocus(img, d, focus, aperture):
    """A lens focused on nearness `focus`. Near blur spills over its edge; far blur stays behind what is sharp."""
    h, w = d.shape
    top = aperture * .045 * min(h, w)
    if top < .6:
        return img
    z = 2 if min(h, w) > 500 else 1
    size = (w // z, h // z)
    lin = np.power(cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255, 2.2)
    lin = lin * (1 + 2.5 * np.clip(lin.max(-1, keepdims=True) - .55, 0, 1))            # lamps bloom into discs
    ds = cv2.resize(d, size, interpolation=cv2.INTER_AREA)
    off = ds - focus
    slack = .045
    far = np.clip((-off - slack) / .55, 0, 1)
    near = np.clip((off - slack) / .55, 0, 1)
    steps = [.0, .25, .5, .75, 1.0]

    def stack(src, weight, amount):
        """The picture blurred by a different disc at every pixel, mixed from a few fixed ones."""
        num, den = src * weight[..., None], weight
        layers = [(num, den)] + [(cv2.filter2D(num, -1, k), cv2.filter2D(den, -1, k)) for s in steps[1:] for k in [_disc(max(.6, s * top / z))]]
        q = amount * (len(steps) - 1)
        c, m = np.zeros_like(num), np.zeros_like(den)
        for i, (a, b) in enumerate(layers):
            t = np.clip(1 - np.abs(q - i), 0, 1)
            c += a * t[..., None]
            m += b * t
        return c, m
    ground = cv2.erode(np.clip((-off - slack * .4) / .05, 0, 1).astype(np.float32), np.ones((3, 3), np.uint8))                # only what is far may blur into the far
    c, m = stack(lin, ground, far)
    t = np.clip(far * top * 1.1, 0, 1)[..., None] * np.clip(m * 4, 0, 1)[..., None]
    behind = lin * (1 - t) + c / np.maximum(m, 1e-3)[..., None] * t
    if near.max() > .02:
        r = int(top / z) | 1
        spread = cv2.blur(cv2.dilate(near, np.ones((r, r), np.uint8)), (r, r))
        fore = np.clip((off - slack * .5) / .05, 0, 1).astype(np.float32)
        hide = cv2.dilate(fore, np.ones((7, 7), np.uint8))                    # what stands in front must not show through its own blur
        behind = behind + (_fill(behind, 1 - hide) - behind) * (hide * np.clip(spread * 4, 0, 1))[..., None]
        c, m = stack(lin, fore, np.maximum(near, spread))
        m = np.clip(m, 0, 1)[..., None]
        blurred = c + behind * (1 - m)
        use = np.clip(np.maximum(far, np.where(m[..., 0] > .01, np.maximum(near, spread * m[..., 0]), 0)) * top * 1.1, 0, 1)
    else:
        blurred, use = behind, np.clip(far * top * 1.1, 0, 1)
    blurred = np.power(np.clip(blurred, 0, 1), 1 / 2.2)
    blurred, use = cv2.resize(blurred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) * 255, cv2.resize(use.astype(np.float32), (w, h))[..., None]
    return np.clip(img * (1 - use) + blurred * use + .5, 0, 255).astype(np.uint8)


def at_point(d, p):
    h, w = d.shape
    x, y = int(clamp(p[0]) * (w - 1)), int(clamp(p[1]) * (h - 1))
    return float(np.median(d[max(0, y - 3):y + 4, max(0, x - 3):x + 4]))


def read(v, name):
    """Check a clip's depth settings. focus may name places in the picture instead of distances."""
    if not isinstance(v, dict) or set(v) - set(MOVES) - {"focus"} or not v:
        raise HardcutError(f"{name}: depth takes push, x, y, aperture and focus.")
    f = v.get("focus")
    point = lambda q: isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(c, (int, float)) and 0 <= c <= 1 for c in q)   # noqa: E731
    if f is None or isinstance(f, (int, float)):
        keys = [[0, .5 if f is None else float(f)]]
    elif isinstance(f, list) and point(f):
        keys = [[0, list(f)]]
    elif isinstance(f, list) and f and all(isinstance(k, list) and 2 <= len(k) <= 3 and (point(k[1]) or isinstance(k[1], (int, float))) for k in f):
        keys = f
    else:
        raise HardcutError(f"{name}: focus is a distance from 0 (far) to 1 (near), a place such as [0.4, 0.5], or keyframes of either.")
    if f is not None and "aperture" not in v:
        v = {**v, "aperture": .5}
    return {k: x for k, x in v.items() if k != "focus"}, keys
