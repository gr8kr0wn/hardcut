"""Image primitives. Every function takes and returns uint8 RGB frames."""
import math
from functools import lru_cache

import cv2
import numpy as np


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x, p=3):
    return 1 - (1 - clamp(x)) ** p


def overshoot(x, amount=0.12, cycles=1.25, decay=5.0):
    """0 -> 1 with a damped bounce past 1."""
    if x <= 0:
        return 0.0
    return 1 - math.exp(-decay * x) * (math.cos(2 * math.pi * cycles * x) + amount * math.sin(2 * math.pi * cycles * x))


def noise1(t, seed=0):
    """Smooth 1-D noise in -1..1."""
    i = math.floor(t)
    f = t - i
    f = f * f * f * (f * (f * 6 - 15) + 10)

    def r(k):
        return (math.sin((k * 127.1 + seed * 311.7) * 1.0) * 43758.5453 % 1) * 2 - 1
    return r(i) * (1 - f) + r(i + 1) * f


class Pose:
    """A virtual camera: zoom, roll in degrees, and shift as a fraction of the frame."""
    __slots__ = ("z", "r", "x", "y")

    def __init__(self, z=1.0, r=0.0, x=0.0, y=0.0):
        self.z, self.r, self.x, self.y = z, r, x, y

    def matrix(self, w, h, cx=.5, cy=.5):
        a = math.radians(self.r)
        c, s = math.cos(a) * self.z, math.sin(a) * self.z
        px, py = w * cx - .5, h * cy - .5
        return np.float32([[c, -s, px - c * px + s * py + self.x * w], [s, c, py - s * px - c * py + self.y * h]])


def warp(img, m):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def shoot(img, p0, p1, centre=(.5, .5)):
    """Render the frame as a camera moving from p0 to p1 while the shutter is open.

    Real motion blur, not a filter: the frame is averaged along the path. Two nested passes give
    n*n samples for the price of 2n, which holds for a whip pan that crosses the frame.
    """
    h, w = img.shape[:2]
    cx, cy = centre
    m0, m1 = p0.matrix(w, h, cx, cy), p1.matrix(w, h, cx, cy)
    corners = np.float32([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]]).T
    travel = float(np.abs((m1 - m0) @ corners).max())
    mid = Pose(math.sqrt(p0.z * p1.z), (p0.r + p1.r) / 2, (p0.x + p1.x) / 2, (p0.y + p1.y) / 2)
    if travel < 1.5:
        return warp(img, mid.matrix(w, h, cx, cy))
    if abs(p1.z / p0.z - 1) < 1e-3 and abs(p1.r - p0.r) < 1e-3 and min(abs(p1.x - p0.x) * w, abs(p1.y - p0.y) * h) < 1:
        out = warp(img, mid.matrix(w, h, cx, cy))               # straight pan: a box blur is exact and instant
        k = (max(1, int(abs(p1.x - p0.x) * w) | 1), max(1, int(abs(p1.y - p0.y) * h) | 1))
        return cv2.blur(out, k, borderType=cv2.BORDER_REFLECT_101)
    n = int(clamp(math.ceil(math.sqrt(travel / 2.5)), 3, 12))
    lz, dr, dx, dy = math.log(p1.z / p0.z), p1.r - p0.r, p1.x - p0.x, p1.y - p0.y

    def passes(src, base, span):
        acc = np.zeros(src.shape, np.float32)
        for i in range(n):
            f = ((i + .5) / n - .5) * span
            p = Pose(base.z * math.exp(lz * f), base.r + dr * f, base.x + dx * f, base.y + dy * f)
            cv2.accumulate(warp(src, p.matrix(w, h, cx, cy)), acc)
        return cv2.convertScaleAbs(acc, alpha=1 / n)
    return passes(passes(img, mid, 1 / n), Pose(), 1)


def split_rgb(img, dx, dy=0.0):
    """Pull red and blue apart by dx, dy pixels."""
    if abs(dx) < .3 and abs(dy) < .3:
        return img
    r, g, b = cv2.split(img)
    r = warp(r, np.float32([[1, 0, dx], [0, 1, dy]]))
    b = warp(b, np.float32([[1, 0, -dx], [0, 1, -dy]]))
    return cv2.merge([r, g, b])


def gain(img, g):
    return cv2.convertScaleAbs(img, alpha=g)


def mix(a, b, t):
    if t <= 0:
        return a
    if t >= 1:
        return b
    return cv2.addWeighted(a, 1 - t, b, t, 0)


def mask_mix(a, b, m):
    """m: float32 HxW, 0 keeps a, 1 shows b."""
    return cv2.blendLinear(a, b, 1 - m + 1e-6, m + 1e-6)


def screen(a, b):
    return 255 - cv2.multiply(255 - a, 255 - b, scale=1 / 255)


def bloom(img, thresh, amount, radius=.03, tint=(1, 1, 1)):
    """Glow from highlights only, blurred at quarter size."""
    h, w = img.shape[:2]
    s = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    luma = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
    keep = np.clip((np.arange(256) - thresh) / max(1, 255 - thresh), 0, 1)
    s = cv2.multiply(s, cv2.merge([cv2.LUT(luma, (keep * 255).astype(np.uint8))] * 3), scale=1 / 255)
    s = cv2.GaussianBlur(s, (0, 0), max(1, w / 4 * radius))
    s = cv2.multiply(s, (tint[0] * amount, tint[1] * amount, tint[2] * amount, 0))
    return screen(img, cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR))


@lru_cache(8)
def clouds(w, h, seed, base=3, octaves=5):
    """Fractal noise, 0..1, flattened so any threshold t covers a share t of the frame."""
    rng = np.random.default_rng(seed)
    acc, amp = np.zeros((h, w), np.float32), 1.0
    for o in range(octaves):
        k = base * 2 ** o
        g = rng.random((max(2, round(k * h / w)) + 2, k + 2), np.float32)
        acc += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        amp *= .5
    s = np.sort(acc[::4, ::4].ravel())
    return np.interp(acc, s, np.linspace(0, 1, len(s))).astype(np.float32)


@lru_cache(4)
def radial(w, h):
    """x, y in units of half-height, and radius."""
    x = ((np.arange(w, dtype=np.float32) - w / 2 + .5) / (h / 2))[None].repeat(h, 0)
    y = ((np.arange(h, dtype=np.float32) - h / 2 + .5) / (h / 2))[:, None].repeat(w, 1)
    return x, y, np.sqrt(x * x + y * y)


def lens(img, k):
    """Bulge (k > 0) or pinch (k < 0), with colour fringing at the edge like cheap glass."""
    h, w = img.shape[:2]
    x, y, r = radial(w, h)
    out = []
    for i, ch in enumerate(cv2.split(img)):
        kk = k * (1 + (i - 1) * .06)
        f = 1 / (1 + kk * r * r) if kk > 0 else 1 - kk * r * r
        out.append(cv2.remap(ch, (x * f + w / h) * h / 2 - .5, (y * f + 1) * h / 2 - .5, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101))
    return cv2.merge(out)


@lru_cache(2)
def _grain(w, h):
    rng, out = np.random.default_rng(7), []
    for _ in range(6):
        g = cv2.GaussianBlur(rng.normal(0, 1, (h + 64, w + 64)).astype(np.float32), (0, 0), max(.6, h / 1500))
        out.append(np.clip(g / g.std() * 32 + 128, 0, 255).astype(np.uint8))
    return out


def grain(img, k, amount):
    """Monochrome film grain, strongest in the midtones. A new pattern every frame."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(k)
    g = _grain(w, h)[k % 6]
    oy, ox = rng.integers(0, 64, 2)
    g = g[oy:oy + h, ox:ox + w]
    if rng.random() < .5:
        g = g[:, ::-1]
    x = np.arange(256) / 255
    weight = ((.35 + 2.6 * x * (1 - x)) * 255 / 1.05).clip(0, 255).astype(np.uint8)
    y = cv2.LUT(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), weight)
    d = cv2.multiply(g.astype(np.int16) - 128, y.astype(np.int16), scale=amount / 255)
    return cv2.add(img, cv2.merge([d, d, d]), dtype=cv2.CV_8U)


@lru_cache(4)
def _vig(w, h, amount):
    _, _, r = radial(w, h)
    return cv2.merge([np.clip(1 - amount * np.clip(r / math.hypot(w / h, 1), 0, 1) ** 2.4, 0, 1).astype(np.float32)] * 3)


def vignette(img, amount):
    return cv2.multiply(img, _vig(img.shape[1], img.shape[0], amount), dtype=cv2.CV_8U)


def tape(img, k, amount=1.0):
    """VHS transport: line jitter, a tracking band and smeared colour."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(k + 99)
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    s = cv2.blur(ycc, (max(1, int(w * .014 * amount)) | 1, 1))
    ycc[..., 1:] = s[..., 1:]
    img = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    rows = np.arange(h, dtype=np.float32)
    off = cv2.GaussianBlur(rng.normal(0, 1, (h, 1)).astype(np.float32), (1, 7), 1.2).ravel()
    off = off * w * .0016 * amount
    for band in range(2):
        c = ((k * .043 + band * .53) % 1.2 - .1) * h
        off += np.exp(-((rows - c) / (h * .035)) ** 2) * w * .05 * amount * (.6 + .4 * rng.random())
    mx = (np.arange(w, dtype=np.float32)[None] + off[:, None]).astype(np.float32)
    img = cv2.remap(img, mx, rows[:, None].repeat(w, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for band in range(2):
        c = int(((k * .043 + band * .53) % 1.2 - .1) * h)
        for y in range(max(0, c - h // 40), min(h, c + h // 40), 2):
            x = int(rng.integers(0, w))
            img[y:y + 2, x:x + int(rng.integers(w // 60, w // 7))] = 225
    return img


# --- time ------------------------------------------------------------------------------------------

class Retimer:
    """Sample frames at any fractional position: optical flow when slow, a real shutter when fast."""

    def __init__(self, frames, mode="flow"):
        self.f, self.mode, self.key = frames, mode, None
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def _flows(self, i):
        if self.key != i:
            a, b = self.f[i], self.f[i + 1]
            h, w = a.shape[:2]
            s = max(1, round(w / 960))
            ga, gb = (cv2.cvtColor(cv2.resize(x, (w // s, h // s), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                      for x in (a, b))
            fwd, back = self.dis.calc(ga, gb, None), self.dis.calc(gb, ga, None)
            hh, ww = ga.shape
            gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
            chk = cv2.remap(back, gx + fwd[..., 0], gy + fwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            err = np.linalg.norm(fwd + chk, axis=2)
            trust = cv2.GaussianBlur((err < 1.5 + .05 * np.linalg.norm(fwd, axis=2)).astype(np.float32), (0, 0), 3)
            up = [cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR) for x in (fwd, back, trust)]
            self.grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self.fwd, self.back, self.trust, self.key = up[0] * s, up[1] * s, up[2], i
        return self.fwd, self.back, self.trust

    def at(self, pos, speed):
        """pos in source frames, speed in source frames per output frame."""
        last = len(self.f) - 1
        pos, speed = clamp(pos, 0, last), abs(speed)
        if speed > 1.3 and self.mode != "none":                 # fast: average what the shutter would have seen
            a, b = int(pos), min(last, int(pos + speed * .6))
            if b > a:
                acc = np.zeros(self.f[a].shape, np.float32)
                for i in range(a, b + 1):
                    cv2.accumulate(self.f[i], acc)
                return cv2.convertScaleAbs(acc, alpha=1 / (b - a + 1))
        i = min(int(pos), last)
        t = pos - i
        if self.mode == "none" or t < .02 or i >= last:
            return np.array(self.f[i])
        if t > .98:
            return np.array(self.f[i + 1])
        a, b = self.f[i], self.f[i + 1]
        plain = cv2.addWeighted(a, 1 - t, b, t, 0)
        if self.mode == "blend":
            return plain
        if float(cv2.absdiff(a[::8, ::8], b[::8, ::8]).mean()) > 45:    # a cut inside the clip: do not morph across it
            return np.array(a if t < .5 else b)
        fwd, back, trust = self._flows(i)
        gx, gy = self.grid
        wa = cv2.remap(a, gx - t * fwd[..., 0], gy - t * fwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.remap(b, gx - (1 - t) * back[..., 0], gy - (1 - t) * back[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
        return mask_mix(plain, cv2.addWeighted(wa, 1 - t, wb, t, 0), trust)
