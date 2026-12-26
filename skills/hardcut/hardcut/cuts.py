"""Transitions. fn(u, du, a, b, p, k): u runs 0..1 over the move and the cut sits at .5.

In butt mode `a` holds its last frame after the cut and `b` holds its first frame before it, so the
running time never changes. In overlap mode both clips are live for the whole move.
"""
import math

import cv2
import numpy as np

from .fx import (Pose, bloom, clamp, clouds, gain, lens, mask_mix, mix, noise1, overshoot, radial, screen, shoot,
                 smooth, split_rgb, warp)
from .registry import P, recipe

DIRS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def _run(u, power=3.0):
    """Leaving clip: 0 -> 1 accelerating. Arriving clip: -1 -> 0 decelerating. Speeds match at the cut."""
    return (2 * u) ** power if u < .5 else -((2 - 2 * u) ** power)


def _shutter(f, u, du, angle=.9):
    """Pose at shutter open and close, without ever crossing the cut."""
    lo, hi = (0, .5 - 1e-6) if u < .5 else (.5, 1)
    return f(clamp(u - du * angle / 2, lo, hi)), f(clamp(u + du * angle / 2, lo, hi))


@recipe("whip-pan", "cut", "Both shots are thrown sideways and meet inside the blur.",
        "Energy, a change of place, two shots that both move or are both static.",
        "Dialogue, or more than about two in a row.", sound="whoosh",
        frames=P(14, 6, 40, "length in frames"), travel=P(1.3, .5, 3, "how far the frame flies, in frame widths"),
        direction=P("left", choices=tuple(DIRS), help="way the picture moves"))
def whip_pan(u, du, a, b, p, k):
    dx, dy = DIRS[p["direction"]]

    def pose(v):
        d = _run(v) * p["travel"]
        return Pose(1 + .06 * (1 - abs(1 - 2 * v)), 0, d * dx, d * dy)
    return shoot(a if u < .5 else b, *_shutter(pose, u, du))


@recipe("crash-zoom", "cut", "Dive into the first shot and land in the second.",
        "Moving closer in story or scale: wide to detail, outside to inside.",
        "Shots with text near the edges.", sound="whoosh",
        frames=P(14, 6, 40, "length in frames"), depth=P(3.2, 1.5, 6, "zoom at the cut"),
        x=P(.5, 0, 1, "target across the frame"), y=P(.5, 0, 1, "target down the frame"))
def crash_zoom(u, du, a, b, p, k):
    lz = math.log(p["depth"])
    p0, p1 = _shutter(lambda v: Pose(math.exp(lz * _run(v, 2.6))), u, du)
    return shoot(a if u < .5 else b, p0, p1, (p["x"], p["y"]) if u < .5 else (.5, .5))


@recipe("barrel-roll", "cut", "The camera rolls out of one shot and into the next.",
        "Sport, skate, drone, dance. Matches a turning subject.", "Interviews and anything calm.", sound="whoosh",
        frames=P(16, 8, 40, "length in frames"), degrees=P(100, 30, 180, "roll on each side of the cut"),
        direction=P("cw", choices=("cw", "ccw"), help="roll direction"))
def barrel_roll(u, du, a, b, p, k):
    d = p["degrees"] * (1 if p["direction"] == "cw" else -1)
    return shoot(a if u < .5 else b,
                 *_shutter(lambda v: Pose(1 + .35 * math.sin(math.pi * v), _run(v, 2.6) * d), u, du))


@recipe("glitch-cut", "cut", "The signal breaks, both shots fight for the screen, the new one wins.",
        "Tech, crypto, hacking, a system failing, a reveal of something wrong.", "Warm or natural stories.",
        sound="glitch", frames=P(12, 4, 36, "length in frames"), amount=P(1, .2, 2, "damage"))
def glitch_cut(u, du, a, b, p, k):
    h, w = a.shape[:2]
    rng = np.random.default_rng(k // 2 * 13 + 5)            # hold each pattern for two frames, as real errors do
    power = (1 - abs(2 * u - 1)) ** .7 * p["amount"]
    base, other = (a, b) if u < .5 else (b, a)
    out = np.array(base)
    for _ in range(int(4 + 22 * power)):                    # displaced bands
        y, bh = int(rng.integers(0, h)), int(h * rng.choice([.008, .02, .05, .1]))
        src = other if rng.random() < .42 * power else base
        out[y:y + bh] = np.roll(src[y:y + bh], int(rng.normal(0, .09) * w * power), 1)
    q = max(8, h // 34)
    for _ in range(int(26 * power)):                        # macroblocks smeared from elsewhere
        bw, bh = q * int(rng.integers(2, 14)), q * int(rng.integers(1, 4))
        y, x = int(rng.integers(0, h - bh)) // q * q, int(rng.integers(0, w - bw)) // q * q
        sy, sx = int(rng.integers(0, h - bh)), int(rng.integers(0, w - bw))
        block = (other if rng.random() < .5 else base)[sy:sy + bh, sx:sx + bw]
        if rng.random() < .3:
            block = cv2.resize(cv2.resize(block, (max(1, bw // q), max(1, bh // q)), interpolation=cv2.INTER_AREA),
                               (bw, bh), interpolation=cv2.INTER_NEAREST)
        out[y:y + bh, x:x + bw] = block
    out = split_rgb(out, float(rng.choice([-1, 1]) * w * .013 * power), float(rng.normal(0, h * .002) * power))
    if rng.random() < .18 * power:
        out = 255 - out
    return out


@recipe("film-burn", "cut", "The film catches fire in the gate and burns through to the next shot.",
        "Time passing, memory, travel, music videos, ending a chapter.", "Clean product work.", sound="burn",
        frames=P(26, 12, 72, "length in frames"), seed=P(3, 0, 999, "burn pattern"))
def film_burn(u, du, a, b, p, k):
    h, w = a.shape[:2]
    s = (w // 4, h // 4)
    n = clouds(*s, int(p["seed"]), 2, 5)
    x = np.linspace(0, 1, s[0], dtype=np.float32)[None]
    side = x if u < .5 else 1 - x
    heat = 1 - abs(2 * u - 1)
    level = 2.1 * heat ** .85 - .62 + .07 * noise1(k * .55, 4) * heat - (.85 * side + .55 * n)
    # the fire runs from red at its lip to white where it is hottest
    out = [np.clip((level + e) / d, 0, 1) for e, d in ((.42, .5), (.2, .62), (-.02, .7))]
    fire = (cv2.merge([cv2.GaussianBlur(c * c * (3 - 2 * c), (0, 0), s[0] / 90) for c in out]) * 255).astype(np.uint8)
    base = gain(a if u < .5 else b, 1 + .5 * heat)
    return screen(base, cv2.resize(fire, (w, h), interpolation=cv2.INTER_CUBIC))


@recipe("flash-frame", "cut", "Exposure blows out for a blink and the new shot burns in.",
        "On a drum hit, a camera flash, a memory, trailers.",
        "Many in a row: more than three flashes a second can trigger seizures.", sound="impact",
        frames=P(10, 4, 30, "length in frames"), power=P(1, .3, 2, "brightness"))
def flash_frame(u, du, a, b, p, k):
    e = smooth(u * 2) ** 3 if u < .5 else (1 - clamp(u * 2 - 1)) ** 2.4
    img = bloom(a if u < .5 else b, 150 - 90 * e, 1.1 * e, .06, (1, .93, .84))
    img = gain(img, 1 + 5.5 * e * p["power"])
    return mix(img, np.full_like(img, (255, 250, 242)), clamp(e * p["power"] * 1.15 - .25))


@recipe("luma-melt", "cut", "The next shot grows out of the brightest parts of this one.",
        "Slow, beautiful work: weddings, travel, titles, fire, windows and sky.",
        "Flat, evenly lit shots, which just dissolve.", sound="riser", mode="overlap", sound_at=.75,
        frames=P(30, 12, 96, "length in frames"), softness=P(.22, .05, .6, "edge softness"),
        order=P("bright", choices=("bright", "dark"), help="what melts first"))
def luma_melt(u, du, a, b, p, k):
    h, w = a.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(a, (w // 4, h // 4), interpolation=cv2.INTER_AREA),
                                      cv2.COLOR_RGB2GRAY), (0, 0), w / 420)
    c = np.cumsum(np.bincount(g.ravel(), minlength=256)).astype(np.float32) / g.size    # rank, so dark shots work too
    y = cv2.LUT(g, c)
    if p["order"] == "bright":
        y = 1 - y
    y = .82 * y + .18 * clouds(w // 4, h // 4, 11, 4, 4)
    s = p["softness"]
    m = np.clip((smooth(u) * (1 + s) - y) / s, 0, 1)
    m = cv2.resize(m * m * (3 - 2 * m), (w, h), interpolation=cv2.INTER_LINEAR)
    edge = 4 * m * (1 - m)
    out = mask_mix(a, b, m.astype(np.float32))
    glow = (cv2.merge([edge * 62, edge * 44, edge * 26]) * math.sin(math.pi * u)).astype(np.uint8)
    return screen(out, glow)


@recipe("slice-push", "cut", "The frame splits into strips that slam past each other.",
        "Hype edits, sneaker and sport promos, a drop in the music.", "Faces in close-up mid-sentence.",
        sound="whoosh", mode="overlap",
        frames=P(16, 8, 48, "length in frames"), slices=P(6, 2, 16, "number of strips"),
        axis=P("vertical", choices=("vertical", "horizontal"), help="strip direction"))
def slice_push(u, du, a, b, p, k):
    if p["axis"] == "horizontal":
        a, b = cv2.transpose(a), cv2.transpose(b)
    h, w = a.shape[:2]
    n, out = int(p["slices"]), np.empty_like(a)
    edges = np.linspace(0, w, n + 1).astype(int)
    for i in range(n):
        lag = .38 * i / max(1, n - 1)

        def pos(v):
            x = clamp((v - lag) / .62)
            return 4 * x ** 3 if x < .5 else 1 - (2 - 2 * x) ** 3 / 2
        s, t = pos(u) * h, abs(pos(u + du / 2) - pos(u - du / 2)) * h
        x0, x1 = edges[i], edges[i + 1]
        up = i % 2 == 0
        tall = np.concatenate([a[:, x0:x1], b[:, x0:x1]] if up else [b[:, x0:x1], a[:, x0:x1]])
        if t > 2:
            tall = cv2.blur(tall, (1, int(t) | 1), borderType=cv2.BORDER_REFLECT_101)
        y = int(round(s if up else h - s))
        out[:, x0:x1] = tall[y:y + h]
    return cv2.transpose(out) if p["axis"] == "horizontal" else out


@recipe("lens-warp", "cut", "The glass bends, the picture bulges through it and snaps flat.",
        "Music videos, fisheye skate looks, dreamy or drunk moments.", "Straight architecture you want to keep straight.",
        sound="sub-drop", frames=P(14, 6, 40, "length in frames"), amount=P(1, .2, 2, "bend"))
def lens_warp(u, du, a, b, p, k):
    lz = math.log(1.9)
    if u < .5:
        x = (2 * u) ** 2.4
        img, bend = shoot(a, *_shutter(lambda v: Pose(math.exp(lz * _run(v, 2.4))), u, du)), 1.6 * x
    else:
        x = 1 - overshoot(2 * u - 1, .1, 1.0, 4.2)
        img, bend = b, -.75 * x
    return lens(img, bend * p["amount"])


@recipe("gate-slip", "cut", "The projector loses its loop: frames roll, a frame line flashes past, then it locks.",
        "Retro, documentary, archive, a hard change of era.", "Modern tech looks.", sound="projector",
        frames=P(14, 6, 40, "length in frames"), rolls=P(2, 1, 5, "how many frames slip by"))
def gate_slip(u, du, a, b, p, k):
    h, w = a.shape[:2]
    rolls = int(p["rolls"])

    def pos(v):
        x = clamp(v * 1.35)
        return rolls * (3 * x * x - 2 * x ** 3) + (.035 * math.sin(v * 50) * (1 - v) if x >= 1 else 0)
    y, blur = pos(u), abs(pos(u + du / 2) - pos(u - du / 2)) * h
    bar = int(h * .045)
    line = np.full((bar, w, 3), 6, np.uint8)
    i, f = math.floor(y), y - math.floor(y)

    def cell(j):
        return b if j >= max(1, rolls // 2 + 1) else a
    strip = np.concatenate([cell(i), line, cell(i + 1)])
    if f < .002 and i >= rolls:
        out = np.array(b)
    else:
        y0 = int(f * (h + bar))
        out = strip[y0:y0 + h]
        if blur > 2:
            out = cv2.blur(out, (1, int(blur * .55) | 1), borderType=cv2.BORDER_REFLECT_101)
    out = warp(out, np.float32([[1, 0, noise1(k * .9, 8) * w * .006 * min(1, 3 * u) * (1 - u)], [0, 1, 0]]))
    return gain(out, 1 + .3 * noise1(k * 1.7, 2) * min(1, 3 * u) * (1 - u))


@recipe("strobe-cut", "cut", "The two shots flicker against each other, faster and faster, until one stays.",
        "Building into a drop, fights, club footage, two things that are secretly the same.",
        "Any audience you cannot warn about flashing images.", sound="shutter", mode="overlap", sound_at=.9,
        frames=P(20, 10, 60, "length in frames"), punch=P(.1, 0, .4, "zoom on each hit"))
def strobe_cut(u, du, a, b, p, k):
    n = max(1, round(1 / du))
    pattern, on, run = [], False, max(2, n // 5)
    while len(pattern) < n:                                 # a long, b short; then a short, b long
        share = len(pattern) / n
        pattern += [on] * max(1, round(run * (share + .25 if on else 1.1 - share)))
        on = not on
    now = pattern[min(k, n - 1)] or k >= n - 2
    age = 0
    while k - age - 1 >= 0 and pattern[k - age - 1] == pattern[min(k, n - 1)]:
        age += 1
    return shoot(b if now else a, Pose(1 + p["punch"] * .5 ** age), Pose(1 + p["punch"] * .5 ** (age + .6)))


@recipe("shockwave", "cut", "A pressure ring bursts from the centre and the new shot is behind it.",
        "Impacts, explosions, logo hits, bass drops.", "Quiet scenes.", sound="impact", mode="overlap", sound_at=.12,
        frames=P(18, 8, 48, "length in frames"), x=P(.5, 0, 1, "centre across"), y=P(.5, 0, 1, "centre down"),
        force=P(1, .2, 2.5, "distortion"))
def shockwave(u, du, a, b, p, k):
    h, w = a.shape[:2]
    x, y, _ = radial(w, h)
    x, y = x - (p["x"] * 2 - 1) * w / h, y - (p["y"] * 2 - 1)
    r = cv2.magnitude(x, y)
    reach = math.hypot(w / h * (1 + abs(p["x"] * 2 - 1)), 1 + abs(p["y"] * 2 - 1)) + .45
    ring = 1 - (1 - u) ** 2.2
    d = r - ring * reach + .2
    push = np.exp(-(d / .17) ** 2) * d * -2.2 * p["force"] * (1 - .55 * u)
    ux, uy = x / (r + 1e-4), y / (r + 1e-4)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    m = np.clip(.5 - d / .1, 0, 1)
    out = mask_mix(cv2.remap(a, gx + push * ux * h / 2, gy + push * uy * h / 2, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101),
                   cv2.remap(b, gx + push * ux * h / 2, gy + push * uy * h / 2, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101), m)
    glow = np.exp(-(d / .045) ** 2) * 105 * (1 - u) * p["force"]
    out = screen(out, cv2.merge([np.clip(glow * c, 0, 255) for c in (.8, .93, 1)]).astype(np.uint8))
    return split_rgb(out, w * .006 * (1 - u) * p["force"])
