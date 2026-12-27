"""Light and weather made in code: leaks, dust, sparks, flares, rain, snow, bokeh, fog. Same seed, same picture, any frame."""
import math

import cv2
import numpy as np

from .media import HardcutError
from .text import colour

# kind: colour it has unless told otherwise, what it is for
KINDS = {
    "light-leak": ("#ff7a2a", "Warm light creeping over the film: memories, summer, music videos, soft cuts."),
    "dust": ("#fff2dc", "Specks drifting in a beam: old rooms, tension, quiet."),
    "sparks": ("#ffb04a", "A grinder, a fight, metal on metal, a title landing."),
    "flare": ("#9fc4ff", "A lamp hitting the lens. Put it on a real light, or let it follow one."),
    "rain": ("#c8d8e8", "Streaks at three distances."),
    "snow": ("#ffffff", "Flakes at three distances."),
    "bokeh": ("#ffcf8a", "Soft discs of light out of focus: night, romance, titles."),
    "fog": ("#cfd8e0", "Slow mist. Put it behind people for depth."),
}
KEYS = {"overlay", "amount", "color", "speed", "seed", "from"}


class Overlay:
    def __init__(self, d, size, name):
        self.kind, self.name = d["overlay"], name
        if self.kind not in KINDS:
            raise HardcutError(f"{name}: unknown overlay {self.kind!r}. Use {', '.join(KINDS)}.")
        self.size = size
        self.amount, self.speed = float(d.get("amount", 1)), float(d.get("speed", 1))
        if not 0 < self.amount <= 3 or not 0 <= self.speed <= 10:
            raise HardcutError(f"{name}: amount is above 0 and up to 3, speed 0 to 10.")
        self.c = np.float32(colour(d.get("color", KINDS[self.kind][0]), f"{name} color")[:3])
        self.seed = abs(int(d.get("seed", 1)))
        self.rng = np.random.default_rng(self.seed)
        src = d.get("from", [.5, 1.04])
        if not (isinstance(src, list) and len(src) == 2 and all(isinstance(v, (int, float)) for v in src)):
            raise HardcutError(f"{name}: from is where sparks start, such as [0.5, 1].")
        self.origin = src
        self.unit = .25 if self.kind in ("light-leak", "flare", "fog", "bokeh") else 1.0       # soft things need few pixels
        W, H = size
        self.box = (2 * W, 2 * H) if self.kind == "flare" else (W, H)
        self.px = tuple(max(8, int(round(v * self.unit))) for v in self.box)
        getattr(self, "_make_" + self.kind.replace("-", "_"), lambda: None)()

    def frame(self, t, dt):
        """Premultiplied float32 RGBA; its alpha is its own brightness, so it only ever adds light."""
        rgb = getattr(self, "_" + self.kind.replace("-", "_"))(t * self.speed, dt * self.speed)
        rgb = np.clip(rgb, 0, 1).astype(np.float32)
        return np.dstack([rgb, rgb.max(-1)])

    def _uv(self):
        w, h = self.px
        x, y = np.meshgrid((np.arange(w, dtype=np.float32) + .5) / w, (np.arange(h, dtype=np.float32) + .5) / h)
        return x, y

    # --- soft light ---

    def _make_light_leak(self):
        r = self.rng
        self.blobs = [(r.integers(0, 4), r.uniform(0, 1), r.uniform(.25, .6), r.uniform(.05, .17), r.uniform(0, 6.3), r.uniform(.5, 1.2),
                       r.uniform(-.12, .12)) for _ in range(5)]
        self.grid = self._uv()
        self.noise = r.normal(0, 1 / 255, (*self.px[::-1], 1)).astype(np.float32)

    def _light_leak(self, t, dt):
        x, y = self.grid
        out = np.zeros((*x.shape, 3), np.float32)
        for side, at, wide, rate, ph, k, hue in self.blobs:
            p = at + .35 * math.sin(t * rate * 6.3 + ph)
            cx, cy = [(p, -.05), (1.05, p), (p, 1.05), (-.05, p)][side]
            flick = (.55 + .45 * math.sin(t * rate * 9 + ph * 2)) * k
            g = np.exp(-(((x - cx) / wide) ** 2 + ((y - cy) / (wide * 1.3)) ** 2) * 1.6)
            c = np.clip(self.c + np.float32([hue, hue * .5, -hue]), 0, 1)
            out += (g * flick * .75)[..., None] * c + (g ** 4 * flick * .35)[..., None]
        return (1 - np.exp(-out * self.amount)) + self.noise * (out > .004)

    def _flare(self, t, dt):
        w, h = self.px
        u = min(w, h) / 2
        x, y = np.meshgrid(np.arange(w, dtype=np.float32) + .5 - w / 2, np.arange(h, dtype=np.float32) + .5 - h / 2)
        r = np.hypot(x, y) / u
        a = np.arctan2(y, x)
        flick = 1 + .05 * math.sin(t * 31) + .04 * math.sin(t * 47)
        core = np.exp(-(r / .035) ** 2) + .55 * np.exp(-r / .07)
        rays = np.abs(np.cos(a * 3 + .3)) ** 60 * np.exp(-r / .22) * .7
        streak = np.exp(-np.abs(y) / (u * .008)) * np.exp(-np.abs(x) / (w * .13)) * .9
        ring = np.exp(-((r - .42) / .035) ** 2) * .07
        white = np.clip(core, 0, 1)[..., None]
        fade = np.clip((1 - np.abs(x) / (w / 2)) * 8, 0, 1) * np.clip((1 - np.abs(y) / (h / 2)) * 8, 0, 1)
        return ((core + rays + streak + ring)[..., None] * self.c * (1 - white * .8) + white * .9) * fade[..., None] * self.amount * flick

    def _make_fog(self):
        n = np.zeros((256, 512), np.float32)
        for k in range(1, 6):
            s = self.rng.normal(0, 1, (4 * 2 ** (k - 1), 8 * 2 ** (k - 1))).astype(np.float32)
            s = np.pad(s, 2, mode="wrap")
            f = 256 // (4 * 2 ** (k - 1))
            s = cv2.resize(s, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)[2 * f:-2 * f, 2 * f:-2 * f]
            n += s / 1.7 ** k
        self.field = n
        self.grid = self._uv()

    def _fog(self, t, dt):
        x, y = self.grid
        out = 0
        for sx, z, k in ((.02, 1.0, .6), (-.013, 1.7, .4)):
            u = ((x * z * .5 + t * sx) % 1) * 512
            v = ((y * z * .5 + .2 * z + .02 * math.sin(t * .3)) % 1) * 256
            out = out + k * cv2.remap(self.field, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        m = np.clip(.42 + out * .5, 0, 1) * (.35 + .65 * y)
        return (m * .55 * self.amount)[..., None] * self.c

    # --- things that fly ---

    def _make_bokeh(self):
        n = max(4, int(22 * self.amount))
        self.p = self.rng.uniform(0, 1, (n, 6)).astype(np.float32)

    def _bokeh(self, t, dt):
        w, h = self.px
        u = min(w, h)
        out = np.zeros((h, w, 3), np.float32)
        for x, y, s, a, b, c in self.p:
            r = u * (.03 + .07 * s)
            cx = (x + t * (.01 + .02 * a) * (1 if b > .5 else -1)) % 1.2 - .1
            cy = (y - t * (.008 + .015 * b)) % 1.2 - .1
            on = (.35 + .65 * (.5 + .5 * math.sin(t * (.8 + 1.5 * c) + a * 6.3))) * (.18 + .3 * c)
            m = np.zeros((h, w), np.uint8)
            cv2.circle(m, (int(cx * w * 8), int(cy * h * 8)), int(r * 8), 255, -1, cv2.LINE_AA, 3)
            ring = np.zeros((h, w), np.uint8)
            cv2.circle(ring, (int(cx * w * 8), int(cy * h * 8)), int(r * 7.6), 255, max(1, int(r * .08)), cv2.LINE_AA, 3)
            tone = np.clip(self.c + np.float32([.1, 0, -.1]) * (a - .5) * 2, 0, 1)
            out += ((m.astype(np.float32) * .75 + ring * .5) / 255 * on)[..., None] * tone
        return cv2.GaussianBlur(out, (0, 0), max(.6, u * .003))

    def _make_dust(self):
        self.p = self.rng.uniform(0, 1, (max(8, int(130 * self.amount)), 7)).astype(np.float32)

    def _dust(self, t, dt):
        w, h = self.px
        u = min(w, h)
        near, far = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        for x, y, s, a, b, c, e in self.p:
            def place(q):
                return ((x + q * .02 * (a - .3) + .02 * math.sin(q * (.3 + b) + c * 6.3)) % 1.1 - .05,
                        (y - q * .012 * (b - .2) + .02 * math.cos(q * (.25 + a) + e * 6.3)) % 1.1 - .05)
            px, py = place(t)
            on = .25 + .75 * max(0, math.sin(t * (.4 + c) + e * 6.3)) ** 2
            big = s > .93
            r = u * (.004 + .006 * b if big else .0008 + .0016 * s)
            cv2.circle(near if big else far, (int(px * w * 16), int(py * h * 16)), max(10, int(r * 16)), int((70 if big else 210) * on), -1, cv2.LINE_AA, 4)
        out = cv2.GaussianBlur(far, (0, 0), max(.5, u * .0007)).astype(np.float32) + cv2.GaussianBlur(near, (0, 0), u * .003).astype(np.float32)
        return (out / 255)[..., None] * self.c

    def _make_sparks(self):
        self.p = self.rng.uniform(0, 1, (max(6, int(110 * self.amount)), 7)).astype(np.float32)

    def _sparks(self, t, dt):
        w, h = self.px
        u = min(w, h)
        out = np.zeros((h, w, 3), np.uint8)
        ox, oy = self.origin
        for i, (a, s, life, ph, j, k, m) in enumerate(self.p):
            life = .5 + 1.1 * life
            n = math.floor(t / life + ph)
            age = (t / life + ph - n) * life
            turn = (a + n * .618) % 1                                       # a new direction every time it is reborn
            ang = math.radians(-90 + (turn - .5) * 130)
            v = u * (.45 + 1.15 * s)

            def at(q):
                return (ox * w + (j - .5) * .05 * w + math.cos(ang) * v * q * (1 - .22 * q) + .02 * u * math.sin(q * 9 + m * 6.3),
                        oy * h + math.sin(ang) * v * q * (1 - .22 * q) + .5 * u * 1.1 * q * q)
            p, q = at(age), at(max(0, age - max(dt * .8, .012)))
            f = max(0, 1 - age / life)
            c = self.c * f ** .6 + np.float32([1, 1, .9]) * f ** 4
            c = np.clip(c * np.float32([1, .55 + .45 * f, .35 + .65 * f]) * 255, 0, 255)
            cv2.line(out, tuple(int(z * 16) for z in q), tuple(int(z * 16) for z in p), tuple(float(z) for z in c),
                     max(1, int(round(u * (.0012 + .002 * k)))), cv2.LINE_AA, 4)
        f = out.astype(np.float32) / 255
        q = cv2.resize(out, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        glow = cv2.resize(cv2.GaussianBlur(q, (0, 0), max(.8, u * .0022)), (w, h)) * 2.2
        return f * 1.3 + glow

    def _fall(self, t, dt, count, speed, size, streak, sway, soft):
        w, h = self.px
        u = min(w, h)
        out = np.zeros((h, w), np.float32)
        for lane, near in enumerate((.35, .65, 1.0)):
            m = np.zeros((h, w), np.uint8)
            rng = np.random.default_rng(self.seed * 7 + lane)
            for x, y, a, b in rng.uniform(0, 1, (int(count * self.amount * (1.7 - near)), 4)):
                q = (y + t * speed * near * (.85 + .3 * a)) % 1.15 - .08
                px = (x + sway * math.sin(t * (.6 + b) + a * 6.3) * near + .02 * t * (sway > 0)) % 1.1 - .05
                r = max(1, u * size * near * (.7 + .6 * b))
                on = int(255 * (.45 + .4 * near) * (.6 + .4 * a))
                if streak:
                    long = streak * near * h
                    cv2.line(m, (int(px * w * 16), int(q * h * 16)), (int((px * w - long * .06) * 16), int((q * h + long) * 16)), on,
                             max(1, int(r)), cv2.LINE_AA, 4)
                else:
                    cv2.circle(m, (int(px * w * 16), int(q * h * 16)), int(r * 16), on, -1, cv2.LINE_AA, 4)
            out += cv2.GaussianBlur(m, (0, 0), max(.5, soft * u * (abs(near - .6) + .25))).astype(np.float32) / 255
        return out[..., None] * self.c

    def _rain(self, t, dt):
        return self._fall(t + 5, dt, 150, 2.6, .0011, .055, 0, .0007) * .55

    def _snow(self, t, dt):
        return self._fall(t + 5, dt, 120, .16, .0042, 0, .025, .003)
