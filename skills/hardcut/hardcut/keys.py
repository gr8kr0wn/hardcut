"""Keyframes. Any animated setting is a number, or [[second, value, ease], ...], or something that moves by itself."""
import math

from .fx import clamp, noise1
from .media import HardcutError


def _bezier(x1, y1, x2, y2):
    def f(x):
        a, b = 0.0, 1.0
        for _ in range(24):                                 # x(s) only rises, so halving always finds it
            s = (a + b) / 2
            if 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s * s * x2 + s ** 3 < x:
                a = s
            else:
                b = s
        return 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s ** 3
    return f


def _bounce(x):
    for a, b, c in ((1 / 2.75, 0, 0), (2 / 2.75, 1.5 / 2.75, .75), (2.5 / 2.75, 2.25 / 2.75, .9375), (2, 2.625 / 2.75, .984375)):
        if x < a:
            return 7.5625 * (x - b) ** 2 + c
    return 1.0


def _spring(x):
    return 1 - math.exp(-6.5 * x) * math.cos(13 * x) if x < 1 else 1.0


EASES = {
    "linear": lambda x: x, "hold": lambda x: 0.0 if x < 1 else 1.0,
    "ease": _bezier(.42, 0, .58, 1), "ease-in": _bezier(.55, 0, 1, .45), "ease-out": _bezier(0, .55, .45, 1),
    "snappy": _bezier(.16, 1, .3, 1), "smooth": _bezier(.76, 0, .24, 1),
    "back": _bezier(.34, 1.56, .64, 1), "spring": _spring, "bounce": _bounce,
}


def easing(e, name="ease"):
    if isinstance(e, str) and e in EASES:
        return EASES[e]
    if isinstance(e, (list, tuple)) and len(e) == 4 and all(isinstance(v, (int, float)) for v in e) \
            and 0 <= e[0] <= 1 and 0 <= e[2] <= 1:
        return _bezier(*e)
    raise HardcutError(f"{name}: unknown ease {e!r}. Use {', '.join(EASES)}, or four numbers like CSS cubic-bezier.")


class Track:
    """One animated number. The ease on a keyframe shapes the move that arrives at it.

    clock(t): turns a written time into seconds from the start of the layer or clip.
    sound(band): loudness of the music, 0..1, as a function of those seconds.
    """

    def __init__(self, v, name, lo, hi, length=0.0, clock=None, sound=None):
        self.name, self.keys, self.fn = name, None, None
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)  # noqa: E731

        def check(x):
            if not num(x):
                raise HardcutError(f"{name}: expected a number, got {x!r}")
            if not lo <= x <= hi:
                raise HardcutError(f"{name} must be between {lo:g} and {hi:g}; got {x:g}")
            return float(x)
        if num(v):
            self.keys = [(0.0, check(v), None)]
        elif isinstance(v, dict):
            self._driven(dict(v), check, sound)
        elif isinstance(v, list) and v and all(isinstance(k, (list, tuple)) and 2 <= len(k) <= 3 for k in v):
            out = []
            for k in v:
                t = k[0]
                t = float(t) if num(t) else clock(t, name) if clock else None
                if t is None:
                    raise HardcutError(f"{name}: keyframe time {k[0]!r} is not a number of seconds")
                t = t + length if num(k[0]) and t < 0 else t                      # -0.5 is half a second before the end
                out.append((t, check(k[1]), easing(k[2] if len(k) > 2 else "ease", name)))
                if len(k) > 2 and k[2] == "hold":
                    out[-1] = (t, out[-1][1], "hold")
            if any(b[0] < a[0] for a, b in zip(out, out[1:])):
                raise HardcutError(f"{name}: keyframes are out of order ({', '.join(f'{k[0]:.2f}s' for k in out)}). "
                                   "Is the layer too short for them?")
            self.keys = out
        else:
            raise HardcutError(f"{name}: expected a number or [[second, value], [second, value, ease], ...]; got {v!r}")

    def _driven(self, v, check, sound):
        if "wiggle" in v:
            extra = set(v) - {"wiggle", "speed", "around", "seed"}
            a, s, c, q = float(v["wiggle"]), float(v.get("speed", 2)), check(v.get("around", 0)), float(v.get("seed", len(self.name)))
            self.fn = lambda t: c + a * noise1(t * s + 17.3, q)
        elif "sound" in v:
            extra = set(v) - {"sound", "from", "to"}
            if not sound:
                raise HardcutError(f"{self.name}: following the sound needs music in the plan.")
            a, b, level = check(v.get("from", 0)), check(v.get("to", 1)), sound(v["sound"], self.name)
            self.fn = lambda t: a + (b - a) * level(t)
        else:
            extra = {"?"}
        if extra:
            raise HardcutError(f"{self.name}: use {{\"wiggle\": amount, \"speed\": 2, \"around\": value}} or "
                               f"{{\"sound\": \"bass\", \"from\": a, \"to\": b}}")

    @property
    def still(self):
        return self.keys is not None and len({k[1] for k in self.keys}) == 1

    @property
    def top(self):
        """The largest value it is asked to reach. Bounces go a little past it."""
        return max(k[1] for k in self.keys) if self.keys else max(self.fn(i / 10) for i in range(200))

    def __call__(self, t):
        if self.fn:
            return self.fn(t)
        ks = self.keys
        if t < ks[0][0]:
            return ks[0][1]
        for (t0, a, _), (t1, b, e) in zip(ks, ks[1:]):
            if t < t1 - 1e-9:
                return a if e == "hold" else a + (b - a) * e(clamp((t - t0) / max(1e-6, t1 - t0)))
        return ks[-1][1]

    def pair(self, t0, t1):
        """Values as the shutter opens and closes. A jump cuts; it does not smear."""
        a = self(t0)
        if self.keys:
            for p, q in zip(self.keys, self.keys[1:]):
                if t0 < q[0] <= t1 + 1e-9 and (q[2] == "hold" or q[0] - p[0] < 1e-3):
                    return a, a
        return a, self(t1)
