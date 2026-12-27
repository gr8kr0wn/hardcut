"""Render an edit plan: clips, moves, cuts, look, music. One pass, one encode."""
import json
import math
import os
import re
import shutil
import tempfile
from fractions import Fraction

import cv2
import numpy as np

from . import beats as beatlib
from . import camera, cuts, looks, sfx, speed, vision  # noqa: F401  (importing registers the recipes)
from .fx import Pose, Retimer, clamp, shoot
from .media import SR, HardcutError, Writer, mux, probe, read_audio, read_frames, standard_fps, write_wav
from .keys import Track
from .layers import TUNE, Layer, tracks, tune
from .registry import get

CLIP_KEYS = {"src", "in", "out", "fx", "gain", "beats", "focus", "camera", "speed", "look", *TUNE}
PLAN_KEYS = {"clips", "cuts", "layers", "look", "music", "fps", "size", "sfx", "output", "snap", "volume"}
CAMERA = {"zoom": (1, 8, 1), "x": (0, 1, .5), "y": (0, 1, .5), "rotate": (-360, 360, 0)}
WHEN = re.compile(r"^\s*(clip|beat)\s*(\d+)(\s+end)?\s*(?:([+-])\s*(\d*\.?\d+))?\s*$")


def seconds(v, name="time"):
    """Accept 12.5, "12.5" or "1:02.5"."""
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    try:
        t = 0.0
        for part in str(v).split(":"):
            t = t * 60 + float(part)
        return t
    except ValueError:
        raise HardcutError(f"{name}: cannot read {v!r} as a time. Use seconds or m:ss.") from None


def effect(r, opts, everywhere):
    """The sound a move makes: none, unless the plan asks for effects or this move does."""
    want = opts.get("sfx", everywhere)
    return r.sound if want is True else want or None


def spec(x, kind):
    """'whip-pan' or {'id': 'whip-pan', 'frames': 20, 'sfx': true} -> (recipe, settings, options)."""
    if isinstance(x, str):
        x = {"id": x}
    if not isinstance(x, dict) or "id" not in x:
        raise HardcutError(f"Expected a {kind} recipe name or an object with an id; got {x!r}")
    x = dict(x)
    r = get(x.pop("id"), None if kind == "fx" else kind)
    if kind == "fx" and r.kind not in ("speed", "camera"):
        raise HardcutError(f"{r.id} is a {r.kind}, so it does not go in a clip's fx list.")
    opts = {k: x.pop(k) for k in ("at", "sfx") if k in x}
    return r, r.resolve(x), opts


class Clip:
    def __init__(self, i, d, fps, size, resolve, tmp, grid=None, lead=0.0, sfx_on=False, look_of=None, sound=None):
        extra = set(d) - CLIP_KEYS
        if extra:
            raise HardcutError(f"clip {i + 1}: unknown key {', '.join(sorted(extra))}. Known: {', '.join(sorted(CLIP_KEYS))}")
        self.i, self.fps, self.size, self.tmp = i, fps, size, tmp
        self.info = probe(resolve(d.get("src", "")))
        if not self.info["video"]:
            raise HardcutError(f"clip {i + 1}: {d['src']} has no picture.")
        dur = self.info["duration"]
        self.start = seconds(d.get("in", 0), f"clip {i + 1} in")
        end = seconds(d.get("out", dur), f"clip {i + 1} out")
        if not 0 <= self.start < end or self.start >= dur:
            raise HardcutError(f"clip {i + 1}: in {self.start:g} and out {end:g} do not fit a {dur:.2f}s file.")
        self.src_n = max(1, int(round((min(end, dur) - self.start) * fps)))
        self.gain = float(d.get("gain", 1))
        self.focus = self._focus(d.get("focus"))
        self.speed, self.moves, self.hits = None, [], []
        for x in d.get("fx", []):
            r, p, o = spec(x, "fx")
            at = seconds(o.get("at", 0), f"clip {i + 1} {r.id} at")
            if r.kind == "speed":
                if self.speed:
                    raise HardcutError(f"clip {i + 1}: one speed move per clip. Split it into two clips.")
                if not 0 <= at * fps < self.src_n:
                    raise HardcutError(f"clip {i + 1}: {r.id} at {at:g}s is outside the {self.src_n / fps:.2f}s clip.")
                self.speed = (r, p, o, at)
            else:
                self.moves.append((r, p, o, at))
        self.map = None
        if self.speed:
            r, p, o, at = self.speed
            if "beat" in p and not p["beat"] and grid:
                p["beat"] = 60 / grid["bpm"]
            if "beat" in p:
                p["lead"] = lead                        # under an overlap the clip starts before its beat
            self.map = r.fn(self.src_n, float(fps), at * float(fps), p)
        if "speed" in d:
            if self.speed:
                raise HardcutError(f"clip {i + 1}: use speed or the {self.speed[0].id} move, not both.")
            tr = Track(d["speed"], f"clip {i + 1} speed", .05, 20, self.src_n / float(fps))
            if not (tr.still and tr(0) == 1):
                pos = speed._integrate(self.src_n, lambda x: clamp(tr(x / float(fps)), .05, 20))
                self.map = speed.Map(pos, np.array([clamp(tr(x / float(fps)), .05, 20) for x in pos]))
        self.n = len(self.map.pos) if self.map else self.src_n
        self.beats = [seconds(b) for b in d.get("beats", [])]
        self.d, self.look_of, self.sound = d, look_of, sound
        self.camera, self.tune, self.look = {}, {}, None
        for r, p, o, at in ([self.speed] if self.speed else []) + self.moves:
            name = effect(r, o, sfx_on)
            if name:
                span = p.get("attack", 0) if r.kind == "camera" else 0
                t = self.out_time(at) if r.kind == "speed" else at
                self.hits.append((t + span * r.sound_at, name))

    def dress(self, t0):
        """Camera, colour and look, read once the clip's length and its place on the timeline (t0, seconds) are final."""
        d, i = self.d, self.i
        kw = {"length": self.n / float(self.fps), "sound": lambda band, name: (lambda g: lambda t: g(t + t0))(self.sound(band, name))}
        cam = d.get("camera") or {}
        if not isinstance(cam, dict) or set(cam) - set(CAMERA):
            raise HardcutError(f"clip {i + 1}: camera takes {', '.join(CAMERA)}. To shrink or move a picture, make it a layer.")
        self.camera = tracks(cam, CAMERA, f"clip {i + 1} camera", **kw)
        self.tune = tracks(d, TUNE, f"clip {i + 1}", **kw)
        self.look = self.look_of(d["look"], f"clip {i + 1}") if d.get("look") else None

    def _focus(self, f):
        """0.3, or [[0, 0.3], [1.5, 0.6]] to follow a subject. Seconds count from the clip's in point."""
        if f is None:
            return None
        if f in ("face", "auto"):
            return self._reframe()
        try:
            f = [[0.0, float(f)]] if isinstance(f, (int, float)) else [[float(t), float(x)] for t, x in f]
        except (TypeError, ValueError):
            f = []
        if not f or not all(0 <= x <= 1 for _, x in f):
            raise HardcutError(f"clip {self.i + 1}: focus is \"auto\", a number from 0 (left) to 1 (right), "
                               "or a list of [second, number] pairs.")
        return f

    def _reframe(self):
        """Keep the face, or whoever the shot is about, inside the crop."""
        i, (w, h) = self.info, self.size
        if i["width"] / i["height"] <= w / h * 1.01:
            return None                                     # nothing is cropped at the sides
        z = 640 / max(i["width"], i["height"])
        size = (max(16, int(i["width"] * z) // 2 * 2), max(16, int(i["height"] * z) // 2 * 2))
        dur = self.src_n / float(self.fps)
        n = max(2, int(dur * 8))
        fr = np.stack([f.copy() for f in read_frames(i, self.start, n, size, Fraction(n) / Fraction(dur).limit_denominator(1000))])
        parts, step = vision.split(fr), dur / n
        out = []
        for a, b in parts:                                  # the source may cut inside the clip
            got = vision.reframe(fr[a:b], 1 / step, [(a + k) * step for k in range(b - a)]) or [[a * step, .5]]
            out += ([[got[0][0] - 1e-3, out[-1][1]]] if out else []) + got
        half = w / h * i["height"] / i["width"] / 2
        return [[t, clamp(x, half, 1 - half)] for t, x in out]

    def out_time(self, at):
        """Clip-output seconds at which source second `at` first appears."""
        return float(np.argmax(self.map.pos >= at * float(self.fps) - .5)) / float(self.fps)

    @property
    def plain(self):
        """True when a timeline can point at the camera file itself."""
        i = self.info
        return not (self.map or self.moves or self.focus or self.camera or self.tune or self.look or i["rotated"]) and (i["width"], i["height"]) == self.size \
            and standard_fps(i["fps"]) == self.fps

    def frames(self, first=0, count=None):
        count = self.n - first if count is None else count
        if self.map is None and not (self.moves or self.camera or self.tune or self.look):
            yield from read_frames(self.info, self.start + first / float(self.fps), count, self.size, self.fps,
                                   self.focus, first / float(self.fps))
            return
        for k, img in enumerate(self._moved()):
            if k >= first + count:
                return
            if k >= first:
                yield img

    def _moved(self):
        dt, state = 1 / float(self.fps), [{} for _ in self.moves]
        for k, img in enumerate(self._timed()):
            for (r, p, o, at), s in zip(self.moves, state):
                img = r.fn(k * dt - at, dt, img, p, {"k": k, "length": self.n * dt, "beats": self.beats, "state": s})
            if self.camera:
                v = {q: self.camera[q].pair(k * dt, (k + .5) * dt) if q in self.camera else (rest, rest)
                     for q, (_, _, rest) in CAMERA.items()}
                img = shoot(img, *(self._pose({q: v[q][j] for q in v}) for j in (0, 1)))
            if self.tune:
                img = tune(img, {q: tr(k * dt) for q, tr in self.tune.items()})
            if self.look:
                img = looks.apply(img, *self.look, k)
            yield img

    @staticmethod
    def _pose(v):
        """x and y are the point of the picture that sits in the middle, kept away from the edges."""
        z = max(1, v["zoom"])
        room = (z - 1) / 2
        return Pose(z, v["rotate"], clamp((.5 - v["x"]) * z, -room, room), clamp((.5 - v["y"]) * z, -room, room))

    def _timed(self):
        if self.map is None:
            yield from read_frames(self.info, self.start, self.src_n, self.size, self.fps, self.focus)
            return
        w, h = self.size
        # read a slower source at its own rate, so 60 fps slow motion is built from real frames and not from repeats
        rate = min(self.fps, standard_fps(self.info["fps"]))
        step = float(rate / self.fps)
        count = max(1, int(round(self.src_n * step)))
        need = count * w * h * 3
        if need > shutil.disk_usage(self.tmp).free * .8:
            raise HardcutError(f"clip {self.i + 1}: a speed move on {self.src_n / self.fps:.0f}s needs "
                               f"{need / 1e9:.0f} GB of scratch space. Trim the clip with in and out first.")
        path = os.path.join(self.tmp, f"clip{self.i}.raw")
        store = np.memmap(path, np.uint8, "w+", shape=(count, h, w, 3))
        for j, f in enumerate(read_frames(self.info, self.start, count, self.size, rate, self.focus)):
            store[j] = f
        rt, m = Retimer(store), self.map
        span = np.abs(m.rate) if m.span is None else m.span
        try:
            for k, pos in enumerate(m.pos):
                img = rt.at(float(pos) * step, float(span[k]) * step)
                yield m.post(k, img) if m.post else img
        finally:
            del rt, store
            os.remove(path)

    def audio(self):
        a = read_audio(self.info, self.start, self.src_n / float(self.fps)) * self.gain
        n = int(round(self.n / float(self.fps) * SR))
        if self.map is None:
            return _fit(a, n)
        per = SR / float(self.fps)
        t = np.arange(n) / per
        k = np.minimum(t.astype(int), self.n - 1)
        at = (self.map.pos if self.map.sound is None else self.map.sound)[k] + self.map.rate[k] * (t - k)
        rate = np.abs(self.map.rate)[k]
        level = np.convolve(np.clip(rate * 4, 0, 1), np.ones(480) / 480, "same")    # near-stopped tape is silent
        x = np.arange(len(a))
        return (np.stack([np.interp(at * per, x, a[:, c]) for c in (0, 1)], 1) * level[:, None]).astype(np.float32)


def _fit(a, n):
    return a[:n] if len(a) >= n else np.concatenate([a, np.zeros((n - len(a), 2), np.float32)])


class Edit:
    def __init__(self, plan, base=".", tmp=None, scale=1.0, inside=()):
        extra = set(plan) - PLAN_KEYS
        if extra:
            raise HardcutError(f"plan: unknown key {', '.join(sorted(extra))}. Known: {', '.join(sorted(PLAN_KEYS))}")
        if not plan.get("clips"):
            raise HardcutError("plan: clips is empty.")
        for i, c in enumerate(plan["clips"]):
            if not isinstance(c, dict) or not c.get("src"):
                raise HardcutError(f"clip {i + 1}: needs a src.")
        self.base, self.tmp, self.scale, self.inside, self.nested = base, tmp, scale, inside, {}
        info = probe(self.resolve(plan["clips"][0]["src"]))
        if not info["video"]:
            raise HardcutError(f"clip 1: {plan['clips'][0]['src']} has no picture.")
        self.fps = Fraction(str(plan["fps"])).limit_denominator(1001) if plan.get("fps") else standard_fps(info["fps"])
        if not 1 <= self.fps <= 120:
            raise HardcutError("fps must be between 1 and 120.")
        size = plan.get("size") or (info["width"], info["height"])
        self.size = tuple(max(16, int(round(v * scale / 2)) * 2) for v in size)
        self.look = None
        if plan.get("look"):
            r, p, _ = spec(plan["look"], "look")
            self.look = (r, p)
        self.levels = {}
        # effects are opt-in: true or a level for every move, or "sfx" on a single one. Otherwise nothing is added.
        level = float(plan.get("sfx") or 0)
        self.sfx_on, self.sfx_level = level > 0, level or 1.0
        self.volume = float(plan.get("volume", 1))
        self.music = None
        if plan.get("music"):
            m = {"src": plan["music"]} if isinstance(plan["music"], str) else dict(plan["music"])
            m["src"] = os.path.join(base, os.path.expanduser(m["src"]))
            m["in"] = seconds(m.get("in", 0))
            self.music = m
        raw = [dict(c) for c in plan["clips"]]
        given = plan.get("cuts", [])
        given = given if isinstance(given, list) else [given] * (len(raw) - 1)
        if len(given) > len(raw) - 1:
            raise HardcutError(f"plan: {len(raw)} clips have {len(raw) - 1} cuts between them, but cuts lists {len(given)}.")
        self.cuts = [spec(c, "cut") if c else None for c in given + [None] * (len(raw) - 1 - len(given))]
        for c, x in zip(self.cuts, given):                  # lengths are written for 24 fps; keep the timing at 60
            if c and not (isinstance(x, dict) and "frames" in x):
                c[1]["frames"] = round(c[1]["frames"] * max(1, float(self.fps) / 24))
        self.grid = None
        if self.music and (plan.get("snap") or any(m in str(c.get("fx", "")) for c in raw for m in ("beat-pulse", "velocity"))
                           or "beat" in json.dumps(plan.get("layers", []))):
            self.grid = beatlib.find(self.music["src"])
        leads = [0.0] + [self._window(j)[0] / 2 / float(self.fps) if c and c[0].mode == "overlap" else 0.0
                         for j, c in enumerate(self.cuts)]
        self.clips = [Clip(i, c, self.fps, self.size, self.resolve, tmp, self.grid, leads[i], self.sfx_on,
                           self.look_of, self.envelope) for i, c in enumerate(raw)]
        if plan.get("snap"):
            self._snap(raw, tmp, max(1, int(plan["snap"])))
        self._layout()
        if self.grid:
            f = float(self.fps)
            for c, t0 in zip(self.clips, self.starts):
                c.beats = c.beats or [b for b in (x - self.music["in"] - t0 / f for x in self.grid["beats"])
                                      if -.5 <= b <= c.n / f]
        for c, t0 in zip(self.clips, self.starts):
            c.dress(t0 / float(self.fps))
        given = plan.get("layers", [])
        if not isinstance(given, list):
            raise HardcutError("plan: layers is a list, bottom layer first.")
        self.studied, self.shrunk, self.found, self.fine = False, None, {}, {}
        self.every = max(1, int(math.ceil(float(self.fps) / 30 - .01)))         # above 30 fps, look at every second frame
        self.layers = [Layer(i, d, self) for i, d in enumerate(given)]

    # --- looking at the cut before layers go on it ---

    def small(self):
        """Every frame of the cut, 640 pixels long, as far as a layer needs to look."""
        if self.shrunk is None:
            W, H = self.size
            z = min(1, 640 / max(W, H))
            w, h = max(16, int(W * z)), max(16, int(H * z))
            last = max(ly.first + ly.n for ly in self.layers if ly.sees)
            path = os.path.join(tempfile.mkdtemp(dir=self.tmp), "small.raw")
            self.shrunk = np.memmap(path, np.uint8, "w+", shape=(last, h, w, 3))
            for k, img in enumerate(self.frames()):
                if k >= last:
                    break
                self.shrunk[k] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            self.studied = True
        return self.shrunk

    def subject(self, key, frame, clean=None):
        """Float matte of the person or thing on a frame of the cut."""
        if key not in self.found:
            spans = [(ly.first, ly.first + ly.n) for ly in self.layers for v in (ly, ly.matte) if v and v.keep == key]
            a, b = min(s[0] for s in spans), max(s[1] for s in spans)
            self.found[key] = a, vision.mattes(self.small()[a:b], key[0], self.every, key[1])
        first, m = self.found[key]
        m = m[frame - first]
        if clean is None:
            return cv2.resize(m, self.size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        if self.fine.get(key, (None,))[0] != frame:
            self.fine[key] = frame, vision.refine(m, clean)
        return self.fine[key][1]

    # --- what clips and layers ask for ---

    def resolve(self, src):
        """A path from the plan. Another plan works as a source: it is rendered once and used like footage."""
        path = os.path.join(self.base, os.path.expanduser(str(src)))
        if not path.lower().endswith(".json"):
            return path
        path = os.path.realpath(path)
        if path in self.inside:
            raise HardcutError(f"{src} contains itself.")
        if path not in self.nested:
            try:
                with open(path, encoding="utf-8") as f:
                    plan = json.load(f)
            except (OSError, ValueError) as e:
                raise HardcutError(f"Cannot read plan {src}: {e}") from None
            out = os.path.join(tempfile.mkdtemp(dir=self.tmp), "nested.mp4")
            Edit(plan, os.path.dirname(path), self.tmp, self.scale, (*self.inside, path)).render(out, crf=10)
            self.nested[path] = out
        return self.nested[path]

    def look_of(self, x, name):
        r, p, _ = spec(x, "look")
        return r.id, p

    def beat_times(self):
        """Beats in timeline seconds."""
        if not self.grid:
            raise HardcutError("Beats need music in the plan.")
        return [b - self.music["in"] for b in self.grid["beats"] if b >= self.music["in"] - .01]

    def when(self, v, name):
        """Timeline seconds from 3.5, "0:03.5", "clip 2", "clip 2 end - 0.3" or "beat 8"."""
        m = WHEN.match(v) if isinstance(v, str) else None
        if not m:
            return seconds(v, name)
        what, n, end, sign, off = m.groups()
        n, off = int(n), float(off or 0) * (-1 if sign == "-" else 1)
        if what == "beat":
            b = self.beat_times()
            if not 1 <= n <= len(b):
                raise HardcutError(f"{name}: there is no beat {n}; the music has {len(b)}.")
            return b[n - 1] + off
        if not 1 <= n <= len(self.clips):
            raise HardcutError(f"{name}: there is no clip {n}; the plan has {len(self.clips)}.")
        i = n if end else n - 1                             # a clip ends where the next one starts
        if i == len(self.clips):
            return self.total / float(self.fps) + off
        t = self.starts[i]
        if i and self.cuts[i - 1] and self.cuts[i - 1][0].mode == "overlap":
            t += self._window(i - 1)[0] // 2
        return t / float(self.fps) + off

    def envelope(self, band, name="sound"):
        """How loud part of the music is, 0..1, as a function of timeline seconds."""
        bands = {"bass": (30, 150), "mid": (250, 2000), "high": (4000, 14000), "all": (30, 14000)}
        if band not in bands:
            raise HardcutError(f"{name}: sound is {', '.join(bands)}.")
        if not self.music:
            raise HardcutError(f"{name}: following the sound needs music in the plan.")
        if band not in self.levels:
            info = probe(self.music["src"])
            x = read_audio(info, self.music["in"], min(600, info["duration"] - self.music["in"])).mean(1)
            hop, n = 480, 2048
            x = np.concatenate([np.zeros(n // 2, np.float32), x, np.zeros(n, np.float32)])
            m = (len(x) - n) // hop
            f = np.fft.rfftfreq(n, 1 / SR)
            use = (f >= bands[band][0]) & (f < bands[band][1])
            win = np.hanning(n)
            e = np.array([np.sqrt((np.abs(np.fft.rfft(x[i * hop:i * hop + n] * win)[use]) ** 2).mean()) for i in range(m)])
            e = np.clip(e / (np.percentile(e, 97) + 1e-9), 0, 1) ** 1.5
            for i in range(1, m):                           # jump up with a hit, sink after it
                e[i] = max(e[i], e[i - 1] * .9)
            self.levels[band] = e
        e = self.levels[band]
        return lambda t: float(np.interp(t * 100, np.arange(len(e)), e))

    def _window(self, j):
        """(frames, taken from the tail of clip j, taken from the head of clip j+1)."""
        c = self.cuts[j]
        if not c:
            return 0, 0, 0
        n = int(c[1]["frames"])
        return (n, n, n) if c[0].mode == "overlap" else (n, n // 2, n - n // 2)

    def _snap(self, raw, tmp, every):
        """Trim each clip so its cut lands on a beat. Never lengthens a clip."""
        if not self.music:
            raise HardcutError("snap needs music.")
        grid = [b - self.music["in"] for b in self.grid["beats"] if b >= self.music["in"]][::every]
        t = 0.0
        f = float(self.fps)
        for i, c in enumerate(self.clips):
            n, tail, _ = self._window(i) if i < len(self.cuts) else (0, 0, 0)
            over = n if i < len(self.cuts) and self.cuts[i] and self.cuts[i][0].mode == "overlap" else 0
            hit = t + (c.n - over / 2) / f                  # an overlap reads as a cut at its middle
            fits = [b for b in grid if t + .2 < b <= hit + .5 / f]
            if not fits:
                raise HardcutError(f"clip {i + 1}: too short to reach a beat. Give it more footage or lower snap.")
            drop = int(round((hit - fits[-1]) * f))
            if drop > 0:
                if c.map:
                    m = c.map
                    for a in ("pos", "rate", "span", "sound"):
                        if getattr(m, a) is not None:
                            setattr(m, a, getattr(m, a)[:-drop])
                else:
                    c.src_n -= drop
                c.n -= drop
            t += (c.n - over) / f

    def _layout(self):
        self.starts, t = [], 0
        for i, c in enumerate(self.clips):
            head = self._window(i - 1)[2] if i else 0
            tail = self._window(i)[1] if i < len(self.cuts) else 0
            if head + tail > c.n:
                raise HardcutError(f"clip {i + 1} is {c.n} frames long but its cuts need {head + tail}. "
                                   "Use shorter transitions or more footage.")
            self.starts.append(t)
            t += c.n
            if i < len(self.cuts) and self.cuts[i] and self.cuts[i][0].mode == "overlap":
                t -= self._window(i)[0]
        self.total = t
        # (first frame, frames, recipe) of every transition on the timeline
        self.spans = [(self.starts[j + 1] - (n - h if c[0].mode == "butt" else 0), n, c)
                      for j, c in enumerate(self.cuts) if c for n, _, h in [self._window(j)]]

    def _join(self, j, tail, head):
        r, p, _ = self.cuts[j]
        n, nt, _ = self._window(j)
        for k in range(n):
            if r.mode == "overlap":
                a, b = tail[k], head[k]
            else:
                a, b = tail[min(k, nt - 1)], head[max(0, k - nt)]
            yield r.fn((k + .5) / n, 1 / n, a, b, p, k)

    def frames(self):
        carry = []
        for i, c in enumerate(self.clips):
            it = c.frames()
            nh = self._window(i - 1)[2] if i else 0
            nt = self._window(i)[1] if i < len(self.cuts) else 0
            head = [np.array(next(it)) for _ in range(nh)]
            if nh:
                yield from self._join(i - 1, carry, head)
            for _ in range(c.n - nh - nt):
                yield next(it)
            carry = [np.array(next(it)) for _ in range(nt)]

    def picture(self):
        """The finished frames when there are layers: cut, graded layers, look, then the rest on top."""
        try:
            for k, img in enumerate(self.frames()):
                clean = img.copy() if any(ly.keep and ly.first <= k < ly.first + ly.n for ly in self.layers) else None
                for ly in self.layers:
                    if ly.graded:
                        img = ly.draw(img, k, clean)
                if self.look:
                    img = looks.apply(img, self.look[0].id, self.look[1], k)
                for ly in self.layers:
                    if not ly.graded:
                        img = ly.draw(img, k, clean)
                yield img
        finally:
            for ly in self.layers:
                ly.close()

    def cut_frames(self, j):
        """Only the frames of transition j, for handing to another editor."""
        n, nt, nh = self._window(j)
        a, b = self.clips[j], self.clips[j + 1]
        yield from self._join(j, [np.array(f) for f in a.frames(a.n - nt)], [np.array(f) for f in b.frames(0, nh)])

    # --- sound ---

    def _place(self, bus, a, at):
        i = int(round(at * SR))
        if i < 0:
            a, i = a[-i:], 0
        a = a[:max(0, len(bus) - i)]
        bus[i:i + len(a)] += a

    def stems(self):
        f, n = float(self.fps), int(round(self.total / float(self.fps) * SR))
        clips, fx, music = (np.zeros((n, 2), np.float32) for _ in range(3))
        for i, c in enumerate(self.clips):
            a = c.audio()
            for j, side in ((i - 1, 0), (i, 1)):
                if 0 <= j < len(self.cuts):
                    cut = self.cuts[j]
                    m = int(self._window(j)[0] / f * SR) if cut and cut[0].mode == "overlap" else 240
                    m = min(m, len(a))
                    ramp = np.sin(np.linspace(0, math.pi / 2, m))[:, None].astype(np.float32)
                    if side == 0:
                        a[:m] *= ramp
                    else:
                        a[-m:] *= ramp[::-1]
            self._place(clips, a, self.starts[i] / f)
            for h, (t, name) in enumerate(c.hits):
                s, peak = sfx.make(name, i * 7 + h)
                self._place(fx, s, self.starts[i] / f + t - peak)
        clips *= self.volume
        for ly in self.layers:
            if ly.volume and ly.kind == "src" and ly.img is None:
                a = read_audio(ly.info, ly.cin, ly.length * ly.rate)
                if ly.rate != 1:
                    at = np.arange(int(ly.length * SR)) * ly.rate
                    a = np.stack([np.interp(at, np.arange(len(a)), a[:, c]) for c in (0, 1)], 1).astype(np.float32)
                m = min(480, len(a) // 2)
                a[:m] *= np.linspace(0, 1, m)[:, None]
                a[-m:] *= np.linspace(1, 0, m)[:, None]
                self._place(clips, a * ly.volume, ly.first / f)
        for q, (t0, m, (r, p, o)) in enumerate(self.spans):
            name = effect(r, o, self.sfx_on)
            if name:
                s, peak = sfx.make(name, q)
                self._place(fx, s, (t0 + m * r.sound_at) / f - peak)
        if self.music:
            a = read_audio(probe(self.music["src"]), self.music["in"], n / SR) * float(self.music.get("volume", .8))
            k = min(len(a), int(float(self.music.get("fade", .6)) * SR))
            if k:
                a[-k:] *= np.linspace(1, 0, k)[:, None] ** 2
            music[:len(a)] = a
        return clips, fx * self.sfx_level, music

    # --- output ---

    def render(self, out, fast=False, progress=None, crf=17):
        folder = os.path.dirname(os.path.abspath(out))
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".hardcut-") as d:
            look = None if self.layers else self.look          # with layers the look goes on under them, frame by frame
            lut = looks.bake(look[0].id, os.path.join(d, "look.cube")) if look else None
            v = os.path.join(d, "v.mp4" if not out.lower().endswith(".mov") else "v.mov")
            w = Writer(v, self.size, self.fps, "prores" if out.lower().endswith(".mov") else "h264", lut,
                       look[1]["strength"] if look else 1, 24 if fast else crf, fast)
            for k, img in enumerate(self.picture() if self.layers else self.frames()):
                w.write(looks.finish(img, k, look[1]) if look else img)
                if progress and k % 24 == 0:
                    progress(k, self.total)
            w.close()
            mix = sum(self.stems())
            mux(v, limit(mix), out)
        got = probe(out)
        frames = int(round(got["duration"] * float(self.fps)))
        if w.count != self.total or abs(frames - self.total) > 1:
            raise HardcutError(f"{out} came out {frames} frames long; the plan says {self.total}.")
        return {"output": out, "seconds": round(self.total / float(self.fps), 3), "frames": self.total,
                "size": list(self.size), "fps": float(self.fps),
                "cuts": [{"id": c[0].id, "at": round((t + n / 2) / float(self.fps), 3)} for t, n, c in self.spans]}


def limit(x, ceiling=.89):
    """Leave the mix untouched unless it would clip, then round off its peaks."""
    knee = .7
    a = np.abs(x)
    if not a.size or a.max() <= .99:
        return x.astype(np.float32)
    over = knee + (ceiling - knee) * np.tanh((a - knee) / (ceiling - knee))
    return np.where(a > knee, np.sign(x) * over, x).astype(np.float32)


def stem_file(path, a):
    write_wav(path, limit(a, .98))
    return path
