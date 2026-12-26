"""Time. fn(n, fps, at, p) returns a Map. `at` is a source frame, `n` the source length."""
from dataclasses import dataclass

import cv2
import numpy as np

from .fx import Pose, bloom, ease_out, shoot, smooth, tape
from .registry import P, recipe


@dataclass
class Map:
    pos: np.ndarray             # source frame, fractional, shown at each output frame
    rate: np.ndarray            # source frames of sound played during each output frame
    post: object = None         # post(k, img): finish output frame k
    span: np.ndarray = None     # source frames the shutter covers; default |rate|
    sound: np.ndarray = None    # where the sound starts at each frame; default pos


def _ones(pos):
    return np.ones(len(pos))


def _integrate(n, rate, sub=8):
    pos, out = 0.0, []
    while pos <= n - 1:
        out.append(pos)
        for _ in range(sub):
            pos += rate(pos) / sub
    return np.array(out)


@recipe("hero-ramp", "speed", "Rush in, hang in slow motion on the moment, snap back to speed.",
        "The peak of any action: a jump, a hit, a turn, a reveal.", "A moment the viewer cannot pick out.",
        sound="sub-drop", sound_at=0, fast=P(2.6, 1, 8, "speed on the way in"), slow=P(.25, .08, .9, "speed at the peak"),
        lead=P(.8, .1, 5, "source seconds of rush before the moment"),
        hang=P(.35, .05, 3, "source seconds kept slow"), ease=P(.14, .02, 1, "source seconds to brake"))
def hero_ramp(n, fps, at, p):
    lead, hang, ease = p["lead"] * fps, p["hang"] * fps, p["ease"] * fps

    def rate(x):
        into = smooth((x - (at - lead)) / ease)                      # 1x -> fast
        brake = smooth((x - (at - ease)) / ease)                     # fast -> slow
        out = smooth((x - (at + hang)) / (ease * 1.5))               # slow -> 1x
        v = 1 + (p["fast"] - 1) * into
        v = v * (p["slow"] / v) ** brake
        return v * (1 / v) ** out
    pos = _integrate(n, rate)
    return Map(pos, np.gradient(pos) if len(pos) > 1 else _ones(pos))


@recipe("velocity", "speed", "Speed pumps with the music: a burst on every beat, then a glide into slow motion.",
        "TikTok and AMV edits, sport, cars, characters. Needs a shot that keeps moving.",
        "Static shots, and talking.", fast=P(3.2, 1, 8, "speed on the beat"),
        slow=P(.35, .08, 1, "speed between beats"), beat=P(0, 0, 4, "seconds between bursts, 0 follows the music"),
        decay=P(.28, .05, .9, "how much of the beat the burst lasts"))
def velocity(n, fps, at, p):
    per = p["beat"] or .5
    pos, x, sub = [], 0.0, 8
    while x <= n - 1:
        k = len(pos)
        pos.append(x)
        for j in range(sub):
            u = (((k + (j + .5) / sub) / fps - p.get("lead", 0)) / per) % 1.0
            burst = smooth(1 - u / p["decay"]) if u < p["decay"] else 0
            lift = smooth((u - .9) / .1)                             # lean in just before the next beat
            x += (p["slow"] + (p["fast"] - p["slow"]) * max(burst, .35 * lift)) / sub
    pos = np.array(pos)
    return Map(pos, np.gradient(pos) if len(pos) > 1 else _ones(pos))


@recipe("freeze-hit", "speed", "Time stops on the frame, the picture punches in, then life goes on.",
        "Introducing a character, a stat, a punchline.", "A frame with a blink or motion blur; pick a clean one.",
        sound="shutter", sound_at=0, hold=P(1.1, .2, 10, "seconds frozen"), zoom=P(1.12, 1, 2, "push during the freeze"),
        wash=P(.55, 0, 1, "how grey the freeze goes"), x=P(.5, 0, 1, "target across"), y=P(.5, 0, 1, "target down"))
def freeze_hit(n, fps, at, p):
    i, m = int(round(at)), max(2, int(round(p["hold"] * fps)))
    pos = np.concatenate([np.arange(0, i), np.full(m, i), np.arange(i, n)])

    def post(k, img):
        j = k - i
        if not 0 <= j < m:
            return img
        e = ease_out(j / (m * .5), 4)
        q = 1 + (p["zoom"] - 1) * (.55 * ease_out(j / 4, 2) + .45 * e)
        img = shoot(img, Pose(q), Pose(q), (p["x"], p["y"]))
        g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        img = cv2.addWeighted(img, 1 - p["wash"] * ease_out(j / 3), g, p["wash"] * ease_out(j / 3), 0)
        flash = max(0, 1 - j / 4)
        return cv2.convertScaleAbs(bloom(img, 120, flash), alpha=1 + 1.6 * flash) if flash else img
    rate = _ones(pos)
    rate[i:i + m] = 0
    return Map(pos, rate, post, _ones(pos))


@recipe("beat-stutter", "speed", "The same instant fires again and again, tighter each time.",
        "A drum fill, a word, a trick landing.", "Long repeats; keep the slice under a quarter second.",
        sound="glitch", sound_at=0, slice=P(.17, .04, 1, "seconds in each repeat"), repeats=P(4, 2, 16, "times it fires"),
        zoom=P(.08, 0, .5, "extra zoom each time"))
def beat_stutter(n, fps, at, p):
    i, m, r = int(round(at)), max(1, int(round(p["slice"] * fps))), int(p["repeats"])
    pos = np.concatenate([np.arange(0, i), np.tile(np.arange(i, i + m), r), np.arange(i + m, n)]).clip(0, n - 1)

    def post(k, img):
        j = k - i
        if not 0 <= j < m * r:
            return img
        z, age = 1 + p["zoom"] * (j // m), j % m
        return shoot(img, Pose(z * (1 + .05 * .4 ** age)), Pose(z * (1 + .05 * .4 ** (age + .5))))
    return Map(pos, _ones(pos), post)


@recipe("tape-rewind", "speed", "Hit rewind: the shot spools backwards through a dirty tape deck.",
        "'Let me explain', undoing something, replays.", "Serious drama.", sound="rewind", sound_at=0,
        back=P(1.2, .2, 20, "source seconds wound back"), speed=P(2.5, .5, 10, "rewind speed"),
        dirt=P(1, 0, 2, "tape damage"))
def tape_rewind(n, fps, at, p):
    i = int(round(at))
    j = max(0, i - int(round(p["back"] * fps)))
    back = np.arange(i, j, -p["speed"])
    pos = np.concatenate([np.arange(0, i), back, np.arange(j, n)])

    def post(k, img):
        return tape(img, k, p["dirt"]) if p["dirt"] and i <= k < i + len(back) else img
    rate = _ones(pos)
    rate[i:i + len(back)] = -p["speed"]
    return Map(pos, rate, post)


@recipe("step-print", "speed", "Smeared, staggered slow motion: few frames, long shutter.",
        "Loneliness in a crowd, neon nights, chases that feel like memory.", "Fine detail or on-screen text.",
        rate=P(8, 3, 15, "new pictures a second"), slow=P(.6, .2, 1, "speed"),
        length=P(2, .3, 60, "source seconds it covers"))
def step_print(n, fps, at, p):
    end = min(n, at + p["length"] * fps)
    hold = max(1, int(round(fps / p["rate"])))
    m = int((end - at) / p["slow"])
    head, run = np.arange(0, int(at)), at + np.arange(m) * p["slow"]
    tail = np.arange(int(end), n)
    pos = np.concatenate([head, at + (np.arange(m) // hold * hold) * p["slow"], tail])
    rate, span = _ones(pos), _ones(pos)
    rate[len(head):len(head) + m] = p["slow"]
    span[len(head):len(head) + m] = hold * 2.2                       # a shutter longer than the frame it feeds
    return Map(pos, rate, None, span, np.concatenate([head, run, tail]))
