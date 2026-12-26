"""Moves inside one clip. fn(t, dt, img, p, ctx): t is seconds since the move began and can be negative.

ctx: k frame number, at, length of the clip in seconds, beats inside the clip, and `state` kept between frames.
"""
import math

import cv2

from .fx import Pose, bloom, clamp, ease_out, gain, noise1, overshoot, shoot, smooth, split_rgb
from .registry import P, recipe

X, Y = P(.5, 0, 1, "target across the frame"), P(.5, 0, 1, "target down the frame")


@recipe("punch-in", "camera", "A straight cut to a tighter frame of the same shot.",
        "Talking heads: land a key line, or hide a jump cut.", "Source smaller than the output, which goes soft.",
        zoom=P(1.18, 1.02, 2, "tightness"), hold=P(0, 0, 600, "seconds before cutting back, 0 stays in"), x=X, y=Y)
def punch_in(t, dt, img, p, ctx):
    if t < -1e-6 or (p["hold"] and t >= p["hold"]):
        return img
    q = Pose(p["zoom"])
    return shoot(img, q, q, (p["x"], p["y"]))


@recipe("snap-zoom", "camera", "A fast zoom that overshoots, settles and holds.",
        "Comedy, reactions, a detail the viewer must see.", "More than once a scene.", sound="whoosh", sound_at=.2,
        zoom=P(1.55, 1.1, 4, "how close"), attack=P(.22, .05, 1, "seconds to get there"),
        hold=P(1.2, 0, 60, "seconds held"), release=P(.35, 0, 3, "seconds to ease back, 0 stays in"), x=X, y=Y)
def snap_zoom(t, dt, img, p, ctx):
    lz = math.log(p["zoom"])

    def pose(v):
        e = overshoot(v / p["attack"] * .55, .0, .95, 5.2) if v > 0 else 0
        out = v - p["attack"] - p["hold"]
        if p["release"] and out > 0:
            e *= 1 - smooth(out / p["release"])
        return Pose(math.exp(lz * e))
    p0, p1 = pose(t - dt * .3), pose(t + dt * .3)
    return img if max(abs(p0.z - 1), abs(p1.z - 1)) < 1e-4 else shoot(img, p0, p1, (p["x"], p["y"]))


@recipe("impact-shake", "camera", "The camera takes the hit: a hard kick that dies away.",
        "Punches, landings, explosions, bass drops.", "Without something on screen that causes it.",
        sound="impact", sound_at=0, power=P(1, .1, 3, "strength"), length=P(.6, .15, 3, "seconds to settle"))
def impact_shake(t, dt, img, p, ctx):
    if t < -dt / 2 or t > p["length"]:
        return img

    def pose(v):
        d = (1 - clamp(v / p["length"])) ** 2.2 * p["power"]
        f = v * 17
        return Pose(1 + .075 * d, noise1(f, 3) * 2.6 * d, noise1(f, 1) * .034 * d, noise1(f * 1.13, 2) * .05 * d)
    d = (1 - clamp(t / p["length"])) ** 3 * p["power"]
    out = shoot(img, pose(t - dt * .35), pose(t + dt * .35))
    return split_rgb(gain(out, 1 + .35 * d), img.shape[1] * .006 * d)


@recipe("handheld", "camera", "Breathing, human camera drift on a locked-off shot.",
        "Tripod, stock, screen or AI shots that feel dead.", "Footage that already moves.",
        amount=P(1, .1, 4, "how loose the hands are"), speed=P(1, .3, 3, "nerves"))
def handheld(t, dt, img, p, ctx):
    s = (ctx["k"] * dt) * p["speed"]
    a = p["amount"]

    def pose(v):
        return Pose(1 + .035 * a, .55 * a * (noise1(v * .7, 1) + .3 * noise1(v * 2.3, 2)),
                    .0085 * a * (noise1(v * .9, 3) + .35 * noise1(v * 3.1, 4)),
                    .012 * a * (noise1(v * .8, 5) + .35 * noise1(v * 2.7, 6)))
    return shoot(img, pose(s), pose(s + dt * .5 * p["speed"]))


@recipe("slow-push", "camera", "A creeping push that lasts the whole shot.",
        "Tension, a confession, giving a still some life.", "Shots under two seconds.",
        zoom=P(1.12, 1.01, 2, "size by the end"), direction=P("in", choices=("in", "out"), help="push in or pull out"),
        x=X, y=Y)
def slow_push(t, dt, img, p, ctx):
    f = clamp(ctx["k"] * dt / max(dt, ctx["length"] - dt))
    z = math.exp(math.log(p["zoom"]) * (f if p["direction"] == "in" else 1 - f))
    return shoot(img, Pose(z), Pose(z), (p["x"], p["y"]))


@recipe("dutch-tilt", "camera", "The horizon tips over and stays wrong.",
        "Villains, panic, something turning bad.", "A story where nothing is wrong.", sound="sub-drop", sound_at=.2,
        degrees=P(9, -25, 25, "tilt, negative goes the other way"), attack=P(.5, .1, 3, "seconds to tip"))
def dutch_tilt(t, dt, img, p, ctx):
    h, w = img.shape[:2]

    def pose(v):
        r = overshoot(v / p["attack"] * .6, .1, .9, 4.6) * p["degrees"] if v > 0 else 0
        a = abs(math.radians(r))
        return Pose(math.cos(a) + w / h * math.sin(a), r)          # just tight enough to keep the corners full
    return img if t < 0 else shoot(img, pose(t - dt * .3), pose(t + dt * .3))


@recipe("beat-pulse", "camera", "The frame bumps on every beat.",
        "Music edits, dance, product hype.", "Without music; it needs a beat grid.",
        amount=P(.07, .01, .4, "bump size"), glow=P(.35, 0, 1, "light on each bump"))
def beat_pulse(t, dt, img, p, ctx):
    past = [b for b in ctx["beats"] if b <= ctx["k"] * dt + dt * .5]
    if not past:
        return img
    v = ctx["k"] * dt - past[-1]

    def e(x):
        return math.exp(-max(0, x) * 11)
    out = shoot(img, Pose(1 + p["amount"] * e(v)), Pose(1 + p["amount"] * e(v + dt * .5)))
    return bloom(out, 140, p["glow"] * e(v)) if p["glow"] * e(v) > .03 else out


@recipe("echo-trail", "camera", "Moving things leave a fading trail of themselves.",
        "Dance, fights, dreams, being drunk or fast.", "Handheld shots, where everything smears.",
        length=P(1.2, .1, 20, "seconds it lasts"), decay=P(.84, .5, .97, "how long the trail lives"),
        blend=P("lighten", choices=("lighten", "average"), help="lighten suits dark scenes"))
def echo_trail(t, dt, img, p, ctx):
    s = ctx["state"]
    if t < -dt / 2 or t > p["length"]:
        s.pop("trail", None)
        return img
    d = p["decay"] * min(1, ease_out((p["length"] - t) / .25))
    old = s.get("trail")
    if old is None:
        s["trail"] = img
    elif p["blend"] == "lighten":
        s["trail"] = cv2.max(img, gain(old, d))
    else:
        s["trail"] = cv2.addWeighted(old, d * .9, img, 1 - d * .9, 0)
    return s["trail"]
