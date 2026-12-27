"""Colour. Each look is a function on display-referred Rec.709 RGB, baked to a 33-point .cube any editor reads,
plus film finishing (halation, grain, vignette) that a LUT cannot carry."""
import os

from functools import lru_cache

import cv2
import numpy as np

from .fx import bloom, grain, vignette
from .registry import P, RECIPES, recipe

SIZE = 33
W = np.array([.2126, .7152, .0722])


def luma(c):
    return (c * W).sum(-1, keepdims=True)


def curve(x, contrast=1.0, pivot=.4, toe=0.0, white=1.0):
    """Filmic S: power around a pivot with a smooth shoulder, so nothing clips hard."""
    x = np.clip(x, 0, 1)
    y = np.where(x < pivot, pivot * (x / pivot) ** contrast,
                 1 - (1 - pivot) * ((1 - x) / (1 - pivot)) ** contrast)
    return toe + y * (white - toe)


def sat(c, s):
    y = luma(c)
    return y + (c - y) * s


def split(c, shadow, high, amount=1.0):
    """Push shadows and highlights towards two colours without moving brightness."""
    y = np.clip(luma(c), 0, 1)
    sh, hi = np.array(shadow, float), np.array(high, float)
    d = (sh - (sh * W).sum()) * (1 - y) ** 1.6 + (hi - (hi * W).sum()) * y ** 1.2
    return c + d * amount * np.clip(y * 7, 0, 1)            # leave true black alone


def dense(c, k):
    """Film-style colour: saturated colours get darker, not neon."""
    s = c.max(-1, keepdims=True) - c.min(-1, keepdims=True)
    return c * (1 - k * s)


def _look(id, summary, use, avoid, halation=0.0, grain_=0.0, vig=0.0):
    def deco(fn):
        recipe(id, "look", summary, use, avoid, strength=P(1, 0, 1, "blend with the original"),
               halation=P(halation, 0, 2, "red glow around lights"), grain=P(grain_, 0, 3, "film grain"),
               vignette=P(vig, 0, 1, "corner falloff"))(fn)
        return fn
    return deco


@_look("teal-orange", "Skin stays warm, everything behind it goes teal.",
       "Action, travel, cars, YouTube cinematics.", "Food, and anything meant to look natural.", .25, .5, .25)
def teal_orange(c):
    c = split(curve(c, 1.22, .38), (-.07, .015, .075), (.075, .015, -.075))
    warm = np.clip((c[..., :1] - c[..., 2:]) * 3, 0, 1)
    return sat(c, .92 + .22 * warm)


@_look("bleach-bypass", "Silver left in the print: hard contrast, thin colour.",
       "War, grit, sport, training montages.", "Beauty, kids, weddings.", 0, 1.1, .3)
def bleach_bypass(c):
    y = luma(c)
    over = np.where(y < .5, 2 * c * y, 1 - 2 * (1 - c) * (1 - y))
    return curve(sat(c * .45 + over * .55, .48), 1.12, .42)


@_look("print-film", "A cinema print: soft shoulder, dense colour, warm lights, cool blacks.",
       "The safe choice for almost anything.", "Footage still in log; convert it first.", .4, .7, .18)
def print_film(c):
    c = dense(curve(c, 1.2, .36, .012, .965), .16)
    c = split(c, (-.012, .008, .022), (.04, .012, -.045))
    return sat(c, 1.06)


@_look("noir", "Black and white through a red filter.",
       "Crime, portraits, fashion, hiding mixed lighting.", "Scenes that rely on colour to be read.", .15, 1.3, .45)
def noir(c):
    y = (c * np.array([.55, .35, .10])).sum(-1, keepdims=True)
    return np.repeat(curve(y, 1.42, .34, .008, .985), 3, -1)


@_look("day-for-night", "Daylight turned to moonlight.",
       "Faking night from an overcast or backlit day shot.", "Shots with bright sky in frame.", .2, .7, .5)
def day_for_night(c):
    y = luma(c)
    c = y + (c - y) * .42                                    # eyes lose colour in the dark
    return curve(c * np.array([.50, .66, .98]), 1.18, .3)


@_look("super-8", "Home movie: milky blacks, rosy mids, yellow lights.",
       "Memories, summers, weddings, fake archive.", "Corporate and tech.", .7, 2.0, .5)
def super_8(c):
    c = curve(c, 1.06, .42, .075, .93)
    c = split(c, (.045, -.012, .03), (.085, .045, -.12))
    return sat(c, .82)


@_look("neon-night", "Magenta and cyan push against crushed blacks.",
       "Clubs, cities at night, gaming, crypto.", "Daylight, and natural skin.", .8, .5, .35)
def neon_night(c):
    c = curve(c, 1.34, .33)
    m = np.array([[1.10, -.16, .20], [-.06, .92, .12], [.12, -.02, 1.12]])
    c = split(np.clip(c @ m.T, 0, 1), (.02, -.02, .10), (.07, -.035, .05))
    return sat(c, 1.28)


@_look("golden-hour", "Late sun, whatever time you shot it.",
       "Travel, lifestyle, romance, farms, food.", "Night, snow, clean product white.", .5, .35, .15)
def golden_hour(c):
    c = np.clip(c, 0, 1) ** np.array([.88, .96, 1.12])
    c = split(curve(c, 1.08, .4, .018, .985), (.03, 0, -.015), (.075, .025, -.11))
    return sat(c, 1.12)


def bake(id, path):
    g = np.linspace(0, 1, SIZE)
    b, gr, r = np.meshgrid(g, g, g, indexing="ij")          # .cube order: red changes fastest
    out = np.clip(RECIPES[id].fn(np.stack([r, gr, b], -1).astype(np.float64)), 0, 1).reshape(-1, 3)
    with open(path, "w") as f:
        f.write(f'TITLE "HARDCUT {id}"\nLUT_3D_SIZE {SIZE}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        f.writelines("%.6f %.6f %.6f\n" % tuple(x) for x in out)
    return path


@lru_cache(4)
def cube(id):
    """The look for every 8-bit colour, packed so that a frame is one table lookup."""
    g = np.arange(256) / 255
    gr, b = np.meshgrid(g, g, indexing="ij")
    out = np.zeros((256, 256, 256), np.uint32)              # indexed blue, green, red: a little-endian RGB pixel
    for i, r in enumerate(g):
        c = np.clip(RECIPES[id].fn(np.stack([np.full_like(b, r), gr, b], -1)), 0, 1) * 255 + .5
        c = c.astype(np.uint32)
        out[:, :, i] = (c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16).T
    return out.ravel()


def apply(img, id, p, k):
    """A look on one frame in memory, for a single clip or layer."""
    img = finish(img, k, p)
    px = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)).view(np.uint32)[..., 0] & 0xFFFFFF
    out = np.ascontiguousarray(cube(id)[px]).view(np.uint8).reshape(*img.shape[:2], 4)[..., :3]
    return cv2.addWeighted(img, 1 - p["strength"], out, p["strength"], 0) if p["strength"] < 1 else np.ascontiguousarray(out)


def bake_all(folder):
    os.makedirs(folder, exist_ok=True)
    return [bake(r.id, os.path.join(folder, f"HARDCUT_{r.id}.cube")) for r in RECIPES.values() if r.kind == "look"]


def finish(img, k, p):
    """Before the LUT, where it happens on real film: halation in the stock, grain in the negative."""
    if p["halation"] > 0:
        img = bloom(img, 165, p["halation"] * .75, .018, (1, .3, .1))
    if p["grain"] > 0:
        img = grain(img, k, p["grain"] * .22)
    if p["vignette"] > 0:
        img = vignette(img, p["vignette"])
    return img
