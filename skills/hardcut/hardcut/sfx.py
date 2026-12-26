"""Sound effects, synthesised from nothing, so there is nothing to license. Each returns (stereo, peak seconds)."""
import numpy as np

from .media import SR

SOUNDS = {}


def sound(name):
    def deco(fn):
        SOUNDS[name] = fn
        return fn
    return deco


def _t(d):
    return np.arange(int(d * SR)) / SR


def _norm(x, peak):
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    edge = min(len(x) // 8, 240)
    x[:edge] *= np.linspace(0, 1, edge)[:, None]
    x[-edge * 4:] *= np.linspace(1, 0, edge * 4)[:, None]
    return (x / (np.abs(x).max() + 1e-9) * peak).astype(np.float32)


def shaped(d, env, seed=0, n=2048):
    """Noise whose spectrum moves: env(freqs, seconds) -> gain."""
    hop, m = n // 4, int(d * SR)
    rng, win = np.random.default_rng(seed), np.hanning(n + 1)[:-1]
    f, out = np.fft.rfftfreq(n, 1 / SR), np.zeros((m + 2 * n, 2))
    noise = rng.normal(0, 1, (m + 2 * n, 2))
    for i in range(0, m + n, hop):
        g = env(f, (i - n / 2) / SR)[:, None]
        out[i:i + n] += np.fft.irfft(np.fft.rfft(noise[i:i + n] * win[:, None], axis=0) * g, n, axis=0) * win[:, None]
    return out[n // 2:n // 2 + m]


def band(f, c, width):
    """Log-frequency bell, width in octaves."""
    return np.exp(-(np.log2(np.maximum(f, 1) / c) / width) ** 2)


@sound("whoosh")
def whoosh(seed=0):
    d, pk = .8, .42

    def env(f, t):
        a = np.exp(-((t - pk) / (.14 if t < pk else .11)) ** 2)
        c = 260 + 2600 * a
        return a * (band(f, c, 1.0) + .5 * band(f, c / 3.2, .8)) / (1 + f / 5000)
    x, t = shaped(d, env, seed), _t(d)
    pan = np.clip((t - pk) / .3, -1, 1) * .6
    x[:, 0] *= np.sqrt((1 - pan) / 2)
    x[:, 1] *= np.sqrt((1 + pan) / 2)
    return _norm(x, .55), pk


@sound("impact")
def impact(seed=0):
    d = 1.5
    t = _t(d)
    body = np.sin(2 * np.pi * (40 * t + 82 * .045 * (1 - np.exp(-t / .045)))) * np.exp(-t / .3)
    body = np.tanh(body * 2.2)
    snap = shaped(d, lambda f, s: np.exp(-max(s, 0) / .035) * band(f, 1500, 1.9), seed)
    tail = shaped(d, lambda f, s: np.exp(-max(s, 0) / .33) * band(f, 190, 1.2), seed + 1)
    x = body[:, None] * .9 + snap / np.abs(snap).max() * .55 + tail / np.abs(tail).max() * .4
    return _norm(x, .85), .012


@sound("sub-drop")
def sub_drop(seed=0):
    t = _t(1.7)
    ph = 2 * np.pi * np.cumsum(30 + 72 * np.exp(-t / .42)) / SR
    return _norm(np.tanh(1.6 * np.sin(ph)) * np.minimum(1, t / .015) * np.exp(-t / .75), .8), .06


@sound("riser")
def riser(seed=0):
    d = 1.5
    t = _t(d)
    x = shaped(d, lambda f, s: max(0, s / d) ** 2.4 * band(f, 300 * 2 ** (4 * max(0, s) / d), .8), seed)
    ph = 2 * np.pi * np.cumsum(110 * 2 ** (2 * t / d)) / SR
    tone = sum(np.sin(ph * k * (1 + .003 * k)) / k for k in range(1, 6)) * (t / d) ** 2.6
    return _norm(x / np.abs(x).max() + .22 * tone[:, None], .5), d - .06


@sound("glitch")
def glitch(seed=0):
    d, rng = .55, np.random.default_rng(seed + 4)
    x, i = np.zeros((int(d * SR), 2)), 0
    while i < len(x):
        n = int(rng.choice([.012, .02, .035, .05]) * SR)
        t = np.arange(min(n, len(x) - i)) / SR
        kind = rng.integers(0, 4)
        if kind == 0:
            s = np.sign(np.sin(2 * np.pi * rng.uniform(80, 2400) * t))
        elif kind == 1:
            s = np.repeat(rng.normal(0, .6, len(t) // 11 + 1), 11)[:len(t)]
        elif kind == 2:
            s = np.sin(2 * np.pi * rng.uniform(2000, 7000) * t) * .5
        else:
            s = np.zeros(len(t))
        g = rng.uniform(.3, 1, 2)
        x[i:i + len(t)] = np.round(s * 8)[:, None] / 8 * g
        i += n
    return _norm(x * np.exp(-_t(d) / .3)[:, None], .38), .05


@sound("shutter")
def shutter(seed=0):
    def click(f, s, at, c, w):
        return (np.exp(-(s - at) / .009) if s >= at - .011 else 0) * band(f, c, w)
    x = shaped(.3, lambda f, s: click(f, s, .01, 2600, 1.3) + .8 * click(f, s, .085, 1500, 1.2)
               + .25 * click(f, s, .05, 5200, .6), seed, 512)
    return _norm(x, .7), .012


@sound("burn")
def burn(seed=0):
    d, pk, rng = 1.5, .65, np.random.default_rng(seed + 2)

    def env(f, t):
        a = np.exp(-((t - pk) / (.36 if t < pk else .4)) ** 2)
        return a * (band(f, 170, 1.4) + .28 * band(f, 1300, 1.3)) * rng.uniform(.75, 1.25)
    x = shaped(d, env, seed)
    x /= np.abs(x).max()
    for i in rng.integers(0, len(x) - 400, 110):
        a = np.exp(-((i / SR - pk) / .38) ** 2) * rng.uniform(.05, .5)
        x[i:i + 400] += (rng.normal(0, 1, 400) * np.exp(-np.arange(400) / 38))[:, None] * a * rng.uniform(.3, 1, 2)
    return _norm(x, .55), pk


@sound("projector")
def projector(seed=0):
    d, rng = .8, np.random.default_rng(seed)
    x = shaped(d, lambda f, s: .12 * band(f, 420, 1.3), seed)
    for i, at in enumerate(np.cumsum([.03] + [.042 + .0022 * j for j in range(15)])):
        j = int(at * SR)
        n = min(1500, len(x) - j)
        if n > 0:
            c = rng.normal(0, 1, n) * np.exp(-np.arange(n) / 90) + np.sin(np.arange(n) * .11) * np.exp(-np.arange(n) / 260)
            x[j:j + n] += c[:, None] * (.9 if i % 2 else .6)
    return _norm(x, .45), .4


@sound("rewind")
def rewind(seed=0):
    d = .75
    t, rng = _t(d), np.random.default_rng(seed)
    steps = np.repeat(rng.uniform(900, 3400, int(d * 42) + 1), SR // 42)[:len(t)]
    steps = np.convolve(steps, np.ones(500) / 500, "same")
    s = np.sin(2 * np.pi * np.cumsum(steps) / SR) * (.6 + .4 * np.sign(np.sin(2 * np.pi * 33 * t)))
    n = shaped(d, lambda f, q: band(f, 3000, 1.1) + .6 * band(f, 260, .7), seed)
    return _norm(s[:, None] * .5 + n / np.abs(n).max() * .7, .34), .02


def make(name, seed=0):
    from .media import HardcutError
    if name not in SOUNDS:
        raise HardcutError(f"No sound called '{name}'. Sounds: {', '.join(SOUNDS)}")
    return SOUNDS[name](seed)
