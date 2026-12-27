"""Find the beat grid in a piece of music."""
import numpy as np

from .media import SR, HardcutError, probe, read_audio


def find(path, limit=600):
    info = probe(path)
    if not info["audio"]:
        raise HardcutError(f"{path} has no sound to find beats in.")
    x = read_audio(info, 0, min(limit, info["duration"])).mean(1)
    hop, n = 480, 2048                                      # 100 frames a second
    if len(x) < SR * 3:
        raise HardcutError("Give me at least three seconds of music.")
    m = (len(x) - n) // hop
    idx = np.arange(n)[None] + hop * np.arange(m)[:, None]
    mag = np.concatenate([np.abs(np.fft.rfft(x[i] * np.hanning(n), axis=1)) for i in np.array_split(idx, m // 500 + 1)])
    f = np.fft.rfftfreq(n, 1 / SR)
    bands = [np.log1p(20 * mag[:, (f >= a) & (f < b)].mean(1)) for a, b in ((25, 160), (160, 2000), (2000, 12000))]
    flux = sum(w * np.maximum(0, np.diff(b, prepend=b[0])) / (b.std() + 1e-9) for w, b in zip((2, 1, 1), bands))
    flux = np.convolve(flux, [.25, .5, .25], "same")
    flux = np.maximum(0, flux - np.convolve(flux, np.ones(40) / 40, "same"))
    if flux.max() <= 0:
        raise HardcutError("No beat found. The track is silent or has no attacks.")
    # score every tempo by how well a grid of that period lines up with the attacks
    best = (-1, 120, 0)
    t = np.arange(m)
    for bpm in np.arange(70, 180, .25):
        per = 6000 / bpm
        z = (flux * np.exp(-2j * np.pi * t / per)).sum() + .5 * (flux * np.exp(-4j * np.pi * t / per)).sum()
        score = abs(z) * np.exp(-.5 * (np.log2(bpm / 120) / .9) ** 2)
        if score > best[0]:
            best = (score, bpm, per)
    _, bpm, per = best
    phases = np.arange(0, per, .5)
    grid = [flux[np.minimum(m - 1, np.round(np.arange(p, m, per)).astype(int))].mean() for p in phases]
    first = phases[int(np.argmax(grid))]
    # that grid is only as fine as the search, so pull it onto the attacks it found and fit a line through them
    for reach in (8, 5, 4):
        k = np.arange(int((m - 1 - first) / per) + 1)
        near = np.round(first + k * per).astype(int)
        w = np.arange(-reach, reach + 1)
        near = near[(near >= reach + 1) & (near < m - reach - 1)]
        k = np.round((near - first) / per)
        hits = near + w[np.argmax(flux[near[:, None] + w], axis=1)]
        a, b, c = flux[hits - 1], flux[hits], flux[hits + 1]
        curve = a - 2 * b + c
        fine = hits + np.where(curve < 0, .5 * (a - c) / np.where(curve < 0, curve, 1), 0).clip(-.5, .5)
        if len(k) > 3 and b.sum() > 0:
            slope, start = np.polyfit(k, fine, 1, w=np.sqrt(b + 1e-9))
            if abs(slope / per - 1) < .03:
                per, first = slope, start
    bpm = 6000 / per
    first -= per * np.floor((first * hop + n * .77) / SR * 100 / per)
    beats = (np.arange(first, m, per) * hop + n * .77) / SR         # an attack shows before the window is centred on it
    # how much of the attack energy sits on the grid; 0 is noise
    on = max(grid) / (flux.mean() + 1e-9)
    out = [round(max(0.0, float(b)), 3) for b in beats if -.02 <= b < info["duration"]]
    return {"bpm": round(float(bpm), 2), "beats": out, "confidence": round(float(min(1, on / 8)), 2), **shape(mag, f, hop, out)}


def shape(mag, f, hop, beats):
    """The song's quiet and loud stretches, and its drops: where the bass comes in hard and stays."""
    if len(beats) < 9:
        return {"sections": [], "drops": []}
    power = mag ** 2
    low, full = power[:, (f >= 30) & (f < 150)].mean(1), power.mean(1)
    edge = [min(len(low) - 1, int(b * SR / hop)) for b in beats]
    per = lambda x: np.array([x[a:max(a + 1, b)].mean() for a, b in zip(edge, edge[1:])]) ** .5         # noqa: E731
    bass, loud = per(low), per(full)
    bass, loud = bass / (np.percentile(bass, 90) + 1e-9), loud / (np.percentile(loud, 90) + 1e-9)
    drops = []
    for i in range(4, len(bass) - 4):
        before, after = np.sort(bass[i - 4:i])[:3].mean(), bass[i:i + 8]
        if bass[i] > .5 and after.min() > .3 and before < .45 * after.mean() and bass[i] > 1.6 * bass[i - 1] and (not drops or i - drops[-1] > 8):
            drops.append(i)
    # half-bars smoothed, then split into silent, quiet, mid and loud
    k = np.array([np.median(loud[max(0, i - 1):i + 2]) for i in range(len(loud))])
    level = np.digitize(k, [.08, .3, .7])
    sections, a = [], 0
    for i in range(1, len(level) + 1):
        if i == len(level) or level[i] != level[a]:
            if i - a < 3 and sections:
                sections[-1]["to"] = beats[i]
            else:
                name = ("silent", "quiet", "mid", "loud")[level[a]]
                if sections and sections[-1]["level"] == name:
                    sections[-1]["to"] = beats[i]
                else:
                    sections.append({"from": beats[a], "to": beats[i], "level": name})
            a = i
    return {"sections": sections, "drops": [beats[i] for i in drops]}
