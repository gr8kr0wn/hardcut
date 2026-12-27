"""What an agent needs to see: `watch` studies footage before the edit, `review` studies the edit before delivery."""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import vision
from .media import HardcutError, probe, read_frames, standard_fps
from .text import BUILT_IN, HERE

SMALL = 320


def _font(px):
    return ImageFont.truetype(os.path.join(HERE, BUILT_IN["montserrat"]), px)


def sheet(cells, path, columns=6, width=1800):
    """cells: [(uint8 RGB, caption)] -> one labelled picture."""
    h, w = cells[0][0].shape[:2]
    cw = width // columns - 6
    ch = int(cw * h / w)
    bar = 24
    rows = math.ceil(len(cells) / columns)
    im = Image.new("RGB", (columns * (cw + 6), rows * (ch + bar + 6)), (18, 18, 18))
    dr, f = ImageDraw.Draw(im), _font(13)
    for i, (img, label) in enumerate(cells):
        x, y = i % columns * (cw + 6) + 3, i // columns * (ch + bar + 6) + 3
        im.paste(Image.fromarray(cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)), (x, y + bar))
        while label and f.getlength(label) > cw - 4:
            label = label[:-1]
        dr.text((x + 2, y + 4), label, (255, 212, 0), font=f)
    im.save(path, quality=88)
    return path


def _small(info):
    w = SMALL
    return w, max(16, int(round(w * info["height"] / info["width"] / 2)) * 2)


def study(info, start, count, fps):
    """Per frame: motion, its direction, where it is, brightness, detail, and how unlike the frame before."""
    size = _small(info)
    w, h = size
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    prev = hist0 = None
    rows, thumbs = [], []
    gx = (np.arange(w) + .5) / w
    for k, img in enumerate(read_frames(info, start, count, size, fps)):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        hist /= hist.sum()
        lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1), cv2.CV_32F))
        r = {"light": float(g.mean()) / 255, "detail": float(np.percentile(lap, 98)), "jump": 0.0, "move": 0.0,
             "dx": 0.0, "dy": 0.0, "x": .5, "zoom": 0.0}
        if prev is not None:
            r["same"] = float(np.abs(g.astype(np.int16) - prev).mean())
            r["jump"] = .5 * float(np.abs(hist - hist0).sum()) + min(1, r["same"] / 60)
            fl = dis.calc(prev, g, None)
            dx, dy = np.median(fl[..., 0]), np.median(fl[..., 1])
            own = np.hypot(fl[..., 0] - dx, fl[..., 1] - dy)               # what moves against the camera
            own = np.where(own > max(.6, np.percentile(own, 85)), own, 0)
            r.update(move=float(np.hypot(fl[..., 0], fl[..., 1]).mean()) / w * fps, dx=float(dx) / w * fps, dy=float(dy) / w * fps,
                     act=float(own.mean()) / w * fps)
            weight = own.sum(0) + lap.sum(0) * .02
            if weight.sum() > 1:
                r["x"] = float((weight * gx).sum() / weight.sum())
        else:
            r["same"], r["act"] = 99.0, 0.0
        prev, hist0 = g, hist
        rows.append(r)
        thumbs.append(img if k % max(1, int(fps // 6)) == 0 else None)
    return rows, thumbs


def boundaries(rows, fps, known=None):
    """Frames where the source itself cuts to another shot. known: cuts we made, which may sit right beside one."""
    j = np.array([r["jump"] for r in rows])
    out = [0]
    for k in range(1, len(j)):
        around = [q for q in (*range(max(1, k - 6), k), *range(k + 1, min(len(j), k + 7))) if not known or not any(abs(q - c) <= 1 for c in known)]
        near = j[around]
        if j[k] > .42 and j[k] > 2.2 * (np.median(near) if len(near) else 0) + .1 \
                and j[k] >= near.max(initial=0) * (1 if known is None else 1.8) and k - out[-1] >= (max(3, fps // 6) if known is None else 1):
            out.append(k)
    return out + [len(j)]


def way(dx, dy):
    if math.hypot(dx, dy) < .06:
        return "still"
    return ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")


def watch(paths, folder, start=0.0, end=None):
    """Find the shots in each file, and in each shot the moment, the movement and the subject."""
    os.makedirs(folder, exist_ok=True)
    files, sheets = [], []
    for n, p in enumerate(paths, 1):
        info = probe(p)
        if not info["video"]:
            raise HardcutError(f"{p} has no picture.")
        stop = min(info["duration"], end or 1e9)
        if start >= stop:
            raise HardcutError(f"{p}: --from {start:g} is past the end ({info['duration']:.1f}s).")
        fps = float(min(standard_fps(info["fps"]), 30))
        rows, thumbs = study(info, start, max(1, int((stop - start) * fps)), fps)
        cuts, shots, cells = boundaries(rows, fps), [], []
        size = (640, max(16, int(round(640 * info["height"] / info["width"] / 2)) * 2))
        find, faces = vision.Faces(*size), []
        for k, img in enumerate(read_frames(info, start, max(1, int((stop - start) * 4)), size, 4)):
            faces.append((start + k / 4, [(round(c[0] / size[0], 2), round(c[2] / size[1], 2)) for c in find(img) if c[2] > .06 * size[1]]))
        for a, b in zip(cuts, cuts[1:]):
            part = rows[a:b]
            act = np.array([r["act"] + .4 * r["move"] for r in part])
            if len(act) > 2:
                act[0] = 0                                       # the first frame is measured against the shot before
            smooth = np.convolve(act, np.ones(5) / 5, "same")
            edge = min(3, len(act) // 4)                         # the last frames may already smear into the next shot
            peak = edge + int(np.argmax(smooth[edge:len(act) - edge]))
            dx, dy = (float(np.mean([r[q] for r in part[1:] or part])) for q in ("dx", "dy"))
            light = float(np.mean([r["light"] for r in part]))
            detail = float(np.median([r["detail"] for r in part]))
            still = sum(r["same"] < .15 for r in part[1:]) / max(1, len(part) - 1)
            notes = [t for t, on in (("black", light < .02), ("dark", .02 <= light < .1), ("blown out", light > .88),
                                     ("soft or out of focus", detail < 4 and light >= .02), ("frozen picture", still > .9)) if on]
            third = max(1, len(part) // 3)
            xs = [round(float(np.median([r["x"] for r in part[q:q + third] or part])), 2) for q in range(0, third * 3, third)]
            s = {"in": round(start + a / fps, 3), "out": round(start + b / fps, 3), "seconds": round((b - a) / fps, 2),
                 "peak": round(start + (a + peak) / fps, 2), "energy": round(float(np.mean(act)), 2), "peak_energy": round(float(smooth.max()), 2),
                 "camera": way(dx, dy), "focus": xs[1] if max(xs) - min(xs) < .12 else
                 [[round((b - a) / fps * q, 2), x] for q, x in zip((.1, .5, .9), xs)], "light": round(light, 2)}
            here = [f for t, f in faces if s["in"] <= t < s["out"] and f]
            if here:                                              # a face beats a guess from movement
                s["faces"] = max(len(f) for f in here)
                s["face_height"] = max(f[0][1] for f in here)
                s["focus"] = round(float(np.median([f[0][0] for f in here])), 2)
            if notes:
                s["notes"] = notes
            shots.append(s)
            picks = [a + (b - a) // 8, a + peak, b - 1 - (b - a) // 8]
            for tag, q in zip(("in", "PEAK", "out"), picks):
                th = next((thumbs[j] for d in range(12) for j in (q - d, q + d) if a <= j < b and thumbs[j] is not None), None)
                if th is not None:
                    cells.append((th, f"#{len(shots)} {tag} {start + q / fps:.1f}s"))
        name = os.path.join(folder, f"{n:02d}_{os.path.splitext(os.path.basename(p))[0]}")
        for i in range(0, len(cells), 48):
            sheets.append(sheet(cells[i:i + 48], f"{name}_{i // 48 + 1}.jpg"))
        files.append({"src": os.path.abspath(p), "size": [info["width"], info["height"]], "fps": round(float(info["fps"]), 3),
                      "seconds": round(info["duration"], 2), "sound": info["audio"], "shots": shots})
    return {"files": files, "sheets": sheets,
            "reading": "energy is how much moves. peak is the busiest moment, not always the best one, and focus is where the biggest "
                       "face is, or without one a guess from movement.  Look at the sheets before you trust either."}


def outline(e):
    """The plan as it will play."""
    f = float(e.fps)
    beats = [b - e.music["in"] for b in e.grid["beats"]] if e.grid else []
    clips = [{"clip": i + 1, "src": os.path.basename(str(c.d["src"])), "start": round(s / f, 3), "seconds": round(c.n / f, 3)}
             for i, (c, s) in enumerate(zip(e.clips, e.starts))]
    cuts = []
    for i in range(len(e.clips) - 1):
        t = e.when(f"clip {i + 2}", "cut")
        c = {"at": round(t, 3), "move": e.cuts[i][0].id if e.cuts[i] else "cut"}
        if beats:
            c["off_beat"] = round(min((t - b for b in beats), key=abs), 3)
        cuts.append(c)
    return {"seconds": round(e.total / f, 3), "size": list(e.size), "fps": f, "clips": clips, "cuts": cuts,
            "layers": [{"layer": ly.name, "kind": ly.kind, "start": round(ly.first / f, 3), "end": round((ly.first + ly.n) / f, 3)}
                       for ly in e.layers]}


def advice(e):
    """Things a careful editor would question, found in the plan alone."""
    f, out = float(e.fps), []

    def say(level, at, what, fix):
        out.append({"level": level, "at": round(at, 2), "what": what, "fix": fix})
    lens = [c.n / f for c in e.clips]
    for i, (n, s) in enumerate(zip(lens, e.starts)):
        if n < .2:
            say("warn", s / f, f"clip {i + 1} lasts {n:.2f}s, too short to read", "Lengthen it or drop it.")
    if len(lens) >= 6 and np.std(lens) / np.mean(lens) < .06 and not e.grid:
        say("note", 0, "every shot is the same length", "Vary the rhythm: hold a wide, go short on action.")
    moves = [c[0].id if c else None for c in e.cuts]
    calm = e.total / f / max(1, len(e.clips)) > 2.2
    big = [m for m in moves if m]
    if calm and len(big) >= 3 and len(big) > .5 * len(moves):
        say("warn", 0, f"{len(big)} of {len(moves)} cuts are effects in a slow edit", "Make most of them null.")
    for j in range(len(moves) - 1):
        if moves[j] and moves[j] == moves[j + 1] and moves[j] != "flash-frame":
            say("note", e.when(f"clip {j + 2}", ""), f"{moves[j]} twice in a row", "Swap one for a plain cut.")
    W, H = e.size
    tall = H > W * 1.2
    shown = []
    for ly in e.layers:
        if ly.kind != "text":
            continue
        t0 = ly.first / f
        a, b = ly.text.settled
        # 0.25s to find it, then about four words a second. The time spent arriving counts half.
        need = .25 + ly.text.words / 4
        have = b - a + (a if ly.text.words > 1 else 0) * .5
        if have < need * .8:
            say("warn", t0, f"{ly.name}: {ly.text.words} words readable for {have:.1f}s, needs about {need:.1f}s", "Hold it longer or cut words.")
        if ly.follow and not e.studied:
            continue                                             # where it lands is known only after a render
        k = int(np.clip((a + min(b, ly.length)) / 2 * f, 0, ly.n - 1))
        s = ly.sprite(k)
        if s is None or s[2][..., 3].max() < .1:
            say("error", t0 + k / f, f"{ly.name}: nothing of it is on screen", "Check x, y, scale and opacity.")
            continue
        x, y, p = s
        ys, xs = np.nonzero(p[..., 3] > .3)
        if not len(xs):
            continue
        l, r, u, d = (x + xs.min()) / W, (x + xs.max() + 1) / W, (y + ys.min()) / H, (y + ys.max() + 1) / H
        if not ly.follow and not ({"rotate", "turn", "tilt"} & set(ly.t)):           # letters wholly outside leave no pixels to find
            v = {q: ly.t[q](k / f) if q in ly.t else rest for q, rest in ly.rest.items()}
            tw, th = ly.text.w * v["scale"] / W, ly.text.h * v["scale"] / H
            left, top = v["x"] - ly.anchor[0] * tw, v["y"] - ly.anchor[1] * th
            l, r, u, d = min(l, left), max(r, left + tw), min(u, top), max(d, top + th)
        if l <= .002 or r >= .998 or u <= .002 or d >= .998:
            say("warn", t0 + k / f, f"{ly.name}: runs off the frame", "Make it smaller or move it in.")
        elif tall and (d > .8 or u < .08 or (r > .87 and d > .5)):
            say("note", t0 + k / f, f"{ly.name}: sits where TikTok, Reels and Shorts put their buttons and captions",
                "Keep text between 8% and 80% of the height, and left of 87% in the lower half.")
        elif min(l, 1 - r, u, 1 - d) < .035:
            say("note", t0 + k / f, f"{ly.name}: very close to the edge", "Leave about 5% clear.")
        if (ys.max() - ys.min() + 1) / min(W, H) < .02:
            say("warn", t0 + k / f, f"{ly.name}: too small to read on a phone", "Raise size.")
        shown.append((ly, t0 + a, t0 + min(b, ly.length), (l, u, r, d)))
    for i, (p, a0, a1, r) in enumerate(shown):
        for q, b0, b1, s in shown[i + 1:]:
            if min(a1, b1) - max(a0, b0) > .1 and min(r[2], s[2]) - max(r[0], s[0]) > .01 and min(r[3], s[3]) - max(r[1], s[1]) > .01:
                say("warn", max(a0, b0), f"{p.name} and {q.name} overlap", "Move one, or end the first sooner.")
    return out


def contrast(e, video, report):
    """Text against what is really behind it in the finished picture."""
    info = probe(video)
    f = float(e.fps)
    size = (info["width"], info["height"])
    for ly in e.layers:
        if ly.kind != "text" or ly.d.get("blend", "normal") != "normal":
            continue
        a, b = ly.text.settled
        k = int(np.clip((a + min(b, ly.length)) / 2 * f, 0, ly.n - 1))
        s = ly.sprite(k)
        if s is None:
            continue
        x, y, p = s
        img = next(read_frames(info, (ly.first + k + .5) / f, 1, size, info["fps"]))
        full = np.zeros(e.size[::-1], np.float32)
        full[y:y + p.shape[0], x:x + p.shape[1]] = p[..., 3]
        full = cv2.resize(full, size, interpolation=cv2.INTER_AREA)
        ink = full > .95
        r = max(2, int(min(size) * .006))
        ring = cv2.dilate((full > .02).astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)).astype(bool) & (full < .05)
        if ink.sum() < 20 or ring.sum() < 20:
            continue
        lin = np.power(img / 255, 2.2) @ np.array([.2126, .7152, .0722])
        hi, lo = sorted((float(np.median(lin[ink])), float(np.mean(lin[ring]))), reverse=True)
        c = (hi + .05) / (lo + .05)
        if c < 3 and not (ly.shadow or ly.d.get("box") or ly.d.get("stroke")):
            report.append({"level": "warn", "at": round((ly.first + k) / f, 2), "what": f"{ly.name}: contrast with the picture is {c:.1f}, "
                           "hard to read", "fix": "Add a stroke, shadow or box, or darken behind it with an adjust layer."})


def review(e, video, folder):
    """Look hard at a render of `e`: faults in the picture, and a sheet of every moment that matters."""
    os.makedirs(folder, exist_ok=True)
    info, f = probe(video), float(e.fps)
    out = advice(e)
    rows, _ = study(info, 0, e.total, f)
    jump, light = np.array([r["jump"] for r in rows]), np.array([r["light"] for r in rows])
    ours = {int(round(c["at"] * f)) for c in outline(e)["cuts"]}
    busy = [(t, t + n) for t, n, _ in e.spans]
    for ly in e.layers:                                          # layers arriving and leaving also change the picture
        ours |= {ly.first, ly.first + ly.n}
    near = lambda k, r: any(abs(k - c) <= r for c in ours) or any(a - 1 <= k <= b + 1 for a, b in busy)     # noqa: E731
    for k in boundaries(rows, f, ours)[1:-1]:
        if near(k, 1):
            continue
        close = min((abs(k - c) for c in ours), default=999)
        if close <= .3 * f:
            out.append({"level": "warn", "at": round(k / f, 2), "what": f"another shot, or a burst of light, flashes for {close} frames beside a cut",
                        "fix": "Look at those frames. If the source cuts there, move that clip's in or out past it."})
        else:
            out.append({"level": "note", "at": round(k / f, 2), "what": "the picture cuts here but the plan does not",
                        "fix": "The clip runs across a cut in its source. Split it if that is not wanted."})

    for ly in e.layers:                                          # a small picture can cut without the frame showing it
        for v in (ly, ly.matte):
            if v and v.kind == "src" and v.img is None:
                g = float(min(standard_fps(v.info["fps"]), 30))
                span = max(1, int(min(v.length * v.rate, v.info["duration"] - v.cin) * g))
                for k in boundaries(study(v.info, v.cin, span, g)[0], g)[1:-1]:
                    out.append({"level": "warn", "at": round(v.first / f + k / g / v.rate, 2), "what": f"{v.name}: its footage cuts to another shot",
                                "fix": f"Its source cuts at {v.cin + k / g:.2f}s. Choose another in, or end the layer sooner."})

    def runs(flag, least):
        k = 0
        while k < len(flag):
            j = k
            while j < len(flag) and flag[j]:
                j += 1
            if j - k >= least:
                yield k, j
            k = max(j, k + 1)
    for a, b in runs(light < .012, max(2, int(.1 * f))):
        if b < len(light) and a > 0:
            out.append({"level": "warn", "at": round(a / f, 2), "what": f"black for {(b - a) / f:.2f}s", "fix": "Trim the clip, unless you want it."})
    if light[0] < .012:
        out.append({"level": "warn", "at": 0.0, "what": "opens on black", "fix": "Start on a picture: the first frame is the thumbnail."})
    same = np.array([r["same"] for r in rows])
    held = [(e.starts[i], e.starts[i] + c.n) for i, c in enumerate(e.clips) if c.speed and c.speed[0].id in ("freeze-hit", "step-print")]
    for a, b in runs(same < .02, max(4, int(.4 * f))):
        if not any(x <= a and b <= y + 1 for x, y in held):
            out.append({"level": "note", "at": round(a / f, 2), "what": f"nothing moves for {(b - a) / f:.1f}s", "fix": "Add a slow-push, or cut sooner."})
    flashes = [k for k in range(1, len(light)) if abs(light[k] - light[k - 1]) > .1]
    worst = max((sum(k <= q < k + f for q in flashes) for k in flashes), default=0)
    if worst > 6:                                                # three flashes are three rises and three falls
        k = next(k for k in flashes if sum(k <= q < k + f for q in flashes) == worst)
        out.append({"level": "warn", "at": round(k / f, 2), "what": f"about {worst // 2} flashes in one second", "fix": "Warn viewers about flashing "
                    "images, or calm this part down."})
    contrast(e, video, out)
    for ly in e.layers:
        if ly.kind == "text" and ly.d.get("behind"):
            a, b = ly.text.settled
            shown = []
            for k in np.linspace(a, min(b, ly.length), 5) * f:
                k = int(np.clip(k, 0, ly.n - 1))
                s = ly.sprite(k)
                keep, ly.keep = ly.keep, None
                whole = ly.sprite(k)
                ly.keep = keep
                if whole is not None:
                    shown.append((0 if s is None else s[2][..., 3].sum()) / max(1, whole[2][..., 3].sum()))
            if shown and np.mean(shown) < .45:
                out.append({"level": "warn", "at": round(ly.first / f, 2), "what": f"{ly.name}: the subject hides {1 - np.mean(shown):.0%} of it",
                            "fix": "Make it bigger or move it up, so the word still reads."})
            elif shown and np.mean(shown) > .985:
                out.append({"level": "note", "at": round(ly.first / f, 2), "what": f"{ly.name}: nothing passes in front of it",
                            "fix": "Move it so the subject overlaps it, or check the cutout found the subject."})
        for q, name in ((ly.follow, ly.name), (ly.mask and ly.mask.follow, f"{ly.name} mask")):
            if q and q.track()["seen"] < .6:
                out.append({"level": "warn", "at": round(ly.first / f, 2), "what": f"{name}: what it follows is visible {q.track()['seen']:.0%} of the time",
                            "fix": "Look at those frames. Shorten the layer, follow another place, or start from a clearer moment with at."})
    # the sheet: each shot, each cut in three frames, each layer arriving and settled
    want = {}
    for i, c in enumerate(e.clips):
        want.setdefault(e.starts[i] + c.n // 2, f"clip {i + 1}")
    q = 0
    for j, c in enumerate(e.cuts):
        if c:
            t0, n, _ = e.spans[q]
            q += 1
            for u, tag in ((.2, "a"), (.5, "b"), (.8, "c")):
                want.setdefault(int(t0 + n * u), f"{c[0].id} {tag}")
        else:
            want.setdefault(e.starts[j + 1] - 1, f"before cut {j + 1}")
            want.setdefault(e.starts[j + 1], f"after cut {j + 1}")
    for ly in e.layers:
        mid = ly.text.settled[0] if ly.kind == "text" else ly.length / 2
        tag = ly.d.get("name") or ly.name
        want.setdefault(ly.first + min(ly.n - 1, int(mid * f * .4)), f"{tag} in")
        want.setdefault(ly.first + min(ly.n - 1, int(mid * f) + 1), tag)
    want.setdefault(0, "first frame")
    want.setdefault(e.total - 1, "last frame")
    size = (480, int(round(480 * info["height"] / info["width"] / 2)) * 2)
    cells, keep = [], sorted(k for k in want if 0 <= k < e.total)
    for k, img in enumerate(read_frames(info, 0, e.total, size, e.fps)):
        if k in want:
            cells.append((img, f"{k / f:.2f}s {want[k]}"))
    cols = 9 if size[1] > size[0] else 6
    per = cols * (4 if cols == 9 else 8)
    sheets = [sheet(cells[i:i + per], os.path.join(folder, f"review_{i // per + 1}.jpg"), cols) for i in range(0, len(cells), per)]
    order = {"error": 0, "warn": 1, "note": 2}
    out.sort(key=lambda x: (order[x["level"]], x["at"]))
    return {"findings": out, "sheets": sheets, "frames_on_sheets": len(keep),
            "reading": "Findings are measurements, not taste. Look at every sheet, fix what is wrong in the plan, and review again."}
