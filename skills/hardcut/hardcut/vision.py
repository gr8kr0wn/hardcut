"""Seeing what is in the picture: cut subjects out, find faces, and follow things. Runs on the CPU."""
import hashlib
import math
import os
import sys
import urllib.request

import cv2
import numpy as np

from .fx import clamp
from .media import HardcutError

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
STAT = ((.485, .456, .406), (.229, .224, .225))
# name: file, input size, mean, deviation, sha256 and megabytes of the download (None: comes with HARDCUT)
MODELS = {
    "light": ("u2netp.onnx", 320, *STAT, None, 0),
    "person": ("u2net_human_seg.onnx", 320, *STAT, 
               "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c", 176),
    "any": ("isnet-general-use.onnx", 1024, (.5, .5, .5), (1, 1, 1), 
            "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a", 179),
}
SURE = {"light": (60, 170), "person": (60, 175), "any": (28, 105)}        # where a doubtful pixel starts, and stops, being the subject
FACE = "face_yunet.onnx"
DEPTH = ("https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/", "depth_anything_v2_vits_dynamic.onnx",
         "46c4e8eeda3a27f34701831b6a2ec7753d7b38779b215acb5633424703deed8f", 99)


def cache():
    return os.environ.get("HARDCUT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "hardcut")


def model_path(name):
    if name == "depth":
        return _fetch(name, *DEPTH)
    file, _, _, _, digest, mb = MODELS[name]
    return os.path.join(HERE, file) if digest is None else _fetch(name, URL, file, digest, mb)


def _fetch(name, url, file, digest, mb):
    path = os.path.join(cache(), "models", file)
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Fetching the {name} model once, {mb} MB ...", file=sys.stderr)
    part, h = f"{path}.{os.getpid()}.part", hashlib.sha256()
    try:
        with urllib.request.urlopen(url + file, timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != digest:
            raise HardcutError(f"The {name} model arrived damaged. Try again" + ("." if name == "depth" else ", or use the built-in one: \"light\"."))
        os.replace(part, path)
    except OSError as e:
        raise HardcutError(f"Could not fetch the {name} model ({e}). Go online once"
                           + ("." if name == "depth" else ", or use the built-in one: \"light\".")) from None
    finally:
        if os.path.exists(part):
            os.remove(part)
    return path


LOADED = {}


def run_model(name, x):
    if name not in LOADED:
        path = model_path(name)
        try:
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.log_severity_level = 3
            s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
            key = s.get_inputs()[0].name
            fn = lambda v: s.run(None, {key: v})[0]                                  # noqa: E731
        except ImportError:
            net = cv2.dnn.readNetFromONNX(path)

            def fn(v):
                net.setInput(v)
                return net.forward(net.getUnconnectedOutLayersNames()[0])
        LOADED.clear()                                                               # one at a time: they are large
        LOADED[name] = fn
    return LOADED[name](x)


def nearness(img):
    """uint8 RGB -> float32 map, larger is nearer, no fixed scale. Kept on disk like the cutouts."""
    h, w = img.shape[:2]
    z = 518 / max(h, w)
    size = (max(14, round(w * z / 14) * 14), max(14, round(h * z / 14) * 14))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    folder = os.path.join(cache(), "mattes", "depth")
    path = os.path.join(folder, hashlib.sha1(small.tobytes() + str(size).encode()).hexdigest() + ".npy")
    try:
        return np.load(path).astype(np.float32)
    except (OSError, ValueError):
        pass
    x = ((small.astype(np.float32) / 255 - np.float32(STAT[0])) / np.float32(STAT[1])).transpose(2, 0, 1)[None]
    y = np.asarray(run_model("depth", x)).squeeze().astype(np.float32)
    try:
        os.makedirs(folder, exist_ok=True)
        np.save(path, y.astype(np.float16))
    except OSError:
        pass
    return y


class Cutter:
    """Subject or not, for one picture. Raw answers are kept on disk, so a second render is quick."""

    def __init__(self, name):
        if name not in MODELS:
            raise HardcutError(f"Unknown cutout {name!r}. Use {', '.join(MODELS)}.")
        self.name, self.size = name, MODELS[name][1]

    def _run(self, x):
        return run_model(self.name, x)

    def __call__(self, img):
        """uint8 RGB of any size -> uint8 square map."""
        n = self.size
        small = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
        folder = os.path.join(cache(), "mattes", self.name)
        path = os.path.join(folder, hashlib.sha1(small.tobytes()).hexdigest() + ".png")
        got = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if os.path.isfile(path) else None
        if got is not None:
            return got
        _, _, mean, dev, _, _ = MODELS[self.name]
        x = small.astype(np.float32)
        x = ((x / max(1, x.max()) - np.float32(mean)) / np.float32(dev)).transpose(2, 0, 1)[None]
        y = np.asarray(self._run(x)).squeeze()
        lo, hi = float(y.min()), float(y.max())
        # these networks are read by stretching their answer; without a clear yes anywhere, there is no subject
        y = (y - lo) / (hi - lo) if hi > .35 else np.zeros_like(y)
        out = np.clip(y * 255 + .5, 0, 255).astype(np.uint8)
        out = cv2.resize(out, (320, 320), interpolation=cv2.INTER_AREA) if n > 512 and min(img.shape[:2]) < 400 else out
        try:
            os.makedirs(folder, exist_ok=True)
            cv2.imwrite(path, out)
        except OSError:
            pass
        return out


def _flow(a, b):
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(a, b, None)


def _pull(m, flow):
    h, w = m.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(m, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def mattes(frames, name, every=1, pick=None):
    """frames: uint8 RGB array (n, h, w, 3), small. -> uint8 mattes (n, h, w) that hold still where the picture does."""
    n, h, w = frames.shape[:3]
    cut = Cutter(name)
    grey = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    fresh = [True] + [float(cv2.absdiff(a, b).mean()) > 22 for a, b in zip(grey, grey[1:])]              # another shot begins
    raw = [None] * n
    last = 0
    for k in range(n):
        if fresh[k] or k - last >= every or k == n - 1 or (k + 1 < n and fresh[k + 1]):
            raw[k], last = cv2.resize(cut(np.ascontiguousarray(frames[k])), (w, h), interpolation=cv2.INTER_CUBIC), k
    if pick is not None:
        _keep_one(raw, fresh, grey, pick)

    both = settle(raw, fresh, grey)
    starts = [k for k in range(n) if fresh[k]] + [n]
    for a, b in zip(starts, starts[1:]):
        both[a:b] = _not_the_room(frames[a:b], both[a:b])
    # half sure is sure enough inside a body: nobody should look like a ghost
    lo, hi = SURE[name]
    curve = np.clip((np.arange(256) - lo) / (hi - lo), 0, 1)
    curve = (curve * curve * (3 - 2 * curve) * 255 + .5).astype(np.uint8)
    return np.stack([curve[np.clip(m + .5, 0, 255).astype(np.uint8)] for m in both])


def _not_the_room(frames, m):
    """Bits of wall that the model took for hair or shoulders: they have the colours of the room and none of the person's."""
    n, h, w = frames.shape[:3]
    u = min(h, w)
    kernel = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(r)) + 1,) * 2)                # noqa: E731
    room, them = np.ones(32 ** 3, np.float64) * 1e-9, np.ones(32 ** 3, np.float64) * 1e-9
    code = lambda f: (f[..., 0] >> 3).astype(np.int32) << 10 | (f[..., 1] >> 3).astype(np.int32) << 5 | f[..., 2] >> 3         # noqa: E731
    for k in range(0, n, max(1, n // 24)):
        c, on = code(frames[k]), (m[k] > 128).astype(np.uint8)
        room += np.bincount(c[cv2.dilate(on, kernel(.05 * u)) == 0], minlength=32 ** 3)
        them += np.bincount(c[cv2.erode(on, kernel(.09 * u)) == 1], minlength=32 ** 3)
    if room.sum() < 200 or them.sum() < 200:
        return m
    soft = lambda t: sum(np.roll(t.reshape(32, 32, 32), s, a) for a in range(3) for s in (-1, 0, 1)).ravel()        # noqa: E731
    room, them = soft(room / room.sum()), soft(them / them.sum())
    wall = np.clip((np.log((room + 1e-7) / (them + 1e-7)) - 2.2) / 1.6, 0, 1).astype(np.float32)
    out = []
    for f, one in zip(frames, m):
        on = (one > 128).astype(np.uint8)
        edge = np.pad(on, 1)[1:-1, 1:-1]
        deep = cv2.distanceTransform(edge, cv2.DIST_L2, 3)
        count, lab, stat, _ = cv2.connectedComponentsWithStats(on)
        if count > 2:                                                       # an island on its own has no body to protect
            main = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
            deep[(lab > 0) & (lab != main)] = 0
        near = np.clip(2 - deep / (.06 * u), 0, 1)
        gone = cv2.blur(wall[code(f)], (3, 3)) * near
        solid = cv2.morphologyEx((gone > .5).astype(np.uint8), cv2.MORPH_OPEN, kernel(1)).astype(np.float32)          # patches, not specks
        rest = one * (1 - gone * cv2.blur(cv2.dilate(solid, kernel(1)), (3, 3)))
        # what is left standing beside a removed patch and is thin as a line was the edge between two walls
        on = (rest > 100).astype(np.uint8)
        thin = cv2.subtract(on, cv2.dilate(cv2.morphologyEx(on, cv2.MORPH_OPEN, kernel(.02 * u)), kernel(1)))
        thin &= cv2.dilate((solid > 0).astype(np.uint8), kernel(.03 * u))
        out.append(rest * (1 - cv2.blur(cv2.dilate(thin, kernel(2)).astype(np.float32), (3, 3))))
    return out


def settle(raw, fresh, grey, hold=.55):
    """Maps that hold still where the picture does, filled in where raw is None. fresh[k]: another shot begins at k."""
    n = len(raw)

    def sweep(order, step):
        out, prev = [None] * n, None
        for k in order:
            m = None if raw[k] is None else raw[k].astype(np.float32)
            joined = prev is not None and not (fresh[k] if step > 0 else fresh[k + 1])
            if joined:
                fl = _flow(grey[k], grey[k - step])
                old = _pull(out[k - step], fl)
                miss = np.abs(_pull(grey[k - step].astype(np.float32), fl) - grey[k])
                trust = np.clip(1 - cv2.blur(miss, (9, 9)) / 18, 0, 1)
                m = old if m is None else m + (old - m) * trust * hold
            out[k] = m
            prev = k
        return out
    a, b = sweep(range(n), 1), sweep(range(n - 1, -1, -1), -1)
    return [p if q is None else q if p is None else (p + q) / 2 for p, q in zip(a, b)]


def _keep_one(raw, fresh, grey, pick):
    """Of several people, keep the one standing nearest to `pick` when the shot starts."""
    prev = None
    for k, m in enumerate(raw):
        if fresh[k]:
            prev = None
        if m is None:
            continue
        h, w = m.shape
        count, lab, stats, mid = cv2.connectedComponentsWithStats((m > 100).astype(np.uint8))
        good = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > .002 * h * w]
        if not good:
            continue
        if prev is None:
            x, y = int(clamp(pick[0]) * (w - 1)), int(clamp(pick[1]) * (h - 1))
            i = min(good, key=lambda i: float(np.min(np.hypot(*(np.nonzero(lab == i)[::-1] - np.array([[x], [y]]))))))
        else:
            i = max(good, key=lambda i: int(((lab == i) & prev).sum()) + 1e-6 * stats[i, cv2.CC_STAT_AREA])
        mine = lab == i
        prev = cv2.dilate(mine.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        others = np.isin(lab, [j for j in good if j != i])
        near = cv2.distanceTransform((~mine).astype(np.uint8), cv2.DIST_L2, 3) < cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3) \
            if others.any() else np.ones_like(mine)
        raw[k] = np.where(near, m, 0).astype(np.uint8)


def refine(m, img):
    """A small matte brought to full size, its edge pulled onto the edges in the picture (a guided filter)."""
    h, w = img.shape[:2]
    q = 2 if min(h, w) > 700 else 1
    sw, sh = w // q, h // q
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = (cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA) if q > 1 else g).astype(np.float32) / 255
    p = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    r = max(2, int(min(sh, sw) * .011))
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1))                               # noqa: E731
    mg, mp = box(g), box(p)
    a = (box(g * p) - mg * mp) / (box(g * g) - mg * mg + 4e-4)
    b = mp - a * mg
    a, b = box(a), box(b)
    out = cv2.resize(a, (w, h)) * (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255) + cv2.resize(b, (w, h))
    p = cv2.resize(p, (w, h))
    out = p + (out - p) * np.clip(np.minimum(p, 1 - p) / .06, 0, 1)                   # only the edge is in doubt
    out = np.clip((out - .3) / .58, 0, 1)                                             # a hair inside, or a rim of old wall shows
    return np.minimum(out, _unmix(img, p, r * q))


def _unmix(img, p, r):
    """How much of each edge pixel is the subject, judged between the colours just inside and just outside. 1 where that says nothing."""
    h, w = p.shape
    z = 4 if min(h, w) > 700 else 2
    size = (w // z, h // z)
    f = cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    s = cv2.resize(p, size, interpolation=cv2.INTER_AREA)
    k = max(1, r // z)
    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)
    wide = (8 * k + 1,) * 2
    side = []
    for part in (cv2.erode((s > .9).astype(np.float32), ell), cv2.erode((s < .05).astype(np.float32), ell)):
        weight = cv2.blur(part, wide)
        side.append((cv2.blur(f * part[..., None], wide) / np.maximum(weight, 1e-4)[..., None], weight))
    (inside, wi), (outside, wo) = side
    gap = inside - outside
    far = (gap ** 2).sum(-1)
    sure = np.clip((np.sqrt(far) - .2) / .15, 0, 1) * np.clip((np.minimum(wi, wo) - .01) / .05, 0, 1)
    sure = cv2.erode(sure, np.ones((3, 3), np.uint8))                                 # never lean on a place with nothing to compare
    up = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)                                            # noqa: E731
    here = ((cv2.GaussianBlur(img, (0, 0), .8).astype(np.float32) / 255 - up(outside)) * up(gap)).sum(-1) / np.maximum(up(far), 1e-3)
    a = np.clip((here - .2) / .55, 0, 1)
    return 1 - up(sure) * (1 - a)


# --- faces ---

class Faces:
    def __init__(self, w, h, sure=.6):
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)          # it chats on every start
        except AttributeError:
            pass
        try:
            self.d = cv2.FaceDetectorYN_create(os.path.join(HERE, FACE), "", (w, h), sure)
        except (AttributeError, cv2.error) as e:
            raise HardcutError(f"This OpenCV cannot run the face finder ({e}). Install opencv-python-headless 4.8 or newer.") from None

    def __call__(self, img):
        """[(centre x, centre y, height, roll in degrees, certainty)] in pixels, largest first"""
        got = self.d.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1]
        out = []
        for f in got if got is not None else []:
            x, y, w, h = (float(v) for v in f[:4])
            roll = math.degrees(math.atan2(f[7] - f[5], f[6] - f[4])) if f[6] - f[4] > .15 * w else 0.0
            out.append((x + w / 2, y + h / 2, h, roll, float(f[-1])))
        return sorted(out, key=lambda f: -f[2])


def _smooth(v, good, sigma):
    """Fill the gaps, then a Gaussian that does not pull at the ends."""
    n = len(v)
    k = np.arange(n)
    v = np.interp(k, k[good], v[good])
    if sigma < .3 or n < 3:
        return v
    r = min(n - 1, int(math.ceil(3 * sigma)))
    g = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    pad = np.concatenate([2 * v[0] - v[r:0:-1], v, 2 * v[-1] - v[-2:-r - 2:-1]])
    return np.convolve(pad, g / g.sum(), "valid")


def split(frames):
    """[(first, after last)] of the shots in a run of small frames."""
    g = [cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16) for f in frames]
    at = [0] + [k for k in range(1, len(g)) if np.abs(g[k] - g[k - 1]).mean() > 24] + [len(g)]
    return list(zip(at, at[1:]))


def follow_face(frames, fps, pick=None, steady=.08):
    """-> dict of arrays x, y (0..1), size (height, share of the frame's height), roll; or None when no face shows up."""
    n, h, w = frames.shape[:3]
    find = Faces(w, h)
    seen = [find(np.ascontiguousarray(f)) for f in frames]
    out = {q: np.zeros(n) for q in ("x", "y", "size", "roll")}
    found = np.zeros(n, bool)
    for a, b in split(frames):
        rows = [k for k in range(a, b) if seen[k]]
        if not rows:
            continue
        # begin at the clearest sighting (or the one nearest to `pick`) and walk both ways
        if pick is not None:
            k0 = rows[0]
            f0 = min(seen[k0], key=lambda f: math.hypot(f[0] / w - pick[0], f[1] / h - pick[1]))
        else:
            k0, f0 = max(((k, f) for k in rows for f in seen[k]), key=lambda x: x[1][2] * x[1][4])
        path = {k0: f0}
        for order in (range(k0 + 1, b), range(k0 - 1, a - 1, -1)):
            cur, lost = f0, 0
            for k in order:
                near = [f for f in seen[k] if math.hypot(f[0] - cur[0], f[1] - cur[1]) < cur[2] * (.6 + .15 * lost) and .5 < f[2] / cur[2] < 2]
                if near:
                    cur, lost = min(near, key=lambda f: math.hypot(f[0] - cur[0], f[1] - cur[1])), 0
                    path[k] = cur
                else:
                    lost += 1
        good = np.array([k in path for k in range(a, b)])
        for q, i, d in (("x", 0, w), ("y", 1, h), ("size", 2, h), ("roll", 3, 1)):
            v = np.array([path[k][i] / d if k in path else 0 for k in range(a, b)])
            out[q][a:b] = _smooth(v, good, steady * fps * (2 if q in ("size", "roll") else 1))
        found[a:b] = True
    if not found.any():
        return None
    out["found"], out["seen"] = found, float(np.mean([bool(s) for s in seen]))
    return out


# --- anything else ---

def follow_point(frames, at, point, box=.14):
    """Follow what sits at `point` (0..1) in frame `at`, by its texture. x, y, size (1 at the start) and roll per frame."""
    n, h, w = frames.shape[:3]
    grey = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    lk = {"winSize": (21, 21), "maxLevel": 4, "criteria": (3, 30, .01)}
    c0 = np.array([point[0] * w, point[1] * h])
    r = box * min(w, h) / 2
    out = {q: np.zeros(n) for q in ("x", "y", "size", "roll")}
    found = np.zeros(n, bool)
    a, b = next((a, b) for a, b in split(frames) if a <= at < b)

    def features(g, m):
        mask = np.zeros_like(g)
        quad = (m[:, :2] @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T * r) + m[:, 2:]).T
        cv2.fillConvexPoly(mask, np.int32(quad), 255)
        p = cv2.goodFeaturesToTrack(g, 160, .004, 3, mask=mask, blockSize=5)
        return p if p is not None else np.zeros((0, 1, 2), np.float32)

    def put(k, m):
        out["x"][k], out["y"][k] = m[0, 2] / w, m[1, 2] / h
        out["size"][k] = math.hypot(m[0, 0], m[1, 0])
        out["roll"][k] = math.degrees(math.atan2(m[1, 0], m[0, 0]))
        found[k] = True
    base = np.array([[1, 0, c0[0]], [0, 1, c0[1]]], float)                   # maps offsets from the point to the frame
    put(at, base)
    for order in (range(at + 1, b), range(at - 1, a - 1, -1)):
        m, prev = base.copy(), at
        for k in order:
            p = features(grey[prev], m)
            if len(p) < 5:
                break
            q, s1, _ = cv2.calcOpticalFlowPyrLK(grey[prev], grey[k], p, None, **lk)
            back, s2, _ = cv2.calcOpticalFlowPyrLK(grey[k], grey[prev], q, None, **lk)
            ok = (s1.ravel() > 0) & (s2.ravel() > 0) & (np.linalg.norm((p - back).reshape(-1, 2), axis=1) < 1)
            if ok.sum() < 5:
                break
            step, inside = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.5)
            if step is None or inside.sum() < 5 or not .7 < math.hypot(step[0, 0], step[1, 0]) < 1.4:
                break
            m = np.hstack([step[:, :2] @ m[:, :2], step[:, :2] @ m[:, 2:] + step[:, 2:]])
            if not (-.3 * w < m[0, 2] < 1.3 * w and -.3 * h < m[1, 2] < 1.3 * h):
                break
            put(k, m)
            prev = k
    good = np.nonzero(found)[0]
    for q in ("x", "y", "size", "roll"):                                    # once lost, stay where it was last seen
        out[q] = np.interp(np.arange(n), good, out[q][good])
    out["found"], out["seen"] = found, float(found[a:b].mean())
    return out


def reframe(frames, fps, times):
    """Where a crop should look, [[second, across]], from faces, or from the subject when nobody shows a face."""
    f = follow_face(frames, fps, steady=.25)
    if f is not None and f["seen"] > .25:
        x, ok = f["x"], f["found"]
    else:
        m = np.stack([cv2.resize(Cutter("light")(np.ascontiguousarray(q)), (80, 80), interpolation=cv2.INTER_AREA) for q in frames]).astype(np.float32)
        weight = np.where(m > 110, m, 0).sum(1)
        ok = weight.sum(1) > 255 * 40
        if not ok.any():
            return None
        x = (weight * (np.arange(80) + .5) / 80).sum(1) / np.maximum(weight.sum(1), 1)
    x = _smooth(np.asarray(x, float), np.asarray(ok), .3 * fps)
    # few points: a camera operator does not twitch
    keep = [0, len(x) - 1]
    while len(keep) < 14:
        line = np.interp(np.arange(len(x)), keep, x[keep])
        k = int(np.argmax(np.abs(line - x)))
        if abs(line[k] - x[k]) < .012:
            break
        keep = sorted({*keep, k})
    return [[round(float(times[k]), 3), round(float(clamp(x[k])), 4)] for k in keep]
