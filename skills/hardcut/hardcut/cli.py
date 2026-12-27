"""hardcut: command line."""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

from . import __version__, beats, eyes, looks, sfx
from .edit import Edit, seconds
from .media import HardcutError, probe, write_wav
from .registry import RECIPES, get

KINDS = ("cut", "speed", "camera", "look")


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def _sets(pairs):
    out = {}
    for p in pairs or []:
        k, eq, v = p.partition("=")
        if not eq:
            raise HardcutError(f"--set wants name=value, got {p!r}")
        out[k] = _value(v)
    return out


def find_ffmpeg_skill():
    """The engine for everything that is not a signature move: https://github.com/kajisho5/ffmpeg-skill"""
    here = os.path.dirname(os.path.abspath(__file__))
    spots = [os.environ.get("FFMPEG_SKILL", ""), os.path.join(here, "..", "..", "ffmpeg-skill")]
    for root in (".claude", "~/.claude", ".agents", "~/.agents", "~/.codex", "~/.cursor"):
        spots += glob.glob(os.path.expanduser(f"{root}/skills/**/ffmpeg-skill"), recursive=True)
        spots += glob.glob(os.path.expanduser(f"{root}/plugins/**/ffmpeg-skill"), recursive=True)
    return next((os.path.abspath(s) for s in spots if s and os.path.isfile(os.path.join(s, "scripts", "export.py"))), None)


def deliver(path, preset):
    skill = find_ffmpeg_skill()
    if not skill:
        raise HardcutError(f"Rendered {path}, but --deliver needs ffmpeg-skill. "
                           "Install it: npx skills add kajisho5/ffmpeg-skill")
    root, ext = os.path.splitext(path)
    out = f"{root}_{preset}.mp4"
    # youtube-shorts and friends are ffmpeg-skill's own preset names, so new ones work without a change here
    # platform presets drop 60 fps to 30. Our file is already H.264, so above 30 keep the picture and level the sound.
    smooth = probe(path)["fps"] > 31 and probe(path)["codec"] == "h264" and preset in ("tiktok", "reels", "shorts", "youtube")
    tool = ["loudness.py", path, "--target", "-14"] if smooth else ["export.py", path, "--preset", preset]
    r = subprocess.run([sys.executable, os.path.join(skill, "scripts", tool[0]), *tool[1:], "-o", out, "--overwrite",
                        "--json-brief"], capture_output=True, text=True)
    if r.returncode:
        raise HardcutError(f"ffmpeg-skill could not export {preset}: {(r.stdout or r.stderr).strip()[-400:]}")
    return out


def run(plan, a, base="."):
    if a.look:
        plan["look"] = a.look
    if a.sfx:
        plan["sfx"] = plan.get("sfx") or True
    out = a.output or plan.get("output")
    if not out:
        raise HardcutError("Say where to write it: -o out.mp4")
    if os.path.splitext(out)[1].lower() not in (".mp4", ".mov"):
        raise HardcutError("Output must be .mp4 (H.264) or .mov (ProRes 422 HQ).")
    for c in [*plan.get("clips", []), *plan.get("layers", [])]:
        src = c.get("src") if isinstance(c, dict) else None
        if src and os.path.abspath(os.path.join(base, os.path.expanduser(str(src)))) == os.path.abspath(out):
            raise HardcutError("The output would overwrite a source clip. Pick another name.")

    def progress(k, n):
        if sys.stderr.isatty():
            print(f"\r{k}/{n} frames", end="", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="hardcut-", dir=os.environ.get("HARDCUT_TMP")) as tmp:
        e = Edit(plan, base, tmp, .5 if a.preview else 1)
        res = e.render(out, a.preview, progress)
        if e.grid:
            res["music"] = {"bpm": e.grid["bpm"], "confidence": e.grid["confidence"]}
        if getattr(a, "review", None):
            res["review"] = eyes.review(e, out, a.review)
        if a.handoff:
            if a.preview:
                raise HardcutError("--handoff needs a full-size render. Drop --preview.")
            res["handoff"] = build_handoff(e, a.handoff)
    if a.deliver:
        res["delivered"] = deliver(out, a.deliver)
    return res


def build_handoff(e, folder):
    from . import handoff
    return handoff.build(e, folder)


def listing(kind=None):
    return [{"id": r.id, "kind": r.kind, "does": r.summary, "use": r.use, "avoid": r.avoid, "sound": r.sound,
             "settings": {k: {"default": p.default, "about": p.help,
                              **({"choices": list(p.choices)} if p.choices else {"min": p.lo, "max": p.hi})}
                          for k, p in r.params.items()}}
            for r in RECIPES.values() if not kind or r.kind == kind]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardcut", description="Pro editing moves you can call by name.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def out_flags(p):
        p.add_argument("-o", "--output")
        p.add_argument("--look", help="grade the result with a look")
        p.add_argument("--sfx", action="store_true", help="add sound effects to the moves (off unless asked for)")
        p.add_argument("--preview", action="store_true", help="half size, rough encode, fast")
        p.add_argument("--handoff", metavar="DIR", help="also write ProRes moves, stems, LUT and a Premiere/Resolve timeline")
        p.add_argument("--deliver", metavar="PRESET", help="finish with ffmpeg-skill: youtube, reels, tiktok, x ...")

    p = sub.add_parser("list", help="every recipe")
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("show", help="one recipe and its settings")
    p.add_argument("id")
    p = sub.add_parser("cut", help="join two clips with a transition")
    p.add_argument("id")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--a-in", default=None)
    p.add_argument("--a-out", default=None)
    p.add_argument("--b-in", default=None)
    p.add_argument("--b-out", default=None)
    p.add_argument("--set", action="append", metavar="NAME=VALUE")
    out_flags(p)
    p = sub.add_parser("fx", help="put a speed or camera move on a clip")
    p.add_argument("id")
    p.add_argument("clip")
    p.add_argument("--at", default="0", help="when it hits, from the start of the trimmed clip")
    p.add_argument("--in", dest="tin", default=None)
    p.add_argument("--out", dest="tout", default=None)
    p.add_argument("--set", action="append", metavar="NAME=VALUE")
    out_flags(p)
    p = sub.add_parser("grade", help="put a look on a clip")
    p.add_argument("id")
    p.add_argument("clip")
    p.add_argument("--set", action="append", metavar="NAME=VALUE")
    out_flags(p)
    p = sub.add_parser("edit", help="render a whole plan")
    p.add_argument("plan")
    p.add_argument("--review", metavar="DIR", help="then look for faults, and write a sheet of every shot, cut and layer")
    out_flags(p)
    p = sub.add_parser("check", help="read a plan and show how it will play, without rendering")
    p.add_argument("plan")
    p = sub.add_parser("watch", help="study footage: shots, their best moment, movement and subject")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--output", default="watch", metavar="DIR", help="where the contact sheets go")
    p.add_argument("--from", dest="tin", default="0")
    p.add_argument("--to", dest="tout", default=None)
    p = sub.add_parser("beats", help="find the beat grid of a track")
    p.add_argument("music")
    p = sub.add_parser("luts", help="write every look as a .cube")
    p.add_argument("folder")
    p = sub.add_parser("sounds", help="write every sound effect as a WAV")
    p.add_argument("folder")
    sub.add_parser("doctor", help="check the installation")
    a = ap.parse_args(argv)
    try:
        res = dispatch(a)
    except HardcutError as e:
        print(json.dumps({"ok": False, "error": str(e)}, indent=1))
        return 2
    if res is not None:
        print(json.dumps({"ok": True, **res}, indent=1, default=str))
    return 0


def dispatch(a):
    if a.cmd == "list":
        items = listing(a.kind)
        if a.json:
            return {"recipes": items}
        for k in KINDS:
            rows = [i for i in items if i["kind"] == k]
            if rows:
                print(f"\n{k.upper()}")
                for i in rows:
                    print(f"  {i['id']:<15}{i['does']}")
        return None
    if a.cmd == "show":
        get(a.id)
        return next(i for i in listing() if i["id"] == a.id)
    if a.cmd == "beats":
        return beats.find(a.music)
    if a.cmd == "luts":
        return {"files": looks.bake_all(a.folder)}
    if a.cmd == "sounds":
        os.makedirs(a.folder, exist_ok=True)
        files = [os.path.join(a.folder, f"HARDCUT_{n}.wav") for n in sfx.SOUNDS]
        for f, n in zip(files, sfx.SOUNDS):
            write_wav(f, sfx.make(n)[0])
        return {"files": files}
    if a.cmd == "doctor":
        return doctor()
    if a.cmd == "watch":
        return eyes.watch(a.files, a.output, seconds(a.tin), seconds(a.tout) if a.tout else None)
    if a.cmd in ("edit", "check"):
        try:
            with open(a.plan, encoding="utf-8") as fh:
                plan = json.load(fh)
        except (OSError, ValueError) as e:
            raise HardcutError(f"Cannot read plan {a.plan}: {e}") from None
        if not isinstance(plan, dict):
            raise HardcutError("A plan is a JSON object with clips.")
        base = os.path.dirname(os.path.abspath(a.plan))
        if a.cmd == "check":
            with tempfile.TemporaryDirectory(prefix="hardcut-", dir=os.environ.get("HARDCUT_TMP")) as tmp:
                e = Edit(plan, base, tmp, .5)
                return {**eyes.outline(e), "size": [2 * v for v in e.size], "findings": eyes.advice(e)}
        return run(plan, a, base)

    def clip(src, tin, tout):
        d = {"src": os.path.abspath(src)}
        if tin is not None:
            d["in"] = seconds(tin)
        if tout is not None:
            d["out"] = seconds(tout)
        return d
    s = _sets(a.set)
    if a.cmd == "cut":
        get(a.id, "cut")
        return run({"clips": [clip(a.a, a.a_in, a.a_out), clip(a.b, a.b_in, a.b_out)], "cuts": [{"id": a.id, **s}]}, a)
    if a.cmd == "fx":
        return run({"clips": [{**clip(a.clip, a.tin, a.tout), "fx": [{"id": a.id, "at": seconds(a.at), **s}]}]}, a)
    get(a.id, "look")
    a.look = {"id": a.id, **s}
    return run({"clips": [clip(a.clip, None, None)]}, a)


def doctor():
    import cv2
    import numpy
    from .media import need
    v = subprocess.run([need("ffmpeg"), "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    need("ffprobe")
    f = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    e = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    missing = [x for x, hay in ((" lut3d ", f), ("libx264 ", e), ("prores_ks ", e)) if x not in hay]
    if missing:
        raise HardcutError("This ffmpeg is missing " + ", ".join(x.strip() for x in missing) + ". Install a full build.")
    return {"ffmpeg": v, "numpy": numpy.__version__, "opencv": cv2.__version__, "recipes": len(RECIPES),
            "sounds": len(sfx.SOUNDS), "ffmpeg_skill": find_ffmpeg_skill() or "not found (optional, needed for --deliver)"}
