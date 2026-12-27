import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "skills", "hardcut"))
from hardcut import cli, looks, sfx                                    # noqa: E402
from hardcut.edit import Edit, limit, seconds                          # noqa: E402
from hardcut.media import SR, HardcutError, probe, read_audio, write_wav  # noqa: E402
from hardcut.registry import RECIPES                                   # noqa: E402

W, H = 320, 180


def ids(kind):
    return [r.id for r in RECIPES.values() if r.kind == kind]


def make(path, vf, sound=True, rate=24, size=f"{W}x{H}", dur=3):
    a = ["-f", "lavfi", "-i", f"sine=440:duration={dur}"] if sound else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{vf}=size={size}:rate={rate}",
                    *a, "-t", str(dur), "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "10", str(path)], check=True)
    return str(path)


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    beat = np.zeros((SR * 8, 2), np.float32)
    for i in range(16):
        n = int(.08 * SR)
        beat[i * SR // 2 + 4800:][:n] += (np.random.default_rng(i).normal(0, .3, (n, 2)) *
                                          np.exp(-np.arange(n) / 900)[:, None]).astype(np.float32)
    write_wav(str(d / "beat.wav"), beat)
    return {"a": make(d / "a.mp4", "testsrc2"), "b": make(d / "b.mp4", "mandelbrot"), "dir": d,
            "mute": make(d / "mute.mp4", "testsrc", sound=False), "tall": make(d / "it's tall.mp4", "testsrc2", size="180x320", rate=30),
            "beat": str(d / "beat.wav")}


def edit(plan, tmp_path):
    return Edit(plan, "/", str(tmp_path))


@pytest.mark.parametrize("cut", ids("cut"))
def test_cut_joins_seamlessly(cut, clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"]}, {"src": clips["b"]}], "cuts": [cut]}, tmp_path)
    n = int(RECIPES[cut].params["frames"].default)
    overlap = RECIPES[cut].mode == "overlap"
    assert e.total == 144 - (n if overlap else 0)
    frames = list(e.cut_frames(0))
    assert len(frames) == n and all(f.shape == (H, W, 3) and f.dtype == np.uint8 for f in frames)
    # it must leave the first shot and arrive at the second without a jump
    a = list(e.clips[0].frames(72 - (n if overlap else n // 2), 1))[0].astype(int)
    b = list(e.clips[1].frames((n if overlap else n - n // 2) - 1, 1))[0].astype(int)
    assert np.abs(frames[0] - a).mean() < 26
    assert np.abs(frames[-1] - b).mean() < 26
    assert sum(1 for _ in e.frames()) == e.total


@pytest.mark.parametrize("fx", ids("speed") + ids("camera"))
def test_move_length_and_sound(fx, clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"], "fx": [{"id": fx, "at": 1.5}], "beats": [.5, 1]}]}, tmp_path)
    frames = list(e.frames())
    assert len(frames) == e.total == e.clips[0].n
    assert all(f.shape == (H, W, 3) for f in frames)
    if RECIPES[fx].kind == "camera":
        assert e.total == 72
    for stem in e.stems():
        assert len(stem) == round(e.total / 24 * SR)
        assert np.isfinite(stem).all()


def test_hero_ramp_is_slow_at_the_moment(clips, tmp_path):
    m = edit({"clips": [{"src": clips["a"], "fx": [{"id": "hero-ramp", "at": 1.5}]}]}, tmp_path).clips[0].map
    at = int(np.argmax(m.pos >= 36.5))
    assert m.rate[at] == pytest.approx(.25, abs=.03)
    assert m.rate.max() > 2
    assert (np.diff(m.pos) > 0).all() and m.pos[-1] > 70


def test_effects_peak_on_the_cut(clips, tmp_path):
    e = edit({"volume": 0, "sfx": True, "clips": [{"src": clips["a"]}, {"src": clips["b"]}], "cuts": ["whip-pan"]}, tmp_path)
    s = np.abs(e.stems()[1]).mean(1)
    centre = (s * np.arange(len(s))).sum() / s.sum() / SR
    assert centre == pytest.approx(3.0, abs=.08)


def test_snap_lands_on_beats(clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"]}, {"src": clips["b"]}, {"src": clips["a"], "out": 1.7}],
              "cuts": ["whip-pan", "slice-push"], "music": clips["beat"], "snap": 1}, tmp_path)
    assert e.grid["bpm"] == pytest.approx(120, abs=1)
    for t, n, _ in e.spans:
        assert min(abs((t + n / 2) / 24 - b) for b in e.grid["beats"]) < 1.1 / 24


def test_grid_is_right_on_the_attack(clips):
    from hardcut import beats
    g = beats.find(clips["beat"])["beats"]
    assert all(min(abs(b - (.1 + i / 2)) for i in range(17)) < .02 for b in g)


@pytest.mark.parametrize("look", ids("look"))
def test_cube_is_valid_and_smooth(look, tmp_path):
    p = looks.bake(look, str(tmp_path / "x.cube"))
    v = np.array([[float(x) for x in ln.split()] for ln in open(p) if ln[0].isdigit()])
    assert v.shape == (33 ** 3, 3) and v.min() >= 0 and v.max() <= 1
    grey = v[[i * (1 + 33 + 33 * 33) for i in range(33)]].mean(1)
    assert (np.diff(grey) >= -1e-6).all()                        # brighter in, never darker out


@pytest.mark.parametrize("name", list(sfx.SOUNDS))
def test_sounds(name):
    x, peak = sfx.make(name)
    assert x.shape[1] == 2 and .2 < np.abs(x).max() <= .9 and 0 <= peak < len(x) / SR
    assert np.abs(x[0]).max() < .01 and np.abs(x[-1]).max() < .01


def test_render_mixed_sources(clips, tmp_path):
    """Vertical, 30 fps, silent and awkwardly named sources in one plan, with a look."""
    out = str(tmp_path / "o.mp4")
    r = edit({"clips": [{"src": clips["a"], "out": 1}, {"src": clips["mute"], "out": 1}, {"src": clips["tall"], "out": 1}],
              "cuts": ["glitch-cut", None], "look": "print-film"}, tmp_path).render(out, fast=True)
    i = probe(out)
    assert (i["width"], i["height"], i["fps"], r["frames"]) == (W, H, 24, 72)
    assert i["audio"] and abs(i["duration"] - 3) < .05


def test_look_strength_zero_changes_nothing(clips, tmp_path):
    off = {"id": "noir", "strength": 0, "halation": 0, "grain": 0, "vignette": 0}
    base = {"clips": [{"src": clips["a"], "out": .5}]}
    from hardcut.media import read_frames
    got = []
    for i, plan in enumerate((base, {**base, "look": off}, {**base, "look": {**off, "strength": 1}})):
        out = str(tmp_path / f"{i}.mp4")
        edit(plan, tmp_path).render(out)
        got.append(next(read_frames(probe(out), 0, 1, (W, H), 24)).astype(int))
    assert np.abs(got[0] - got[1]).mean() < 1.5
    assert np.abs(got[2][..., 0] - got[2][..., 2]).mean() < 3 < np.abs(got[0] - got[2]).mean()


def test_handoff(clips, tmp_path):
    from hardcut import handoff
    e = edit({"clips": [{"src": clips["a"]}, {"src": clips["b"], "fx": ["handheld"]}, {"src": clips["tall"]}],
              "cuts": ["whip-pan", "shockwave"], "look": "noir"}, tmp_path)
    r = handoff.build(e, str(tmp_path / "pkg"))
    root = ET.parse(r["timeline"]).getroot()
    tracks = root.findall(".//video/track")
    v1, v2 = ([(int(c.find("start").text), int(c.find("end").text), int(c.find("in").text), int(c.find("out").text),
                int(c.find("duration").text)) for c in t] for t in tracks)
    assert v1[0][0] == 0 and v1[-1][1] == e.total
    assert all(x[1] == y[0] for x, y in zip(v1, v1[1:]))          # no gaps, no overlaps
    assert all(x[1] - x[0] == x[3] - x[2] and x[3] <= x[4] for x in v1 + v2)
    assert len(v2) == 2
    from urllib.parse import unquote
    for u in root.iter("pathurl"):
        assert os.path.isfile(unquote(u.text.replace("file://localhost", "")))
    names = [c.find("name").text for c in tracks[0]]
    assert names[0] == "a.mp4" and names[1] == "clip02.mov"       # untouched clips stay linked to the original
    assert probe(r["moves"][0])["codec"] == "prores" and os.path.isfile(r["look"])


@pytest.mark.parametrize("plan,words", [
    ({"clips": []}, "empty"),
    ({"clips": [{"src": "nope.mp4"}]}, "No such file"),
    ({"clips": [{"src": "A", "fx": ["whip-pan"]}]}, "does not go in"),
    ({"clips": [{"src": "A", "fx": [{"id": "snap-zom"}]}]}, "snap-zoom"),
    ({"clips": [{"src": "A", "fx": [{"id": "snap-zoom", "zoom": 99}]}]}, "between"),
    ({"clips": [{"src": "A", "fx": [{"id": "snap-zoom", "zom": 2}]}]}, "no setting"),
    ({"clips": [{"src": "A", "in": 9}]}, "do not fit"),
    ({"clips": [{"src": "A", "out": .2}, {"src": "A"}], "cuts": ["whip-pan"]}, "frames long"),
    ({"clips": [{"src": "A", "fx": ["hero-ramp", "freeze-hit"]}]}, "one speed move"),
    ({"clips": [{"src": "A"}], "cuts": ["whip-pan"]}, "cuts between"),
    ({"clips": [{"src": "A"}], "transition": "x"}, "unknown key"),
])
def test_mistakes_get_a_useful_answer(plan, words, clips, tmp_path):
    for c in plan["clips"]:
        c["src"] = clips["a"] if c["src"] == "A" else c["src"]
    with pytest.raises(HardcutError, match=words):
        edit(plan, tmp_path)


def test_cli(clips, tmp_path, capsys):
    out = str(tmp_path / "c.mp4")
    assert cli.main(["cut", "whip-pan", clips["a"], clips["b"], "-o", out, "--preview", "--set", "direction=right"]) == 0
    assert json.loads(capsys.readouterr().out)["frames"] == 144
    assert cli.main(["cut", "whip-pan", clips["a"], clips["b"], "-o", clips["a"]]) == 2
    assert "overwrite" in capsys.readouterr().out
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".hardcut")]


def test_small_things():
    assert seconds("1:02.5") == 62.5 and seconds(3) == 3
    quiet = np.full((10, 2), .5, np.float32)
    assert (limit(quiet) == quiet).all() and np.abs(limit(quiet * 9)).max() < .9
    r = [x for x in cli.listing() if not (x["use"] and x["avoid"] and x["does"])]
    assert not r


def test_sound_follows_picture(clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"], "fx": [{"id": "freeze-hit", "at": 1, "hold": 1}]}]}, tmp_path)
    s = np.abs(e.stems()[0]).mean(1)
    assert s[int(1.3 * SR):int(1.9 * SR)].max() < 1e-3 < s[int(2.3 * SR):int(2.6 * SR)].max()
    assert read_audio(probe(clips["mute"]), 0, 1).max() == 0


def test_velocity_bursts_on_the_beat(clips, tmp_path):
    m = edit({"clips": [{"src": clips["a"], "fx": ["velocity"]}], "music": clips["beat"]}, tmp_path).clips[0].map
    beat = [m.rate[i] for i in range(12, len(m.rate) - 1, 12)]       # 120 BPM at 24 fps
    between = [m.rate[i] for i in range(7, len(m.rate) - 1, 12)]
    assert min(beat) > 1.6 and max(between) < .6


def test_focus_follows(clips, tmp_path):
    def shot(focus, k):
        e = edit({"size": [90, 180], "clips": [{"src": clips["a"], "focus": focus}]}, tmp_path)
        return next(e.clips[0].frames(k, 1)).astype(int)
    move = [[0, 0], [2, 1]]
    assert np.abs(shot(move, 0) - shot(0, 0)).mean() < 1 < np.abs(shot(0, 0) - shot(1, 0)).mean()
    assert np.abs(shot(move, 60) - shot(1, 60)).mean() < 1            # and seeking into the clip keeps the track in step
    with pytest.raises(HardcutError, match="focus"):
        edit({"clips": [{"src": clips["a"], "focus": 3}]}, tmp_path)


def test_smooth_60fps_from_24fps_source(clips, tmp_path):
    e = edit({"fps": 60, "clips": [{"src": clips["b"], "out": 1, "fx": [{"id": "velocity", "fast": 1, "slow": .5}]}],
              }, tmp_path)
    f = [x.astype(int) for x in e.frames()]
    moved = [np.abs(a - b).mean() for a, b in zip(f, f[1:])]
    assert sum(m < .05 for m in moved) < len(moved) * .1             # new pictures, not repeats
    e = edit({"fps": 60, "clips": [{"src": clips["a"]}, {"src": clips["b"]}], "cuts": ["whip-pan"]}, tmp_path)
    assert e.spans[0][1] == 35                                       # the move lasts as long as it does at 24 fps


def test_velocity_stays_on_the_beat_after_an_overlap(clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"]}, {"src": clips["a"], "fx": ["velocity"]}], "cuts": ["shockwave"],
              "music": clips["beat"], "snap": 1}, tmp_path)
    c, f = e.clips[1], 24
    hits = [b for b in e.grid["beats"] if e.starts[1] / f + .5 < b < e.total / f - .2]
    assert hits and min(c.map.rate[round(b * f) - e.starts[1]] for b in hits) > 1.4


def test_no_sound_is_added_unless_asked(clips, tmp_path):
    from hardcut.media import read_audio
    clip = {"src": clips["a"], "fx": [{"id": "impact-shake", "at": 1}, {"id": "freeze-hit", "at": 2}]}
    plan = {"volume": 0, "clips": [clip, {"src": clips["b"]}], "cuts": ["whip-pan"], "music": {"src": clips["beat"], "volume": 1, "fade": 0}}
    e = edit(plan, tmp_path)
    clip_sound, effects, music = e.stems()
    assert not clip_sound.any() and not effects.any()
    assert np.allclose(music, read_audio(probe(clips["beat"]), 0, len(music) / SR), atol=1e-4)      # the song, untouched
    assert edit({**plan, "sfx": .5}, tmp_path).stems()[1].any()
    one = edit({**plan, "cuts": [{"id": "whip-pan", "sfx": True}]}, tmp_path)
    assert len([h for c in one.clips for h in c.hits]) == 0 and one.stems()[1].any()


# --- layers, keyframes and the agent's eyes ---

def still(path, rgba, size=(40, 20)):
    from PIL import Image
    Image.new("RGBA", size, rgba).save(path)
    return str(path)


def layered(layers, clips, tmp_path, **plan):
    return edit({"clips": [{"src": clips["a"]}], **plan, "layers": layers}, tmp_path)


def test_keyframes():
    from hardcut.keys import EASES, Track
    t = Track([[0, 0], [1, 10, "linear"], [2, 4, "hold"], [-1, 8]], "x", 0, 10, length=4)
    assert [t(x) for x in (-1, 0, .5, 1, 1.9, 2, 3, 9)] == pytest.approx([0, 0, 5, 10, 10, 4, 8, 8], abs=1e-4)
    assert t.pair(1.99, 2.01) == (10, 10)                             # a jump is a cut, not a smear
    for name, e in EASES.items():
        assert e(0) == pytest.approx(0, abs=1e-6) and e(1) == pytest.approx(1, abs=1e-6), name
    assert max(EASES["back"](i / 50) for i in range(50)) > 1.05
    for bad in ([[1, 0], [0, 1]], [[0, 99]], [[0, 1, "zoomy"]], "fast", {"wobble": 1}, [[0, 1], [-9, 2]]):
        with pytest.raises(HardcutError):
            Track(bad, "x", 0, 10, length=4)


def test_a_layer_lands_exactly_where_it_should(clips, tmp_path):
    logo = still(tmp_path / "logo.png", (255, 0, 0, 255))
    e = layered([{"src": logo, "size": .25, "x": .25, "y": .5, "start": 1, "dur": 1}], clips, tmp_path)
    base, out = list(e.frames()), list(e.picture())
    assert (base[23] == out[23]).all() and (base[48] == out[48]).all()          # on for its own second only
    changed = (base[30] != out[30]).any(-1)
    ys, xs = np.nonzero(changed)
    assert abs(xs.min() - 40) <= 1 and abs(xs.max() - 119) <= 1 and abs(ys.min() - 70) <= 1 and abs(ys.max() - 109) <= 1
    assert (out[30][90, 80] == (255, 0, 0)).all()


def test_blend_modes_match_their_formulas(clips, tmp_path):
    from hardcut.layers import BLENDS, over
    want = {"normal": .8, "add": 1.0, "screen": .88, "lighten": .8, "multiply": .32, "darken": .4, "overlay": .64,
            "soft-light": .4 + .6 * (.4 ** .5 - .4), "hard-light": .76, "difference": .4}
    assert set(want) == set(BLENDS)
    for mode, v in want.items():
        for alpha in (1, .5):
            b = np.full((4, 4, 3), 102, np.uint8)
            over(b, 0, 0, np.full((4, 4, 4), .8, np.float32) * np.float32([alpha] * 4) / np.float32([1, 1, 1, .8]), mode)
            assert b[0, 0, 0] / 255 == pytest.approx(.4 + (v - .4) * alpha, abs=.006), mode


def test_soft_edges_do_not_darken(clips, tmp_path):
    """White on white must stay white wherever the layer is moved, turned, shrunk or blurred."""
    white = still(tmp_path / "w.png", (255, 255, 255, 255))
    back = {"shape": "rect", "color": "#ffffff"}
    top = {"src": white, "size": .3, "x": [[0, .2], [1, .8]], "rotate": [[0, 0], [1, 90]], "turn": 30, "scale": .5, "blur": .02,
           "opacity": .7, "mask": {"shape": "ellipse", "feather": .1}}
    out = list(layered([back, top], clips, tmp_path).picture())
    assert min(f.min() for f in out) >= 254


def test_moving_layers_blur_and_still_ones_do_not(clips, tmp_path):
    def edge(x, **kw):
        s = layered([{"shape": "rect", "w": .2, "h": .5, "x": x, **kw}], clips, tmp_path).layers[0].sprite(6)[2]
        a = s[s.shape[0] // 2, :, 3]
        return ((a > .05) & (a < .95)).sum()
    fast = [[0, .1], [.5, .9, "linear"]]
    assert edge(.5) <= 2 < 8 < edge(fast)
    assert edge(fast, motion_blur=False) <= 2


@pytest.mark.parametrize("move", ["none", "fade", "type", "pop", "slam", "rise", "drop", "slide", "reveal", "blur"])
@pytest.mark.parametrize("by", ["letter", "word", "line", "all"])
def test_text_comes_in_and_leaves(move, by, clips, tmp_path):
    e = layered([{"text": "one *two*\nthree", "size": .15, "animate": {"in": move, "out": move, "by": by, "dur": .3}}], clips, tmp_path)
    ly = e.layers[0]
    ink = [0 if s is None else float(s[2][..., 3].sum()) for s in map(ly.sprite, range(0, ly.n))]
    full = ink[len(ink) // 2]
    assert full > 200
    if move != "none":
        assert (ink[0] < full * .5 or move == "type") and (ink[-1] < full * .6 or move == "slam")       # a slam leaves by growing
        assert ink[int(ly.text.settled[0] * 24) + 1] == pytest.approx(full, rel=.02)


def test_text_words_land_on_beats(clips, tmp_path):
    e = layered([{"text": "one two three", "start": 1, "animate": {"in": "pop", "stagger": "beat"}}], clips, tmp_path, music=clips["beat"])
    ly = e.layers[0]
    at = [ly.first / 24 + u["in"] for u in ly.text.units]
    assert all(min(abs(a - b) for b in e.beat_times()) < 1e-6 for a in at) and np.allclose(np.diff(at), .5, atol=.02)


def test_times_can_point_at_clips_and_beats(clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"]}, {"src": clips["b"]}], "cuts": ["shockwave"], "music": clips["beat"],
              "layers": [{"shape": "rect", "start": "clip 2", "end": "clip 2 end - 0.5"}, {"shape": "rect", "start": "beat 3"}]}, tmp_path)
    t0, n, _ = e.spans[0]
    assert e.layers[0].first == t0 + n // 2 and e.layers[0].first + e.layers[0].n == e.total - 12
    assert e.layers[1].first / 24 == pytest.approx(1.1, abs=.03)


def test_layer_sound_is_off_and_never_wakes_the_clips(clips, tmp_path):
    ly = {"src": clips["a"], "size": .3}
    plan = {"volume": 0, "clips": [{"src": clips["b"]}]}
    assert not any(s.any() for s in edit({**plan, "layers": [ly]}, tmp_path).stems())
    loud = edit({**plan, "layers": [{**ly, "volume": .5, "start": 1, "dur": 1}]}, tmp_path).stems()[0]
    assert not loud[:SR - 10].any() and loud[int(1.5 * SR):int(1.6 * SR)].any() and not loud[2 * SR + 10:].any()


def test_footage_inside_text(clips, tmp_path):
    e = layered([{"src": clips["b"], "matte": {"text": "HI", "size": .6, "font": "anton"}}], clips, tmp_path)
    base, out = next(e.frames()), next(e.picture())
    changed = (base != out).any(-1).mean()
    assert .03 < changed < .4


def test_camera_speed_and_look_on_a_clip(clips, tmp_path):
    e = edit({"clips": [{"src": clips["a"], "speed": [[0, 1], [1, 1], [1.2, .25], [3, .25]], "look": "noir",
                         "camera": {"zoom": [[0, 1], [-.1, 2]], "x": 0}}]}, tmp_path)
    c = e.clips[0]
    assert c.n > 72 * 2 and c.map.rate[-1] == pytest.approx(.25)
    assert not c.plain
    f = list(e.frames())
    assert len(f) == e.total and np.abs(f[40].astype(int).max(-1) - f[40].min(-1)).mean() < 3         # noir is grey
    with pytest.raises(HardcutError, match="not both"):
        edit({"clips": [{"src": clips["a"], "speed": .5, "fx": ["hero-ramp"]}]}, tmp_path)


def test_look_in_memory_matches_the_cube(clips):
    from hardcut.looks import apply
    rng = np.random.default_rng(1).integers(0, 256, (40, 40, 3), np.uint8)
    p = {"halation": 0, "grain": 0, "vignette": 0, "strength": 1}
    want = np.clip(RECIPES["teal-orange"].fn(rng / 255), 0, 1) * 255
    assert np.abs(apply(rng, "teal-orange", p, 0) - want).max() <= .51


def test_a_plan_can_hold_another_plan(clips, tmp_path):
    inner = tmp_path / "inner.json"
    inner.write_text(json.dumps({"clips": [{"src": clips["a"], "out": 1}, {"src": clips["b"], "out": 1}]}))
    e = edit({"clips": [{"src": str(inner)}], "layers": [{"src": str(inner), "size": .3}]}, tmp_path)
    assert e.total == 48 and len(e.nested) == 1
    inner.write_text(json.dumps({"clips": [{"src": "inner.json"}]}))
    with pytest.raises(HardcutError, match="contains itself"):
        edit({"clips": [{"src": str(inner)}]}, tmp_path)


def test_transparent_video_keeps_its_holes(clips, tmp_path):
    p = str(tmp_path / "a.mov")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:size=64x36:rate=24:d=1,format=rgba,colorchannelmixer=aa=0.5",
                    "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le", p], check=True)
    s = layered([{"src": p}], clips, tmp_path).layers[0].sprite(3)[2]
    assert s[90, 160, 3] == pytest.approx(.5, abs=.02) and s[90, 160, 0] == pytest.approx(.5, abs=.03)


def test_adjust_layer_stays_inside_its_mask(clips, tmp_path):
    e = layered([{"adjust": {"exposure": -3}, "mask": {"x": .25, "w": .5}}], clips, tmp_path)
    a, b = next(e.frames()), next(e.picture())
    assert (a[:, W // 2 + 2:] == b[:, W // 2 + 2:]).all() and b[:, :W // 2 - 2].mean() < a[:, :W // 2 - 2].mean() * .5


def test_music_can_drive_a_setting(clips, tmp_path):
    e = layered([{"shape": "ellipse", "w": .2, "scale": {"sound": "all", "from": 1, "to": 2}}], clips, tmp_path, music=clips["beat"])
    t = e.layers[0].t["scale"]
    assert min(t(.12 + i / 2) for i in range(5)) > 1.5 > 1.2 > t(.52)


@pytest.mark.parametrize("layer,words", [
    ({"text": "a", "src": "b"}, "exactly one"),
    ({"text": "a", "colour": "#fff"}, "unknown key colour"),
    ({"text": "a", "color": "redd"}, "#rrggbb"),
    ({"text": "a", "font": "No Such Font 77"}, "No font called"),
    ({"text": "a", "start": 9}, "but the edit is"),
    ({"text": "a", "start": "clip 4"}, "no clip 4"),
    ({"text": "a", "blend": "burny"}, "unknown blend"),
    ({"text": "one two", "dur": .3, "animate": {"in": "pop"}}, "need"),
    ({"text": "\U0001F525"}, "image layer"),
    ({"shape": "rect", "scale": {"sound": "bass"}}, "needs music"),
    ({"adjust": {"exposure": 1}, "x": .2}, "does nothing"),
    ({"src": "gone.png"}, "No such file"),
])
def test_layer_mistakes_get_a_useful_answer(layer, words, clips, tmp_path):
    with pytest.raises(HardcutError, match=words):
        layered([layer], clips, tmp_path)


def test_handoff_carries_layers(clips, tmp_path):
    from hardcut import handoff
    e = layered([{"adjust": {"exposure": -1}}, {"name": "title", "text": "HI", "start": 1, "dur": 1, "blend": "screen"}], clips, tmp_path)
    r = handoff.build(e, str(tmp_path / "pkg"))
    top = ET.parse(r["timeline"]).getroot().findall(".//video/track")[-1]
    clip = top.find("clipitem")
    assert (clip.find("start").text, clip.find("end").text, clip.find("compositemode").text) == ("24", "48", "screen")
    assert probe(os.path.join(tmp_path, "pkg", "layers", "01_title.mov"))["alpha"] and r["not_carried_over"] == ["layer 1"]


def test_watch_finds_the_shots(clips, tmp_path):
    from hardcut import eyes
    p = str(tmp_path / "joined.mp4")
    edit({"clips": [{"src": clips["a"], "out": 1.5}, {"src": clips["b"], "out": 1}, {"src": clips["mute"], "out": 2}]}, tmp_path).render(p)
    r = eyes.watch([p], str(tmp_path / "w"))
    assert [s["in"] for s in r["files"][0]["shots"]] == [0, 1.5, 2.5]
    assert all(s["in"] <= s["peak"] <= s["out"] for s in r["files"][0]["shots"]) and os.path.isfile(r["sheets"][0])


def test_review_finds_what_is_wrong(clips, tmp_path, capsys):
    joined = str(tmp_path / "joined.mp4")
    edit({"clips": [{"src": clips["a"], "out": 1.5}, {"src": clips["b"], "out": 1.5}]}, tmp_path).render(joined)
    plan = {"clips": [{"src": joined, "out": 1.6}, {"src": clips["mute"], "out": 1.5}],           # 0.1s of the next shot leaks in
            "layers": [{"text": "far too many words to read in so little time here", "size": .05, "start": 1.8, "dur": 1},
                       {"text": "OFF", "x": 0, "y": .1, "start": 1.8}]}
    p = tmp_path / "p.json"
    p.write_text(json.dumps(plan))
    assert cli.main(["edit", str(p), "-o", str(tmp_path / "o.mp4"), "--review", str(tmp_path / "rv")]) == 0
    r = json.loads(capsys.readouterr().out)["review"]
    said = " | ".join(f["what"] for f in r["findings"])
    assert "beside a cut" in said and "words readable" in said and "runs off" in said and os.path.isfile(r["sheets"][0])
    assert cli.main(["check", str(p)]) == 0
    c = json.loads(capsys.readouterr().out)
    assert c["cuts"][0]["at"] == pytest.approx(1.583, abs=.03) and c["size"] == [W, H]


def test_beats_finds_the_drop(tmp_path):
    from hardcut import beats
    n = SR * 16
    t = np.arange(n) / SR
    x = np.random.default_rng(0).normal(0, .004, n)
    for i in range(32):                                          # a tick on every beat, and from 8s on a heavy bass
        a = int((.1 + i / 2) * SR)
        x[a:a + 3000] += np.random.default_rng(i).normal(0, .1, 3000)[:n - a] * np.exp(-np.arange(min(3000, n - a)) / 700)
        if i >= 16:
            m = min(20000, n - a)
            x[a:a + m] += .6 * np.sin(2 * np.pi * 55 * t[:m]) * np.exp(-np.arange(m) / 14000)
    p = str(tmp_path / "song.wav")
    write_wav(p, np.stack([x, x], 1).astype(np.float32))
    r = beats.find(p)
    assert len(r["drops"]) == 1 and r["drops"][0] == pytest.approx(8.1, abs=.04)
    assert r["sections"][-1]["level"] == "loud" and r["sections"][-1]["from"] == pytest.approx(8.1, abs=.6)


# --- cutouts, faces and tracking ---

def scene(tmp_path, dots=False, n=30):
    """A bright blob with a face-like texture walking across a plain wall, 320x180."""
    rng = np.random.default_rng(3)
    patch = cv2.GaussianBlur(rng.integers(0, 255, (60, 60, 3), np.uint8), (0, 0), 1.2)
    p = str(tmp_path / f"scene{dots}.mp4")
    from hardcut.media import Writer
    w = Writer(p, (W, H), 24, crf=8)
    wall = np.full((H, W, 3), 70, np.uint8)
    for k in range(n):
        f = wall.copy()
        x, y = 40 + 5 * k, 50 + k
        if dots:
            f[y:y + 60, x:x + 60] = patch
        else:
            cv2.ellipse(f, (x + 30, y + 40), (24, 50), 0, 0, 360, (235, 190, 160), -1, cv2.LINE_AA)
        w.write(f)
    w.close()
    return p


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("HARDCUT_CACHE", str(tmp_path_factory.getbasetemp() / "cache"))


def test_point_tracking_is_accurate(tmp_path):
    from hardcut import vision
    from hardcut.media import read_frames
    fr = np.stack([f.copy() for f in read_frames(probe(scene(tmp_path, True)), 0, 30, (W, H), 24)])
    r = vision.follow_point(fr, 10, [(40 + 50 + 30) / W, (50 + 10 + 30) / H], .3)
    assert r["found"].all()
    assert np.abs(r["x"] * W - (70 + 5 * np.arange(30))).max() < 1.5 and np.abs(r["y"] * H - (80 + np.arange(30))).max() < 1.5
    assert np.abs(r["size"] - 1).max() < .03 and np.abs(r["roll"]).max() < 2


def test_a_layer_sticks_to_what_it_follows(tmp_path):
    p = scene(tmp_path, True)
    e = edit({"clips": [{"src": p}], "layers": [{"shape": "rect", "w": .05, "color": "#00ff00", "follow": {"on": [70 / W, 80 / H], "box": .3}, "y": -.25}]}, tmp_path)
    for k, f in enumerate(e.picture()):
        green = (f[..., 1] > 200) & (f[..., 0] < 60) & (f[..., 2] < 60)
        ys, xs = np.nonzero(green)
        assert abs(xs.mean() - (70 + 5 * k)) < 3 and abs(ys.mean() - (80 + k - .25 * H)) < 3, k


def test_text_goes_behind_the_subject(tmp_path):
    p = scene(tmp_path)
    word = {"shape": "rect", "color": "#0000ff"}
    e = edit({"clips": [{"src": p}], "layers": [{**word, "behind": "light"}]}, tmp_path)
    for k, f in enumerate(e.picture()):
        x, y = 40 + 5 * k + 30, 50 + k + 40
        assert f[y, x, 0] > 180, k                                        # the body stays in front
        assert f[20, 300, 2] > 240 and f[20, 300, 0] < 20                 # and the layer fills the wall
    e = edit({"clips": [{"src": p}], "layers": [{**word, "only": "light"}]}, tmp_path)
    f = list(e.picture())[15]
    assert f[50 + 15 + 40, 40 + 75 + 30, 2] > 240 and abs(int(f[20, 300, 2]) - 70) < 6


def test_cutout_with_an_outline(clips, tmp_path):
    e = layered([{"src": scene(tmp_path), "cutout": "light", "outline": {"color": "#ff0000", "width": .02}, "end": 1}], clips, tmp_path)
    s = e.layers[0].sprite(10)[2]
    whole = np.zeros((H, W, 4), np.float32)
    x, y, p = e.layers[0].sprite(10)
    whole[y:y + p.shape[0], x:x + p.shape[1]] = p
    assert whole[60 + 40, 90 + 30, 3] > .95 and whole[10, 310, 3] < .02 and .08 < (s[..., 3] > .5).mean()
    red = (whole[..., 0] > .9) & (whole[..., 1] < .1)
    assert red.sum() > 200


def test_a_ghost_of_an_old_shot_does_not_linger(tmp_path):
    from hardcut import vision
    a = np.full((6, 90, 160, 3), 70, np.uint8)
    a[:, 20:80, 20:60] = 230
    b = np.full((6, 90, 160, 3), 160, np.uint8)
    b[:, 20:80, 100:140] = 20
    m = vision.mattes(np.concatenate([a, b]), "light")
    assert m[5][50, 40] > 200 and m[6][50, 40] < 40 and m[6][50, 120] > 200


def test_cutouts_are_kept_for_the_next_render(tmp_path, monkeypatch):
    from hardcut import vision
    f = np.full((1, 90, 160, 3), 70, np.uint8)
    f[:, 20:80, 20:60] = 230
    first = vision.mattes(f, "light")
    monkeypatch.setattr(vision.Cutter, "_run", lambda *a: pytest.fail("asked the model again"))
    assert (vision.mattes(f, "light") == first).all()


def test_a_damaged_download_is_refused(tmp_path, monkeypatch):
    import io
    from hardcut import vision
    monkeypatch.setattr(vision.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not a model"))
    with pytest.raises(HardcutError, match="damaged"):
        vision.model_path("person")
    assert not [f for _, _, fs in os.walk(vision.cache()) for f in fs if "human" in f]


@pytest.mark.parametrize("layer,words", [
    ({"text": "a", "behind": "persn"}, "which cutout"),
    ({"text": "a", "behind": True, "only": True}, "Choose one"),
    ({"text": "a", "follow": "nose"}, "follow \"face\""),
    ({"text": "a", "outline": {"size": 1}}, "outline takes"),
    ({"adjust": {"blur": .1}, "follow": "face"}, "does nothing"),
])
def test_cutout_mistakes_get_a_useful_answer(layer, words, clips, tmp_path):
    with pytest.raises(HardcutError, match=words):
        layered([layer], clips, tmp_path)


def test_no_face_says_so(clips, tmp_path):
    e = layered([{"text": "a", "follow": "face", "end": .3}], clips, tmp_path)
    with pytest.raises(HardcutError, match="no face found"):
        next(e.picture())


def test_auto_focus_keeps_the_subject_in_the_crop(tmp_path):
    p = scene(tmp_path)
    e = edit({"size": [90, 180], "clips": [{"src": p, "focus": "auto"}]}, tmp_path)
    f = list(e.frames())
    for k in (2, 15, 27):
        body = f[k][..., 0] > 180
        x = np.nonzero(body)[1].mean()
        assert body.mean() > .1 and 25 < x < 65, (k, x)


def test_review_notices_a_letter_that_is_wholly_outside(clips, tmp_path):
    from hardcut import eyes
    for x, off in ((.5, False), (.1, True)):
        e = layered([{"text": "HARD", "size": .3, "x": x, "font": "anton"}], clips, tmp_path)
        assert any("runs off" in f["what"] for f in eyes.advice(e)) == off


def test_handoff_keeps_text_behind_the_subject(tmp_path):
    from hardcut import handoff
    from hardcut.media import read_layer
    e = edit({"clips": [{"src": scene(tmp_path)}], "layers": [{"name": "bar", "shape": "rect", "behind": "light", "end": .5}]}, tmp_path)
    handoff.build(e, str(tmp_path / "pkg"))
    i = probe(str(tmp_path / "pkg" / "layers" / "01_bar.mov"))
    a = list(read_layer(i, 0, 11, (W, H), 24))[10][..., 3]
    assert a[20, 300] > 250 and a[60 + 40, 90 + 30] < 5
