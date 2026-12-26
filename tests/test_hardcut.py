import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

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
