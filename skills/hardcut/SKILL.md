---
name: hardcut
description: Signature video editing moves on real footage - whip pans, crash zooms, film burns, glitch and strobe cuts, speed ramps and beat-synced velocity edits with optical-flow slow motion, freeze frames, rewinds, camera shake, punch-ins, cinematic looks and LUTs, beat-synced montages - with a Premiere Pro / DaVinci Resolve handoff. Use when someone wants a transition, a speed ramp, a hype or cinematic edit, a montage cut to music, a colour look, or says "make this edit hit harder", even if they name no effect. Pairs with ffmpeg-skill for trims, silence removal, captions, loudness and platform exports.
---

# HARDCUT

34 editing moves you call by name. Each has real motion blur and advice on when to leave it out.

**Never add sound the person did not ask for.** Their music or their clip's own sound is the whole soundtrack. No whooshes,
hits or risers, however well they would fit. Use `sfx` only when they ask for sound effects, or ask you to add beats or hits
to the track. When you cut to a song, set `"volume": 0` so the footage's own sound stays out too, unless they want it.

Run everything through `python3 <skill-dir>/run.py`. Below that is written `hardcut`.
First use: `hardcut doctor`. It needs FFmpeg 5+, Python 3.10+, and `pip install numpy opencv-python-headless`.

## Work like an editor

1. **Watch before you cut.** Make a contact sheet of every source and look at it. Write down, per shot: what moves,
   which way, where the subject sits, and the second the action peaks. Never place a move on footage you have not seen.
2. **Cut the story first.** Pick shots and order with plain cuts. If it does not work plain, no transition will save it.
3. **Spend moves like money.** Most cuts should stay plain. In a normal piece, use one or two signature moves a minute, on
   a change of place, time or energy. Only hype edits and montages earn one on most cuts, and then vary them.
4. **Put the hit on the frame.** `at` is the exact instant of contact, landing or reveal. Find it by looking at frames
   around it, not by guessing.
5. **Preview, look, fix, then render.** Use `--preview`, view frames from the middle of every move, and only then render full size.

## Commands

```
hardcut list                                  every recipe, one line each
hardcut show whip-pan                         when to use it, when not to, every setting
hardcut cut whip-pan a.mp4 b.mp4 -o out.mp4 --a-out 4.2 --b-in 1
hardcut fx hero-ramp jump.mp4 --at 2.4 -o out.mp4 --set slow=0.2
hardcut grade print-film clip.mp4 -o out.mp4 --set strength=0.7
hardcut beats track.mp3                       tempo and every beat
hardcut edit plan.json -o out.mp4             a whole edit in one encode
hardcut luts DIR / hardcut sounds DIR         .cube looks / WAV effects for any editor
```

Flags for anything that renders: `--preview` (half size, fast), `--look ID`, `--sfx` (only if asked),
`--handoff DIR` (editor package), `--deliver PRESET` (finish through ffmpeg-skill).
Every command prints JSON. On `"ok": false`, `error` says what to change.

## Which move

| The moment | Reach for |
|---|---|
| New place, same energy | `whip-pan`; match `direction` to the movement in the shot |
| Going closer or inside | `crash-zoom`; aim `x`,`y` at the thing we enter |
| Subject turns or flips | `barrel-roll` |
| Drum hit, camera flash, shock | `flash-frame`, `shockwave` |
| Time has passed, a memory | `film-burn`, `luma-melt`, `gate-slip` |
| Tech, failure, something wrong | `glitch-cut`, `dutch-tilt` |
| Build into a drop | `strobe-cut`, `slice-push`, `beat-stutter` |
| The peak of an action | `hero-ramp` |
| TikTok or AMV edit to a hard track | `velocity` on every moving shot after the drop |
| Meet a character, show a number | `freeze-hit` |
| Something lands | `impact-shake` |
| Talking head drags, jump cut shows | `punch-in` |
| Dead tripod or AI shot | `handheld`, `slow-push` |
| Not sure what grade | `print-film` at `strength` 0.7 |

Do not use: two different flashy cuts back to back in calm work; `strobe-cut` or repeated `flash-frame` for a general
audience without a flashing-images warning; a look on log or HDR footage before it is converted to Rec.709.

## Plans

An edit is a JSON file. Paths are relative to it. Times are seconds or `m:ss`.

```json
{
  "size": [1080, 1920], "fps": 30,
  "music": {"src": "track.mp3", "volume": 0.7},
  "snap": 2,
  "look": {"id": "teal-orange", "strength": 0.8},
  "clips": [
    {"src": "a.mp4", "in": 3.0, "out": 5.5},
    {"src": "b.mp4", "in": "0:12", "out": "0:16", "fx": [{"id": "hero-ramp", "at": 1.8}]},
    {"src": "c.mp4", "fx": [{"id": "impact-shake", "at": 0.6}, "handheld"]}
  ],
  "cuts": ["whip-pan", {"id": "film-burn", "frames": 30}]
}
```

- `cuts[i]` joins clip i and i+1. `null` is a plain cut. Most entries should be `null`.
- `at` counts from the clip's `in`. For camera moves on a clip that also has a speed move, `at` is in the new, retimed clip.
- One speed move per clip. Camera moves stack in order.
- `snap: 1` trims every clip so cuts land on a beat; `2` uses every second beat. Clips are only shortened, so give each
  half a second extra. Check `music.confidence` in the result: under 0.4, listen before trusting the grid.
- `volume` sets the clips' own sound, `gain` one clip. `sfx` is off. On request only: `"sfx": 0.5` in the plan gives every
  move its effect at that level, and `"sfx": true` or a sound name on one move gives it to that move alone.
- Clips of another shape are filled and cropped to `size`. `focus` says what the crop keeps: `0.3` (0 left, 1 right), or
  `[[0, 0.3], [1.5, 0.6]]` to follow a subject across the clip. For vertical, set it on every clip after looking at frames.
- 60 fps from a 24 or 30 fps source is smooth only on clips with a speed move. For a gentle one use
  `{"id": "velocity", "fast": 1, "slow": 0.7, "beat": 4}`.

`luma-melt`, `slice-push`, `strobe-cut` and `shockwave` overlap the two clips, so they shorten the edit by `frames`.
All other cuts keep the running time exactly.

## A TikTok edit, step by step

1. Run `beats` on the track, then find the drop: the moment the bass jumps in. Start `music.in` 8 kicks or fewer before it, on a beat.
2. Check the tempo against the bass. Slowed phonk and trap are often read at double time (168 for a real 84). Then use
   `snap: 2` and set `velocity`'s `beat` to the kick spacing in seconds, not to the detected beat.
3. Before the drop: two to four calm, slowed shots with a `slow-push`. The last one should be waiting for something.
4. On the drop: `flash-frame` into the most striking shot, with `impact-shake`.
5. After it: one or two kicks a shot, `velocity` on each, big transitions on about half the cuts.
6. Put the best thing that happens in the footage exactly on a late kick, and end within two kicks of it.
7. Render `size: [1080, 1920], fps: 60`. Look at frames around every cut for shots leaking in from the source's own edits.

## With ffmpeg-skill

[ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) is the engine for everything that is not a signature move. Order matters:

1. ffmpeg-skill: HDR or log to SDR, sync, silence removal, rough trims, reframing.
2. HARDCUT: moves, speed, look, music.
3. ffmpeg-skill: captions (after the moves, or they will be thrown about too), loudness, platform export, checks.

`--deliver youtube` (or `reels`, `tiktok`, `x`) runs step 3's export for you. If captions are wanted, render without
`--deliver`, caption, then export. HARDCUT finds ffmpeg-skill in the usual skill folders; otherwise set `FFMPEG_SKILL`.
If it is not installed: `npx skills add kajisho5/ffmpeg-skill`.

## Handing over to a human editor

`--handoff DIR` writes `timeline.xml` (Final Cut Pro 7 XML, for Premiere Pro and Resolve), each move as ProRes 422 HQ, the
clip and music sound as separate files (and effects, if used), and the look as a `.cube`. Clips that already match the timeline stay linked to the camera
original; the rest are conformed to ProRes. The grade is not baked in: tell the editor to put the LUT on an adjustment
layer, and that halation, grain and vignette exist only in the rendered video.

## Report

Say what you made, the length, and which moves landed where. Then name anything the person should judge for themselves.
Say you checked the picture only if you viewed frames from the finished file. You cannot hear it, so say so if sound matters.

Full settings for every recipe: `references/recipes.md`.
