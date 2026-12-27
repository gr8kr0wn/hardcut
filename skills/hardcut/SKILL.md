---
name: hardcut
description: Edit video like a professional - watch raw footage and find its best moments, then build the edit - multi-track layers, keyframes, blend modes, masks, cutouts, text behind people, face and object tracking, face blur, auto reframe, 3D moves from a flat photo, rack focus, shot matching, changing one colour, rain, snow, sparks and light leaks, split screens, animated and beat-synced text, footage inside text, whip pans, crash zooms, glitch cuts, speed ramps with optical-flow slow motion, camera shake, cinematic looks, beat-synced montages - and review the result for mistakes before delivery. Premiere / Resolve handoff. Use when someone wants a TikTok, reel, trailer, montage, velocity or hype edit, an edit cut to music, a transition, speed ramp, title or colour look, or says "edit this like a pro", even if they name no effect. Runs on a CPU. Pairs with ffmpeg-skill for captions, loudness and exports.
---

# HARDCUT

You are the editor; this is your timeline. 34 moves you call by name, layers and keyframes for everything else, and two tools
that let you see: `watch` for the footage and `review` for your own edit.

**Never add sound the person did not ask for.** Their music or their clip's own sound is the whole soundtrack. No whooshes,
hits or risers, however well they would fit. Use `sfx` only when they ask for sound effects, or ask you to add beats or hits
to the track. When you cut to a song, set `"volume": 0` so the footage's own sound stays out too, unless they want it.

Run everything through `python3 <skill-dir>/run.py`. Below that is written `hardcut`.
First use: `hardcut doctor`. It needs FFmpeg 5+, Python 3.10+, and `pip install numpy opencv-python-headless pillow onnxruntime`.

## Work like an editor

1. **Watch before you cut.** `hardcut watch *.mp4 -o watch` finds every shot, its busiest moment, which way it moves and roughly where
   the subject is, and makes contact sheets. Open every sheet. The numbers find candidates; you choose. Never use footage you have not seen.
2. **Listen to the shape of the song.** `beats` gives the grid, the quiet and loud `sections`, and the `drops`. Give each a job.
3. **Write the story in one line first.** Who, what changes, what is the best moment. Put the best moment on the biggest hit.
   Set things up before they pay off: show the can, then explode it.
4. **Cut plain first.** Pick shots and order with plain cuts. If it does not work plain, no transition will save it.
5. **Spend moves like money.** Most cuts stay plain. In a normal piece, one or two signature moves a minute, on a change of place, time
   or energy. Hype edits may use one on half the cuts, and then vary them.
6. **Add layers last**, and only ones with a reason: a word that lands, a comparison, a mood. See `references/layers.md`.
7. **Put the hit on the frame.** `at` is the exact instant of contact or reveal. Look at frames around it. Do not guess.
8. **Check, preview, review, fix, repeat.** `check` reads the plan without rendering. `edit --preview --review DIR` renders fast, lists what
   looks wrong and makes a sheet of every shot, cut and layer. Open the sheets, be harsh, change the plan, go again. Expect two or three rounds.
   Only then render full size. A finding can be deliberate; know why before you ignore it.

## Commands

```
hardcut watch a.mp4 b.mp4 -o watch            find the shots and moments, make contact sheets
hardcut check plan.json                       how the plan will play, and what looks wrong, without rendering
hardcut edit plan.json -o p.mp4 --preview --review rv     fast render, then faults and sheets
hardcut list                                  every recipe, one line each
hardcut show whip-pan                         when to use it, when not to, every setting
hardcut cut whip-pan a.mp4 b.mp4 -o out.mp4 --a-out 4.2 --b-in 1
hardcut fx hero-ramp jump.mp4 --at 2.4 -o out.mp4 --set slow=0.2
hardcut grade print-film clip.mp4 -o out.mp4 --set strength=0.7
hardcut beats track.mp3                       tempo, every beat, quiet and loud parts, drops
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
| A punch, clash or landing that must fall on a drum | a clip's `hit` |
| Slow motion on anime or stepped animation | `smooth: false` with `hit` or `speed` |
| TikTok or AMV edit to a hard track | `velocity` on every moving shot after the drop |
| Meet a character, show a number | `freeze-hit` |
| Something lands | `impact-shake` |
| Talking head drags, jump cut shows | `punch-in` |
| Dead tripod or AI shot | `handheld`, `slow-push` |
| Words on screen, split screen, picture in picture, bars, scrims | `layers` |
| Text behind a person, colour only on them, blurred background | a layer with `behind` or `only` |
| A label on a face, a sign on a wall, a blurred face | a layer or mask with `follow` |
| A photo, or a dead flat shot | a clip's `depth`: a camera that moves through it, or pulls focus |
| Two shots that do not look like the same day | `match` on the second |
| Grey, yellow or murky footage | `auto`, before any look |
| A film grade | `wheels`, `curve`, `glow` on the clips, or the user's own `lut` |
| Heat, dread, a title that breathes | `displace`, small |
| Change the car's colour, keep only the red | `colors` |
| Weather, embers, dust, a warm leak over a cut | an `overlay` layer, half of it `behind` the person |
| Your own zoom, pan or speed curve | a clip's `camera` and `speed` |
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

- `src` can be a photo. It lasts 3 seconds unless `out` says otherwise, and makes no sound.
- `auto`, `match`, `colors` and `depth` on a clip fix colour and add a moving camera or a lens. See "Clips can do more too" in `references/layers.md`.
- `layers` go over the cut: video, images, text, shapes and adjustments with keyframes. Read `references/layers.md` before using them.
- `cuts[i]` joins clip i and i+1. `null` is a plain cut. Most entries should be `null`.
- `at` counts from the clip's `in`. For camera moves on a clip that also has a speed move, `at` is in the new, retimed clip.
- One speed move per clip. Camera moves stack in order.
- `snap: 1` trims every clip so cuts land on a beat; `2` uses every second beat. Clips are only shortened, so give each
  half a second extra. Check `music.confidence` in the result: under 0.4, listen before trusting the grid.
- `volume` sets the clips' own sound, `gain` one clip. `sfx` is off. On request only: `"sfx": 0.5` in the plan gives every
  move its effect at that level, and `"sfx": true` or a sound name on one move gives it to that move alone.
- Clips of another shape are filled and cropped to `size`. `focus` says what the crop keeps: `0.3` (0 left, 1 right), or
  `[[0, 0.3], [1.5, 0.6]]` to follow a subject across the clip, or `"auto"`, which keeps the face, or else the subject, in the crop. For
  vertical, set it on every clip and look at the result.
- 60 fps from a 24 or 30 fps source is smooth only on clips with a speed move. For a gentle one use
  `{"id": "velocity", "fast": 1, "slow": 0.7, "beat": 4}`.

`luma-melt`, `slice-push`, `strobe-cut` and `shockwave` overlap the two clips, so they shorten the edit by `frames`.
All other cuts keep the running time exactly.

## A TikTok edit, step by step

1. Run `beats` on the track and take a time from `drops`: the moment the bass jumps in. Start `music.in` 8 kicks or fewer before it, on a beat.
2. Check the tempo against the bass. Slowed phonk and trap are often read at double time (168 for a real 84). Then use
   `snap: 2` and set `velocity`'s `beat` to the kick spacing in seconds, not to the detected beat.
3. Before the drop: two to four calm, slowed shots with a `slow-push` or `camera` zoom. If the song goes quiet, let one word land on
   each beat. The last shot should be waiting for something, and pull in as the drop comes.
4. On the drop: the most violent frame you have, on the exact beat, not a few frames later. `impact-shake`, or `flash-frame` into it.
5. After it: one or two kicks a shot, `velocity` on each, big transitions on about half the cuts.
6. Break the pattern once in the middle: a split screen, a two-kick shot, a half-kick double cut.
7. Put the best thing that happens in the footage exactly on a late kick, and end within two kicks of it.
8. Render `size: [1080, 1920], fps: 60`. Look at frames around every cut for shots leaking in from the source's own edits.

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
layer, and that halation, grain and vignette exist only in the rendered video. Layers
arrive as ProRes 4444 with transparency, each on its own track; adjust layers cannot, and are listed under `not_carried_over`.

## Report

Say what you made, the length, and which moves landed where. Then name anything the person should judge for themselves.
Say you checked the picture only if you viewed frames from the finished file. You cannot hear it, so say so if sound matters.

Full settings for every recipe: `references/recipes.md`. Layers, keyframes and text: `references/layers.md`.
