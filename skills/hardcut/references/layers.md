# Layers, keyframes and text

`layers` in a plan is a list, bottom layer first. Each layer sits over the finished cut.

```json
"layers": [
  {"name": "title", "text": "TWO *PERCENT* LEFT", "font": "anton", "size": 0.2, "start": "clip 1 + 0.4", "end": "clip 1 end",
   "animate": {"in": "reveal", "by": "word", "stagger": "beat"}, "shadow": true},
  {"src": "logo.png", "size": 0.2, "x": 0.88, "y": 0.1, "opacity": 0.8},
  {"src": "broll.mp4", "in": 4, "start": 3, "dur": 2, "mask": {"shape": "ellipse", "w": 0.4}, "x": [[0, 1.4], [0.5, 0.8, "snappy"]]},
  {"adjust": {"exposure": -1.5, "blur": 0.02}, "start": "clip 3", "opacity": [[0, 0], [0.3, 1]]}
]
```

## What a layer can be: exactly one of these

| Key | Its own settings |
|---|---|
| `src` image, video or another plan (`.json`) | `size`: `cover`, `contain` or a share of the frame's width. `in`, `speed`, `loop`, `focus`. `volume` is 0: leave it, unless the person wants that sound |
| `text` | see below |
| `shape`: `rect` or `ellipse` | `w`, `h` as shares of the frame (`w` alone makes a square or circle), `radius`, `color`, `gradient: ["#a", "#b", angle]` |
| `adjust`: changes everything under it | `exposure` in stops, `contrast`, `saturation`, `temperature` and `tint` (-1 to 1), `vignette`, `blur`, `look` |

## Settings every layer has

- **Time:** `start`, and `end` or `dur`. Seconds, `"0:03.5"`, `"clip 2"`, `"clip 2 end - 0.3"`, or `"beat 8"` (beats count from the start of
  the edit). Prefer clips and beats to numbers: they stay right when a cut moves.
- **Place:** `x`, `y` (0 to 1, where its middle sits), `scale`, `rotate`, `anchor` ([0, 0.5] holds the left edge still).
  `turn` and `tilt` rotate it in 3D, in degrees. `opacity`. `blur` (share of the frame's short side).
- **Colour:** the `adjust` settings work on any single layer too, and `look`.
- **`blend`:** normal, add, screen, lighten, multiply, darken, overlay, soft-light, hard-light, difference.
  Light on black (sparks, leaks, flares): `screen`. Paper, dust and shadows on white: `multiply`.
- **`mask`:** `{"shape": "rect" | "ellipse" | "wipe", "x", "y", "w", "h", "radius", "rotate", "feather", "invert"}`, measured on the layer
  itself, or on the frame with `"space": "frame"`. A wipe uses `progress` 0 to 1 and `angle`.
- **`matte`:** another layer whose shape this one is seen through. Footage inside text: `{"src": "fire.mp4", "matte": {"text": "RUN", "size": 0.5}}`.
- `shadow` (`true`, or `x`, `y`, `blur`, `color`), `glow` 0 to 3, `motion_blur: false` to switch it off.
- **`graded: true`** puts it under the plan's `look`. Otherwise layers sit on top of the grade, so white text stays white. For B-roll that must
  match, give the layer the same `look`.

## Cutouts: in front, behind, or lifted out

- `"behind": "person"` on any layer: people in the shot stand in front of it. Text behind someone is `{"text": "RUN", "size": 0.9, "behind": "person"}`.
  On an `adjust` layer it changes only the background: grey world, blurred room, dark street.
- `"only": "person"` is the reverse: the layer shows on them alone.
- `"cutout": "person"` on a `src` layer lifts its own subject off its background, for stickers, clones and new places. Add `"outline": "#ffffff"`.
- Models: `person` (people, clean edges, the default), `any` (animals, products, robots; three times slower), `light` (fast, rougher, built in).
  The first two are fetched once, about 180 MB each. If the person is on mobile data, ask first or use `light`.
- Several people: `{"model": "person", "pick": [0.3, 0.5]}` keeps the one standing nearest to that place.
- On two CPU cores `person` needs roughly 0.5s a frame and `any` 1.5s. Keep these layers to the seconds that need them. Answers are
  remembered, so later renders of the same shot are fast; a preview and a full render are different sizes, so each pays once.
- Look at every cutout. Expect trouble with motion blur, dark clothes on dark walls, wispy hair, and a subject that is not the obvious one.

Make it read: put the word where the subject covers part of one or two letters, never most of the word. Big, two to five letters, a colour that
is not in the shot, and the head overlapping it. Split a word around the person if a letter would vanish.

## Following

- `"follow": "face"`: the layer rides on the face. `x`, `y` are then offsets from its middle, in face heights: `"y": -1` is just above the head.
- `"follow": [0.7, 0.3]`: it sticks to whatever is at that place, by its texture: a wall, a sign, a car, a shirt. `x`, `y` are offsets in shares
  of the frame. Choose somewhere with detail; blank walls cannot be followed. `{"on": [0.7, 0.3], "at": 0.8}` says when it is there.
- Settings, as `{"on": "face", ...}`: `scale` (grow with it, on), `rotate` (tilt with it, off), `steady` (smoothing in seconds, 0.08),
  `pick` ([x, y], which face), `box` (size of the patch to follow, 0.14).
- A mask can follow too. Blur a face: `{"adjust": {"blur": 0.05}, "mask": {"shape": "ellipse", "follow": "face", "feather": 0.02}}`.
  If the blur protects someone, check every frame: a turned or covered face can be missed.

## Keyframes

Any number above can be a list: `[[second, value], [second, value, ease], ...]`. Seconds count from the start of the layer; negative ones count
back from its end. The ease shapes the move that arrives at that keyframe.

`linear`, `ease`, `ease-in`, `ease-out`, `smooth`, `snappy` (fast, then settles: the default choice for arriving), `back` (overshoots),
`spring`, `bounce`, `hold` (jumps), or four numbers as in CSS `cubic-bezier`.

- Things arrive with `snappy` or `ease-out` and leave with `ease-in`. `linear` is for slow drifts only.
- `{"wiggle": 0.01, "speed": 2, "around": 0.5}` drifts by itself.
- `{"sound": "bass", "from": 1, "to": 1.15}` follows the music (`bass`, `mid`, `high`, `all`).
- Fast moves get real motion blur.

## Text

`font` (`anton` is tall and loud, `montserrat` is the clean default, or a font name or file), `size` (share of the short side), `color`,
`*starred words*` take `accent`, `stroke`, `box`, `align`, `width` (wraps at that share of the frame), `tracking`, `leading`, `case: "upper"`.

`animate`: `{"in", "out", "by", "stagger", "dur", "order", "times"}`

- `in` / `out`: `pop`, `slam`, `rise`, `drop`, `slide`, `reveal` (from behind its own line), `blur`, `type`, `fade`, `none`
- `by`: `letter`, `word`, `line`, `all`. `order`: `first`, `center`, `random`
- `stagger`: seconds between them, or `"beat"` for one on every beat. `times: [0, 0.4, 1.1]` sets each one, for words timed to a voice or lyric.

Taste: one or two fonts in an edit. Loud text is short. Give it 0.25s plus a quarter second a word on screen. Keep faces clear. On vertical
video stay between 8% and 80% of the height.

## Clips can do more too

- `camera`: `{"zoom": [[0, 1], [-0.01, 1.4, "ease-in"]], "x": 0.6, "y": 0.4, "rotate": 0}`. `x`, `y` are the point it looks at.
- `speed`: `0.5`, or a curve on the source's own seconds: `[[0, 2], [1, 2], [1.2, 0.3, "snappy"]]`.
- `look` and the colour settings above, for one shot.
- `src` can be another plan, to reuse a finished section.

## Things worth stealing

- **Eyelids:** two black `rect` layers, `y` 0 and 1, anchored to the edges, `h` from 0.38 to 0.13. Close them just before a drop.
- **Split screen on the beat:** three video layers starting at `beat 9`, `beat 10`, `beat 11`, each sliding in from its own side over an `adjust` scrim.
- **Words in the silence:** if the music goes quiet before the drop, one word a beat there is louder than any effect.
- **Loop:** end on the picture the edit opens with.
