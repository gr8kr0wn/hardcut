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
| `overlay`: light and weather, made in code | `light-leak`, `dust`, `sparks`, `flare`, `rain`, `snow`, `bokeh`, `fog`. `amount` (up to 3), `color`, `speed`, `seed`, `from` ([x, y] where sparks start) |
| `adjust`: changes everything under it | `exposure` in stops, `contrast`, `saturation`, `temperature` and `tint` (-1 to 1), `vignette`, `blur`, `look`, `colors` |

## Settings every layer has

- **Time:** `start`, and `end` or `dur`. Seconds, `"0:03.5"`, `"clip 2"`, `"clip 2 end - 0.3"`, or `"beat 8"` (beats count from the start of
  the edit). Prefer clips and beats to numbers: they stay right when a cut moves.
- **Place:** `x`, `y` (0 to 1, where its middle sits), `scale`, `rotate`, `anchor` ([0, 0.5] holds the left edge still).
  `turn` and `tilt` rotate it in 3D, in degrees. `opacity`. `blur` (share of the frame's short side).
- **Colour:** the `adjust` settings work on any single layer too, and `look`. `src` layers also take `auto` and `match`.
- **`blend`:** normal, add, screen, lighten, multiply, darken, overlay, soft-light, hard-light, difference.
  Light on black (sparks, leaks, flares): `screen`. Paper, dust and shadows on white: `multiply`.
- **`mask`:** `{"shape": "rect" | "ellipse" | "wipe", "x", "y", "w", "h", "radius", "rotate", "feather", "invert"}`, measured on the layer
  itself, or on the frame with `"space": "frame"`. A wipe uses `progress` 0 to 1 and `angle`.
- **`matte`:** another layer whose shape this one is seen through. Footage inside text: `{"src": "fire.mp4", "matte": {"text": "RUN", "size": 0.5}}`.
- `shadow` (`true`, or `x`, `y`, `blur`, `color`), `glow` 0 to 3, `motion_blur: false` to switch it off.
- **`trail`**: `true`, or `{"copies": 5, "gap": 0.06, "fade": 0.7, "color": "#30c8ff"}`. The layer leaves copies of where it was, so it must move.
  Best on a title flying in, or on a `cutout` of someone running over their own shot.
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
- `"behind": {"depth": 0.4}`: everything nearer than that stands in front of the layer. 0 is the far wall, 1 the nearest thing. Or point at the thing
  that should be in front: `{"depth": [0.7, 0.5]}`. For cars, furniture, trees, streets: anything that is not a person. Edges are softer than a cutout's.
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
- **`hit`**: puts one moment of the shot on one exact frame: `{"at": 0.4, "on": 0.17, "dur": 0.6}`. `at` is the contact in source seconds from `in`, `on` is
  when it should land in the finished clip, `dur` is how long the clip lasts. It rushes to the contact, hangs, then lets go; `hang` (1 to 4) hangs longer.
  To hit a drum: cut about 4 frames before it and make `on` those 4 frames. It sets the speed itself, so leave out `speed` and speed moves.
- **`smooth: false`**: slow motion shows the source's own frames and draws none in between. Use it on anime and stepped 3D animation, which otherwise smears.
- `look` and the colour settings above, for one shot. They happen in this order: `depth`, moves, `camera`, `auto`, `match`, `colors`, settings, `look`.
- **`auto`**: `true` or a strength up to 1. Fixes black, white, colour cast and brightness. Night stays night. Use it on phone footage, not on film.
- **`match`**: `"clip 1"`, or a picture or video, or `{"to": "clip 1", "strength": 0.6}`. Gives this shot the light and colour of that one. Match every shot
  in a scene to the best one. It copies colour, not weather: a noon shot will not become dusk.
- **`colors`**: a list of rules. `{"pick": "red", "to": "#2060ff"}` repaints, `{"keep": "red"}` greys out the rest, `{"pick": "green", "saturation": 0.5, "hue": 10,
  "light": -0.2}` nudges. Colours are red, orange, yellow, green, cyan, blue, purple, pink, skin, a `#hex` from the shot, or a list. `range` (degrees of hue, about 24) widens it.
  Red, orange, yellow and pink leave skin alone; `"protect_skin": false` stops that. It picks by colour only, so everything of that colour changes. To change
  one thing, put the rule on an `adjust` layer with a mask, `follow` or `only`. White, grey and black cannot be picked.
- **`wheels`**: `{"shadows": {"color": "#0a5a78", "strength": 0.6}, "highlights": "#ffb060", "midtones": {"light": -0.1}}`. Colour and light for each range.
  Pure black and white never move. `strength` 0 to 1, `light` -1 to 1.
- **`curve`**: `[[0, 0], [0.25, 0.17], [0.7, 0.76], [1, 0.97]]` is a film-like contrast. Lift the first point for faded blacks. For one channel: `{"red": [...]}`.
- **`lut`**: a `.cube` file, or `{"src": "look.cube", "strength": 0.6}`. A LUT made for log footage will crush ordinary video: try 0.5 first.
- **`glow`**: `0.8`, or `{"amount": 0.8, "threshold": 0.55, "radius": 0.035, "color": "#ffc890"}`. Only highlights spill. `amount` takes keyframes, so it can hit on a beat.
  On text, shapes and pictures `glow` is a halo round the layer.
- **`displace`**: `0.01`, or `{"amount": 0.02, "size": 0.12, "speed": 3}`. Turbulence, like heat in the air. 0.003 to 0.01 is felt, 0.03 is seen. Works on text too.
  All five also go inside `adjust`, so a mask, `only` or `behind` can place them. Order: `displace`, colours, settings, `wheels` and `curve`, `lut`, `glow`, `look`.
- **`depth`**: a camera and a lens inside a flat picture, photo or video.
  `{"push": [[0, 0], [-0.01, 0.6]], "x": [[0, -0.5], [-0.01, 0.5]]}` flies in while sliding sideways. `push` 0 to 1; `x`, `y` -1 to 1.
  `{"focus": [[0, [0.7, 0.4]], [1.5, [0.7, 0.4]], [2.2, [0.3, 0.4], "ease"]], "aperture": 0.7}` pulls focus from one thing to another. `focus` is a place, or a
  distance from 0 far to 1 near. Start gently: past `x` 0.6 or `push` 0.7 the filled-in background and stretched edges begin to show.
  Hair, glass and thin wires suffer first. The depth model (99 MB) is fetched once. On two cores expect about 2 seconds a frame at 1080p.
- `src` can be another plan, to reuse a finished section.

## Things worth stealing

- **Eyelids:** two black `rect` layers, `y` 0 and 1, anchored to the edges, `h` from 0.38 to 0.13. Close them just before a drop.
- **Split screen on the beat:** three video layers starting at `beat 9`, `beat 10`, `beat 11`, each sliding in from its own side over an `adjust` scrim.
- **Words in the silence:** if the music goes quiet before the drop, one word a beat there is louder than any effect.
- **Living photo:** two beats of a still in black and white, then on the beat colour comes back and the camera starts to move through it.
- **Weather with depth:** the same rain twice, one `behind` the person with `amount` 1.6, one in front with 0.7 and another `seed`.
- **Paint on the beat:** three `adjust` layers a beat long, each with its own `colors`.
- **Loop:** end on the picture the edit opens with.
