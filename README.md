<h1 align="center">HARDCUT</h1>
<p align="center"><b>34 pro video editing moves your AI agent can call by name.</b><br>Real footage in. Finished edit, or a Premiere / Resolve timeline, out. Runs on your machine.</p>

<p align="center"><a href="docs/media/reel.mp4"><img src="docs/media/hero.webp" alt="Reel cut with HARDCUT: a robot, a whip pan, a glitch cut and a film burn" width="100%"></a></p>

<p align="center"><a href="docs/media/reel.mp4">Watch the reel with sound</a> (contains flashing images). It is one <a href="examples/reel.json">JSON file</a>, cut to the beat automatically.</p>

Agents can already trim, caption and export. What they make still looks like nobody edited it. HARDCUT gives them the moves an editor
would reach for, and the judgement about when not to.

```
You:    Cut these five clips to track.mp3. Slow motion when he lands. Give me the Premiere timeline too.
Agent:  Previewed it. Hero ramp at 0:06 on the landing, whip pans at 0:03 and 0:09, plain cuts elsewhere,
        all on the beat at 128 BPM. edit.mp4 and handoff/timeline.xml are ready.
```

## Install

```bash
npx skills add gr8kr0wn/hardcut                    # Claude Code, Codex, Cursor and others
pip install numpy opencv-python-headless
```

As a Claude Code plugin: `/plugin marketplace add gr8kr0wn/hardcut`, then `/plugin install hardcut@hardcut`.
As a command line tool: `pip install git+https://github.com/gr8kr0wn/hardcut`.

Needs FFmpeg 5+ and Python 3.10+. No GPU, no API key, no upload.

## The moves

<!-- recipes -->
### Cuts

<table>
<tr><td width="33%" valign="top"><img src="docs/media/whip-pan.webp" alt="whip-pan" width="100%"><br><b>whip-pan</b><br>Both shots are thrown sideways and meet inside the blur.</td><td width="33%" valign="top"><img src="docs/media/crash-zoom.webp" alt="crash-zoom" width="100%"><br><b>crash-zoom</b><br>Dive into the first shot and land in the second.</td><td width="33%" valign="top"><img src="docs/media/barrel-roll.webp" alt="barrel-roll" width="100%"><br><b>barrel-roll</b><br>The camera rolls out of one shot and into the next.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/glitch-cut.webp" alt="glitch-cut" width="100%"><br><b>glitch-cut</b><br>The signal breaks, both shots fight for the screen, the new one wins.</td><td width="33%" valign="top"><img src="docs/media/film-burn.webp" alt="film-burn" width="100%"><br><b>film-burn</b><br>The film catches fire in the gate and burns through to the next shot.</td><td width="33%" valign="top"><img src="docs/media/flash-frame.webp" alt="flash-frame" width="100%"><br><b>flash-frame</b><br>Exposure blows out for a blink and the new shot burns in.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/luma-melt.webp" alt="luma-melt" width="100%"><br><b>luma-melt</b><br>The next shot grows out of the brightest parts of this one.</td><td width="33%" valign="top"><img src="docs/media/slice-push.webp" alt="slice-push" width="100%"><br><b>slice-push</b><br>The frame splits into strips that slam past each other.</td><td width="33%" valign="top"><img src="docs/media/lens-warp.webp" alt="lens-warp" width="100%"><br><b>lens-warp</b><br>The glass bends, the picture bulges through it and snaps flat.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/gate-slip.webp" alt="gate-slip" width="100%"><br><b>gate-slip</b><br>The projector loses its loop: frames roll, a frame line flashes past, then it locks.</td><td width="33%" valign="top"><img src="docs/media/strobe-cut.webp" alt="strobe-cut" width="100%"><br><b>strobe-cut</b><br>The two shots flicker against each other, faster and faster, until one stays.</td><td width="33%" valign="top"><img src="docs/media/shockwave.webp" alt="shockwave" width="100%"><br><b>shockwave</b><br>A pressure ring bursts from the centre and the new shot is behind it.</td></tr>
</table>

### Speed

<table>
<tr><td width="33%" valign="top"><img src="docs/media/hero-ramp.webp" alt="hero-ramp" width="100%"><br><b>hero-ramp</b><br>Rush in, hang in slow motion on the moment, snap back to speed.</td><td width="33%" valign="top"><img src="docs/media/velocity.webp" alt="velocity" width="100%"><br><b>velocity</b><br>Speed pumps with the music: a burst on every beat, then a glide into slow motion.</td><td width="33%" valign="top"><img src="docs/media/freeze-hit.webp" alt="freeze-hit" width="100%"><br><b>freeze-hit</b><br>Time stops on the frame, the picture punches in, then life goes on.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/beat-stutter.webp" alt="beat-stutter" width="100%"><br><b>beat-stutter</b><br>The same instant fires again and again, tighter each time.</td><td width="33%" valign="top"><img src="docs/media/tape-rewind.webp" alt="tape-rewind" width="100%"><br><b>tape-rewind</b><br>Hit rewind: the shot spools backwards through a dirty tape deck.</td><td width="33%" valign="top"><img src="docs/media/step-print.webp" alt="step-print" width="100%"><br><b>step-print</b><br>Smeared, staggered slow motion: few frames, long shutter.</td></tr>
</table>

### Camera

<table>
<tr><td width="33%" valign="top"><img src="docs/media/punch-in.webp" alt="punch-in" width="100%"><br><b>punch-in</b><br>A straight cut to a tighter frame of the same shot.</td><td width="33%" valign="top"><img src="docs/media/snap-zoom.webp" alt="snap-zoom" width="100%"><br><b>snap-zoom</b><br>A fast zoom that overshoots, settles and holds.</td><td width="33%" valign="top"><img src="docs/media/impact-shake.webp" alt="impact-shake" width="100%"><br><b>impact-shake</b><br>The camera takes the hit: a hard kick that dies away.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/handheld.webp" alt="handheld" width="100%"><br><b>handheld</b><br>Breathing, human camera drift on a locked-off shot.</td><td width="33%" valign="top"><img src="docs/media/slow-push.webp" alt="slow-push" width="100%"><br><b>slow-push</b><br>A creeping push that lasts the whole shot.</td><td width="33%" valign="top"><img src="docs/media/dutch-tilt.webp" alt="dutch-tilt" width="100%"><br><b>dutch-tilt</b><br>The horizon tips over and stays wrong.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/beat-pulse.webp" alt="beat-pulse" width="100%"><br><b>beat-pulse</b><br>The frame bumps on every beat.</td><td width="33%" valign="top"><img src="docs/media/echo-trail.webp" alt="echo-trail" width="100%"><br><b>echo-trail</b><br>Moving things leave a fading trail of themselves.</td></tr>
</table>

### Looks

<table>
<tr><td width="33%" valign="top"><img src="docs/media/teal-orange.webp" alt="teal-orange" width="100%"><br><b>teal-orange</b><br>Skin stays warm, everything behind it goes teal.</td><td width="33%" valign="top"><img src="docs/media/bleach-bypass.webp" alt="bleach-bypass" width="100%"><br><b>bleach-bypass</b><br>Silver left in the print: hard contrast, thin colour.</td><td width="33%" valign="top"><img src="docs/media/print-film.webp" alt="print-film" width="100%"><br><b>print-film</b><br>A cinema print: soft shoulder, dense colour, warm lights, cool blacks.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/noir.webp" alt="noir" width="100%"><br><b>noir</b><br>Black and white through a red filter.</td><td width="33%" valign="top"><img src="docs/media/day-for-night.webp" alt="day-for-night" width="100%"><br><b>day-for-night</b><br>Daylight turned to moonlight.</td><td width="33%" valign="top"><img src="docs/media/super-8.webp" alt="super-8" width="100%"><br><b>super-8</b><br>Home movie: milky blacks, rosy mids, yellow lights.</td></tr>
<tr><td width="33%" valign="top"><img src="docs/media/neon-night.webp" alt="neon-night" width="100%"><br><b>neon-night</b><br>Magenta and cyan push against crushed blacks.</td><td width="33%" valign="top"><img src="docs/media/golden-hour.webp" alt="golden-hour" width="100%"><br><b>golden-hour</b><br>Late sun, whatever time you shot it.</td></tr>
</table>
<!-- /recipes -->

Every setting is in [recipes.md](skills/hardcut/references/recipes.md).

## What makes it different

- **Motion blur is simulated, not faked.** Whips, rolls and zooms are averaged along the camera's path while a virtual shutter is open.
- **Slow motion invents the missing frames** with optical flow, and falls back to a blend where it cannot trust the motion.
- **Your soundtrack stays yours.** Nothing is added to it. If you want effects, `--sfx` turns on nine synthesised ones that peak on the cut.
- **It cuts to music.** Beat detection trims shots so cuts land on the grid. Shots only get shorter, never stretched.
- **Editors keep control.** `--handoff` writes ProRes moves, sound stems, a `.cube` and an XML timeline.
- **It knows when to stop.** Each recipe says what to avoid it with, and the skill tells the agent to leave most cuts plain.

## A TikTok edit, start to finish

<p align="center"><img src="docs/media/tiktok.webp" alt="Vertical velocity edit of a robot fight, silent preview" width="270"></p>

Speed bursts on every kick, crops that follow the subject, real 60 fps slow motion. The whole edit is
[one plan](examples/tiktok.json). The preview is silent because the song is not ours to share: [bring your own](examples/README.md).
It contains flashing images.

## Use it yourself

```bash
hardcut cut whip-pan a.mp4 b.mp4 -o out.mp4
hardcut fx hero-ramp jump.mp4 --at 2.4 -o out.mp4 --set slow=0.2
hardcut grade print-film clip.mp4 -o out.mp4
hardcut edit plan.json -o out.mp4 --handoff handoff/
hardcut luts looks/          # eight .cube files for any editor
```

```json
{
  "music": "track.mp3", "snap": 2, "look": "teal-orange",
  "clips": [
    {"src": "run.mp4",  "in": 3, "out": 5.5},
    {"src": "jump.mp4", "in": 12, "out": 16, "fx": [{"id": "hero-ramp", "at": 1.8}]},
    {"src": "land.mp4", "fx": [{"id": "impact-shake", "at": 0.6}]}
  ],
  "cuts": ["whip-pan", null]
}
```

## Works with ffmpeg-skill

HARDCUT does the signature moves. [kajisho5/ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) does the rest: silence removal,
captions, HDR conversion, loudness, platform exports. Install both and `--deliver youtube` finishes the job through it.
It is a separate project with its own MIT licence, and none of its code is copied here.

## Honest limits

- It works at one shot's level. Story, pacing and taste still need you or a good brief.
- It renders on the CPU. The 21-second 1080p reel, with its editor package, took just under four minutes on two cores.
- Optical-flow slow motion can smear where things cross in front of each other. Below 0.2x, look before you ship.
- HDR and log footage must be converted to Rec.709 first. HDR is refused with a message; log cannot be detected.
- The timeline is checked with OpenTimelineIO. If your version of Premiere or Resolve disagrees, please open an issue.

## Add a recipe

A recipe is one function and a few honest words. This is all of `punch-in`:

```python
@recipe("punch-in", "camera", "A straight cut to a tighter frame of the same shot.",
        "Talking heads: land a key line, or hide a jump cut.", "Source smaller than the output, which goes soft.",
        zoom=P(1.18, 1.02, 2, "tightness"), hold=P(0, 0, 600, "seconds before cutting back, 0 stays in"), x=X, y=Y)
def punch_in(t, dt, img, p, ctx):
    if t < -1e-6 or (p["hold"] and t >= p["hold"]):
        return img
    q = Pose(p["zoom"])
    return shoot(img, q, q, (p["x"], p["y"]))
```

Tests pick it up by themselves: `pip install . pytest && pytest`. Then run `python scripts/build_docs.py`.

## Credits

MIT licensed. Demo footage, cropped and edited: [Charge](https://studio.blender.org/projects/charge/) and
[Sprite Fright](https://studio.blender.org/projects/sprite-fright/), Blender Foundation,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Blender Foundation is not involved with this project.
The reel's music is synthesised in code.
