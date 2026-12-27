`launch.json` puts words behind people and a robot, greys out the world around a man, tracks his face and clones him.

`depth.json` flies through two still frames, repaints a robot on the beat, and turns rain into snow. `one.jpg` and `two.jpg` are the frames of
Charge at 50.0 and 71.6 seconds: `ffmpeg -ss 50 -i footage/charge.mp4 -frames:v 1 one.jpg`.

`teaser.json` shows layers, keyframes, beat-synced words, a split screen and footage inside text.

`reel.json` is the plan behind the showreel. The films are not included: get Charge and Sprite Fright from
[Blender Studio](https://studio.blender.org/) as `footage/charge.mp4` and `footage/sprite.mp4`. The in and out points match
Charge edit v050 and Sprite Fright edit v134. Use any 128 BPM track as `beat.wav`.

`tiktok.json` is a vertical 60 fps velocity edit, cut to "YALA (Slowed)" by QMIIR, DJ Zarek and Irokz. The song belongs to its owners
and is not included. Put your own copy next to the plan as `song.mp3`, or use another track and change `music.in` and each `beat`.
