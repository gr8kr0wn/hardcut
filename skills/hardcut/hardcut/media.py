"""Decode, encode and probe through the ffmpeg binary. Frames are uint8 RGB."""
import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction

import numpy as np

SR = 48000


class HardcutError(Exception):
    """A problem the user can fix. The message says how."""


def need(tool):
    if not shutil.which(tool):
        raise HardcutError(f"{tool} is not installed or not on PATH. Install FFmpeg 5 or newer.")
    return tool


def probe(path):
    if not os.path.isfile(path):
        raise HardcutError(f"No such file: {path}")
    r = subprocess.run([need("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                       capture_output=True, text=True)
    if r.returncode:
        raise HardcutError(f"Cannot read {path}: {r.stderr.strip()[-300:]}")
    d = json.loads(r.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    out = {"path": path, "duration": float(d["format"].get("duration", 0)), "audio": bool(a), "video": bool(v)}
    if v:
        w, h, rot = int(v["width"]), int(v["height"]), 0
        for sd in v.get("side_data_list", []):
            rot = int(sd.get("rotation", rot) or 0)
        if abs(rot) % 180 == 90:
            w, h = h, w
        fps = Fraction(v.get("avg_frame_rate") or "0/1") if v.get("avg_frame_rate") != "0/0" else Fraction(0)
        if not fps:
            fps = Fraction(v["r_frame_rate"])
        dur = float(v.get("duration") or out["duration"])
        pix = v.get("pix_fmt", "")
        tagged = str(v.get("tags", {}).get("alpha_mode", v.get("tags", {}).get("ALPHA_MODE", ""))) == "1"     # WebM
        out.update(width=w, height=h, fps=fps, duration=dur, rotated=bool(rot), codec=v.get("codec_name"),
                   alpha=tagged or pix.startswith(("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya8", "ya16", "pal8")),
                   vpx=tagged and v.get("codec_name"),
                   transfer=v.get("color_transfer", "unknown"),
                   matrix={"smpte170m": "bt601", "bt470bg": "bt601", "bt709": "bt709"}.get(
                       v.get("color_space"), "bt709" if h >= 720 or w >= 1280 else "bt601"))
        if out["transfer"] in ("smpte2084", "arib-std-b67"):
            raise HardcutError(f"{path} is HDR. Convert it first: ffmpeg-skill `color.py IN --to-sdr`.")
    return out


def standard_fps(fps):
    """Snap a measured average (VFR phones report 29.87) to the nearest real rate."""
    rates = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
             Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60)]
    best = min(rates, key=lambda r: abs(r - fps))
    return best if abs(best - fps) < Fraction(1, 2) else fps.limit_denominator(1001)


def follow(points):
    """[[second, place], ...] -> an ffmpeg expression that glides between the points. place runs 0..1."""
    points = sorted(points)
    e = f"{points[-1][1]:.4f}"
    for (t0, a), (t1, b) in reversed(list(zip(points, points[1:]))):
        u = f"((t-{t0:.4f})/{max(1e-3, t1 - t0):.4f})"
        e = f"if(lt(t,{t1:.4f}),{a:.4f}+{b - a:.4f}*{u}*{u}*(3-2*{u}),{e})"
    return f"if(lt(t,{points[0][0]:.4f}),{points[0][1]:.4f},{e})"


def read_frames(info, start, count, size, fps, focus=None, skip=0.0):
    """Yield exactly `count` frames from `start` seconds, filled and cropped to `size`.

    focus: what the crop keeps, as [[second, across], ...]; `skip` is how far into that track we begin.
    """
    w, h = size
    x = follow([[t - skip, f] for t, f in focus]) if focus else "0.5"
    vf = (f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd"
          f":in_color_matrix={info['matrix']},crop={w}:{h}:x='clip(iw*({x})-ow/2,0,iw-ow)',format=rgb24")
    still = ["-loop", "1", "-framerate", str(fps)] if info.get("still") else ["-ss", f"{start:.6f}"]
    p = subprocess.Popen([need("ffmpeg"), "-v", "error", *still, "-i", info["path"], "-an", "-vf", vf,
                          "-frames:v", str(count), "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    n, last = w * h * 3, None
    try:
        for _ in range(count):
            buf = p.stdout.read(n)
            if len(buf) == n:
                last = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            elif last is None:
                raise HardcutError(f"No frames in {info['path']} at {start:.2f}s. It is {info['duration']:.2f}s long.")
            yield last          # a container can run a frame short of its stated length
    finally:
        p.kill()                # first, or ffmpeg complains about the closed pipe
        p.stdout.close()
        p.wait()


def read_layer(info, start, count, size, fps, speed=1.0, crop=False, focus=.5):
    """Yield up to `count` straight-alpha RGBA frames of exactly `size` pixels, repeating the last one if the file ends."""
    w, h = size
    fit = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd:in_color_matrix={info['matrix']}," \
          f"crop={w}:{h}:x=(iw-ow)*{focus}" if crop else f"scale={w}:{h}:flags=lanczos+accurate_rnd:in_color_matrix={info['matrix']}"
    dec = ["-c:v", {"vp8": "libvpx", "vp9": "libvpx-vp9"}[info["vpx"]]] if info["vpx"] in ("vp8", "vp9") else []
    p = subprocess.Popen([need("ffmpeg"), "-v", "error", *dec, "-ss", f"{max(0, start):.6f}", "-i", info["path"], "-an", "-vf",
                          f"setpts=(PTS-STARTPTS)/{speed},fps={fps},{fit},format=rgba", "-frames:v", str(count), "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    last = None
    try:
        for _ in range(count):
            buf = p.stdout.read(w * h * 4)
            if len(buf) == w * h * 4:
                last = np.frombuffer(buf, np.uint8).reshape(h, w, 4)
            elif last is None:
                raise HardcutError(f"No frames in {info['path']} at {start:.2f}s. It is {info['duration']:.2f}s long.")
            yield last
    finally:
        p.kill()                # first, or ffmpeg complains about the closed pipe
        p.stdout.close()
        p.wait()


def read_audio(info, start, dur):
    n = int(round(dur * SR))
    out = np.zeros((n, 2), np.float32)
    if not info["audio"] or n == 0:
        return out
    r = subprocess.run([need("ffmpeg"), "-v", "error", "-ss", f"{start:.6f}", "-i", info["path"], "-vn", "-t",
                        f"{dur:.6f}", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    a = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)[:n]
    out[:len(a)] = a
    return out


def write_wav(path, audio):
    subprocess.run([need("ffmpeg"), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                    "-c:a", "pcm_s24le", path], input=np.asarray(audio, np.float32).tobytes(), check=True)


class Writer:
    """Pipe RGB frames to a file. codec: h264 | prores | prores4444, which takes straight RGBA."""

    def __init__(self, path, size, fps, codec="h264", lut=None, strength=1.0, crf=17, fast=False):
        w, h = size
        self.path, self.count = path, 0
        chain = []
        if lut:
            esc = lut.replace("\\", "/").replace(":", "\\:").replace("'", r"\'")
            if strength >= 0.999:
                chain.append(f"format=gbrpf32le,lut3d=file='{esc}':interp=tetrahedral")
            else:
                chain.append(f"format=gbrpf32le,split[x][y];[y]lut3d=file='{esc}':interp=tetrahedral[z];"
                             f"[x][z]blend=all_mode=normal:all_opacity={1 - strength:.3f}")
        pix = {"h264": "yuv420p", "prores": "yuv422p10le", "prores4444": "yuva444p10le"}[codec]
        chain.append(f"scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format={pix}")
        enc = (["-c:v", "libx264", "-crf", str(crf), "-preset", "ultrafast" if fast else "medium",
                "-movflags", "+faststart"] if codec == "h264" else
               ["-c:v", "prores_ks", "-profile:v", "4" if codec == "prores4444" else "3", "-vendor", "apl0"])
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(
            [need("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba" if codec == "prores4444" else "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
             "-i", "-", "-filter_complex", ",".join(chain), *enc, "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-color_range", "tv", path], stdin=subprocess.PIPE, stderr=self.err)

    def write(self, frame):
        try:
            self.p.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            self.close()
        self.count += 1

    def close(self):
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        code = self.p.wait()
        if code:
            self.err.seek(0)
            raise HardcutError("ffmpeg failed: " + self.err.read().decode(errors="replace").strip()[-500:])


def mux(video, audio, out):
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "a.wav")
        write_wav(wav, audio)
        codec = ["-c:a", "pcm_s24le"] if out.lower().endswith(".mov") else ["-c:a", "aac", "-b:a", "256k"]
        r = subprocess.run([need("ffmpeg"), "-v", "error", "-y", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
                            "-c:v", "copy", *codec, "-movflags", "+faststart", out], capture_output=True, text=True)
        if r.returncode:
            raise HardcutError("Could not write " + out + ": " + r.stderr.strip()[-300:])
