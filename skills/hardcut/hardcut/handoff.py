"""Leave the edit in an editor's hands: ProRes for every move, .cube looks, sound stems and an XML timeline.

The timeline is Final Cut Pro 7 XML (xmeml 5), which Premiere Pro and DaVinci Resolve import.
"""
import os
import shutil
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from . import looks
from .edit import stem_file
from .media import SR, Writer, probe


def _uri(p):
    u = Path(os.path.abspath(p)).as_uri()
    return u.replace("file://", "file://localhost", 1)


def build(edit, folder, name="HARDCUT"):
    fps, f = edit.fps, float(edit.fps)
    ntsc = "TRUE" if fps.denominator == 1001 else "FALSE"
    base = int(round(f))
    rate = f"<rate><timebase>{base}</timebase><ntsc>{ntsc}</ntsc></rate>"
    for d in ("moves", "sound", "looks"):
        os.makedirs(os.path.join(folder, d), exist_ok=True)

    def prores(path, frames):
        w = Writer(path, edit.size, fps, "prores")
        for x in frames:
            w.write(x)
        w.close()
        return path, w.count

    files, ids = {}, [0]

    def file_xml(path, frames, video, channels):
        if path in files:
            return f'<file id="{files[path]}"/>'
        files[path] = f"file-{len(files) + 1}"
        w, h = edit.size
        v = (f"<video><samplecharacteristics>{rate}<width>{w}</width><height>{h}</height>"
             "<pixelaspectratio>square</pixelaspectratio></samplecharacteristics></video>") if video else ""
        a = (f"<audio><samplecharacteristics><depth>16</depth><samplerate>{SR}</samplerate></samplecharacteristics>"
             f"<channelcount>{channels}</channelcount></audio>") if channels else ""
        return (f'<file id="{files[path]}"><name>{escape(os.path.basename(path))}</name><pathurl>{escape(_uri(path))}'
                f"</pathurl>{rate}<duration>{frames}</duration><media>{v}{a}</media></file>")

    def item(path, frames, start, end, cin, video=True, channels=0, ch=None):
        ids[0] += 1
        src = "" if ch is None else f"<sourcetrack><mediatype>audio</mediatype><trackindex>{ch}</trackindex></sourcetrack>"
        return (f'<clipitem id="item-{ids[0]}"><name>{escape(os.path.basename(path))}</name><duration>{frames}</duration>'
                f"{rate}<start>{start}</start><end>{end}</end><in>{cin}</in><out>{cin + end - start}</out>"
                f"{file_xml(path, frames, video, channels)}{src}</clipitem>")

    v1, v2, rendered = [], [], []
    for i, c in enumerate(edit.clips):
        s = edit.starts[i]
        # under an overlap the two shots meet in the middle; the rendered move covers the seam
        lead = edit._window(i - 1)[0] // 2 if i and edit.cuts[i - 1] and edit.cuts[i - 1][0].mode == "overlap" else 0
        e = s + c.n
        if i < len(edit.cuts) and edit.cuts[i] and edit.cuts[i][0].mode == "overlap":
            n = edit._window(i)[0]
            e -= n - n // 2
        if c.plain:
            path, total, off = os.path.abspath(c.info["path"]), int(c.info["duration"] * f), int(round(c.start * f))
        else:
            path, total = prores(os.path.join(folder, "moves", f"clip{i + 1:02d}.mov"), c.frames())
            off = 0
            rendered.append(path)
        v1.append(item(path, total, s + lead, e, off + lead, True, 2 if c.plain and c.info["audio"] else 0))
    q = 0
    over, skipped = [], []
    for j, cut in enumerate(edit.cuts):
        if cut:
            t0, n, _ = edit.spans[q]
            q += 1
            path, total = prores(os.path.join(folder, "moves", f"cut{j + 1:02d}_{cut[0].id}.mov"), edit.cut_frames(j))
            rendered.append(path)
            v2.append(item(path, total, t0, t0 + n, 0))
    for ly in edit.layers:
        if ly.kind == "adjust":
            skipped.append(ly.name)
            continue
        os.makedirs(os.path.join(folder, "layers"), exist_ok=True)
        path = os.path.join(folder, "layers", f"{len(over) + 1:02d}_{ly.d.get('name', ly.kind)}.mov".replace("/", "-").replace(" ", "-"))
        w = Writer(path, edit.size, fps, "prores4444")
        source = edit.frames() if ly.keep else None
        for _ in range(ly.first if source else 0):
            next(source)
        for k in range(ly.n):
            full = np.zeros((edit.size[1], edit.size[0], 4), np.uint8)
            s = ly.sprite(k, next(source) if source else None)
            if s:
                x, y, p = s
                a = p[..., 3:]
                full[y:y + p.shape[0], x:x + p.shape[1]] = np.clip(
                    np.dstack([p[..., :3] / np.maximum(a, 1e-4), a]) * 255 + .5, 0, 255).astype(np.uint8)
            w.write(full)
        w.close()
        ly.close()
        rendered.append(path)
        mode = "" if ly.blend == "normal" else f"<compositemode>{ly.blend.replace('-', '')}</compositemode>"
        over.append(item(path, ly.n, ly.first, ly.first + ly.n, 0).replace("</clipitem>", f"{mode}</clipitem>"))
    tracks = []
    for label, a in zip(("clips", "sfx", "music"), edit.stems()):
        if abs(a).max() > 1e-4:
            path = stem_file(os.path.join(folder, "sound", f"{label}.wav"), a)
            tracks += [item(path, edit.total, 0, edit.total, 0, False, 2, ch) for ch in (1, 2)]
    if edit.look:
        cube = looks.bake(edit.look[0].id, os.path.join(folder, "looks", f"HARDCUT_{edit.look[0].id}.cube"))
    else:
        shutil.rmtree(os.path.join(folder, "looks"))
        cube = None
    w, h = edit.size
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="5"><sequence id="hardcut">'
           f"<name>{escape(name)}</name><duration>{edit.total}</duration>{rate}<timecode>{rate}<string>00:00:00:00</string>"
           "<frame>0</frame><displayformat>NDF</displayformat></timecode><media><video><format><samplecharacteristics>"
           f"{rate}<width>{w}</width><height>{h}</height><pixelaspectratio>square</pixelaspectratio>"
           f"</samplecharacteristics></format><track>{''.join(v1)}</track><track>{''.join(v2)}</track>{''.join(f'<track>{t}</track>' for t in over)}</video><audio>"
           f"<format><samplecharacteristics><depth>16</depth><samplerate>{SR}</samplerate></samplecharacteristics></format>"
           f"{''.join(f'<track>{t}</track>' for t in tracks)}</audio></media></sequence></xmeml>\n")
    path = os.path.join(folder, "timeline.xml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return {"timeline": path, "moves": rendered, "look": cube, "not_carried_over": skipped,
            "check": [probe(r)["codec"] for r in rendered].count("prores") == len(rendered)}
