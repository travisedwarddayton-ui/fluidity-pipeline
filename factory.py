#!/usr/bin/env python3
"""Factory: photo -> cast -> template beats -> chained clip-graph runs -> short.

    python factory.py --image X.HEIC --template spirit_to_cloud --aspect landscape
    python factory.py --image X.HEIC                    # auto-pick by casting tags
    python factory.py --dir ~/Photos/spatial --limit 50 # batch mode

Each beat runs the SAME closed-loop clip graph (VLM prompt -> ComfyUI Wan 2.2 ->
VLM QC -> bounded retry). Continuity: beat N+1 conditions on beat N's approved
last frame ("prev"). Staged worlds come from FLUX keyframes (diffusers nf4,
serial with ComfyUI on the same card). Idempotent: finished beats are skipped
on re-run, so a factory sweep can be stopped and resumed at any time.
"""
import argparse
import base64
import glob
import json
import os
import pathlib
import subprocess
import sys

from config import BUCKETS, settings
from graph import app
from nodes.casting import cast_photo, fill, pick_template
from nodes.ingest import ingest_node

ROOT = pathlib.Path(__file__).parent
LIB = json.loads((ROOT / "templates" / "library.json").read_text())
XF = 0.5


def log(m):
    print(f"[factory] {m}", flush=True)


def last_frame(video: str, out_png: str) -> str:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.15",
                    "-i", video, "-frames:v", "1", "-update", "1", out_png], check=True)
    return out_png


def gen_keyframe(kf_id: str, slots: dict, photo_png: str, out_png: str, aspect: str) -> str:
    """FLUX nf4 keyframe via the proven broll-poc recipe (own process; GPU serial
    with ComfyUI, which frees VRAM between jobs)."""
    if os.path.exists(out_png):
        return out_png
    kf = LIB["keyframes"][kf_id]
    w, h = BUCKETS[aspect]
    spec = {"prompt": fill(kf["prompt"], slots), "width": w, "height": h,
            "out": out_png, "base": photo_png if kf.get("base") == "photo" else "",
            "strength": kf.get("strength", 0.7)}
    r = subprocess.run(
        ["/mnt/projects/dev/broll-poc/.venv/bin/python", str(ROOT / "keyframe_gen.py")],
        input=json.dumps(spec), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"keyframe {kf_id} failed: {r.stderr[-800:]}")
    return out_png


def run_photo(image_path: str, aspect: str, template_id: str = "") -> str:
    stem = pathlib.Path(image_path).stem
    fdir = ROOT / "factory_runs" / stem
    fdir.mkdir(parents=True, exist_ok=True)

    # ingest once for casting (the clip graph re-ingests per beat)
    prep = ingest_node({"image_path": image_path, "aspect": aspect})["prepped_image"]

    cast_p = fdir / "casting.json"
    if cast_p.exists():
        casting = json.loads(cast_p.read_text())
    else:
        casting = cast_photo(image_path, prep)
        cast_p.write_text(json.dumps(casting, indent=1))
    slots = casting["slots"]
    tpl = pick_template(LIB, casting["tags"], template_id)
    log(f"{stem}: cast as {slots.get('subject_short')!r} tags={casting['tags']} -> template {tpl['id']}")

    clips = []
    cond_image = image_path
    for beat in tpl["beats"]:
        final = fdir / f"{beat['id']}.mp4"
        clips.append(str(final))
        if final.exists():
            log(f"{stem}/{beat['id']}: exists, skip")
            cond_image = str(last_frame(str(final), str(fdir / f"{beat['id']}_last.png")))
            continue

        src = beat["conditioning"]
        if src == "photo":
            beat_input = image_path
        elif src == "prev":
            beat_input = cond_image
        elif src.startswith("keyframe:"):
            beat_input = gen_keyframe(src.split(":", 1)[1], slots, prep,
                                      str(fdir / f"kf_{beat['id']}.png"), aspect)
        else:
            raise ValueError(f"unknown conditioning {src!r}")

        state = app.invoke({
            "image_path": beat_input,
            "aspect": aspect,
            "style_hint": fill(beat.get("style", ""), slots),
            "action_hint": fill(beat.get("action", ""), slots) if beat["mode"] == "action" else "",
            "overrides": {},
        })
        video = state.get("video_final")
        if not video:
            raise RuntimeError(f"{stem}/{beat['id']}: clip graph returned no video")
        os.replace(video, final)
        log(f"{stem}/{beat['id']}: {'QC-passed' if state.get('qc_passed') else 'BEST-EFFORT'} "
            f"after attempt {state.get('attempt', 1)} -> {final}")
        cond_image = str(last_frame(str(final), str(fdir / f"{beat['id']}_last.png")))

    # assemble the short: xfade chain
    short = fdir / f"{stem}_{tpl['id']}.mp4"
    if len(clips) == 1:
        subprocess.run(["cp", clips[0], str(short)], check=True)
    else:
        durs = [float(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                      "format=duration", "-of", "csv=p=0", c],
                                     capture_output=True, text=True).stdout.strip())
                for c in clips]
        ins = sum([["-i", c] for c in clips], [])
        fc, prev, t = [], "[0:v]", 0.0
        for i in range(1, len(clips)):
            t += durs[i - 1] - XF
            fc.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={t:.3f}[v{i}]")
            prev = f"[v{i}]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *ins,
                        "-filter_complex", ";".join(fc), "-map", prev,
                        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                        str(short)], check=True)
    log(f"{stem}: SHORT DONE -> {short}")
    return str(short)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="single photo")
    ap.add_argument("--dir", help="batch: process every image in a directory")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--template", default="", help="force a template id")
    ap.add_argument("--aspect", default="landscape", choices=list(BUCKETS))
    args = ap.parse_args()

    if not args.image and not args.dir:
        sys.exit("need --image or --dir")
    images = [args.image] if args.image else sorted(
        p for ext in ("HEIC", "heic", "jpg", "jpeg", "png")
        for p in glob.glob(os.path.join(args.dir, f"*.{ext}")))
    if args.limit:
        images = images[: args.limit]
    log(f"{len(images)} photo(s) queued")
    done, failed = 0, 0
    for img in images:
        try:
            run_photo(img, args.aspect, args.template)
            done += 1
        except Exception as e:
            failed += 1
            log(f"{img}: FAILED — {e}")
    log(f"batch complete: {done} ok, {failed} failed")


if __name__ == "__main__":
    main()
