#!/usr/bin/env python3
"""v3 template executor — runs a cinematic beat-sheet template (schema v3) against one photo.

    python pilgrimage.py --image X.HEIC --template templates/ingest_pilgrimage.v3.json

Honors per-beat: motion/collapse prompt rungs, judge contracts (fidelity question,
must_show / must_not_show, identity checks with cross-beat reference frames),
sampler classes + attempt-2 jitter, duration_frames, chain-vs-restage conditioning,
FLUX keyframes with the subject_anchor, and the template's own transition grammar
(hard_cut, cut_on_action, xfade, light_bloom, hold_and_fade) for full/short/teaser cuts.
Idempotent per beat. Provenance (prompts, seeds, verdicts) saved beside every clip.

Hardware note: Wan 2.2 latent width must be a multiple of 32 — the template's 720x1280
renders at 704x1280 (ingest preps 720x1280; the latent node letterfits).
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

from graph import app
from nodes.casting import cast_photo, fill
from nodes.ingest import ingest_node

ROOT = pathlib.Path(__file__).parent


def log(m):
    print(f"[pilgrimage] {m}", flush=True)


def dur_s(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip())


def last_frame(video, out_png):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.15", "-i", str(video),
                    "-frames:v", "1", "-update", "1", str(out_png)], check=True)
    return str(out_png)


def locate_face(prep, cache_dir):
    """VLM: coarse face location -> crop bias. Cached."""
    import base64, json as _json
    from openai import OpenAI
    from config import settings
    cache = cache_dir / "face_pos.json"
    if cache.exists():
        return _json.loads(cache.read_text())
    client = OpenAI(base_url=settings.vlm_base_url, api_key=settings.vlm_api_key)
    b = base64.b64encode(open(prep, "rb").read()).decode()
    r = client.chat.completions.create(
        model=settings.vlm_model, temperature=0.1, max_tokens=60,
        messages=[{"role": "system",
                   "content": 'Reply STRICT JSON only: {"h": "left|center|right", "v": "top|middle|bottom"} — the position of the main subject\'s FACE in the image.'},
                  {"role": "user", "content": [
                      {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}},
                      {"type": "text", "text": "Where is the face?"}]}])
    import re as _re
    txt = _re.sub(r"^```(?:json)?|```$", "", r.choices[0].message.content.strip(), flags=_re.MULTILINE).strip()
    pos = _json.loads(txt)
    cache.write_text(_json.dumps(pos))
    return pos


def subject_crop(image_path, pos, tw, th, out_png):
    """Crop the ORIGINAL photo to the target aspect with the window biased onto the face."""
    from PIL import Image, ImageOps
    if out_png.exists():
        return str(out_png)
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    w, h = img.size
    target = tw / th
    # center the window ON the face's third, don't slam to the frame edge
    bias_h = {"left": 0.17, "center": 0.5, "right": 0.83}.get(pos.get("h", "center"), 0.5)
    bias_v = {"top": 0.15, "middle": 0.45, "bottom": 0.85}.get(pos.get("v", "middle"), 0.45)
    if w / h > target:                      # trim width toward the face
        new_w = int(h * target)
        left = int((w - new_w) * bias_h)
        img = img.crop((left, 0, left + new_w, h))
    else:                                   # trim height toward the face
        new_h = int(w / target)
        top = int((h - new_h) * bias_v)
        img = img.crop((0, top, w, top + new_h))
    img = img.resize((tw, th), Image.LANCZOS)
    img.save(out_png)
    return str(out_png)


def cast_anchor(image_path, prep, guidance, cache_dir):
    """subject_anchor: the verbatim character descriptor reused in every keyframe."""
    import base64
    from openai import OpenAI
    from config import settings
    cache = cache_dir / "anchor.txt"
    if cache.exists():
        return cache.read_text().strip()
    client = OpenAI(base_url=settings.vlm_base_url, api_key=settings.vlm_api_key)
    b = base64.b64encode(open(prep, "rb").read()).decode()
    r = client.chat.completions.create(
        model=settings.vlm_model, temperature=0.2, max_tokens=120,
        messages=[{"role": "system",
                   "content": "Reply with ONE descriptor string only, no quotes, no preamble. " + guidance},
                  {"role": "user", "content": [
                      {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}},
                      {"type": "text", "text": "Write the subject_anchor for the being in this image."}]}])
    anchor = r.choices[0].message.content.strip().strip('"')
    anchor = re.sub(r"\s+", " ", anchor)[:280]
    cache.write_text(anchor)
    return anchor


def jitter_overrides(cls_cfg, cls_steps):
    """attempt-2 jitter per spec: cfg +/-0.5 in [4,6], steps +/-4 in [25,36] (deterministic)."""
    cfg2 = min(6.0, cls_cfg + 0.5) if cls_cfg <= 5.0 else max(4.0, cls_cfg - 0.5)
    steps2 = min(36, cls_steps + 4) if cls_steps <= 32 else max(25, cls_steps - 4)
    return {"9.cfg": cfg2, "9.steps": steps2}


def ensure_free_gpu(min_free_gb=18):
    """Guarantee VRAM for FLUX: /free is a no-op in this ComfyUI build, so escalate to a
    process restart (15s boot; models reload per job under --disable-smart-memory anyway)."""
    import subprocess as sp, time as _t, httpx
    from config import settings
    def used_gb():
        r = sp.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True)
        return sum(int(x) for x in r.stdout.split() if x.strip().isdigit()) / 1024
    if used_gb() < 24 - min_free_gb:
        return
    try:
        httpx.post(f"{settings.comfyui_url}/free",
                   json={"unload_models": True, "free_memory": True}, timeout=30)
        _t.sleep(6)
    except Exception:
        pass
    if used_gb() < 24 - min_free_gb:
        return
    log("VRAM handoff: restarting ComfyUI to reclaim the card")
    sp.run("pkill -9 -f 'main.py --listen 127.0.0.1 --port 8188'", shell=True)
    _t.sleep(4)
    sp.Popen("cd /mnt/projects/dev/ComfyUI && nohup .venv/bin/python main.py --listen 127.0.0.1 "
             "--port 8188 --disable-smart-memory >> comfyui.log 2>&1 &", shell=True)
    for _ in range(30):
        try:
            if httpx.get(f"{settings.comfyui_url}/system_stats", timeout=3).status_code == 200:
                log("ComfyUI back up, VRAM clean")
                return
        except Exception:
            pass
        _t.sleep(3)
    raise RuntimeError("ComfyUI did not come back after restart")


def gen_keyframe(beat, slots, out_png, w, h, photo_cond=""):
    if out_png.exists():
        return str(out_png)
    ensure_free_gpu()
    kf = beat["keyframe"]
    prompt = fill(kf["prompt"], slots)
    # FLUX.1-dev has no negative channel; fold the exclusions in as text (honest approximation)
    if kf.get("negative"):
        prompt += ". Strictly avoid: " + kf["negative"]
    base = photo_cond if kf.get("base") == "photo" else ""
    spec = {"prompt": prompt, "width": w, "height": h, "out": str(out_png),
            "base": base, "strength": kf.get("strength", 0.7)}
    r = subprocess.run(["/mnt/projects/dev/broll-poc/.venv/bin/python", str(ROOT / "keyframe_gen.py")],
                       input=json.dumps(spec), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"keyframe for {beat['id']} failed: {r.stderr[-600:]}")
    return str(out_png)


TRANSITIONS = {"hard_cut": ("concat", 0), "cut_on_action": ("concat", 0), "none": ("concat", 0),
               "xfade": ("fade", None), "light_bloom": ("fadewhite", None), "hold_and_fade": ("concat", 0)}


def assemble(beat_files, beats_by_id, order, out_path):
    if out_path.exists():
        return out_path
    acc = None
    tmp = out_path.parent / "_asm"
    tmp.mkdir(exist_ok=True)
    # normalize mixed geometries (FLF 720w vs TI2V 704w) to one canvas before any concat/xfade
    normed = {}
    for bid in order:
        n = tmp / f"norm_{bid}.mp4"
        if not n.exists():
            subprocess.run(f"ffmpeg -y -loglevel error -i {beat_files[bid]} "
                           f"-vf \"scale=720:1280,fps=60\" -c:v libx264 -crf 17 "
                           f"-pix_fmt yuv420p {n}", shell=True, check=True)
        normed[bid] = n
    for i, bid in enumerate(order):
        clip = normed[bid]
        if acc is None:
            acc = tmp / "acc0.mp4"
            subprocess.run(["cp", str(clip), str(acc)], check=True)
            continue
        prev_beat = beats_by_id[order[i - 1]]
        t = prev_beat.get("transition_out", {})
        kind, d = TRANSITIONS.get(t.get("type", "hard_cut"), ("concat", 0))
        dur = t.get("duration_s", 0.4) if d is None else 0
        nxt = tmp / f"acc{i}.mp4"
        if kind == "concat":
            subprocess.run(f"ffmpeg -y -loglevel error -i {acc} -i {clip} -filter_complex "
                           f"\"[0:v][1:v]concat=n=2:v=1[v]\" -map \"[v]\" "
                           f"-c:v libx264 -crf 17 -pix_fmt yuv420p {nxt}", shell=True, check=True)
        else:
            off = dur_s(acc) - dur
            subprocess.run(f"ffmpeg -y -loglevel error -i {acc} -i {clip} -filter_complex "
                           f"\"[0:v][1:v]xfade=transition={kind}:duration={dur}:offset={off:.3f}[v]\" "
                           f"-map \"[v]\" -c:v libx264 -crf 17 -pix_fmt yuv420p {nxt}", shell=True, check=True)
        acc = nxt
    # closing hold_and_fade if the last beat asks for it
    t = beats_by_id[order[-1]].get("transition_out", {})
    if t.get("type") == "hold_and_fade":
        d = t.get("duration_s", 1.0)
        total = dur_s(acc)
        final = tmp / "final.mp4"
        subprocess.run(f"ffmpeg -y -loglevel error -i {acc} -vf \"fade=t=out:st={total-d:.2f}:d={d}\" "
                       f"-c:v libx264 -crf 17 -pix_fmt yuv420p {final}", shell=True, check=True)
        acc = final
    subprocess.run(["cp", str(acc), str(out_path)], check=True)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--only", default="", help="run a single beat id then stop (incremental review)")
    args = ap.parse_args()

    tpl = json.loads(pathlib.Path(args.template).read_text())
    stem = pathlib.Path(args.image).stem
    fdir = ROOT / "factory_runs" / f"{stem}_{tpl['template']}"
    fdir.mkdir(parents=True, exist_ok=True)

    aspect = tpl.get("aspect", "vertical")
    W_lat, H_lat = (704, 1280) if aspect == "vertical" else (1280, 704)

    prep = ingest_node({"image_path": args.image, "aspect": aspect})["prepped_image"]

    cast_p = fdir / "casting.json"
    if cast_p.exists():
        casting = json.loads(cast_p.read_text())
    else:
        casting = cast_photo(args.image, prep)
        cast_p.write_text(json.dumps(casting, indent=1))
    anchor = cast_anchor(args.image, prep,
                         tpl["slots"]["casting_guidance"]["subject_anchor"], fdir)
    slots = dict(tpl["slots"]["template_defaults"])
    slots.update(casting["slots"])
    slots["subject_anchor"] = anchor
    log(f"anchor: {anchor}")

    pos = locate_face(prep, fdir)
    tw, th = (720, 1280) if aspect == "vertical" else (1280, 720)
    photo_cond = subject_crop(args.image, pos, tw, th, fdir / "subject_crop.png")
    log(f"face at h={pos.get('h')} v={pos.get('v')} -> subject-aware crop {tw}x{th}")

    sampler = tpl["sampler_defaults"]
    beats_by_id = {b["id"]: b for b in tpl["beats"]}

    sheet = None
    if tpl.get("character_sheet"):
        sheet = gen_keyframe({"id": "character_sheet", "keyframe": tpl["character_sheet"]},
                             slots, fdir / "character_sheet.png",
                             720 if aspect == "vertical" else 1280,
                             1280 if aspect == "vertical" else 704, photo_cond=photo_cond)
        log(f"character sheet ready -> {sheet}")

    beat_files, prev_last = {}, None
    b1_ref = sheet  # the canonical design is the identity reference from the start

    for bid in tpl["assembly"]["order"]:
        b = beats_by_id[bid]
        final = fdir / f"{bid}.mp4"
        beat_files[bid] = final
        lastp = fdir / f"{bid}_last.png"
        if final.exists():
            log(f"{bid}: exists, skip")
            prev_last = last_frame(final, lastp)
            if bid == "b1_awaken":
                b1_ref = str(lastp)
            continue

        ctype = b["conditioning"]["type"]
        if ctype == "photo":
            cond = photo_cond
        elif ctype == "character_sheet":
            if not sheet:
                raise RuntimeError(f"{bid}: character_sheet conditioning but template has no sheet")
            cond = sheet
        elif ctype == "first_last":
            cond = str(fdir / b["conditioning"]["start"])
            end_img = str(fdir / b["conditioning"]["end"])
        elif ctype == "prev_last_frame":
            if not prev_last:
                raise RuntimeError(f"{bid}: prev_last_frame requested but no previous beat exists")
            cond = prev_last
        elif ctype == "flux_keyframe":
            cond = gen_keyframe(b, slots, fdir / f"kf_{bid}.png", 720 if aspect == "vertical" else 1280,
                                1280 if aspect == "vertical" else 704, photo_cond=photo_cond)
        else:
            raise ValueError(f"{bid}: unknown conditioning {ctype!r}")

        cls = sampler.get(b["motion_class"], {"steps": 30, "cfg": 5.0})
        base_ovr = {"8.width": W_lat, "8.height": H_lat, "8.length": b["duration_frames"],
                    "9.steps": cls["steps"], "9.cfg": cls["cfg"]}
        att_ovr = {"2": jitter_overrides(cls["cfg"], cls["steps"]),
                   "3": {"9.cfg": cls["cfg"], "9.steps": cls["steps"]}}

        qc_spec = dict(b["judge"])
        ic = qc_spec.get("identity_check", "")
        if b1_ref and isinstance(ic, str) and "strict" in ic and bid != "b1_awaken":
            qc_spec["reference_frame"] = b1_ref

        invoke_state = {
            "image_path": cond,
            "aspect": aspect,
            "prompt_plan": {"motion": fill(b["motion_prompt"], slots),
                            "collapse": fill(b.get("collapse_prompt", ""), slots)},
            "negative_override": b.get("negative_prompt", ""),
            "qc_spec": qc_spec,
            "overrides": base_ovr,
            "attempt_overrides": att_ovr,
        }
        if ctype == "first_last":
            invoke_state["end_image"] = end_img
            invoke_state["workflow_json"] = str(ROOT / "workflows" / "wan21_flf2v_14b.json")
            invoke_state["overrides"] = {"8.width": 720 if aspect == "vertical" else 1280,
                                         "8.height": 1280 if aspect == "vertical" else 720,
                                         "8.length": b["duration_frames"],
                                         "9.steps": min(cls["steps"], 22), "9.cfg": 4.5}
            ensure_free_gpu(min_free_gb=21)   # 14B fp8 wants the whole card
        state = app.invoke(invoke_state)
        video = state.get("video_final")
        if not video:
            raise RuntimeError(f"{bid}: no video returned")
        os.replace(video, final)
        (fdir / f"{bid}_provenance.json").write_text(json.dumps({
            "beat": bid, "conditioning": ctype, "seed": state.get("seed"),
            "attempts": state.get("attempt", 1), "qc_passed": state.get("qc_passed"),
            "qc_issues": state.get("qc_issues", []),
            "motion_prompt": state.get("motion_prompt"),
            "negative_prompt": state.get("negative_prompt"),
            "overrides": base_ovr, "log": state.get("log", []),
        }, indent=1))
        verdict = "QC-passed" if state.get("qc_passed") else "BEST-EFFORT"
        log(f"{bid}: {verdict} after attempt {state.get('attempt', 1)} -> {final}")
        prev_last = last_frame(final, lastp)
        if bid == "b1_awaken":
            b1_ref = str(lastp)
        if args.only and bid == args.only:
            log(f"--only {bid}: stopping for review")
            return

    for name, order in [("full", tpl["assembly"]["order"]),
                        ("short", tpl["assembly"].get("short_cut", [])),
                        ("teaser", tpl["assembly"].get("teaser_cut", []))]:
        if not order:
            continue
        out = fdir / f"{stem}_{tpl['template']}_{name}.mp4"
        assemble(beat_files, beats_by_id, order, out)
        log(f"CUT {name}: {out} ({dur_s(out):.1f}s)")
    log("PILGRIMAGE COMPLETE")


if __name__ == "__main__":
    main()
