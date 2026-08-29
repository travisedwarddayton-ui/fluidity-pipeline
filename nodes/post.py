"""Post: the "fluidity" pass. Interpolate 24fps -> target_fps.

Prefers rife-ncnn-vulkan if RIFE_BIN is set (better quality, uses the GPU),
otherwise falls back to ffmpeg's minterpolate (CPU, slower, still sells the
effect after TikTok compression). Output is H.264, +faststart, ready to post.
"""
import glob
import os
import shutil
import subprocess

from config import settings
from state import PipelineState


def _ffmpeg_minterpolate(src: str, dst: str, fps: int):
    vf = (f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1,"
          f"format=yuv420p")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", vf,
         "-c:v", "libx264", "-crf", "17", "-preset", "slow",
         "-movflags", "+faststart", dst],
        check=True,
    )


def _rife(src: str, dst: str, fps: int, run_dir: str):
    in_dir = os.path.join(run_dir, "rife_in")
    out_dir = os.path.join(run_dir, "rife_out")
    for d in (in_dir, out_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
         os.path.join(in_dir, "%06d.png")], check=True)
    n_in = len(glob.glob(os.path.join(in_dir, "*.png")))
    subprocess.run(
        [settings.rife_bin, "-i", in_dir, "-o", out_dir,
         "-n", str(n_in * 2 - 1)],  # ~2x frames
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
         "-i", os.path.join(out_dir, "%08d.png"),
         "-c:v", "libx264", "-crf", "17", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst],
        check=True,
    )
    shutil.rmtree(in_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)


def post_node(state: PipelineState) -> PipelineState:
    log = state.get("log", [])
    src = state["video_raw"]
    dst = os.path.join(state["run_dir"], f"final_{settings.target_fps}fps.mp4")

    if settings.rife_bin and os.path.exists(settings.rife_bin):
        _rife(src, dst, settings.target_fps, state["run_dir"])
        method = "rife-ncnn-vulkan"
    else:
        _ffmpeg_minterpolate(src, dst, settings.target_fps)
        method = "ffmpeg minterpolate"

    note = ""
    if not state.get("qc_passed", True):
        note = " (WARNING: shipped best attempt after QC retries exhausted)"

    return {
        "video_final": dst,
        "log": log + [f"post: {method} -> {dst}{note}"],
    }
