# fluidity-pipeline

Image → fluid animated video, fully local on a single RTX 4090. LangGraph
orchestrates; ComfyUI (Wan 2.2) generates; your vLLM Qwen writes the motion
prompt from the actual pixels and QCs the output; ffmpeg/RIFE interpolation
delivers the 60fps "fluidity" look.

```
ingest ──► prompt ──► generate ──► qc ──pass──► post ──► final .mp4
              ▲                     │
              └────── adjust ◄──fail (bounded by MAX_ATTEMPTS)
```

The retry loop is the point: when QC catches face melt or morphing, its
textual adjustment is folded into a regenerated prompt with a fresh seed.
The generation backend is a ComfyUI workflow JSON — swap in LTX-2 or
Animate-14B without touching the graph.

## Prerequisites

1. **ComfyUI** running with the Wan 2.2 models in place:
   - `wan2.2_ti2v_5B_fp16.safetensors` (drafts, ~9 min per 5s 720p clip on a
     4090) or the I2V-A14B pair at FP8/GGUF for keepers → `models/diffusion_models/`
   - `umt5_xxl_fp8_e4m3fn_scaled.safetensors` → `models/text_encoders/`
   - `wan2.2_vae.safetensors` → `models/vae/`
   - For A14B on 24GB use Kijai's ComfyUI-WanVideoWrapper with block offload,
     or city96's GGUF quants.
2. **ffmpeg + ffprobe** on PATH.
3. **A VLM endpoint** (optional but recommended): vLLM or llama.cpp serving
   Qwen2.5-VL behind an OpenAI-compatible API. Without it the pipeline still
   runs — template prompts, auto-pass QC.
4. Optional: **rife-ncnn-vulkan** binary for higher-quality interpolation
   (set `RIFE_BIN`); otherwise ffmpeg `minterpolate` is used.

## The 24GB reality: sequence your VRAM

Wan 2.2 wants the whole card during generation. If vLLM is holding Qwen-VL
resident on the same GPU you will OOM. Pick one:

- Run the VLM on CPU via llama.cpp (two short calls per run — latency is fine).
- Use vLLM's sleep/wake between calls.
- Point `VLM_BASE_URL` at a second box or a cloud endpoint.

The prompt call happens **before** generation and QC happens **after**, so
nothing needs the GPU simultaneously — it just must not squat on it.

## Install

```bash
pip install -r requirements.txt
cp .env.example .env   # edit endpoints
```

## Bring your workflow (one-time, ~10 minutes)

`workflows/wan22_ti2v_5b.example.json` is an **illustrative template** —
ComfyUI node names drift between versions, so don't trust it blindly:

1. Build/load a Wan 2.2 image-to-video workflow in the ComfyUI GUI and
   render one clip successfully by hand.
2. Export it with **Export (API)** format.
3. Open the JSON and place three sentinels:
   - `"__IMAGE__"` as the LoadImage filename
   - `"__PROMPT__"` in the positive CLIPTextEncode text
   - `"__NEGATIVE__"` in the negative CLIPTextEncode text
4. Point `WORKFLOW_JSON` at it. Seeds are overridden automatically on every
   attempt; make sure the workflow ends in a video-saving node
   (VHS_VideoCombine or SaveVideo).

## Run

```bash
python run.py --image ~/photos/IMG_5898.HEIC
python run.py --image me.jpg --aspect landscape \
    --style "the cigar smoke is the hero of the shot"
# force any workflow input without editing JSON:
python run.py --image me.jpg --set 8.steps=20 --set 7.length=81
```

Each run gets a timestamped directory under `runs/` containing the prepped
frame, every raw attempt (`raw_attemptN_seedS.mp4`), QC frames, and
`final_60fps.mp4`.

## Extension points

- **Different model**: export an LTX-2 or Wan A14B workflow, drop in the
  sentinels, change `WORKFLOW_JSON`. Nothing else moves.
- **Dance videos**: plain I2V can't do seated→dancing. Export a Wan 2.2
  Animate-14B workflow (character reference + driving video), add an extra
  sentinel for the driving video path, and extend `_patch`'s mapping.
- **Batch**: `app.invoke` is a plain function — wrap it in your nightly
  batch runner and feed it a directory. `MAX_ATTEMPTS` bounds worst-case
  GPU time per asset.
- **Publishing**: add a `publish` node after `post` for auto-captioning /
  upload. Label the output as AI-generated — platforms require it and EU
  transparency obligations apply from Aug 2026.
