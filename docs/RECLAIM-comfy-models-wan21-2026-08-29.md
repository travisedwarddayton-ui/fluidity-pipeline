# Reclaimed weights — 2026-08-29

`(whole dir)` (**17 GB**) was deleted to reclaim disk. It held no source and no
configuration: model weights only, all re-obtainable from the sources below.
Source and config in this repo are untouched.

## Contents

Wan 2.1 FLF2V split files — `wan2.1_flf2v_720p_14B_fp8_e4m3fn.safetensors` (15.3 GB),
`clip_vision_h.safetensors` (1.2 GB), `wan_2.1_vae.safetensors` (0.24 GB).

## Re-obtain

```bash
huggingface-cli download Comfy-Org/Wan_2.1_ComfyUI_repackaged --local-dir .
```

This is the generative-transition (first/last-frame) model the refinery uses for
bridges between beats. Needed before R2 bridge work resumes.

Reclaim pass context: /mnt/projects was at 88% with 111 GB free. Everything in
this repo was committed and pushed to GitHub before anything was removed.
