# Reclaimed weights — 2026-08-29

`(whole dir)` (**17 GB**) was deleted to reclaim disk. It held no source and no
configuration: model weights only, all re-obtainable from the sources below.
Source and config in this repo are untouched.

## Contents

Wan 2.2 split files for ComfyUI — `wan2.2_ti2v_5B_fp16.safetensors` (9.3 GB),
`umt5_xxl_fp8_e4m3fn_scaled.safetensors` (6.3 GB), `wan2.2_vae.safetensors` (1.3 GB).

## Re-obtain

```bash
huggingface-cli download Comfy-Org/Wan_2.2_ComfyUI_Repackaged --local-dir .
```

ComfyUI consumed these through symlinks in `ComfyUI/models/{diffusion_models,text_encoders,vae}`
— those symlinks are now dangling and must be re-pointed after download.

Reclaim pass context: /mnt/projects was at 88% with 111 GB free. Everything in
this repo was committed and pushed to GitHub before anything was removed.
