"""FLUX nf4 keyframe generator (runs in the broll-poc venv; spec JSON on stdin).
Serial GPU use: called between ComfyUI jobs, releases everything on exit."""
import json
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from PIL import Image
from diffusers import (FluxPipeline, FluxImg2ImgPipeline, FluxTransformer2DModel,
                       BitsAndBytesConfig as DiffBnb)
from transformers import T5EncoderModel, BitsAndBytesConfig as TfBnb

FLUX = "/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
spec = json.load(sys.stdin)

dq = DiffBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
tr = FluxTransformer2DModel.from_pretrained(FLUX, subfolder="transformer",
                                            quantization_config=dq, torch_dtype=torch.bfloat16)
tq = TfBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
te2 = T5EncoderModel.from_pretrained(FLUX, subfolder="text_encoder_2",
                                     quantization_config=tq, torch_dtype=torch.bfloat16)

W, H = spec["width"], spec["height"]
gen = torch.Generator("cpu").manual_seed(11)
if spec.get("base"):
    pipe = FluxImg2ImgPipeline.from_pretrained(FLUX, transformer=tr, text_encoder_2=te2,
                                               torch_dtype=torch.bfloat16)
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling(); pipe.enable_model_cpu_offload()
    base = Image.open(spec["base"]).convert("RGB").resize((W, H))
    img = pipe(prompt=spec["prompt"], image=base, strength=spec.get("strength", 0.7),
               guidance_scale=3.5, num_inference_steps=50, width=W, height=H,
               generator=gen).images[0]
else:
    pipe = FluxPipeline.from_pretrained(FLUX, transformer=tr, text_encoder_2=te2,
                                        torch_dtype=torch.bfloat16)
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling(); pipe.enable_model_cpu_offload()
    img = pipe(prompt=spec["prompt"], guidance_scale=3.5, num_inference_steps=50,
               width=W, height=H, generator=gen).images[0]

img.save(spec["out"])
print("KEYFRAME OK", spec["out"])
