"""Central configuration. Everything endpoint-shaped lives in .env so the
execution layer (ComfyUI workflow, VLM) stays swappable without code changes."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Resolution buckets matching Wan 2.2 / LTX-2 training sizes.
BUCKETS = {
    "vertical": (720, 1280),
    "landscape": (1280, 720),
    "vertical_draft": (480, 832),
    "landscape_draft": (832, 480),
}


@dataclass
class Settings:
    # ComfyUI server (generation backend)
    comfyui_url: str = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
    workflow_path: str = os.getenv(
        "WORKFLOW_JSON", "workflows/wan22_ti2v_5b.example.json"
    )

    # VLM for prompt crafting + QC — any OpenAI-compatible endpoint
    # (vLLM, llama.cpp server, or a cloud API). Leave unreachable and the
    # pipeline degrades gracefully to template prompts / auto-pass QC.
    vlm_base_url: str = os.getenv("VLM_BASE_URL", "http://127.0.0.1:8000/v1")
    vlm_api_key: str = os.getenv("VLM_API_KEY", "not-needed")
    vlm_model: str = os.getenv("VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")

    # Pipeline behaviour
    work_dir: str = os.getenv("WORK_DIR", "runs")
    gen_timeout_s: int = int(os.getenv("GEN_TIMEOUT_S", "3600"))
    poll_interval_s: float = float(os.getenv("POLL_INTERVAL_S", "5"))
    max_attempts: int = int(os.getenv("MAX_ATTEMPTS", "3"))

    # Post-processing
    target_fps: int = int(os.getenv("TARGET_FPS", "60"))
    rife_bin: str = os.getenv("RIFE_BIN", "")  # optional rife-ncnn-vulkan path


settings = Settings()
