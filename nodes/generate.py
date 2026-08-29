"""Generation: drive ComfyUI over its HTTP API.

The workflow itself is a JSON file exported from the ComfyUI GUI
("Export (API)" format). This node is workflow-agnostic: it patches
sentinel strings, overrides seeds, uploads the start image, queues the
job, polls history, and downloads whatever video the workflow saved.

Sentinels to place in your exported workflow:
    "__IMAGE__"     -> LoadImage.image      (filename of the uploaded frame)
    "__PROMPT__"    -> positive CLIPTextEncode.text
    "__NEGATIVE__"  -> negative CLIPTextEncode.text
Any input literally named "seed" or "noise_seed" is overridden per attempt.
Arbitrary numeric fields (width/height/length/steps/cfg) can be forced from
the CLI with --set NODE_ID.input=value.
"""
import copy
import json
import os
import random
import time
import uuid

import httpx

from config import settings
from state import PipelineState

VIDEO_EXTS = (".mp4", ".webm", ".mov", ".gif", ".webp")


class ComfyClient:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())
        self.http = httpx.Client(timeout=60)

    def upload_image(self, path: str) -> str:
        with open(path, "rb") as f:
            r = self.http.post(
                f"{self.base}/upload/image",
                files={"image": (os.path.basename(path), f, "image/png")},
                data={"overwrite": "true"},
            )
        r.raise_for_status()
        info = r.json()
        name = info["name"]
        if info.get("subfolder"):
            name = f"{info['subfolder']}/{name}"
        return name

    def queue(self, workflow: dict) -> str:
        r = self.http.post(
            f"{self.base}/prompt",
            json={"prompt": workflow, "client_id": self.client_id},
        )
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:2000]}")
        return r.json()["prompt_id"]

    def wait(self, prompt_id: str, timeout_s: int, interval_s: float) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = self.http.get(f"{self.base}/history/{prompt_id}")
            r.raise_for_status()
            hist = r.json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(
                        "ComfyUI execution error: "
                        + json.dumps(status.get("messages", []))[:2000]
                    )
                if entry.get("outputs"):
                    return entry["outputs"]
            time.sleep(interval_s)
        raise TimeoutError(f"generation exceeded {timeout_s}s")

    def download(self, fileinfo: dict, dest_dir: str) -> str:
        params = {
            "filename": fileinfo["filename"],
            "subfolder": fileinfo.get("subfolder", ""),
            "type": fileinfo.get("type", "output"),
        }
        r = self.http.get(f"{self.base}/view", params=params)
        r.raise_for_status()
        out = os.path.join(dest_dir, fileinfo["filename"])
        with open(out, "wb") as f:
            f.write(r.content)
        return out


def _patch(workflow: dict, mapping: dict, seed: int, overrides: dict) -> dict:
    wf = copy.deepcopy(workflow)
    for node_id, node in wf.items():
        inputs = node.get("inputs", {})
        for key, val in list(inputs.items()):
            if isinstance(val, str) and val in mapping:
                inputs[key] = mapping[val]
            if key in ("seed", "noise_seed") and isinstance(val, (int, float)):
                inputs[key] = seed
    for dotted, value in (overrides or {}).items():
        node_id, _, input_name = dotted.partition(".")
        if node_id in wf and input_name in wf[node_id].get("inputs", {}):
            wf[node_id]["inputs"][input_name] = value
        else:
            raise KeyError(f"--set target not found in workflow: {dotted}")
    return wf


def _find_videos(outputs: dict) -> list:
    found = []
    for node_output in outputs.values():
        for value in node_output.values():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and str(
                        item.get("filename", "")
                    ).lower().endswith(VIDEO_EXTS):
                        found.append(item)
    return found


def generate_node(state: PipelineState) -> PipelineState:
    log = state.get("log", [])
    seed = state.get("seed") or random.randint(1, 2**31 - 1)
    attempt = state.get("attempt", 1)

    with open(state.get("workflow_json") or settings.workflow_path) as f:
        workflow = json.load(f)

    client = ComfyClient(settings.comfyui_url)
    uploaded = client.upload_image(state["prepped_image"])
    mapping_extra = {}
    if state.get("end_image"):
        mapping_extra["__IMAGE_END__"] = client.upload_image(state["end_image"])

    merged = dict(state.get("overrides") or {})
    ao = state.get("attempt_overrides") or {}
    merged.update(ao.get(str(attempt), ao.get(attempt, {})) or {})
    wf = _patch(
        workflow,
        mapping={
            "__IMAGE__": uploaded,
            "__PROMPT__": state["motion_prompt"],
            "__NEGATIVE__": state.get("negative_prompt", ""),
            **mapping_extra,
        },
        seed=seed,
        overrides=merged,
    )

    t0 = time.time()
    prompt_id = client.queue(wf)
    outputs = client.wait(prompt_id, settings.gen_timeout_s, settings.poll_interval_s)
    videos = _find_videos(outputs)
    if not videos:
        raise RuntimeError(
            "workflow finished but produced no video output — check that it "
            "ends in a SaveVideo / VHS_VideoCombine node"
        )

    raw = client.download(videos[0], state["run_dir"])
    dst = os.path.join(state["run_dir"], f"raw_attempt{attempt}_seed{seed}.mp4")
    os.replace(raw, dst)

    return {
        "seed": seed,
        "video_raw": dst,
        "log": log
        + [f"generate: attempt {attempt}, seed {seed}, {time.time()-t0:.0f}s -> {dst}"],
    }
