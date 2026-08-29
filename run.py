#!/usr/bin/env python3
"""CLI entrypoint.

Examples:
    python run.py --image ~/photos/IMG_5898.HEIC
    python run.py --image me.jpg --aspect landscape --style "cigar smoke is the hero"
    python run.py --image me.jpg --set 12.steps=20 --set 7.length=81
"""
import argparse
import json
import sys

from config import BUCKETS
from graph import app


def parse_set(pairs):
    overrides = {}
    for p in pairs or []:
        dotted, _, raw = p.partition("=")
        if not _:
            sys.exit(f"--set expects NODE_ID.input=value, got {p!r}")
        try:
            value = json.loads(raw)  # 20 -> int, 4.5 -> float, "x" -> str
        except json.JSONDecodeError:
            value = raw
        overrides[dotted] = value
    return overrides


def main():
    ap = argparse.ArgumentParser(description="Image -> fluid animated video")
    ap.add_argument("--image", required=True, help="source image (HEIC ok)")
    ap.add_argument("--aspect", default="vertical", choices=list(BUCKETS))
    ap.add_argument("--style", default="", help="extra creative direction")
    ap.add_argument("--action", default="", help="character action (switches to action-shot prompt rules)")
    ap.add_argument("--prompt", default="", help="EXACT positive prompt, bypasses the VLM prompt writer")
    ap.add_argument("--negative", default="", help="exact negative prompt (with --prompt)")
    ap.add_argument("--set", action="append", metavar="NODE_ID.input=value",
                    help="override any workflow input, repeatable")
    args = ap.parse_args()

    final = app.invoke({
        "image_path": args.image,
        "aspect": args.aspect,
        "style_hint": args.style,
        "action_hint": args.action,
        "prompt_override": args.prompt,
        "negative_override": args.negative,
        "overrides": parse_set(getattr(args, "set")),
    })

    print("\n--- run log ---")
    for line in final.get("log", []):
        print(" ", line)
    print("\nprompt used:\n ", final.get("motion_prompt", ""))
    print("\ndeliverable:\n ", final.get("video_final", "(none)"))


if __name__ == "__main__":
    main()
