"""Casting: the MadLib slot-filler. A VLM reads the actual photo once and fills
the template slots ({subject}, {palette}, {environment}, …) plus content tags
used for template applicability. EXIF facts (place/date/alt) come along for
cartouches. One casting per photo serves every beat of every template."""
import base64
import json
import re
import subprocess

from openai import OpenAI

from config import settings

CASTING_SYSTEM = """You are casting a photograph for an animated short. Look CAREFULLY at
the image and reply with STRICT JSON only. CASTING LAW: if ANY being with a
face is present — a person, an animal, a creature, a statue, a carved or
sculpted face, an anthropomorphic tree or object — that being IS the subject
(not the scenery around it), and "character" MUST appear in tags. Scan tree
trunks, rocks and backgrounds for hidden faces before deciding.

{
 "tags": [...],            // from: character, person, animal, landscape, interior,
                           // object, water, night, crowd
 "subject": "...",         // the main subject, 5-12 words, as literally seen
 "subject_short": "...",   // the same subject in 2-4 words
 "face_detail": "...",     // if it has a face: one phrase about it; else ""
 "palette": "...",         // NAME the actual colors, 6-10 words
 "environment": "...",     // the surrounding scene in 4-8 words
 "ambient": "..."          // 1-2 VISIBLE MOTIONS the scene offers, 5-12 words
}

Example of the required specificity (for a different photo):
{"tags": ["character", "interior"],
 "subject": "a bronze mermaid statue pouring water in a fountain",
 "subject_short": "bronze mermaid statue",
 "face_detail": "serene downcast bronze face framed by flowing hair",
 "palette": "turquoise pool water, warm bronze gold, soft evening light",
 "environment": "an outdoor fountain court between brick buildings",
 "ambient": "water pouring and rippling, fish ornaments glinting"}"""


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _exif(path: str) -> dict:
    try:
        r = subprocess.run(
            ["exiftool", "-j", "-n", "-DateTimeOriginal", "-GPSLatitude",
             "-GPSLongitude", "-GPSAltitude", "-FileSize", path],
            capture_output=True, text=True, check=True)
        e = json.loads(r.stdout)[0]
        return {
            "date": str(e.get("DateTimeOriginal", ""))[:16],
            "lat": e.get("GPSLatitude"), "lon": e.get("GPSLongitude"),
            "alt": e.get("GPSAltitude"), "size": e.get("FileSize"),
        }
    except Exception:
        return {}


def cast_photo(image_path: str, prepped_png: str) -> dict:
    """Returns {slots: {...}, tags: [...], exif: {...}}. Raises on VLM failure —
    a factory without casting must fail loudly, not guess."""
    client = OpenAI(base_url=settings.vlm_base_url, api_key=settings.vlm_api_key)
    resp = client.chat.completions.create(
        model=settings.vlm_model, temperature=0.2, max_tokens=400,
        messages=[
            {"role": "system", "content": CASTING_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64," + _b64(prepped_png)}},
                {"type": "text", "text": "Cast this photograph."},
            ]},
        ])
    text = re.sub(r"^```(?:json)?|```$", "", resp.choices[0].message.content.strip(),
                  flags=re.MULTILINE).strip()
    data = json.loads(text)
    tags = data.pop("tags", [])
    return {"slots": data, "tags": tags, "exif": _exif(image_path)}


def fill(template_text: str, slots: dict) -> str:
    out = template_text
    for k, v in slots.items():
        out = out.replace("{%s}" % k, str(v or ""))
    return re.sub(r"\{[a-z_]+\}", "", out)  # unknown slots vanish, never leak


def pick_template(library: dict, tags: list, requested: str = "") -> dict:
    if requested:
        for t in library["templates"]:
            if t["id"] == requested:
                return t
        raise KeyError(f"template {requested!r} not in library")
    for t in library["templates"]:
        if all(r in tags for r in t["requires"]):
            return t
    return next(t for t in library["templates"] if not t["requires"])
