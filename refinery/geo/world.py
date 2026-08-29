"""G2_WORLD — acquire the world context around a pose prior.

Deliberately NOT a Cesium call. Cesium ion serves the photogrammetric mesh and
needs a token; OSM serves the geometry and needs nothing. Splitting them means
the pose solve can be proven today for free, and the Cesium mesh upgrades the
same solve later without changing this stage's contract.

Cached by (lat, lon, radius) so a re-run costs no network and no Overpass quota.
"""
from __future__ import annotations
import hashlib
import json
import os

import time

import requests

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
UA = {"User-Agent": "refinery-geo/0.1 (travisedwarddayton@gmail.com)"}
CACHE = os.environ.get("GEO_CACHE", os.path.expanduser("~/.cache/refinery-geo"))


def _key(lat, lon, radius):
    return hashlib.sha256(f"{lat:.5f},{lon:.5f},{radius}".encode()).hexdigest()[:16]


def fetch(lat: float, lon: float, radius_m: int = 200) -> dict:
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"osm_{_key(lat, lon, radius_m)}.json")
    if os.path.exists(p):
        return json.load(open(p))
    q = f"""
[out:json][timeout:60];
(
  way["building"](around:{radius_m},{lat},{lon});
  relation["building"](around:{radius_m},{lat},{lon});
);
out geom tags;
"""
    # Overpass rate-limits per IP and returns 429/504 under load, so back off
    # rather than hammering three mirrors in a row -- that is how you get banned.
    last = None
    for attempt in range(4):
        for ep in ENDPOINTS:
            try:
                r = requests.post(ep, data={"data": q}, headers=UA, timeout=180)
                if r.status_code == 200:
                    d = r.json()
                    d["_endpoint"] = ep
                    json.dump(d, open(p, "w"))
                    return d
                last = f"{ep} -> HTTP {r.status_code}"
            except Exception as e:
                last = f"{ep} -> {type(e).__name__}"
        wait = 20 * (attempt + 1)
        print(f"  overpass busy ({last}); waiting {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"all Overpass endpoints failed after 4 rounds; last: {last}")


def rings(el: dict) -> list:
    """Outer ring(s) as [(lon, lat), ...]. Handles ways and multipolygon relations."""
    if el["type"] == "way":
        g = el.get("geometry") or []
        return [[(p["lon"], p["lat"]) for p in g]] if len(g) >= 4 else []
    out = []
    for m in el.get("members", []):
        if m.get("role") in ("outer", "") and m.get("geometry"):
            g = m["geometry"]
            if len(g) >= 2:
                out.append([(p["lon"], p["lat"]) for p in g])
    return out


def pick_subject(data: dict, keywords=("cath", "notre-dame", "münster", "muenster", "minster")) -> dict | None:
    """The building the photograph is of. Name match first, then largest footprint --
    a cathedral is essentially always the largest polygon in its own square."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    named, all_b = [], []
    for e in data.get("elements", []):
        t = e.get("tags", {})
        rs = rings(e)
        if not rs:
            continue
        polys = []
        for r in rs:
            if len(r) >= 4:
                try:
                    pg = Polygon(r)
                    if pg.is_valid and pg.area > 0:
                        polys.append(pg)
                except Exception:
                    pass
        if not polys:
            continue
        geom = unary_union(polys) if len(polys) > 1 else polys[0]
        rec = {"id": e["id"], "type": e["type"], "tags": t, "geom": geom}
        all_b.append(rec)
        blob = " ".join(f"{k}={v}" for k, v in t.items()).lower()
        if any(w in blob for w in keywords) or t.get("building") == "cathedral":
            named.append(rec)
    pool = named or all_b
    if not pool:
        return None
    return max(pool, key=lambda r: r["geom"].area)


def fetch_relation_full(rel_id: int) -> dict:
    """Overpass mirrors return building relations with EMPTY member geometry, so a
    multipolygon subject silently degrades to whatever small way matched the name
    filter -- in Strasbourg's case a 0.75 m roof detail that then passed the height
    gate. The OSM API's /full endpoint returns real geometry; use it for the subject.
    """
    import xml.etree.ElementTree as ET
    p = os.path.join(CACHE, f"rel_{rel_id}_full.json")
    if os.path.exists(p):
        return json.load(open(p))
    r = requests.get(f"https://api.openstreetmap.org/api/0.6/relation/{rel_id}/full",
                     headers=UA, timeout=120)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    nodes = {n.get("id"): (float(n.get("lon")), float(n.get("lat"))) for n in root.iter("node")}
    ways = {w.get("id"): [nodes[nd.get("ref")] for nd in w.iter("nd") if nd.get("ref") in nodes]
            for w in root.iter("way")}
    rel = root.find("relation")
    tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
    outer = [ways[m.get("ref")] for m in rel.iter("member")
             if m.get("type") == "way" and m.get("role") in ("outer", "")
             and m.get("ref") in ways and len(ways[m.get("ref")]) >= 3]
    os.makedirs(CACHE, exist_ok=True)
    d = {"tags": tags, "outer": outer, "rel_id": rel_id}
    json.dump(d, open(p, "w"))
    return d


def resolve_subject(data: dict) -> dict | None:
    """The subject, with real geometry. Prefers a named building=cathedral/church
    relation resolved through the OSM API over any way that merely name-matched."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    named_rel = [e for e in data.get("elements", [])
                 if e["type"] == "relation" and e.get("tags", {}).get("name")
                 and e.get("tags", {}).get("building") in ("cathedral", "church", "yes")]
    for e in sorted(named_rel, key=lambda x: len(x.get("tags", {})), reverse=True):
        try:
            full = fetch_relation_full(e["id"])
        except Exception:
            continue
        polys = [Polygon(r) for r in full["outer"] if len(r) >= 4]
        polys = [p for p in polys if p.is_valid and p.area > 0]
        if not polys:
            continue
        return {"id": e["id"], "type": "relation", "tags": full["tags"],
                "geom": unary_union(polys) if len(polys) > 1 else polys[0],
                "outer": full["outer"]}
    return pick_subject(data)
