"""G3_SOLVE — recover the camera's heading, which the file does not record.

The photograph carries position (GPS) and pitch (from the vertical vanishing
point) but no compass. Yaw is therefore SOLVED, and the solve must be
self-verifying or it is just a plausible number.

Method without a photogrammetric mesh: the facade in the rectified elevation is
very nearly fronto-parallel, so the optical axis is close to anti-parallel with
the outward normal of whichever polygon edge the camera is looking at. Search
camera position over the GPS uncertainty and candidate edges, and score each
hypothesis on geometry that is checkable:

  * the camera must be OUTSIDE the footprint
  * the edge must FACE the camera (outward normal dotted with the view ray)
  * the edge must be UNOCCLUDED by the rest of the polygon
  * the edge's angular width must be consistent with the measured 73.7 deg hfov
  * the building's known height must project to a plausible image extent at the
    measured pitch

Score is a product of those, so a hypothesis that fails any one of them cannot
win by being good at the others.
"""
from __future__ import annotations
import json
import math
import os

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon

CACHE = os.path.expanduser("~/.cache/refinery-geo")
WGS84, UTM32N = "EPSG:4326", "EPSG:32632"       # Strasbourg sits in UTM zone 32N
_fwd = Transformer.from_crs(WGS84, UTM32N, always_xy=True)
_inv = Transformer.from_crs(UTM32N, WGS84, always_xy=True)


def load_subject(path: str = None) -> dict:
    p = path or os.path.join(CACHE, "cathedral_3541088.json")
    d = json.load(open(p))
    ring = d["outer"][0]
    xy = [_fwd.transform(lon, lat) for lon, lat in ring]
    return {"tags": d["tags"], "poly": Polygon(xy), "ring_wgs": ring}


def subject_poly(outer_rings_wgs) -> Polygon:
    """Build the subject polygon in metres from WGS84 rings handed over by G2.
    G2 owns the subject; G3 must not re-fetch it or the two can disagree."""
    from shapely.ops import unary_union
    ps = []
    for ring in outer_rings_wgs:
        xy = [_fwd.transform(lon, lat) for lon, lat in ring]
        if len(xy) >= 4:
            pg = Polygon(xy)
            if pg.is_valid and pg.area > 0:
                ps.append(pg)
    return unary_union(ps) if len(ps) > 1 else ps[0]


def to_utm(lat, lon):
    return _fwd.transform(lon, lat)


def edges(poly: Polygon, min_len=6.0, simplify_m=4.0) -> list:
    """Facade PLANES, not raw polygon edges.

    A 407-point Gothic outline fragments the west front into 10 m stubs around
    every buttress and portal, so raw edges are the wrong primitive -- the thing
    a camera actually sees is the plane those stubs sit in. Simplify first
    (Douglas-Peucker at simplify_m) so buttress detail collapses into the facade
    it belongs to, then take edges of the simplified ring.
    """
    poly = poly.simplify(simplify_m, preserve_topology=True)
    c = list(poly.exterior.coords)
    out = []
    cen = np.array(poly.centroid.coords[0])
    for a, b in zip(c[:-1], c[1:]):
        a, b = np.array(a), np.array(b)
        v = b - a
        L = float(np.hypot(*v))
        if L < min_len:
            continue
        mid = (a + b) / 2
        n = np.array([v[1], -v[0]]) / L
        if np.dot(n, mid - cen) < 0:            # force the normal to point outward
            n = -n
        out.append({"a": a, "b": b, "mid": mid, "len": L, "n": n,
                    "bearing": (math.degrees(math.atan2(n[0], n[1]))) % 360})
    return out


def solve(cam_lat, cam_lon, subject, hfov_deg=73.74, pitch_deg=34.6,
          h_accuracy_m=14.0, height_m=None, search_m=60.0, step_m=2.0,
          cam_eye_m=1.6):
    """Search camera position over the GPS uncertainty and every candidate facade.

    Scoring, after a first attempt got this wrong in an instructive way:

      * FRONTALITY IS A GATE, NOT A REWARD. A camera 200 m away is nearly
        perfectly perpendicular to every facade, so scoring on frontality alone
        pushes the solution to the edge of the search box. It now only has to
        clear a threshold.
      * THE GPS PRIOR IS USED. The file states 14 m horizontal accuracy, so
        offsets are weighted by a Gaussian at that sigma instead of roaming
        freely. Ignoring a stated uncertainty is throwing away evidence.
      * PITCH DRIVES DISTANCE. The optical axis sits 34.6 deg above horizontal,
        so at standoff d the frame centre lands at h = d*tan(pitch) + eye height.
        That is the constraint that actually fixes d, and it reports the implied
        height so the answer can be sanity-checked against the building.
      * FILL IS A CEILING, NOT A TARGET. The photograph is a DETAIL of the west
        front, not the whole of it, so the facade may exceed the frame -- but it
        must not be much smaller than it.
    """
    poly = subject["poly"]
    H = float(height_m or subject["tags"].get("height", 60))
    cx, cy = to_utm(cam_lat, cam_lon)
    half = math.radians(hfov_deg / 2)
    tan_p = math.tan(math.radians(pitch_deg))
    E = edges(poly)
    best, rows = None, []
    rng = np.arange(-search_m, search_m + 1e-9, step_m)
    for dx in rng:
        for dy in rng:
            p = np.array([cx + dx, cy + dy])
            if poly.contains(Point(p)):
                continue
            gps_pen = math.exp(-(dx * dx + dy * dy) / (2 * h_accuracy_m ** 2))
            if gps_pen < 1e-4:
                continue
            for e in E:
                to_edge = e["mid"] - p
                d = float(np.hypot(*to_edge))
                if d < 4 or d > 120:
                    continue
                view = to_edge / d
                facing = -float(np.dot(view, e["n"]))
                if facing < 0.75:                       # GATE, not a score
                    continue
                seg = LineString([p, e["mid"] - view * 0.5])
                if seg.intersects(poly):
                    continue
                implied_h = d * tan_p + cam_eye_m       # what the frame centre lands on
                if implied_h > H:                       # cannot look above the roof
                    continue
                s_h = math.exp(-((implied_h - 12.0) ** 2) / (2 * 7.0 ** 2))
                ang = 2 * math.atan((e["len"] / 2) / d)
                fill = ang / (2 * half)
                s_fill = 1.0 if fill >= 1.0 else math.exp(-((fill - 1.0) ** 2) / (2 * 0.35 ** 2))
                score = gps_pen * s_h * s_fill
                yaw = math.degrees(math.atan2(view[0], view[1])) % 360
                rows.append({"score": score, "yaw": yaw, "dist": d, "facing": facing,
                             "fill": fill, "implied_h": implied_h, "gps_pen": gps_pen,
                             "edge_len": e["len"], "edge_bearing": e["bearing"],
                             "dx": float(dx), "dy": float(dy),
                             "cam_utm": (float(p[0]), float(p[1]))})
                if best is None or score > best["score"]:
                    best = rows[-1]
    rows.sort(key=lambda r: -r["score"])
    return best, rows
