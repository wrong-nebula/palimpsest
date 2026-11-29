"""Exact Kokudo Kihonzu (国土基本図 1:2,500) EPSG:6676 <-> Virtual Shizuoka S3 tile resolver."""
from __future__ import annotations

import math

S3_BASE = "https://virtual-shizuoka.s3.ap-northeast-1.amazonaws.com/2021/LP/Original/08"


def tile_for_xy(x: float, y: float) -> dict:
    """Return tile ID, bounds [west, south, east, north], and S3 URL containing (x, y) in EPSG:6676."""
    # Origin: Y_top = +300,000 m going south in 30,000 m letters ('A'..'T')
    #         X_left = -160,000 m going east in 40,000 m letters ('A'..'H')
    dy = 300_000.0 - y
    # Since north edge is inclusive-ish in standard indexing, use floor with tiny epsilon so exact grid lines map cleanly
    row_total = int(math.floor((300_000.0 - y - 1e-9) / 300.0))
    col_total = int(math.floor((x - (-160_000.0)) / 400.0))

    y_let_idx, rem_r = divmod(row_total, 100)
    r1, r2 = divmod(rem_r, 10)

    x_let_idx, rem_c = divmod(col_total, 100)
    c1, c2 = divmod(rem_c, 10)

    yl = chr(ord("A") + y_let_idx)
    xl = chr(ord("A") + x_let_idx)
    code = f"08{yl}{xl}{r1}{c1}{r2}{c2}"

    north = 300_000.0 - row_total * 300.0
    south = north - 300.0
    west = -160_000.0 + col_total * 400.0
    east = west + 400.0

    url = f"{S3_BASE}/{yl}{xl}/{r1}{c1}/{code}.zip"
    return {"tile": code, "bounds": [int(west), int(south), int(east), int(north)], "url": url}


def tiles_for_box(west: float, south: float, east: float, north: float) -> list[dict]:
    """Return all unique Kokudo Kihonzu tiles overlapping [west, south, east, north] in EPSG:6676."""
    seen = {}
    r_min = int(math.floor((300_000.0 - north) / 300.0))
    r_max = int(math.floor((300_000.0 - south - 1e-9) / 300.0))
    c_min = int(math.floor((west + 160_000.0) / 400.0))
    c_max = int(math.floor((east - 1e-9 + 160_000.0) / 400.0))
    for rt in range(r_min, r_max + 1):
        y_mid = 300_000.0 - (rt + 0.5) * 300.0
        for ct in range(c_min, c_max + 1):
            x_mid = -160_000.0 + (ct + 0.5) * 400.0
            t = tile_for_xy(x_mid, y_mid)
            seen[t["tile"]] = t
    return [seen[k] for k in sorted(seen)]
