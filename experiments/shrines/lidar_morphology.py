"""0.5 m LiDAR bare-earth + canopy (DTM + CHM) compound shrine morphology & patch extractor.

Designed specifically to run on Google Colab CPU workers over Virtual Shizuoka 0.5 m grids.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter


FEATURE_NAMES = [
    "bg_slope_deg",
    "pad_slope_deg",
    "flattening_ratio",
    "best_pad_w_m",
    "best_pad_d_m",
    "pad_area_m2",
    "rect_r2",
    "disk_r2",
    "rect_over_disk_gain",
    "tread_rms_m",
    "cut_height_m",
    "fill_height_m",
    "upslope_scarp_p90_deg",
    "downslope_scarp_p90_deg",
    "rear_plinth_step_m",
    "rear_plinth_tstat",
    "sando_chute_snr",
    "sando_ramp_r2",
    "sando_grade_deg",
    "sando_fall_line_align",
    "spur_convexity_m",
    "long_concavity_m",
    "lrm_center_m",
    "openness_diff_10m",
    "openness_pos_10m",
    "chm_p95_20m",
    "chm_grove_prominence_m",
    "chm_court_gap_m",
    "rho_gnd_pad_mean",
    "rho_gnd_pad_min",
]


def _local_openness_10m(dtm: np.ndarray, r: int, c: int, dx: float = 0.5) -> tuple[float, float]:
    """Compute 16-azimuth positive & negative openness at (r, c) out to L=10 m."""
    ny, nx = dtm.shape
    z0 = float(dtm[r, c])
    phis, psis = [], []
    for k in range(16):
        ang = 2.0 * math.pi * k / 16.0
        dr, dc = math.sin(ang), math.cos(ang)
        mup, mdn = -1e9, -1e9
        for step_m in (1.0, 2.0, 3.5, 5.0, 7.5, 10.0):
            rr = int(round(r + (step_m / dx) * dr))
            cc = int(round(c + (step_m / dx) * dc))
            if 0 <= rr < ny and 0 <= cc < nx:
                dz = (float(dtm[rr, cc]) - z0) / step_m
                if dz > mup:
                    mup = dz
                if -dz > mdn:
                    mdn = -dz
        if mup > -1e8:
            phis.append(math.pi / 2.0 - math.atan(mup))
            psis.append(math.pi / 2.0 - math.atan(mdn))
    if not phis:
        return 1.57, 1.57
    return float(np.mean(phis)), float(np.mean(psis))


def snap_to_best_shrine_pad(
    dtm: np.ndarray,
    rho_gnd: np.ndarray,
    center_r: int,
    center_c: int,
    dx: float = 0.5,
    search_radius_m: float = 22.0,
) -> tuple[int, int]:
    """Map symbols (⛩ / OSM points) often sit on the torii or 5-20 m from the honden platform.

    Snap within `search_radius_m` to the supported point maximizing flat-pad-in-sloped-surround contrast.
    """
    ny, nx = dtm.shape
    rad_px = int(round(search_radius_m / dx))
    r0, r1 = max(24, center_r - rad_px), min(ny - 24, center_r + rad_px + 1)
    c0, c1 = max(24, center_c - rad_px), min(nx - 24, center_c + rad_px + 1)
    if r0 >= r1 or c0 >= c1:
        return center_r, center_c

    sub = dtm[r0 - 20 : r1 + 20, c0 - 20 : c1 + 20]
    gy, gx = np.gradient(gaussian_filter(sub, 1.5), dx)
    slope = np.hypot(gx, gy)
    pad_slope = uniform_filter(slope, size=int(10.0 / dx))[20:-20, 20:-20]
    bg_slope = uniform_filter(slope, size=int(36.0 / dx))[20:-20, 20:-20]
    sup = uniform_filter((rho_gnd[r0 - 8 : r1 + 8, c0 - 8 : c1 + 8] >= 0.5).astype(np.float32), size=16)[8:-8, 8:-8]

    rr, cc = np.mgrid[r0:r1, c0:c1]
    dist_m = np.hypot((rr - center_r) * dx, (cc - center_c) * dx)
    score = (bg_slope - 1.25 * pad_slope) - 0.004 * dist_m
    score = np.where((dist_m <= search_radius_m) & (sup >= 0.6), score, -1e9)
    if np.max(score) <= -1e8:
        return center_r, center_c
    idx = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(r0 + idx[0]), int(c0 + idx[1])


def extract_shrine_features_and_patch(
    dtm: np.ndarray,
    chm: np.ndarray,
    rho_gnd: np.ndarray,
    r: int,
    c: int,
    dx: float = 0.5,
    return_patch: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract 30 physical shrine morphology features + upslope-aligned 64x64 m (128x128) 5-channel patch.

    Note: grid row 0 is at y0 (south), row increases northward (+Y), col increases eastward (+X).
    """
    ny, nx = dtm.shape
    half_win = int(round(36.0 / dx))  # 72 px = 36 m radius needed for rotated 64x64 m patch
    if r < half_win or r >= ny - half_win or c < half_win or c >= nx - half_win:
        return None, None

    # Check minimum ground support in core 12 m disk
    yy_l, xx_l = np.mgrid[-16:17, -16:17] * dx
    core_mask = (xx_l**2 + yy_l**2) <= 6.0**2
    core_rho = rho_gnd[r - 16 : r + 17, c - 16 : c + 17][core_mask]
    if float((core_rho >= 0.5).mean()) < 0.55:
        return None, None

    # Estimate ambient 32 m hillslope gradient (annulus 12 m .. 30 m so the pad itself doesn't bias the slope)
    rad32 = int(round(32.0 / dx))
    wy, wx = np.mgrid[-rad32 : rad32 + 1, -rad32 : rad32 + 1] * dx
    rr_d = np.hypot(wx, wy)
    ann = (rr_d >= 11.0) & (rr_d <= 30.0) & (rho_gnd[r - rad32 : r + rad32 + 1, c - rad32 : c + rad32 + 1] >= 0.5)
    if int(ann.sum()) < 80:
        return None, None

    z_win = dtm[r - rad32 : r + rad32 + 1, c - rad32 : c + rad32 + 1].astype(np.float64)
    A_bg = np.column_stack([
        np.ones(ann.sum()),
        wx[ann],
        wy[ann],
        wx[ann] ** 2,
        wx[ann] * wy[ann],
        wy[ann] ** 2,
    ])
    coef_bg, *_ = np.linalg.lstsq(A_bg, z_win[ann], rcond=None)
    gx_bg, gy_bg = float(coef_bg[1]), float(coef_bg[2])
    grad_norm = math.hypot(gx_bg, gy_bg)
    bg_slope_deg = math.degrees(math.atan(grad_norm))

    # Upslope unit vector (+v points straight upslope; +u points right/across-slope)
    if grad_norm > 1e-4:
        vx, vy = gx_bg / grad_norm, gy_bg / grad_norm
    else:
        vx, vy = 0.0, 1.0  # default North if completely flat
    ux, uy = vy, -vx

    # Sample upslope-aligned 64x64 m grid (128x128 at 0.5 m) centered at (c, r)
    n_p = 64  # -31.75 .. +31.75 m -> 128 px
    grid_1d = (np.arange(2 * n_p, dtype=np.float64) - (n_p - 0.5)) * dx
    v_grid, u_grid = np.meshgrid(grid_1d, grid_1d, indexing="ij")  # row = v (upslope), col = u (across)
    sample_x = c + (u_grid * ux + v_grid * vx) / dx
    sample_y = r + (u_grid * uy + v_grid * vy) / dx
    coords = np.array([sample_y, sample_x])

    dtm_rot = map_coordinates(dtm, coords, order=1, mode="nearest").astype(np.float32)
    chm_rot = map_coordinates(chm, coords, order=1, mode="nearest").astype(np.float32)
    rho_rot = map_coordinates(rho_gnd, coords, order=0, mode="nearest").astype(np.float32)

    # Smooth quadratic background in rotated (u, v) coordinates fitted on annulus 11..30 m
    r_rot = np.hypot(u_grid, v_grid)
    ann_rot = (r_rot >= 11.0) & (r_rot <= 30.0) & (rho_rot >= 0.5)
    if int(ann_rot.sum()) < 60:
        return None, None
    X_rot = np.column_stack([
        np.ones(ann_rot.sum()),
        u_grid[ann_rot],
        v_grid[ann_rot],
        u_grid[ann_rot] ** 2,
        u_grid[ann_rot] * v_grid[ann_rot],
        v_grid[ann_rot] ** 2,
    ])
    c_rot, *_ = np.linalg.lstsq(X_rot, dtm_rot[ann_rot], rcond=None)
    bg_surf = (
        c_rot[0]
        + c_rot[1] * u_grid
        + c_rot[2] * v_grid
        + c_rot[3] * (u_grid**2)
        + c_rot[4] * (u_grid * v_grid)
        + c_rot[5] * (v_grid**2)
    ).astype(np.float32)
    res_rot = dtm_rot - bg_surf  # Cut (<0 upslope) and fill (>0 downslope) residual!

    # Spur convexity (across-slope 2nd derivative: negative c_rot[3] means convex ridge/spur nose!)
    spur_convexity_m = float(-c_rot[3] * 100.0)  # relief drop over 10 m laterally
    long_concavity_m = float(c_rot[5] * 100.0)

    # Local slope in rotated frame
    gy_r, gx_r = np.gradient(gaussian_filter(dtm_rot, 1.0), dx)
    slope_rot_deg = np.degrees(np.arctan(np.hypot(gx_r, gy_r))).astype(np.float32)
    lrm_rot = (dtm_rot - gaussian_filter(dtm_rot, sigma=10.0 / dx)).astype(np.float32)

    # Multi-scale rectangular pad search vs circular disk search
    best_rect_r2 = -1.0
    best_w, best_d = 10.0, 10.0
    best_tread_rms = 1.0
    best_pad_slope = 45.0
    eval_disk = r_rot <= 18.0
    sse_null = float(np.sum((dtm_rot[eval_disk] - bg_surf[eval_disk]) ** 2)) + 1e-6

    for w_m, d_m in ((7.0, 7.0), (10.0, 9.0), (14.0, 12.0), (18.0, 15.0), (24.0, 18.0)):
        in_box = (np.abs(u_grid) <= w_m / 2.0) & (np.abs(v_grid) <= d_m / 2.0)
        # Soft ramp 2 m transition around rectangle for cut-and-fill scarp
        du = np.maximum(0.0, np.abs(u_grid) - w_m / 2.0)
        dv = np.maximum(0.0, np.abs(v_grid) - d_m / 2.0)
        w_rect = np.clip(1.0 - np.hypot(du, dv) / 2.5, 0.0, 1.0)[eval_disk]
        # Fit flattened terrace inside rectangle: offset + cancelled slope
        D_mat = np.column_stack([w_rect, w_rect * u_grid[eval_disk], w_rect * v_grid[eval_disk]])
        beta, *_ = np.linalg.lstsq(D_mat, res_rot[eval_disk], rcond=None)
        sse_rect = float(np.sum((res_rot[eval_disk] - D_mat @ beta) ** 2))
        r2 = max(0.0, 1.0 - sse_rect / sse_null)
        if r2 > best_rect_r2:
            best_rect_r2 = r2
            best_w, best_d = w_m, d_m
            # Fit plane purely on interior of pad (excluding rear 25% where honden plinth may sit!)
            court = (np.abs(u_grid) <= 0.42 * w_m) & (v_grid >= -0.42 * d_m) & (v_grid <= 0.20 * d_m)
            if int(court.sum()) >= 12:
                P_c = np.column_stack([np.ones(court.sum()), u_grid[court], v_grid[court]])
                b_c, *_ = np.linalg.lstsq(P_c, dtm_rot[court], rcond=None)
                best_pad_slope = math.degrees(math.atan(math.hypot(float(b_c[1]), float(b_c[2]))))
                best_tread_rms = float(np.sqrt(np.mean((dtm_rot[court] - P_c @ b_c) ** 2)))

    # Compare circular disk R^2 at equivalent area
    eq_rad = math.sqrt(best_w * best_d / math.pi)
    w_disk = np.clip(1.0 - np.maximum(0.0, r_rot - eq_rad) / 2.5, 0.0, 1.0)[eval_disk]
    D_disk = np.column_stack([w_disk, w_disk * u_grid[eval_disk], w_disk * v_grid[eval_disk]])
    b_disk, *_ = np.linalg.lstsq(D_disk, res_rot[eval_disk], rcond=None)
    disk_r2 = max(0.0, 1.0 - float(np.sum((res_rot[eval_disk] - D_disk @ b_disk) ** 2)) / sse_null)
    rect_over_disk_gain = best_rect_r2 - disk_r2

    # Cut & fill heights and upslope/downslope retaining wall (ishigaki) scarp slopes
    up_band = (np.abs(u_grid) <= best_w * 0.45) & (v_grid >= best_d * 0.35) & (v_grid <= best_d * 0.5 + 3.5)
    dn_band = (np.abs(u_grid) <= best_w * 0.45) & (v_grid <= -best_d * 0.35) & (v_grid >= -best_d * 0.5 - 3.5)
    cut_height_m = float(max(0.0, -np.percentile(res_rot[up_band], 15))) if up_band.any() else 0.0
    fill_height_m = float(max(0.0, np.percentile(res_rot[dn_band], 85))) if dn_band.any() else 0.0
    upslope_scarp_p90_deg = float(np.percentile(slope_rot_deg[up_band], 90)) if up_band.any() else 0.0
    downslope_scarp_p90_deg = float(np.percentile(slope_rot_deg[dn_band], 90)) if dn_band.any() else 0.0

    # Rear honden plinth (kidan) step: rear-center box vs front/mid haiden court
    court_box = (np.abs(u_grid) <= min(4.5, 0.4 * best_w)) & (v_grid >= -0.35 * best_d) & (v_grid <= 0.10 * best_d)
    plinth_box = (np.abs(u_grid) <= min(3.0, 0.32 * best_w)) & (v_grid > 0.15 * best_d) & (v_grid <= 0.48 * best_d)
    if court_box.any() and plinth_box.any():
        court_med = float(np.median(dtm_rot[court_box]))
        plinth_p75 = float(np.percentile(dtm_rot[plinth_box], 75))
        rear_plinth_step_m = plinth_p75 - court_med
        denom = float(np.std(dtm_rot[court_box])) + 0.10
        rear_plinth_tstat = rear_plinth_step_m / denom
    else:
        rear_plinth_step_m, rear_plinth_tstat = 0.0, 0.0

    # Axial Sando / Stone-Stair (ishidan) approach chute detection:
    # Probe radial rays in the downslope / lateral-downslope sector (-150 deg .. -30 deg in (u, v) where -90 deg = straight downslope -v)
    best_sando_snr = -5.0
    best_sando_r2 = 0.0
    best_sando_grade = 0.0
    best_sando_align = 0.0
    start_r = 0.45 * best_d
    s_vals = np.linspace(start_r, min(28.0, start_r + 18.0), 28)
    for deg in range(-155, -24, 10):
        rad = math.radians(deg)
        du_dir, dv_dir = math.cos(rad), math.sin(rad)  # -90 deg -> (0, -1) straight downslope
        pu_dir, pv_dir = -dv_dir, du_dir
        # Sample centerline vs left/right shoulders (+/- 3.5 m)
        yc = (n_p - 0.5) + (s_vals * dv_dir) / dx
        xc = (n_p - 0.5) + (s_vals * du_dir) / dx
        yl = yc + (3.5 * pv_dir) / dx
        xl = xc + (3.5 * pu_dir) / dx
        yr = yc - (3.5 * pv_dir) / dx
        xr = xc - (3.5 * pu_dir) / dx
        zc = map_coordinates(dtm_rot, [yc, xc], order=1, mode="nearest")
        zl = map_coordinates(dtm_rot, [yl, xl], order=1, mode="nearest")
        zr = map_coordinates(dtm_rot, [yr, xr], order=1, mode="nearest")
        # Sando stair ramp has linear longitudinal profile + crisp lateral shoulder contrast (either sunken stair slot or raised stone causeway)
        A_s = np.column_stack([np.ones_like(s_vals), s_vals])
        b_s, *_ = np.linalg.lstsq(A_s, zc, rcond=None)
        z_fit = A_s @ b_s
        ss_tot = float(np.sum((zc - np.mean(zc)) ** 2)) + 1e-6
        r2_ramp = max(0.0, 1.0 - float(np.sum((zc - z_fit) ** 2)) / ss_tot)
        grade_deg = math.degrees(math.atan(max(0.0, -float(b_s[1]))))  # positive when descending outward
        lateral_contrast = 0.5 * (zl + zr) - zc
        snr = float(np.mean(np.abs(lateral_contrast)) / (np.std(zc - z_fit) + 0.12)) * r2_ramp
        if snr > best_sando_snr:
            best_sando_snr = snr
            best_sando_r2 = r2_ramp
            best_sando_grade = grade_deg
            best_sando_align = abs(math.sin(rad))  # 1.0 = straight down fall line (-90 deg), 0.0 = contour track

    # Sacred grove (Chinju-no-mori) canopy height signature
    in_20m = r_rot <= 20.0
    ring_25_32m = (r_rot >= 22.0) & (r_rot <= 31.5)
    pad_mask = (np.abs(u_grid) <= 0.5 * best_w) & (np.abs(v_grid) <= 0.5 * best_d)
    rim_mask = (r_rot > 0.55 * max(best_w, best_d)) & (r_rot <= 0.55 * max(best_w, best_d) + 8.0)
    chm_p95_20m = float(np.percentile(chm_rot[in_20m], 95))
    chm_grove_prominence_m = chm_p95_20m - float(np.median(chm_rot[ring_25_32m]))
    chm_court_gap_m = float(np.mean(chm_rot[rim_mask]) - np.mean(chm_rot[pad_mask])) if rim_mask.any() else 0.0

    phi_10, psi_10 = _local_openness_10m(dtm, r, c, dx=dx)
    openness_diff_10m = 0.5 * (phi_10 - psi_10)

    rho_pad = rho_rot[pad_mask]
    rho_gnd_pad_mean = float(np.mean(rho_pad))
    rho_gnd_pad_min = float(np.percentile(rho_pad, 10))
    flattening_ratio = best_pad_slope / max(bg_slope_deg, 2.0)

    feats = np.array([
        bg_slope_deg,
        best_pad_slope,
        flattening_ratio,
        best_w,
        best_d,
        best_w * best_d,
        best_rect_r2,
        disk_r2,
        rect_over_disk_gain,
        best_tread_rms,
        cut_height_m,
        fill_height_m,
        upslope_scarp_p90_deg,
        downslope_scarp_p90_deg,
        rear_plinth_step_m,
        rear_plinth_tstat,
        best_sando_snr,
        best_sando_r2,
        best_sando_grade,
        best_sando_align,
        spur_convexity_m,
        long_concavity_m,
        float(lrm_rot[n_p, n_p]),
        openness_diff_10m,
        phi_10,
        chm_p95_20m,
        chm_grove_prominence_m,
        chm_court_gap_m,
        rho_gnd_pad_mean,
        rho_gnd_pad_min,
    ], dtype=np.float32)

    patch = None
    if return_patch:
        # 5-channel 64x64 m (downsampled 2x to 64x64 @ 1.0 m for compact memory & fast 2D CNN / template matching)
        s2 = ( slice(0, 128, 2), slice(0, 128, 2) )
        patch = np.stack([
            np.clip(res_rot[s2], -5.0, 5.0),
            np.clip(lrm_rot[s2], -3.0, 3.0),
            np.clip(slope_rot_deg[s2] / 45.0, 0.0, 1.5),
            np.clip(chm_rot[s2] / 35.0, 0.0, 1.5),
            np.clip(rho_rot[s2] / 10.0, 0.0, 1.5),
        ], axis=0).astype(np.float16)

    return feats, patch
