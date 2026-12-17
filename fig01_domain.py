#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig01_domain.py -- Figure 1 : domaine d'étude, secteurs latitudinaux, boîtes SST et boîtes de gradient de pression.
Prérequis : 00_make_climatologies.py (cache CHIRPS).
Usage : python3 fig01_domain.py --out resultats
"""
import argparse, os
import numpy as np, pandas as pd, xarray as xr
from matplotlib.patches import Rectangle
from wam_common import *


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="resultats")
    a = ap.parse_args()
    need = os.path.join(a.out, "cache", "clim_chirps.nc")
    if not os.path.exists(need):
        raise SystemExit(f"Cache absent ({need}).\nLancez d'abord :  python3 00_make_climatologies.py --data . --out {a.out} --years 1985 2014")
    cfg = load_cfg(); plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    pr = xr.open_dataset(os.path.join(a.out, "cache", "clim_chirps.nc"))["pr"]
    L0, L1 = cfg.LON_MIN, cfg.LON_MAX

    try:
        import cartopy.crs as ccrs
        proj = ccrs.PlateCarree()
        fig = plt.figure(figsize=(8.2, 5.4)); ax = fig.add_subplot(111, projection=proj)
        kw = dict(transform=proj)
        ax.set_extent([-34, L1 + 2, -5, 27], crs=proj)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.6", alpha=0.7, linestyle=":")
        gl.top_labels = False; gl.right_labels = False
    except Exception:
        fig, ax = plt.subplots(figsize=(8.2, 5.4)); kw = {}
        ax.set_xlim(-34, L1 + 2); ax.set_ylim(-5, 27); ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")

    m = ax.pcolormesh(pr.longitude, pr.latitude, pr.values, cmap="Blues", vmin=0, vmax=10, shading="auto", alpha=0.85, **kw)
    add_geo(ax)
    cb = fig.colorbar(m, ax=ax, orientation="horizontal", pad=0.07, fraction=0.045, extend="max")
    cb.set_label("JJAS mean precipitation, CHIRPS 1985–2014 (mm day$^{-1}$)")

    rows = []
    # secteurs
    for s, (la0, la1) in cfg.SECTORS.items():
        ax.add_patch(Rectangle((L0, la0), L1 - L0, la1 - la0, fill=False, ec=SECTOR_COL[s], lw=2.2, **kw))
        ax.text((L0 + L1) / 2, (la0 + la1) / 2, SECTOR_LABEL[s], color=SECTOR_COL[s], ha="center", va="center", fontweight="bold",
                fontsize=11, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2.0), zorder=6, **kw)
        sub = pr.sel(latitude=slice(min(la0, la1), max(la0, la1)))
        rows.append(dict(item=f"sector {s}", lat_min=la0, lat_max=la1, lon_min=L0, lon_max=L1,
                         mean_JJAS_rain_mm_day=float(sub.mean(skipna=True))))
    # boîtes SST
    for k, b in cfg.SST_BOXES.items():
        if k != "ATL3":      # seule la boîte ATL3 est utilisée dans les réseaux
            continue
        la0, la1, lo0, lo1 = b
        ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=True, fc=SST_COL.get(k, "C0"), alpha=0.25,
                               ec=SST_COL.get(k, "C0"), lw=1.5, **kw))
        ax.text(lo0 + 0.6, la0 + 0.4, f"SST {k}", ha="left", va="bottom", fontsize=7.5, color="k", **kw)
        rows.append(dict(item=f"SST box {k}", lat_min=la0, lat_max=la1, lon_min=lo0, lon_max=lo1, mean_JJAS_rain_mm_day=np.nan))
    # boîtes du gradient de pression
    hl = cfg.HEATLOW_BOX; gg = cfg.GOG_BOX
    d = 0.3   # boîtes de pression légèrement rentrées pour ne pas masquer le contour des secteurs
    ax.add_patch(Rectangle((hl[2] + d, hl[0] + d), hl[3] - hl[2] - 2 * d, hl[1] - hl[0] - 2 * d, fill=False, ec="firebrick", lw=1.4, ls="--", **kw))
    ax.add_patch(Rectangle((gg[2] + d, gg[0] + d), gg[3] - gg[2] - 2 * d, gg[1] - gg[0] - 2 * d, fill=False, ec="navy", lw=1.4, ls="--", **kw))
    ax.text(L0 + 0.7, hl[0] + 0.7, "Saharan heat low\n(MSLP, land only)", color="firebrick", fontsize=7.5, va="bottom", **kw)
    ax.text(L0 + 0.7, gg[0] + 0.7, "Gulf of Guinea\n(MSLP, ocean only)", color="navy", fontsize=7.5, va="bottom", **kw)
    rows += [dict(item="heat-low box (PGRAD)", lat_min=hl[0], lat_max=hl[1], lon_min=hl[2], lon_max=hl[3], mean_JJAS_rain_mm_day=np.nan),
             dict(item="Gulf of Guinea box (PGRAD)", lat_min=gg[0], lat_max=gg[1], lon_min=gg[2], lon_max=gg[3], mean_JJAS_rain_mm_day=np.nan)]
    save_fig(fig, fig_dir, "Fig01_domain")
    pd.DataFrame(rows).to_csv(os.path.join(csv_dir, "Fig01_boxes_and_sector_rain.csv"), index=False)


if __name__ == "__main__":
    main()
