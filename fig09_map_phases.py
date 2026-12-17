#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig09_map_phases.py -- Figure 9 du manuscrit : cartes par phase (installation / cœur / retrait).
Ligne 1 : pluie + IVT ; ligne 2 : OLR NOAA + isobares MSLP (ERA5) ; ligne 3 : OLR ERA5 + isobares MSLP (ERA5).
Prérequis : 02b_build_gridded_cache.py.
Usage : python3 fig09_map_phases.py --out resultats [--noaa OLR_NOAA_WestAfrica_JJAS_1985-2014.nc] [--palette fig2|orig]
  --palette fig2 (défaut) : OLR bas = bleu, 200-320 W m-2 (comme la Figure 2) ; orig : ancienne palette (rouge = OLR bas, 200-300)."""
import argparse
from maps_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="resultats")
ap.add_argument("--noaa", default="OLR_NOAA_WestAfrica_JJAS_1985-2014.nc")
ap.add_argument("--palette", default="fig2", choices=["fig2", "orig"]); a = ap.parse_args()
import xarray as xr
plt = setup_mpl(); ds = load_cache(a.out); lat, lon = ds.latitude.values, ds.longitude.values
ny = len(ds.files)
def phmean(k, s, e):
    return ds[k].values.reshape(ny, NDAYS, *ds[k].shape[1:])[:, s:e].mean(axis=(0, 1))
# OLR NOAA (observations satellitaires) : meme grille 0,25 deg et memes jours JJAS que le cache
_nd = xr.open_dataset(a.noaa)["olr"]
_nd = _nd.rename({c: {"lat": "latitude", "lon": "longitude"}.get(c, c) for c in _nd.dims})
_nd = _nd.transpose("time", "latitude", "longitude").interp(latitude=lat, longitude=lon)
NOAA = _nd.values.astype("float32")
if NOAA.shape[0] != ny * NDAYS:
    raise SystemExit(f"OLR NOAA : {NOAA.shape[0]} jours, attendu {ny * NDAYS} ({ny} etes x {NDAYS} jours)")
def phmean_noaa(s, e):
    return np.nanmean(NOAA.reshape(ny, NDAYS, *NOAA.shape[1:])[:, s:e], axis=(0, 1))
CMAP, VMIN, VMAX = ("RdYlBu_r", 200, 320) if a.palette == "fig2" else ("RdYlBu", 200, 300)
def smooth(F, n=5):
    """moyenne glissante n x n (réduit le bruit pixel de la divergence ; bords : valeurs conservées)."""
    try:
        from scipy.ndimage import uniform_filter
        return uniform_filter(F, size=n, mode="nearest")
    except Exception:
        k = n // 2; P = np.pad(F, k, mode="edge"); out = np.zeros_like(F)
        for i in range(n):
            for j in range(n):
                out += P[i:i + F.shape[0], j:j + F.shape[1]]
        return out / n ** 2
fig, axs, tr, geo = new_axes(plt, 3, 3, (14, 11.2), constrained_layout=True)
for j, (ph, (ttl, s, e)) in enumerate(PHASES.items()):
    ax = axs[0, j]
    m1 = ax.pcolormesh(lon, lat, phmean("PR", s, e), cmap="YlGnBu", vmin=0, vmax=12, shading="auto", **tr)
    quiv(ax, tr, lon, lat, phmean("IVTU", s, e), phmean("IVTV", s, e))
    decorate(ax, geo, left=(j == 0), bottom=False); sector_lines(ax, tr); ax.set_title(f"({'abc'[j]}) {ttl}", loc="left")
    ax = axs[1, j]
    m2 = ax.pcolormesh(lon, lat, phmean_noaa(s, e), cmap=CMAP, vmin=VMIN, vmax=VMAX, shading="auto", **tr)
    cs = ax.contour(lon, lat, phmean("MSL", s, e), levels=np.arange(1000, 1030, 2), colors="0.15", linewidths=0.8, **tr)   # isobares ERA5 (identiques a la ligne 3)
    ax.clabel(cs, fmt="%d", fontsize=7)
    decorate(ax, geo, left=(j == 0), bottom=False); sector_lines(ax, tr); ax.set_title(f"({'def'[j]}) {ttl} - NOAA OLR, ERA5 MSLP", loc="left")
    ax = axs[2, j]
    ax.pcolormesh(lon, lat, phmean("OLR", s, e), cmap=CMAP, vmin=VMIN, vmax=VMAX, shading="auto", **tr)
    cs = ax.contour(lon, lat, phmean("MSL", s, e), levels=np.arange(1000, 1030, 2), colors="0.15", linewidths=0.8, **tr)
    ax.clabel(cs, fmt="%d", fontsize=7)
    decorate(ax, geo, left=(j == 0)); sector_lines(ax, tr); ax.set_title(f"({'ghi'[j]}) {ttl} - ERA5", loc="left")
fig.colorbar(m1, ax=axs[0, :].tolist(), orientation="vertical", shrink=0.8, pad=0.01, extend="max").set_label("Precipitation (mm day$^{-1}$)\narrows: IVT")
fig.colorbar(m2, ax=axs[1:, :].ravel().tolist(), orientation="vertical", shrink=0.8, pad=0.01, extend="both").set_label("OLR (W m$^{-2}$)\ncontours: ERA5 MSLP (hPa)")
save_fig(plt, fig, a.out, "Fig09_map_phases")
