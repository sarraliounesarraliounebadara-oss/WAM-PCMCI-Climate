#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig02_climatology.py -- Figure 2 : climatologie JJAS (a) précipitations, (b) vent à 850 hPa + jet d'est africain (u700),
(c) OLR NOAA, (d) OLR ERA5 (mêmes échelles pour (c) et (d)).
Prérequis : 00_make_climatologies.py.   Usage : python3 fig02_climatology.py --out resultats [--noaa OLR_NOAA_WestAfrica_JJAS_1985-2014.nc]
"""
import argparse, os
import numpy as np, pandas as pd, xarray as xr
from wam_common import *


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="resultats")
    ap.add_argument("--noaa", default="OLR_NOAA_WestAfrica_JJAS_1985-2014.nc")
    a = ap.parse_args()
    need = os.path.join(a.out, "cache", "clim_chirps.nc")
    if not os.path.exists(need):
        raise SystemExit(f"Cache absent ({need}).\nLancez d'abord :  python3 00_make_climatologies.py --data . --out {a.out} --years 1985 2014")
    cfg = load_cfg(); plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    pr = xr.open_dataset(os.path.join(a.out, "cache", "clim_chirps.nc"))["pr"]
    e5 = xr.open_dataset(os.path.join(a.out, "cache", "clim_era5.nc"))
    # climatologie JJAS 1985-2014 de l'OLR NOAA (observations satellitaires), mise en cache
    cn = os.path.join(a.out, "cache", "clim_olr_noaa.nc")
    if not os.path.exists(cn):
        d = xr.open_dataset(a.noaa)["olr"]
        d = d.rename({c: {"lat": "latitude", "lon": "longitude"}.get(c, c) for c in d.dims})
        d = d.sel(time=(d.time.dt.month.isin([6, 7, 8, 9])) & (d.time.dt.year >= 1985) & (d.time.dt.year <= 2014))
        d.mean("time").astype("float32").to_dataset(name="olr").to_netcdf(cn)
    noaa = xr.open_dataset(cn)["olr"]
    L0, L1 = cfg.LON_MIN, cfg.LON_MAX
    try:
        import cartopy.crs as ccrs
        proj = ccrs.PlateCarree(); sp = dict(projection=proj); kw = dict(transform=proj); geo = True
    except Exception:
        sp = {}; kw = {}; geo = False
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 9.6), subplot_kw=sp, constrained_layout=True)
    axs = axs.ravel()   # ordre : (a) (b) / (c) (d)

    # masque du relief : 850 hPa sous le sol (pression de surface moyenne < 850 hPa) -> valeurs extrapolées par ERA5
    if "sp" in e5:
        below = (e5["sp"] < 850.0)
        for k in ("u850", "v850"):
            e5[k] = e5[k].where(~below)
        e5["u700"] = e5["u700"].where(~(e5["sp"] < 700.0))
        mask_txt = "grey: 850 hPa below ground"
    elif "orog_m" in e5:
        below = (e5["orog_m"] > 1500.0)             # 850 hPa ~ 1450-1600 m : approximation du masque par l'altitude
        for k in ("u850", "v850"):
            e5[k] = e5[k].where(~below)
        mask_txt = "grey: terrain above ~1500 m (850 hPa below ground)"
    else:
        below = None; mask_txt = None
        print("ATTENTION : pas de pression de surface dans le cache -> relief non masqué (voir 00_make_climatologies.py --only-sp)")
    spd = np.hypot(e5.u850, e5.v850)
    panels = [("a", "Precipitation (CHIRPS)", pr, "YlGnBu", 0, 12, "mm day$^{-1}$", "max"),
              ("b", "850 hPa wind and 700 hPa easterly jet", spd, "Greens", 0, 10, "m s$^{-1}$ (850 hPa speed)", "max"),
              ("c", "Outgoing longwave radiation (NOAA)", noaa, "RdYlBu_r", 200, 320, "W m$^{-2}$", "both"),
              ("d", "Outgoing longwave radiation (ERA5)", e5.olr, "RdYlBu_r", 200, 320, "W m$^{-2}$", "both")]
    for ax, (let, title, fld, cmap, vmin, vmax, lab, ext) in zip(axs, panels):
        m = ax.pcolormesh(fld.longitude, fld.latitude, fld.values, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", **kw)
        add_geo(ax)
        for lat in (10, 18):
            ax.plot([L0, L1], [lat, lat], color="k", lw=0.9, ls="--", **kw)
        if geo:
            ax.set_extent([L0, L1, 4, 25], crs=proj)
            gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="0.6", linestyle=":")
            gl.top_labels = False; gl.right_labels = False
        else:
            ax.set_xlim(L0, L1); ax.set_ylim(4, 25)
        ax.set_title(title)
        cb_ = fig.colorbar(m, ax=ax, orientation="horizontal", pad=0.04, shrink=0.9, extend=ext); cb_.set_label(lab)
        if let == "b":
            cbc = cb_
        panel_letter(ax, let)
    # (b) : lignes de courant 850 hPa + contours de u700 (AEJ : u < 0)
    ax = axs[1]
    if below is not None:
        ax.pcolormesh(below.longitude, below.latitude, np.where(below.values, 1.0, np.nan), cmap="Greys", vmin=0, vmax=2.5,
                      shading="auto", zorder=1, **kw)
    lon, lat = e5.longitude.values, e5.latitude.values
    if lat[0] > lat[-1]:
        u, v = e5.u850.values[::-1], e5.v850.values[::-1]; u7 = e5.u700.values[::-1]; la = lat[::-1]
    else:
        u, v, u7, la = e5.u850.values, e5.v850.values, e5.u700.values, lat
    u = np.ma.masked_invalid(u); v = np.ma.masked_invalid(v)
    ax.streamplot(lon, la, u, v, color="0.2", density=0.9, linewidth=0.6, arrowsize=0.8, zorder=3, **kw)
    cs = ax.contour(lon, la, np.ma.masked_invalid(u7), levels=[-10, -8, -6], colors="firebrick", linewidths=1.8, zorder=4, **kw)
    ax.clabel(cs, fmt="%d", fontsize=7.5, inline=True)
    txt = "red: u$_{700}$ = −6, −8, −10 m s$^{-1}$ (African easterly jet)" + (f"\n{mask_txt}" if mask_txt else "")
    cbc.set_label("m s$^{-1}$ (850 hPa speed)\n" + txt, fontsize=7.5)
    save_fig(fig, fig_dir, "Fig02_climatology")

    rows = []
    land = pr.notnull()
    print("grille CHIRPS vs ERA5 : decalage max lat %.3f, lon %.3f deg ; points terre CHIRPS : %d" % (
        float(abs(land.latitude.sortby("latitude").values[:5] - e5.latitude.sortby("latitude").values[:5]).max()),
        float(abs(land.longitude.values[:5] - e5.longitude.values[:5]).max()), int(land.sum())))
    for s, (la0, la1) in cfg.SECTORS.items():
        sl = dict(latitude=slice(min(la0, la1), max(la0, la1)))
        def sm(f):
            # moyennes sur les points de terre uniquement (masque = points valides de CHIRPS), comme dans les indices du réseau
            f = f.sortby("latitude")
            # masque terre ramene sur la grille de f (plus proche voisin, sans tolerance : la grille CHIRPS peut etre decalee d'une demi-maille, 0.125 deg, par rapport a ERA5)
            m = land.sortby("latitude").reindex(latitude=f.latitude, longitude=f.longitude, method="nearest")
            m = m.fillna(False).astype(bool)
            if int(m.sum()) == 0:
                print("ATTENTION : masque terre vide. CHIRPS lat/lon :", float(pr.latitude[0]), float(pr.longitude[0]), "| champ lat/lon :", float(f.latitude[0]), float(f.longitude[0]))
            f = f.where(m).sel(**sl)
            w = np.cos(np.deg2rad(f.latitude)); return float(f.weighted(w).mean(skipna=True))
        rows.append(dict(sector=s, rain_mm_day=sm(pr), olr_Wm2=sm(e5.olr), olr_noaa_Wm2=sm(noaa), u850=sm(e5.u850), v850=sm(e5.v850), u700=sm(e5.u700)))
    pd.DataFrame(rows).to_csv(os.path.join(csv_dir, "Fig02_sector_means.csv"), index=False)


if __name__ == "__main__":
    main()
