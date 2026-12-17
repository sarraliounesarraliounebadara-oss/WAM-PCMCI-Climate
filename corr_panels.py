# -*- coding: utf-8 -*-
"""corr_panels.py -- panneaux de corrélation communs aux Figures 7 et 8 du manuscrit (anciens scripts fig5/fig6).
L'OLR NOAA (observation satellitaire) est ajouté à côté de l'OLR ERA5, même traitement (anomalies, corrélation, lag 0)."""
import os
import numpy as np, pandas as pd
from maps_common import *

PANELS_ALL = [("PR", "OLR_NOAA", 0, "PR – OLR NOAA (lag 0)"), ("PR", "OLR", 0, "PR – OLR ERA5 (lag 0)"),
              ("PR", "IVTCONV", 0, "PR – moisture convergence (lag 0)"),
              ("PR", "V850", 1, "PR – V850 (V850 leads by 1 d)"), ("PGRAD", "U850", 0, "PGRAD – U850 (lag 0)")]
STATS = []


def load_noaa(path, lon, lat, n_expected):
    """OLR NOAA 0,25° JJAS 1985-2014, interpolé sur la grille du cache (même procédé que la Fig. 9), année par année (faible mémoire)."""
    import xarray as xr
    d = xr.open_dataset(path)["olr"]
    d = d.rename({c: {"lat": "latitude", "lon": "longitude"}.get(c, c) for c in d.dims})
    d = d.transpose("time", "latitude", "longitude")
    if d.sizes["time"] != n_expected:
        raise SystemExit(f"OLR NOAA : {d.sizes['time']} jours, attendu {n_expected}")
    F = np.empty((n_expected, len(lat), len(lon)), dtype="float32")
    for a in range(0, n_expected, NDAYS):
        F[a:a + NDAYS] = d.isel(time=slice(a, a + NDAYS)).interp(latitude=lat, longitude=lon).values.astype("float32")
    d.close()
    return F


def corr_map_light(idx, F, lag=0, step=16):
    """Même résultat que corr_map (maps_common), calculé par bandes de latitude pour limiter la mémoire."""
    ny = idx.shape[0] // NDAYS
    x = idx.reshape(ny, NDAYS)[:, lag:]; x = x - x.mean(); sx = np.sqrt((x ** 2).sum())
    G = F.reshape(ny, NDAYS, *F.shape[1:]); out = np.empty(F.shape[1:], dtype="float64")
    for a in range(0, F.shape[1], step):
        y = G[:, :NDAYS - lag, a:a + step].astype("float64"); y = y - y.mean(axis=(0, 1), keepdims=True)
        num = np.einsum("ys,yslk->lk", x, y); den = sx * np.sqrt((y ** 2).sum(axis=(0, 1)))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:a + step] = num / den
    return out


def prepare(out, indir, noaa=None):
    ds = load_cache(out)
    idx = pd.read_csv(os.path.join(indir, "indices_daily_anom.csv"), parse_dates=["date"]).set_index("date")
    import gc
    A = {}
    for k in ("OLR", "IVTCONV", "V850", "U850"):
        A[k] = std_anom(ds[k].values); ds._mem.pop(k, None); gc.collect()      # libère le champ brut
    lon, lat = ds.longitude.values, ds.latitude.values
    if noaa and os.path.exists(noaa):
        _f = load_noaa(noaa, lon, lat, A["OLR"].shape[0]); A["OLR_NOAA"] = std_anom(_f); del _f; gc.collect()
        print("OLR NOAA ajouté depuis", noaa)
    else:
        print("ATTENTION : fichier OLR NOAA introuvable (", noaa, ") : figure sans panneau NOAA")
    return lon, lat, idx, A


def n_panels(A, drop=()):
    return sum(1 for p in PANELS_ALL if p[1] in A and p[0] not in drop)


def row(axs_row, tr, geo, sec, tags, lon, lat, idx, A, ncol=3, lefts=None, prefix="", drop=()):
    nm, col, la0, la1 = SECT[sec]
    panels = [p for p in PANELS_ALL if p[1] in A and p[0] not in drop]
    maps = {}
    for j, (ivar, fvar, lag, ttl) in enumerate(panels):
        ax = axs_row[j]
        s = idx[f"{sec}__{ivar}"] if ivar != "PGRAD" else idx["COMMON__PGRAD"]
        r = corr_map_light(s.values.astype("float64"), A[fvar], lag)
        maps[fvar] = r
        m = ax.pcolormesh(lon, lat, r, cmap="RdBu_r", vmin=-0.6, vmax=0.6, shading="auto", **tr)
        decorate(ax, geo, left=(lefts[j] if lefts is not None else j % ncol == 0)); sector_lines(ax, tr); box(ax, tr, la0, la1, L0, L1, ec=col, lw=2.0)
        ax.set_title(f"({tags[j]}) {prefix}{ttl}", loc="left", fontsize=8.5)
    if "OLR_NOAA" in maps:                                   # comparaison chiffrée ERA5 / NOAA
        a, b = maps["OLR"], maps["OLR_NOAA"]
        ok = np.isfinite(a) & np.isfinite(b)
        inbox = ((lat >= la0) & (lat <= la1))[:, None] & np.ones(a.shape, bool)
        both = ok & inbox
        STATS.append(dict(sector=sec, pattern_corr_map=float(np.corrcoef(a[ok], b[ok])[0, 1]),
                          mean_r_in_sector_ERA5=float(a[both].mean()), mean_r_in_sector_NOAA=float(b[both].mean()),
                          min_r_ERA5=float(np.nanmin(a)), min_r_NOAA=float(np.nanmin(b))))
    return m


def write_stats(out):
    if STATS:
        d = os.path.join(out, "donnees"); os.makedirs(d, exist_ok=True)
        df = pd.DataFrame(STATS); p = os.path.join(d, "Fig7_8_OLR_ERA5_vs_NOAA_corr.csv"); df.to_csv(p, index=False)
        print(df.round(3).to_string(index=False)); print("écrit :", p)
