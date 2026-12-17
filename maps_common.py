# -*- coding: utf-8 -*-
"""maps_common.py -- fonctions partagées par les scripts de cartes (Figures 7 à 9).
À placer dans le même dossier que wam_common.py et 01_prepare_indices.py."""
import os
import numpy as np, xarray as xr

NDAYS = 122
L0, L1 = -18.0, 15.0
PHASES = {"onset": ("Onset (1 Jun–15 Jul)", 0, 45), "core": ("Core (16 Jul–2 Sep)", 45, 94), "retreat": ("Retreat (3–30 Sep)", 94, 122)}
SECT = {"GUINEA": ("Guinean coast", "#1b9e77", 4, 10), "SAHEL": ("Sahel", "#d95f02", 10, 18), "SAHARA": ("Saharan transition", "#7570b3", 18, 25)}


def setup_mpl():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "figure.dpi": 120, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
    return plt


def new_axes(plt, nrows, ncols, figsize, **kw):
    """Grille d'axes ; cartopy si disponible (sinon axes simples). Renvoie fig, axs, tr (kwargs transform), geo."""
    try:
        import cartopy.crs as ccrs
        proj = ccrs.PlateCarree()
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, subplot_kw=dict(projection=proj), squeeze=False, **kw)
        return fig, axs, dict(transform=proj), True
    except Exception:
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kw)
        return fig, axs, {}, False


def decorate(ax, geo, left=True, bottom=True):
    if geo:
        import cartopy.feature as cf, cartopy.crs as ccrs
        try:
            if os.environ.get("NO_GEO") == "1":
                raise RuntimeError("NO_GEO")
            ax.coastlines(resolution="50m", linewidth=0.6, color="0.15")
            ax.add_feature(cf.BORDERS.with_scale("50m"), linewidth=0.3, edgecolor="0.35")
        except Exception:
            pass
        ax.set_extent([L0, L1, 4, 25], crs=ccrs.PlateCarree())
        gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="0.6", linestyle=":")
        gl.top_labels = False; gl.right_labels = False; gl.left_labels = left; gl.bottom_labels = bottom
    else:
        ax.set_xlim(L0, L1); ax.set_ylim(4, 25)


def sector_lines(ax, tr):
    for lat in (10, 18):
        ax.plot([L0, L1], [lat, lat], color="k", lw=0.8, ls="--", **tr)


def box(ax, tr, lat0, lat1, lon0, lon1, **kw):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fill=False, **kw, **tr))


def quiv(ax, tr, lon, lat, U, V, step=6):
    LON, LAT = np.meshgrid(lon, lat)
    scale = float(np.nanpercentile(np.hypot(U, V), 95)) * 9          # flèche typique = 1/9 de la largeur de la carte
    return ax.quiver(LON[::step, ::step], LAT[::step, ::step], U[::step, ::step], V[::step, ::step], color="0.15",
                     scale=scale, width=0.0025, headwidth=3.5, zorder=4, **tr)


def save_fig(plt, fig, out, name):
    fd = os.path.join(out, "figures"); os.makedirs(fd, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(fd, f"{name}.{e}"), bbox_inches="tight")
    plt.close(fig); print("figure écrite :", os.path.join(fd, name))


def load_cache(out):
    import glob
    fs = sorted(glob.glob(os.path.join(out, "cache", "gridded_[0-9][0-9][0-9][0-9].nc")))
    if not fs:
        raise SystemExit(f"Cache absent ({out}/cache).\nLancez d'abord :  python3 02b_build_gridded_cache.py --data DONNEES --ivt-file ERA5_IVT_1985_2014_JJAS.nc --out {out}")
    return Cache(fs)


class Cache:
    """Lit les fichiers annuels, une variable à la fois (mémoire minimale, pas de dask)."""
    def __init__(self, files):
        self.files = files; self._mem = {}
        with xr.open_dataset(files[0]) as d0:
            self.latitude = d0["latitude"]; self.longitude = d0["longitude"]
            self.vars = list(d0.data_vars)

    def __getitem__(self, k):
        if k not in self._mem:
            parts = []
            for f in self.files:
                with xr.open_dataset(f) as d:
                    parts.append(d[k].load())
            self._mem[k] = xr.concat(parts, dim="time")
        return self._mem[k]


def std_anom(Y, poly=4):
    """Anomalies : retire le cycle saisonnier (polynôme de degré `poly` en jour de saison, toutes années). Y : (T, ...).
    Calcul par blocs de colonnes, sortie float32 (faible mémoire)."""
    T = Y.shape[0]; dos = np.tile(np.arange(NDAYS), T // NDAYS); x = (dos - dos.mean()) / dos.std()
    X = np.vander(x, poly + 1); P = np.linalg.pinv(X); sh = Y.shape[1:]
    Y2 = Y.reshape(T, -1); out = np.empty(Y2.shape, dtype="float32")
    for a in range(0, Y2.shape[1], 2000):
        blk = np.nan_to_num(np.asarray(Y2[:, a:a + 2000], dtype="float64"))
        out[:, a:a + 2000] = blk - X @ (P @ blk)
    return out.reshape((T,) + sh)


def corr_map(idx, F, lag=0):
    """corr(idx_t, F_{t-lag}) dans chaque été (F précède idx de `lag` jours). idx : (T,), F : (T, lat, lon)."""
    ny = idx.shape[0] // NDAYS
    I = idx.reshape(ny, NDAYS); G = F.reshape(ny, NDAYS, *F.shape[1:])
    x = I[:, lag:]; y = G[:, :NDAYS - lag]
    x = x - x.mean(); y = y - y.mean(axis=(0, 1), keepdims=True)
    num = np.einsum("ys,yslk->lk", x, y)
    den = np.sqrt((x ** 2).sum()) * np.sqrt((y ** 2).sum(axis=(0, 1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den
