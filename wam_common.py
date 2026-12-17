# -*- coding: utf-8 -*-
"""wam_common.py -- fonctions partagées par les scripts de figures (même dossier que 01_prepare_indices.py).

Les constantes (secteurs, boîtes SST, boîtes de pression, noms de fichiers) sont LUES dans 01_prepare_indices.py
pour garantir que les figures montrent exactement ce qui est calculé.
"""
import importlib.util, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SECTOR_LABEL = {"GUINEA": "Guinean coast", "SAHEL": "Sahel", "SAHARA": "Saharan transition"}
SECTOR_COL = {"GUINEA": "#1b9e77", "SAHEL": "#d95f02", "SAHARA": "#7570b3"}      # palette Dark2 (daltonisme-compatible)
SST_COL = {"ATL3": "#08519c", "GOGN": "#3182bd", "NATL": "#6baed6"}


def load_cfg():
    spec = importlib.util.spec_from_file_location("prep01", os.path.join(HERE, "01_prepare_indices.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                         "figure.dpi": 120, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    return plt


def out_dirs(out):
    fig_dir, csv_dir = os.path.join(out, "figures"), os.path.join(out, "donnees")
    os.makedirs(fig_dir, exist_ok=True); os.makedirs(csv_dir, exist_ok=True)
    return fig_dir, csv_dir


def save_fig(fig, fig_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), bbox_inches="tight")
    print(f"figure écrite : {os.path.join(fig_dir, name)}.png / .pdf")


_geo_warned = [False]


def add_geo(ax, lw=0.6):
    """Côtes et frontières (Natural Earth, téléchargé au 1er usage). Échec silencieux si pas de réseau."""
    if os.environ.get("NO_GEO") == "1":
        return
    try:
        import cartopy.feature as cf
        ax.coastlines(resolution="50m", linewidth=lw, color="0.15")
        ax.add_feature(cf.BORDERS.with_scale("50m"), linewidth=0.3, edgecolor="0.35", linestyle="-")
    except Exception as e:
        if not _geo_warned[0]:
            warnings.warn(f"côtes/frontières indisponibles ({type(e).__name__}) : figure produite sans fond géographique")
            _geo_warned[0] = True


def panel_letter(ax, letter, x=0.01, y=0.985, **kw):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), **kw)
