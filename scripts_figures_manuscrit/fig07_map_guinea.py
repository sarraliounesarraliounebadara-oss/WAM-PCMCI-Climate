#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig07_map_guinea.py -- Figure 7 du manuscrit : côte guinéenne, cartes de corrélation (anomalies quotidiennes) entre l'indice du secteur et
OLR NOAA, OLR ERA5, convergence d'humidité, V850 (+1 j) ; et PGRAD vs U850. Prérequis : 02b_build_gridded_cache.py et 01_prepare_indices.py.
Usage : python3 fig07_map_guinea.py --out resultats --indir resultats/causal [--noaa OLR_NOAA_WestAfrica_JJAS_1985-2014.nc]"""
import argparse
from maps_common import *
from corr_panels import prepare, row, n_panels, write_stats

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="resultats"); ap.add_argument("--indir", default="resultats/causal")
ap.add_argument("--noaa", default="OLR_NOAA_WestAfrica_JJAS_1985-2014.nc"); a = ap.parse_args()
plt = setup_mpl(); lon, lat, idx, A = prepare(a.out, a.indir, a.noaa)
nc = n_panels(A)
fig, axs, tr, geo = new_axes(plt, 2, 3, (12.5, 7.4), constrained_layout=True)      # 2 lignes x 3 colonnes
flat = axs.ravel()
for ax in flat[nc:]: ax.set_visible(False)
m = row(flat[:nc], tr, geo, "GUINEA", "abcde", lon, lat, idx, A, ncol=3)
fig.colorbar(m, ax=axs.ravel().tolist(), orientation="horizontal", pad=0.04, shrink=0.4, extend="both").set_label("Correlation of daily anomalies")
save_fig(plt, fig, a.out, "Fig07_map_guinea")
write_stats(a.out)
