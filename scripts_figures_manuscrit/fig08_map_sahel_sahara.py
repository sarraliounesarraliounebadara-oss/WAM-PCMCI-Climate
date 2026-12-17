#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig08_map_sahel_sahara.py -- Figure 8 du manuscrit : Sahel (ligne 1) et transition saharienne (ligne 2), mêmes cartes de corrélation que la Fig. 7.
Usage : python3 fig08_map_sahel_sahara.py --out resultats --indir resultats/causal [--noaa OLR_NOAA_WestAfrica_JJAS_1985-2014.nc]"""
import argparse
from maps_common import *
from corr_panels import prepare, row, n_panels, write_stats

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="resultats"); ap.add_argument("--indir", default="resultats/causal")
ap.add_argument("--noaa", default="OLR_NOAA_WestAfrica_JJAS_1985-2014.nc"); a = ap.parse_args()
plt = setup_mpl(); lon, lat, idx, A = prepare(a.out, a.indir, a.noaa)
DROP = ("PGRAD",)                     # le panneau PGRAD-U850 est commun aux secteurs : il figure en Fig 7e
nc = n_panels(A, drop=DROP)
fig, axs, tr, geo = new_axes(plt, 2, nc, (4.2 * nc, 8.4), constrained_layout=True)     # 2 lignes (Sahel, Sahara) x nc colonnes
tags1, tags2 = "abcdefgh"[:nc], "abcdefgh"[nc:2 * nc]
lf = [(k == 0) for k in range(nc)]      # étiquettes de latitude sur la 1re colonne seulement
row(axs[0], tr, geo, "SAHEL", tags1, lon, lat, idx, A, lefts=lf, prefix="Sahel | ", drop=DROP)
m = row(axs[1], tr, geo, "SAHARA", tags2, lon, lat, idx, A, lefts=lf, prefix="Saharan | ", drop=DROP)
fig.colorbar(m, ax=axs.ravel().tolist(), orientation="horizontal", pad=0.02, shrink=0.4, extend="both").set_label("Correlation of daily anomalies")
save_fig(plt, fig, a.out, "Fig08_map_sahel_sahara")
write_stats(a.out)
