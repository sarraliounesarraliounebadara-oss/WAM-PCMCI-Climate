#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig04_hypothesis_matrix.py -- hypothèses a priori sous forme de matrice source x cible (même format que la Figure 5).
Aucune donnée requise.   Usage : python3 fig04_hypothesis_matrix.py --out resultats"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="resultats"); a = ap.parse_args(); os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
VARS = ["ATL3", "PGRAD", "U850", "V850", "IVTCONV", "OLR", "PR"]
# (source, cible, signe attendu, retard attendu, type)   type : lag = décalé, same = même jour (symétrique), fb = rétroaction
# Signes : PGRAD plus élevé = gradient plus faible ; OLR plus bas = convection plus intense.
H = [("ATL3", "PGRAD", "+", "weeks", "lag"), ("PGRAD", "V850", "−", "1–2 d", "lag"), ("V850", "IVTCONV", "+", "1–2 d", "lag"),
     ("IVTCONV", "OLR", "−", "1–2 d", "lag"), ("IVTCONV", "PR", "+", "1–2 d", "lag"), ("OLR", "PR", "−", "0", "same"),
     ("OLR", "V850", "−", "1–2 d", "fb")]
plt.rcParams.update({"font.size": 9.5})
fig, ax = plt.subplots(figsize=(7.4, 6.6), constrained_layout=True)
n = len(VARS); ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect("equal")
for i in range(n):
    for j in range(n):
        ax.add_patch(Rectangle((j, i), 1, 1, fc="#f3f3f3" if i == j else "white", ec="0.85", lw=0.6))
FC = {"+": "#f4b79a", "−": "#9ecae1"}
for s, t, sg, lg, ty in H:
    i, j = VARS.index(s), VARS.index(t)
    for (ii, jj) in [(i, j)] + ([(j, i)] if ty == "same" else []):
        ax.add_patch(Rectangle((jj, ii), 1, 1, fc=FC[sg], ec="0.25", lw=0.9, ls=(0, (2, 1.5)) if ty == "fb" else "-"))
        ax.text(jj + 0.5, ii + 0.40, sg, ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(jj + 0.5, ii + 0.74, ("τ = " + lg + (" d" if lg == "0" else "")) if lg != "weeks" else "τ = weeks", ha="center", va="center", fontsize=8)
ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels(VARS, rotation=45, ha="left"); ax.xaxis.tick_top()
ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels(VARS); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel("Target (effect)"); ax.xaxis.set_label_position("top"); ax.set_ylabel("Source (cause)")
ax.text(0, n + 0.45, "+ / −: expected sign of the effect; τ: expected lag. Same-day link (τ = 0) shown symmetric.\nDashed outline: latent-heating feedback of convection on the circulation. U850: no a priori link specified.\nPGRAD = heat-low minus Gulf of Guinea pressure (more negative = stronger gradient); lower OLR = more intense convection.",
        fontsize=8.2, va="top", ha="left")
os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
for e in ("png", "pdf"):
    fig.savefig(os.path.join(a.out, "figures", f"Fig04_hypothesis_matrix.{e}"), dpi=200, bbox_inches="tight")
print("figure écrite :", os.path.join(a.out, "figures", "Fig04_hypothesis_matrix"))
