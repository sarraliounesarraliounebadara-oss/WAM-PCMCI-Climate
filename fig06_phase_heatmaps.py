#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig06_phase_heatmaps.py -- force des liens PCMCI+ par phase de mousson et par secteur (remplace les réseaux par phase).
Une ligne par lien, une colonne par phase ; couleur = corrélation partielle, case vide = lien non détecté dans la phase.
Entrée : Fig06_edges_by_phase.csv.   Usage : python3 fig06_phase_heatmaps.py --data resultats/donnees --out resultats"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def find_csv(name, root):
    import glob
    for c in (os.path.join(root, name), name):
        if os.path.isfile(c): return c
    for base in (root, "resultats", "resultats_corrige", "."):
        h = sorted(glob.glob(os.path.join(base, "**", name), recursive=True))
        if h: print("lecture :", h[0]); return h[0]
    raise SystemExit(f"{name} introuvable : indiquez le dossier avec --data")
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="resultats/donnees"); ap.add_argument("--out", default="resultats"); a = ap.parse_args(); os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
ORDER = ["ATL3", "PGRAD", "U850", "V850", "IVTCONV", "OLR", "PR"]
PH = [("onset", "Onset\n1 Jun–15 Jul"), ("core", "Core\n16 Jul–2 Sep"), ("retreat", "Retreat\n3–30 Sep")]
SECT = [("GUINEA", "Guinean coast (4–10°N)"), ("SAHEL", "Sahel (10–18°N)"), ("SAHARA", "Saharan transition (18–25°N)")]
D = pd.read_csv(find_csv("Fig06_edges_by_phase.csv", a.data))
def label(r):
    if r["lag"] == 0:
        x, y = sorted((r["source"], r["target"]), key=ORDER.index)
        return f"{x} — {y}"
    return f"{r['source']} → {r['target']} (τ = {int(r['lag'])} d)"
D["link"] = D.apply(label, axis=1)
cmap = plt.get_cmap("RdBu_r"); norm = plt.Normalize(-0.6, 0.6)
plt.rcParams.update({"font.size": 9})
nrow = {s: D[D.sector == s]["link"].nunique() for s, _ in SECT}
fig, axs = plt.subplots(1, 3, figsize=(15.5, 0.36 * max(nrow.values()) + 2.6), gridspec_kw={"height_ratios": [1]}, constrained_layout=True)
for ax, (sec, ttl), L in zip(axs, SECT, "abc"):
    ttl = f"({L}) {ttl}"
    d = D[D.sector == sec]
    piv = d.pivot_table(index="link", columns="phase", values="val", aggfunc="first")
    piv = piv.reindex(columns=[p for p, _ in PH])
    order = piv.abs().mean(axis=1).sort_values(ascending=False).index   # le plus fort en haut
    piv = piv.loc[order]; nr = len(piv)
    ax.set_xlim(0, 3); ax.set_ylim(max(nrow.values()), 0)
    for i, (lk, row) in enumerate(piv.iterrows()):
        for j, p in enumerate([p for p, _ in PH]):
            v = row[p]
            if np.isnan(v):
                ax.add_patch(Rectangle((j, i), 1, 1, fc="white", ec="0.85", lw=0.6)); ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", color="0.7")
            else:
                ax.add_patch(Rectangle((j, i), 1, 1, fc=cmap(norm(v)), ec="0.3", lw=0.7))
                ax.text(j + 0.5, i + 0.5, f"{v:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8.8, fontweight="bold",
                        color="white" if abs(v) > 0.32 else "black")
    ax.set_xticks(np.arange(3) + 0.5); ax.set_xticklabels([t for _, t in PH], fontsize=8.8); ax.xaxis.tick_top()
    ax.set_yticks(np.arange(nr) + 0.5); ax.set_yticklabels(piv.index, fontsize=8.8)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(ttl, fontsize=10.5, loc="left", pad=36)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(sm, ax=axs.ravel().tolist(), orientation="horizontal", shrink=0.35, pad=0.02, extend="both").set_label(
    'Partial correlation (PCMCI+; "A — B": same-day link, "A → B": lagged link; –: not detected in the phase)')
os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
for e in ("png", "pdf"):
    fig.savefig(os.path.join(a.out, "figures", f"Fig06_phase_heatmaps.{e}"), dpi=200, bbox_inches="tight")
print("figure écrite :", os.path.join(a.out, "figures", "Fig06_phase_heatmaps"))
