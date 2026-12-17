#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig05_causal_matrices.py -- matrices de liens causaux PCMCI+ par secteur (remplace les réseaux nœuds-flèches).
Lignes = source, colonnes = cible. Couleur = corrélation partielle ; lien décalé : valeur + retard ; lien sans décalage : cellule symétrique.
Entrées : un dossier contenant Fig05_edges_guinea.csv, Fig05_edges_sahel.csv, Fig05_edges_sahara.csv, Fig10_pathways_whole_season.csv
Usage : python3 fig05_causal_matrices.py --data resultats/donnees --out resultats"""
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
VARS = ["ATL3", "PGRAD", "U850", "V850", "IVTCONV", "OLR", "PR"]
SECT = [("GUINEA", "Fig05_edges_guinea.csv", "Guinean coast (4–10°N)"), ("SAHEL", "Fig05_edges_sahel.csv", "Sahel (10–18°N)"),
        ("SAHARA", "Fig05_edges_sahara.csv", "Saharan transition (18–25°N)")]
boot = pd.read_csv(find_csv("Fig10_pathways_whole_season.csv", a.data))
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8})
fig, axs = plt.subplots(1, 3, figsize=(17, 6.2), constrained_layout=True)
cmap = plt.get_cmap("RdBu_r"); norm = plt.Normalize(-0.6, 0.6)
n = len(VARS)
for ax, (sec, fn, ttl), L in zip(axs, SECT, "abc"):
    ttl = f"({L}) {ttl}"
    E = pd.read_csv(find_csv(fn, a.data))
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect("equal")
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((j, i), 1, 1, fc="#f3f3f3" if i == j else "white", ec="0.85", lw=0.6))
    cells = {}; seen = set()
    for _, r in E.iterrows():
        i, j = VARS.index(r["source"]), VARS.index(r["target"])
        if r["lag"] == 0:
            key = frozenset((r["source"], r["target"]))
            if key in seen: continue
            seen.add(key)
        bb = boot[(boot.sector == sec) & (boot.source == r["source"]) & (boot.target == r["target"]) & (boot.lag == r["lag"])]
        weak = (len(bb) > 0) and (float(bb["boot_freq"].iloc[0]) < 0.70)
        for (ii, jj) in [(i, j)] + ([(j, i)] if r["lag"] == 0 else []):
            cells.setdefault((ii, jj), []).append((float(r["val"]), int(r["lag"]), weak))
    for (ii, jj), lst in cells.items():
        lst = sorted(lst, key=lambda t: t[1]); k = len(lst); h = 1.0 / k
        for m, (val, lag, weak) in enumerate(lst):
            y0 = ii + m * h
            ax.add_patch(Rectangle((jj, y0), 1, h, fc=cmap(norm(val)), ec="0.3", lw=0.8, hatch="////" if weak else None))
            col = "white" if abs(val) > 0.32 else "black"
            vs = f"{val:+.2f}".replace("-", "−")
            if k == 1:
                ax.text(jj + 0.5, y0 + (0.40 if lag > 0 else 0.5), vs, ha="center", va="center", fontsize=8.5, color=col, fontweight="bold")
                if lag > 0:
                    ax.text(jj + 0.5, y0 + 0.72, f"τ = {lag} d", ha="center", va="center", fontsize=7.5, color=col)
            else:
                ax.text(jj + 0.5, y0 + h / 2, vs + (f"  τ={lag}" if lag > 0 else ""), ha="center", va="center", fontsize=6.3, color=col, fontweight="bold")
    ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels(VARS, rotation=45, ha="left", fontsize=8.5); ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels(VARS, fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(ttl, fontsize=10.5, pad=34, loc="left")
    if sec == "GUINEA":
        ax.set_ylabel("Source (cause)"); ax.xaxis.set_label_position("top"); 
    ax.set_xlabel("Target (effect)", labelpad=6); ax.xaxis.set_label_position("top")
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=axs.ravel().tolist(), orientation="horizontal", shrink=0.35, pad=0.03, extend="both")
cb.set_label("Partial correlation (PCMCI+; same-day links shown symmetric, lagged links from row to column; hatched: bootstrap frequency < 70 %)")
os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
for e in ("png", "pdf"):
    fig.savefig(os.path.join(a.out, "figures", f"Fig05_causal_matrices.{e}"), dpi=200, bbox_inches="tight")
print("figure écrite :", os.path.join(a.out, "figures", "Fig05_causal_matrices"))
