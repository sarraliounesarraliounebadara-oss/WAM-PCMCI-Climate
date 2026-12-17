#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5 : réseau causal de la côte guinéenne (PCMCI+, saison entière).
Usage : python3 fig5_network_guinea.py --links resultats_corrige/pcmci --out resultats [--boot-dir resultats_corrige/pcmci_boot]"""
import argparse
from wam_common import *
from wam_networks import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", required=True, help="dossier des links_*.csv (saison entière)")
    ap.add_argument("--boot-dir", default=None, help="dossier des robustness_*.csv (optionnel)")
    ap.add_argument("--min-val", type=float, default=0.1, help="|corr. partielle| minimale affichée"); ap.add_argument("--out", default="resultats"); ap.add_argument("--method", default="pcmciplus")
    a = ap.parse_args()
    plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    o = oriented(read_links(a.links, "GUINEA", "all", a.method), a.min_val)
    b = read_boot(a.boot_dir, "GUINEA", "all", a.method) if a.boot_dir else None
    fig = plt.figure(figsize=(12, 5.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0]); draw_network(ax, o, "(a) Guinean coast (4–10°N) – JJAS 1985–2014", boot=b)
    ax.legend(handles=legend_network(ax, boot=b is not None), loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7, frameon=False)
    ax2 = fig.add_subplot(gs[1]); im = lag_heatmap(ax2, o)
    if im is not None:
        cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.02); cb.set_label("Partial correlation", fontsize=8)
    ax2.set_title("(b) Significant links by lag", fontsize=10, loc="left")
    fig.suptitle("Causal network of the Guinean-coast monsoon (PCMCI+, FDR q < 0.05, |partial corr.| ≥ 0.10; numbers on edges = lag in days of the strongest link)",
                 fontsize=10, y=1.0)
    save_fig(fig, fig_dir, "Fig05_unused_network_guinea")
    collapse(o).drop(columns="lags").to_csv(os.path.join(csv_dir, "Fig05_edges_guinea.csv"), index=False)


if __name__ == "__main__":
    main()
