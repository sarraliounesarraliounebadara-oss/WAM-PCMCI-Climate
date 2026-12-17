#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 6 : réseaux causaux du Sahel et de la transition saharienne (PCMCI+, saison entière)."""
import argparse
from wam_common import *
from wam_networks import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", required=True); ap.add_argument("--boot-dir", default=None)
    ap.add_argument("--min-val", type=float, default=0.1, help="|corr. partielle| minimale affichée"); ap.add_argument("--out", default="resultats"); ap.add_argument("--method", default="pcmciplus")
    a = ap.parse_args()
    plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    fig = plt.figure(figsize=(13, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.5, wspace=0.28)
    for r, (sec, lt) in enumerate((("SAHEL", "Sahel (10–18°N)"), ("SAHARA", "Saharan transition (18–25°N)"))):
        o = oriented(read_links(a.links, sec, "all", a.method), a.min_val)
        b = read_boot(a.boot_dir, sec, "all", a.method) if a.boot_dir else None
        ax = fig.add_subplot(gs[r, 0]); draw_network(ax, o, f"({'ab'[r]}) {lt}", boot=b)
        ax2 = fig.add_subplot(gs[r, 1]); im = lag_heatmap(ax2, o)
        ax2.set_title(f"({'cd'[r]}) Significant links by lag", fontsize=10, loc="left")
        if im is not None:
            cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.02); cb.set_label("Partial correlation", fontsize=8)
        if r == 1:
            ax.legend(handles=legend_network(ax, boot=b is not None), loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7, frameon=False)
        collapse(o).drop(columns="lags").to_csv(os.path.join(csv_dir, f"Fig05_edges_{sec.lower()}.csv"), index=False)
    fig.suptitle("Causal networks of the Sahel and the Saharan transition (PCMCI+, FDR q < 0.05, |partial corr.| ≥ 0.10; numbers on edges = lag in days)", fontsize=10.5, y=0.96)
    save_fig(fig, fig_dir, "Fig05_unused_network_sahel_sahara")


if __name__ == "__main__":
    main()
