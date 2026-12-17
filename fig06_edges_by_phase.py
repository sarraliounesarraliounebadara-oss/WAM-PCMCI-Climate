#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 7 : reconfiguration des réseaux par phase de mousson (onset / core / retreat) et par secteur."""
import argparse
from wam_common import *
from wam_networks import *

PH = [("onset", "Onset (1 Jun–15 Jul)"), ("core", "Core (16 Jul–2 Sep)"), ("retreat", "Retreat (3–30 Sep)")]
SEC = [("GUINEA", "Guinean coast"), ("SAHEL", "Sahel"), ("SAHARA", "Saharan transition")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", required=True, help="dossier des links_* par phase (pcmci_phases)")
    ap.add_argument("--min-val", type=float, default=0.10, help="|corr. partielle| minimale affichée"); ap.add_argument("--out", default="resultats"); ap.add_argument("--method", default="pcmciplus")
    a = ap.parse_args()
    plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    fig, axs = plt.subplots(3, 3, figsize=(15, 10.5)); fig.subplots_adjust(hspace=0.12, wspace=0.04, top=0.92, bottom=0.07)
    rows = []
    L = "abcdefghi"
    for i, (sec, sl) in enumerate(SEC):
        for j, (ph, pl) in enumerate(PH):
            o = oriented(read_links(a.links, sec, ph, a.method), a.min_val); ax = axs[i, j]
            n = len(collapse(o)) if len(o) else 0
            draw_network(ax, o, f"{sl} – {pl}" if i == 0 else f"{sl}", small=True)
            if i == 0:
                pass
            ax.text(0.99, 0.02, f"{n} edges", transform=ax.transAxes, ha="right", fontsize=7, color="0.3")
            if len(o):
                c = collapse(o).drop(columns="lags"); c.insert(0, "phase", ph); c.insert(0, "sector", sec); rows.append(c)
    for i in range(3):
        for j in range(3):
            axs[i, j].set_title(f"({L[3*i+j]}) {SEC[i][1]} – {PH[j][1]}", fontsize=8.5, loc="left", pad=2)
    axs[2, 1].legend(handles=legend_network(axs[2, 1]), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle("Reconfiguration of the causal networks across monsoon phases (PCMCI+, FDR q < 0.05, |partial corr.| ≥ 0.10; edge width ∝ |partial corr.|; numbers = lag in days)", fontsize=10.5)
    save_fig(fig, fig_dir, "Fig06_unused_network_view")
    if rows:
        pd.concat(rows).to_csv(os.path.join(csv_dir, "Fig06_edges_by_phase.csv"), index=False)


if __name__ == "__main__":
    main()
