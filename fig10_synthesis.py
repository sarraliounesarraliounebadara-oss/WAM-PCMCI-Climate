#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 10 : synthèse des voies causales et de leurs retards.
(a) force (corrélation partielle au retard le plus fort) par voie et par secteur, saison entière ; * = fréquence bootstrap >= seuil
(b) retards de ces mêmes voies, par secteur et par phase.
Les liens contemporains (lag 0) sont regroupés en paires non orientées « A — B » (PCMCI+ n'oriente pas de façon stable à lag 0) ;
les liens retardés (>= 1 j) restent orientés « A → B »."""
import argparse
from wam_common import *
from wam_networks import *

MARK = {"onset": "^", "core": "s", "retreat": "v"}
PH_LAB = {"onset": "Onset", "core": "Core", "retreat": "Retreat"}
SECS = ["GUINEA", "SAHEL", "SAHARA"]


def canon(c):
    """lag 0 -> paire non orientée (ordre fixe de VARS) ; dédoublonne en gardant le lien le plus fort."""
    if len(c) == 0:
        return c.assign(k=[])
    rows = []
    for r in c.itertuples():
        a, b, k = r.source, r.target, "dir"
        if r.lag == 0:
            k = "und"
            if VARS.index(a) > VARS.index(b):
                a, b = b, a
        rows.append(dict(source=a, target=b, k=k, lag=r.lag, val=r.val))
    d = pd.DataFrame(rows)
    return d.loc[d.groupby(["source", "target", "k"]).val.apply(lambda x: x.abs().idxmax())].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", required=True, help="links saison entière (pcmci)")
    ap.add_argument("--links-phases", required=True, help="links par phase (pcmci_phases)")
    ap.add_argument("--boot-dir", default=None); ap.add_argument("--boot-thr", type=float, default=0.7)
    ap.add_argument("--min-sectors", type=int, default=1, help="n. min. de secteurs où la voie est significative pour figurer")
    ap.add_argument("--max-paths", type=int, default=20)
    ap.add_argument("--min-val", type=float, default=0.10, help="|corr. partielle| minimale")
    ap.add_argument("--out", default="resultats"); ap.add_argument("--method", default="pcmciplus")
    a = ap.parse_args()
    plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    E = {s: canon(collapse(oriented(read_links(a.links, s, "all", a.method), a.min_val))) for s in SECS}
    B = {s: (read_boot(a.boot_dir, s, "all", a.method) if a.boot_dir else None) for s in SECS}
    count = {}
    for s in SECS:
        for r in E[s].itertuples():
            count.setdefault((r.source, r.target, r.k), set()).add(s)

    def get(df, key):
        m = df[(df.source == key[0]) & (df.target == key[1]) & (df.k == key[2])] if len(df) else df
        return m.iloc[0] if len(m) else None
    paths = [k for k, v in count.items() if len(v) >= a.min_sectors]
    paths.sort(key=lambda k: (-len(count[k]), -np.mean([abs(get(E[s], k).val) for s in count[k]])))
    paths = paths[:a.max_paths]
    n = len(paths)
    ylab = [f"{FLAT[p]} {'—' if k == 'und' else '→'} {FLAT[q]}" for p, q, k in paths]

    fig = plt.figure(figsize=(13, 0.42 * n + 2.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 0.045], wspace=0.08, hspace=0.28)
    ax = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1], sharey=ax); cax = fig.add_subplot(gs[1, 0])
    M = np.full((n, 3), np.nan); T = [[""] * 3 for _ in range(n)]; star = np.zeros((n, 3), bool); rows = []
    for i, key in enumerate(paths):
        for j, s in enumerate(SECS):
            r = get(E[s], key)
            if r is None:
                continue
            M[i, j] = r.val; T[i][j] = f"{int(r.lag)}"
            rob = np.nan
            if B[s] is not None:
                bb = B[s][(B[s].lag == r.lag) & (((B[s].source == key[0]) & (B[s].target == key[1])) |
                                                  ((B[s].source == key[1]) & (B[s].target == key[0]) & (r.lag == 0)))]
                rob = bb.boot_freq.max() if len(bb) else 0.0
                star[i, j] = rob >= a.boot_thr
            rows.append(dict(sector=s, source=key[0], target=key[1], kind=key[2], lag=int(r.lag), val=r.val, boot_freq=rob))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    for i in range(n):
        for j in range(3):
            if T[i][j]:
                ax.text(j, i, T[i][j] + ("*" if star[i, j] else ""), ha="center", va="center", fontsize=8.5,
                        fontweight="bold" if star[i, j] else "normal", color="k" if abs(M[i, j]) < 0.33 else "w")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Guinean\ncoast", "Sahel", "Saharan\ntransition"])
    ax.set_yticks(range(n)); ax.set_yticklabels(ylab, fontsize=8.5)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True); ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("Partial correlation (strongest lag)", fontsize=8)
    ax.set_title("(a) Whole season: strength and lag (days)" +
                 ("\n* bootstrap frequency ≥ %.0f%%" % (100 * a.boot_thr) if a.boot_dir else ""), fontsize=9.5, loc="left")
    # (b)
    rows_b = []
    off = {"onset": -0.27, "core": 0.0, "retreat": 0.27}
    for i, key in enumerate(paths):
        for s in SECS:
            for ph in ("onset", "core", "retreat"):
                c = canon(collapse(oriented(read_links(a.links_phases, s, ph, a.method), a.min_val)))
                r = get(c, key)
                if r is not None:
                    ax2.plot(r.lag + (SECS.index(s) - 1) * 0.12, i + off[ph], MARK[ph], color=SECTOR_COL[s], ms=5.5, mec="k", mew=0.3)
                    rows_b.append(dict(sector=s, phase=ph, source=key[0], target=key[1], kind=key[2], lag=int(r.lag), val=r.val))
    for i in range(n):
        ax2.axhline(i + 0.5, color="0.9", lw=0.6)
    mx = max([r["lag"] for r in rows_b] + [4]); ax2.set_xlim(-0.8, mx + 1.2); ax2.set_ylim(n - 0.5, -0.5)
    ax2.set_xlabel("Lag of the strongest link (days)"); ax2.grid(axis="x", color="0.92", lw=0.5)
    plt.setp(ax2.get_yticklabels(), visible=False); ax2.tick_params(axis="y", length=0)
    ax2.set_title("(b) Delays by sector and monsoon phase", fontsize=9.5, loc="left")
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], marker="o", color="w", mfc=SECTOR_COL[s], mec="k", ms=7, label=SECTOR_LABEL[s]) for s in SECS]
    h += [Line2D([0], [0], marker=MARK[p], color="w", mfc="0.75", mec="k", ms=7, label=PH_LAB[p]) for p in ("onset", "core", "retreat")]
    ax2.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle("Synthesis of the causal pathways and their delays across the climatic gradient "
                 "(PCMCI+, FDR q < 0.05, |partial corr.| ≥ %.2f; “—” = lag-0 association, “→” = lagged link)" % a.min_val, fontsize=10.5, y=0.99)
    save_fig(fig, fig_dir, "Fig10_synthesis_pathways")
    pd.DataFrame(rows).to_csv(os.path.join(csv_dir, "Fig10_pathways_whole_season.csv"), index=False)
    pd.DataFrame(rows_b).to_csv(os.path.join(csv_dir, "Fig10_pathways_by_phase.csv"), index=False)


if __name__ == "__main__":
    main()
