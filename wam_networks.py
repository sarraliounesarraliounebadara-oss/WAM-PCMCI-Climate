# -*- coding: utf-8 -*-
"""wam_networks.py -- lecture des links_*.csv de 02_run_pcmci.py et dessin des réseaux (Figures 5-8)."""
import os
import numpy as np, pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

VARS = ["SST_ATL3", "PGRAD", "U850", "V850", "IVTCONV", "OLR", "PR"]
LABEL = {"SST_ATL3": "SST\nATL3", "PGRAD": "PGRAD", "U850": "U850", "V850": "V850",
         "IVTCONV": "IVT\nconv.", "OLR": "OLR", "PR": "PR"}
FLAT = {"SST_ATL3": "SST ATL3", "PGRAD": "PGRAD", "U850": "U850", "V850": "V850", "IVTCONV": "IVTCONV", "OLR": "OLR", "PR": "PR"}
POS = {"SST_ATL3": (0.0, 3.0), "PGRAD": (0.0, 0.5), "U850": (3.0, 0.2), "V850": (3.0, 2.8),
       "IVTCONV": (6.0, 1.5), "OLR": (9.0, 2.8), "PR": (9.0, 0.2)}
LAYER_COL = {"SST_ATL3": "#c6dbef", "PGRAD": "#c6dbef", "U850": "#c7e9c0", "V850": "#c7e9c0",
             "IVTCONV": "#fdd0a2", "OLR": "#dadaeb", "PR": "#dadaeb"}
POS_COL, NEG_COL = "#b2182b", "#2166ac"


def read_links(d, sector, phase, method="pcmciplus"):
    f = os.path.join(d, f"links_{sector}_{phase}_{method}.csv")
    return pd.read_csv(f) if os.path.exists(f) else None


def read_boot(d, sector, phase, method="pcmciplus"):
    f = os.path.join(d, f"robustness_{sector}_{phase}_{method}.csv")
    return pd.read_csv(f) if os.path.exists(f) else None


def oriented(df, min_val=0.0):
    """Significant cross-variable links with orientation resolved (returns source, target, lag, val, kind)
    kind: 'dir' (arrow) or 'und' (lag-0 unresolved / circle-circle)."""
    if df is None:
        return pd.DataFrame(columns=["source", "target", "lag", "val", "kind"])
    s = df[df.significant & (df.source != df.target) & (df.val.abs() >= min_val)].copy()
    rows = []
    for r in s.itertuples():
        a, b, kind = r.source, r.target, "dir"
        if r.lag == 0:
            g = str(r.graph)
            if g == "<--":
                a, b = b, a
            elif g != "-->":
                kind = "und"
        rows.append((a, b, int(r.lag), r.val, kind))
    return pd.DataFrame(rows, columns=["source", "target", "lag", "val", "kind"])


def collapse(o):
    """One edge per ordered pair: strongest |val| lag; keeps the list of significant lags."""
    out = []
    for (a, b), g in o.groupby(["source", "target"]):
        k = g.loc[g.val.abs().idxmax()]
        out.append(dict(source=a, target=b, lag=int(k.lag), val=k.val, kind=k.kind, lags=sorted(g.lag.unique())))
    return pd.DataFrame(out)


def draw_network(ax, links, title=None, small=False, vmax=0.5, boot=None, boot_thr=0.7):
    """links = output of oriented(). boot: DataFrame robustness (optional) -> robust edges solid, others dashed."""
    ax.set_xlim(-1.35, 10.35); ax.set_ylim(-0.95, 3.95); ax.axis("off"); ax.set_aspect("auto")
    fs = 6.3 if small else 8
    bw, bh = (1.55, 0.78) if small else (1.5, 0.75)
    c = collapse(links) if len(links) else pd.DataFrame(columns=["source", "target", "lag", "val", "kind", "lags"])
    pairs = set(zip(c.source, c.target)); placed = []
    for r in c.itertuples():
        p0, p1 = np.array(POS[r.source]), np.array(POS[r.target])
        d = p1 - p0; n = np.hypot(*d); u = d / n
        # clip to box borders
        def clip(u):
            tx = (bw / 2 + .08) / abs(u[0]) if abs(u[0]) > 1e-9 else 1e9
            ty = (bh / 2 + .08) / abs(u[1]) if abs(u[1]) > 1e-9 else 1e9
            return min(tx, ty)
        a0, a1 = p0 + u * clip(u), p1 - u * clip(-u)
        col = POS_COL if r.val > 0 else NEG_COL
        lw = (0.8 + 5.0 * min(abs(r.val) / vmax, 1.0)) * (0.7 if small else 1.0)
        rad = 0.18 if (r.target, r.source) in pairs else 0.06
        robust = True
        if boot is not None:
            m = boot[(boot.lag == r.lag) & (((boot.source == r.source) & (boot.target == r.target)) |
                                            ((boot.source == r.target) & (boot.target == r.source) & (r.lag == 0)))]  # lag 0 : paire non orientée
            robust = (len(m) > 0) and (m.boot_freq.max() >= boot_thr)
        ls = "-" if robust else (0, (3, 2))
        if r.kind == "dir":
            ar = FancyArrowPatch(a0, a1, arrowstyle="-|>", mutation_scale=9 if small else 13, lw=lw, color=col,
                                 connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=2, alpha=0.9)
        else:
            ar = FancyArrowPatch(a0, a1, arrowstyle="-", lw=lw, color=col, connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=2, alpha=0.9)
        ax.add_patch(ar)
        # label on the curve (computed in display space, as arc3 is), away from boxes and other labels
        T = ax.transData
        d0, d1 = T.transform(a0), T.transform(a1)
        ctrl = (d0 + d1) / 2 + rad * np.array([d1[1] - d0[1], -(d1[0] - d0[0])])
        chosen = None
        for t in (0.5, 0.38, 0.62, 0.27, 0.73, 0.18, 0.82):
            pt = (1 - t) ** 2 * d0 + 2 * t * (1 - t) * ctrl + t ** 2 * d1
            q = T.inverted().transform(pt)
            in_box = any(abs(q[0] - x) < bw / 2 + .12 and abs(q[1] - y) < bh / 2 + .12 for x, y in POS.values())
            near = any(np.hypot(q[0] - l[0], (q[1] - l[1]) * 1.6) < 0.5 for l in placed)
            if not in_box and not near:
                chosen = q; break
        mid = chosen if chosen is not None else T.inverted().transform(0.25 * d0 + 0.5 * ctrl + 0.25 * d1)
        placed.append(mid)
        lab = f"{r.lag}" if r.lag > 0 else "0"
        ax.text(mid[0], mid[1], lab, fontsize=fs - 0.5, ha="center", va="center", color=col, fontweight="bold", zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5 if small else 0.8))
    for k, (x, y) in POS.items():
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.15",
                                    fc=LAYER_COL[k], ec="0.25", lw=1.0, zorder=3))
        ax.text(x, y, LABEL[k], ha="center", va="center", fontsize=fs, zorder=4)
    if title:
        ax.set_title(title, fontsize=8.5 if small else 10, loc="left", pad=2)


def legend_network(ax, vmax=0.5, boot=False):
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=POS_COL, lw=2.5, label="positive partial correlation"),
         Line2D([0], [0], color=NEG_COL, lw=2.5, label="negative partial correlation"),
         Line2D([0], [0], color="0.3", lw=1, marker=">", ms=5, label="arrow: lagged (≥1 d) or oriented lag-0 link"),
         Line2D([0], [0], color="0.3", lw=1, label="plain line: lag-0 link, orientation unresolved")]
    if boot:
        h.append(Line2D([0], [0], color="0.3", lw=1.5, ls=(0, (3, 2)), label="dashed: bootstrap frequency below threshold"))
    return h


def lag_heatmap(ax, links, nmax=14, vmax=0.5, maxlag=20, show_cbar=False):
    """Rows = strongest significant cross-variable links (by |val|), columns = lag 0..maxlag; cell = partial correlation."""
    if len(links) == 0:
        ax.axis("off"); return None
    c = collapse(links).assign(a=lambda d: d.val.abs()).sort_values("a", ascending=False).head(nmax)
    M = np.full((len(c), maxlag + 1), np.nan)
    names = []
    for i, r in enumerate(c.itertuples()):
        sub = links[(links.source == r.source) & (links.target == r.target)]
        for s in sub.itertuples():
            M[i, s.lag] = s.val
        names.append(f"{FLAT[r.source]} → {FLAT[r.target]}" if r.kind == "dir" else f"{FLAT[r.source]} — {FLAT[r.target]}")
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xticks(range(0, maxlag + 1, 2)); ax.set_xlabel("Lag (days)")
    ax.set_xticks(np.arange(-.5, maxlag + 1, 1), minor=True); ax.set_yticks(np.arange(-.5, len(c), 1), minor=True)
    ax.grid(which="minor", color="0.88", lw=0.4); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im
