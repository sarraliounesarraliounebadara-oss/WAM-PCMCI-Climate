#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig03_intraseasonal_spectra.py -- Figure 3 : structure de la variabilité intra-saisonnière des indices régionaux.
 (a-f) spectres (préservant la variance) de PR et OLR par secteur, bruit rouge AR(1) à 95 %, bandes 3-10 / 10-25 / 25-60 j
 (g)   fraction de variance par bande pour les variables principales (secteur x bande)
Lit indices_daily_anom.csv (étape 01). L'OLR est celui d'ERA5 (couleur) ; l'OLR NOAA (indices du test de sensibilité) est ajouté en noir
dans les panneaux OLR et comme ligne supplémentaire "OLR_NOAA" de la matrice (g), s'il est disponible.
Usage : python3 fig03_intraseasonal_spectra.py --indir resultats_corrige --indir_noaa resultats_olrnoaa --out resultats
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import signal, stats
from wam_common import *

_trapz = getattr(np, "trapezoid", None) or np.trapz
BANDS = [("3–10 d", 3, 10), ("10–25 d", 10, 25), ("25–60 d", 25, 60)]
BAND_COL = ["#fdd0a2", "#c7e9c0", "#c6dbef"]
HEAT_VARS = ["PR", "OLR", "OLR_NOAA", "V850", "U850", "IVTV", "IVT", "IVTCONV"]


def seasons(df, col):
    """liste de séries (une par été) sans NaN, détrendues (linéaire)."""
    out = []
    for y, g in df.groupby(df.index.year):
        x = g[col].values.astype(float)
        if len(x) < 60 or np.isnan(x).mean() > 0.1:
            continue
        x = np.where(np.isnan(x), np.nanmean(x), x)
        out.append(signal.detrend(x, type="linear"))
    return out


def mean_spectrum(segs):
    """périodogramme (fenêtre de Hann) moyenné sur les étés ; retourne fréquences (cycles/jour), densité, dof."""
    n = min(len(s) for s in segs); segs = [s[:n] for s in segs]
    P = 0
    for s in segs:
        f, p = signal.periodogram(s, fs=1.0, window="hann", detrend=False, scaling="density")
        P = P + p
    return f[1:], (P / len(segs))[1:], 2 * len(segs) * 1.0, np.mean([np.corrcoef(s[:-1], s[1:])[0, 1] for s in segs]), n


def red_noise(f, P, rho, dof):
    """spectre AR(1) de même variance (normalisé sur l'aire) et seuil 95 % chi2."""
    S = (1 - rho ** 2) / (1 - 2 * rho * np.cos(2 * np.pi * f) + rho ** 2)
    S = S * _trapz(P, f) / _trapz(S, f)
    return S, S * stats.chi2.ppf(0.95, dof) / dof


def band_ratio(f, P, S, lo, hi):
    m = (1 / f >= lo) & (1 / f <= hi)
    return _trapz(P[m], f[m]) / _trapz(S[m], f[m]) if m.sum() > 1 else np.nan


def band_fraction(f, P, lo, hi):
    tot = _trapz(P[(1 / f >= 3) & (1 / f <= 60)], f[(1 / f >= 3) & (1 / f <= 60)])
    m = (1 / f >= lo) & (1 / f <= hi)
    return _trapz(P[m], f[m]) / tot if m.sum() > 1 else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--indir", default="resultats_corrige"); ap.add_argument("--out", default="resultats")
    ap.add_argument("--indir_noaa", default="resultats_olrnoaa", help="dossier des indices avec OLR NOAA (indices_daily_anom.csv)")
    a = ap.parse_args()
    cfg = load_cfg(); plt = setup_mpl(); fig_dir, csv_dir = out_dirs(a.out)
    df = pd.read_csv(os.path.join(a.indir, "indices_daily_anom.csv"), parse_dates=["date"]).set_index("date")
    sectors = list(cfg.SECTORS)
    # indices OLR NOAA (meme fichier, meme dates) -> colonnes "<secteur>__OLR_NOAA"
    pn = os.path.join(a.indir_noaa, "indices_daily_anom.csv")
    if os.path.exists(pn):
        dn = pd.read_csv(pn, parse_dates=["date"]).set_index("date")
        for s_ in sectors:
            if f"{s_}__OLR" in dn:
                df[f"{s_}__OLR_NOAA"] = dn[f"{s_}__OLR"].reindex(df.index)
        print("OLR NOAA ajoute depuis", pn)
    else:
        print("ATTENTION : indices NOAA introuvables (", pn, ") : figure sans OLR NOAA")

    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.5, wspace=0.28)
    rows, frac = [], {}
    letters = iter("abcdefg")
    for r, var in enumerate(("PR", "OLR")):
        for c, s in enumerate(sectors):
            ax = fig.add_subplot(gs[r, c]); col = f"{s}__{var}"
            lab = "Precipitation" if var == "PR" else "OLR (ERA5, NOAA)"
            if col not in df:
                ax.set_axis_off(); continue
            f, P, dof, rho, n = mean_spectrum(seasons(df, col))
            S, S95 = red_noise(f, P, rho, dof)
            for (nm, lo, hi), bc in zip(BANDS, BAND_COL):
                ax.axvspan(1 / hi, 1 / lo, color=bc, alpha=0.6, lw=0)
            ax.semilogx(f, f * P, color=SECTOR_COL[s], lw=1.8, label=("Precipitation" if var == "PR" else "OLR (ERA5)"))
            ax.semilogx(f, f * S, color="0.35", lw=1, ls="--", label="AR(1) red noise")
            ax.semilogx(f, f * S95, color="0.35", lw=1, ls=":", label="95% level")
            if var == "OLR" and f"{s}__OLR_NOAA" in df:     # OLR NOAA en noir (meme traitement)
                segn = seasons(df, f"{s}__OLR_NOAA")
                if segn:
                    fn, Pn, _d, _r, _n = mean_spectrum(segn)
                    ax.semilogx(fn, fn * Pn, color="k", lw=1.2, label="OLR (NOAA)")
            sg = (P > S95) & (1 / f >= 3) & (1 / f <= 60)
            if sg.any():
                ax.semilogx(f[sg], f[sg] * P[sg], "o", ms=3.5, color=SECTOR_COL[s], mec="k", mew=0.5, zorder=5,
                            label="significant (>95%)" if (r == 0 and c == 0) else None)
            if var == "PR" and s == "SAHARA":
                ax.text(0.98, 0.97, "very low, intermittent rainfall:\ninterpret with caution", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7, color="0.3", style="italic", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=6)
            ax.set_xlim(1 / 60, 0.5); ax.set_xticks([1 / 60, 1 / 25, 1 / 10, 1 / 5, 1 / 3, 0.5])
            ax.set_xticklabels(["60", "25", "10", "5", "3", "2"]); ax.minorticks_off()
            ax.set_xlabel("Period (days)"); ax.set_ylabel("f·P(f) (variance-preserving)")
            ax.set_title(f"{SECTOR_LABEL[s]} – {lab}", color=SECTOR_COL[s], fontsize=(9.5 if var == "PR" else 8.5))
            panel_letter(ax, next(letters))
            if r == 0 and c == 0:
                ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=False)
            if r == 1 and c == 0:
                ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=False, fontsize=7)
            sig = P > S95
            for (nm, lo, hi) in BANDS:
                m = (1 / f >= lo) & (1 / f <= hi)
                rows.append(dict(sector=s, variable=var, band=nm, variance_fraction=band_fraction(f, P, lo, hi),
                                 ratio_to_AR1=band_ratio(f, P, S, lo, hi),
                                 n_harmonics=int(m.sum()), frac_of_freqs_above_95=float(sig[m].mean()) if m.any() else np.nan,
                                 lag1_autocorr=rho))
    # heatmap fractions de variance
    ax = fig.add_subplot(gs[2, :])
    hv = [v for v in HEAT_VARS if any(f"{s}__{v}" in df for s in sectors)]
    xl, M = [], np.full((len(hv), len(sectors) * len(BANDS)), np.nan)
    for j, s in enumerate(sectors):
        for k, (nm, lo, hi) in enumerate(BANDS):
            xl.append(f"{SECTOR_LABEL[s].split()[0]}\n{nm}")
    for i, v in enumerate(hv):
        for j, s in enumerate(sectors):
            col = f"{s}__{v}"
            if col not in df: continue
            segs = seasons(df, col)
            if not segs: continue
            f, P, dof_, rho_, _n = mean_spectrum(segs)
            S_, _ = red_noise(f, P, rho_, dof_)
            for k, (nm, lo, hi) in enumerate(BANDS):
                M[i, j * 3 + k] = band_ratio(f, P, S_, lo, hi)
                if v not in ("PR", "OLR"):
                    rows.append(dict(sector=s, variable=v, band=nm, variance_fraction=band_fraction(f, P, lo, hi),
                                     ratio_to_AR1=M[i, j * 3 + k], lag1_autocorr=rho_))
    from matplotlib.colors import TwoSlopeNorm
    vmax = max(2.0, np.nanmax(M)); vmin = min(0.5, np.nanmin(M))
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(1.0, vmin=vmin, vmax=vmax), aspect="auto")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(xl, fontsize=8); ax.set_yticks(range(len(hv))); ax.set_yticklabels([{"OLR":"OLR (ERA5)","OLR_NOAA":"OLR (NOAA)"}.get(v,v) for v in hv])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if (M[i, j] > 1.6 or M[i, j] < 0.62) else "k")
    for x in (2.5, 5.5):
        ax.axvline(x, color="w", lw=3)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025).set_label("Band variance / AR(1) expectation")
    ax.set_title("Band variance relative to the AR(1) red-noise expectation (1 = red noise; >1 = excess)", fontsize=9.5); panel_letter(ax, next(letters), x=-0.06, y=1.1)
    fig.text(0.5, 0.005, "Spectra: Hann-tapered periodograms of detrended 122-day summers, averaged over years; dots = above the AR(1) 95% level (ERA5 series); black = NOAA OLR. "
             "The 25–60 d band holds only ~2–5 harmonics per season (poorly resolved).", ha="center", fontsize=7.5, color="0.3")
    save_fig(fig, fig_dir, "Fig03_intraseasonal_variability")
    pd.DataFrame(rows).to_csv(os.path.join(csv_dir, "Fig03_band_variance_fractions.csv"), index=False)


if __name__ == "__main__":
    main()
