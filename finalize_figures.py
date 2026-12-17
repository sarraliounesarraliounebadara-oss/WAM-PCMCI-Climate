#!/usr/bin/env python3
"""Rassemble les 10 figures finales et les convertit en TIFF PLOS (Fig1.tif ... Fig10.tif).

Contraintes PLOS : TIFF, 300 dpi, largeur <= 2250 px, hauteur <= 2625 px.
Usage (depuis le dossier causale) :  python3 finalize_figures.py [--out figures_finales]
Chaque figure est cherchee par son prefixe dans son dossier de sortie ; les PNG
intermediaires (nom contenant "unused") sont ignores.
"""
import argparse
import glob
import os
import sys

from PIL import Image

MAXW, MAXH, DPI = 2250, 2625, 300

# (numero, dossier, prefixe du fichier PNG produit par le script)
FIGS = [
    (1,  "resultats/figures",        "Fig01_domain"),
    (2,  "resultats/figures",        "Fig02_climatology"),
    (3,  "resultats/figures",        "Fig03_intraseasonal"),
    (4,  "resultats/figures",        "Fig04_hypothesis_matrix"),
    (5,  "resultats_fig05/figures",  "Fig05_causal_matrices"),
    (6,  "resultats_fig06/figures",  "Fig06_phase_heatmaps"),
    (7,  "resultats/figures",        "Fig07_map_guinea"),
    (8,  "resultats/figures",        "Fig08_map_sahel_sahara"),
    (9,  "resultats/figures",        "Fig09_map_phases"),
    (10, "resultats_fig10/figures",  "Fig10_synthesis"),
]


def find_png(folder, prefix):
    hits = [p for p in sorted(glob.glob(os.path.join(folder, prefix + "*.png")))
            if "unused" not in os.path.basename(p)]
    return hits[0] if hits else None


def to_tiff(src, dst):
    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    s = min(1.0, MAXW / w, MAXH / h)
    if s < 1.0:
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    im.save(dst, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    return (w, h), im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures_finales")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    missing = []
    for n, folder, prefix in FIGS:
        src = find_png(folder, prefix)
        if src is None:
            missing.append(f"Fig{n} ({folder}/{prefix}*.png)")
            continue
        dst = os.path.join(a.out, f"Fig{n}.tif")
        old, new = to_tiff(src, dst)
        print(f"Fig{n:<2d} <- {src}  {old[0]}x{old[1]} -> {new[0]}x{new[1]}")
    if missing:
        print("MANQUANT :", "; ".join(missing), file=sys.stderr)
        sys.exit(1)
    print(f"OK : 10 TIFF dans {a.out}/")


if __name__ == "__main__":
    main()
