#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_prepare_indices.py  --  Projet « Voies causales intra-saisonnières de la mousson ouest-africaine »

Construit, à partir des six fichiers NetCDF du projet, les séries journalières JJAS d'indices
sectoriels (Guinée 4-10N, Sahel 10-18N, transition saharienne 18-25N), puis leurs anomalies
par rapport au cycle saisonnier. Lecture année par année (faible RAM, adapté à 3,6 Go).

Sorties (dans --out) :
  indices_daily_raw.csv      séries brutes (une ligne = un jour, colonnes SECTEUR__VAR)
  indices_daily_anom.csv     anomalies (brut - cycle saisonnier ajusté)
  climatologie_saisonniere.csv   cycle saisonnier ajusté (pour la Figure 2/3)
  qc_report.txt              NaN, moyenne, écart-type, autocorrélation lag-1, corrélations, VIF

Usage :
  python 01_prepare_indices.py --data /dossier/données --out /dossier/résultats --years 1985 2014

IVT : si --ivt-file est fourni (IVT journalier déjà calculé par l'utilisateur, surface -> 300 hPa), les indices
sectoriels IVTU, IVTV, IVT (norme) et IVTCONV (= -div(IVTU, IVTV), mm/jour) sont ajoutés. La divergence est calculée
sur TOUT le domaine du fichier IVT (plus large), puis rognée, pour éviter les effets de bord.
Les indices QU_L, QV_L, CONV_L (couche 850-600 hPa seulement) sont conservés comme test de sensibilité.

Transport d'humidité (couche 850-600 hPa) : seuls les niveaux 850, 700 et 600 hPa sont disponibles. Q = (1/g) ∫ q V dp est donc
intégré de façon trapézoïdale sur la couche 850-600 hPa. Ce N'EST PAS un IVT (il manque 1000/925 hPa
et la haute troposphère) : l'indicateur s'appelle QU/QV « 850-600 hPa » et CONV = -div(Q), en mm/jour.
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------- CONFIG
FILES = dict(
    chirps="CHIRPS.1985-2024.JJAS.0p25.nc",
    tamsat="TAMSAT.1985-2024.JJAS.0p25.nc",
    olr="OLR_WestAfrica_MJJASO_1985-2024_converti.nc",
    era5p="ERA5_Atmos_pressure_daily_JJAS_1985-2024.nc",
    msl="ERA5_msl_single_daily_JJAS_1985-2024.nc",
    sst="ERA5_SST_daily_mean_1985-2014.nc",
)
VAR_NAMES = dict(chirps="precip", tamsat="rfe", olr="olr", msl="msl", sst="sst")

LON_MIN, LON_MAX = -18.0, 15.0                      # domaine réellement couvert par les données
SECTORS = {"GUINEA": (4.0, 10.0), "SAHEL": (10.0, 18.0), "SAHARA": (18.0, 25.0)}
# Boîtes SST (lat_min, lat_max, lon_min, lon_max) -- uniquement points océaniques
SST_BOXES = {"ATL3": (-3.0, 3.0, -20.0, 0.0),        # Atlantic Niño
             "GOGN": (3.0, 7.0, -10.0, 5.0),         # nord du golfe de Guinée
             "NATL": (10.0, 20.0, -30.0, -18.0)}     # Atlantique tropical nord-est
# Gradient de pression : (basse thermique saharienne, terre) - (golfe de Guinée, océan), en hPa
HEATLOW_BOX = (18.0, 25.0, LON_MIN, LON_MAX)
GOG_BOX = (4.0, 8.0, LON_MIN, LON_MAX)
G = 9.80665
R_EARTH = 6.371e6
NDAYS = 122  # JJAS


# ----------------------------------------------------------------------------- UTILITAIRES
def open_ds(path):
    ds = xr.open_dataset(path, chunks={})
    for c in ("latitude", "longitude"):
        ds = ds.sortby(c)
    if "pressure_level" in ds.dims:
        ds = ds.sortby("pressure_level")           # croissant : 600, 700, 850
    return ds


def tdim(ds):
    for c in ("valid_time", "time"):
        if c in ds.dims:
            return c
    raise KeyError("pas de dimension temporelle reconnue")


def select_year(ds, year):
    t = tdim(ds)
    sub = ds.sel({t: slice(f"{year}-06-01", f"{year}-09-30 23:59")})
    return sub, t


def box_mask(lat, lon, lat_min, lat_max, lon_min, lon_max, last=False):
    la = (lat >= lat_min - 1e-6) & ((lat <= lat_max + 1e-6) if last else (lat < lat_max - 1e-6))
    lo = (lon >= lon_min - 1e-6) & (lon <= lon_max + 1e-6)
    return xr.DataArray(np.outer(la.values if hasattr(la, "values") else la,
                                 lo.values if hasattr(lo, "values") else lo),
                        coords={"latitude": lat.values if hasattr(lat, "values") else lat,
                                "longitude": lon.values if hasattr(lon, "values") else lon},
                        dims=("latitude", "longitude"))


def weights(lat, lon, box, extra_mask=None, last=False):
    """Poids cos(lat) * masque boîte * masque terre/mer, sans NaN."""
    m = box_mask(lat, lon, *box, last=last)
    w = np.cos(np.deg2rad(m["latitude"])) * m
    if extra_mask is not None:
        w = w * extra_mask.reindex_like(w).fillna(0)
    return w.astype("float64")


def wmean(da, w):
    """Moyenne pondérée spatiale, NaN ignorés ; renvoie NaN si poids nul."""
    if float(w.sum()) == 0.0:
        raise ValueError("boîte vide (aucun point) -- vérifier domaine/masque")
    return da.weighted(w).mean(("latitude", "longitude"))


def series(da, t):
    """DataArray 1D (temps) -> pd.Series indexée par date normalisée (jour)."""
    v = np.asarray(da.values, dtype="float64")
    return pd.Series(v, index=pd.DatetimeIndex(da[t].values).normalize())


def daily_mean(da, t):
    """Moyenne journalière d'une série horaire 1D (00-23 UTC)."""
    s = pd.Series(np.asarray(da.values, dtype="float64"), index=pd.DatetimeIndex(da[t].values))
    return s.resample("1D").mean()


def convergence_mm_day(qu, qv, lat, lon):
    """C = -div(Q) en mm/jour. qu, qv : tableaux (time, lat, lon) en kg m-1 s-1.
    div Q = 1/(R cos(phi)) [ dQu/dlambda + d(Qv cos(phi))/dphi ]  (coordonnées sphériques)"""
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    cosphi = np.cos(phi)[None, :, None]
    dqu_dlam = np.gradient(qu, lam, axis=2)
    dqvc_dphi = np.gradient(qv * cosphi, phi, axis=1)
    div = (dqu_dlam + dqvc_dphi) / (R_EARTH * cosphi)
    return -div * 86400.0                           # kg m-2 s-1 = mm/s -> mm/jour


def layer_flux(q, u, v, plev_hpa):
    """Q = (1/g) * integrale(q*u dp) sur la couche, trapèzes ; plev croissant (hPa)."""
    p = np.asarray(plev_hpa, dtype="float64") * 100.0
    fu, fv = q * u, q * v                           # (time, lev, lat, lon)
    dp = np.diff(p)                                 # Pa, > 0
    qu = sum(0.5 * (fu[:, k] + fu[:, k + 1]) * dp[k] for k in range(len(dp))) / G
    qv = sum(0.5 * (fv[:, k] + fv[:, k + 1]) * dp[k] for k in range(len(dp))) / G
    return qu, qv


def open_ivt(path, names):
    """Ouvre le fichier IVT journalier ; renomme lat/lon -> latitude/longitude ; renvoie (ds, nom_u, nom_v)."""
    ds = xr.open_dataset(path, chunks={})
    ren = {}
    for old, new in (("lat", "latitude"), ("lon", "longitude")):
        if old in ds.dims and new not in ds.dims:
            ren[old] = new
    ds = ds.rename(ren)
    ds = ds.sortby("latitude").sortby("longitude")
    vars_ = list(ds.data_vars)
    if names:
        nu, nv = [x.strip() for x in names.split(",")][:2]
        for n in (nu, nv):
            if n not in vars_:
                sys.exit(f"variable {n!r} absente du fichier IVT : {vars_}")
        return ds, nu, nv
    low = {v.lower().replace("-", "_"): v for v in vars_}
    def find(cands):
        for c in cands:
            if c in low:
                return low[c]
        return None
    nu = find(["ivt_u", "ivtu", "uivt", "ivt_x", "qu", "q_u", "iu", "ivt_zonal", "ivt_eastward"])
    nv = find(["ivt_v", "ivtv", "vivt", "ivt_y", "qv", "q_v", "iv", "ivt_meridional", "ivt_northward"])
    if not (nu and nv):
        print("Impossible de reconnaître IVT zonal / méridien par le nom. Variables du fichier :")
        for v in vars_:
            a = ds[v]
            print(f"  {v:20s} unités={a.attrs.get('units')} nom={a.attrs.get('long_name')} "
                  f"std_name={a.attrs.get('standard_name')} dims={a.dims}")
        sys.exit("Relancez avec : --ivt-vars NOM_ZONAL,NOM_MERIDIEN   (ex. --ivt-vars ivt_u,ivt_v)")
    return ds, nu, nv


# ----------------------------------------------------------------------------- CHAÎNE PRINCIPALE
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", nargs=2, type=int, default=[1985, 2014])
    ap.add_argument("--poly", type=int, default=4, help="degré du polynôme du cycle saisonnier (jour de saison)")
    ap.add_argument("--remove-year-mean", action="store_true",
                    help="retire aussi la moyenne JJAS de chaque année (isole le signal intra-saisonnier)")
    ap.add_argument("--ivt-file", default=None, help="fichier NetCDF d'IVT journalier (3 variables : composantes + norme)")
    ap.add_argument("--ivt-sign", type=int, choices=[1, -1], default=1,
                    help="-1 si le fichier IVT a la convention de signe inverse (composantes opposées au vent) ; défaut 1")
    ap.add_argument("--ivt-vars", default=None, help="noms des variables zonale et méridienne, ex. ivt_u,ivt_v (sinon détection)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    y0, y1 = a.years

    dss = {k: open_ds(os.path.join(a.data, f)) for k, f in FILES.items()}
    sst_ds = dss["sst"]

    # --- grille ERA5 de référence et masque terre/mer (la SST est NaN sur terre)
    ref = dss["msl"]
    ref = ref.sel(latitude=slice(4.0 - 1e-6, 25.0 + 1e-6), longitude=slice(LON_MIN - 1e-6, LON_MAX + 1e-6))
    lat_e, lon_e = ref["latitude"].values, ref["longitude"].values
    # Masque terre/mer sur la grille ERA5 : issu des NaN de CHIRPS (NaN = mer), interpolé sur la grille ERA5
    # (la SST ne va que jusqu'à 10°E alors que ERA5 va jusqu'à 15°E, donc on ne peut pas l'utiliser seule).
    ch_valid = dss["chirps"][VAR_NAMES["chirps"]].isel(time=slice(0, 5)).load().notnull().all("time").astype("float64")
    land_f = ch_valid.interp(latitude=lat_e, longitude=lon_e, kwargs={"fill_value": None})
    land_e = (land_f >= 0.5).assign_coords(latitude=lat_e, longitude=lon_e)
    sea_e = ~land_e
    # masque océanique propre à la grille SST (NaN SST = terre), pour les indices SST
    sst_first = sst_ds[VAR_NAMES["sst"]].isel({tdim(sst_ds): slice(0, 5)}).load()
    sea_s = sst_first.notnull().all(tdim(sst_ds))                       # True = mer
    print(f"[grille ERA5] {len(lat_e)} lat x {len(lon_e)} lon ; points terre = {int(land_e.sum())}, mer = {int(sea_e.sum())}")

    # grille précip (propre masque NaN = mer)
    ch0 = dss["chirps"][VAR_NAMES["chirps"]]
    lat_c, lon_c = ch0["latitude"].values, ch0["longitude"].values

    # poids
    W_sec_rain, W_sec_e = {}, {}
    for i, (s, (lo, hi)) in enumerate(SECTORS.items()):
        last = i == len(SECTORS) - 1
        W_sec_rain[s] = weights(ch0["latitude"], ch0["longitude"], (lo, hi, LON_MIN, LON_MAX), None, last)
        W_sec_e[s] = weights(land_e["latitude"], land_e["longitude"], (lo, hi, LON_MIN, LON_MAX), land_e, last)
    W_heat = weights(land_e["latitude"], land_e["longitude"], HEATLOW_BOX, land_e, True)
    W_gog = weights(sea_e["latitude"], sea_e["longitude"], GOG_BOX, sea_e, False)
    W_sst = {k: weights(sea_s["latitude"], sea_s["longitude"], (b[0], b[1], b[2], b[3]), sea_s, True)
             for k, b in SST_BOXES.items()}
    for k, w in W_sst.items():
        print(f"[SST {k}] points océaniques = {int((w > 0).sum())}")

    ivt_ds = None
    if a.ivt_file:
        ivt_ds, nu_ivt, nv_ivt = open_ivt(a.ivt_file, a.ivt_vars)
        tn_ivt = tdim(ivt_ds)
        print(f"[IVT] fichier {os.path.basename(a.ivt_file)} : zonal={nu_ivt}, méridien={nv_ivt}, "
              f"lon {float(ivt_ds.longitude.min())}..{float(ivt_ds.longitude.max())}, lat {float(ivt_ds.latitude.min())}..{float(ivt_ds.latitude.max())}")
        chk = ivt_ds.sel({tn_ivt: slice(f"{y0}-06-01", f"{y0}-06-30")}).sel(latitude=slice(4, 25), longitude=slice(LON_MIN, LON_MAX))
        cu, cv = float(chk[nu_ivt].mean()), float(chk[nv_ivt].mean())
        mag = float(np.hypot(chk[nu_ivt], chk[nv_ivt]).mean())
        print(f"[IVT] contrôle (juin {y0}, domaine 4-25N/18W-15E) : moyenne zonal={cu:.1f}, méridien={cv:.1f}, norme={mag:.1f} "
              f"| unités déclarées : {ivt_ds[nu_ivt].attrs.get('units')}")
        if not (20 < mag < 1500):
            print("!! ATTENTION : norme moyenne hors de l'intervalle attendu (20-1500 kg m-1 s-1) : vérifier unités / intégration")

    rows = []
    for y in range(y0, y1 + 1):
        print(f"... année {y}")
        out = {}
        # ---- précipitations
        for key in ("chirps", "tamsat"):
            sub, t = select_year(dss[key], y)
            da = sub[VAR_NAMES[key]]
            name = "PR" if key == "chirps" else "PR_TAMSAT"
            for s in SECTORS:
                out[f"{s}__{name}"] = series(wmean(da, W_sec_rain[s]).compute(), t)
        # ---- OLR (horaire -> journalier)
        sub, t = select_year(dss["olr"], y)
        da = sub[VAR_NAMES["olr"]].sel(latitude=slice(3.9, 25.1), longitude=slice(LON_MIN - 1e-6, LON_MAX + 1e-6))
        da = da.sel(latitude=lat_e, longitude=lon_e, method="nearest", tolerance=1e-3).assign_coords(latitude=lat_e, longitude=lon_e)
        for s in SECTORS:
            out[f"{s}__OLR"] = daily_mean(wmean(da, W_sec_e[s]).compute(), t)
        # ---- ERA5 niveaux de pression
        sub, t = select_year(dss["era5p"], y)
        sub = sub.sel(latitude=slice(4.0 - 1e-6, 25.0 + 1e-6), longitude=slice(LON_MIN - 1e-6, LON_MAX + 1e-6)).load()
        plev = sub["pressure_level"].values
        if not {600.0, 700.0, 850.0}.issubset(set(plev.tolist())):
            raise ValueError(f"niveaux inattendus : {plev}")
        dates_p = pd.DatetimeIndex(sub[t].values).normalize()
        u, v, q = (sub[k].transpose(t, "pressure_level", "latitude", "longitude").values.astype("float64") for k in ("u", "v", "q"))
        qu, qv = layer_flux(q, u, v, plev)
        conv = convergence_mm_day(qu, qv, sub["latitude"].values, sub["longitude"].values)
        def mk(arr):
            return xr.DataArray(arr, coords={t: sub[t].values, "latitude": sub["latitude"].values,
                                             "longitude": sub["longitude"].values},
                                dims=(t, "latitude", "longitude"))
        i850, i700 = list(plev).index(850.0), list(plev).index(700.0)
        fields = {"U850": mk(u[:, i850]), "V850": mk(v[:, i850]), "U700": mk(u[:, i700]),
                  "QU_L": mk(qu), "QV_L": mk(qv), "CONV_L": mk(conv)}
        # coordonnées identiques à land_e (valeurs strictement égales)
        for s in SECTORS:
            for name, f in fields.items():
                f2 = f.assign_coords(latitude=lat_e, longitude=lon_e)
                out[f"{s}__{name}"] = series(wmean(f2, W_sec_e[s]), t)
        # ---- IVT (fichier utilisateur, surface -> 300 hPa)
        if ivt_ds is not None:
            sub, t = select_year(ivt_ds, y)
            sub = sub.load()
            if sub.sizes[t] != NDAYS:
                raise ValueError(f"IVT {y} : {sub.sizes[t]} jours (attendu {NDAYS})")
            iu = a.ivt_sign * sub[nu_ivt].transpose(t, "latitude", "longitude").values.astype("float64")
            iv = a.ivt_sign * sub[nv_ivt].transpose(t, "latitude", "longitude").values.astype("float64")
            ic = convergence_mm_day(iu, iv, sub["latitude"].values, sub["longitude"].values)   # sur tout le domaine du fichier
            def crop(arr):
                da = xr.DataArray(arr, coords={t: sub[t].values, "latitude": sub["latitude"].values,
                                               "longitude": sub["longitude"].values}, dims=(t, "latitude", "longitude"))
                da = da.sel(latitude=lat_e, longitude=lon_e, method="nearest", tolerance=1e-3)
                return da.assign_coords(latitude=lat_e, longitude=lon_e)
            f_ivt = {"IVTU": crop(iu), "IVTV": crop(iv), "IVT": crop(np.hypot(iu, iv)), "IVTCONV": crop(ic)}
            for s_ in SECTORS:
                for name, f in f_ivt.items():
                    out[f"{s_}__{name}"] = series(wmean(f, W_sec_e[s_]), t)
        # ---- MSL -> gradient de pression (hPa)
        sub, t = select_year(dss["msl"], y)
        m = sub[VAR_NAMES["msl"]].sel(latitude=slice(4.0 - 1e-6, 25.0 + 1e-6), longitude=slice(LON_MIN - 1e-6, LON_MAX + 1e-6))
        m = m.assign_coords(latitude=lat_e, longitude=lon_e)
        pg = (wmean(m, W_heat) - wmean(m, W_gog)).compute() / 100.0
        out["COMMON__PGRAD"] = series(pg, t)
        # ---- SST
        sub, t = select_year(sst_ds, y)
        sst = sub[VAR_NAMES["sst"]]
        for k, w in W_sst.items():
            out[f"COMMON__SST_{k}"] = series(wmean(sst, w).compute(), t)
        rows.append(pd.DataFrame(out))

    raw = pd.concat(rows).sort_index()
    raw.index.name = "date"
    # cohérence temporelle
    exp = pd.DatetimeIndex([d for y in range(y0, y1 + 1) for d in pd.date_range(f"{y}-06-01", f"{y}-09-30")])
    if not raw.index.equals(exp):
        miss = exp.difference(raw.index); extra = raw.index.difference(exp)
        raise ValueError(f"désalignement temporel : {len(miss)} jours manquants, {len(extra)} en trop "
                         f"(ex. {list(miss[:3])} / {list(extra[:3])})")
    # OLR : contrôle de signe
    for s in SECTORS:
        if raw[f"{s}__OLR"].mean() < 0:
            print(f"!! OLR {s} négatif : inversion de signe appliquée"); raw[f"{s}__OLR"] *= -1
    raw.to_csv(os.path.join(a.out, "indices_daily_raw.csv"), float_format="%.6g")

    # ---- anomalies : cycle saisonnier = polynôme en jour de saison, ajusté sur toutes les années
    dos = np.tile(np.arange(NDAYS), y1 - y0 + 1)
    x = (dos - dos.mean()) / dos.std()
    anom = pd.DataFrame(index=raw.index, columns=raw.columns, dtype="float64")
    clim = pd.DataFrame(index=np.arange(NDAYS), columns=raw.columns, dtype="float64")
    xc = (np.arange(NDAYS) - dos.mean()) / dos.std()
    for c in raw.columns:
        yv = raw[c].values
        ok = np.isfinite(yv)
        if ok.sum() < 100:
            continue
        coef = np.polyfit(x[ok], yv[ok], a.poly)
        fit = np.polyval(coef, x)
        an = yv - fit
        if a.remove_year_mean:
            yrs = raw.index.year.values
            an = an - pd.Series(an).groupby(yrs).transform("mean").values
        anom[c] = an
        clim[c] = np.polyval(coef, xc)
    anom.to_csv(os.path.join(a.out, "indices_daily_anom.csv"), float_format="%.6g")
    clim.index.name = "jour_de_saison"
    clim.to_csv(os.path.join(a.out, "climatologie_saisonniere.csv"), float_format="%.6g")

    # ---- contrôle de cohérence de signe de l'IVT avec les vents ERA5 (indépendants)
    sign_msgs = []
    if ivt_ds is not None:
        for s_ in SECTORS:
            try:
                ru = anom[f"{s_}__IVTU"].corr(anom[f"{s_}__U850"]); rv = anom[f"{s_}__IVTV"].corr(anom[f"{s_}__V850"])
                rc = anom[f"{s_}__IVTCONV"].corr(anom[f"{s_}__PR"])
            except KeyError:
                continue
            sign_msgs.append(f"[contrôle signe IVT] {s_}: r(IVTU,U850)={ru:+.2f}  r(IVTV,V850)={rv:+.2f}  r(IVTCONV,PR)={rc:+.2f}")
        for m_ in sign_msgs:
            print(m_)
        bad = [m_ for m_ in sign_msgs if "r(IVTU,U850)=-" in m_ and "r(IVTV,V850)=-" in m_]
        if len(bad) >= 2:
            print("!! ATTENTION : IVTU et IVTV sont corrélés NÉGATIVEMENT aux vents U850 et V850 dans plusieurs secteurs.")
            print("   Un IVT correct doit être corrélé POSITIVEMENT à ces vents (r ~ +0.5 à +0.8). Convention de signe probablement")
            print("   inversée dans le fichier IVT : relancer avec --ivt-sign -1 (la norme IVT n'est pas affectée).")
        elif sign_msgs:
            print("   (signes cohérents : IVTU~U850 et IVTV~V850 positifs)")

    # ---- rapport QC
    L = list(sign_msgs)
    L.append(f"Période {y0}-{y1}, {len(raw)} jours, polynôme degré {a.poly}, retrait moyenne annuelle = {a.remove_year_mean}")
    L.append("\nVariable | NaN% | moyenne brute | écart-type anomalie | autocorr lag-1 (anomalie)")
    for c in raw.columns:
        an = anom[c].astype(float)
        r1 = an.autocorr(1) if an.notna().sum() > 10 else np.nan
        L.append(f"{c:24s} {raw[c].isna().mean()*100:5.1f}  {raw[c].mean():12.4g}  {an.std():10.4g}  {r1:6.2f}")
    for s in SECTORS:
        wanted = ["PR", "OLR", "IVTCONV", "IVTV", "IVTU", "V850", "U850", "U700", "QV_L", "CONV_L"]
        cols = [f"{s}__{v}" for v in wanted if f"{s}__{v}" in anom.columns] + ["COMMON__PGRAD", "COMMON__SST_ATL3"]
        d = anom[cols].dropna()
        R = d.corr().values
        vif = np.diag(np.linalg.pinv(R))
        L.append(f"\n== Secteur {s} : corrélations des anomalies (lag 0) et VIF (jeu complet) ==")
        L.append(d.corr().round(2).to_string())
        L.append("VIF : " + ", ".join(f"{c.split('__')[1]}={v:.1f}" for c, v in zip(cols, vif)))
        L.append("   (VIF > 5-10 : colinéarité forte ; ne pas mettre ensemble dans le réseau principal des variables très liées, ex. V850 et IVTV)")
    open(os.path.join(a.out, "qc_report.txt"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("\nTerminé ->", a.out)


if __name__ == "__main__":
    main()
