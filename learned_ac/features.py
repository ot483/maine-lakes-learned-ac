"""Inputs of the correction and of the water-quality models, computed exactly as in the deployed chain.
All functions take numpy arrays; Rrs is above-water remote-sensing reflectance (sr^-1) in the 16 bands of constants.BANDS."""
import math
import numpy as np
import pandas as pd
from .constants import BANDS, VIS, I560

# ---------------- solar geometry ----------------
def solar_zenith(lat, lon, t):
    """NOAA solar position (degrees). lat/lon arrays or scalars, t one UTC datetime."""
    doy = t.timetuple().tm_yday; hr = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (7.5e-5 + 1.868e-3 * np.cos(g) - 3.2077e-2 * np.sin(g) - 1.4615e-2 * np.cos(2 * g) - 4.0849e-2 * np.sin(2 * g))
    dec = (6.918e-3 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 6.758e-3 * np.cos(2 * g) + 9.07e-4 * np.sin(2 * g)
           - 2.697e-3 * np.cos(3 * g) + 1.48e-3 * np.sin(3 * g))
    ha = np.radians((hr * 60 + eqt + 4 * np.asarray(lon)) / 4 - 180); la = np.radians(np.asarray(lat))
    return np.degrees(np.arccos(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)))

def add_phys(df):
    """Adds airmass and the NIR-difference / NIR-ratio inputs. df needs rhot_*, and sza (or lat, lon, time)."""
    df = df.copy()
    if "sza" not in df: df["sza"] = [float(solar_zenith(a, o, t)) for a, o, t in zip(df.lat, df.lon, df.time)]
    df["airmass"] = 1 / np.cos(np.radians(df.sza))
    for b in VIS:
        df[f"d865_{b}"] = df[f"rhot_{b}"] - df["rhot_Oa17"]
        df[f"r865_{b}"] = df[f"rhot_{b}"] / df["rhot_Oa17"].clip(lower=1e-4)
    return df

# ---------------- spectral-shape targets of the correction ----------------
def to_targets(Y):
    """Rrs (n x 16) -> log10 Rrs(560) and log10(Rrs_b / Rrs_560) for the other 15 bands."""
    L = np.log10(np.where(Y > 0, Y, np.nan)); T = L - L[:, [I560]]; T[:, I560] = L[:, I560]; return T
def from_targets(T):
    L = T + T[:, [I560]]; L[:, I560] = T[:, I560]; return 10 ** L

# ---------------- aggregation ----------------
def wtrim(R, w):
    """Pixel-weighted 10-90% trimmed mean per band (R: scenes x bands, w: clean pixels per scene): the characteristic spectrum."""
    out = []
    for k in range(R.shape[1]):
        v = R[:, k]; o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum(); keep = o[(cw >= .10) & (cw - w[o] / w.sum() <= .90)]
        if not len(keep): keep = o
        out.append(np.average(v[keep], weights=w[keep]))
    return np.array(out)

def wmed(R, w):
    """Pixel-weighted median per band: the +-7-day composite of lake-scene spectra used by the per-scene Secchi depth."""
    out = []
    for k in range(R.shape[1]):
        o = np.argsort(R[:, k]); cw = np.cumsum(w[o]); out.append(R[o[np.searchsorted(cw, cw[-1] / 2)], k])
    return np.array(out)

# ---------------- chlorophyll-a, true color, DOC and aCDOM(440) inputs (22) ----------------
_I = {b: k for k, b in enumerate(BANDS)}
_WL = {"Oa02": 412., "Oa03": 442., "Oa04": 490., "Oa06": 560., "Oa08": 665.}
_AW = {"Oa02": 0.00455, "Oa03": 0.00707, "Oa04": 0.0150, "Oa06": 0.0619, "Oa08": 0.4290}

def qaa_chl(R):
    """QAA a_dg(443) as used for the chlorophyll-a inputs."""
    bbw = lambda wl: 0.5 * 0.00193 * (wl / 500.) ** -4.32
    g0, g1 = 0.089, 0.1245; Rr = {b: max(R[_I[b]], 1e-6) for b in _WL}; rrs = {b: Rr[b] / (0.52 + 1.7 * Rr[b]) for b in _WL}
    u = {b: (-g0 + math.sqrt(g0 * g0 + 4 * g1 * rrs[b])) / (2 * g1) for b in _WL}
    chi = math.log10((rrs["Oa03"] + rrs["Oa04"]) / (rrs["Oa06"] + 5 * rrs["Oa08"] / rrs["Oa04"] * rrs["Oa08"] + 1e-9) + 1e-9)
    a560 = _AW["Oa06"] + 10 ** (-1.146 - 1.366 * chi - 0.469 * chi * chi); bbp560 = max(u["Oa06"] * a560 / (1 - u["Oa06"]) - bbw(560.), 1e-5)
    eta = 2.0 * (1 - 1.2 * math.exp(-0.9 * rrs["Oa03"] / rrs["Oa06"])); a = {}
    for b in _WL:
        bbp = bbp560 * (560. / _WL[b]) ** eta; a[b] = (1 - u[b]) * (bbw(_WL[b]) + bbp) / max(u[b], 1e-6)
    zeta = 0.74 + 0.2 / (0.8 + rrs["Oa03"] / rrs["Oa06"]); xi = math.exp(0.015 * (442. - 412.))
    return max((a["Oa02"] - zeta * a["Oa03"]) / (xi - zeta) - (_AW["Oa02"] - zeta * _AW["Oa03"]) / (xi - zeta), 1e-4)

def qaa_std(R):
    """QAA a_dg(443) as used for the true color, DOC and aCDOM(440) inputs."""
    bbw = lambda w: 0.00193 * (w / 500.) ** -4.32; rrs = {b: R[_I[b]] for b in _WL}; u = {}
    for b in ["Oa02", "Oa03", "Oa04", "Oa06", "Oa08"]:
        u[b] = (-0.0895 + math.sqrt(max(0.0895 ** 2 + 4 * 0.125 * rrs[b], 0))) / (2 * 0.125)
    chi = math.log10((rrs["Oa03"] + rrs["Oa04"]) / (rrs["Oa06"] + 5 * rrs["Oa08"] / rrs["Oa04"] * rrs["Oa08"] + 1e-9) + 1e-9)
    a560 = _AW["Oa06"] + 10 ** (-1.146 - 1.366 * chi - 0.469 * chi * chi); bbp560 = max(u["Oa06"] * a560 / (1 - u["Oa06"]) - bbw(560.), 1e-5)
    eta = 2.0 * (1 - 1.2 * math.exp(-0.9 * rrs["Oa03"] / rrs["Oa06"])); a = {}
    for b in ["Oa02", "Oa03"]:
        bbp = bbp560 * (560. / _WL[b]) ** eta; a[b] = (1 - u[b]) * (bbw(_WL[b]) + bbp) / u[b]
    zeta = 0.74 + 0.2 / (0.8 + rrs["Oa03"] / rrs["Oa06"]); xi = math.exp(0.015 * (442. - 412.))
    return max((a["Oa02"] - zeta * a["Oa03"]) / (xi - zeta) - (_AW["Oa02"] - zeta * _AW["Oa03"]) / (xi - zeta), 1e-4)

def feats22(R, variant):
    """22 inputs (constants.F22) for one spectrum. variant 'chl' for chlorophyll-a, 'std' for true color, DOC and aCDOM(440)."""
    b = lambda w: R[_I[w]]; eps = 1e-6 if variant == "chl" else 1e-9
    try: lq = math.log((qaa_chl if variant == "chl" else qaa_std)(R) + 1e-4)
    except (ValueError, ZeroDivisionError): lq = np.nan
    return list(R) + [(b("Oa11") - b("Oa08")) / (b("Oa11") + b("Oa08") + eps), b("Oa11") / (b("Oa08") + eps),
                      b("Oa10") - (b("Oa08") + (b("Oa11") - b("Oa08")) * (681 - 665) / (709 - 665)), b("Oa06") / (b("Oa08") + eps),
                      b("Oa04") / (b("Oa06") + eps), lq]

def feats22_matrix(R, variant):
    return np.array([feats22(r, variant) for r in np.atleast_2d(R)], float)

# ---------------- Secchi depth inputs ----------------
def wq(R):
    """16 bands + NDCI, blue/green, green/red, 709/665 and FLH(681)."""
    R = np.atleast_2d(R); b = lambda w: R[:, _I[w]]; eps = 1e-6
    ndci = (b("Oa11") - b("Oa08")) / (b("Oa11") + b("Oa08") + eps); bg = b("Oa04") / (b("Oa06") + eps); gr = b("Oa06") / (b("Oa08") + eps)
    re = b("Oa11") / (b("Oa08") + eps); flh = b("Oa10") - (b("Oa08") + (b("Oa11") - b("Oa08")) * (681 - 665) / (709 - 665))
    return np.column_stack([R, ndci, bg, gr, re, flh])

_QW = {"Oa03": 442, "Oa04": 490, "Oa06": 560, "Oa08": 665}
_AWK = {442: 0.00707, 490: 0.0150, 560: 0.0596, 665: 0.429}
_BBW = {442: 0.00238, 490: 0.00151, 560: 0.000709, 665: 0.000341}
def qaa_kd_feats(R):
    """Kd(min) from QAA-v6 and Lee et al. (2005), and the Secchi depth of Lee et al. (2015)."""
    R = np.atleast_2d(R); g = lambda b: R[:, _I[b]]
    rrs = {wl: np.clip(g(b), 1e-6, None) for b, wl in _QW.items()}
    rrsb = {wl: rrs[wl] / (0.52 + 1.7 * rrs[wl]) for wl in rrs}
    g0, g1 = 0.089, 0.125
    u = {wl: (-g0 + np.sqrt(g0 * g0 + 4 * g1 * rrsb[wl])) / (2 * g1) for wl in rrsb}
    num = rrsb[442] + rrsb[490]; den = rrsb[560] + 5 * (rrsb[665] / np.clip(rrsb[490], 1e-6, None)) * rrsb[665]
    chi = np.log10(np.clip(num, 1e-6, None) / np.clip(den, 1e-6, None))
    a560 = _AWK[560] + 10 ** (-1.146 - 1.366 * chi - 0.469 * chi * chi)
    bbp560 = np.clip(u[560] * a560 / (1 - u[560]) - _BBW[560], 1e-6, None)
    Y = 2.0 * (1 - 1.2 * np.exp(-0.9 * rrsb[442] / np.clip(rrsb[560], 1e-6, None)))
    Kd = {}
    for b, wl in _QW.items():
        bbp = bbp560 * (560.0 / wl) ** Y; bb = _BBW[wl] + bbp
        a = (1 - u[wl]) * bb / np.clip(u[wl], 1e-6, None)
        Kd[wl] = a + 4.18 * (1 - 0.52 * np.exp(-10.8 * a)) * bb      # Lee et al. (2005) with the sun at zenith: (1 + 0.005 theta_s) = 1
    Kmat = np.column_stack([Kd[wl] for wl in [442, 490, 560, 665]]); Kdmin = np.clip(Kmat.min(1), 1e-4, None)
    wlmin = np.array([442, 490, 560, 665])[Kmat.argmin(1)]
    Rrs_at = np.array([rrs[w][i] for i, w in enumerate(wlmin)])
    Zsd = (1.0 / (2.5 * Kdmin)) * np.log(np.clip(np.abs(0.14 - Rrs_at), 1e-4, None) / 0.013)
    return np.column_stack([Kdmin, np.clip(Zsd, 0.05, 30)])

def secchi_char_X(R, true_color, doc, chl, acdom, pooled_px):
    """28 inputs of the characteristic Secchi model (constants.SECCHI_CHAR). The deployed model was fed the stored product
    values, i.e. Rrs rounded to 7 decimals and the rounded products (models.Chain.secchi does both)."""
    R = np.atleast_2d(R).astype(float)
    P = np.column_stack([np.log10(np.atleast_1d(v).astype(float)) for v in (true_color, doc, chl, acdom)] + [np.log10(np.atleast_1d(pooled_px).astype(float) + 1)])
    return np.column_stack([wq(R), qaa_kd_feats(R), P])

def feat25(R, lat, lon):
    return list(wq(R)[0]) + list(qaa_kd_feats(R)[0]) + [np.floor(lat / .5) * .5, np.floor(lon / .5) * .5]

def secchi_scene_row(R_composite, R_char, lat, lon, doy, normal):
    """53 inputs (constants.SECCHI_SCENE) of the per-scene Secchi model: the composite's inputs, their log ratio to those of the lake's
    characteristic spectrum, the day of year and log of the lake's characteristic (normal) Secchi depth."""
    f = np.array(feat25(R_composite, lat, lon), float); L = np.array(feat25(R_char, lat, lon), float)
    with np.errstate(divide="ignore", invalid="ignore"): D = np.where((f > 0) & (L > 0), np.log(f / L), f - L)
    return np.concatenate([f, D, [np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365), np.log(normal)]])
