"""Sentinel-3 OLCI Level-1 EFR reader: top-of-atmosphere reflectance and ancillary data for the pixels inside a lake outline,
the clean-pixel screen and the lake-scene input row of the correction (Sections 2.1.2 and 2.2 of the paper).
Needs netCDF4 and matplotlib. Input: an unzipped *.SEN3 directory from the Copernicus Data Space Ecosystem."""
import os, math, datetime as dt
import numpy as np
from netCDF4 import Dataset
from matplotlib.path import Path
from .constants import B21, ANC_L1, REJECT_FLAGS, NIR_MAX
from .features import solar_zenith, add_phys

def load_scene(safe):
    """Reads the arrays the extraction needs from one OL_1_EFR product directory."""
    f = lambda n: Dataset(os.path.join(safe, n))
    g = f("geo_coordinates.nc"); LAT = np.array(g["latitude"][:]); LON = np.array(g["longitude"][:]); g.close()
    tg = f("tie_geometries.nc"); SZA = np.array(tg["SZA"][:]); tg.close()
    tc = f("tie_geo_coordinates.nc"); TLAT = np.array(tc["latitude"][:]); TLON = np.array(tc["longitude"][:]); tc.close()
    tm = f("tie_meteo.nc"); MET = {k: np.array(tm[k][:]) for k in ANC_L1 if k in tm.variables}; tm.close()
    ic = f("instrument_data.nc"); SF = np.ma.filled(ic["solar_flux"][:], np.nan).astype(float)
    DET = np.ma.filled(ic["detector_index"][:], -1).astype(int); ic.close()
    if SF.ndim > 2: SF = SF.reshape(SF.shape[0], -1)
    BAND = {}
    for b in B21:
        fn = os.path.join(safe, f"{b}_radiance.nc")
        if os.path.exists(fn): d = Dataset(fn); BAND[b] = np.ma.filled(d[f"{b}_radiance"][:], np.nan).astype(float); d.close()
    qc = f("qualityFlags.nc"); qv = qc["quality_flags"]; REJ = 0
    for nm, mk in zip(qv.flag_meanings.split(), [int(x) for x in np.array(qv.flag_masks).ravel()]):
        if nm.split("@")[0] in REJECT_FLAGS: REJ |= mk
    QF = np.ma.filled(qv[:], 0).astype("int64"); qc.close()
    tt = f("time_coordinates.nc"); T = np.ma.filled(tt["time_stamp"][:], 0).astype("int64"); tt.close()   # microseconds since 2000-01-01, per row
    return dict(LAT=LAT, LON=LON, SZA=SZA, TLAT=TLAT, TLON=TLON, MET=MET, SF=SF, DET=DET, BAND=BAND, QF=QF, REJ=REJ, T=T)

def nearest_tie(sc, lat, lon):
    """Index of the nearest tie point in (lat, lon) degrees (the deployed chain takes geometry and meteorology from it, without
    interpolation). A k-d tree gives the same nearest point as the brute-force search of the deployment, much faster."""
    if "TREE" not in sc:
        from scipy.spatial import cKDTree
        sc["TREE"] = cKDTree(np.column_stack([sc["TLAT"].ravel(), sc["TLON"].ravel()]))
    _, idx = sc["TREE"].query(np.column_stack([lat, lon])); nc = sc["TLAT"].shape[1]
    return idx // nc, idx % nc

def _hash(LAT, LON, res=0.02):
    """Bins the scene's pixels into ~2 km cells so that each lake looks only at nearby pixels."""
    fin = np.isfinite(LAT) & np.isfinite(LON); rows, cols = np.where(fin)
    la = LAT[rows, cols]; lo = LON[rows, cols]; lat0 = float(la.min()); lon0 = float(lo.min())
    gi = np.floor((la - lat0) / res).astype(np.int64); gj = np.floor((lo - lon0) / res).astype(np.int64)
    NJ = int(gj.max()) + 1; key = gi * NJ + gj; order = np.argsort(key, kind="stable")
    key_s = key[order]; uniq, start = np.unique(key_s, return_index=True); end = np.append(start[1:], len(key_s))
    return dict(res=res, lat0=lat0, lon0=lon0, NJ=NJ, kd={int(k): (int(s), int(e)) for k, s, e in zip(uniq, start, end)},
                rows=rows[order], cols=cols[order])

def polygon_pixels(sc, ring):
    """Rows and columns of the pixels whose centre falls inside the lake's outer ring [[lon, lat], ...]."""
    if "HASH" not in sc: sc["HASH"] = _hash(sc["LAT"], sc["LON"])
    H = sc["HASH"]; xy = np.asarray(ring, float); res = H["res"]
    gi0 = int(np.floor((xy[:, 1].min() - H["lat0"]) / res)) - 1; gi1 = int(np.floor((xy[:, 1].max() - H["lat0"]) / res)) + 1
    gj0 = int(np.floor((xy[:, 0].min() - H["lon0"]) / res)) - 1; gj1 = int(np.floor((xy[:, 0].max() - H["lon0"]) / res)) + 1
    seg = [H["kd"][gi * H["NJ"] + gj] for gi in range(max(gi0, 0), gi1 + 1) for gj in range(max(gj0, 0), gj1 + 1) if gi * H["NJ"] + gj in H["kd"]]
    if not seg: return None
    rows = np.concatenate([H["rows"][s:e] for s, e in seg]); cols = np.concatenate([H["cols"][s:e] for s, e in seg])
    ins = Path(xy).contains_points(np.column_stack([sc["LON"][rows, cols], sc["LAT"][rows, cols]]))
    return (rows[ins], cols[ins]) if ins.any() else None

def extract_pixels(sc, rows, cols):
    """Per-pixel rhot = pi L / (F0 cos(SZA)) in 21 bands (F0 per detector), ancillary data and the clean-pixel mask."""
    lat = sc["LAT"][rows, cols]; lon = sc["LON"][rows, cols]; SF, DET = sc["SF"], sc["DET"]
    valid = ((sc["QF"][rows, cols] & sc["REJ"]) == 0) & (DET[rows, cols] >= 0)
    det = np.clip(DET[rows, cols], 0, SF.shape[1] - 1)
    tr, tcc = nearest_tie(sc, lat, lon); cossz = np.cos(np.radians(sc["SZA"][tr, tcc]))
    px = {}
    for b in B21:
        if b in sc["BAND"]:
            L = sc["BAND"][b][rows, cols]; F0 = SF[int(b[2:]) - 1][det]
            with np.errstate(invalid="ignore", divide="ignore"): px[f"rhot_{b}"] = np.where(cossz > 0, math.pi * L / (F0 * cossz), np.nan)
        else: px[f"rhot_{b}"] = np.full(lat.shape, np.nan)
    for k, short in ANC_L1.items(): px[short] = sc["MET"][k][tr, tcc] if k in sc["MET"] else np.full(lat.shape, np.nan)
    nir = px["rhot_Oa17"]                                          # 865 nm: clear water is nearly black, cloud, snow and land are bright
    px["clean"] = valid & np.isfinite(nir) & (nir <= NIR_MAX)
    px["lat"], px["lon"] = lat, lon
    px["time"] = sc["T"][rows]
    return px

def lake_time(px):
    """Acquisition time of the lake: median row time of its pixels (UTC)."""
    us = int(np.median(px["time"])); return dt.datetime(2000, 1, 1) + dt.timedelta(microseconds=us)

def lake_scene_row(px, when=None):
    """Input row of the correction for one lake-scene: the median rhot of the clean pixels with all 21 bands finite and > 0, the
    median ancillary data and the mean ephemeris solar zenith. Returns None if the lake has no such pixel."""
    M = np.column_stack([px[f"rhot_{b}"] for b in B21]); ok = px["clean"] & np.all(np.isfinite(M) & (M > 0), axis=1)
    if not ok.any(): return None
    when = when or lake_time(px)
    la, lo = px["lat"][ok], px["lon"][ok]
    r = {"satellite_date": when, "npx": int(ok.sum()), "lat": float(np.median(la)), "lon": float(np.median(lo)),
         "sza": float(np.mean(solar_zenith(la, lo, when)))}
    r.update({f"rhot_{b}": float(v) for b, v in zip(B21, np.median(M[ok], 0))})
    for short in ANC_L1.values():
        v = px[short][ok]; v = v[np.isfinite(v)]; r[short] = float(np.median(v)) if len(v) else np.nan
    return r

def scene_rows(safe, lakes):
    """lakes: iterable of (lake_id, outer ring). Returns a DataFrame of lake-scene input rows (with physics inputs added)."""
    import pandas as pd
    sc = load_scene(safe); out = []
    for lid, ring in lakes:
        pp = polygon_pixels(sc, ring)
        if pp is None: continue
        r = lake_scene_row(extract_pixels(sc, *pp))
        if r is not None: r["lake_id"] = lid; out.append(r)
    return add_phys(pd.DataFrame(out)) if out else pd.DataFrame()
