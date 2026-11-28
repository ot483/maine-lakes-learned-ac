"""Rebuild the weekly per-scene Secchi depth (data/products/secchi_weekly.parquet) from the released lake-scene Rrs.
    python scripts/weekly_secchi.py --data data --weights weights --out secchi_weekly_rebuilt.parquet
For every lake with a characteristic Secchi depth and every Thursday from May to October, the +-7-day composite is the pixel-weighted
median of the lake-scene spectra (at least 3 clean pixels); the per-scene model predicts its log departure from the lake's characteristic
value. Lakes are processed in the order of lakes.csv and the rows predicted in batches of 2,000, as in the deployment."""
import os, sys, argparse, datetime as dt, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from learned_ac.models import Chain, read_csv
from learned_ac.features import wmed, secchi_scene_row
from learned_ac.constants import BANDS

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--weights", default="weights")
ap.add_argument("--out", default="secchi_weekly_rebuilt.parquet"); a = ap.parse_args(); W = 7
L = read_csv(os.path.join(a.data, "products", "lakes.csv"))
S = pd.read_parquet(os.path.join(a.data, "products", "lake_scene_rrs.parquet")); S["od"] = pd.to_datetime(S.datetime_utc).map(lambda t: t.toordinal())
SC = {o: (g.od.values, g[[f"Rrs_{b}" for b in BANDS]].values, g.n_clean_px.values.astype(float)) for o, g in S.groupby("osm_id")}
X, meta = [], []
for r in L.itertuples(index=False):
    Rc = np.array([getattr(r, f"Rrs_{b}") for b in BANDS], float)
    if not (r.secchi_m > 0) or not np.all(np.isfinite(Rc) & (Rc > 0)) or r.osm_id not in SC: continue
    Rc = np.round(Rc, 7); od, R, w = SC[r.osm_id]
    t0 = dt.date.fromordinal(int(od.min())); c = (t0 + dt.timedelta(days=(3 - t0.weekday()) % 7)).toordinal()
    while c <= od.max():
        d = dt.date.fromordinal(c)
        if 5 <= d.month <= 10:
            i = np.where(np.abs(od - c) <= W)[0]
            if len(i) and w[i].sum() >= 3:
                X.append(secchi_scene_row(wmed(R[i], w[i]), Rc, r.centroid_lat, r.centroid_lon, d.timetuple().tm_yday, r.secchi_m))
                meta.append((r.osm_id, d, len(i), int(w[i].sum()), r.secchi_m))
        c += 7
print("lake-weeks", len(X), flush=True)
C = Chain.load(a.weights); M = pd.DataFrame(meta, columns=["osm_id", "week_center", "n_scenes", "n_px", "normal_m"])
sec = C.scene_secchi(np.array(X), M.normal_m.values)
M["secchi_m"] = sec.round(2); M["ratio_to_normal"] = (sec / M.normal_m.values).round(3)
M["tier"] = np.where(M.n_px >= 100, "high", np.where(M.n_px >= 10, "medium", "low")); M["week_center"] = pd.to_datetime(M.week_center)
M.to_parquet(a.out, index=False); print("wrote", a.out)
ref = os.path.join(a.data, "products", "secchi_weekly.parquet")
if os.path.exists(ref):
    Q = pd.read_parquet(ref)[["osm_id", "week_center", "secchi_m"]]; Q["week_center"] = pd.to_datetime(Q.week_center)
    J = M.merge(Q, on=["osm_id", "week_center"], suffixes=("", "_released"))
    print(f"matched {len(J)} of {len(M)} rebuilt and {len(Q)} released lake-weeks; identical {np.mean(J.secchi_m == J.secchi_m_released):.1%}; "
          f"median |rel diff| {np.median(np.abs(J.secchi_m / J.secchi_m_released - 1)):.1e}")
