"""End-to-end example for one Sentinel-3 OLCI scene: Level-1 radiance -> lake-scene Rrs -> water-quality products.

    python scripts/process_scene.py --l1 S3A_OL_1_EFR____20260804T150851_..._NR_004.SEN3 \
        --lakes data/products/lake_polygons.geojson --weights weights --out scene_products.csv

--l1     an unzipped OL_1_EFR product (*.SEN3 directory) from the Copernicus Data Space Ecosystem
--lakes  lake outlines (GeoJSON polygons, property osm_id); the released outlines cover the lakes of the paper
--lakes-table  data/products/lakes.csv (default): each lake's characteristic Rrs and Secchi depth, for the per-scene Secchi depth
--save-inputs  optional CSV of the lake-scene input rows (median top-of-atmosphere reflectance, ancillary data, geometry)

For each lake with clean pixels in the scene the output gives the lake-scene Rrs (16 bands), the products computed from that one
spectrum, and the per-scene Secchi depth. The validated products of the paper are lake-level products from the characteristic
spectrum (May-October trimmed mean over many scenes, data/products/lakes.csv); a product from a single scene is noisier.
The per-scene Secchi depth is validated for +-7-day composites (here a composite of one scene) and needs the lake's characteristic
values, so it is given only for lakes in lakes.csv."""
import os, sys, argparse, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from learned_ac.olci_l1 import scene_rows
from learned_ac.models import Chain, read_csv
from learned_ac.constants import BANDS
from learned_ac.features import secchi_scene_row

ap = argparse.ArgumentParser()
ap.add_argument("--l1", required=True); ap.add_argument("--lakes", default="data/products/lake_polygons.geojson")
ap.add_argument("--lakes-table", default="data/products/lakes.csv"); ap.add_argument("--weights", default="weights"); ap.add_argument("--out", default="scene_products.csv")
ap.add_argument("--save-inputs", default=None, help="also write the lake-scene input rows of the correction (CSV)")
a = ap.parse_args(); t0 = time.time()

G = json.load(open(a.lakes))
lakes = [(int(f["properties"]["osm_id"]), f["geometry"]["coordinates"][0]) for f in G["features"] if f["geometry"]["type"] == "Polygon"]
rows = scene_rows(a.l1, lakes)
print(f"{len(rows)} of {len(lakes)} lakes have clean pixels in the scene ({time.time() - t0:.0f} s)", flush=True)
if not len(rows): sys.exit(0)
if a.save_inputs: rows.to_csv(a.save_inputs, index=False, float_format="%.17g")

C = Chain.load(a.weights)
R = C.correct(rows); ok = np.all(np.isfinite(R) & (R > 0), 1)
out = rows[["lake_id", "satellite_date", "npx", "lat", "lon", "sza"]].rename(columns={"npx": "n_clean_px"}).reset_index(drop=True)
for k, b in enumerate(BANDS): out[f"Rrs_{b}"] = R[:, k]
P = C.lake_products(R[ok], rows.npx.values[ok])
for c in P.columns: out.loc[ok, f"scene_{c}"] = P[c].values

# per-scene Secchi depth for lakes with a characteristic spectrum and Secchi depth
if os.path.exists(a.lakes_table):
    L = read_csv(a.lakes_table).set_index("osm_id"); out["secchi_m_per_scene"] = np.nan; idx, X, nm = [], [], []
    for i, r in out[ok].iterrows():
        if r.lake_id in L.index and np.isfinite(L.at[r.lake_id, "secchi_m"]):
            Lc = L.loc[r.lake_id]; idx.append(i); nm.append(float(Lc.secchi_m))
            X.append(secchi_scene_row(R[i], np.round(Lc[[f"Rrs_{b}" for b in BANDS]].values.astype(float), 7), Lc.centroid_lat, Lc.centroid_lon,
                                      r.satellite_date.timetuple().tm_yday, Lc.secchi_m))
    if idx: out.loc[idx, "secchi_m_per_scene"] = C.scene_secchi(np.array(X), np.array(nm))
out.to_csv(a.out, index=False, float_format="%.6g")
print(f"wrote {a.out}: {int(ok.sum())} lake-scenes ({time.time() - t0:.0f} s)")
