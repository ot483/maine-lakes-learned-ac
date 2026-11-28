"""Check that the models in weights/ reproduce the released products.
    python scripts/verify_release.py --data data --weights weights
(1) the correction on data/examples/lake_scene_toa_batch1.csv, the first prediction batch of the deployment (5,000 lake-scenes),
    against the Rrs it produced;
(2) the products of every lake in data/products/lakes.csv from its characteristic Rrs, predicted in the deployment's batches
    (products: all lakes at once in product_batch_order; Secchi depth: batches of 1,000 in file order).
On the GPU type of the deployment (RTX 3080) both are identical; elsewhere expect differences of the order of 0.1-1%."""
import os, sys, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from learned_ac.models import Chain, read_csv
from learned_ac.features import add_phys
from learned_ac.constants import BANDS

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--weights", default="weights"); a = ap.parse_args()
C = Chain.load(a.weights)
def report(name, p, o):
    r = np.abs(p / o - 1); print(f"{name:24s} n={len(o):5d}  identical {np.mean(p == o):6.1%}  median |rel diff| {np.median(r):.1e}  max {r.max():.1e}")

E = add_phys(read_csv(os.path.join(a.data, "examples", "lake_scene_toa_batch1.csv")))
R = C.correct(E); O = E[[f"deployed_Rrs_{b}" for b in BANDS]].values
report("Rrs, 16 bands", R.ravel(), O.ravel())

L = read_csv(os.path.join(a.data, "products", "lakes.csv")); Rc = L[[f"Rrs_{b}" for b in BANDS]].values
o = np.argsort(L.product_batch_order.values); P = C.products(Rc[o]); P.index = o; P = P.sort_index()
S = C.secchi(Rc, P, L.pooled_clean_px.values)
for col in ("chl_a_ugL", "chl_a_ugL_cal", "true_color_PtCo", "true_color_PtCo_cal", "doc_mgL", "doc_mgL_cal", "acdom440_m-1", "acdom440_m-1_cal", "p_chl_above_2.9"):
    report(col, P[col].values, L[col].values)
for col in ("secchi_m", "secchi_m_cal"): report(col, S[col].values, L[col].values)
