"""Fit every model of the paper from the released training tables and save them with checksums.
    python scripts/fit_models.py --data data --out weights
Needs a CUDA GPU (a few minutes on an RTX 3080); on CPU TabPFN is very slow and agrees only to about 1e-3 in log units.
The calibration maps are refitted here as deployed (inner grouped cross-validation on the training rows)."""
import os, sys, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from learned_ac.models import Chain, fit_ac, fit_products, load_training, sha256

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="weights"); a = ap.parse_args()
T = load_training(os.path.join(a.data, "training")); t0 = time.time()
ac = fit_ac(T["ac"]); print(f"correction: 16 targets fitted on {len(T['ac'])} matchups ({time.time() - t0:.0f} s)", flush=True)
prod, cal = fit_products(T); print(f"products fitted ({time.time() - t0:.0f} s)", flush=True)
ck = os.path.expanduser("~/.cache/tabpfn")
extra = {"tabpfn_checkpoints_sha256": {f: sha256(os.path.join(ck, f)) for f in sorted(os.listdir(ck)) if f.startswith("tabpfn-v2-")} if os.path.isdir(ck) else {},
         "training_tables_sha256": {f: sha256(os.path.join(a.data, "training", f)) for f in sorted(os.listdir(os.path.join(a.data, "training")))}}
Chain(ac, prod, cal).save(a.out, extra); print("saved", a.out)
