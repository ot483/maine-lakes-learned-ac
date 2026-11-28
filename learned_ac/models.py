"""The fitted models of the paper: the learned atmospheric correction and the water-quality models, with their calibrations.

Every model is a TabPFN v2 regressor or classifier (tabpfn 2.0.9, default checkpoint, random_state 0) fitted on the tables in
data/training. fit_ac() and fit_products() reproduce the deployed models; on the same GPU the refit is bit-identical, so the saved weights
(weights/*.joblib) and a refit from the tables give the same predictions. Row order matters and is that of the tables.
TabPFN 2.0.9 predictions also depend slightly (up to about 0.4%) on which rows are predicted together; the deployed chain predicted
lake-scenes in batches of 5,000, the lake products of all lakes at once and the Secchi depth in batches of 1,000."""
import os, json, gc, hashlib
import numpy as np
import pandas as pd
from .constants import BANDS, FEATS_AC, F22, SECCHI_CHAR, SECCHI_SCENE, SECCHI_SCENE_DROP, CHL_CLASS_THRESHOLD
from .features import to_targets, from_targets, feats22_matrix, secchi_char_X, secchi_scene_row

PRODUCTS = ("chl", "chl_class", "true_color", "doc", "acdom", "secchi_char", "secchi_scene", "chl_fullrange")

def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"

def _reg(limits=True):
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(device=_device(), ignore_pretraining_limits=limits)

def _free():
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass

def predict_chunked(m, X, bs=2000):
    return np.concatenate([np.asarray(m.predict(X[i:i + bs])) for i in range(0, len(X), bs)]) if len(X) else np.zeros(0)

# ---------------- fitting (the deployed recipes) ----------------
def fit_ac(ac):
    """16 regressors, one per spectral-shape target, on all GLORIA matchups (ac_matchups.csv)."""
    X = ac[FEATS_AC].values; T = to_targets(ac[[f"rrs_{b}" for b in BANDS]].values); M = {}
    for k in range(16):
        m = np.isfinite(T[:, k]); r = _reg(limits=False); r.fit(X[m], T[m, k]); M[k] = r
    return M

def _xy(df, label):
    return df[F22].values.astype(float), df[label].values.astype(float)

def fit_products(T):
    """T: dict of DataFrames from data/training. Returns the fitted product models and the Secchi calibration map."""
    from tabpfn import TabPFNClassifier
    from sklearn.model_selection import KFold
    M, cal = {}, {}
    X, y = _xy(T["chl"][T["chl"].set == "training"], "chl_a_ugL")
    M["chl"] = _reg(); M["chl"].fit(X, np.log10(y))
    M["chl_class"] = TabPFNClassifier(device=_device(), ignore_pretraining_limits=True); M["chl_class"].fit(X, (y > CHL_CLASS_THRESHOLD).astype(int))
    for p, lab in (("true_color", "true_color_PtCo"), ("doc", "doc_mgL")):
        X, y = _xy(T[p], lab); M[p] = _reg(); M[p].fit(X, np.log10(y))          # training rows then the Maine rows, as deployed
    X, y = _xy(T["acdom"], "acdom440_m-1"); M["acdom"] = _reg(); M["acdom"].fit(X, np.log10(y))
    # calibration maps of the four products, refitted as deployed: inner grouped 5-fold prediction of all training rows, then quantile
    # mapping (DOC: all rows; true color and chlorophyll-a: Maine rows) or variance matching (aCDOM(440))
    from sklearn.model_selection import GroupKFold
    u = np.linspace(0, 1, 101)
    for p, lab, how in (("doc", "doc_mgL", "QM"), ("true_color", "true_color_PtCo", "QMm"), ("chl", "chl_a_ugL", "QMm"), ("acdom", "acdom440_m-1", "VM")):
        D = T[p]; X, y = D[F22].values.astype(float), np.log10(D[lab].values.astype(float))
        if p in ("doc", "true_color"):   # Maine rows were grouped by row number in the deployed calibration
            tr = (D.set == "training").values; g = np.concatenate([D.group.values[tr].astype(str), np.array([f"M{i}" for i in range((~tr).sum())])]); maine = ~tr
        else: g = D.group.values.astype(str); maine = (D.maine.values == 1) if p == "chl" else None
        o = np.full(len(y), np.nan)
        for a_, b_ in GroupKFold(5).split(X, groups=g):
            r = _reg(); r.fit(X[a_], y[a_]); o[b_] = r.predict(X[b_]); del r; _free()
        if how == "VM": cal[p] = {"method": "VM", "k": float(np.std(y) / np.std(o)), "mu_log10": float(y.mean())}
        else:
            m = maine if how == "QMm" else np.ones(len(y), bool)
            cal[p] = {"method": how, "n_fit": int(m.sum()), "q_pred_log10": np.quantile(o[m], u).tolist(), "q_obs_log10": np.quantile(y[m], u).tolist()}
    # characteristic Secchi depth: 28 inputs, label = lake median DEP Secchi depth; quantile map from an inner 5-fold prediction
    S = T["secchi_char"]; S = S[S.label_secchi_m.notna()]; X, y = S[SECCHI_CHAR].values.astype(float), np.log10(S.label_secchi_m.values)
    io = np.full(len(y), np.nan)
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        r = _reg(); r.fit(X[a], y[a]); io[b] = r.predict(X[b]); del r; _free()
    u = np.linspace(0, 1, 101); cal["secchi_char"] = {"method": "QM", "q_pred_log10": np.quantile(io, u).tolist(), "q_obs_log10": np.quantile(y, u).tolist()}
    M["secchi_char"] = _reg(); M["secchi_char"].fit(X, y)
    # per-scene Secchi depth: log departure of the dated reading from the lake's characteristic value
    Q = T["secchi_scene"]; cols = [c for c in SECCHI_SCENE if c not in SECCHI_SCENE_DROP]
    M["secchi_scene"] = _reg(); M["secchi_scene"].fit(Q[cols].values.astype(float), (np.log(Q.label_secchi_m) - np.log(Q.normal_m)).values)
    # full-range chlorophyll-a: well-resolved lakes of all regions, variance matching on the in-sample prediction
    F = T["chl_fullrange"]; F = F[F.clean_tier == 1]; X, y = F[F22].values.astype(float), np.log10(F.chl_a_ugL.values)
    M["chl_fullrange"] = _reg(); M["chl_fullrange"].fit(X, y); pin = M["chl_fullrange"].predict(X)
    cal["chl_fullrange"] = {"method": "VM_insample", "mu_obs_log10": float(y.mean()), "mu_pred_log10": float(pin.mean()), "k": float(y.std() / max(pin.std(), 1e-6))}
    return M, cal

# ---------------- calibration ----------------
def calibrate(name, p_log10, cal):
    c = cal[name]
    if c["method"] in ("QM", "QMm"): return np.interp(p_log10, c["q_pred_log10"], c["q_obs_log10"])
    if c["method"] == "VM": return c["mu_log10"] + c["k"] * (p_log10 - c["mu_log10"])
    if c["method"] == "VM_insample": return c["mu_obs_log10"] + (p_log10 - c["mu_pred_log10"]) * c["k"]
    raise ValueError(c["method"])

# ---------------- the chain ----------------
class Chain:
    """Load with Chain.load(weights_dir). correct() maps lake-scene top-of-atmosphere rows to Rrs; lake_products() maps a characteristic
    spectrum to the deployed products; scene_secchi() gives the per-scene Secchi depth."""
    def __init__(self, ac, prod, cal):
        self.ac, self.m, self.cal = ac, prod, cal

    @classmethod
    def load(cls, wdir):
        import joblib
        man = json.load(open(os.path.join(wdir, "manifest.json")))
        for f, h in man["sha256"].items():
            if sha256(os.path.join(wdir, f)) != h: raise IOError(f"checksum mismatch: {f}")
        ac = {k: joblib.load(os.path.join(wdir, f"ac_target{k:02d}.joblib")) for k in range(16)}
        prod = {p: joblib.load(os.path.join(wdir, f"{p}.joblib")) for p in PRODUCTS}
        return cls(ac, prod, json.load(open(os.path.join(wdir, "calibration_maps.json"))))

    def save(self, wdir, extra=None):
        import joblib, tabpfn, sklearn, torch
        os.makedirs(wdir, exist_ok=True); files = []
        for k, m in self.ac.items(): f = f"ac_target{k:02d}.joblib"; joblib.dump(m, os.path.join(wdir, f), compress=3); files.append(f)
        for p, m in self.m.items(): f = f"{p}.joblib"; joblib.dump(m, os.path.join(wdir, f), compress=3); files.append(f)
        json.dump(self.cal, open(os.path.join(wdir, "calibration_maps.json"), "w"), indent=1); files.append("calibration_maps.json")
        man = {"versions": {"tabpfn": tabpfn.__version__, "scikit-learn": sklearn.__version__, "torch": torch.__version__, "numpy": np.__version__,
                            "pandas": pd.__version__}, "sha256": {f: sha256(os.path.join(wdir, f)) for f in files}, **(extra or {})}
        json.dump(man, open(os.path.join(wdir, "manifest.json"), "w"), indent=1)

    def correct(self, rows):
        """rows: DataFrame with the 49 inputs of constants.FEATS_AC (olci_l1.scene_rows gives them). Returns n x 16 Rrs (sr^-1)."""
        X = rows[FEATS_AC].values.astype(float); ok = np.isfinite(X).all(1); T = np.full((len(X), 16), np.nan)
        for k in range(16): T[ok, k] = predict_chunked(self.ac[k], X[ok], 5000)
        return from_targets(T)

    def products(self, R):
        """R: n x 16 characteristic Rrs. Chlorophyll-a, true color, DOC and aCDOM(440) (raw and calibrated), P(chl > 2.9) and full-range
        chlorophyll-a. As deployed, each raw value is rounded to its stored precision and the calibration acts on the rounded value."""
        R = np.atleast_2d(np.asarray(R, float)); Xc, Xs = feats22_matrix(R, "chl"), feats22_matrix(R, "std"); out = pd.DataFrame(index=range(len(R)))
        for p, X, col in (("chl", Xc, "chl_a_ugL"), ("true_color", Xs, "true_color_PtCo"), ("doc", Xs, "doc_mgL"), ("acdom", Xs, "acdom440_m-1")):
            v = pround(10 ** np.asarray(self.m[p].predict(X)), NDEC[col]); out[col] = v
            out[col + "_cal"] = pround(10 ** calibrate(p, np.log10(v), self.cal), NDEC[col])
        out["p_chl_above_2.9"] = pround(self.m["chl_class"].predict_proba(Xc)[:, 1], 3)
        lp = np.asarray(self.m["chl_fullrange"].predict(Xc)); out["chl_a_fullrange_ugL_cal"] = pround(10 ** calibrate("chl_fullrange", lp, self.cal), 2)
        return out

    def secchi(self, R, P, pooled_px):
        """Characteristic Secchi depth (raw, calibrated; m) from Rrs, the products P (DataFrame from products()) and the pooled clean pixels.
        The deployed model was fed the stored values: Rrs rounded to 7 decimals and the rounded products."""
        Xq = secchi_char_X(np.round(np.atleast_2d(np.asarray(R, float)), 7), P.true_color_PtCo.values, P.doc_mgL.values, P.chl_a_ugL.values,
                           P["acdom440_m-1"].values, np.asarray(pooled_px, float))
        lp = predict_chunked(self.m["secchi_char"], Xq, 1000)
        return pd.DataFrame({"secchi_m": pround(10 ** lp, 2), "secchi_m_cal": pround(10 ** calibrate("secchi_char", lp, self.cal), 2)})

    def lake_products(self, R, pooled_px):
        """All products of the paper for n characteristic spectra (predicted together, as one batch)."""
        P = self.products(R); return pd.concat([P, self.secchi(R, P, pooled_px)], axis=1)

    def scene_secchi(self, X53, normal_m):
        """Per-scene Secchi depth = characteristic value x exp(0.5 x predicted log departure), for rows of the 53 inputs of
        features.secchi_scene_row (a +-7-day composite of lake-scene spectra, here possibly of one scene, against the lake's characteristic
        spectrum) and the lake's characteristic Secchi depth (raw). Predicted in batches of 2,000 as in the weekly deployment."""
        keep = [i for i, c in enumerate(SECCHI_SCENE) if c not in SECCHI_SCENE_DROP]
        d = predict_chunked(self.m["secchi_scene"], np.atleast_2d(np.asarray(X53, float))[:, keep], 2000)
        return np.asarray(normal_m, float) * np.exp(0.5 * d)

NDEC = {"chl_a_ugL": 2, "true_color_PtCo": 1, "doc_mgL": 2, "acdom440_m-1": 3}
def pround(x, nd):
    """Python rounding of each value in float64 (the deployed chain stored round(float(v), nd))."""
    return np.array([round(float(v), nd) for v in np.ravel(x)])

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def load_training(tdir):
    names = {"ac": "ac_matchups.csv", "chl": "chl_matrix.csv", "true_color": "true_color_matrix.csv", "doc": "doc_matrix.csv",
             "acdom": "acdom_matrix.csv", "secchi_char": "secchi_matrix.csv", "secchi_scene": "secchi_scene_matrix.csv", "chl_fullrange": "chl_fullrange_matrix.csv"}
    return {k: read_csv(os.path.join(tdir, f)) for k, f in names.items()}

def read_csv(path, **kw):
    """Exact float parsing: TabPFN outputs change measurably with input changes as small as 1e-14."""
    return pd.read_csv(path, float_precision="round_trip", **kw)
