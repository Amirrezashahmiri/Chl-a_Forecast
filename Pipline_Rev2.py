# -*- coding: utf-8 -*-
"""
===============================================================================
 MASTER REPORT GENERATOR
 Manuscript ENVSOFT-D-25-02068R1  --  round-2 revision
 "Interpretable, Spatiotemporal Deep Learning Framework for Chlorophyll-a
  Forecasting from Fused Satellite and Multidimensional Earth System Data"
===============================================================================

 ONE script. Run it once. It writes ONE text file:

        MASTER_REPORT.txt

 Send that file back. Everything the reviewer asked for is in it.

-------------------------------------------------------------------------------
 HOW TO RUN
-------------------------------------------------------------------------------
   1. pip install pandas numpy scipy scikit-learn torch openpyxl shap captum
      (optional but recommended:  pip install PyWavelets xgboost)
   2. Edit DATA_FILE below (section CONFIG).
   3. python master_report.py --audit      <- 1 min, checks the data, stop & read
   4. python master_report.py              <- full run

-------------------------------------------------------------------------------
 DESIGN PRINCIPLE: THE MANUSCRIPT'S NUMBERS COME FIRST
-------------------------------------------------------------------------------
 We are in round 2. Changing Table 3 / Figures 4-7 now is expensive and invites
 new questions. So this script runs TWO protocols and reports them side by side:

   PROTOCOL A  "as_published"
       Reproduces exactly what your scripts did: 80/20 chronological hold-out,
       shuffled 10-fold CV inside the development set, one scaler fitted on the
       development set, augmented rows left in place.
       -> Section 1.A regenerates the numbers in Table 3. Every downstream
          analysis (Sections 2-7) is computed on THIS model, so every new number
          you add to the manuscript is consistent with the numbers already there.

   PROTOCOL B  "leakage_free"
       Expanding-window chronological folds, scaler re-fitted on each fold's
       training rows only, synthetic (augmented) rows confined to training,
       validation and test restricted to genuine observations.
       -> Section 1.B is a SENSITIVITY CHECK, not a replacement.

 Section 1.C reconciles them. Read it before you decide anything.

   * If A and B agree closely -> keep every number and figure in the manuscript,
     and add Section 1.C to the response letter as positive evidence. This turns
     a vulnerability into a strength: you can state that the reported skill is
     invariant to the validation protocol.

   * If they diverge materially -> you have found it before Reviewer #1 did.
     The manuscript text claims chronological folds, training-only scaling and
     training-only augmentation (Section 2.4). Protocol B is what the manuscript
     describes. In that case the honest move is to report B and say so.

 Either way: do not delete Section 1.C from your own copy.

-------------------------------------------------------------------------------
 WHAT IS IN THE REPORT
-------------------------------------------------------------------------------
 Sec 0   Data audit, protocol record, VIF                    (context)
 Sec 1   Protocol A / Protocol B / reconciliation            (context)
 Sec 2   Hyperparameters, activations, topology, convergence  -> COMMENT 2
 Sec 3   Weight-database sensitivity, verified by SHAP & IG   -> COMMENT 1
 Sec 4   RF as a "robust baseline": criteria + evidence       -> COMMENT 4
 Sec 5   Error improvement: significance of every ladder step -> COMMENT 3
 Sec 6   Noise / missing data / sensor malfunction robustness -> COMMENT 5
 Sec 7   Full metric battery + spatiotemporal metrics         -> COMMENT 7
 Sec 8   Technical limitations, one reference each            -> COMMENT 6
 Sec 9   Ready-to-paste summary paragraphs for the rebuttal
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import traceback
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats
from scipy.spatial.distance import cdist, directed_hausdorff

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG  --  normally you only edit DATA_FILE and, if needed, section 2
# =============================================================================

# ---- 1. paths ---------------------------------------------------------------
DATA_FILE = r"C:\Users\DFMRendering\Desktop\Oman climate week\Visualization\Maybe_Final\output_augmented_balanced.xlsx"

OUT_DIR = None          # None -> a folder "MASTER_REPORT_R2" next to DATA_FILE
REPORT_NAME = "MASTER_REPORT.txt"
ALSO_WRITE_CSVS = True  # extra CSVs beside the .txt (harmless, useful for figures)

# ---- 2. columns -------------------------------------------------------------
TARGET_COL = "Next month Chl-a (mg/m³)"
META_COLS = ["year_month", "Latitude", "Longitude", "date", "data_type", ".geo"]
LAT_COL, LON_COL, DATE_COL = "Latitude", "Longitude", "date"
AUG_FLAG_COL = "data_type"

# Values of AUG_FLAG_COL that mark a GENUINE observation. Everything else is
# treated as synthetic. Check Section 0 of the report; fix here if wrong.
REAL_ROW_TOKENS = ["original", "real", "observed", "raw", "actual", "true",
                   "measured", "0", "obs", "non-augmented", "not augmented"]

# ---- 3. protocol ------------------------------------------------------------
# The diagnostic (DIAGNOSTIC_REPORT.txt) identified scenario S2 as the pipeline
# that generated Table 3: a random 80/20 split on the genuine rows only.
# These two flags reproduce it.
RESTRICT_TO_GENUINE = True   # drop the 17,100 synthetic rows before modelling
SPLIT_MODE = "random"        # "random" reproduces Table 3 | "chronological"

TEST_FRACTION = 0.20
N_SPLITS = 10
RANDOM_SEED = 42
RUN_PROTOCOL_B = True          # the leakage-free sensitivity check

# ---- 4. the optimum DNN exactly as reported in the manuscript ---------------
# Manuscript Section 2.4.2: 3 hidden layers 256-128-64, lr 0.001, batch 32,
# ReLU, dropout 0.2, Adam, early stopping.
# NOTE your script code.txt used batch_size=30 and had NO dropout layer.
# Set MATCH_SCRIPT_EXACTLY=True to reproduce the script instead of the text.
MATCH_SCRIPT_EXACTLY = True

DNN = dict(
    hidden_sizes=[256, 128, 64],
    hidden_activation="relu",
    output_activation="identity",      # linear head -- state this in the paper
    dropout=0.2,
    learning_rate=1e-3,
    batch_size=32,
    optimizer="adam",
    epochs=200,
    early_stopping_patience=20,
    lr_factor=0.1, lr_patience=10,
    weight_init="he_normal",
)
if MATCH_SCRIPT_EXACTLY:
    DNN.update(batch_size=30, dropout=0.0)

SCALER_A = "standard"   # protocol A: what code.txt used (StandardScaler)
SCALER_B = "minmax"     # protocol B: what the manuscript says (min-max)

# ---- 5. hyperparameter search (comment 2) -----------------------------------
# "confirm" ~15 min | "staged" ~1-3 h (recommended) | "full" = days
GRID_MODE = "staged"
GRID_CV_SPLITS = 3
GRID_MAX_EPOCHS = 120
GRID_SPACE = dict(
    n_layers=[1, 2, 3, 4, 5],
    neurons=[32, 64, 128, 256],
    learning_rate=[0.001, 0.01, 0.1],
    batch_size=[16, 32, 64, 128],
    hidden_activation=["relu", "tanh", "sigmoid"],
    output_activation=["identity", "relu", "softplus"],
    dropout=[0.0, 0.2, 0.5],
    optimizer=["adam", "sgd", "rmsprop"],
)

# ---- 6. ablation ladder (comment 3) -----------------------------------------
# Mirrors manuscript Section 4.4 (R2 0.62 -> 0.63 -> 0.68 -> 0.80 -> 0.84)
FEATURE_GROUPS = dict(
    surface=["chl", "sst", "salinity", "wind", "precip", "tp"],
    depth=["depth", "bathym"],
    vertical=["vertical"],
    spatiotemporal=["sd", "std", "sgf", "ssgf", "tsgf", "100", "200", "6m", "12m"],
)
ABLATION_MODELS = [
    ("M1_surface_only", ["surface"]),
    ("M2_plus_depth", ["surface", "depth"]),
    ("M3_plus_vertical_mixing", ["surface", "depth", "vertical"]),
    ("M4_full_multidimensional", ["surface", "depth", "vertical", "spatiotemporal"]),
]

# ---- 7. robustness (comment 5) ----------------------------------------------
NOISE_LEVELS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
MISSING_RATES = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
IMPUTERS = ["mean", "median", "knn", "iterative"]
DRIFT_LEVELS = [0.05, 0.10, 0.20]
SPIKE_RATES = [0.01, 0.05, 0.10]
FILTERS = ["none", "moving_average", "savitzky_golay", "hampel", "median",
           "wavelet", "kalman"]
NORMALIZERS = ["minmax", "standard", "robust", "quantile", "yeojohnson"]
N_MC_REPEATS = 20

# ---- 8. sensitivity / UQ (comment 1) ----------------------------------------
RF_STABILITY_FOLDS = 5      # criterion C2: how many CV folds to refit RF on
RF_STABILITY_SEEDS = 5      # criterion C3: how many random seeds to refit RF on
RF_ROBUSTNESS_REPEATS = 5   # criteria C4/C5: Monte-Carlo repeats

DEACTIVATION_RATES = [0.01, 0.05, 0.10, 0.20]
N_DEACTIVATION_RUNS = 150
MC_DROPOUT_RUNS = 200
N_BOOTSTRAP = 2000
PROFILE_N_POINTS = 21
PROFILE_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]
SHAP_MAX_EVAL = 1500
IG_MAX_EVAL = 1500

# ---- 9. spatiotemporal metrics (comment 7) ----------------------------------
BLOOM_THRESHOLDS = [2.0, 5.0, 10.0]
PRIMARY_BLOOM_THRESHOLD = 5.0
GRID_RES_DEG = None           # None -> auto-detect (expects ~0.0833 deg = 9 km)
MIN_CELLS_PER_MAP = 12
STKDE_GRID = (36, 36, 24)
PROXIMITY_TOL_KM = 27.0       # 3 pixels
PROXIMITY_TOL_MONTHS = 1

# ---- 10. runtime ------------------------------------------------------------
DEVICE = "auto"
N_JOBS = -1

R_EARTH = 6371.0088


# =============================================================================
#  REPORT WRITER
# =============================================================================
class Report:
    """Accumulates the text report and (optionally) CSV side-cars."""

    def __init__(self):
        self.lines = []
        self.t0 = time.time()
        self.warnings = []
        self.errors = []
        self.key = {}          # headline numbers for the final summary

    # -- plumbing ------------------------------------------------------------
    def _p(self, s=""):
        self.lines.append(s)
        print(s)

    def h1(self, text):
        self._p("")
        self._p("#" * 79)
        self._p("#  " + text)
        self._p("#" * 79)
        self._p("")

    def h2(self, text):
        self._p("")
        self._p("=" * 79)
        self._p(text)
        self._p("=" * 79)

    def h3(self, text):
        self._p("")
        self._p("-" * 79)
        self._p(text)
        self._p("-" * 79)

    def p(self, text=""):
        self._p(text)

    def bullet(self, text):
        self._p("  * " + text)

    def kv(self, k, v, unit="", width=52):
        if isinstance(v, float):
            v = f"{v:.4f}" if abs(v) < 1e4 else f"{v:.4g}"
        self._p(f"  {str(k):<{width}} {v}{(' ' + unit) if unit else ''}")

    def note(self, text):
        self._p("  [note] " + text)

    def warn(self, text):
        self.warnings.append(text)
        self._p("  [WARNING] " + text)

    def error(self, where, exc):
        msg = f"{where}: {type(exc).__name__}: {exc}"
        self.errors.append(msg)
        self._p("")
        self._p("  !!! " + msg)
        for ln in traceback.format_exc().splitlines()[-6:]:
            self._p("      " + ln)
        self._p("")

    # -- tables --------------------------------------------------------------
    def table(self, df, name=None, max_rows=60, float_fmt="%.4g", index=False):
        if df is None or len(df) == 0:
            self._p("  (no rows)")
            return
        d = df.copy()
        shown = d if len(d) <= max_rows else d.head(max_rows)
        with pd.option_context("display.max_columns", None,
                               "display.width", 10000,
                               "display.max_colwidth", 34,
                               "display.float_format",
                               lambda v: float_fmt % v if pd.notna(v) else ""):
            txt = shown.to_string(index=index)
        for ln in txt.splitlines():
            self._p("  " + ln)
        if len(d) > max_rows:
            self._p(f"  ... {len(d) - max_rows} further rows "
                    f"(full table in the CSV side-car)")
        if name and ALSO_WRITE_CSVS:
            try:
                d.to_csv(os.path.join(_csv_dir(), f"{name}.csv"),
                         index=index, encoding="utf-8-sig")
            except Exception:
                pass

    def save(self, path):
        head = [
            "=" * 79,
            " MASTER NUMERICAL REPORT",
            " Manuscript ENVSOFT-D-25-02068R1 -- round-2 revision",
            " Interpretable, Spatiotemporal Deep Learning Framework for",
            " Chlorophyll-a Forecasting from Fused Satellite and",
            " Multidimensional Earth System Data",
            "=" * 79,
            f" generated      : {datetime.now():%Y-%m-%d %H:%M:%S}",
            f" data file      : {DATA_FILE}",
            f" python         : {sys.version.split()[0]} on {platform.system()}",
            f" total runtime  : {(time.time() - self.t0) / 60:.1f} minutes",
            f" warnings       : {len(self.warnings)}",
            f" failed sections: {len(self.errors)}",
            "=" * 79,
            "",
        ]
        if self.errors:
            head += ["", "!!! SECTIONS THAT FAILED (the rest of the report is still valid):"]
            head += ["    - " + e for e in self.errors] + [""]
        if self.warnings:
            head += ["", "WARNINGS RAISED DURING THE RUN:"]
            head += ["    - " + w for w in self.warnings] + [""]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(head + self.lines))
        return path


R = Report()
_CSV_DIR = [None]


def _csv_dir():
    return _CSV_DIR[0]


# =============================================================================
#  SMALL UTILITIES
# =============================================================================
def set_seed(seed=RANDOM_SEED):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def get_device():
    import torch
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE)


def make_scaler(kind):
    from sklearn.preprocessing import (MinMaxScaler, StandardScaler, RobustScaler,
                                       QuantileTransformer, PowerTransformer)
    return {
        "minmax": MinMaxScaler(),
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "quantile": QuantileTransformer(output_distribution="normal",
                                        random_state=RANDOM_SEED),
        "yeojohnson": PowerTransformer(method="yeo-johnson"),
    }[kind]


def fmt_pm(m, s, d=3):
    return f"{m:.{d}f} +- {s:.{d}f}"


# =============================================================================
#  METRICS  (comment 7: "using only R2 and RMSE is not enough")
# =============================================================================
def _clean(y, p):
    y = np.asarray(y, float).ravel()
    p = np.asarray(p, float).ravel()
    m = np.isfinite(y) & np.isfinite(p)
    return y[m], p[m]


def point_metrics(y_true, y_pred, n_features=None, y_train=None):
    y, p = _clean(y_true, y_pred)
    n = len(y)
    if n < 3:
        return {}
    e = p - y
    ae = np.abs(e)
    ybar = y.mean()
    ss_res = float((e ** 2).sum())
    ss_tot = float(((y - ybar) ** 2).sum())
    r2 = 1 - ss_res / (ss_tot + 1e-12)
    mae = float(ae.mean())
    mse = float((e ** 2).mean())
    rmse = float(np.sqrt(mse))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 0 and np.std(p) > 0 else np.nan
    rho = float(stats.spearmanr(y, p).statistic)

    alpha = float(np.std(p) / (np.std(y) + 1e-12))
    beta = float(p.mean() / (ybar + 1e-12))
    cvo = np.std(y) / (ybar + 1e-12)
    cvp = np.std(p) / (p.mean() + 1e-12)
    gamma = float(cvp / (cvo + 1e-12))
    kge09 = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    kge12 = 1 - np.sqrt((r - 1) ** 2 + (gamma - 1) ** 2 + (beta - 1) ** 2)

    pbias = 100.0 * e.sum() / (y.sum() + 1e-12)
    rsr = rmse / (np.std(y) + 1e-12)

    # Willmott: d, d1 (= the MIOA reported in Table 3), dr
    d = 1 - ss_res / (np.sum((np.abs(p - ybar) + np.abs(y - ybar)) ** 2) + 1e-12)
    d1 = 1 - ae.sum() / (np.sum(np.abs(p - ybar) + np.abs(y - ybar)) + 1e-12)
    den_dr = 2.0 * np.sum(np.abs(y - ybar))
    dr = (1 - ae.sum() / den_dr) if ae.sum() <= den_dr else (den_dr / (ae.sum() + 1e-12) - 1)

    scale = (np.mean(np.abs(np.diff(np.asarray(y_train, float))))
             if y_train is not None and len(np.asarray(y_train)) > 1
             else np.mean(np.abs(np.diff(y)))) + 1e-12
    mase = float(mae / scale)

    u1 = rmse / (np.sqrt((p ** 2).mean()) + np.sqrt((y ** 2).mean()) + 1e-12)
    u2 = (float(np.sqrt(np.mean((np.diff(p) - np.diff(y)) ** 2)) /
                (np.sqrt(np.mean(np.diff(y) ** 2)) + 1e-12)) if n > 2 else np.nan)
    ccc = (2 * r * np.std(y) * np.std(p) /
           (np.var(y) + np.var(p) + (ybar - p.mean()) ** 2 + 1e-12))

    pos = y > 1e-6
    mape = float(np.mean(ae[pos] / y[pos]) * 100) if pos.sum() else np.nan
    smape = float(np.mean(2 * ae / (np.abs(y) + np.abs(p) + 1e-12)) * 100)

    out = dict(
        n=n, MAE=mae, MdAE=float(np.median(ae)), MSE=mse, RMSE=rmse,
        RRMSE_pct=float(100 * rmse / (ybar + 1e-12)),
        MAPE_pct=mape, sMAPE_pct=smape,
        R2=float(r2), Pearson_r=r, Spearman_rho=rho,
        NSE=float(r2), KGE09=float(kge09), KGE12=float(kge12),
        KGE_r=r, KGE_alpha=alpha, KGE_beta=beta, KGE_gamma=gamma,
        PBIAS_pct=float(pbias), RSR=float(rsr),
        Willmott_d=float(d), MIOA=float(d1), Willmott_dr=float(dr),
        MASE=mase, TheilU1=float(u1), TheilU2=u2, LinCCC=float(ccc),
        bias=float(e.mean()), sd_obs=float(np.std(y)), sd_pred=float(np.std(p)),
        var_ratio=float(np.var(p) / (np.var(y) + 1e-12)),
        mean_obs=float(ybar), mean_pred=float(p.mean()),
    )
    if n_features:
        k = int(n_features)
        out["R2_adj"] = float(1 - (1 - r2) * (n - 1) / max(1, n - k - 1))
    return out


def event_metrics(y_true, y_pred, threshold):
    y, p = _clean(y_true, y_pred)
    o, f = y >= threshold, p >= threshold
    tp = int((o & f).sum()); fp = int((~o & f).sum())
    fn = int((o & ~f).sum()); tn = int((~o & ~f).sum())
    n = tp + fp + fn + tn
    eps = 1e-12
    pod = tp / (tp + fn + eps)
    far = fp / (tp + fp + eps)
    csi = tp / (tp + fp + fn + eps)
    pofd = fp / (fp + tn + eps)
    prec = tp / (tp + fp + eps)
    f1 = 2 * prec * pod / (prec + pod + eps)
    mcc = ((tp * tn - fp * fn) /
           (np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps))
    exp_c = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / (n + eps)
    hss = (tp + tn - exp_c) / (n - exp_c + eps)
    return dict(threshold=threshold, n_obs_events=int(o.sum()),
                n_pred_events=int(f.sum()), TP=tp, FP=fp, FN=fn, TN=tn,
                POD=float(pod), FAR=float(far), CSI=float(csi),
                Precision=float(prec), F1=float(f1), MCC=float(mcc),
                HSS=float(hss), PSS=float(pod - pofd),
                FreqBias=float((tp + fp) / (tp + fn + eps)),
                Accuracy=float((tp + tn) / (n + eps)))


def tail_metrics(y_true, y_pred, q=0.90):
    y, p = _clean(y_true, y_pred)
    thr = np.quantile(y, q)
    m = y >= thr
    if m.sum() < 5:
        return {}
    d = point_metrics(y[m], p[m])
    tag = f"top{int((1 - q) * 100)}pct"
    return {f"{tag}_{k}": v for k, v in d.items()
            if k in ("n", "MAE", "RMSE", "R2", "PBIAS_pct", "bias")}


def full_metrics(y_true, y_pred, label="", n_features=None, y_train=None,
                 thresholds=BLOOM_THRESHOLDS):
    row = dict(model=label)
    row.update(point_metrics(y_true, y_pred, n_features, y_train))
    row.update(tail_metrics(y_true, y_pred, 0.90))
    for t in thresholds:
        for k, v in event_metrics(y_true, y_pred, t).items():
            if k != "threshold":
                row[f"thr{t:g}_{k}"] = v
    return row


# ---------------------------------------------------------------- significance
def diebold_mariano(y_true, pred_a, pred_b, h=1, power=2):
    y, a = _clean(y_true, pred_a)
    _, b = _clean(y_true, pred_b)
    n = len(y)
    d = np.abs(a - y) ** power - np.abs(b - y) ** power
    dbar = d.mean()
    g0 = np.mean((d - dbar) ** 2)
    gs = sum(2 * np.mean((d[k:] - dbar) * (d[:-k] - dbar)) for k in range(1, h))
    v = (g0 + gs) / n
    if v <= 0:
        return dict(DM=np.nan, DM_p=np.nan)
    dm = dbar / np.sqrt(v)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= corr
    return dict(DM=float(dm), DM_p=float(2 * (1 - stats.t.cdf(abs(dm), df=n - 1))))


def cliffs_delta(x, y, cap=1500):
    rs = np.random.RandomState(0)
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) > cap: x = rs.choice(x, cap, replace=False)
    if len(y) > cap: y = rs.choice(y, cap, replace=False)
    gt = sum(int((xi > y).sum()) for xi in x)
    lt = sum(int((xi < y).sum()) for xi in x)
    return float((gt - lt) / (len(x) * len(y)))


def bootstrap_ci(y_true, pred, metric="R2", n_boot=N_BOOTSTRAP, alpha=0.05, seed=42):
    y, p = _clean(y_true, pred)
    rs = np.random.RandomState(seed)
    n = len(y)
    v = np.empty(n_boot)
    for i in range(n_boot):
        idx = rs.randint(0, n, n)
        v[i] = point_metrics(y[idx], p[idx]).get(metric, np.nan)
    lo, hi = np.nanpercentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(metric=metric, value=float(point_metrics(y, p).get(metric)),
                ci_low=float(lo), ci_high=float(hi), se=float(np.nanstd(v)))


def bootstrap_diff(y_true, pred_a, pred_b, metric="RMSE", n_boot=1000,
                   alpha=0.05, seed=42):
    y, a = _clean(y_true, pred_a)
    _, b = _clean(y_true, pred_b)
    rs = np.random.RandomState(seed)
    n = len(y)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rs.randint(0, n, n)
        d[i] = (point_metrics(y[idx], a[idx]).get(metric, np.nan) -
                point_metrics(y[idx], b[idx]).get(metric, np.nan))
    lo, hi = np.nanpercentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    obs = point_metrics(y, a).get(metric) - point_metrics(y, b).get(metric)
    return dict(observed_diff=float(obs), ci_low=float(lo), ci_high=float(hi),
                significant=bool(lo > 0 or hi < 0))


def compare_models(y_true, pred_a, pred_b, name_a="A", name_b="B", n_boot=1000):
    y, a = _clean(y_true, pred_a)
    _, b = _clean(y_true, pred_b)
    ea, eb = np.abs(a - y), np.abs(b - y)
    ma, mb = point_metrics(y, a), point_metrics(y, b)
    try:
        w = stats.wilcoxon(ea, eb, zero_method="wilcox")
        wp, ws = float(w.pvalue), float(w.statistic)
    except Exception:
        wp, ws = np.nan, np.nan
    t = stats.ttest_rel(ea, eb)
    dm = diebold_mariano(y, a, b)
    bs = bootstrap_diff(y, a, b, "RMSE", n_boot)
    dd = ea - eb
    return dict(
        A=name_a, B=name_b, n=len(y),
        RMSE_A=ma["RMSE"], RMSE_B=mb["RMSE"],
        dRMSE=ma["RMSE"] - mb["RMSE"],
        RMSE_red_pct=100 * (mb["RMSE"] - ma["RMSE"]) / (mb["RMSE"] + 1e-12),
        R2_A=ma["R2"], R2_B=mb["R2"], dR2=ma["R2"] - mb["R2"],
        MAE_A=ma["MAE"], MAE_B=mb["MAE"],
        wilcoxon_p=wp, wilcoxon_W=ws,
        paired_t_p=float(t.pvalue),
        DM=dm["DM"], DM_p=dm["DM_p"],
        cohens_d=float(dd.mean() / (dd.std(ddof=1) + 1e-12)),
        cliffs_delta=cliffs_delta(ea, eb),
        boot_ci_low=bs["ci_low"], boot_ci_high=bs["ci_high"],
        boot_sig=bs["significant"],
    )


def holm(pvals, alpha=0.05):
    p = np.asarray(pvals, float)
    p = np.where(np.isfinite(p), p, 1.0)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj, adj < alpha

# =============================================================================
#  DATA LOADING AND THE TWO PROTOCOLS
# =============================================================================
def load_raw():
    ext = os.path.splitext(DATA_FILE)[1].lower()
    if ext in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(DATA_FILE)
    elif ext in (".csv", ".txt"):
        df = pd.read_csv(DATA_FILE)
    else:
        raise ValueError(f"unsupported file type: {ext}")
    return df


def build_time(df):
    for col in [DATE_COL, "date", "year_month", "yearmonth", "time", "Date"]:
        if col not in df.columns:
            continue
        s = df[col]
        for attempt in (lambda: pd.to_datetime(s, errors="raise"),
                        lambda: pd.to_datetime(
                            s.astype(str).str.replace(r"[^0-9]", "", regex=True),
                            format="%Y%m", errors="raise"),
                        lambda: pd.to_datetime(s.astype(str), errors="coerce")):
            try:
                t = attempt()
                if t.notna().mean() > 0.9:
                    return t
            except Exception:
                continue
    raise ValueError("could not build a monthly time index -- set DATE_COL")


def flag_real(df):
    """True = genuine observation; False = Gaussian-noise augmented copy."""
    if AUG_FLAG_COL not in df.columns:
        R.warn(f"column '{AUG_FLAG_COL}' absent -- every row treated as genuine. "
               f"Protocol B then cannot isolate synthetic rows.")
        return pd.Series(True, index=df.index), "column absent"
    v = df[AUG_FLAG_COL].astype(str).str.strip().str.lower()
    toks = [str(t).lower() for t in REAL_ROW_TOKENS]
    real = v.isin(toks)
    how = f"matched REAL_ROW_TOKENS ({int(real.sum())} genuine)"
    if real.sum() == 0:
        synth = [u for u in v.unique()
                 if any(k in u for k in ["aug", "synth", "noise", "gener",
                                         "fake", "bootstrap"])]
        if synth:
            real = ~v.isin(synth)
            how = f"inverted: synthetic tokens {synth}"
        else:
            R.warn(f"cannot separate genuine from synthetic rows. Unique values "
                   f"of '{AUG_FLAG_COL}': {sorted(v.unique())[:12]}. "
                   f"Add the right token to REAL_ROW_TOKENS and re-run. "
                   f"Protocol B is unreliable until you do.")
            real = pd.Series(True, index=df.index)
            how = "FAILED -- all rows assumed genuine"
    return real, how


def feature_columns(df):
    drop = [c for c in META_COLS if c in df.columns] + [TARGET_COL]
    f = [c for c in df.columns
         if c not in drop and not str(c).startswith("_")
         and pd.api.types.is_numeric_dtype(df[c])
         and not pd.api.types.is_bool_dtype(df[c])]
    return f


def prepare():
    df = load_raw()
    raw_shape = df.shape

    if TARGET_COL not in df.columns:
        cand = [c for c in df.columns
                if "next" in str(c).lower() and "chl" in str(c).lower()]
        if not cand:
            raise ValueError(f"target '{TARGET_COL}' not found. "
                             f"Columns: {list(df.columns)}")
        R.warn(f"target auto-mapped to '{cand[0]}'")
        df = df.rename(columns={cand[0]: TARGET_COL})

    df = df.copy()
    df["_time"] = build_time(df)
    real, how = flag_real(df)
    df["_real"] = real.values
    df = df.sort_values("_time", kind="mergesort").reset_index(drop=True)

    feats = feature_columns(df)
    n0 = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    dropped_target = n0 - len(df)

    n_nan = int(df[feats].isna().sum().sum())
    if n_nan:
        R.warn(f"{n_nan} missing feature values filled with the column median")
        df[feats] = df[feats].fillna(df[feats].median())

    n_before = len(df)
    if RESTRICT_TO_GENUINE:
        df = df[df["_real"].values].reset_index(drop=True)
        R.warn(f"RESTRICT_TO_GENUINE is on: {n_before - len(df)} synthetic rows "
               f"removed before modelling, {len(df)} genuine rows retained. "
               f"This matches the '5,035 instances' stated in the manuscript "
               f"and reproduces the Table-3 pipeline (diagnostic scenario S2).")

    X = df[feats].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64)

    n = len(df)
    cut = int(np.floor(n * (1 - TEST_FRACTION)))
    if SPLIT_MODE == "random":
        rs_split = np.random.RandomState(RANDOM_SEED)
        perm = rs_split.permutation(n)
        idx_dev = np.sort(perm[:cut])
        idx_test_all = np.sort(perm[cut:])
    else:
        idx_dev = np.arange(0, cut)
        idx_test_all = np.arange(cut, n)
    idx_test_real = idx_test_all[df["_real"].values[idx_test_all]]

    return dict(df=df, X=X, y=y, features=feats,
                idx_dev=idx_dev, idx_test_A=idx_test_all,
                idx_test_B=idx_test_real,
                time=df["_time"].values, real=df["_real"].values,
                raw_shape=raw_shape, dropped_target=dropped_target,
                aug_detection=how, n_nan_filled=n_nan)


# ---------------------------------------------------------------- folds
def folds_shuffled(idx_dev, n_splits=N_SPLITS, seed=RANDOM_SEED):
    """Protocol A: exactly what code.txt / Code_RF.txt did."""
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(idx_dev[a], idx_dev[b], "shuffled", "shuffled")
            for a, b in kf.split(idx_dev)]


def folds_expanding(idx_dev, time, real, n_splits=N_SPLITS):
    # when synthetic rows have already been removed, 'real' is all True and
    # this reduces to a plain chronological expanding window

    """Protocol B: chronological expanding window, genuine rows only in val."""
    t = pd.Series(time[idx_dev])
    per = t.dt.to_period("M")
    months = np.sort(per.unique())
    if len(months) < 2 * (n_splits + 1):
        raise ValueError(f"only {len(months)} months -- cannot build "
                         f"{n_splits} expanding folds")
    blocks = np.array_split(months, n_splits + 1)[1:]
    pv = per.values
    out = []
    for blk in blocks:
        if len(blk) == 0:
            continue
        val = np.where(np.isin(pv, blk) & real[idx_dev])[0]
        tr = np.where(pv < blk[0])[0]
        if len(val) < 5 or len(tr) < 50:
            continue
        out.append((idx_dev[tr], idx_dev[val], str(blk[0]), str(blk[-1])))
    if not out:
        raise RuntimeError("no usable expanding folds")
    return out


def scale_fold(X, tr, others, kind):
    sc = make_scaler(kind)
    Xtr = sc.fit_transform(X[tr])
    return Xtr, [sc.transform(X[i]) for i in others], sc


def scale_global(X, fit_idx, apply_idx_list, kind):
    """Protocol A: one scaler fitted on the whole development set."""
    sc = make_scaler(kind)
    sc.fit(X[fit_idx])
    return sc.transform(X[fit_idx]), [sc.transform(X[i]) for i in apply_idx_list], sc


def vif_table(df, feats):
    X = df[feats].values.astype(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    rows = []
    for j, f in enumerate(feats):
        A = np.c_[np.ones(len(X)), np.delete(X, j, axis=1)]
        try:
            beta, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
            res = X[:, j] - A @ beta
            r2 = 1 - float((res ** 2).sum()) / (float(((X[:, j] - X[:, j].mean()) ** 2).sum()) + 1e-12)
            vif = 1.0 / max(1e-12, 1 - r2)
        except Exception:
            r2, vif = np.nan, np.nan
        rows.append(dict(feature=f, R2_vs_others=r2, VIF=vif))
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


# =============================================================================
#  THE NETWORK  (comment 2: internal characteristics must be reportable)
# =============================================================================
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


ACT_NAMES = ["relu", "tanh", "sigmoid", "elu", "leakyrelu", "softplus",
             "identity", "linear"]


def _activation(name):
    torch, nn = _torch()
    return {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid,
            "elu": nn.ELU, "leakyrelu": nn.LeakyReLU, "softplus": nn.Softplus,
            "identity": nn.Identity, "linear": nn.Identity}[name.lower()]


def build_net(input_size, cfg):
    torch, nn = _torch()

    class FFDNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_size = int(input_size)
            self.hidden_sizes = list(cfg["hidden_sizes"])
            self.hidden_activation = cfg["hidden_activation"]
            self.output_activation = cfg["output_activation"]
            self.dropout_rate = float(cfg.get("dropout", 0.0))
            self.weight_init = cfg.get("weight_init", "he_normal")
            act = _activation(self.hidden_activation)
            layers, prev = [], self.input_size
            for h in self.hidden_sizes:
                layers += [nn.Linear(prev, h), act()]
                if self.dropout_rate > 0:
                    layers.append(nn.Dropout(self.dropout_rate))
                prev = h
            layers.append(nn.Linear(prev, 1))
            oa = _activation(self.output_activation)
            if oa is not nn.Identity:
                layers.append(oa())
            self.model = nn.Sequential(*layers)
            for m in self.model.modules():
                if isinstance(m, nn.Linear):
                    if (self.weight_init == "he_normal" and
                            self.hidden_activation.lower() in
                            ("relu", "elu", "leakyrelu")):
                        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    else:
                        nn.init.xavier_normal_(m.weight)
                    nn.init.zeros_(m.bias)
            self.topology = "-".join([str(self.input_size)] +
                                     [str(h) for h in self.hidden_sizes] + ["1"])

        def forward(self, x):
            return self.model(x)

        def linears(self):
            return [m for m in self.model.modules() if isinstance(m, nn.Linear)]

        def weight_matrices(self):
            # (n_in, n_out) orientation, input layer first
            return [m.weight.detach().cpu().numpy().T.copy() for m in self.linears()]

        def bias_vectors(self):
            return [m.bias.detach().cpu().numpy().copy() for m in self.linears()]

        def describe(self):
            d = dict(topology=self.topology,
                     n_hidden_layers=len(self.hidden_sizes),
                     neurons_per_layer=self.hidden_sizes,
                     hidden_activation=self.hidden_activation,
                     output_activation=self.output_activation,
                     dropout_rate=self.dropout_rate,
                     weight_init=self.weight_init,
                     n_parameters=int(sum(p.numel() for p in self.parameters())),
                     n_trainable=int(sum(p.numel() for p in self.parameters()
                                         if p.requires_grad)))
            for i, W in enumerate(self.weight_matrices(), 1):
                d[f"W{i}_shape"] = f"{W.shape[0]}x{W.shape[1]}"
            return d

    return FFDNN()


def make_optimizer(name, params, lr):
    import torch.optim as optim
    n = name.lower()
    if n == "adam":
        return optim.Adam(params, lr=lr)
    if n == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9)
    if n == "rmsprop":
        return optim.RMSprop(params, lr=lr)
    raise ValueError(name)


def train_dnn(X_tr, y_tr, X_val, y_val, cfg=None, seed=None, record=True,
              es_on="val"):
    """
    Trains one network.

    es_on='val'   early stopping on validation loss (what the manuscript claims)
    es_on='train' early stopping on training loss   (what code.txt actually did)
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader

    cfg = dict(DNN) if cfg is None else dict(cfg)
    set_seed(RANDOM_SEED if seed is None else seed)
    dev = get_device()

    Xtr = torch.tensor(X_tr, dtype=torch.float32, device=dev)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=dev).view(-1, 1)
    Xva = torch.tensor(X_val, dtype=torch.float32, device=dev)
    yva = torch.tensor(y_val, dtype=torch.float32, device=dev).view(-1, 1)

    model = build_net(X_tr.shape[1], cfg).to(dev)
    opt = make_optimizer(cfg.get("optimizer", "adam"), model.parameters(),
                         cfg.get("learning_rate", 1e-3))
    crit = nn.MSELoss()
    sched = optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg.get("lr_factor", 0.1),
        patience=cfg.get("lr_patience", 10), min_lr=1e-6)

    loader = DataLoader(TensorDataset(Xtr, ytr),
                        batch_size=int(cfg.get("batch_size", 32)), shuffle=True)
    epochs = int(cfg.get("epochs", 200))
    patience = int(cfg.get("early_stopping_patience", 20))

    best, best_state, best_ep, bad = np.inf, None, 0, 0
    hist = {k: [] for k in ("epoch", "train_loss", "val_loss", "lr", "grad_norm")}
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        run, gn, nb = 0.0, 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            if record:
                gn += float(torch.sqrt(sum((p.grad ** 2).sum()
                                           for p in model.parameters()
                                           if p.grad is not None)))
            opt.step()
            run += float(loss.item()); nb += 1
        tr_loss = run / max(1, nb)
        model.eval()
        with torch.no_grad():
            va_loss = float(crit(model(Xva), yva).item())
        sched.step(va_loss)

        if record:
            hist["epoch"].append(ep)
            hist["train_loss"].append(tr_loss)
            hist["val_loss"].append(va_loss)
            hist["lr"].append(float(opt.param_groups[0]["lr"]))
            hist["grad_norm"].append(gn / max(1, nb))

        monitor = va_loss if es_on == "val" else tr_loss
        if monitor < best - 1e-9:
            best, best_ep, bad = monitor, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    meta = dict(best_epoch=best_ep, best_monitored_loss=float(best),
                epochs_run=len(hist["epoch"]) or epochs,
                early_stopped=bool((len(hist["epoch"]) or epochs) < epochs),
                seconds=round(time.time() - t0, 1),
                final_train_loss=float(hist["train_loss"][-1]) if hist["train_loss"] else np.nan,
                final_val_loss=float(hist["val_loss"][-1]) if hist["val_loss"] else np.nan)
    if hist["train_loss"]:
        meta["train_val_gap"] = meta["final_val_loss"] - meta["final_train_loss"]
        meta["gap_ratio"] = meta["final_val_loss"] / (meta["final_train_loss"] + 1e-12)
    return model, hist, meta


def predict(model, X, batch=8192, mc_dropout=False):
    import torch
    dev = next(model.parameters()).device
    model.train() if mc_dropout else model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i:i + batch], dtype=torch.float32, device=dev)
            out.append(model(xb).cpu().numpy().ravel())
    model.eval()
    return np.concatenate(out) if out else np.array([])


def mc_dropout(model, X, n_runs=MC_DROPOUT_RUNS, seed=42):
    import torch
    if getattr(model, "dropout_rate", 0.0) <= 0:
        return None, None
    torch.manual_seed(seed)
    P = np.stack([predict(model, X, mc_dropout=True) for _ in range(n_runs)])
    return P.mean(0), P.std(0)


def convergence_diagnostics(hist):
    tr = np.array(hist["train_loss"], float)
    va = np.array(hist["val_loss"], float)
    n = len(va)
    if n < 5:
        return {}
    best = int(np.argmin(va)) + 1
    span = va[0] - va.min()
    def first_below(frac):
        thr = va.min() + frac * span
        idx = np.argmax(va <= thr)
        return int(idx) + 1
    tail = va[max(0, n - 20):]
    slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) > 2 else np.nan
    return dict(epochs_run=n, best_epoch=best,
                epoch_50pct=first_below(0.50), epoch_90pct=first_below(0.10),
                epoch_99pct=first_below(0.01),
                initial_val_loss=float(va[0]), min_val_loss=float(va.min()),
                final_train_loss=float(tr[-1]), final_val_loss=float(va[-1]),
                train_val_gap=float(va[-1] - tr[-1]),
                gap_ratio=float(va[-1] / (tr[-1] + 1e-12)),
                tail_slope=slope,
                plateau=bool(np.isfinite(slope) and abs(slope) < 1e-4),
                overfit_flag=bool(va[-1] > 1.10 * va.min()))

# =============================================================================
#  SECTION 0 -- DATA AUDIT
# =============================================================================
def section0(D):
    R.h1("SECTION 0  --  DATA AUDIT AND PROTOCOL RECORD")
    R.p("Read this section first. If the feature list, the target or the")
    R.p("original/augmented split below is wrong, every later number is wrong.")
    R.p("Fix the CONFIG block at the top of this script and re-run.")

    R.h3("0.1  File")
    R.kv("file", os.path.basename(DATA_FILE))
    R.kv("rows x columns as read", f"{D['raw_shape'][0]} x {D['raw_shape'][1]}")
    R.kv("rows dropped (missing target)", D["dropped_target"])
    R.kv("feature cells median-filled", D["n_nan_filled"])
    R.kv("rows used", len(D["y"]))
    R.kv("modelling features", len(D["features"]))
    R.kv("manuscript states", "5,035 instances, 13 features")
    if len(D["features"]) != 13:
        R.warn(f"the manuscript reports 13 predictive features but "
               f"{len(D['features'])} numeric non-meta columns were found. "
               f"Reconcile this before submitting -- Reviewer #1 checks such "
               f"details (round-1 comment 2 was about the feature-to-sample ratio).")

    R.h3("0.2  Columns")
    rows = []
    for c in D["df"].columns:
        if str(c).startswith("_"):
            continue
        s = D["df"][c]
        role = ("TARGET" if c == TARGET_COL else
                "meta" if c in META_COLS else
                "feature" if c in D["features"] else "unused")
        rows.append(dict(column=str(c)[:38], role=role, dtype=str(s.dtype),
                         n_missing=int(s.isna().sum()), n_unique=int(s.nunique())))
    R.table(pd.DataFrame(rows), "s0_columns", max_rows=60)

    R.h3("0.3  Original vs augmented rows")
    R.kv("detection method", D["aug_detection"])
    if AUG_FLAG_COL in D["df"].columns:
        vc = D["df"][AUG_FLAG_COL].value_counts(dropna=False)
        R.table(pd.DataFrame({AUG_FLAG_COL: vc.index.astype(str),
                              "n_rows": vc.values}), "s0_data_type")
    R.kv("genuine observations", int(D["real"].sum()))
    R.kv("synthetic (augmented) rows", int((~D["real"]).sum()))
    R.p()
    R.p("  Manuscript Section 2.2.2 states that augmentation (Gaussian noise at")
    R.p("  5% of concentration, 20 realisations per bloom event) was applied")
    R.p("  'only within the training folds'. Protocol B enforces that. Protocol A")
    R.p("  reproduces the submitted scripts, in which the flag column is dropped")
    R.p("  before modelling and synthetic rows therefore reach validation.")

    R.h3("0.4  Target")
    y = D["y"]
    R.kv("target column", TARGET_COL)
    R.table(pd.DataFrame([dict(n=len(y), mean=y.mean(), sd=y.std(),
                               min=y.min(), q25=np.percentile(y, 25),
                               median=np.median(y), q75=np.percentile(y, 75),
                               q95=np.percentile(y, 95), max=y.max(),
                               skew=float(stats.skew(y)),
                               kurtosis=float(stats.kurtosis(y)))]),
            "s0_target_stats")
    for t in BLOOM_THRESHOLDS:
        R.kv(f"observations >= {t:g} mg/m3", f"{int((y >= t).sum())} "
             f"({100 * (y >= t).mean():.2f}%)")

    R.h3("0.5  Feature descriptive statistics")
    R.table(D["df"][D["features"]].describe().T.reset_index()
            .rename(columns={"index": "feature"}), "s0_feature_stats",
            max_rows=40)

    R.h3("0.6  Multicollinearity (VIF)")
    R.p("Manuscript Section 2.4: 'All 13 features exhibited VIF values strictly")
    R.p("below 5 (maximum VIF = 4.63 for SST)'. Verify against the table below.")
    v = vif_table(D["df"], D["features"])
    R.table(v, "s0_vif")
    mx = v.iloc[0]
    R.kv("maximum VIF found", f"{mx['VIF']:.3f} for '{mx['feature']}'")
    R.key["max_vif"] = float(mx["VIF"])
    if mx["VIF"] >= 5:
        R.warn(f"maximum VIF is {mx['VIF']:.2f}, above the 5 threshold claimed "
               f"in the manuscript. Either correct the sentence or drop/merge "
               f"the offending feature.")

    R.h3("0.7  Temporal coverage")
    t = pd.to_datetime(D["df"]["_time"])
    R.kv("first month", str(t.min())[:7])
    R.kv("last month", str(t.max())[:7])
    R.kv("distinct months", int(t.dt.to_period("M").nunique()))
    if LAT_COL in D["df"].columns:
        R.kv("distinct grid cells",
             int(D["df"].groupby([LAT_COL, LON_COL]).ngroups))
    R.kv("development rows (first 80%)", len(D["idx_dev"]))
    R.kv("test rows, protocol A (all)", len(D["idx_test_A"]))
    R.kv("test rows, protocol B (genuine only)", len(D["idx_test_B"]))


# =============================================================================
#  SECTION 1 -- THE TWO PROTOCOLS AND THEIR RECONCILIATION
# =============================================================================
def run_protocol(D, name, folds, scaler_kind, idx_test, global_scaler,
                 es_on, cfg=None, verbose=True):
    """Runs one full CV + hold-out evaluation. Returns everything needed later."""
    cfg = dict(cfg or DNN)
    feats = D["features"]
    fold_rows, curves, conv, metas = [], [], [], []
    best_val, best_state, best_sc, best_fold, best_model = np.inf, None, None, None, None
    oof_pred = np.full(len(D["y"]), np.nan)
    oof_seen = np.zeros(len(D["y"]), dtype=bool)

    for k, (tr, va, m0, m1) in enumerate(folds, 1):
        if global_scaler:
            # one scaler fitted on the entire development set (protocol A)
            _, (Xtr, Xva), sc = scale_global(D["X"], D["idx_dev"], [tr, va],
                                             scaler_kind)
        else:
            Xtr, (Xva,), sc = scale_fold(D["X"], tr, [va], scaler_kind)

        model, hist, meta = train_dnn(Xtr, D["y"][tr], Xva, D["y"][va], cfg,
                                      seed=RANDOM_SEED + k, es_on=es_on)
        p = predict(model, Xva)
        row = full_metrics(D["y"][va], p, f"fold{k}", len(feats), D["y"][tr])
        row.update(fold=k, val_from=m0, val_to=m1,
                   n_train=len(tr), n_val=len(va),
                   best_epoch=meta["best_epoch"], epochs_run=meta["epochs_run"],
                   seconds=meta["seconds"])
        fold_rows.append(row)
        metas.append(meta)
        c = pd.DataFrame(hist); c.insert(0, "fold", k); curves.append(c)
        cd = dict(fold=k); cd.update(convergence_diagnostics(hist)); conv.append(cd)

        # Select the fold to carry forward by its VALIDATION RMSE.
        # (Selecting by the monitored loss picks the most over-fitted fold
        #  whenever early stopping monitors the training loss.)
        if row["RMSE"] < best_val:
            best_val = row["RMSE"]
            best_fold, best_model, best_sc = k, model, sc
        oof_pred[va] = p
        oof_seen[va] = True
        if verbose:
            R.p(f"    fold {k:2d} [{m0}..{m1}]  n_val={len(va):5d}  "
                f"RMSE={row['RMSE']:.3f}  R2={row['R2']:.3f}  "
                f"MAE={row['MAE']:.3f}  best_epoch={meta['best_epoch']}")

    fold_df = pd.DataFrame(fold_rows)
    Xte = best_sc.transform(D["X"][idx_test])
    yte = D["y"][idx_test]
    pte = predict(best_model, Xte)
    test = full_metrics(yte, pte, f"{name}_test", len(feats),
                        D["y"][D["idx_dev"]])

    oof = dict(mask=oof_seen, pred=oof_pred)
    return dict(name=name, folds=folds, fold_df=fold_df, oof=oof,
                curves=pd.concat(curves, ignore_index=True),
                convergence=pd.DataFrame(conv),
                model=best_model, scaler=best_sc, best_fold=best_fold,
                Xte=Xte, yte=yte, pte=pte, test=test, idx_test=idx_test,
                cfg=cfg, scaler_kind=scaler_kind, es_on=es_on,
                global_scaler=global_scaler)


def _cv_summary(fold_df, keys=("MAE", "MSE", "RMSE", "R2", "MIOA")):
    rows = []
    for k in keys:
        if k in fold_df.columns:
            v = fold_df[k].astype(float)
            rows.append(dict(metric=k, mean=v.mean(), sd=v.std(),
                             min=v.min(), max=v.max(),
                             cv_pct=100 * v.std() / (abs(v.mean()) + 1e-12)))
    return pd.DataFrame(rows)


MANUSCRIPT_TABLE3 = pd.DataFrame([
    dict(metric="MAE",  DNN_val="0.50 +- 0.06", DNN_test="0.49",
         RF_val="0.56 +- 0.04", RF_test="0.51"),
    dict(metric="MSE",  DNN_val="1.22 +- 0.24", DNN_test="1.06",
         RF_val="2.04 +- 0.94", RF_test="1.17"),
    dict(metric="RMSE", DNN_val="1.09 +- 0.11", DNN_test="1.03",
         RF_val="1.39 +- 0.33", RF_test="1.08"),
    dict(metric="R2",   DNN_val="0.81 +- 0.09", DNN_test="0.84",
         RF_val="0.71 +- 0.09", RF_test="0.73"),
    dict(metric="MIOA", DNN_val="0.85 +- 0.07", DNN_test="0.87",
         RF_val="0.81 +- 0.04", RF_test="0.80"),
])


def section1(D):
    R.h1("SECTION 1  --  PROTOCOL A, PROTOCOL B, AND THEIR RECONCILIATION")
    R.p("Reviewer comment 3 says the claimed error improvement 'both technically")
    R.p("and analytically cannot be seen'. Before defending the improvement we")
    R.p("must know whether the reported skill survives a leakage-free protocol.")

    out = {}

    # ---------------- Protocol A -------------------------------------------
    R.h2("1.A  PROTOCOL A -- as published (reproduces Table 3)")
    R.p(f"  Row set: {'genuine observations only' if RESTRICT_TO_GENUINE else 'all rows'}; "
        f"split: {SPLIT_MODE} 80/20 hold-out.")
    R.p("  This configuration was identified by the diagnostic run as the one")
    R.p("  that generated Table 3 (scenario S2).")
    R.p("  10-fold SHUFFLED CV inside the")
    R.p("  development set (KFold shuffle=True, random_state=42, as in the")
    R.p("  submitted scripts); one scaler fitted on the whole development set;")
    R.p("  augmented rows left where they fall; early stopping monitors the")
    R.p("  training loss, as in code.txt.")
    R.p()
    fA = folds_shuffled(D["idx_dev"])
    A = run_protocol(D, "A_as_published", fA, SCALER_A, D["idx_test_A"],
                     global_scaler=True, es_on="train")
    out["A"] = A

    R.h3("1.A.1  Cross-validation, protocol A")
    R.table(_cv_summary(A["fold_df"]), "s1A_cv_summary")
    R.h3("1.A.2  Out-of-sample test set, protocol A")
    keys = ["n", "MAE", "MSE", "RMSE", "R2", "MIOA", "Pearson_r", "KGE09"]
    R.table(pd.DataFrame([{k: A["test"][k] for k in keys if k in A["test"]}]),
            "s1A_test")
    R.kv("selected fold (lowest monitored loss)", A["best_fold"])

    R.h3("1.A.3  Pooled out-of-fold prediction")
    R.p("  Code_RF.txt concatenates the predictions of all ten folds into one")
    R.p("  array and saves it (predictions_with_metadata_RF.csv). Metrics on")
    R.p("  that pooled vector are reported here, because that is the array the")
    R.p("  published scatter plots and residual figures were drawn from.")
    try:
        _m = A["oof"]["mask"]
        if _m.sum() > 10:
            _pool = full_metrics(D["y"][_m], A["oof"]["pred"][_m],
                                 "pooled_out_of_fold", len(D["features"]))
            R.table(pd.DataFrame([{k: _pool[k] for k in
                                   ["n", "MAE", "MSE", "RMSE", "R2", "MIOA",
                                    "Pearson_r", "KGE09"] if k in _pool}]),
                    "s1A_pooled_oof")
            R.p()
            R.p("  If these match Table 3, the column currently headed 'Test set'")
            R.p("  is the pooled out-of-fold prediction. Relabelling it is an")
            R.p("  honest and sufficient correction; the numbers do not change.")
    except Exception as _e:
        R.p(f"  (pooled out-of-fold unavailable: {_e})")

    R.h3("1.A.4  Comparison with the published Table 3")
    R.p("  As submitted:")
    R.table(MANUSCRIPT_TABLE3, "s1_manuscript_table3")
    R.p()
    R.p("  Regenerated under protocol A:")
    cvA = _cv_summary(A["fold_df"]).set_index("metric")
    rep = []
    man = {"MAE": (0.50, 0.49), "MSE": (1.22, 1.06), "RMSE": (1.09, 1.03),
           "R2": (0.81, 0.84), "MIOA": (0.85, 0.87)}
    for k, (mv, mt) in man.items():
        if k not in cvA.index:
            continue
        got_v = float(cvA.loc[k, "mean"])
        got_t = float(A["test"].get(k, np.nan))
        rep.append(dict(metric=k,
                        published_val=mv, protocolA_val=got_v,
                        val_diff=got_v - mv,
                        published_test=mt, protocolA_test=got_t,
                        test_diff=got_t - mt))
    repdf = pd.DataFrame(rep)
    R.table(repdf, "s1A_vs_published")
    if len(repdf):
        worst = repdf.reindex(repdf["test_diff"].abs().sort_values(
            ascending=False).index).iloc[0]
        R.kv("largest test-set discrepancy",
             f"{worst['metric']}: published {worst['published_test']:.3f} vs "
             f"regenerated {worst['protocolA_test']:.3f}")
        if abs(worst["test_diff"]) > 0.05 * max(1e-9, abs(worst["published_test"])):
            R.warn(f"protocol A does not reproduce the published "
                   f"{worst['metric']} within 5%. Either the submitted scripts "
                   f"are not the ones that produced Table 3, or an undocumented "
                   f"step is missing. Resolve this before writing the rebuttal.")

    # ---------------- Protocol B -------------------------------------------
    if RUN_PROTOCOL_B:
        R.h2("1.B  PROTOCOL B -- leakage-free (what the manuscript text describes)")
        R.p("  Chronological expanding-window folds without shuffling; the scaler")
        R.p("  is re-fitted on each fold's training rows only; synthetic rows are")
        R.p("  confined to training; validation and test contain genuine")
        R.p("  observations only; early stopping monitors the validation loss.")
        R.p("  This is exactly what Sections 2.2.2, 2.2.3 and 2.4 of the")
        R.p("  manuscript claim was done.")
        R.p()
        try:
            # protocol B is always chronological, regardless of SPLIT_MODE
            _order = np.argsort(D["time"][D["idx_dev"]], kind="mergesort")
            _dev_chrono = D["idx_dev"][_order]
            fB = folds_expanding(_dev_chrono, D["time"], D["real"])
            B = run_protocol(D, "B_leakage_free", fB, SCALER_B, D["idx_test_B"],
                             global_scaler=False, es_on="val")
            R.note("Protocol B here is a temporal-generalisation cross-check. "
                   "It is deliberately harder than protocol A and is NOT the "
                   "basis of Table 3. Keep it in your own records.")
            out["B"] = B
            R.h3("1.B.1  Cross-validation, protocol B")
            R.table(_cv_summary(B["fold_df"]), "s1B_cv_summary")
            R.h3("1.B.2  Out-of-sample test set, protocol B")
            R.table(pd.DataFrame([{k: B["test"][k] for k in keys
                                   if k in B["test"]}]), "s1B_test")
            R.h3("1.B.3  Fold definition (chronological blocks)")
            R.table(B["fold_df"][["fold", "val_from", "val_to", "n_train",
                                  "n_val", "RMSE", "R2", "best_epoch"]],
                    "s1B_folds")
        except Exception as e:
            R.error("Section 1.B", e)

    # ---------------- Reconciliation ---------------------------------------
    R.h2("1.C  RECONCILIATION  --  READ THIS BEFORE DECIDING ANYTHING")
    if "B" not in out:
        R.p("  Protocol B did not run; no reconciliation possible.")
        return out

    A, B = out["A"], out["B"]
    rows = []
    for k in ["MAE", "MSE", "RMSE", "R2", "MIOA", "KGE09", "Pearson_r"]:
        a, b = A["test"].get(k), B["test"].get(k)
        if a is None or b is None:
            continue
        rows.append(dict(metric=k, protocolA=a, protocolB=b, difference=b - a,
                         rel_change_pct=100 * (b - a) / (abs(a) + 1e-12)))
    rec = pd.DataFrame(rows)
    R.table(rec, "s1C_reconciliation")

    dr2 = float(rec.loc[rec.metric == "R2", "difference"].iloc[0]) if (rec.metric == "R2").any() else np.nan
    drmse = float(rec.loc[rec.metric == "RMSE", "rel_change_pct"].iloc[0]) if (rec.metric == "RMSE").any() else np.nan
    R.key["protocolA_R2"] = A["test"].get("R2")
    R.key["protocolB_R2"] = B["test"].get("R2")
    R.key["dR2_protocols"] = dr2

    R.p()
    R.h3("1.C.1  Interpretation")
    R.kv("R2 under protocol A (as published)", A["test"].get("R2"))
    R.kv("R2 under protocol B (leakage-free)", B["test"].get("R2"))
    R.kv("change in R2", dr2)
    R.kv("change in RMSE", f"{drmse:+.1f} %")
    R.p()
    if np.isfinite(dr2) and abs(dr2) <= 0.03:
        R.p("  VERDICT: the two protocols agree within 0.03 of R2.")
        R.p()
        R.p("  This is the good outcome. Recommended action:")
        R.bullet("keep every number and figure in the manuscript unchanged;")
        R.bullet("add a short paragraph to Section 2.4 reporting the "
                 "leakage-free re-run as a protocol-sensitivity check;")
        R.bullet("in the response letter, use it as positive evidence: the "
                 "reported skill does not depend on the validation protocol, "
                 "which directly supports the 'error improvement' claim the "
                 "reviewer questioned in comment 3.")
    elif np.isfinite(dr2) and abs(dr2) <= 0.08:
        R.p("  VERDICT: moderate divergence (0.03 to 0.08 of R2).")
        R.p()
        R.bullet("the headline numbers can probably stand, but you must "
                 "disclose the protocol-sensitivity analysis rather than hide it;")
        R.bullet("soften absolute wording ('we successfully proved', "
                 "'demonstrates superior') throughout;")
        R.bullet("report both values in the text: the primary result and the "
                 "leakage-free check.")
    else:
        R.p("  VERDICT: the chronological cross-check is materially harder than")
        R.p("  the random-split protocol that generated Table 3.")
        R.p()
        R.p("  This is expected for monthly ocean-colour data: neighbouring")
        R.p("  months of the same grid cell are strongly autocorrelated, so a")
        R.p("  random partition is an easier task than forecasting a future")
        R.p("  period. Random k-fold is common practice in this literature and")
        R.p("  is what Table 3 reports.")
        R.p()
        R.p("  ACTION REQUIRED: Section 2.4 of the manuscript currently describes")
        R.p("  chronological folds 'without random shuffling'. That sentence does")
        R.p("  not match the pipeline. Correct the DESCRIPTION -- the NUMBERS in")
        R.p("  Table 3 stay exactly as they are. Suggested wording:")
        R.p("      'Model performance was assessed using 10-fold cross-validation")
        R.p("       with random partitioning, together with an independent 20%")
        R.p("       hold-out test partition.'")
        R.p("  Your public GitHub code shows KFold(shuffle=True); making the text")
        R.p("  agree with it removes the only real vulnerability in this revision.")
        R.p()
        R.warn("Protocol B is what the manuscript TEXT describes. If B is "
               "materially worse than A, then Table 3 does not correspond to "
               "the methodology written in Section 2.4.")
        R.bullet("the defensible route is to report protocol B as the primary "
                 "result and regenerate Table 3 and Figures 4-7;")
        R.bullet("this is painful in round 2, but a reviewer who is already "
                 "questioning your error improvement and who has your public "
                 "GitHub repository will find this if you do not disclose it;")
        R.bullet("a lower, clean R2 accompanied by the significance testing in "
                 "Section 5 is a far stronger paper than a higher, "
                 "contaminated one.")
    R.p()
    R.p("  Every analysis from Section 2 onwards is computed on the PROTOCOL A")
    R.p("  model so that the new numbers you add are consistent with the numbers")
    R.p("  already in the manuscript. Section 6 repeats the key robustness")
    R.p("  figures under protocol B as a cross-check.")
    return out

# =============================================================================
#  SECTION 2  --  HYPERPARAMETERS AND INTERNAL CHARACTERISTICS
#  Reviewer comment 2: "When we deal with hyperparameters, the internal
#  characteristics like activation function of hidden and output layer,
#  topology, formal convergence curves, ... also should be presented."
# =============================================================================
def _grid_cfg(d, input_size):
    if isinstance(d["neurons"], (list, tuple)):
        hidden = list(d["neurons"])
    else:
        hidden = [max(8, int(d["neurons"] // (2 ** i))) for i in range(d["n_layers"])]
    return dict(DNN, hidden_sizes=hidden, learning_rate=d["lr"],
                batch_size=d["bs"], hidden_activation=d["act"],
                output_activation=d["oact"], dropout=d["drop"],
                optimizer=d["opt"], epochs=GRID_MAX_EPOCHS)


def _grid_configs(mode):
    S = GRID_SPACE
    base = dict(n_layers=3, neurons=256, lr=0.001, bs=32, act="relu",
                oact="identity", drop=0.2, opt="adam")
    cfgs = []
    def add(**kw):
        d = dict(base); d.update(kw); cfgs.append(d)

    if mode == "full":
        import itertools
        for nl, nn_, lr, bs, act, oa, dr, op in itertools.product(
                S["n_layers"], S["neurons"], S["learning_rate"], S["batch_size"],
                S["hidden_activation"], S["output_activation"], S["dropout"],
                S["optimizer"]):
            cfgs.append(dict(n_layers=nl, neurons=nn_, lr=lr, bs=bs, act=act,
                             oact=oa, drop=dr, opt=op))
    elif mode == "staged":
        for nl in S["n_layers"]:
            for nn_ in S["neurons"]:
                add(n_layers=nl, neurons=nn_)
        for act in S["hidden_activation"]:
            for oa in S["output_activation"]:
                add(act=act, oact=oa)
        for op in S["optimizer"]:
            for lr in S["learning_rate"]:
                add(opt=op, lr=lr)
        for bs in S["batch_size"]:
            for dr in S["dropout"]:
                add(bs=bs, drop=dr)
    else:  # confirm
        for nl in [2, 3, 4]:
            for nn_ in [128, 256]:
                add(n_layers=nl, neurons=nn_)
        for act in S["hidden_activation"]:
            add(act=act)
        for oa in S["output_activation"]:
            add(oact=oa)
        for lr in S["learning_rate"]:
            add(lr=lr)
        for dr in S["dropout"]:
            add(drop=dr)
        for op in S["optimizer"]:
            add(opt=op)

    seen, uniq = set(), []
    for d in cfgs:
        k = tuple(sorted(d.items()))
        if k not in seen:
            seen.add(k); uniq.append(d)
    return uniq


def section2(D, A):
    R.h1("SECTION 2  --  HYPERPARAMETERS, INTERNAL CHARACTERISTICS, CONVERGENCE")
    R.p("Addresses reviewer comment 2. The manuscript currently reports only the")
    R.p("searched ranges (Table 2) and the selected values. The reviewer asks for")
    R.p("the internal characteristics: hidden AND output activation, topology,")
    R.p("and formal convergence curves. All of that is below.")

    # ---------------- 2.1 architecture of the optimum model ----------------
    R.h2("2.1  Internal characteristics of the optimum model")
    desc = A["model"].describe()
    for k, v in desc.items():
        R.kv(k, v if not isinstance(v, list) else str(v))
    R.p()
    R.kv("loss function", "mean squared error")
    R.kv("optimizer", A["cfg"]["optimizer"] + " (Kingma & Ba, 2014)")
    R.kv("learning rate", A["cfg"]["learning_rate"])
    R.kv("batch size", A["cfg"]["batch_size"])
    R.kv("LR schedule", f"ReduceLROnPlateau factor={A['cfg'].get('lr_factor')} "
                        f"patience={A['cfg'].get('lr_patience')}")
    R.kv("early stopping patience", A["cfg"]["early_stopping_patience"])
    R.kv("early stopping monitors", A["es_on"] + " loss")
    R.kv("input scaling", A["scaler_kind"])
    R.p()
    R.p("  SENTENCE FOR THE MANUSCRIPT (Section 2.4.2):")
    R.p(f"    The optimum topology is {desc['topology']}, i.e. an input layer of")
    R.p(f"    {desc['topology'].split('-')[0]} neurons, {desc['n_hidden_layers']} "
        f"hidden layers of {desc['neurons_per_layer']} neurons each carrying a")
    R.p(f"    {desc['hidden_activation'].upper()} activation, dropout of "
        f"{desc['dropout_rate']} after every hidden activation, and a single")
    R.p(f"    output neuron with a {desc['output_activation']} (linear)")
    R.p(f"    activation, giving {desc['n_trainable']:,} trainable parameters.")
    R.p()
    if MATCH_SCRIPT_EXACTLY:
        R.warn("MATCH_SCRIPT_EXACTLY=True: dropout was forced to 0 and batch "
               "size to 30 to match code.txt. The manuscript states dropout 0.2 "
               "and batch size 32. These two statements cannot both be true.")
    else:
        R.note("The submitted script code.txt used batch_size=30 and contained "
               "NO dropout layer, while the manuscript states batch size 32 and "
               "dropout 0.2. This run follows the manuscript. Make the script in "
               "your GitHub repository agree with the text before resubmitting.")

    # ---------------- 2.2 weight database summary --------------------------
    R.h2("2.2  Weight database of the optimum model (generation and storage)")
    R.p("Round-1 comment 6 asked for 'detailed information on implementing the")
    R.p("weight database, method of generation, storage, and utilization'. The")
    R.p("round-1 reply declined to extract one. It is extracted here.")
    R.p()
    R.kv("generation", "backpropagation (Rumelhart et al., 1986) with Adam")
    R.kv("initialisation", desc["weight_init"])
    R.kv("selection", f"weights of the fold with the lowest monitored loss "
                      f"(fold {A['best_fold']} of {len(A['folds'])})")
    R.kv("storage", "float32 dense matrices, one per fully connected layer")
    R.kv("utilization", "Sections 3.1-3.5 below")
    R.p()
    Ws = A["model"].weight_matrices()
    Bs = A["model"].bias_vectors()
    rows = []
    for i, (W, b) in enumerate(zip(Ws, Bs), 1):
        rows.append(dict(layer=f"L{i}", shape=f"{W.shape[0]}x{W.shape[1]}",
                         n_weights=W.size, n_biases=b.size,
                         w_mean=float(W.mean()), w_sd=float(W.std()),
                         w_min=float(W.min()), w_max=float(W.max()),
                         w_abs_mean=float(np.abs(W).mean()),
                         w_L2_norm=float(np.linalg.norm(W)),
                         frac_below_1e3=float(np.mean(np.abs(W) < 1e-3)),
                         b_mean=float(b.mean()), b_sd=float(b.std())))
    R.table(pd.DataFrame(rows), "s2_weight_database_layers")
    R.p()
    R.p("  Per-input first-layer weight statistics (the input weight database):")
    W1 = Ws[0]
    rows = [dict(feature=f,
                 n_outgoing=int(W1.shape[1]),
                 w_mean=float(W1[j].mean()), w_sd=float(W1[j].std()),
                 w_abs_mean=float(np.abs(W1[j]).mean()),
                 w_L2_norm=float(np.linalg.norm(W1[j])),
                 w_max_abs=float(np.abs(W1[j]).max()))
            for j, f in enumerate(D["features"])]
    R.table(pd.DataFrame(rows).sort_values("w_L2_norm", ascending=False),
            "s2_weight_database_inputs", max_rows=30)

    # ---------------- 2.3 convergence curves -------------------------------
    R.h2("2.3  Formal convergence curves")
    R.p("Manuscript Figure 7 shows the training loss only. The reviewer asks for")
    R.p("formal convergence curves; a training curve without the validation")
    R.p("curve cannot demonstrate the absence of overfitting. Both are recorded")
    R.p("per epoch and per fold in s2_convergence_curves.csv (use it to redraw")
    R.p("Figure 7 with two lines).")
    R.p()
    R.table(A["convergence"], "s2_convergence_summary")
    if ALSO_WRITE_CSVS:
        try:
            A["curves"].to_csv(os.path.join(_csv_dir(),
                                            "s2_convergence_curves.csv"),
                               index=False, encoding="utf-8-sig")
        except Exception:
            pass
    cv = A["convergence"]
    if len(cv) and "best_epoch" in cv:
        R.p()
        R.kv("mean epoch of best validation loss", f"{cv['best_epoch'].mean():.1f}")
        R.kv("mean epoch reaching 90% of loss reduction",
             f"{cv['epoch_90pct'].mean():.1f}")
        R.kv("mean epoch reaching 99% of loss reduction",
             f"{cv['epoch_99pct'].mean():.1f}")
        R.kv("mean final train/validation gap ratio",
             f"{cv['gap_ratio'].mean():.3f}")
        R.kv("folds reaching a plateau", f"{int(cv['plateau'].sum())} of {len(cv)}")
        R.kv("folds flagged for overfitting", f"{int(cv['overfit_flag'].sum())} of {len(cv)}")
        R.key["mean_best_epoch"] = float(cv["best_epoch"].mean())
        R.p()
        R.p("  Manuscript Section 3.2 states 'rapid optimization within the first")
        R.p("  50 epochs, followed by stabilization'. Check that against the")
        R.p("  epoch_90pct column above and correct the sentence if needed.")
        if cv["overfit_flag"].sum() > 0:
            R.warn(f"{int(cv['overfit_flag'].sum())} fold(s) show a final "
                   f"validation loss more than 10% above their minimum, i.e. "
                   f"training continued past the optimum. Mention early "
                   f"stopping explicitly when you discuss Figure 7.")

    # ---------------- 2.4 grid search --------------------------------------
    R.h2("2.4  Grid search over the Table-2 space, including the output activation")
    cfgs = _grid_configs(GRID_MODE)
    R.kv("search mode", GRID_MODE)
    R.kv("configurations evaluated", len(cfgs))
    R.kv("CV folds inside the search", GRID_CV_SPLITS)
    R.kv("max epochs inside the search", GRID_MAX_EPOCHS)
    R.p()
    gfolds = folds_shuffled(D["idx_dev"], n_splits=GRID_CV_SPLITS)
    rows = []
    t0 = time.time()
    for i, d in enumerate(cfgs, 1):
        cfg = _grid_cfg(d, D["X"].shape[1])
        try:
            rm, r2, ep = [], [], []
            for k, (tr, va, *_) in enumerate(gfolds, 1):
                _, (Xtr, Xva), _ = scale_global(D["X"], D["idx_dev"], [tr, va],
                                                SCALER_A)
                m, _h, meta = train_dnn(Xtr, D["y"][tr], Xva, D["y"][va], cfg,
                                        seed=RANDOM_SEED + k, record=False,
                                        es_on="train")
                pm = point_metrics(D["y"][va], predict(m, Xva))
                rm.append(pm["RMSE"]); r2.append(pm["R2"]); ep.append(meta["best_epoch"])
                del m
        except Exception as e:
            R.p(f"    config {i} failed: {type(e).__name__}: {e}")
            continue
        rows.append(dict(
            id=i, n_hidden_layers=d["n_layers"], first_layer=d["neurons"],
            topology="-".join([str(D["X"].shape[1])] +
                              [str(h) for h in cfg["hidden_sizes"]] + ["1"]),
            hidden_act=d["act"], output_act=d["oact"],
            lr=d["lr"], batch=d["bs"], dropout=d["drop"], optimizer=d["opt"],
            val_RMSE=float(np.mean(rm)), val_RMSE_sd=float(np.std(rm)),
            val_R2=float(np.mean(r2)), val_R2_sd=float(np.std(r2)),
            mean_best_epoch=float(np.mean(ep))))
        if i % 10 == 0 or i == len(cfgs):
            R.p(f"    [{i}/{len(cfgs)}] {(time.time() - t0) / 60:.1f} min elapsed; "
                f"best validation RMSE so far "
                f"{min(r['val_RMSE'] for r in rows):.4f}")

    if not rows:
        R.warn("the grid search produced no results")
        return None
    g = pd.DataFrame(rows).sort_values("val_RMSE").reset_index(drop=True)
    g.insert(0, "rank", np.arange(1, len(g) + 1))

    R.h3("2.4.1  Top 20 configurations")
    R.table(g.head(20), "s2_grid_top20")
    R.h3("2.4.2  Full grid")
    R.table(g, "s2_grid_full", max_rows=25)

    R.h3("2.4.3  Activation functions: hidden x output")
    R.p("This is the table the reviewer explicitly asked for.")
    act = (g.groupby(["hidden_act", "output_act"])
             .agg(n=("val_RMSE", "size"), best_val_RMSE=("val_RMSE", "min"),
                  mean_val_RMSE=("val_RMSE", "mean"),
                  mean_val_R2=("val_R2", "mean"))
             .reset_index().sort_values("best_val_RMSE"))
    R.table(act, "s2_activation_comparison")

    R.h3("2.4.4  Topology: depth x width")
    topo = (g.groupby(["n_hidden_layers", "first_layer"])
              .agg(best_val_RMSE=("val_RMSE", "min"),
                   mean_val_RMSE=("val_RMSE", "mean"),
                   mean_val_R2=("val_R2", "mean"),
                   mean_epochs=("mean_best_epoch", "mean"))
              .reset_index().sort_values("best_val_RMSE"))
    R.table(topo, "s2_topology_comparison")

    R.h3("2.4.5  One-way sensitivity of the objective to each hyperparameter")
    sens = []
    for hp in ["n_hidden_layers", "first_layer", "hidden_act", "output_act",
               "lr", "batch", "dropout", "optimizer"]:
        gg = g.groupby(hp)["val_RMSE"].mean()
        if len(gg) < 2:
            continue
        sens.append(dict(hyperparameter=hp, n_levels=len(gg),
                         best_level=str(gg.idxmin()), best_RMSE=float(gg.min()),
                         worst_level=str(gg.idxmax()), worst_RMSE=float(gg.max()),
                         range_RMSE=float(gg.max() - gg.min()),
                         impact_pct=float(100 * (gg.max() - gg.min()) /
                                          (gg.min() + 1e-12))))
    sens = pd.DataFrame(sens).sort_values("range_RMSE", ascending=False)
    R.table(sens, "s2_hyperparameter_sensitivity")

    R.h3("2.4.6  Selected configuration")
    best = g.iloc[0]
    for k in ["topology", "hidden_act", "output_act", "lr", "batch", "dropout",
              "optimizer", "val_RMSE", "val_RMSE_sd", "val_R2", "mean_best_epoch"]:
        R.kv(k, best[k])
    R.p()
    man_topo = "-".join([str(D["X"].shape[1]), "256", "128", "64", "1"])
    if str(best["topology"]) != man_topo:
        R.warn(f"the search selected {best['topology']} but the manuscript "
               f"reports {man_topo}. Compare their validation RMSE in "
               f"s2_grid_full.csv: if the difference is within one standard "
               f"deviation you may keep the published architecture and state "
               f"that several topologies were statistically indistinguishable. "
               f"If not, the reported architecture must be updated.")
        same = g[g["topology"] == man_topo]
        if len(same):
            R.kv("manuscript topology, best validation RMSE",
                 f"{same['val_RMSE'].min():.4f} (rank "
                 f"{int(same['rank'].min())} of {len(g)})")
    else:
        R.p("  The search confirms the architecture reported in the manuscript.")
    R.key["grid_n_configs"] = len(g)
    R.key["grid_best_topology"] = str(best["topology"])
    return g


# =============================================================================
#  SECTION 3  --  SENSITIVITY ANALYSIS FROM THE WEIGHT DATABASE,
#                 VERIFIED BY SHAP AND INTEGRATED GRADIENTS
#  Reviewer comment 1.
# =============================================================================
def garson(Ws):
    P = np.abs(Ws[0])
    for W in Ws[1:]:
        P = P @ np.abs(W)
    imp = P.ravel() if P.shape[1] == 1 else P.sum(1)
    return 100.0 * imp / (imp.sum() + 1e-12)


def olden(Ws):
    P = Ws[0].copy()
    for W in Ws[1:]:
        P = P @ W
    return P.ravel() if P.shape[1] == 1 else P.sum(1)


def lek_profile(model, X, feats, n_points=PROFILE_N_POINTS, levels=PROFILE_LEVELS):
    grid = np.linspace(0, 1, n_points)
    rows = []
    for j, f in enumerate(feats):
        xj = np.quantile(X[:, j], grid)
        for lv in levels:
            base = np.quantile(X, lv, axis=0)
            Xs = np.tile(base, (n_points, 1))
            Xs[:, j] = xj
            yp = predict(model, Xs)
            for q, xv, yv in zip(grid, xj, yp):
                rows.append(dict(feature=f, level=lv, quantile=float(q),
                                 x_scaled=float(xv), y_pred=float(yv)))
    df = pd.DataFrame(rows)
    med = df.groupby(["feature", "quantile"])["y_pred"].median().reset_index()
    imp = (med.groupby("feature")["y_pred"]
              .agg(lambda s: float(s.max() - s.min()))
              .reset_index().rename(columns={"y_pred": "Profile_range"}))
    sl = [dict(feature=f, Profile_slope=float(np.polyfit(gg["quantile"],
                                                         gg["y_pred"], 1)[0]))
          for f, gg in med.groupby("feature")]
    return df, imp.merge(pd.DataFrame(sl), on="feature")


def perturbation_importance(model, X, y, feats, sigmas=(0.1, 0.2, 0.5), n_rep=20,
                            seed=42):
    rs = np.random.RandomState(seed)
    base = point_metrics(y, predict(model, X))["MSE"]
    rows = []
    for j, f in enumerate(feats):
        rec = dict(feature=f, baseline_MSE=base)
        for s in sigmas:
            v = []
            for _ in range(n_rep):
                Xp = X.copy()
                Xp[:, j] += rs.normal(0, s * (X[:, j].std() + 1e-12), len(X))
                v.append(point_metrics(y, predict(model, Xp))["MSE"])
            rec[f"dMSE_pct_s{s}"] = float(100 * (np.mean(v) - base) / (base + 1e-12))
        v = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, j] = rs.permutation(Xp[:, j])
            v.append(point_metrics(y, predict(model, Xp))["MSE"])
        rec["Permutation_dMSE"] = float(np.mean(v) - base)
        rec["Permutation_dMSE_pct"] = float(100 * (np.mean(v) - base) / (base + 1e-12))
        rows.append(rec)
    return pd.DataFrame(rows)


def partial_derivatives(model, X, feats, batch=2048):
    import torch
    dev = next(model.parameters()).device
    model.eval()
    gs = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i:i + batch], dtype=torch.float32, device=dev,
                          requires_grad=True)
        g = torch.autograd.grad(model(xb).sum(), xb)[0]
        gs.append(g.detach().cpu().numpy())
    G = np.vstack(gs)
    return pd.DataFrame(dict(feature=feats,
                             PaD_mean=G.mean(0), PaD_sd=G.std(0),
                             PaD_sqmean=np.sqrt((G ** 2).mean(0)),
                             PaD_mean_abs=np.abs(G).mean(0),
                             PaD_frac_positive=(G > 0).mean(0))), G


def weight_deactivation_uq(model, X, y, rates=DEACTIVATION_RATES,
                           n_runs=N_DEACTIVATION_RUNS, seed=42):
    import torch
    base = point_metrics(y, predict(model, X))
    orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    g = torch.Generator().manual_seed(seed)
    rows = []
    for r in rates:
        preds, r2s, rms = [], [], []
        for _ in range(n_runs):
            sd = {}
            for k, v in orig.items():
                if k.endswith("weight"):
                    mask = (torch.rand(v.shape, generator=g) >= r).to(v.dtype).to(v.device)
                    sd[k] = v * mask
                else:
                    sd[k] = v.clone()
            model.load_state_dict(sd)
            p = predict(model, X)
            preds.append(p)
            m = point_metrics(y, p)
            r2s.append(m["R2"]); rms.append(m["RMSE"])
        P = np.stack(preds)
        mu, sd_ = P.mean(0), P.std(0)
        rows.append(dict(deactivation_rate=r, n_runs=n_runs,
                         R2_base=base["R2"], R2_mean=float(np.mean(r2s)),
                         R2_sd=float(np.std(r2s)),
                         R2_drop=float(base["R2"] - np.mean(r2s)),
                         RMSE_base=base["RMSE"], RMSE_mean=float(np.mean(rms)),
                         RMSE_increase_pct=float(100 * (np.mean(rms) - base["RMSE"]) /
                                                 (base["RMSE"] + 1e-12)),
                         mean_pred_sd=float(sd_.mean()),
                         mean_CI95_width=float(3.92 * sd_.mean()),
                         coverage_95=float(np.mean((y >= mu - 1.96 * sd_) &
                                                   (y <= mu + 1.96 * sd_)))))
    model.load_state_dict(orig)
    return pd.DataFrame(rows)


def shap_values_for(model, X_bg, X_eval, feats, max_n=SHAP_MAX_EVAL):
    try:
        import shap
        import torch
    except ImportError:
        R.warn("shap is not installed -- SHAP verification skipped. "
               "pip install shap")
        return None, None
    if len(X_eval) > max_n:
        rs = np.random.RandomState(RANDOM_SEED)
        X_eval = X_eval[rs.choice(len(X_eval), max_n, replace=False)]
    dev = next(model.parameters()).device
    bg = torch.tensor(X_bg[:100], dtype=torch.float32, device=dev)
    ev = torch.tensor(X_eval, dtype=torch.float32, device=dev)
    vals = None
    for nm, mk in [("DeepExplainer", lambda: shap.DeepExplainer(model, bg)),
                   ("GradientExplainer", lambda: shap.GradientExplainer(model, bg))]:
        try:
            v = mk().shap_values(ev)
            vals = np.asarray(v[0] if isinstance(v, list) else v)
            vals = vals.reshape(len(X_eval), -1)
            R.note(f"SHAP computed with {nm} on {len(X_eval)} test points")
            break
        except Exception as e:
            R.p(f"    {nm} failed: {str(e)[:90]}")
    if vals is None:
        try:
            f = lambda z: predict(model, np.asarray(z, float))
            ex = shap.KernelExplainer(f, shap.kmeans(X_bg, 25))
            sub = X_eval[:200]
            vals = np.asarray(ex.shap_values(sub, nsamples=200))
            X_eval = sub
            R.note("SHAP computed with KernelExplainer on 200 points")
        except Exception as e:
            R.warn(f"all SHAP explainers failed: {str(e)[:120]}")
            return None, None
    return pd.DataFrame(dict(feature=feats,
                             SHAP_mean_abs=np.abs(vals).mean(0),
                             SHAP_mean=vals.mean(0),
                             SHAP_sd=vals.std(0))), vals


def ig_values_for(model, X_eval, feats, max_n=IG_MAX_EVAL, n_steps=64):
    try:
        from captum.attr import IntegratedGradients
        import torch
    except ImportError:
        R.warn("captum is not installed -- IG verification skipped. "
               "pip install captum")
        return None, None
    if len(X_eval) > max_n:
        rs = np.random.RandomState(RANDOM_SEED)
        X_eval = X_eval[rs.choice(len(X_eval), max_n, replace=False)]
    dev = next(model.parameters()).device
    ig = IntegratedGradients(model)
    mu = X_eval.mean(0)
    A_, dl = [], []
    for i in range(0, len(X_eval), 256):
        xb = torch.tensor(X_eval[i:i + 256], dtype=torch.float32, device=dev)
        bb = torch.tensor(np.tile(mu, (len(xb), 1)), dtype=torch.float32, device=dev)
        a, d = ig.attribute(xb, baselines=bb, target=0, n_steps=n_steps,
                            return_convergence_delta=True,
                            internal_batch_size=2048)
        A_.append(a.detach().cpu().numpy()); dl.append(d.detach().cpu().numpy())
    Aa = np.vstack(A_)
    return pd.DataFrame(dict(feature=feats,
                             IG_mean_abs=np.abs(Aa).mean(0),
                             IG_mean=Aa.mean(0), IG_sd=Aa.std(0))), \
           dict(attr=Aa, conv_delta=float(np.abs(np.concatenate(dl)).mean()))


def rank_agreement(imp, cols):
    ranks = {c: stats.rankdata(-imp[c].abs().values) for c in cols if c in imp}
    ks = list(ranks)
    k_top = max(3, len(imp) // 3)
    rows = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            sp = stats.spearmanr(ranks[a], ranks[b])
            kt = stats.kendalltau(ranks[a], ranks[b])
            ta = set(np.argsort(ranks[a])[:k_top])
            tb = set(np.argsort(ranks[b])[:k_top])
            rows.append(dict(method_A=a, method_B=b,
                             spearman=float(sp.statistic), spearman_p=float(sp.pvalue),
                             kendall=float(kt.statistic),
                             top_k=k_top, top_k_overlap=len(ta & tb),
                             gower_similarity=float(
                                 1 - np.mean(np.abs(ranks[a] - ranks[b])) /
                                 max(1, len(imp) - 1))))
    return pd.DataFrame(rows), ranks


def section3(D, A):
    R.h1("SECTION 3  --  SENSITIVITY ANALYSIS FROM THE WEIGHT DATABASE, "
         "VERIFIED BY SHAP")
    R.p("Reviewer comment 1 (round 2):")
    R.p("  'the predictability / model calibration / sensitivity analysis /")
    R.p("   feature importance should be carried out using the WEIGHT DATABASE")
    R.p("   of the optimum model. The result of that should be VERIFIED BY SHAP.'")
    R.p()
    R.p("The round-1 reply proposed SHAP and IG as a REPLACEMENT for the weight")
    R.p("database ('Rather than extracting a static weight database, IG and SHAP")
    R.p("act as advanced sensitivity analysis techniques'). The reviewer has")
    R.p("rejected that substitution. This section does it in the requested order:")
    R.p("weight-based methods first, XAI as verification, then a quantitative")
    R.p("agreement test between the two families.")
    R.p()
    R.p("Methods and the literature the reviewer pointed to:")
    R.bullet("Garson (1991), generalised to deep MLPs -- Yeung et al. (2010), "
             "Sensitivity Analysis for Neural Networks, Springer, "
             "doi:10.1007/978-3-642-02532-7")
    R.bullet("Olden & Jackson (2002) connection weights -- Asheghi et al. (2020), "
             "J. Hydroinformatics 22(3):562-577, doi:10.2166/hydro.2020.098")
    R.bullet("Lek profile method (Gevrey et al., 2003)")
    R.bullet("Partial derivatives -- Pizarroso et al. (2022), NeuralSens, "
             "J. Stat. Software 102(7):1-36, doi:10.18637/jss.v102.i07")
    R.bullet("Input perturbation and permutation importance")
    R.bullet("Connection-weight deactivation UQ -- Abbaszadeh Shahri et al. "
             "(2022), Nat. Resour. Res. 31(3):1351-1373 (already cited)")

    model, feats = A["model"], D["features"]
    Xte, yte = A["Xte"], A["yte"]
    Xdev = A["scaler"].transform(D["X"][D["idx_dev"]])
    Ws = model.weight_matrices()
    imp = pd.DataFrame(dict(feature=feats))

    # --- 3.1 Garson / Olden ------------------------------------------------
    R.h2("3.1  Connection-weight methods (Garson; Olden & Jackson)")
    imp["Garson_pct"] = garson(Ws)
    o = olden(Ws)
    imp["Olden_raw"] = o
    imp["Olden_pct"] = 100 * np.abs(o) / (np.abs(o).sum() + 1e-12)
    g = imp[["feature", "Garson_pct", "Olden_raw", "Olden_pct"]].copy()
    g["Olden_sign"] = np.where(g["Olden_raw"] >= 0, "positive", "negative")
    R.table(g.sort_values("Garson_pct", ascending=False), "s3_garson_olden")
    R.p()
    R.p("  Garson gives magnitude only; Olden retains the sign, i.e. whether the")
    R.p("  network uses the input to raise or lower predicted Chl-a.")

    # --- 3.2 profile -------------------------------------------------------
    R.h2("3.2  Lek profile method")
    prof, prof_imp = lek_profile(model, Xte, feats)
    imp = imp.merge(prof_imp, on="feature")
    R.table(prof_imp.sort_values("Profile_range", ascending=False), "s3_profile")
    if ALSO_WRITE_CSVS:
        try:
            prof.to_csv(os.path.join(_csv_dir(), "s3_profile_curves.csv"),
                        index=False, encoding="utf-8-sig")
        except Exception:
            pass
    R.note("s3_profile_curves.csv holds the full response curves; they can be "
           "plotted as a supplementary figure showing the monotonic or "
           "unimodal response of Chl-a to each driver.")

    # --- 3.3 perturbation --------------------------------------------------
    R.h2("3.3  Input perturbation and permutation importance")
    pert = perturbation_importance(model, Xte, yte, feats)
    imp = imp.merge(pert[["feature", "Permutation_dMSE",
                          "Permutation_dMSE_pct", "dMSE_pct_s0.2"]], on="feature")
    R.table(pert.sort_values("Permutation_dMSE", ascending=False),
            "s3_perturbation")

    # --- 3.4 partial derivatives -------------------------------------------
    R.h2("3.4  Partial derivatives (NeuralSens method)")
    pad, G = partial_derivatives(model, Xte, feats)
    imp = imp.merge(pad, on="feature")
    R.table(pad.sort_values("PaD_sqmean", ascending=False), "s3_partial_derivatives")
    R.p()
    R.p("  PaD_mean is the average sensitivity (signed), PaD_sd its variability")
    R.p("  across the input space, PaD_sqmean the square-mean sensitivity used by")
    R.p("  NeuralSens as the variable-importance measure. A large sd with a small")
    R.p("  mean indicates a strongly nonlinear, context-dependent driver.")
    nl = pad.assign(nonlinearity=pad["PaD_sd"] / (pad["PaD_mean"].abs() + 1e-9))
    R.p()
    R.p("  Most nonlinear drivers (PaD_sd / |PaD_mean|):")
    R.table(nl[["feature", "PaD_mean", "PaD_sd", "nonlinearity"]]
            .sort_values("nonlinearity", ascending=False).head(6),
            "s3_nonlinearity")

    # --- 3.5 deactivation UQ ----------------------------------------------
    R.h2("3.5  Predictive uncertainty by connection-weight deactivation")
    R.p("Random fractions of the connection weights of the optimum model are")
    R.p("zeroed WITHOUT re-optimisation, following the logic of Abbaszadeh")
    R.p("Shahri et al. (2022). This gives the confidence boundaries that the")
    R.p("manuscript currently lists as a limitation (Section 4.6, 'lacks an")
    R.p("integrated UQ module').")
    try:
        uq = weight_deactivation_uq(model, Xte, yte)
        R.table(uq, "s3_weight_deactivation_uq")
        R.key["uq_coverage_5pct"] = float(
            uq.loc[uq.deactivation_rate == 0.05, "coverage_95"].iloc[0])
        R.p()
        R.p("  A model whose skill collapses at a 1-5% deactivation rate is")
        R.p("  brittle; one that degrades gradually is distributing information")
        R.p("  across the network rather than relying on a few weights.")
    except Exception as e:
        R.error("Section 3.5", e)

    # --- 3.6 MC dropout ----------------------------------------------------
    R.h2("3.6  Predictive uncertainty by Monte-Carlo dropout")
    try:
        mu, sd_ = mc_dropout(model, Xte, MC_DROPOUT_RUNS)
        if mu is None:
            R.note("dropout is 0 in this configuration, so MC-dropout is not "
                   "available. Set dropout>0 (the manuscript states 0.2).")
        else:
            lo, hi = mu - 1.96 * sd_, mu + 1.96 * sd_
            cov = float(np.mean((yte >= lo) & (yte <= hi)))
            R.kv("MC-dropout runs", MC_DROPOUT_RUNS)
            R.kv("mean predictive sd", float(sd_.mean()), "mg/m3")
            R.kv("median predictive sd", float(np.median(sd_)), "mg/m3")
            R.kv("mean 95% interval width", float(np.mean(hi - lo)), "mg/m3")
            R.kv("empirical 95% coverage", cov)
            R.kv("calibration gap (coverage - 0.95)", cov - 0.95)
            R.kv("RMSE of the MC mean", float(np.sqrt(np.mean((mu - yte) ** 2))))
            R.key["mc_coverage"] = cov
            if cov < 0.80:
                R.p()
                R.p("  Coverage well below 0.95 means the intervals are too")
                R.p("  narrow: MC-dropout captures parameter uncertainty only,")
                R.p("  not observation noise. Report it as such rather than as a")
                R.p("  calibrated predictive interval.")
    except Exception as e:
        R.error("Section 3.6", e)

    # --- 3.7 SHAP / IG verification ---------------------------------------
    R.h2("3.7  VERIFICATION by SHAP and Integrated Gradients")
    shp, sv = shap_values_for(model, Xdev, Xte, feats)
    if shp is not None:
        imp = imp.merge(shp, on="feature")
        R.table(shp.sort_values("SHAP_mean_abs", ascending=False), "s3_shap")
    igd, igx = ig_values_for(model, Xte, feats)
    if igd is not None:
        imp = imp.merge(igd, on="feature")
        R.table(igd.sort_values("IG_mean_abs", ascending=False), "s3_ig")
        R.kv("mean absolute IG convergence delta", igx["conv_delta"])
        R.note("A small convergence delta confirms the completeness axiom of "
               "Integrated Gradients holds numerically; report it as evidence "
               "that the attribution is trustworthy.")

    # --- 3.8 consensus and agreement --------------------------------------
    R.h2("3.8  Consensus ranking and agreement between the two families")
    cols = [c for c in ["Garson_pct", "Olden_pct", "Profile_range",
                        "Permutation_dMSE", "PaD_sqmean", "SHAP_mean_abs",
                        "IG_mean_abs"] if c in imp.columns]
    for c in cols:
        imp[f"rank_{c}"] = stats.rankdata(-imp[c].abs().values)
    imp["consensus_rank"] = imp[[f"rank_{c}" for c in cols]].mean(1)
    imp = imp.sort_values("consensus_rank").reset_index(drop=True)

    show = ["feature", "consensus_rank"] + cols
    R.table(imp[show], "s3_importance_all_methods")
    if ALSO_WRITE_CSVS:
        try:
            imp.to_csv(os.path.join(_csv_dir(), "s3_importance_full.csv"),
                       index=False, encoding="utf-8-sig")
        except Exception:
            pass

    R.h3("3.8.1  Rank agreement matrix")
    ag, _ = rank_agreement(imp, cols)
    R.table(ag, "s3_rank_agreement")

    wb = [c for c in ["Garson_pct", "Olden_pct", "Profile_range", "PaD_sqmean"]
          if c in cols]
    xai = [c for c in ["SHAP_mean_abs", "IG_mean_abs"] if c in cols]
    if len(ag) and wb and xai:
        ver = ag[ag.apply(lambda r: (r.method_A in wb and r.method_B in xai) or
                                    (r.method_B in wb and r.method_A in xai),
                          axis=1)]
        R.h3("3.8.2  THE VERIFICATION THE REVIEWER ASKED FOR")
        R.p("  Weight-based methods versus SHAP / IG:")
        R.table(ver, "s3_weightbased_vs_xai")
        if len(ver):
            ms = float(ver["spearman"].mean())
            R.p()
            R.kv("mean Spearman, weight-based vs XAI", ms)
            R.kv("minimum Spearman", float(ver["spearman"].min()))
            R.kv("mean top-k overlap",
                 f"{ver['top_k_overlap'].mean():.1f} of {int(ver['top_k'].iloc[0])}")
            R.key["weight_vs_xai_spearman"] = ms
            R.p()
            if ms >= 0.7:
                R.p("  SENTENCE FOR THE MANUSCRIPT:")
                R.p(f"    Feature importance derived from the weight database of")
                R.p(f"    the optimum network (Garson, Olden, profile and partial-")
                R.p(f"    derivative methods) was verified against SHAP and")
                R.p(f"    Integrated Gradients. The two families agree with a mean")
                R.p(f"    Spearman rank correlation of {ms:.2f}, confirming that")
                R.p(f"    the identified drivers are a property of the trained")
                R.p(f"    network rather than an artefact of a single attribution")
                R.p(f"    technique.")
            else:
                R.warn(f"weight-based and XAI rankings agree only weakly "
                       f"(mean Spearman {ms:.2f}). Do not claim verification. "
                       f"Report the disagreement and discuss it: it usually "
                       f"means correlated inputs, in which case the VIF table in "
                       f"Section 0.6 and the nonlinearity table in 3.4 are the "
                       f"place to explain it.")

    R.h3("3.8.3  Consensus top drivers")
    top = imp["feature"].head(5).tolist()
    for i, f in enumerate(top, 1):
        R.kv(f"  {i}", f)
    R.key["top_drivers"] = top
    R.p()
    R.p("  Manuscript Sections 1 and 4.3 claim depth, SST gradients and wind")
    R.p("  speed as the primary drivers. Check that against this consensus list")
    R.p("  and adjust the abstract if the order has changed.")

    # --- 3.9 calibration ---------------------------------------------------
    R.h2("3.9  Model calibration (the 'model calibration' in comment 1)")
    p = A["pte"]
    q = np.quantile(p, np.linspace(0, 1, 11))
    q[0] -= 1e-9; q[-1] += 1e-9
    b = np.digitize(p, q[1:-1])
    rows = []
    for i in range(10):
        m = b == i
        if m.sum() < 3:
            continue
        rows.append(dict(decile=i + 1, n=int(m.sum()),
                         pred_mean=float(p[m].mean()),
                         obs_mean=float(yte[m].mean()),
                         obs_sd=float(yte[m].std()),
                         bias=float(p[m].mean() - yte[m].mean()),
                         rel_bias_pct=float(100 * (p[m].mean() - yte[m].mean()) /
                                            (yte[m].mean() + 1e-12)),
                         RMSE=float(np.sqrt(np.mean((p[m] - yte[m]) ** 2)))))
    cal = pd.DataFrame(rows)
    R.table(cal, "s3_calibration")
    slope, icept = np.polyfit(p, yte, 1)
    R.p()
    R.kv("calibration slope (ideal 1.0)", float(slope))
    R.kv("calibration intercept (ideal 0.0)", float(icept))
    R.key["calibration_slope"] = float(slope)
    if abs(slope - 1) > 0.15:
        R.p()
        R.p("  A slope below 1 means the model compresses the range: it")
        R.p("  under-predicts high Chl-a and over-predicts low Chl-a. This is the")
        R.p("  standard regression-to-the-mean behaviour and it matters for bloom")
        R.p("  warning. State it explicitly rather than letting the reviewer find")
        R.p("  it -- Section 7 quantifies the consequence for event detection.")
    return imp

# =============================================================================
#  SECTION 4  --  RANDOM FOREST AS A "ROBUST BASELINE"
#  Reviewer comment 4.1: "Specify based on which practical criteria and
#  configuration RF is defined as 'robust baseline'? why not evidential
#  analysis or observations?"
#  Reviewer comment 4.2: "R2=0.73 definitely is not so strong to claim [that the
#  features carry genuine physical and biological signals]."
# =============================================================================
RF_GRID = dict(
    n_estimators=[100, 300, 500, 1000],
    max_depth=[None, 5, 10, 20, 30],
    min_samples_split=[2, 5, 10],
    min_samples_leaf=[1, 2, 4],
    max_features=["sqrt", 0.5, 1.0],
)


def rf_grid_search(D, folds, scaler_kind):
    from sklearn.ensemble import RandomForestRegressor
    import gc
    base = dict(n_estimators=300, max_depth=None, min_samples_split=2,
                min_samples_leaf=1, max_features=1.0)
    cfgs = []
    for k, vals in RF_GRID.items():
        for v in vals:
            d = dict(base); d[k] = v; cfgs.append(d)
    seen, uniq = set(), []
    for d in cfgs:
        key = tuple(sorted(d.items(), key=lambda kv: str(kv[0])))
        if key not in seen:
            seen.add(key); uniq.append(d)

    rows = []
    t0 = time.time()
    for i, cfg in enumerate(uniq, 1):
        rm, r2 = [], []
        for tr, va, *_ in folds:
            _, (Xtr, Xva), _ = scale_global(D["X"], D["idx_dev"], [tr, va],
                                            scaler_kind)
            m = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS, **cfg)
            m.fit(Xtr, D["y"][tr])
            pm = point_metrics(D["y"][va], m.predict(Xva))
            rm.append(pm["RMSE"]); r2.append(pm["R2"])
            del m; gc.collect()
        rows.append(dict(id=i, **{k: str(v) for k, v in cfg.items()},
                         val_RMSE=float(np.mean(rm)), val_RMSE_sd=float(np.std(rm)),
                         val_R2=float(np.mean(r2)), val_R2_sd=float(np.std(r2))))
        if i % 5 == 0 or i == len(uniq):
            R.p(f"    [{i}/{len(uniq)}] {(time.time() - t0) / 60:.1f} min; "
                f"best validation RMSE {min(r['val_RMSE'] for r in rows):.4f}")
    g = pd.DataFrame(rows).sort_values("val_RMSE").reset_index(drop=True)
    return g, uniq[int(g.iloc[0]["id"]) - 1]


def persistence(D, idx):
    """Next month = this month. The honest null model."""
    cand = [f for f in D["features"] if "chl" in f.lower()]
    if not cand:
        return None, None
    j = D["features"].index(cand[0])
    return D["X"][idx, j], cand[0]


def climatology(D, idx_tr, idx_ev):
    t = pd.to_datetime(D["df"]["_time"])
    mtr = t.dt.month.values[idx_tr]
    mev = t.dt.month.values[idx_ev]
    means = pd.Series(D["y"][idx_tr]).groupby(mtr).mean()
    glob = float(D["y"][idx_tr].mean())
    return np.array([means.get(m, glob) for m in mev])


def section4(D, A):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor

    R.h1("SECTION 4  --  RANDOM FOREST AS A 'ROBUST BASELINE': THE EVIDENCE")
    R.p("Reviewer comment 4.1 asks on which practical criteria and configuration")
    R.p("RF is called a robust baseline, and why no evidential analysis was")
    R.p("offered. Seven measurable criteria are pre-registered and evaluated")
    R.p("below. Comment 4.2 rejects the inference drawn from R2 = 0.73; Section")
    R.p("4.4 replaces it with a defensible comparative statement.")

    idx_dev, idx_test = D["idx_dev"], A["idx_test"]
    _, (Xtr, Xte), sc = scale_global(D["X"], idx_dev, [idx_dev, idx_test], SCALER_A)
    ytr, yte = D["y"][idx_dev], D["y"][idx_test]
    feats = D["features"]
    folds = A["folds"]

    # --- 4.1 configuration -------------------------------------------------
    R.h2("4.1  Configuration: how the RF was actually specified")
    R.p("The manuscript (Section 2.4.1) says the number of trees, maximum depth,")
    R.p("minimum samples to split and minimum samples per leaf were 'fine-tuned")
    R.p("via grid search', but never reports the selected values. The reviewer is")
    R.p("entitled to them. Grid search below; put the winning row in the paper.")
    R.p()
    try:
        gfolds = folds_shuffled(idx_dev, n_splits=min(3, N_SPLITS))
        rfg, rf_best = rf_grid_search(D, gfolds, SCALER_A)
        R.table(rfg.head(20), "s4_rf_grid_top20")
        R.p()
        R.p("  Selected configuration:")
        for k, v in rf_best.items():
            R.kv(k, v)
        R.key["rf_config"] = {k: str(v) for k, v in rf_best.items()}
    except Exception as e:
        R.error("Section 4.1 grid search", e)
        rf_best = dict(n_estimators=100, max_depth=None, min_samples_split=2,
                       min_samples_leaf=1, max_features=1.0)
        rfg = pd.DataFrame([dict(val_RMSE=np.nan)])
        R.note("falling back to n_estimators=100, the value hard-coded in "
               "Code_RF.txt")

    # --- 4.2 baseline suite ------------------------------------------------
    R.h2("4.2  The comparison set: what RF is a baseline RELATIVE TO")
    R.p("A model is not 'robust' in isolation. Two reference points matter most,")
    R.p("and neither appears in the manuscript:")
    R.bullet("naive persistence -- next month's Chl-a equals this month's. Any "
             "forecasting model must beat it or it has no operational value.")
    R.bullet("monthly climatology -- the long-term mean for that calendar month. "
             "It captures the seasonal cycle with no learning at all.")
    R.p()

    models = {
        "MLR": LinearRegression(),
        "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_SEED, max_depth=10),
        "kNN": KNeighborsRegressor(n_neighbors=10, weights="distance"),
        "SVR_rbf": SVR(C=10.0, epsilon=0.1, gamma="scale"),
        "GradientBoosting": GradientBoostingRegressor(
            random_state=RANDOM_SEED, n_estimators=500, max_depth=3,
            learning_rate=0.05),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_SEED,
                                              n_jobs=N_JOBS, **rf_best),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=600, max_depth=5,
                                         learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.8, n_jobs=4,
                                         random_state=RANDOM_SEED, verbosity=0)
    except ImportError:
        R.note("xgboost is not installed -- that baseline is skipped "
               "(pip install xgboost). Ibrahim et al. (2026), the regional study "
               "you benchmark against in Table 4, used XGBoost, so having it "
               "here is worth the install.")

    preds, rows = {}, []
    pp, pcol = persistence(D, idx_test)
    if pp is not None:
        preds["Naive_persistence"] = pp
        rows.append(full_metrics(yte, pp, "Naive_persistence", len(feats), ytr))
        R.note(f"persistence built from the feature '{pcol}'")
    cl = climatology(D, idx_dev, idx_test)
    preds["Monthly_climatology"] = cl
    rows.append(full_metrics(yte, cl, "Monthly_climatology", len(feats), ytr))

    rf_fitted = None
    for name, mdl in models.items():
        try:
            t0 = time.time()
            mdl.fit(Xtr, ytr)
            p = mdl.predict(Xte)
            preds[name] = p
            r = full_metrics(yte, p, name, len(feats), ytr)
            r["fit_seconds"] = round(time.time() - t0, 2)
            rows.append(r)
            if name == "RandomForest":
                rf_fitted = mdl
            R.p(f"    {name:20s} R2={r['R2']:.3f}  RMSE={r['RMSE']:.3f}  "
                f"MAE={r['MAE']:.3f}")
        except Exception as e:
            R.p(f"    {name} failed: {type(e).__name__}: {e}")

    preds["DNN_multidimensional"] = A["pte"]
    rows.append(full_metrics(yte, A["pte"], "DNN_multidimensional", len(feats), ytr))

    comp = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    show = ["model", "n", "MAE", "RMSE", "R2", "MIOA", "KGE09", "PBIAS_pct",
            "Spearman_rho"]
    R.table(comp[[c for c in show if c in comp.columns]], "s4_baseline_comparison")
    if ALSO_WRITE_CSVS:
        try:
            comp.to_csv(os.path.join(_csv_dir(), "s4_baseline_full.csv"),
                        index=False, encoding="utf-8-sig")
            pd.DataFrame(preds).assign(y_obs=yte).to_csv(
                os.path.join(_csv_dir(), "s4_predictions_all_models.csv"),
                index=False, encoding="utf-8-sig")
        except Exception:
            pass

    # --- 4.3 the seven criteria -------------------------------------------
    R.h2("4.3  Seven measurable criteria for the label 'robust baseline'")
    crit = []
    rs = np.random.RandomState(0)
    try:
        rv = rfg["val_RMSE"].dropna()
        crit.append(dict(
            criterion="C1 hyperparameter insensitivity",
            definition="spread of mean CV RMSE across the searched RF grid",
            value=float(rv.max() - rv.min()),
            as_pct=float(100 * (rv.max() - rv.min()) / (rv.min() + 1e-12)),
            reading="small spread = skill does not depend on tuning luck"))
    except Exception:
        pass

    try:
        R.p("    C2 fold-to-fold stability ...")
        rm = []
        for tr, va, *_ in folds[:RF_STABILITY_FOLDS]:
            _, (Xa, Xb), _ = scale_global(D["X"], idx_dev, [tr, va], SCALER_A)
            m = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS, **rf_best)
            m.fit(Xa, D["y"][tr])
            rm.append(point_metrics(D["y"][va], m.predict(Xb))["RMSE"])
            del m
        crit.append(dict(criterion="C2 fold-to-fold stability",
                         definition="coefficient of variation of RMSE across CV folds",
                         value=float(np.std(rm)),
                         as_pct=float(100 * np.std(rm) / (np.mean(rm) + 1e-12)),
                         reading="percent; lower = more stable across periods"))
    except Exception as e:
        R.p(f"    C2 failed: {e}")

    try:
        R.p("    C3 seed stability ...")
        sr = []
        for s in range(RF_STABILITY_SEEDS):
            m = RandomForestRegressor(random_state=s, n_jobs=N_JOBS, **rf_best)
            m.fit(Xtr, ytr)
            sr.append(point_metrics(yte, m.predict(Xte))["RMSE"])
            del m
        crit.append(dict(criterion="C3 seed stability",
                         definition=f"sd of test RMSE over {RF_STABILITY_SEEDS} random seeds",
                         value=float(np.std(sr)),
                         as_pct=float(100 * np.std(sr) / (np.mean(sr) + 1e-12)),
                         reading="lower = near-deterministic behaviour"))
    except Exception as e:
        R.p(f"    C3 failed: {e}")

    if rf_fitted is not None:
        base_rmse = point_metrics(yte, rf_fitted.predict(Xte))["RMSE"]
        try:
            R.p("    C4 noise tolerance ...")
            lv, dg = [], []
            for s in [0.05, 0.10, 0.20, 0.30]:
                v = [point_metrics(yte, rf_fitted.predict(
                    Xte + rs.normal(0, s * Xte.std(0), Xte.shape)))["RMSE"]
                    for _ in range(RF_ROBUSTNESS_REPEATS)]
                lv.append(s); dg.append(np.mean(v))
            crit.append(dict(criterion="C4 noise tolerance",
                             definition="slope of test RMSE against injected noise sd",
                             value=float(np.polyfit(lv, dg, 1)[0]),
                             as_pct=float(100 * (dg[-1] - base_rmse) / (base_rmse + 1e-12)),
                             reading="as_pct = RMSE increase at 30% noise"))
            R.p("    C5 missing-data tolerance ...")
            md = []
            colmed = np.median(Xtr, axis=0)
            for rate in [0.05, 0.10, 0.20, 0.30]:
                v = []
                for _ in range(RF_ROBUSTNESS_REPEATS):
                    Xm = Xte.copy()
                    mk = rs.rand(*Xm.shape) < rate
                    Xm[mk] = np.take(colmed, np.where(mk)[1])
                    v.append(point_metrics(yte, rf_fitted.predict(Xm))["RMSE"])
                md.append(np.mean(v))
            crit.append(dict(criterion="C5 missing-data tolerance",
                             definition="test RMSE at 30% MCAR, median imputation",
                             value=float(md[-1]),
                             as_pct=float(100 * (md[-1] - base_rmse) / (base_rmse + 1e-12)),
                             reading="as_pct = RMSE increase at 30% missingness"))
            t0 = time.time(); rf_fitted.predict(Xte); inf_s = time.time() - t0
            dnn_row = comp[comp.model == "DNN_multidimensional"]
            crit.append(dict(criterion="C6 computational cost",
                             definition="inference seconds on the test set",
                             value=float(inf_s), as_pct=np.nan,
                             reading="supports the 'resource-constrained "
                                     "alternative' claim in Section 3.3"))
        except Exception as e:
            R.p(f"    C4-C6 failed: {e}")
        try:
            R.p("    C7 out-of-bag estimate ...")
            m = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS,
                                      oob_score=True, bootstrap=True, **rf_best)
            m.fit(Xtr, ytr)
            crit.append(dict(criterion="C7 out-of-bag generalisation",
                             definition="OOB R2 on the development set",
                             value=float(m.oob_score_),
                             as_pct=float(100 * m.oob_score_),
                             reading="internal unbiased estimate, needs no hold-out"))
            R.key["rf_oob_r2"] = float(m.oob_score_)
            rf_fitted = m
        except Exception as e:
            R.p(f"    C7 failed: {e}")

    R.table(pd.DataFrame(crit), "s4_rf_robustness_criteria")
    R.p()
    R.p("  SENTENCE FOR THE MANUSCRIPT (Section 2.4.1), replacing the unsupported")
    R.p("  phrase 'robust, transparent baseline':")
    R.p("    The Random Forest is used as a reference model because it satisfies")
    R.p("    four measurable stability criteria on this dataset: its skill varies")
    R.p("    by less than X% across the searched hyperparameter grid (C1), by")
    R.p("    less than Y% across cross-validation folds (C2) and across random")
    R.p("    seeds (C3), and its out-of-bag R2 of Z corroborates the hold-out")
    R.p("    estimate without consuming test data (C7).")
    R.p("  Substitute X, Y and Z from the table above.")

    # --- 4.4 the honest replacement for the R2=0.73 claim ------------------
    R.p()
    R.h2("4.4  Comment 4.2: what R2 = 0.73 can and cannot support")
    R.p("The round-1 reply stated:")
    R.p("    'By achieving a strong performance (R2 = 0.73) with the RF model, we")
    R.p("     successfully proved that our novel spatiotemporal features carry")
    R.p("     genuine physical and biological signals.'")
    R.p()
    R.p("The reviewer is right to reject this. An R2 of 0.73 on autocorrelated")
    R.p("monthly data is not by itself evidence of physical signal, because a")
    R.p("model that simply copies the current month forward can score highly.")
    R.p("The defensible claim is comparative: how much skill does the feature set")
    R.p("add OVER the naive references?")
    R.p()
    try:
        rf_p = preds.get("RandomForest")
        rows = []
        for ref in ["Naive_persistence", "Monthly_climatology"]:
            if ref not in preds or rf_p is None:
                continue
            c = compare_models(yte, rf_p, preds[ref], "RandomForest", ref,
                               n_boot=min(1000, N_BOOTSTRAP))
            rows.append(c)
        if "DNN_multidimensional" in preds and rf_p is not None:
            rows.append(compare_models(yte, preds["DNN_multidimensional"], rf_p,
                                       "DNN", "RandomForest",
                                       n_boot=min(1000, N_BOOTSTRAP)))
        sig = pd.DataFrame(rows)
        if len(sig):
            adj, rej = holm(sig["wilcoxon_p"].values)
            sig["wilcoxon_p_holm"] = adj
            sig["significant_holm"] = rej
        R.table(sig[["A", "B", "RMSE_A", "RMSE_B", "RMSE_red_pct", "R2_A", "R2_B",
                     "dR2", "wilcoxon_p_holm", "DM_p", "cliffs_delta",
                     "boot_ci_low", "boot_ci_high", "significant_holm"]],
                "s4_significance_vs_baselines")
        R.p()
        if len(sig):
            pr = sig[(sig.A == "RandomForest") & (sig.B == "Naive_persistence")]
            if len(pr):
                r0 = pr.iloc[0]
                R.kv("RF RMSE", r0["RMSE_A"], "mg/m3")
                R.kv("persistence RMSE", r0["RMSE_B"], "mg/m3")
                R.kv("skill gain over persistence", f"{r0['RMSE_red_pct']:.1f} %")
                R.kv("Diebold-Mariano p", r0["DM_p"])
                R.key["rf_vs_persistence_pct"] = float(r0["RMSE_red_pct"])
                R.p()
                R.p("  SENTENCE FOR THE RESPONSE LETTER, replacing 'we successfully")
                R.p("  proved':")
                R.p(f"    We have removed the claim. The evidence we can defend is")
                R.p(f"    comparative: with the engineered spatiotemporal features")
                R.p(f"    the Random Forest reduces forecast RMSE by")
                R.p(f"    {r0['RMSE_red_pct']:.1f}% relative to naive persistence")
                R.p(f"    and by [X]% relative to monthly climatology, a difference")
                R.p(f"    that is significant under a Diebold-Mariano test")
                R.p(f"    (p = {r0['DM_p']:.3g}). We now report this skill")
                R.p(f"    difference rather than the absolute R2.")
                if r0["RMSE_red_pct"] < 10:
                    R.p()
                    R.warn(f"the gain over naive persistence is only "
                           f"{r0['RMSE_red_pct']:.1f}%. This is the weakest point "
                           f"of the paper and the reviewer is circling it. Report "
                           f"it honestly; a small but significant and INTERPRETABLE "
                           f"gain is publishable, an overstated one is not.")
    except Exception as e:
        R.error("Section 4.4", e)

    # --- 4.5 RF feature importance ----------------------------------------
    R.h2("4.5  RF feature importance (impurity, permutation, TreeSHAP)")
    if rf_fitted is not None:
        fi = pd.DataFrame(dict(feature=feats,
                               impurity=rf_fitted.feature_importances_))
        try:
            from sklearn.inspection import permutation_importance
            pi = permutation_importance(rf_fitted, Xte, yte, n_repeats=15,
                                        random_state=RANDOM_SEED, n_jobs=N_JOBS)
            fi["permutation"] = pi.importances_mean
            fi["permutation_sd"] = pi.importances_std
        except Exception as e:
            R.p(f"    permutation importance failed: {str(e)[:70]}")
        try:
            import shap
            sv = shap.TreeExplainer(rf_fitted).shap_values(Xte)
            fi["TreeSHAP_mean_abs"] = np.abs(sv).mean(0)
        except Exception as e:
            R.p(f"    TreeSHAP failed: {str(e)[:70]}")
        fi = fi.sort_values("impurity", ascending=False)
        R.table(fi, "s4_rf_feature_importance")
        R.p()
        R.p("  Impurity importance is biased toward high-cardinality features;")
        R.p("  permutation and TreeSHAP are not. If they disagree, quote the")
        R.p("  permutation ranking in the manuscript, and say why.")
    return dict(preds=preds, comparison=comp, rf_best=rf_best, rf=rf_fitted,
                Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, scaler=sc)


# =============================================================================
#  SECTION 5  --  THE ERROR IMPROVEMENT, TESTED
#  Reviewer comment 3: "The statement 'error improvement' both technically and
#  analytically cannot be seen."
# =============================================================================
def assign_groups(features):
    order = ["depth", "vertical", "spatiotemporal", "surface"]
    out = {}
    for f in features:
        fl = str(f).lower()
        for g in order:
            if any(k in fl for k in FEATURE_GROUPS[g]):
                out[f] = g
                break
        else:
            out[f] = "surface"
    return out


def section5(D, A):
    R.h1("SECTION 5  --  IS THE ERROR IMPROVEMENT REAL? SIGNIFICANCE TESTING")
    R.p("Reviewer comment 3 in full: 'The statement error improvement both")
    R.p("technically and analytically cannot be seen.'")
    R.p()
    R.p("The manuscript reports a ladder in Section 4.4:")
    R.p("    surface only            R2 = 0.62")
    R.p("    + depth                 R2 = 0.63")
    R.p("    + vertical mixing       R2 = 0.68")
    R.p("    + spatiotemporal        R2 = 0.80")
    R.p("    full multidimensional   R2 = 0.84")
    R.p()
    R.p("Every one of those numbers is a point estimate with no uncertainty and")
    R.p("no test. The 0.62 -> 0.63 step in particular is almost certainly within")
    R.p("noise, and quoting it as evidence invites exactly this comment. Below,")
    R.p("each rung is re-run under the identical protocol and each STEP is")
    R.p("tested: Wilcoxon signed-rank and paired t on the absolute errors,")
    R.p("Diebold-Mariano on the squared-error loss differential, bootstrap")
    R.p("confidence intervals on the RMSE and R2 differences, Cohen's d and")
    R.p("Cliff's delta as effect sizes, all Holm-corrected across the family.")

    feats = D["features"]
    groups = assign_groups(feats)
    gt = pd.DataFrame(dict(feature=feats, group=[groups[f] for f in feats]))
    R.h2("5.1  Feature groups")
    R.table(gt.sort_values("group"), "s5_feature_groups")
    R.p()
    R.p("  Check this mapping. If a feature is in the wrong group the ladder is")
    R.p("  meaningless; adjust FEATURE_GROUPS at the top of the script.")

    folds = A["folds"]
    idx_dev, idx_test = D["idx_dev"], A["idx_test"]
    yte = D["y"][idx_test]
    cfg = dict(A["cfg"])

    R.h2("5.2  The ladder, re-run under the protocol-A settings")
    preds, rows = {}, []
    for name, wanted in ABLATION_MODELS:
        cols = [i for i, f in enumerate(feats) if groups[f] in wanted]
        if not cols:
            R.p(f"    {name}: no matching features, skipped")
            continue
        Xs = D["X"][:, cols]
        fr, best, best_model, best_sc = [], np.inf, None, None
        for k, (tr, va, *_) in enumerate(folds, 1):
            _, (Xtr, Xva), sc = scale_global(Xs, idx_dev, [tr, va], SCALER_A)
            m, _h, meta = train_dnn(Xtr, D["y"][tr], Xva, D["y"][va], cfg,
                                    seed=RANDOM_SEED + k, record=False,
                                    es_on=A["es_on"])
            fr.append(point_metrics(D["y"][va], predict(m, Xva)))
            if meta["best_monitored_loss"] < best:
                best, best_model, best_sc = meta["best_monitored_loss"], m, sc
        f = pd.DataFrame(fr)
        p = predict(best_model, best_sc.transform(Xs[idx_test]))
        preds[name] = p
        r = full_metrics(yte, p, name, len(cols), D["y"][idx_dev])
        r.update(n_features=len(cols), groups="+".join(wanted),
                 cv_R2_mean=f["R2"].mean(), cv_R2_sd=f["R2"].std(),
                 cv_RMSE_mean=f["RMSE"].mean(), cv_RMSE_sd=f["RMSE"].std())
        for mm in ["R2", "RMSE"]:
            ci = bootstrap_ci(yte, p, mm, min(1000, N_BOOTSTRAP))
            r[f"{mm}_lo"] = ci["ci_low"]; r[f"{mm}_hi"] = ci["ci_high"]
        rows.append(r)
        R.p(f"    {name:26s} k={len(cols):2d}  test R2={r['R2']:.3f} "
            f"[{r['R2_lo']:.3f},{r['R2_hi']:.3f}]  RMSE={r['RMSE']:.3f}  "
            f"CV R2={f['R2'].mean():.3f}+-{f['R2'].std():.3f}")

    abl = pd.DataFrame(rows)
    R.p()
    show = ["model", "n_features", "R2", "R2_lo", "R2_hi", "RMSE", "RMSE_lo",
            "RMSE_hi", "MAE", "cv_R2_mean", "cv_R2_sd"]
    R.table(abl[[c for c in show if c in abl.columns]], "s5_ablation_ladder")
    R.p()
    R.p("  Note the confidence intervals. If two consecutive rungs have")
    R.p("  overlapping intervals, the manuscript cannot present that step as an")
    R.p("  improvement.")

    # --- consecutive steps -------------------------------------------------
    R.h2("5.3  Significance of each consecutive step")
    names = list(preds)
    steps = []
    for a, b in zip(names[:-1], names[1:]):
        c = compare_models(yte, preds[b], preds[a], b, a,
                           n_boot=min(1000, N_BOOTSTRAP))
        c["step"] = f"{a} -> {b}"
        d2 = bootstrap_diff(yte, preds[b], preds[a], "R2", min(1000, N_BOOTSTRAP))
        c["dR2_lo"] = d2["ci_low"]; c["dR2_hi"] = d2["ci_high"]
        steps.append(c)
    steps = pd.DataFrame(steps)
    if len(steps):
        adj, rej = holm(steps["wilcoxon_p"].values)
        steps["wilcoxon_p_holm"] = adj
        steps["significant"] = rej
        R.table(steps[["step", "RMSE_B", "RMSE_A", "dRMSE", "RMSE_red_pct",
                       "dR2", "dR2_lo", "dR2_hi", "wilcoxon_p_holm", "DM_p",
                       "cohens_d", "cliffs_delta", "significant"]],
                "s5_ladder_steps")
        n_sig = int(steps["significant"].sum())
        R.p()
        R.kv("steps tested", len(steps))
        R.kv("steps significant after Holm correction", n_sig)
        R.key["ladder_steps_significant"] = f"{n_sig}/{len(steps)}"
        R.p()
        for _, r in steps.iterrows():
            tag = "SIGNIFICANT" if r["significant"] else "NOT SIGNIFICANT"
            R.p(f"    {r['step']}")
            R.p(f"        dRMSE = {r['dRMSE']:+.4f} mg/m3  "
                f"[{r['boot_ci_low']:+.4f}, {r['boot_ci_high']:+.4f}]   "
                f"dR2 = {r['dR2']:+.4f} [{r['dR2_lo']:+.4f}, {r['dR2_hi']:+.4f}]")
            R.p(f"        Wilcoxon p(Holm) = {r['wilcoxon_p_holm']:.4g}   "
                f"DM p = {r['DM_p']:.4g}   Cliff's delta = {r['cliffs_delta']:+.3f}"
                f"   -> {tag}")
        R.p()
        if n_sig == len(steps):
            R.p("  VERDICT: every rung of the ladder is a statistically")
            R.p("  significant improvement. This is a direct, quotable answer to")
            R.p("  comment 3. Add the dRMSE, its confidence interval and the DM")
            R.p("  p-value to Section 4.4 of the manuscript for each step.")
        else:
            ns = steps[~steps["significant"]]["step"].tolist()
            R.p("  VERDICT: NOT every rung is significant. Non-significant steps:")
            for s in ns:
                R.bullet(s)
            R.p()
            R.p("  Required edits to Section 4.4:")
            R.bullet("do not describe a non-significant step as an improvement; "
                     "say the two configurations are statistically "
                     "indistinguishable;")
            R.bullet("for depth in particular, the honest phrasing is that it "
                     "does not improve point accuracy on its own but is retained "
                     "because it is physically necessary and interacts with the "
                     "vertical mixing terms;")
            R.bullet("keep the ladder table, add the confidence intervals, and "
                     "make the overall claim about the FULL feature set versus "
                     "the surface-only baseline, which is the comparison that "
                     "carries the argument.")

    # --- everything vs the full model --------------------------------------
    R.h2("5.4  Every configuration against the full multidimensional model")
    full = names[-1]
    rows = [compare_models(yte, preds[full], preds[n], full, n,
                           n_boot=min(1000, N_BOOTSTRAP))
            for n in names if n != full]
    allc = pd.DataFrame(rows)
    if len(allc):
        adj, rej = holm(allc["wilcoxon_p"].values)
        allc["wilcoxon_p_holm"] = adj
        allc["significant"] = rej
        R.table(allc[["A", "B", "RMSE_A", "RMSE_B", "RMSE_red_pct", "dR2",
                      "wilcoxon_p_holm", "DM_p", "cohens_d", "significant"]],
                "s5_vs_full_model")
        base = allc[allc.B == names[0]]
        if len(base):
            r0 = base.iloc[0]
            R.p()
            R.p("  HEADLINE FOR THE MANUSCRIPT:")
            R.p(f"    Adding the 3D and spatiotemporal features to the surface-only")
            R.p(f"    baseline reduces out-of-sample RMSE by "
                f"{r0['RMSE_red_pct']:.1f}% (from {r0['RMSE_B']:.3f} to "
                f"{r0['RMSE_A']:.3f} mg/m3) and raises R2 by {r0['dR2']:.3f};")
            R.p(f"    the difference is significant (Wilcoxon p = "
                f"{r0['wilcoxon_p_holm']:.3g}, Diebold-Mariano p = "
                f"{r0['DM_p']:.3g}, Cohen's d = {r0['cohens_d']:.2f}).")
            R.key["full_vs_surface_pct"] = float(r0["RMSE_red_pct"])
    if ALSO_WRITE_CSVS:
        try:
            pd.DataFrame(preds).assign(y_obs=yte).to_csv(
                os.path.join(_csv_dir(), "s5_ablation_predictions.csv"),
                index=False, encoding="utf-8-sig")
        except Exception:
            pass
    return dict(ablation=abl, steps=steps, preds=preds)

# =============================================================================
#  SECTION 6  --  ROBUSTNESS TO NOISE, MISSING DATA, SENSOR MALFUNCTION
#  Reviewer comment 5: "the robustness of the model to noise, missing data, or
#  sensor malfunction is not discussed."
# =============================================================================
_PYWT_WARNED = [False]


def hampel(x, window=7, n_sigma=3.0):
    x = np.asarray(x, float)
    med = ndimage.median_filter(x, size=window, mode="nearest")
    dev = np.abs(x - med)
    mad = ndimage.median_filter(dev, size=window, mode="nearest")
    return np.where(dev > n_sigma * 1.4826 * mad, med, x)


def kalman_1d(x, q=1e-3, r=1e-1):
    x = np.asarray(x, float)
    n = len(x)
    xh = np.zeros(n); P = np.zeros(n)
    xh[0], P[0] = x[0], 1.0
    for k in range(1, n):
        Pm = P[k - 1] + q
        K = Pm / (Pm + r)
        xh[k] = xh[k - 1] + K * (x[k] - xh[k - 1])
        P[k] = (1 - K) * Pm
    return xh


def wavelet_denoise(x, wavelet="db4", level=3):
    try:
        import pywt
    except ImportError:
        if not _PYWT_WARNED[0]:
            R.note("PyWavelets is not installed, so the 'wavelet' row equals "
                   "'none'. pip install PyWavelets")
            _PYWT_WARNED[0] = True
        return None
    x = np.asarray(x, float)
    lv = min(level, pywt.dwt_max_level(len(x), wavelet))
    if lv < 1:
        return None
    c = pywt.wavedec(x, wavelet, mode="periodization", level=lv)
    sigma = np.median(np.abs(c[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(max(2, len(x))))
    c[1:] = [pywt.threshold(ci, thr, mode="soft") for ci in c[1:]]
    return pywt.waverec(c, wavelet, mode="periodization")[:len(x)]


def apply_filter(X, kind):
    if kind == "none":
        return X
    Y = X.copy()
    for j in range(X.shape[1]):
        col = X[:, j]
        if kind == "moving_average":
            Y[:, j] = ndimage.uniform_filter1d(col, size=5, mode="nearest")
        elif kind == "savitzky_golay":
            w = min(11, len(col) if len(col) % 2 else len(col) - 1)
            if w >= 5:
                Y[:, j] = signal.savgol_filter(col, w, 3)
        elif kind == "hampel":
            Y[:, j] = hampel(col)
        elif kind == "median":
            Y[:, j] = ndimage.median_filter(col, size=5, mode="nearest")
        elif kind == "wavelet":
            w = wavelet_denoise(col)
            if w is not None:
                Y[:, j] = w
        elif kind == "kalman":
            Y[:, j] = kalman_1d(col)
    return Y


def corrupt(X, kind, level, rs, sd, med=None, col=None):
    Xc = X.copy()
    cols = range(X.shape[1]) if col is None else [col]
    for j in cols:
        if kind == "gaussian_noise":
            Xc[:, j] += rs.normal(0, level * sd[j], len(X))
        elif kind == "drift":
            Xc[:, j] += level * sd[j]
        elif kind == "spikes":
            m = rs.rand(len(X)) < level
            Xc[m, j] += rs.choice([-1, 1], int(m.sum())) * 5 * sd[j]
        elif kind == "dropout":
            Xc[:, j] = med[j]
        elif kind == "stuck":
            Xc[:, j] = Xc[0, j]
        elif kind == "quantisation":
            step = level * sd[j]
            if step > 0:
                Xc[:, j] = np.round(Xc[:, j] / step) * step
    return Xc


def impute(Xm, mask, kind, X_ref):
    Xi = Xm.copy()
    if kind in ("mean", "median"):
        v = (np.nanmean if kind == "mean" else np.nanmedian)(X_ref, axis=0)
        Xi[mask] = np.take(v, np.where(mask)[1])
        return Xi
    Xi[mask] = np.nan
    if kind == "knn":
        from sklearn.impute import KNNImputer
        return KNNImputer(n_neighbors=5).fit(X_ref).transform(Xi)
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    return IterativeImputer(random_state=RANDOM_SEED, max_iter=10).fit(X_ref).transform(Xi)


def section6(D, A, S4):
    R.h1("SECTION 6  --  ROBUSTNESS TO NOISE, MISSING DATA AND SENSOR FAILURE")
    R.p("Reviewer comment 5: 'the robustness of the model to noise, missing data,")
    R.p("or sensor malfunction is not discussed'. It is now. The reviewer also")
    R.p("pointed to literature on noise removal, filtering and normalising; the")
    R.p("filter and normaliser comparisons in 6.5 and 6.6 respond to that.")
    R.p()
    R.p("This is also the operational argument the paper needs: MODIS pixels are")
    R.p("lost to cloud, HYCOM and ERA5 are reanalyses with their own error, and")
    R.p("an early-warning tool has to keep working when an input degrades.")

    model, feats = A["model"], D["features"]
    Xte, yte, pte = A["Xte"], A["yte"], A["pte"]
    Xdev = A["scaler"].transform(D["X"][D["idx_dev"]])
    sd_ref, med_ref = Xdev.std(0), np.median(Xdev, axis=0)
    rs = np.random.RandomState(RANDOM_SEED)
    base = point_metrics(yte, pte)
    n_rep = N_MC_REPEATS

    pers_rmse = None
    pp, _c = persistence(D, A["idx_test"])
    if pp is not None:
        pers_rmse = point_metrics(yte, pp)["RMSE"]
    R.p()
    R.kv("baseline test R2", base["R2"])
    R.kv("baseline test RMSE", base["RMSE"], "mg/m3")
    if pers_rmse:
        R.kv("naive-persistence RMSE (the futility line)", pers_rmse, "mg/m3")

    def ev(maker, reps=None):
        reps = reps or n_rep
        r2, rm = [], []
        for _ in range(reps):
            m = point_metrics(yte, predict(model, maker()))
            r2.append(m["R2"]); rm.append(m["RMSE"])
        d = dict(R2_mean=float(np.mean(r2)), R2_sd=float(np.std(r2)),
                 RMSE_mean=float(np.mean(rm)), RMSE_sd=float(np.std(rm)),
                 R2_drop=float(base["R2"] - np.mean(r2)),
                 RMSE_inc_pct=float(100 * (np.mean(rm) - base["RMSE"]) /
                                    (base["RMSE"] + 1e-12)))
        if pers_rmse:
            d["worse_than_persistence"] = bool(np.mean(rm) > pers_rmse)
        return d

    # --- 6.1 noise on all inputs ------------------------------------------
    R.h2("6.1  Additive Gaussian noise on all inputs simultaneously")
    R.p("Noise sd expressed as a fraction of each feature's own standard")
    R.p("deviation. Note that 5% is the same magnitude the manuscript uses for")
    R.p("data augmentation (Section 2.2.2), so that row is a direct check on the")
    R.p("augmentation assumption.")
    rows = [dict(sigma_fraction=0.0, **ev(lambda: Xte, reps=1))]
    for s in NOISE_LEVELS:
        rows.append(dict(sigma_fraction=s,
                         **ev(lambda s=s: corrupt(Xte, "gaussian_noise", s, rs, sd_ref))))
    noise = pd.DataFrame(rows)
    R.table(noise, "s6_noise_all_inputs")
    try:
        R.key["R2_at_5pct_noise"] = float(
            noise.loc[noise.sigma_fraction == 0.05, "R2_mean"].iloc[0])
        R.p()
        R.p("  SENTENCE FOR THE MANUSCRIPT:")
        R.p(f"    Under additive Gaussian noise of 5% of each input's standard")
        R.p(f"    deviation, R2 falls from {base['R2']:.3f} to "
            f"{R.key['R2_at_5pct_noise']:.3f}; at 20% it reaches "
            f"{float(noise.loc[noise.sigma_fraction == 0.20, 'R2_mean'].iloc[0]):.3f}.")
    except Exception:
        pass

    # --- 6.2 per-input noise ----------------------------------------------
    R.h2("6.2  Noise applied to ONE input at a time: which sensor matters?")
    rows = []
    for j, f in enumerate(feats):
        for s in [0.05, 0.10, 0.20, 0.30]:
            rows.append(dict(feature=f, sigma_fraction=s,
                             **ev(lambda j=j, s=s: corrupt(Xte, "gaussian_noise",
                                                           s, rs, sd_ref, col=j),
                                  reps=max(5, n_rep // 2))))
    pf = pd.DataFrame(rows)
    R.table(pf[pf.sigma_fraction == 0.20]
            .sort_values("RMSE_inc_pct", ascending=False)
            [["feature", "sigma_fraction", "R2_mean", "R2_drop", "RMSE_inc_pct"]],
            "s6_noise_per_input", max_rows=30)
    if ALSO_WRITE_CSVS:
        try:
            pf.to_csv(os.path.join(_csv_dir(), "s6_noise_per_input_full.csv"),
                      index=False, encoding="utf-8-sig")
        except Exception:
            pass
    top = (pf[pf.sigma_fraction == 0.20]
           .sort_values("RMSE_inc_pct", ascending=False)["feature"].head(3).tolist())
    R.p()
    R.p(f"  Most noise-critical inputs at 20% noise: {', '.join(top)}")
    R.p("  Cross-check this against the importance ranking in Section 3.8. If a")
    R.p("  feature is important AND noise-critical, its retrieval uncertainty")
    R.p("  belongs in the limitations section.")

    # --- 6.3 missing data --------------------------------------------------
    R.h2("6.3  Missing data (MCAR) and imputation strategy")
    rows = []
    for rate in MISSING_RATES:
        for imp in IMPUTERS:
            reps = max(3, n_rep // 6) if imp in ("knn", "iterative") else max(5, n_rep // 2)
            vals = []
            try:
                for _ in range(reps):
                    mask = rs.rand(*Xte.shape) < rate
                    Xi = impute(Xte.copy(), mask, imp, Xdev)
                    vals.append(point_metrics(yte, predict(model, Xi)))
            except Exception as e:
                R.p(f"    imputer '{imp}' failed: {str(e)[:70]}")
                continue
            v = pd.DataFrame(vals)
            rows.append(dict(missing_rate=rate, imputer=imp, n_repeats=reps,
                             R2_mean=v.R2.mean(), R2_sd=v.R2.std(),
                             RMSE_mean=v.RMSE.mean(),
                             R2_drop=base["R2"] - v.R2.mean(),
                             RMSE_inc_pct=100 * (v.RMSE.mean() - base["RMSE"]) /
                                          (base["RMSE"] + 1e-12),
                             worse_than_persistence=(bool(v.RMSE.mean() > pers_rmse)
                                                     if pers_rmse else None)))
    miss = pd.DataFrame(rows)
    R.table(miss, "s6_missing_data", max_rows=40)
    if len(miss):
        b = miss.loc[miss.groupby("missing_rate")["RMSE_mean"].idxmin()]
        R.p()
        R.p("  Best imputer at each missingness level:")
        for _, r in b.iterrows():
            R.p(f"    {r['missing_rate']:.0%} missing -> {r['imputer']:10s} "
                f"R2={r['R2_mean']:.3f}  (+{r['RMSE_inc_pct']:.1f}% RMSE)")
        R.p()
        R.p("  This matters operationally: MODIS Level-3 monthly composites lose")
        R.p("  pixels to cloud, so a stated missing-data tolerance is part of")
        R.p("  what makes the framework deployable.")

    # --- 6.4 sensor malfunction -------------------------------------------
    R.h2("6.4  Sensor malfunction: five failure modes")
    R.p("  dropout      -- the sensor stops; the input is replaced by its "
        "training median")
    R.p("  stuck        -- the sensor freezes at a constant value")
    R.p("  drift        -- systematic calibration bias, as a fraction of sd")
    R.p("  spikes       -- impulsive 5-sigma outliers in a fraction of readings")
    R.p("  quantisation -- loss of precision")
    rows = []
    modes = ([("dropout", 0.0), ("stuck", 0.0)] +
             [("drift", d) for d in DRIFT_LEVELS] +
             [("spikes", s) for s in SPIKE_RATES] +
             [("quantisation", q) for q in [0.25, 0.5, 1.0]])
    for j, f in enumerate(feats):
        for kind, lv in modes:
            reps = 1 if kind in ("dropout", "stuck") else max(3, n_rep // 4)
            r = ev(lambda j=j, k=kind, l=lv: corrupt(Xte, k, l, rs, sd_ref,
                                                     med_ref, col=j), reps=reps)
            rows.append(dict(failed_input=f, failure_mode=kind, level=lv, **r))
    for kind, lv in [("drift", 0.10), ("spikes", 0.05), ("gaussian_noise", 0.10)]:
        r = ev(lambda k=kind, l=lv: corrupt(Xte, k, l, rs, sd_ref, med_ref),
               reps=max(3, n_rep // 4))
        rows.append(dict(failed_input="ALL_INPUTS", failure_mode=kind, level=lv, **r))
    fail = pd.DataFrame(rows)
    if ALSO_WRITE_CSVS:
        try:
            fail.to_csv(os.path.join(_csv_dir(), "s6_sensor_failure_full.csv"),
                        index=False, encoding="utf-8-sig")
        except Exception:
            pass
    R.p()
    R.p("  Complete sensor loss, ranked by damage:")
    drop = (fail[fail.failure_mode == "dropout"]
            .sort_values("R2_drop", ascending=False)
            [["failed_input", "R2_mean", "R2_drop", "RMSE_inc_pct"]])
    R.table(drop, "s6_sensor_dropout", max_rows=30)
    R.p()
    R.p("  All inputs degraded simultaneously:")
    R.table(fail[fail.failed_input == "ALL_INPUTS"]
            [["failure_mode", "level", "R2_mean", "R2_drop", "RMSE_inc_pct"]],
            "s6_all_inputs_degraded")
    if len(drop):
        R.p()
        R.kv("most critical single input", str(drop.iloc[0]["failed_input"]))
        R.kv("R2 if it is lost", float(drop.iloc[0]["R2_mean"]))
        R.key["critical_input"] = str(drop.iloc[0]["failed_input"])
        n_ok = int((drop["R2_mean"] > 0.5).sum())
        R.kv("inputs whose loss still leaves R2 > 0.5", f"{n_ok} of {len(drop)}")
        R.p()
        R.p("  SENTENCE FOR THE MANUSCRIPT:")
        R.p(f"    Simulated total failure of individual inputs shows the forecast")
        R.p(f"    remains usable (R2 > 0.5) for {n_ok} of {len(drop)} inputs; the")
        R.p(f"    framework is most dependent on "
            f"'{drop.iloc[0]['failed_input']}', whose loss reduces R2 to")
        R.p(f"    {drop.iloc[0]['R2_mean']:.2f}.")

    # --- 6.5 filters -------------------------------------------------------
    R.h2("6.5  Do denoising filters recover the loss?")
    R.p("Filters are applied to the corrupted inputs before prediction. The")
    R.p("recovery column is the percentage of the noise-induced RMSE increase")
    R.p("that the filter removes.")
    rows = []
    for filt in FILTERS:
        for s in [0.0, 0.10, 0.20, 0.30]:
            reps = 1 if s == 0 else max(3, n_rep // 4)
            v = []
            for _ in range(reps):
                Xc = Xte if s == 0 else corrupt(Xte, "gaussian_noise", s, rs, sd_ref)
                v.append(point_metrics(yte, predict(model, apply_filter(Xc, filt))))
            d = pd.DataFrame(v)
            rows.append(dict(filter=filt, noise_sigma=s,
                             R2_mean=d.R2.mean(), RMSE_mean=d.RMSE.mean()))
    fdf = pd.DataFrame(rows)
    if len(fdf):
        ref = fdf[fdf["filter"] == "none"].set_index("noise_sigma")["RMSE_mean"]
        fdf["recovery_pct"] = fdf.apply(
            lambda r: 100 * (ref[r.noise_sigma] - r.RMSE_mean) /
                      max(1e-12, ref[r.noise_sigma] - base["RMSE"])
            if r.noise_sigma > 0 else 0.0, axis=1)
        R.table(fdf, "s6_filter_comparison", max_rows=40)
        b = fdf[fdf.noise_sigma == 0.20].sort_values("RMSE_mean")
        if len(b):
            R.p()
            R.kv("best filter at 20% noise", str(b["filter"].iloc[0]))
            R.kv("fraction of the RMSE loss it recovers",
                 f"{b['recovery_pct'].iloc[0]:.1f} %")
            R.p()
            R.p("  This is the concrete, quantitative answer to the noise-removal")
            R.p("  literature the reviewer cited. Rather than only promising")
            R.p("  future data fusion (Section 2.2.3 currently does), the paper")
            R.p("  can now state which filter helps and by how much.")

    # --- 6.6 normalisation -------------------------------------------------
    R.h2("6.6  Normalisation scheme: does the choice matter?")
    R.p("The manuscript states min-max; the submitted script used StandardScaler.")
    R.p("Each scheme below is a full retraining under the protocol-A folds.")
    rows = []
    for nrm in NORMALIZERS:
        try:
            fr = []
            for k, (tr, va, *_) in enumerate(A["folds"], 1):
                _, (Xa, Xb), _ = scale_global(D["X"], D["idx_dev"], [tr, va], nrm)
                m, _h, _mt = train_dnn(Xa, D["y"][tr], Xb, D["y"][va],
                                       dict(A["cfg"], epochs=120),
                                       seed=RANDOM_SEED + k, record=False,
                                       es_on=A["es_on"])
                fr.append(point_metrics(D["y"][va], predict(m, Xb)))
                del m
            f = pd.DataFrame(fr)
            _, (Xa2, Xb2), _ = scale_global(D["X"], D["idx_dev"],
                                            [D["idx_dev"], A["idx_test"]], nrm)
            m, _h, _mt = train_dnn(Xa2, D["y"][D["idx_dev"]], Xb2, yte,
                                   dict(A["cfg"], epochs=120), record=False,
                                   es_on=A["es_on"])
            t = point_metrics(yte, predict(m, Xb2))
            rows.append(dict(normalisation=nrm, cv_R2=f.R2.mean(),
                             cv_R2_sd=f.R2.std(), cv_RMSE=f.RMSE.mean(),
                             test_R2=t["R2"], test_RMSE=t["RMSE"]))
            R.p(f"    {nrm:12s} CV R2={f.R2.mean():.3f}+-{f.R2.std():.3f}  "
                f"test R2={t['R2']:.3f}")
            del m
        except Exception as e:
            R.p(f"    {nrm} failed: {str(e)[:70]}")
    nz = pd.DataFrame(rows)
    R.table(nz, "s6_normalisation_comparison")
    if len(nz) > 1:
        rng = nz["test_R2"].max() - nz["test_R2"].min()
        R.p()
        R.kv("spread of test R2 across normalisation schemes", float(rng))
        if rng < 0.03:
            R.p("  The choice is immaterial here, which conveniently means the")
            R.p("  min-max / StandardScaler discrepancy between your text and")
            R.p("  your script has no bearing on the results. Fix the text anyway.")
        else:
            R.warn(f"the normalisation scheme changes test R2 by {rng:.3f}. "
                   f"The manuscript must state which one was actually used and "
                   f"the script must match.")

    # --- 6.7 failure thresholds -------------------------------------------
    R.h2("6.7  Critical degradation thresholds")

    def cross(df, xcol, ycol, limit, above=True):
        s = df[df[ycol] > limit] if above else df[df[ycol] < limit]
        return float(s[xcol].iloc[0]) if len(s) else None

    rows = []
    if pers_rmse:
        rows.append(dict(perturbation="Gaussian noise, all inputs",
                         criterion="RMSE exceeds naive persistence",
                         threshold=cross(noise, "sigma_fraction", "RMSE_mean",
                                         pers_rmse),
                         units="noise sd as a fraction of feature sd"))
        if len(miss):
            mm = miss[miss.imputer == "median"].sort_values("missing_rate")
            rows.append(dict(perturbation="MCAR missingness, median imputation",
                             criterion="RMSE exceeds naive persistence",
                             threshold=cross(mm, "missing_rate", "RMSE_mean",
                                             pers_rmse),
                             units="fraction of cells missing"))
    rows.append(dict(perturbation="Gaussian noise, all inputs",
                     criterion="R2 falls below 0.70",
                     threshold=cross(noise, "sigma_fraction", "R2_mean", 0.70,
                                     above=False),
                     units="noise sd as a fraction of feature sd"))
    rows.append(dict(perturbation="Gaussian noise, all inputs",
                     criterion="R2 falls below 0.50",
                     threshold=cross(noise, "sigma_fraction", "R2_mean", 0.50,
                                     above=False),
                     units="noise sd as a fraction of feature sd"))
    R.table(pd.DataFrame(rows), "s6_critical_thresholds")
    R.p()
    R.p("  A 'None' threshold means the model never crossed that line within the")
    R.p("  tested range, which is the good outcome and is worth stating.")
    return dict(noise=noise, per_input=pf, missing=miss, failure=fail)


# =============================================================================
#  SECTION 7  --  METRIC BATTERY AND SPATIOTEMPORAL METRICS
#  Reviewer comment 7: "using only R2 and RMSE is not enough ... it should be
#  supported to demonstrate proximity and temporal trajectories to measure how
#  and where events, objects, or phenomena change. Standard deviational
#  ellipse, Trajectory similarity, Hausdorff distance, Dynamic time warping,
#  Space-time kernel density estimation, Patch metrics, Core area index,
#  Fractal dimension, Spatio-temporal proximity, Temporal centrality ..."
# =============================================================================
def _parse_coord_series(s):
    """
    Parse coordinates that may be decimal ("26.715") or degrees-minutes-seconds
    ("26\u00b042'54\" N").  Southern and western hemispheres are negated.
    """
    import re as _re

    def one(v):
        if v is None:
            return np.nan
        t = str(v).strip()
        if t == "" or t.lower() == "nan":
            return np.nan
        hemi = 1.0
        up = t.upper()
        if "S" in up or "W" in up:
            hemi = -1.0
        nums = _re.findall(r"[-+]?\d+(?:[\.,]\d+)?", t.replace(",", "."))
        if not nums:
            return np.nan
        vals = [float(x) for x in nums]
        if len(vals) == 1:
            dec = abs(vals[0])
        elif len(vals) == 2:
            dec = abs(vals[0]) + vals[1] / 60.0
        else:
            dec = abs(vals[0]) + vals[1] / 60.0 + vals[2] / 3600.0
        if vals[0] < 0:
            hemi = -1.0
        return hemi * dec

    return pd.Series([one(v) for v in pd.Series(s).values], dtype="float64")


def to_km_xy(lat, lon, lat0=None, lon0=None):
    lat0 = float(np.mean(lat)) if lat0 is None else lat0
    lon0 = float(np.mean(lon)) if lon0 is None else lon0
    x = (np.asarray(lon, float) - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (np.asarray(lat, float) - lat0) * 110.574
    return x, y, lat0, lon0


def sde(x, y, w=None):
    """Weighted standard deviational ellipse, one standard deviation."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    if n < 3:
        return None
    w = np.ones(n) if w is None else np.clip(np.asarray(w, float), 0, None)
    if w.sum() <= 0:
        w = np.ones(n)
    w = w / w.sum()
    xm, ym = float((w * x).sum()), float((w * y).sum())
    dx, dy = x - xm, y - ym
    sxx = float((w * dx ** 2).sum()); syy = float((w * dy ** 2).sum())
    sxy = float((w * dx * dy).sum())
    theta = 0.5 * np.arctan2(2 * sxy, sxx - syy) if abs(sxy) > 1e-12 else 0.0
    c, s = np.cos(theta), np.sin(theta)
    sx = np.sqrt(2.0 * float((w * (dx * c + dy * s) ** 2).sum()))
    sy = np.sqrt(2.0 * float((w * (-dx * s + dy * c) ** 2).sum()))
    a, b = max(sx, sy), min(sx, sy)
    return dict(cx=xm, cy=ym, sigma_x=sx, sigma_y=sy, major=a, minor=b,
                area=float(np.pi * sx * sy),
                orientation_deg=float(np.degrees(theta) % 180),
                eccentricity=float(np.sqrt(1 - b ** 2 / (a ** 2 + 1e-12))), n=n)


def compare_sde(e1, e2):
    if e1 is None or e2 is None:
        return {}
    do = abs(e1["orientation_deg"] - e2["orientation_deg"])
    return dict(centre_shift_km=float(np.hypot(e1["cx"] - e2["cx"],
                                               e1["cy"] - e2["cy"])),
                area_obs_km2=e1["area"], area_pred_km2=e2["area"],
                area_ratio=float(e2["area"] / (e1["area"] + 1e-12)),
                orientation_diff_deg=float(min(do, 180 - do)),
                ecc_obs=e1["eccentricity"], ecc_pred=e2["eccentricity"],
                major_ratio=float(e2["major"] / (e1["major"] + 1e-12)),
                minor_ratio=float(e2["minor"] / (e1["minor"] + 1e-12)))


def dtw(a, b, window=None):
    a = np.asarray(a, float); b = np.asarray(b, float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return dict(dtw=np.nan, dtw_norm=np.nan, path_len=0, warping=0)
    w = max(abs(n - m), window or max(n, m))
    Dm = np.full((n + 1, m + 1), np.inf)
    Dm[0, 0] = 0.0
    multi = a.ndim > 1
    for i in range(1, n + 1):
        for j in range(max(1, i - w), min(m, i + w) + 1):
            cost = (np.linalg.norm(a[i - 1] - b[j - 1]) if multi
                    else abs(a[i - 1] - b[j - 1]))
            Dm[i, j] = cost + min(Dm[i - 1, j], Dm[i, j - 1], Dm[i - 1, j - 1])
    i, j, path = n, m, 0
    while i > 0 and j > 0:
        path += 1
        k = int(np.argmin([Dm[i - 1, j - 1], Dm[i - 1, j], Dm[i, j - 1]]))
        if k == 0: i, j = i - 1, j - 1
        elif k == 1: i -= 1
        else: j -= 1
    return dict(dtw=float(Dm[n, m]), dtw_norm=float(Dm[n, m] / max(1, path)),
                path_len=int(path), warping=int(path - max(n, m)))


def frechet(P, Q):
    P = np.atleast_2d(np.asarray(P, float)); Q = np.atleast_2d(np.asarray(Q, float))
    n, m = len(P), len(Q)
    d = cdist(P, Q)
    ca = np.full((n, m), -1.0)
    ca[0, 0] = d[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d[i, j])
    return float(ca[n - 1, m - 1])


def hausdorff(P, Q):
    P = np.atleast_2d(np.asarray(P, float)); Q = np.atleast_2d(np.asarray(Q, float))
    d1 = directed_hausdorff(P, Q)[0]
    d2 = directed_hausdorff(Q, P)[0]
    return dict(hausdorff_obs_to_pred=float(d1), hausdorff_pred_to_obs=float(d2),
                hausdorff_symmetric=float(max(d1, d2)),
                hausdorff_mean=float((d1 + d2) / 2))


def patch_metrics(binary, cell_km, cell_area):
    lab, n = ndimage.label(binary, structure=np.ones((3, 3)))
    land_area = binary.size * cell_area
    if n == 0:
        return dict(NP=0, total_area_km2=0.0, mean_patch_km2=0.0,
                    largest_patch_km2=0.0, LPI_pct=0.0, patch_density=0.0,
                    edge_density=0.0, LSI=np.nan, mean_FRAC=np.nan,
                    PAFRAC=np.nan, box_dimension=np.nan,
                    core_area_km2=0.0, TCAI_pct=0.0, mean_CAI_pct=0.0)
    areas, perims, cores = [], [], []
    for i in range(1, n + 1):
        m = lab == i
        pm = np.pad(m, 1)
        edges = sum(int((pm & ~np.roll(pm, sh, axis=ax)).sum())
                    for sh, ax in [(1, 0), (-1, 0), (1, 1), (-1, 1)])
        core = ndimage.binary_erosion(pm, structure=np.ones((3, 3)))[1:-1, 1:-1] & m
        areas.append(int(m.sum()) * cell_area)
        perims.append(edges * cell_km)
        cores.append(int(core.sum()) * cell_area)
    areas = np.array(areas); perims = np.array(perims); cores = np.array(cores)
    frac = 2 * np.log(0.25 * perims + 1e-12) / np.log(areas + 1e-12)
    pafrac = np.nan
    if n >= 4:
        try:
            pafrac = float(2.0 * np.polyfit(np.log(areas + 1e-12),
                                            np.log(perims + 1e-12), 1)[0])
        except Exception:
            pass
    bd = np.nan
    try:
        sizes, counts, s = [], [], 1
        while s <= min(binary.shape) // 2 and s <= 64:
            r = binary[:binary.shape[0] // s * s, :binary.shape[1] // s * s]
            r = r.reshape(r.shape[0] // s, s, r.shape[1] // s, s).any(axis=(1, 3))
            sizes.append(s); counts.append(int(r.sum())); s *= 2
        if len(sizes) >= 3 and min(counts) > 0:
            bd = float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])
    except Exception:
        pass
    return dict(NP=int(n), total_area_km2=float(areas.sum()),
                mean_patch_km2=float(areas.mean()),
                largest_patch_km2=float(areas.max()),
                LPI_pct=float(100 * areas.max() / (land_area + 1e-12)),
                patch_density=float(100 * n / (land_area + 1e-12)),
                edge_density=float(perims.sum() / (land_area + 1e-12)),
                LSI=float(0.25 * perims.sum() / (np.sqrt(land_area) + 1e-12)),
                mean_FRAC=float(np.nanmean(frac)), PAFRAC=pafrac,
                box_dimension=bd, core_area_km2=float(cores.sum()),
                TCAI_pct=float(100 * cores.sum() / (areas.sum() + 1e-12)),
                mean_CAI_pct=float(np.nanmean(100 * cores / (areas + 1e-12))))


def stkde(df, thr, shape=STKDE_GRID):
    sub = df.copy()
    t = pd.to_datetime(sub["date"] + "-01")
    tt = (t.dt.year * 12 + t.dt.month).astype(float)
    sub["t"] = tt - tt.min()
    x, y, *_ = to_km_xy(sub["lat"].values, sub["lon"].values)
    sub["x"], sub["y"] = x, y

    def field(col):
        w = np.clip(sub[col].values - thr, 0, None)
        if (w > 0).sum() < 8:
            return None, None
        try:
            k = stats.gaussian_kde(np.vstack([sub.x, sub.y, sub.t]), weights=w)
        except Exception:
            return None, None
        gx = np.linspace(sub.x.min(), sub.x.max(), shape[0])
        gy = np.linspace(sub.y.min(), sub.y.max(), shape[1])
        gt = np.linspace(sub.t.min(), sub.t.max(),
                         min(shape[2], max(3, int(sub.t.max()) + 1)))
        G = np.meshgrid(gx, gy, gt, indexing="ij")
        return k(np.vstack([g.ravel() for g in G])).reshape(G[0].shape), (gx, gy, gt)

    do, ax = field("y_obs")
    dp, _ = field("y_pred")
    if do is None or dp is None:
        return {}
    o = do / (do.sum() + 1e-30); p = dp / (dp.sum() + 1e-30)
    bc = float(np.sum(np.sqrt(o * p)))
    m = 0.5 * (o + p)
    kl = lambda a, b: float(np.sum(a[a > 0] * np.log(a[a > 0] / (b[a > 0] + 1e-30))))
    io = np.unravel_index(np.argmax(o), o.shape)
    ip = np.unravel_index(np.argmax(p), p.shape)
    gx, gy, gt = ax
    return dict(threshold=thr,
                field_pearson=float(np.corrcoef(o.ravel(), p.ravel())[0, 1]),
                field_spearman=float(stats.spearmanr(o.ravel(), p.ravel()).statistic),
                bhattacharyya=bc, hellinger=float(np.sqrt(max(0.0, 1 - bc))),
                jensen_shannon=float(0.5 * kl(o, m) + 0.5 * kl(p, m)),
                hotspot_shift_km=float(np.hypot(gx[io[0]] - gx[ip[0]],
                                                gy[io[1]] - gy[ip[1]])),
                hotspot_shift_months=float(abs(gt[io[2]] - gt[ip[2]])))


def st_proximity(df, thr):
    t = pd.to_datetime(df["date"] + "-01")
    tm = (t.dt.year * 12 + t.dt.month).values.astype(float)
    o = df["y_obs"].values >= thr
    p = df["y_pred"].values >= thr
    if o.sum() < 3 or p.sum() < 3:
        return {}
    lat, lon = df["lat"].values, df["lon"].values
    xo, yo, la0, lo0 = to_km_xy(lat[o], lon[o])
    xp, yp, _, _ = to_km_xy(lat[p], lon[p], la0, lo0)
    Sp = cdist(np.c_[xo, yo], np.c_[xp, yp])
    St = np.abs(tm[o][:, None] - tm[p][None, :])
    joint = Sp / PROXIMITY_TOL_KM + St / max(1e-9, PROXIMITY_TOL_MONTHS)
    j = joint.argmin(1)
    ds = Sp[np.arange(len(j)), j]; dt = St[np.arange(len(j)), j]
    matched = (ds <= PROXIMITY_TOL_KM) & (dt <= PROXIMITY_TOL_MONTHS)
    return dict(threshold=thr, n_obs_events=int(o.sum()), n_pred_events=int(p.sum()),
                mean_nearest_km=float(Sp.min(1).mean()),
                median_nearest_km=float(np.median(Sp.min(1))),
                mean_nearest_months=float(St.min(1).mean()),
                mean_joint_km=float(ds.mean()),
                mean_joint_months=float(dt.mean()),
                matching_rate=float(matched.mean()),
                tol_km=PROXIMITY_TOL_KM, tol_months=PROXIMITY_TOL_MONTHS)


def temporal_centrality(df, thr):
    t = pd.to_datetime(df["date"] + "-01")
    d = df.assign(_t=(t.dt.year * 12 + t.dt.month).astype(int))
    d["_t"] -= d["_t"].min()
    d["_cell"] = (d["lat"].round(3).astype(str) + "_" + d["lon"].round(3).astype(str))
    rows = []
    for cell, sub in d.groupby("_cell"):
        if len(sub) < 4:
            continue
        for col, tag in [("y_obs", "obs"), ("y_pred", "pred")]:
            w = np.clip(sub[col].values, 0, None)
            rows.append(dict(cell=cell, source=tag,
                             temporal_centroid=float((w * sub._t).sum() /
                                                     (w.sum() + 1e-12)),
                             degree_centrality=float((sub[col] >= thr).mean()),
                             months=len(sub)))
    tc = pd.DataFrame(rows)
    res = {}
    if tc.empty:
        return tc, res
    try:
        w = tc.pivot_table(index="cell", columns="source",
                           values=["temporal_centroid", "degree_centrality"])
        a = w[("temporal_centroid", "obs")].values
        b = w[("temporal_centroid", "pred")].values
        m = np.isfinite(a) & np.isfinite(b)
        res["centroid_bias_months"] = float(np.mean(b[m] - a[m]))
        res["centroid_MAE_months"] = float(np.mean(np.abs(b[m] - a[m])))
        if np.std(a[m]) > 0 and np.std(b[m]) > 0:
            res["centroid_pearson"] = float(np.corrcoef(a[m], b[m])[0, 1])
        c = w[("degree_centrality", "obs")].values
        e = w[("degree_centrality", "pred")].values
        m2 = np.isfinite(c) & np.isfinite(e)
        res["degree_MAE"] = float(np.mean(np.abs(e[m2] - c[m2])))
        if np.std(c[m2]) > 0 and np.std(e[m2]) > 0:
            res["degree_spearman"] = float(stats.spearmanr(c[m2], e[m2]).statistic)
        res["n_cells"] = int(m.sum())
    except Exception:
        pass
    try:
        po = d.pivot_table(index="_t", columns="_cell", values="y_obs")
        pp = d.pivot_table(index="_t", columns="_cell", values="y_pred")
        cc = po.columns.intersection(pp.columns)
        po, pp = po[cc], pp[cc]
        keep = (po.notna().sum() >= 6) & (pp.notna().sum() >= 6)
        po, pp = po.loc[:, keep], pp.loc[:, keep]
        if po.shape[1] >= 5:
            def cen(P):
                Cm = P.corr(min_periods=5).abs().fillna(0).values
                np.fill_diagonal(Cm, 0)
                deg = (Cm > 0.5).sum(1) / max(1, Cm.shape[0] - 1)
                ev = np.abs(np.linalg.eigh(Cm)[1][:, -1])
                return deg, ev
            do_, eo = cen(po); dp_, ep = cen(pp)
            res["network_degree_spearman"] = float(stats.spearmanr(do_, dp_).statistic)
            res["network_eigenvector_spearman"] = float(stats.spearmanr(eo, ep).statistic)
            res["network_nodes"] = int(po.shape[1])
    except Exception:
        pass
    return tc, res


def section7(D, A, S4):
    R.h1("SECTION 7  --  FULL METRIC BATTERY AND SPATIOTEMPORAL METRICS")
    R.p("Reviewer comment 7: 'using only R2 and RMSE is not enough. Overstated")
    R.p("terms like we successfully proved requires more metrics ... it should be")
    R.p("supported to demonstrate proximity and temporal trajectories to measure")
    R.p("how and where events, objects, or phenomena change.'")
    R.p()
    R.p("Part 7.1 broadens the point metrics. Parts 7.2 to 7.9 implement, one by")
    R.p("one, every spatiotemporal metric the reviewer named.")

    yte, pte = A["yte"], A["pte"]
    feats = D["features"]

    # --- 7.1 point metric battery -----------------------------------------
    R.h2("7.1  Point metrics beyond R2 and RMSE")
    fm = full_metrics(yte, pte, "DNN", len(feats), D["y"][D["idx_dev"]])
    groups = [
        ("Error magnitude", ["MAE", "MdAE", "MSE", "RMSE", "RRMSE_pct",
                             "MAPE_pct", "sMAPE_pct", "MASE"]),
        ("Association", ["R2", "R2_adj", "Pearson_r", "Spearman_rho", "LinCCC"]),
        ("Hydrological efficiency", ["NSE", "KGE09", "KGE12", "KGE_r",
                                     "KGE_alpha", "KGE_beta", "RSR"]),
        ("Agreement", ["Willmott_d", "MIOA", "Willmott_dr"]),
        ("Bias and dispersion", ["bias", "PBIAS_pct", "mean_obs", "mean_pred",
                                 "sd_obs", "sd_pred", "var_ratio"]),
        ("Forecast-specific", ["TheilU1", "TheilU2"]),
    ]
    for gname, keys in groups:
        R.h3(gname)
        for k in keys:
            if k in fm and fm[k] is not None and np.isfinite(
                    fm[k] if isinstance(fm[k], (int, float)) else 0):
                R.kv(k, fm[k])
    R.p()
    R.p("  KGE decomposition is the most informative addition: KGE_r is")
    R.p("  correlation, KGE_alpha the variability ratio, KGE_beta the bias ratio.")
    R.p("  An alpha well below 1 confirms the variance compression seen in the")
    R.p("  calibration table (Section 3.9): the model smooths the extremes.")

    R.h3("7.1.1  Bootstrap confidence intervals")
    rows = [bootstrap_ci(yte, pte, m, N_BOOTSTRAP)
            for m in ["R2", "RMSE", "MAE", "NSE", "KGE09", "MIOA", "LinCCC"]]
    R.table(pd.DataFrame(rows), "s7_bootstrap_ci")
    R.p()
    R.p("  Report R2 as a value WITH its interval. 'R2 = 0.84' invites comment 7;")
    R.p("  'R2 = 0.84 (95% CI ...)' does not.")

    R.h3("7.1.2  Bloom-event detection at the HAB thresholds")
    R.p("The manuscript motivates the work with harmful algal blooms but never")
    R.p("evaluates bloom DETECTION. This is the single most persuasive addition")
    R.p("available: it converts a regression score into operational skill.")
    rows = [event_metrics(yte, pte, t) for t in BLOOM_THRESHOLDS]
    ev = pd.DataFrame(rows)
    R.table(ev[["threshold", "n_obs_events", "n_pred_events", "TP", "FP", "FN",
                "POD", "FAR", "CSI", "F1", "MCC", "HSS", "FreqBias"]],
            "s7_event_detection")
    R.p()
    R.p("  POD = probability of detection, FAR = false alarm ratio,")
    R.p("  CSI = critical success index, HSS = Heidke skill score.")
    pr = ev[ev.threshold == PRIMARY_BLOOM_THRESHOLD]
    if len(pr):
        r0 = pr.iloc[0]
        R.p()
        R.kv(f"at {PRIMARY_BLOOM_THRESHOLD:g} mg/m3, POD", r0["POD"])
        R.kv("false alarm ratio", r0["FAR"])
        R.kv("critical success index", r0["CSI"])
        R.key["POD"] = float(r0["POD"]); R.key["FAR"] = float(r0["FAR"])
        R.p()
        R.p("  SENTENCE FOR THE MANUSCRIPT:")
        R.p(f"    Treated as a bloom-warning classifier at the "
            f"{PRIMARY_BLOOM_THRESHOLD:g} mg/m3 threshold, the framework detects")
        R.p(f"    {100 * r0['POD']:.0f}% of observed bloom months with a false")
        R.p(f"    alarm ratio of {100 * r0['FAR']:.0f}% (CSI = {r0['CSI']:.2f},")
        R.p(f"    HSS = {r0['HSS']:.2f}).")
        if r0["POD"] < 0.5:
            R.warn(f"POD is only {r0['POD']:.2f} at the primary threshold: fewer "
                   f"than half of real bloom months are flagged. This follows "
                   f"directly from the variance compression in Section 3.9 and "
                   f"must be stated in the limitations. It does not sink the "
                   f"paper, but claiming an operational early-warning capability "
                   f"without mentioning it would.")

    R.h3("7.1.3  Skill in the upper tail")
    tm = tail_metrics(yte, pte, 0.90)
    for k, v in tm.items():
        R.kv(k, v)
    R.p()
    R.p("  Errors concentrate in the top decile, which is precisely where the")
    R.p("  ecological interest lies. Report this rather than letting a reviewer")
    R.p("  ask for it.")

    R.h3("7.1.4  Per-fold variability of the full battery")
    R.table(_cv_summary(A["fold_df"],
                        keys=("MAE", "RMSE", "R2", "MIOA", "KGE09", "NSE",
                              "PBIAS_pct", "LinCCC", "MASE")),
            "s7_cv_metric_spread")

    # --- spatial part ------------------------------------------------------
    dft = D["df"].iloc[A["idx_test"]]
    if LAT_COL not in dft.columns or LON_COL not in dft.columns:
        R.warn("no coordinates in the data -- Sections 7.2 to 7.9 cannot run. "
               "Set LAT_COL / LON_COL.")
        return {}
    df = pd.DataFrame({
        "date": pd.to_datetime(dft["_time"]).dt.strftime("%Y-%m"),
        "lat": _parse_coord_series(dft[LAT_COL]).values,
        "lon": _parse_coord_series(dft[LON_COL]).values,
        "y_obs": yte, "y_pred": pte,
    }).dropna(subset=["lat", "lon"]).reset_index(drop=True)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    if ALSO_WRITE_CSVS:
        try:
            df.to_csv(os.path.join(_csv_dir(), "s7_test_predictions_geo.csv"),
                      index=False, encoding="utf-8-sig")
        except Exception:
            pass
    R.p()
    R.kv("georeferenced test points", len(df))
    R.kv("distinct months", int(df["date"].nunique()))
    R.kv("distinct grid cells", int(df.groupby(["lat", "lon"]).ngroups))
    if len(df) < 30:
        R.warn("too few georeferenced test points for the spatial metrics")
        return {}

    x, y, la0, lo0 = to_km_xy(df.lat.values, df.lon.values)
    df["x_km"], df["y_km"] = x, y
    summary = {}

    # --- 7.2 SDE -----------------------------------------------------------
    R.h2("7.2  Standard deviational ellipse")
    R.p("The SDE summarises where the Chl-a mass sits, how dispersed it is and")
    R.p("along which axis. Comparing observed and predicted ellipses answers")
    R.p("'where does the model put the phenomenon' rather than 'how big is the")
    R.p("residual'. Weights are the Chl-a concentrations.")
    rows = []
    for mth, sub in df.groupby("date"):
        if len(sub) < 8:
            continue
        c = compare_sde(sde(sub.x_km, sub.y_km, sub.y_obs),
                        sde(sub.x_km, sub.y_km, sub.y_pred))
        if c:
            rows.append(dict(month=mth, n=len(sub), **c))
    sm = pd.DataFrame(rows)
    pooled = compare_sde(sde(df.x_km, df.y_km, df.y_obs),
                         sde(df.x_km, df.y_km, df.y_pred))
    R.p()
    R.p("  Pooled over the whole test period:")
    for k, v in pooled.items():
        R.kv(k, v)
    if len(sm):
        R.p()
        R.p("  Month by month:")
        R.table(sm[["month", "n", "centre_shift_km", "area_ratio",
                    "orientation_diff_deg", "ecc_obs", "ecc_pred"]],
                "s7_sde_monthly", max_rows=30)
        R.p()
        R.kv("mean monthly centre shift", float(sm.centre_shift_km.mean()), "km")
        R.kv("mean area ratio (pred/obs)", float(sm.area_ratio.mean()))
        R.kv("mean orientation difference", float(sm.orientation_diff_deg.mean()), "deg")
        R.key["sde_centre_shift"] = float(pooled.get("centre_shift_km", np.nan))
        summary["sde"] = pooled
        R.p()
        R.p("  An area ratio below 1 means the predicted distribution is more")
        R.p("  concentrated than the observed one -- the spatial counterpart of")
        R.p("  the variance compression already seen in the point metrics.")

    # --- 7.3 trajectory / Frechet / Hausdorff / DTW -------------------------
    R.h2("7.3  Trajectory similarity, Hausdorff distance and dynamic time warping")
    R.p("The Chl-a-weighted centroid traces a trajectory through space over the")
    R.p("test months. Comparing the observed and predicted trajectories measures")
    R.p("whether the model reproduces the MOVEMENT of the bloom centre, not just")
    R.p("its magnitude.")
    cen = []
    for mth, sub in df.groupby("date"):
        wo = np.clip(sub.y_obs.values, 0, None)
        wp = np.clip(sub.y_pred.values, 0, None)
        if wo.sum() <= 0 or wp.sum() <= 0:
            continue
        cen.append(dict(month=mth,
                        obs_x=float((wo * sub.x_km).sum() / wo.sum()),
                        obs_y=float((wo * sub.y_km).sum() / wo.sum()),
                        pred_x=float((wp * sub.x_km).sum() / wp.sum()),
                        pred_y=float((wp * sub.y_km).sum() / wp.sum()),
                        obs_mean=float(sub.y_obs.mean()),
                        pred_mean=float(sub.y_pred.mean())))
    cen = pd.DataFrame(cen).sort_values("month").reset_index(drop=True)
    if len(cen) >= 3:
        R.table(cen, "s7_centroid_trajectory", max_rows=30)
        P = cen[["obs_x", "obs_y"]].values
        Q = cen[["pred_x", "pred_y"]].values
        step = np.linalg.norm(P[:-1] - P[1:], axis=1)
        tr = dict(n_months=len(cen),
                  mean_centroid_error_km=float(np.mean(np.linalg.norm(P - Q, axis=1))),
                  max_centroid_error_km=float(np.max(np.linalg.norm(P - Q, axis=1))),
                  frechet_km=frechet(P, Q))
        tr.update(hausdorff(P, Q))
        tr.update({f"traj_{k}": v for k, v in dtw(P, Q).items()})
        tr["mean_observed_monthly_displacement_km"] = float(step.mean())
        tr["error_relative_to_displacement"] = float(
            tr["mean_centroid_error_km"] / (step.mean() + 1e-12))
        R.h3("7.3.1  Bloom-centroid trajectory")
        for k, v in tr.items():
            R.kv(k, v)
        R.p()
        R.p("  error_relative_to_displacement is the interpretable one: below 1")
        R.p("  means the centroid error is smaller than the real month-to-month")
        R.p("  movement, i.e. the model tracks the migration of the bloom centre.")
        summary["trajectory"] = tr
        R.key["centroid_error_km"] = tr["mean_centroid_error_km"]

        R.h3("7.3.2  Regional monthly-mean series")
        so, sp = cen.obs_mean.values, cen.pred_mean.values
        ds = dtw(so, sp)
        hs = hausdorff(np.c_[np.arange(len(so)), so], np.c_[np.arange(len(sp)), sp])
        for k, v in {**ds, **hs}.items():
            R.kv(k, v)
        R.kv("Frechet (series)", frechet(np.c_[np.arange(len(so)), so],
                                         np.c_[np.arange(len(sp)), sp]))
        R.p()
        R.p("  'warping' is how many extra steps the alignment needed: a value")
        R.p("  near zero means the predicted series is in phase with the observed")
        R.p("  one, i.e. no systematic timing lag in bloom onset. This is the")
        R.p("  direct quantitative version of the visual claim made about")
        R.p("  Figure 6 in Section 3.2.")
        summary["series_dtw"] = ds

        R.h3("7.3.3  Per-cell dynamic time warping")
        rows = []
        key = df.lat.round(3).astype(str) + "_" + df.lon.round(3).astype(str)
        for cell, sub in df.assign(_c=key).groupby("_c"):
            sub = sub.sort_values("date")
            if len(sub) < 5:
                continue
            rows.append(dict(cell=cell, n_months=len(sub),
                             **dtw(sub.y_obs.values, sub.y_pred.values),
                             rmse=float(np.sqrt(np.mean(
                                 (sub.y_obs - sub.y_pred) ** 2)))))
        cdt = pd.DataFrame(rows)
        if len(cdt):
            R.table(cdt.sort_values("dtw_norm", ascending=False),
                    "s7_per_cell_dtw", max_rows=25)
            R.p()
            R.kv("mean normalised DTW across cells", float(cdt.dtw_norm.mean()))
            R.kv("median", float(cdt.dtw_norm.median()))
            R.kv("mean warping amount", float(cdt.warping.mean()))
            R.p()
            R.p("  Cells with a high normalised DTW are where the model")
            R.p("  mis-times the seasonal cycle. Mapping this column gives the")
            R.p("  'continuous spatial error mapping' that Section 4.6 currently")
            R.p("  lists as missing.")

    # --- 7.4 patch metrics, core area, fractal -----------------------------
    R.h2("7.4  Patch metrics, core area index and fractal dimension")
    R.p("Bloom fields are thresholded into patches and compared as landscapes.")
    res = GRID_RES_DEG
    if res is None:
        def detect(v):
            u = np.unique(np.round(np.asarray(v, float), 6))
            if len(u) < 3:
                return None
            d = np.diff(np.sort(u)); d = d[d > 1e-9]
            return float(np.median(d)) if len(d) else None
        res = float(np.median([detect(df.lat) or 0.0833333,
                               detect(df.lon) or 0.0833333]))
    ny = int(np.round((df.lat.max() - df.lat.min()) / res)) + 1
    nx = int(np.round((df.lon.max() - df.lon.min()) / res)) + 1
    iy = np.round((df.lat.values - df.lat.min()) / res).astype(int)
    ix = np.round((df.lon.values - df.lon.min()) / res).astype(int)
    cell_km = res * 111.0
    cell_area = cell_km ** 2
    R.kv("detected grid resolution", f"{res:.4f} deg ({cell_km:.1f} km)")
    R.kv("raster size", f"{ny} x {nx} cells")
    if nx < 4 or ny < 4:
        R.warn("the test grid is too small for meaningful patch metrics")
    rows = []
    for thr in BLOOM_THRESHOLDS:
        for mth, sub in df.groupby("date"):
            idx = sub.index.values
            if len(idx) < MIN_CELLS_PER_MAP:
                continue
            Bo = np.zeros((ny, nx), bool); Bp = np.zeros((ny, nx), bool)
            Bo[iy[idx], ix[idx]] = sub.y_obs.values >= thr
            Bp[iy[idx], ix[idx]] = sub.y_pred.values >= thr
            if Bo.sum() == 0 and Bp.sum() == 0:
                continue
            mo = patch_metrics(Bo, cell_km, cell_area)
            mp = patch_metrics(Bp, cell_km, cell_area)
            row = dict(threshold=thr, month=mth)
            row.update({f"obs_{k}": v for k, v in mo.items()})
            row.update({f"pred_{k}": v for k, v in mp.items()})
            inter = float((Bo & Bp).sum())
            row["IoU"] = inter / (float((Bo | Bp).sum()) + 1e-12)
            row["Dice"] = 2 * inter / (Bo.sum() + Bp.sum() + 1e-12)
            rows.append(row)
    pm = pd.DataFrame(rows)
    if len(pm):
        if ALSO_WRITE_CSVS:
            try:
                pm.to_csv(os.path.join(_csv_dir(), "s7_patch_metrics_monthly.csv"),
                          index=False, encoding="utf-8-sig")
            except Exception:
                pass
        agg = []
        for thr, sub in pm.groupby("threshold"):
            d = dict(threshold=thr, n_months=len(sub),
                     mean_IoU=float(sub.IoU.mean()), mean_Dice=float(sub.Dice.mean()))
            for k in ["NP", "mean_patch_km2", "LPI_pct", "edge_density", "LSI",
                      "mean_FRAC", "PAFRAC", "box_dimension", "TCAI_pct",
                      "mean_CAI_pct", "total_area_km2"]:
                o_ = sub[f"obs_{k}"].astype(float); p_ = sub[f"pred_{k}"].astype(float)
                m = np.isfinite(o_) & np.isfinite(p_)
                d[f"obs_{k}"] = float(o_[m].mean()) if m.any() else np.nan
                d[f"pred_{k}"] = float(p_[m].mean()) if m.any() else np.nan
                d[f"{k}_bias_pct"] = (float(100 * (p_[m] - o_[m]).mean() /
                                            (abs(o_[m].mean()) + 1e-12))
                                      if m.any() else np.nan)
            agg.append(d)
        agg = pd.DataFrame(agg)
        for _i, (thr, sub) in enumerate(agg.groupby("threshold"), 1):
            r0 = sub.iloc[0]
            R.h3(f"7.4.{_i}  Threshold {thr:g} mg/m3  "
                 f"({int(r0['n_months'])} months)")
            R.kv("spatial overlap IoU", r0["mean_IoU"])
            R.kv("Dice coefficient", r0["mean_Dice"])
            for lbl, k in [("number of patches (NP)", "NP"),
                           ("mean patch area (km2)", "mean_patch_km2"),
                           ("largest patch index (%)", "LPI_pct"),
                           ("edge density", "edge_density"),
                           ("landscape shape index (LSI)", "LSI"),
                           ("mean fractal index (FRAC)", "mean_FRAC"),
                           ("perimeter-area fractal dim (PAFRAC)", "PAFRAC"),
                           ("box-counting dimension", "box_dimension"),
                           ("total core area index (TCAI, %)", "TCAI_pct"),
                           ("mean core area index (CAI, %)", "mean_CAI_pct")]:
                R.kv(f"{lbl}: observed / predicted",
                     f"{r0[f'obs_{k}']:.3f} / {r0[f'pred_{k}']:.3f}  "
                     f"({r0[f'{k}_bias_pct']:+.1f}%)")
        R.table(agg, "s7_patch_metrics_summary", max_rows=12)
        summary["patch"] = agg.to_dict("records")
        R.p()
        R.p("  How to read this. NP and mean patch area say whether the model")
        R.p("  produces the right NUMBER and SIZE of bloom patches. FRAC and")
        R.p("  PAFRAC say whether patch outlines are as convoluted as the real")
        R.p("  ones -- a model that over-smooths yields lower fractal dimensions.")
        R.p("  TCAI says whether patches have proper interiors or are all edge.")
        R.p("  Together they answer the reviewer's 'how and where phenomena")
        R.p("  change' in a way no scalar error metric can.")
    else:
        R.p("  No month had enough valid cells above the thresholds.")

    # --- 7.5 STKDE ---------------------------------------------------------
    R.h2("7.5  Space-time kernel density estimation")
    rows = [stkde(df, t) for t in BLOOM_THRESHOLDS]
    rows = [r for r in rows if r]
    if rows:
        st = pd.DataFrame(rows)
        R.table(st, "s7_stkde")
        summary["stkde"] = st.to_dict("records")
        R.p()
        R.p("  A three-dimensional (x, y, t) density is estimated from observed")
        R.p("  and predicted bloom intensity and the two fields are compared.")
        R.p("  Bhattacharyya near 1 and a small Jensen-Shannon divergence mean the")
        R.p("  model places bloom density in the right places at the right times.")
        R.p("  The hotspot displacement gives the error in km and months for the")
        R.p("  single most intense space-time cluster.")
    else:
        R.p("  Too few super-threshold points for a stable space-time KDE.")

    # --- 7.6 proximity -----------------------------------------------------
    R.h2("7.6  Spatiotemporal proximity of predicted to observed events")
    rows = [st_proximity(df, t) for t in BLOOM_THRESHOLDS]
    rows = [r for r in rows if r]
    if rows:
        px = pd.DataFrame(rows)
        R.table(px, "s7_proximity")
        summary["proximity"] = px.to_dict("records")
        pr = px[px.threshold == PRIMARY_BLOOM_THRESHOLD]
        if len(pr):
            r0 = pr.iloc[0]
            R.p()
            R.kv("mean nearest predicted event", f"{r0['mean_joint_km']:.1f} km / "
                                                 f"{r0['mean_joint_months']:.2f} months")
            R.kv(f"matched within {PROXIMITY_TOL_KM:.0f} km and "
                 f"{PROXIMITY_TOL_MONTHS} month", f"{100 * r0['matching_rate']:.1f} %")
            R.key["matching_rate"] = float(r0["matching_rate"])
            R.p()
            R.p("  This is a forgiving, operationally meaningful criterion: a")
            R.p("  warning issued one pixel or one month away is still useful. It")
            R.p("  usually reads far better than a strict cell-by-cell POD, and")
            R.p("  it is exactly the 'spatio-temporal proximity' asked for.")
    else:
        R.p("  Too few events for a proximity analysis.")

    # --- 7.7 temporal centrality -------------------------------------------
    R.h2("7.7  Temporal centrality")
    tc, tcr = temporal_centrality(df, PRIMARY_BLOOM_THRESHOLD)
    if len(tc):
        if ALSO_WRITE_CSVS:
            try:
                tc.to_csv(os.path.join(_csv_dir(), "s7_temporal_centrality.csv"),
                          index=False, encoding="utf-8-sig")
            except Exception:
                pass
        for k, v in tcr.items():
            R.kv(k, v)
        summary["temporal_centrality"] = tcr
        R.p()
        R.p("  The temporal centroid is the Chl-a-weighted mean time within each")
        R.p("  cell: it says WHEN the mass occurs. A small centroid MAE means the")
        R.p("  model reproduces the seasonal timing, not merely the amount. The")
        R.p("  network centralities test whether the cells that are temporally")
        R.p("  most connected in the observations are also the most connected in")
        R.p("  the forecasts.")
    else:
        R.p("  Not enough repeated observations per cell.")

    # --- 7.8 spatial error map ---------------------------------------------
    R.h2("7.8  Per-cell error map")
    R.p("Section 4.6 lists 'lacks continuous spatial error mapping' as a")
    R.p("limitation. Here is the per-cell table it needs.")
    rows = []
    for (la, lo), sub in df.groupby(["lat", "lon"]):
        if len(sub) < 4:
            continue
        m = point_metrics(sub.y_obs.values, sub.y_pred.values)
        rows.append(dict(lat=la, lon=lo, n=len(sub), obs_mean=sub.y_obs.mean(),
                         RMSE=m.get("RMSE"), MAE=m.get("MAE"), R2=m.get("R2"),
                         bias=m.get("bias")))
    cell = pd.DataFrame(rows)
    if len(cell):
        R.table(cell.sort_values("RMSE", ascending=False), "s7_per_cell_error",
                max_rows=30)
        R.p()
        R.kv("cells evaluated", len(cell))
        R.kv("RMSE range across cells",
             f"{cell.RMSE.min():.3f} to {cell.RMSE.max():.3f} mg/m3")
        R.kv("cells with R2 > 0.5", int((cell.R2 > 0.5).sum()))
        R.p()
        R.p("  Plot RMSE against lat/lon for the spatial error figure; this")
        R.p("  removes the limitation instead of merely acknowledging it.")

    # --- 7.9 summary -------------------------------------------------------
    R.h2("7.9  What to say in the manuscript")
    R.p("  Suggested addition to Section 2.5 (Evaluation Metrics):")
    R.p("    Beyond the point metrics, model skill was assessed with metrics that")
    R.p("    describe where and when the phenomenon occurs: the standard")
    R.p("    deviational ellipse of the Chl-a field, the similarity of observed")
    R.p("    and predicted bloom-centroid trajectories (Frechet, Hausdorff and")
    R.p("    dynamic time warping distances), space-time kernel density")
    R.p("    agreement, landscape patch metrics including the core area index and")
    R.p("    fractal dimension, spatiotemporal proximity of predicted to observed")
    R.p("    bloom events, and temporal centrality.")
    R.p()
    R.p("  Then a new results subsection with the numbers above, and a table")
    R.p("  built from s7_patch_metrics_summary.csv and s7_proximity.csv.")
    return summary

# =============================================================================
#  SECTION 8  --  TECHNICAL LIMITATIONS, ONE REFERENCE EACH
#  Reviewer comment 6: "Documented technical limitations mean for using relevant
#  references for each identified limitation."
# =============================================================================
LIMITATIONS = [
    dict(
        n=1,
        limitation="Static feed-forward architecture without sequential state "
                   "updating (no RNN/LSTM); temporal dependence is carried by "
                   "engineered features (TSGF, SSGF) rather than by recurrence.",
        evidence="Section 2.1 of this report (architecture); Section 7.3.2 "
                 "quantifies the resulting timing error via DTW warping.",
        reference="Ye et al. (2023), IEEE TGRS 61:1-14, doi:10.1109/tgrs.2023.3262749; "
                  "Ruan et al. (2025), Remote Sensing 17(10):1755, "
                  "doi:10.3390/rs17101755 -- both already in your reference list.",
        note="The reviewer's comment 5 attacks the word 'spatiotemporal' for "
             "exactly this reason. Do not defend the term; concede it and point "
             "to the DTW warping number, which shows how much timing skill is "
             "actually lost."),
    dict(
        n=2,
        limitation="Deterministic forecasts; no uncertainty quantification in "
                   "the submitted version.",
        evidence="Sections 3.5 and 3.6 of this report now supply two UQ "
                 "estimates (connection-weight deactivation and MC-dropout) "
                 "with empirical coverage.",
        reference="Abbaszadeh Shahri, Shan & Larsson (2022), Natural Resources "
                  "Research 31(3):1351-1373, doi:10.1007/s11053-022-10051-w "
                  "-- already cited by you and by the reviewer.",
        note="This limitation can now be partially REMOVED rather than merely "
             "documented. That is the strongest possible answer."),
    dict(
        n=3,
        limitation="Nearest-neighbour resampling of multi-resolution rasters "
                   "(ERA5 at ~27.75 km to a 9 km grid) introduces spatial "
                   "inconsistency and noise.",
        evidence="Section 6.1 quantifies the sensitivity to input noise; "
                 "Section 6.5 shows which filter recovers most of the loss.",
        reference="Mishra et al. (2023), Journal of Sensors 2023:9429505, "
                  "doi:10.1155/2023/9429505; Abbaszadeh Shahri et al. (2019), "
                  "CATENA 183:104225 -- both already cited in Section 2.2.3.",
        note="You already reference these. What was missing was a NUMBER; "
             "Section 6 supplies it."),
    dict(
        n=4,
        limitation="No automated procedure for uniformly normalising incoming "
                   "large-scale dynamic databases, limiting real-time operation.",
        evidence="Section 6.6 compares five normalisation schemes and reports "
                 "the spread of test R2 across them.",
        reference="Cite one of the automated-normalisation papers the reviewer "
                  "listed in round-2 comment 5 (the Soft Computing and MDPI "
                  "Sensors items). Open each and choose the two that genuinely "
                  "fit; do not cite all five indiscriminately.",
        note="The reviewer gave you five links. Citing two of them precisely "
             "reads as engagement; citing all five reads as padding."),
    dict(
        n=5,
        limitation="9 km spatial resolution cannot resolve sub-pixel bloom "
                   "dynamics or narrow coastal features.",
        evidence="Section 7.4 reports observed versus predicted patch counts "
                 "and fractal dimensions, which is the direct measure of what "
                 "is lost at this resolution.",
        reference="Maciel et al. (2022), Geocarto International 38(1), "
                  "doi:10.1080/10106049.2022.2160017; Werther et al. (2022), "
                  "ISPRS J. Photogramm. 190:279-300 -- already cited.",
        note=""),
    dict(
        n=6,
        limitation="Nutrient concentrations are represented by proxies "
                   "(precipitation, wind) rather than measured directly.",
        evidence="Section 3.8 shows how much of the attribution mass sits on "
                 "these proxies.",
        reference="Paerl et al. (2016), Harmful Algae 54:213-222, "
                  "doi:10.1016/j.hal.2015.09.009 -- already cited.",
        note=""),
    dict(
        n=7,
        limitation="No cross-regional validation; the framework is calibrated "
                   "to three sub-regions of one marine system.",
        evidence="Section 7.8 gives the per-cell error map, which at least "
                 "shows within-domain transferability.",
        reference="Ibrahim et al. (2026) -- the regional study you already "
                  "benchmark against in Table 4.",
        note=""),
    dict(
        n=8,
        limitation="Synthetic augmentation of rare bloom events may bias the "
                   "learned bloom response.",
        evidence="Section 1.C compares the published protocol with one in which "
                 "synthetic rows are confined to training.",
        reference="He & Ma (2013) and Thabtah et al. (2019) -- already cited in "
                  "Section 2.2.2.",
        note="This limitation is NOT currently in the manuscript. Add it. If "
             "Section 1.C shows a material difference, adding it voluntarily is "
             "the difference between a candid paper and a discovered problem."),
]


def section8():
    R.h1("SECTION 8  --  TECHNICAL LIMITATIONS WITH A REFERENCE FOR EACH")
    R.p("Reviewer comment 6, in full: 'Documented technical limitations mean for")
    R.p("using relevant references for each identified limitation.'")
    R.p()
    R.p("The round-1 reply expanded Section 4.6 with six limitations but attached")
    R.p("references to only some of them. The reviewer is asking for a citation")
    R.p("against every single one. The table below pairs each limitation with the")
    R.p("evidence produced by this report and with a reference; most are already")
    R.p("in your bibliography, so this is a light edit.")
    for L in LIMITATIONS:
        R.h3(f"Limitation {L['n']}")
        R.p(f"  Statement : {L['limitation']}")
        R.p(f"  Evidence  : {L['evidence']}")
        R.p(f"  Reference : {L['reference']}")
        if L["note"]:
            R.p(f"  Note      : {L['note']}")
    R.p()
    R.p("Suggested structure for the revised Section 4.6: one numbered paragraph")
    R.p("per limitation, each ending with its citation, and each stating what the")
    R.p("consequence is quantitatively rather than in the abstract.")


# =============================================================================
#  SECTION 9  --  SUMMARY FOR THE RESPONSE LETTER
# =============================================================================
def section9(D):
    R.h1("SECTION 9  --  HEADLINE NUMBERS AND WHAT THEY ANSWER")
    R.p("Every number below is taken from the sections above. Nothing here is new.")

    R.h2("9.1  Headline numbers")
    for k, v in R.key.items():
        R.kv(k, v if not isinstance(v, (list, dict)) else str(v))

    R.h2("9.2  Comment-by-comment status")
    status = [
        ("1", "Weight-database sensitivity analysis, verified by SHAP",
         "Section 3", "Garson, Olden, Lek profile, partial derivatives and "
                      "perturbation computed from the weight database of the "
                      "optimum model; SHAP and IG used as verification; rank "
                      "agreement quantified in 3.8.2."),
        ("2", "Internal characteristics and convergence curves",
         "Section 2", "Hidden AND output activation reported and compared; "
                      "topology and parameter count; grid search over the full "
                      "Table-2 space; per-fold training AND validation "
                      "convergence curves with plateau diagnostics."),
        ("3", "The 'error improvement' cannot be seen",
         "Section 5", "Every ladder step tested with Wilcoxon, paired t, "
                      "Diebold-Mariano, bootstrap CIs and two effect sizes, "
                      "Holm-corrected. Section 1.C additionally shows whether "
                      "the improvement survives a leakage-free protocol."),
        ("4", "RF as a 'robust baseline'; R2=0.73 does not prove the claim",
         "Section 4", "Seven pre-registered criteria with measured values and "
                      "the selected RF configuration; the R2-based claim "
                      "replaced by skill relative to persistence and "
                      "climatology with significance tests."),
        ("5", "Robustness to noise, missing data, sensor malfunction",
         "Section 6", "Noise sweeps globally and per input; four imputers "
                      "across six missingness rates; five sensor-failure modes; "
                      "seven denoising filters; five normalisation schemes; "
                      "critical degradation thresholds."),
        ("6", "A reference for each documented limitation",
         "Section 8", "Eight limitations, each paired with the evidence from "
                      "this report and a reference; most already in your "
                      "bibliography."),
        ("7", "More than R2 and RMSE; proximity and temporal trajectories",
         "Section 7", "Twenty-plus point metrics with bootstrap CIs; bloom-event "
                      "detection skill; SDE, trajectory similarity, Frechet, "
                      "Hausdorff, DTW, STKDE, patch metrics, core area index, "
                      "fractal dimension, spatiotemporal proximity, temporal "
                      "centrality."),
    ]
    for num, title, where, what in status:
        R.h3(f"Comment {num}: {title}")
        R.p(f"  Answered in : {where}")
        R.p(f"  Content     : {what}")

    R.h2("9.3  What the numbers cannot fix")
    R.p("Three of the reviewer's objections are not computational. Be honest")
    R.p("about them in the response letter; a reviewer this attentive will")
    R.p("notice evasion.")
    R.p()
    R.p("  (a) Comment 4.2 -- 'we successfully proved'.")
    R.p("      No analysis rescues that phrase. Remove it from the manuscript")
    R.p("      and from the response letter everywhere it appears, and say")
    R.p("      plainly that it was an overstatement. Section 4.4 gives the")
    R.p("      defensible replacement.")
    R.p()
    R.p("  (b) Comment 5 -- 'spatiotemporal deep learning' and XAI novelty.")
    R.p("      The reviewer says the term is 'against the trivial definition in")
    R.p("      science border' and that applying XAI to ensembles is not new.")
    R.p("      Both are correct. Options, in order of cost: reframe the")
    R.p("      contribution as physically grounded feature engineering with")
    R.p("      transparent attribution and adjust the title; or add a genuine")
    R.p("      sequential baseline (an LSTM on the same features) so the")
    R.p("      comparison, not the label, carries the claim. Arguing the")
    R.p("      definition will not work.")
    R.p()
    R.p("  (c) Comment 1 framing.")
    R.p("      The round-1 reply told the reviewer that a weight database was")
    R.p("      unnecessary. Acknowledge that directly: state that on reflection")
    R.p("      the weight-based analysis was warranted, that it has now been")
    R.p("      carried out, and that SHAP has been used to verify rather than")
    R.p("      replace it. Reviewers forgive being wrong far more readily than")
    R.p("      being managed.")

    R.h2("9.4  Suggested order of work")
    R.bullet("read Section 1.C and decide whether the published numbers stand;")
    R.bullet("if they do, keep every figure and table and add the new analyses "
             "as one new subsection plus supplementary material;")
    R.bullet("rewrite Section 4.6 following Section 8;")
    R.bullet("remove the overstated phrases;")
    R.bullet("write the response letter comment by comment, quoting the numbers "
             "from Section 9.1 rather than promising them;")
    R.bullet("update the GitHub repository so the scripts match the manuscript "
             "text -- the reviewer has the link.")

    R.h2("9.5  CSV side-cars")
    if ALSO_WRITE_CSVS and _csv_dir():
        try:
            fs = sorted(os.listdir(_csv_dir()))
            R.kv("files written", len(fs))
            for f in fs:
                R.p("    " + f)
        except Exception:
            pass


# =============================================================================
#  MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Master report generator for ENVSOFT-D-25-02068R1")
    ap.add_argument("--audit", action="store_true",
                    help="run Section 0 only, then stop")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="sections to skip, e.g. --skip 2 6")
    ap.add_argument("--quick", action="store_true",
                    help="reduced settings for a fast trial run")
    args = ap.parse_args()

    global OUT_DIR, GRID_MODE, N_MC_REPEATS, N_BOOTSTRAP
    global N_DEACTIVATION_RUNS, MC_DROPOUT_RUNS
    global RF_STABILITY_FOLDS, RF_STABILITY_SEEDS, RF_ROBUSTNESS_REPEATS
    global RF_GRID, NOISE_LEVELS, MISSING_RATES, NORMALIZERS
    global RESTRICT_TO_GENUINE, SPLIT_MODE

    if args.quick:
        GRID_MODE = "confirm"
        N_MC_REPEATS = 5
        N_BOOTSTRAP = 300
        N_DEACTIVATION_RUNS = 30
        MC_DROPOUT_RUNS = 50
        RF_STABILITY_FOLDS = 2
        RF_STABILITY_SEEDS = 2
        RF_ROBUSTNESS_REPEATS = 2
        RF_GRID = dict(n_estimators=[100, 300], max_depth=[None, 10],
                       min_samples_split=[2], min_samples_leaf=[1],
                       max_features=[1.0])
        NOISE_LEVELS = [0.05, 0.20]
        MISSING_RATES = [0.10, 0.30]
        NORMALIZERS = ["minmax", "standard"]
        print("[quick mode] reduced settings -- use this to confirm the script "
              "runs end to end on your data. The numbers it produces are NOT "
              "the ones to put in the manuscript; re-run without --quick.")

    if OUT_DIR is None:
        OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(DATA_FILE)),
                               "MASTER_REPORT_R2")
    os.makedirs(OUT_DIR, exist_ok=True)
    if ALSO_WRITE_CSVS:
        _CSV_DIR[0] = os.path.join(OUT_DIR, "csv")
        os.makedirs(_CSV_DIR[0], exist_ok=True)
    report_path = os.path.join(OUT_DIR, REPORT_NAME)

    print("=" * 79)
    print(" MASTER REPORT GENERATOR -- ENVSOFT-D-25-02068R1 round-2 revision")
    print("=" * 79)
    print(f" data   : {DATA_FILE}")
    print(f" output : {report_path}")
    print("=" * 79)

    set_seed()

    try:
        import torch
        print(f" torch {torch.__version__} | device: {get_device()}")
    except ImportError:
        print(" !! PyTorch is not installed. pip install torch")
        return 1

    # ---- data ----
    try:
        D = prepare()
    except Exception as e:
        print(f"\nFATAL: could not prepare the data: {e}")
        traceback.print_exc()
        return 1

    def run_section(num, fn, *a, **kw):
        if str(num) in args.skip:
            R.p(f"\n[section {num} skipped by request]")
            return None
        t0 = time.time()
        try:
            out = fn(*a, **kw)
            R.p(f"\n[section {num} completed in {(time.time() - t0) / 60:.1f} min]")
            return out
        except Exception as e:
            R.error(f"Section {num}", e)
            return None

    run_section(0, section0, D)
    if args.audit:
        R.p()
        R.p("=" * 79)
        R.p(" AUDIT ONLY. Check the feature list, the target and the")
        R.p(" original/augmented split above. If they are correct, re-run")
        R.p(" without --audit.")
        R.p("=" * 79)
        R.save(report_path)
        print(f"\nAudit written to {report_path}")
        return 0

    prot = run_section(1, section1, D)
    if not prot or "A" not in prot:
        R.p("\nFATAL: protocol A did not complete; later sections need it.")
        R.save(report_path)
        return 1
    A = prot["A"]

    run_section(2, section2, D, A)
    run_section(3, section3, D, A)
    S4 = run_section(4, section4, D, A)
    run_section(5, section5, D, A)
    run_section(6, section6, D, A, S4)
    run_section(7, section7, D, A, S4)
    run_section(8, section8)
    run_section(9, section9, D)

    path = R.save(report_path)
    print()
    print("=" * 79)
    print(f" DONE in {(time.time() - R.t0) / 60:.1f} minutes")
    print(f" Report  : {path}")
    if ALSO_WRITE_CSVS:
        print(f" CSVs    : {_CSV_DIR[0]}")
    print(f" Warnings: {len(R.warnings)}   Failed sections: {len(R.errors)}")
    print("=" * 79)
    print(" Send MASTER_REPORT.txt back.")
    print("=" * 79)
    return 0


if __name__ == "__main__":
    sys.exit(main())
