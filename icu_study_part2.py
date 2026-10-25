"""
ICU mortality study, part 2 (WiDS Datathon 2020, training_v2.csv, target hospital_death)

Run as ONE Colab cell:   %run /content/icu_study_part2.py     (or paste the file into a cell)
Needs training_v2.csv anywhere under /content (or set DATA_PATH). Runtime: roughly 15-25 min on free Colab.

Everything uses the UNWEIGHTED LightGBM. Evaluation = pooled out-of-fold (OOF) predictions:
  "random"   = StratifiedKFold(5, shuffle)
  "hospital" = GroupKFold(5) on hospital_id (no hospital in both train and test)
Outputs go to OUT_DIR, every file name says which split it uses, then everything is zipped.
"""
import os, sys, glob, time, warnings, subprocess, importlib, shutil
warnings.filterwarnings("ignore")


def _ensure(pkg, imp=None):
    try:
        importlib.import_module(imp or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


for _p, _i in [("lightgbm", None), ("shap", None), ("scikit-learn", "sklearn"), ("scipy", None), ("matplotlib", None)]:
    _ensure(_p, _i)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold, KFold, GroupKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

# ----------------------------------------------------------------------------- config
SEED = int(os.environ.get("SEED", 42))
N_BOOT = int(os.environ.get("N_BOOT", 500))            # patient-level bootstrap (subgroups, age deltas)
N_BOOT_GAP = int(os.environ.get("N_BOOT_GAP", 300))    # hospital-cluster bootstrap (split gap, APACHE, missingness)
N_SHAP = int(os.environ.get("N_SHAP", 5000))
MAX_TREES = int(os.environ.get("MAX_TREES", 1000))
USE_PROTECTED = os.environ.get("USE_PROTECTED", "1") == "1"   # keep gender/ethnicity as model features (as in earlier runs)
OUT = os.environ.get("OUT_DIR", "/content/results_v2")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


DATA = os.environ.get("DATA_PATH")
if not DATA:
    cands = (glob.glob("/content/**/training_v2.csv", recursive=True)
             + glob.glob("/kaggle/input/**/training_v2.csv", recursive=True)
             + glob.glob("./training_v2.csv"))
    if not cands:
        raise FileNotFoundError("training_v2.csv not found. Upload it to /content or set DATA_PATH.")
    DATA = cands[0]

# ----------------------------------------------------------------------------- load + clean
df = pd.read_csv(DATA)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
y = df["hospital_death"].astype(int).values
hosp = df["hospital_id"].values
N = len(df)

apache = df["apache_4a_hospital_death_prob"].where(df["apache_4a_hospital_death_prob"] >= 0).values  # -1 -> NaN
apache_ok = ~np.isnan(apache)

age = df["age"]
age_band = pd.cut(age, [0, 40, 65, 80, 200], right=False, labels=["<40", "40-65", "65-80", "80+"]).astype(object)
age_band = pd.Series(np.where(pd.isna(age_band), "Unknown", age_band), index=df.index)
gender = df["gender"].fillna("Unknown").astype(str)
eth_raw = df["ethnicity"].fillna("Other/Unknown").astype(str)
eth_merged = eth_raw.where(eth_raw.isin(["Caucasian", "African American", "Hispanic"]), "Other (Asian+NativeAm+Other)")
eth_small = eth_raw.where(eth_raw.isin(["Asian", "Native American", "Other/Unknown"]), np.nan)

drop = ["encounter_id", "patient_id", "hospital_id", "icu_id", "hospital_death",
        "apache_4a_hospital_death_prob", "apache_4a_icu_death_prob"]
X = df.drop(columns=[c for c in drop if c in df.columns]).copy()
if not USE_PROTECTED:
    X = X.drop(columns=[c for c in ["ethnicity", "gender"] if c in X.columns])

# diagnosis codes are identifiers, not quantities -> cast to STRING categories (so they are unambiguously categorical)
for c in ["apache_2_diagnosis", "apache_3j_diagnosis"]:
    if c in X.columns:
        X[c] = X[c].apply(lambda v: np.nan if pd.isna(v) else str(int(v)))
for c in X.select_dtypes(include=["object"]).columns:
    X[c] = X[c].astype("category")
cat_cols = list(X.select_dtypes(include=["category"]).columns)

num_cols = list(X.select_dtypes(include=[np.number]).columns)
miss_cols = [c for c in num_cols if X[c].isna().mean() > 0.01]
X_miss = X.copy()
for c in miss_cols:
    X_miss[c + "_missing"] = X[c].isna().astype(np.int8)

log(f"data {DATA}: {N} rows, {X.shape[1]} features ({len(cat_cols)} categorical), death rate {y.mean():.4f}, "
    f"{len(np.unique(hosp))} hospitals, APACHE IV prob available on {apache_ok.mean():.1%} of rows")


# ----------------------------------------------------------------------------- metrics
def calib_fit(y_, p_):
    """logistic recalibration y ~ a + s*logit(p). Returns (slope, intercept)."""
    if len(np.unique(y_)) < 2:
        return np.nan, np.nan
    lp = logit(np.clip(p_, 1e-6, 1 - 1e-6))
    A = np.column_stack([np.ones_like(lp), lp])
    b = np.array([0.0, 1.0])
    for _ in range(30):
        mu = expit(A @ b)
        W = mu * (1 - mu)
        g = A.T @ (y_ - mu)
        H = (A * W[:, None]).T @ A + 1e-8 * np.eye(2)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b[1], b[0]


def ece_fn(y_, p_, bins=10):
    order = np.argsort(p_)
    n = len(p_)
    tot = 0.0
    for idx in np.array_split(order, min(bins, n)):
        if len(idx):
            tot += len(idx) / n * abs(y_[idx].mean() - p_[idx].mean())
    return tot


def metrics(y_, p_):
    ok = len(np.unique(y_)) > 1
    s, a = calib_fit(y_, p_)
    return dict(AUROC=roc_auc_score(y_, p_) if ok else np.nan,
                AUPRC=average_precision_score(y_, p_) if ok else np.nan,
                Brier=brier_score_loss(y_, p_), Slope=s, Intercept=a, ECE=ece_fn(y_, p_))


def auroc(y_, p_):
    return roc_auc_score(y_, p_)


def auprc(y_, p_):
    return average_precision_score(y_, p_)


def holm(pvals):
    p = np.array(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_metrics(y_, p_, n_boot=None):
    n_boot = n_boot or N_BOOT
    n = len(y_)
    out = {k: [] for k in ["AUROC", "AUPRC", "Brier", "Slope", "Intercept", "ECE"]}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y_[i].min() == y_[i].max():
            continue
        m = metrics(y_[i], p_[i])
        for k in out:
            out[k].append(m[k])
    return {k: np.array(v) for k, v in out.items()}


def ci_str(est, arr):
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return f"{est:.4f} ({lo:.4f} - {hi:.4f})"


def boot_p(arr, null):
    arr = arr[~np.isnan(arr)]
    return max(1 / (len(arr) + 1), min(1.0, 2 * min((arr <= null).mean(), (arr >= null).mean())))


def cluster_delta(pa, pb, fn, base_idx=None, n_boot=None):
    """paired hospital-cluster bootstrap of fn(y,pa) - fn(y,pb)."""
    n_boot = n_boot or N_BOOT_GAP
    base = np.arange(N) if base_idx is None else base_idx
    h = hosp[base]
    uh = np.unique(h)
    groups = {u: base[h == u] for u in uh}
    est = fn(y[base], pa[base]) - fn(y[base], pb[base])
    d = []
    for _ in range(n_boot):
        samp = rng.choice(uh, len(uh), replace=True)
        idx = np.concatenate([groups[u] for u in samp])
        if y[idx].min() == y[idx].max():
            continue
        d.append(fn(y[idx], pa[idx]) - fn(y[idx], pb[idx]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return est, lo, hi, boot_p(d, 0.0)


# ----------------------------------------------------------------------------- model + CV
def fit_predict(Xtr, ytr, Xte):
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=SEED)
    m = lgb.LGBMClassifier(n_estimators=MAX_TREES, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                           cat_smooth=20, min_data_per_group=50, random_state=SEED, n_jobs=-1, verbose=-1)
    m.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, m.predict_proba(Xte)[:, 1]


def run_cv(Xdf, splits, name):
    oof = np.full(N, np.nan)
    rows = []
    for k, (tr, te) in enumerate(splits):
        _, p = fit_predict(Xdf.iloc[tr], y[tr], Xdf.iloc[te])
        oof[te] = p
        rows.append(dict(scheme=name, fold=k, n_test=len(te), n_hospitals_test=len(np.unique(hosp[te])),
                         **metrics(y[te], p)))
        log(f"{name} fold {k}: AUROC {rows[-1]['AUROC']:.4f}")
    return oof, pd.DataFrame(rows)


skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
gkf = list(GroupKFold(5).split(X, y, hosp))
p_rand, f_rand = run_cv(X, skf, "random")
p_hosp, f_hosp = run_cv(X, gkf, "hospital")
p_hmiss, f_hmiss = run_cv(X_miss, gkf, "hospital+missing_indicators")

folds = pd.concat([f_rand, f_hosp, f_hmiss])
folds.to_csv(f"{OUT}/cv_per_fold_metrics.csv", index=False)
summ = []
for name, f, p in [("random", f_rand, p_rand), ("hospital", f_hosp, p_hosp),
                   ("hospital+missing_indicators", f_hmiss, p_hmiss)]:
    row = {"scheme": name}
    for k in ["AUROC", "AUPRC", "Brier", "Slope", "Intercept", "ECE"]:
        row[k + "_mean_sd"] = f"{f[k].mean():.4f} +/- {f[k].std():.4f}"
    pooled = metrics(y, p)
    for k in ["AUROC", "AUPRC", "Brier", "Slope", "Intercept", "ECE"]:
        row[k + "_pooled"] = round(pooled[k], 4)
    summ.append(row)
pd.DataFrame(summ).to_csv(f"{OUT}/table1_cv_summary.csv", index=False)

# gap random vs hospital, and missing-indicator effect (hospital-cluster bootstrap)
log("cluster bootstraps: split gap + missingness")
gap_rows = []
for label, pa, pb in [("random minus hospital (LightGBM, no missing indicators)", p_rand, p_hosp),
                      ("with minus without missing indicators (hospital split)", p_hmiss, p_hosp)]:
    for mname, fn in [("AUROC", auroc), ("AUPRC", auprc)]:
        est, lo, hi, pv = cluster_delta(pa, pb, fn)
        gap_rows.append(dict(comparison=label, metric=mname, difference=round(est, 4),
                             CI95=f"({lo:.4f}, {hi:.4f})", p_value=round(pv, 4)))
pd.DataFrame(gap_rows).to_csv(f"{OUT}/gap_and_missingness_tests.csv", index=False)

# ----------------------------------------------------------------------------- APACHE IV comparison
log("APACHE IV comparison")
idx_ok = np.where(apache_ok)[0]
rows = []
for scheme, p in [("random", p_rand), ("hospital", p_hosp)]:
    m_model = metrics(y[idx_ok], p[idx_ok])
    m_apache = metrics(y[idx_ok], apache[idx_ok])
    row = dict(split=scheme, rows_total=N, rows_excluded_apache_missing=int((~apache_ok).sum()),
               rows_used=len(idx_ok), AUROC_model=round(m_model["AUROC"], 4), AUROC_APACHE_IV=round(m_apache["AUROC"], 4),
               AUPRC_model=round(m_model["AUPRC"], 4), AUPRC_APACHE_IV=round(m_apache["AUPRC"], 4),
               Brier_model=round(m_model["Brier"], 4), Brier_APACHE_IV=round(m_apache["Brier"], 4))
    for mname, fn in [("AUROC", auroc), ("AUPRC", auprc)]:
        est, lo, hi, pv = cluster_delta(p, apache, fn, base_idx=idx_ok)
        row[f"delta_{mname}_(model-APACHE)"] = f"{est:.4f} ({lo:.4f}, {hi:.4f}) p={pv:.4f}"
    rows.append(row)
pd.DataFrame(rows).to_csv(f"{OUT}/apache_comparison_overall.csv", index=False)

bands = ["<40", "40-65", "65-80", "80+"]
drows = []
for scheme, p in [("random", p_rand), ("hospital", p_hosp)]:
    for b in bands:
        idx = np.where((age_band.values == b) & apache_ok)[0]
        a_m, a_a = auroc(y[idx], p[idx]), auroc(y[idx], apache[idx])
        ds = []
        for _ in range(N_BOOT):
            i = idx[rng.integers(0, len(idx), len(idx))]
            if y[i].min() == y[i].max():
                continue
            ds.append(auroc(y[i], p[i]) - auroc(y[i], apache[i]))
        lo, hi = np.percentile(ds, [2.5, 97.5])
        drows.append(dict(split=scheme, age_band=b, n=len(idx), AUROC_model=round(a_m, 4), AUROC_APACHE_IV=round(a_a, 4),
                          delta=round(a_m - a_a, 4), CI_lo=round(lo, 4), CI_hi=round(hi, 4)))
delta_df = pd.DataFrame(drows)
delta_df.to_csv(f"{OUT}/apache_delta_by_age_band.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))
w = 0.38
for j, (scheme, col) in enumerate([("random", "#2a9d8f"), ("hospital", "#e76f51")]):
    d = delta_df[delta_df.split == scheme].set_index("age_band").loc[bands]
    ax.bar(np.arange(4) + (j - 0.5) * w, d["delta"], w, color=col, label=f"{scheme} split",
           yerr=[d["delta"] - d["CI_lo"], d["CI_hi"] - d["delta"]], capsize=4)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(bands)
ax.set_ylabel("AUROC difference (LightGBM minus APACHE IV)")
ax.set_title("Model vs APACHE IV by age band (rows with APACHE IV available), 95% CI")
ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/delta_auroc_vs_apache_by_age_band.png", dpi=200); plt.close()

# ----------------------------------------------------------------------------- subgroup tables with CIs + Holm
factors = {"gender": gender, "ethnicity_merged": eth_merged, "ethnicity_small_groups_raw": eth_small, "age_band": age_band}


def subgroup_table(p, scheme):
    rows, ps, ps_i = [], [], []
    for fac, series in factors.items():
        for g in pd.unique(series):
            if pd.isna(g):
                continue
            idx = np.where(series.values == g)[0]
            est = metrics(y[idx], p[idx])
            bt = boot_metrics(y[idx], p[idx])
            row = dict(split=scheme, factor=fac, subgroup=g, n=len(idx), deaths=int(y[idx].sum()),
                       low_n_flag=len(idx) < 500)
            for k in ["AUROC", "AUPRC", "Brier", "Slope", "Intercept", "ECE"]:
                row[k] = ci_str(est[k], bt[k])
            row["Slope_p_vs_1"] = boot_p(bt["Slope"], 1.0)
            row["Intercept_p_vs_0"] = boot_p(bt["Intercept"], 0.0)
            rows.append(row)
    t = pd.DataFrame(rows)
    fam = ~t["low_n_flag"]
    both = holm(np.concatenate([t.loc[fam, "Slope_p_vs_1"].values, t.loc[fam, "Intercept_p_vs_0"].values]))
    k = fam.sum()
    t["Slope_p_holm"] = np.nan
    t["Intercept_p_holm"] = np.nan
    t.loc[fam, "Slope_p_holm"] = both[:k]
    t.loc[fam, "Intercept_p_holm"] = both[k:]
    return t


for scheme, p in [("random", p_rand), ("hospital", p_hosp)]:
    log(f"subgroup bootstrap ({scheme})")
    subgroup_table(p, scheme).round(4).to_csv(f"{OUT}/subgroup_metrics_{scheme}_split.csv", index=False)

# ----------------------------------------------------------------------------- recalibration (hospital split)
log("recalibration tests (hospital split)")


def fit_offset(y_, lp_):
    if y_.mean() <= 0:
        return -8.0
    if y_.mean() >= 1:
        return 8.0
    return brentq(lambda b: expit(lp_ + b).mean() - y_.mean(), -8, 8)


lp_h = logit(np.clip(p_hosp, 1e-6, 1 - 1e-6))
rrows = []
for fac in ["gender", "ethnicity_merged", "age_band"]:
    series = factors[fac]
    for g in pd.unique(series):
        if pd.isna(g) or g == "Unknown":
            continue
        idx = np.where(series.values == g)[0]
        rest = np.where(series.values != g)[0]
        yg, pg, lpg = y[idx], p_hosp[idx], lp_h[idx]
        s_r, a_r = calib_fit(y[rest], p_hosp[rest])           # global recalibration, fitted on OTHER groups only
        p_glob = expit(a_r + s_r * lpg)
        n_splits = int(min(5, yg.sum(), (1 - yg).sum()))
        p_off = np.zeros(len(idx))
        if n_splits >= 2:                                      # group-specific intercept offset, cross-fitted
            for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(idx, yg):
                p_off[te] = expit(lpg[te] + fit_offset(yg[tr], lpg[tr]))
        else:
            p_off[:] = np.nan
        row = dict(factor=fac, subgroup=g, n=len(idx), deaths=int(yg.sum()))
        for name, pp in [("before", pg), ("global_recal", p_glob), ("group_offset_crossfit", p_off)]:
            if np.isnan(pp).any():
                continue
            m = metrics(yg, pp)
            row[f"{name}_Brier"] = round(m["Brier"], 5)
            row[f"{name}_Slope"] = round(m["Slope"], 3)
            row[f"{name}_Intercept"] = round(m["Intercept"], 3)
            if name != "before":
                d = (pp - yg) ** 2 - (pg - yg) ** 2
                bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
                lo, hi = np.percentile(bs, [2.5, 97.5])
                row[f"{name}_dBrier_vs_before"] = f"{d.mean():.5f} ({lo:.5f}, {hi:.5f})"
        rrows.append(row)
pd.DataFrame(rrows).to_csv(f"{OUT}/recalibration_tests_hospital_split.csv", index=False)

# ----------------------------------------------------------------------------- calibration plots (unweighted OOF)
log("calibration + SHAP plots")


def reliability(y_, p_, bins=10):
    order = np.argsort(p_)
    xs, ys = [], []
    for idx in np.array_split(order, min(bins, len(p_))):
        if len(idx):
            xs.append(p_[idx].mean()); ys.append(y_[idx].mean())
    return xs, ys


fig, ax = plt.subplots(figsize=(6, 6))
for lab, p, col in [("random split (OOF)", p_rand, "#2a9d8f"), ("hospital-held-out (OOF)", p_hosp, "#e76f51")]:
    xs, ys = reliability(y, p)
    ax.plot(xs, ys, "o-", color=col, label=lab)
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
ax.set_title("Calibration, unweighted LightGBM"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/calibration_curves_unweighted_overall.png", dpi=200); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
for ax, fac in zip(axes, ["gender", "ethnicity_merged", "age_band"]):
    series = factors[fac]
    for g in sorted(pd.unique(series)):
        idx = np.where(series.values == g)[0]
        if len(idx) < 300 or g == "Unknown":
            continue
        xs, ys = reliability(y[idx], p_hosp[idx], bins=5)
        ax.plot(xs, ys, "o-", label=f"{g} (n={len(idx)})")
    ax.plot([0, 1], [0, 1], "k--"); ax.set_title(f"{fac} (hospital-held-out OOF)")
    ax.set_xlabel("Predicted probability"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
axes[0].set_ylabel("Observed frequency")
plt.tight_layout(); plt.savefig(f"{OUT}/calibration_by_group_hospital_split.png", dpi=200); plt.close()

# ----------------------------------------------------------------------------- SHAP (final model, random 80/20 holdout)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
m_final, p_te = fit_predict(Xtr, ytr, Xte)
Xs = Xte.sample(min(N_SHAP, len(Xte)), random_state=SEED)
contrib = m_final.booster_.predict(Xs, pred_contrib=True)[:, :-1]   # SHAP values straight from LightGBM
imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(contrib).mean(0)}).sort_values("mean_abs_shap", ascending=False)
imp.head(15).to_csv(f"{OUT}/shap_top15_mean_abs.csv", index=False)
shap.summary_plot(contrib, Xs, max_display=15, show=False)
plt.title("SHAP, unweighted LightGBM (categorical features shown grey)")
plt.tight_layout(); plt.savefig(f"{OUT}/shap_summary_unweighted.png", dpi=200, bbox_inches="tight"); plt.close()

# ----------------------------------------------------------------------------- save predictions + run info
pd.DataFrame(dict(row=np.arange(N), hospital_id=hosp, y=y, apache_iv_prob=apache, p_random=p_rand,
                  p_hospital=p_hosp, p_hospital_missing_ind=p_hmiss, age_band=age_band.values, gender=gender.values,
                  ethnicity_raw=eth_raw.values, ethnicity_merged=eth_merged.values)).to_csv(f"{OUT}/oof_predictions.csv", index=False)

with open(f"{OUT}/run_info.txt", "w") as f:
    f.write(f"""data: {DATA}
rows {N}, features {X.shape[1]} (+{len(miss_cols)} missing-indicator columns in the missingness variant), death rate {y.mean():.4f}
hospitals {len(np.unique(hosp))}; APACHE IV prob available on {apache_ok.mean():.1%} of rows
model: UNWEIGHTED LightGBM, lr 0.05, leaves 31, early stopping on a 10% validation slice of each training fold
random = StratifiedKFold(5, shuffle, seed {SEED}); hospital = GroupKFold(5) on hospital_id
all metrics are pooled/per-fold OUT-OF-FOLD predictions; nothing is scored on training data
subgroup CIs: patient-level bootstrap ({N_BOOT}); split-gap, APACHE and missingness CIs: hospital-cluster bootstrap ({N_BOOT_GAP})
Holm correction applied within each split across slope/intercept tests of subgroups with n>=500
gender/ethnicity used as model features: {USE_PROTECTED}
versions: lightgbm {lgb.__version__}, shap {shap.__version__}, numpy {np.__version__}, pandas {pd.__version__}
""")

# ----------------------------------------------------------------------------- headline printout + zip
print("\n================ HEADLINE ================")
print(pd.read_csv(f"{OUT}/table1_cv_summary.csv")[["scheme", "AUROC_mean_sd", "AUPRC_mean_sd", "Brier_mean_sd", "ECE_mean_sd"]].to_string(index=False))
print("\n", pd.read_csv(f"{OUT}/gap_and_missingness_tests.csv").to_string(index=False))
print("\n", pd.read_csv(f"{OUT}/apache_comparison_overall.csv").T.to_string())
print("\n", delta_df.to_string(index=False))
print("\nTop SHAP features:", ", ".join(imp.head(8).feature))

zip_path = shutil.make_archive("/content/icu_study_results_v2" if os.path.isdir("/content") else os.path.join(OUT, "..", "icu_study_results_v2"), "zip", OUT)
print("\nFiles in", OUT)
for fn in sorted(os.listdir(OUT)):
    print(f"  {fn}  ({os.path.getsize(os.path.join(OUT, fn)) / 1024:.0f} KB)")
log(f"done. zip: {zip_path}")
try:
    from google.colab import files
    files.download(zip_path)
except Exception:
    pass
