"""BW-NEPHROLOGY-CKD-PRISM: Multi-Cohort Official UCI Clinical Nephrology & Maternal-Renal
Safety Suite across ALL 3 Official Verbatim UCI Cohorts (1,614 Clinical Records):
  - Cohort 1: UCI #336 Chronic Kidney Disease (400 pts; trailing tab target cleaned)
      * Track N1 (Strict Assay-Only Imputed Protocol, ZERO missingness flags, inside-fold
        median imputation before GBDTs so trees cannot exploit 5.24x missingness disparity!).
      * Track N2 (Missingness-Shortcut Audit: quantifying AUROC from missingness flags ALONE
        with zero lab values vs Assay-Only vs Native-Missing!).
      * Live +1e9 hostile corruption drift = 0.000000e+00; 5-seed shuffled null; Mondrian 90%/95%.
  - Cohort 2: UCI #857 Risk Factor Prediction of CKD (200 pts; Excel-date corruptions
      '1-Jan'/'2-Feb'/'3-Mar'/'20-Dec' & interval midpoints parsed; `class/affected/stage/grf`
      STRICTLY stripped from inputs -> Track K1 Binary CKD + Track K2 5-Stage KDIGO s1..s5!).
  - Cohort 3: UCI #863 Maternal Health Risk (1,014 visits / 416 unique vital-sign profiles,
      3-Class Low/Mid/High):
      * Track M1 (Primary Honest Headline): Strict Profile-Disjoint StratifiedGroupKFold(5)
        (ZERO shared vital-sign profiles across folds!), strictly patient-local maternal
        hemodynamic indices (MAP, Pulse Pressure, Shock Index, Modified Shock Index, MEOWS
        clinical baseline), 5 orthogonal families incl. RTX 4060 Renal_ResMLP, 3-class Mondrian.
      * Track M2 (Profile-Duplicate Leakage Audit): quantifying naive row-CV vs profile-disjoint
        Macro-F1 & Accuracy inflation across the 59.0% repeated vital-sign profiles!

Strict zero-leakage; 0 TabPFN weights; $0.00 cloud spend; single-threaded CPU GBDTs + RTX 4060 GPU.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from nephro_models import (
    DEVICE,
    apply_simplex_binary,
    apply_simplex_multiclass,
    binary_metrics,
    build_cohort1_ckd336_features,
    build_cohort2_ckd857_features,
    build_cohort3_maternal_features,
    fit_predict_family,
    fit_simplex_binary,
    fit_simplex_multiclass,
    mondrian_binary_oof,
    mondrian_multiclass_oof,
    multiclass_metrics,
    paired_wilcoxon_nll_binary,
    paired_wilcoxon_nll_multiclass,
    set_all_seeds,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"

UCI_URLS = {
    "uci_336_ckd.csv": "https://archive.ics.uci.edu/static/public/336/data.csv",
    "uci_857_ckd_risk.csv": "https://archive.ics.uci.edu/static/public/857/data.csv",
    "uci_863_maternal_risk.csv": "https://archive.ics.uci.edu/static/public/863/data.csv",
}
FAMILIES = ["B0_LogReg_L2", "F1_LightGBM", "F2_CatBoost", "F3_XGBoost", "F4_Renal_ResMLP"]


def ensure_data_and_verify_pins() -> Dict[str, dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    man_path = DATA_DIR / "manifest_nephro_sha256.json"
    pinned = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    out = {}
    for fname, url in UCI_URLS.items():
        p = DATA_DIR / fname
        if not p.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                p.write_bytes(r.read())
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if fname in pinned:
            assert sha == pinned[fname]["sha256"], f"SHA-256 mismatch on {fname}"
        out[fname] = {"source_url": url, "bytes": len(raw), "sha256": sha}
    if not man_path.exists():
        man_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_binary_suite(
    X_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    ablation_drops: Dict[str, List[str]],
    impute_for_trees: bool = False,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    n = len(y)
    X_all = X_df.to_numpy(dtype=np.float64)
    preds = {f: np.zeros(n, dtype=np.float64) for f in FAMILIES}
    for nm in list(ablation_drops.keys()) + ["Abl_NoNeural", "Abl_EqualAvg", "BW_NEPHRO_PRISM"]:
        preds[nm] = np.zeros(n, dtype=np.float64)

    w_folds = []
    for fi in sorted(np.unique(folds).tolist()):
        tr_idx = np.where(folds != fi)[0]
        va_idx = np.where(folds == fi)[0]
        X_tr, y_tr, X_va = X_all[tr_idx], y[tr_idx], X_all[va_idx]

        in_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 100 + fi)
        in_oof = {f: np.zeros(len(tr_idx), dtype=np.float64) for f in FAMILIES}
        for ii, (itr, iva) in enumerate(in_skf.split(X_tr, y_tr)):
            for fam in FAMILIES:
                in_oof[fam][iva] = fit_predict_family(
                    fam, X_tr[itr], y_tr[itr], X_tr[iva], n_classes=2, seed=seed + 10 * fi + ii, impute_for_trees=impute_for_trees
                )

        w_all, t_all, b_all = fit_simplex_binary([in_oof[f] for f in FAMILIES], y_tr)
        w_nn, t_nn, b_nn = fit_simplex_binary([in_oof[f] for f in FAMILIES[:4]], y_tr)
        w_folds.append(w_all)

        va_fam = []
        for fam in FAMILIES:
            pv = fit_predict_family(fam, X_tr, y_tr, X_va, n_classes=2, seed=seed + fi, impute_for_trees=impute_for_trees)
            preds[fam][va_idx] = pv
            va_fam.append(pv)
        preds["Abl_EqualAvg"][va_idx] = np.mean(va_fam, axis=0)
        preds["Abl_NoNeural"][va_idx] = apply_simplex_binary(va_fam[:4], w_nn, t_nn, b_nn)
        preds["BW_NEPHRO_PRISM"][va_idx] = apply_simplex_binary(va_fam, w_all, t_all, b_all)

        for aname, drop_cols in ablation_drops.items():
            keep = [c for c in X_df.columns if c not in drop_cols]
            preds[aname][va_idx] = fit_predict_family(
                "F1_LightGBM", X_df[keep].iloc[tr_idx].to_numpy(dtype=np.float64), y_tr,
                X_df[keep].iloc[va_idx].to_numpy(dtype=np.float64), n_classes=2, seed=seed + fi, impute_for_trees=impute_for_trees
            )

    mean_w = {f: float(np.mean([wf[i] for wf in w_folds])) for i, f in enumerate(FAMILIES)}
    return preds, mean_w


def run_multiclass_suite(
    X_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    n_classes: int,
    ablation_drops: Dict[str, List[str]],
    clinical_score_cols: Dict[str, str],
    groups: np.ndarray | None = None,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    n = len(y)
    X_all = X_df.to_numpy(dtype=np.float64)
    preds = {f: np.zeros((n, n_classes), dtype=np.float64) for f in FAMILIES}
    for nm in list(clinical_score_cols.keys()) + list(ablation_drops.keys()) + ["Abl_NoNeural", "Abl_EqualAvg", "BW_NEPHRO_PRISM"]:
        preds[nm] = np.zeros((n, n_classes), dtype=np.float64)

    w_folds = []
    for fi in sorted(np.unique(folds).tolist()):
        tr_idx = np.where(folds != fi)[0]
        va_idx = np.where(folds == fi)[0]
        X_tr, y_tr, X_va = X_all[tr_idx], y[tr_idx], X_all[va_idx]

        for cname, col in clinical_score_cols.items():
            s_tr = X_df[col].iloc[tr_idx].to_numpy(dtype=np.float64).reshape(-1, 1)
            s_va = X_df[col].iloc[va_idx].to_numpy(dtype=np.float64).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(s_tr, y_tr)
            preds[cname][va_idx] = np.clip(lr.predict_proba(s_va), 1e-6, 1.0 - 1e-6)

        if groups is not None:
            in_splitter = StratifiedGroupKFold(n_splits=4)
            in_splits = list(in_splitter.split(X_tr, y_tr, groups[tr_idx]))
        else:
            in_splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 200 + fi)
            in_splits = list(in_splitter.split(X_tr, y_tr))

        in_oof = {f: np.zeros((len(tr_idx), n_classes), dtype=np.float64) for f in FAMILIES}
        for ii, (itr, iva) in enumerate(in_splits):
            for fam in FAMILIES:
                in_oof[fam][iva] = fit_predict_family(
                    fam, X_tr[itr], y_tr[itr], X_tr[iva], n_classes=n_classes, seed=seed + 10 * fi + ii
                )

        w_all, t_all = fit_simplex_multiclass([in_oof[f] for f in FAMILIES], y_tr)
        w_nn, t_nn = fit_simplex_multiclass([in_oof[f] for f in FAMILIES[:4]], y_tr)
        w_folds.append(w_all)

        va_fam = []
        for fam in FAMILIES:
            pv = fit_predict_family(fam, X_tr, y_tr, X_va, n_classes=n_classes, seed=seed + fi)
            preds[fam][va_idx] = pv
            va_fam.append(pv)
        preds["Abl_EqualAvg"][va_idx] = np.mean(va_fam, axis=0)
        preds["Abl_NoNeural"][va_idx] = apply_simplex_multiclass(va_fam[:4], w_nn, t_nn)
        preds["BW_NEPHRO_PRISM"][va_idx] = apply_simplex_multiclass(va_fam, w_all, t_all)

        for aname, drop_cols in ablation_drops.items():
            keep = [c for c in X_df.columns if c not in drop_cols]
            preds[aname][va_idx] = fit_predict_family(
                "F1_LightGBM", X_df[keep].iloc[tr_idx].to_numpy(dtype=np.float64), y_tr,
                X_df[keep].iloc[va_idx].to_numpy(dtype=np.float64), n_classes=n_classes, seed=seed + fi
            )

    mean_w = {f: float(np.mean([wf[i] for wf in w_folds])) for i, f in enumerate(FAMILIES)}
    return preds, mean_w


def hostile_corruption_drift_check(df_mat: pd.DataFrame, folds: np.ndarray) -> float:
    X_clean, _ = build_cohort3_maternal_features(df_mat)
    df_cor = df_mat.copy()
    tst = folds == 0
    for c in ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]:
        df_cor.loc[tst, c] = 1e9
    X_cor, _ = build_cohort3_maternal_features(df_cor)
    a = X_clean.loc[~tst].to_numpy(dtype=np.float64)
    b = X_cor.loc[~tst].to_numpy(dtype=np.float64)
    return float(np.max(np.abs(a - b)))


def run_all() -> None:
    t0 = time.time()
    set_all_seeds(42)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    man = ensure_data_and_verify_pins()
    print(f"[BW-NEPHROLOGY-CKD-PRISM] Device={DEVICE} | Verified 3 official UCI CSVs")

    # =========================================================================
    # COHORT 1: UCI #336 Chronic Kidney Disease (N = 400)
    # =========================================================================
    df336 = pd.read_csv(DATA_DIR / "uci_336_ckd.csv")
    y336 = (df336["class"].astype(str).str.strip() == "ckd").astype(int).to_numpy()
    X336_assay, X336_miss, ckd336_renal_cols = build_cohort1_ckd336_features(df336)

    skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f336 = np.zeros(len(y336), dtype=int)
    for fi, (_, va) in enumerate(skf1.split(X336_assay, y336)):
        f336[va] = fi

    print(f"[Cohort 1 UCI #336 CKD] N={len(y336)}, CKD={y336.sum()}, Feats={X336_assay.shape[1]}")
    # Track N1: Strict Assay-Only Imputed Protocol (impute_for_trees=True -> ZERO missing-split shortcuts!)
    c1_preds, c1_w = run_binary_suite(
        X336_assay, y336, f336, ablation_drops={"Abl_NoRenalIndices": ckd336_renal_cols}, impute_for_trees=True, seed=42
    )
    c1_metrics = {k: binary_metrics(y336, p) for k, p in c1_preds.items()}
    c1_tests = {k: paired_wilcoxon_nll_binary(y336, c1_preds["BW_NEPHRO_PRISM"], p) for k, p in c1_preds.items() if k != "BW_NEPHRO_PRISM"}
    c1_mc = {
        "alpha_0.10": mondrian_binary_oof(y336, c1_preds["BW_NEPHRO_PRISM"], f336, 0.10),
        "alpha_0.05": mondrian_binary_oof(y336, c1_preds["BW_NEPHRO_PRISM"], f336, 0.05),
    }

    # Track N2: Missingness-Shortcut Leakage Audit (Zero lab values -> missingness flags ONLY!)
    p_miss_only = np.zeros(len(y336), dtype=np.float64)
    p_native_miss = np.zeros(len(y336), dtype=np.float64)
    for fi in range(5):
        tr, va = f336 != fi, f336 == fi
        p_miss_only[va] = fit_predict_family(
            "F1_LightGBM", X336_miss.to_numpy(dtype=np.float64)[tr], y336[tr],
            X336_miss.to_numpy(dtype=np.float64)[va], n_classes=2, seed=42 + fi, impute_for_trees=False
        )
        p_native_miss[va] = fit_predict_family(
            "F1_LightGBM", X336_assay.to_numpy(dtype=np.float64)[tr], y336[tr],
            X336_assay.to_numpy(dtype=np.float64)[va], n_classes=2, seed=42 + fi, impute_for_trees=False
        )
    c1_miss_audit = {
        "ckd_mean_missing_cols": float(X336_miss.loc[y336 == 1, "n_missing_total"].mean()),
        "notckd_mean_missing_cols": float(X336_miss.loc[y336 == 0, "n_missing_total"].mean()),
        "missingness_ratio_ckd_vs_notckd": float(
            X336_miss.loc[y336 == 1, "n_missing_total"].mean() / max(X336_miss.loc[y336 == 0, "n_missing_total"].mean(), 1e-6)
        ),
        "missingness_flags_only_metrics": binary_metrics(y336, p_miss_only),
        "native_missing_lgb_metrics": binary_metrics(y336, p_native_miss),
    }
    print(f"  -> C1 PRISM Assay-Only AUROC={c1_metrics['BW_NEPHRO_PRISM']['auroc']:.4f}, Acc={c1_metrics['BW_NEPHRO_PRISM']['accuracy']*100:.2f}%, LL={c1_metrics['BW_NEPHRO_PRISM']['logloss']:.4f} | Miss-Flags-Only AUROC={c1_miss_audit['missingness_flags_only_metrics']['auroc']:.4f}")

    # =========================================================================
    # COHORT 2: UCI #857 CKD Risk Factor (N = 200; Excel-date fixed; grf/stage/affected stripped)
    # =========================================================================
    df857 = pd.read_csv(DATA_DIR / "uci_857_ckd_risk.csv")
    X857, ckd857_renal_cols = build_cohort2_ckd857_features(df857)
    y857_bin = (df857["class"].astype(str).str.strip() == "ckd").astype(int).to_numpy()
    stage_map = {"s1": 0, "s2": 1, "s3": 2, "s4": 3, "s5": 4}
    y857_5s = df857["stage"].astype(str).str.strip().map(stage_map).astype(int).to_numpy()

    skf2b = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f857_bin = np.zeros(len(y857_bin), dtype=int)
    for fi, (_, va) in enumerate(skf2b.split(X857, y857_bin)):
        f857_bin[va] = fi

    skf2s = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f857_5s = np.zeros(len(y857_5s), dtype=int)
    for fi, (_, va) in enumerate(skf2s.split(X857, y857_5s)):
        f857_5s[va] = fi

    print(f"[Cohort 2 UCI #857 CKD Risk] N={len(df857)}, CKD={y857_bin.sum()}, Stages={np.bincount(y857_5s).tolist()}, Feats={X857.shape[1]}")
    c2b_preds, c2b_w = run_binary_suite(X857, y857_bin, f857_bin, ablation_drops={"Abl_NoRenalIndices": ckd857_renal_cols}, seed=42)
    c2b_metrics = {k: binary_metrics(y857_bin, p) for k, p in c2b_preds.items()}
    c2b_mc = {
        "alpha_0.10": mondrian_binary_oof(y857_bin, c2b_preds["BW_NEPHRO_PRISM"], f857_bin, 0.10),
        "alpha_0.05": mondrian_binary_oof(y857_bin, c2b_preds["BW_NEPHRO_PRISM"], f857_bin, 0.05),
    }

    c2s_preds, c2s_w = run_multiclass_suite(
        X857, y857_5s, f857_5s, n_classes=5, ablation_drops={"Abl_NoRenalIndices": ckd857_renal_cols}, clinical_score_cols={}, seed=42
    )
    c2s_metrics = {k: multiclass_metrics(y857_5s, p, 5) for k, p in c2s_preds.items()}
    c2s_tests = {k: paired_wilcoxon_nll_multiclass(y857_5s, c2s_preds["BW_NEPHRO_PRISM"], p) for k, p in c2s_preds.items() if k != "BW_NEPHRO_PRISM"}
    c2s_mc = {
        "alpha_0.10": mondrian_multiclass_oof(y857_5s, c2s_preds["BW_NEPHRO_PRISM"], f857_5s, 5, 0.10),
        "alpha_0.05": mondrian_multiclass_oof(y857_5s, c2s_preds["BW_NEPHRO_PRISM"], f857_5s, 5, 0.05),
    }
    print(f"  -> C2 Bin PRISM AUROC={c2b_metrics['BW_NEPHRO_PRISM']['auroc']:.4f}, Acc={c2b_metrics['BW_NEPHRO_PRISM']['accuracy']*100:.2f}% | 5-Stage KDIGO MAUC={c2s_metrics['BW_NEPHRO_PRISM']['macro_auroc']:.4f}, MF1={c2s_metrics['BW_NEPHRO_PRISM']['macro_f1']:.4f}, LL={c2s_metrics['BW_NEPHRO_PRISM']['logloss']:.4f}")

    # =========================================================================
    # COHORT 3: UCI #863 Maternal Health Risk (N = 1,014 Visits / 416 Disjoint Profiles)
    # =========================================================================
    df863 = pd.read_csv(DATA_DIR / "uci_863_maternal_risk.csv")
    X863, mat_hemo_cols = build_cohort3_maternal_features(df863)
    risk_map = {"low risk": 0, "mid risk": 1, "high risk": 2}
    y863 = df863["RiskLevel"].astype(str).str.strip().str.lower().map(risk_map).astype(int).to_numpy()
    prof_keys = df863[["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]].astype(str).agg("|".join, axis=1)
    prof_groups = pd.factorize(prof_keys)[0]
    n_unique_prof = int(len(np.unique(prof_groups)))

    sgkf = StratifiedGroupKFold(n_splits=5)
    f863_disj = np.zeros(len(y863), dtype=int)
    for fi, (_, va) in enumerate(sgkf.split(X863, y863, prof_groups)):
        f863_disj[va] = fi
    # Verify 0 shared profiles across all 5 outer folds
    for fi in range(5):
        assert len(set(prof_groups[f863_disj == fi]).intersection(set(prof_groups[f863_disj != fi]))) == 0

    c3_drift = hostile_corruption_drift_check(df863, f863_disj)
    print(f"[Cohort 3 UCI #863 Maternal] N={len(df863)}, UniqueProfiles={n_unique_prof}, Classes={np.bincount(y863).tolist()}, Feats={X863.shape[1]}, Drift={c3_drift:.1e}")
    c3_preds, c3_w = run_multiclass_suite(
        X863,
        y863,
        f863_disj,
        n_classes=3,
        ablation_drops={"Abl_NoMaternalHemo": mat_hemo_cols},
        clinical_score_cols={"Clinical_MEOWS_Proxy": "meows_clinical_proxy"},
        groups=prof_groups,
        seed=42,
    )
    c3_metrics = {k: multiclass_metrics(y863, p, 3) for k, p in c3_preds.items()}
    c3_tests = {k: paired_wilcoxon_nll_multiclass(y863, c3_preds["BW_NEPHRO_PRISM"], p) for k, p in c3_preds.items() if k != "BW_NEPHRO_PRISM"}
    c3_mc = {
        "alpha_0.10": mondrian_multiclass_oof(y863, c3_preds["BW_NEPHRO_PRISM"], f863_disj, 3, 0.10),
        "alpha_0.05": mondrian_multiclass_oof(y863, c3_preds["BW_NEPHRO_PRISM"], f863_disj, 3, 0.05),
    }

    # Track M2: Profile-Duplicate Leakage Audit (Naive Row StratifiedKFold vs Profile-Disjoint)
    skf_naive = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_naive_lgb = np.zeros((len(y863), 3), dtype=np.float64)
    X863_np = X863.to_numpy(dtype=np.float64)
    for fi, (tr, va) in enumerate(skf_naive.split(X863_np, y863)):
        p_naive_lgb[va] = fit_predict_family("F1_LightGBM", X863_np[tr], y863[tr], X863_np[va], n_classes=3, seed=42 + fi)
    naive_m = multiclass_metrics(y863, p_naive_lgb, 3)
    c3_dup_audit = {
        "total_visits": int(len(y863)),
        "unique_vital_profiles": n_unique_prof,
        "repeated_visit_pct": float((1.0 - n_unique_prof / len(y863)) * 100.0),
        "naive_row_cv_lgb": naive_m,
        "honest_profile_disjoint_lgb": c3_metrics["F1_LightGBM"],
        "acc_inflation_pp": float((naive_m["accuracy"] - c3_metrics["F1_LightGBM"]["accuracy"]) * 100.0),
        "macro_f1_inflation_pp": float((naive_m["macro_f1"] - c3_metrics["F1_LightGBM"]["macro_f1"]) * 100.0),
        "macro_auroc_inflation_pp": float((naive_m["macro_auroc"] - c3_metrics["F1_LightGBM"]["macro_auroc"]) * 100.0),
    }

    # 5-Seed Shuffled-Target Null on Cohort 3 (Profile-Disjoint)
    null_aucs = {}
    for sd in range(100, 105):
        rng = np.random.default_rng(sd)
        y_shuf = rng.permutation(y863)
        p_null = np.zeros((len(y863), 3), dtype=np.float64)
        for fi in range(5):
            tr, va = f863_disj != fi, f863_disj == fi
            p_null[va] = fit_predict_family("F1_LightGBM", X863_np[tr], y_shuf[tr], X863_np[va], n_classes=3, seed=sd + fi)
        null_aucs[f"seed_{sd}"] = float(roc_auc_score(y_shuf, p_null, multi_class="ovr", average="macro"))
    c3_null = {
        "per_seed_macro_auroc": null_aucs,
        "mean_macro_auroc": float(np.mean(list(null_aucs.values()))),
        "std_macro_auroc": float(np.std(list(null_aucs.values()))),
    }
    print(f"  -> C3 Maternal Disjoint PRISM MAUC={c3_metrics['BW_NEPHRO_PRISM']['macro_auroc']:.4f}, MF1={c3_metrics['BW_NEPHRO_PRISM']['macro_f1']:.4f}, Acc={c3_metrics['BW_NEPHRO_PRISM']['accuracy']*100:.2f}%, LL={c3_metrics['BW_NEPHRO_PRISM']['logloss']:.4f} | Naive Row Inflation=+{c3_dup_audit['acc_inflation_pp']:.2f} pp Acc | Null={c3_null['mean_macro_auroc']:.4f}")

    # Persist Deterministic Replay NPZ + Summary JSON
    npz_dict = {
        "c1_y": y336, "c1_folds": f336, "c1_miss_only": p_miss_only, "c1_native_miss": p_native_miss,
        "c2_y_bin": y857_bin, "c2_f_bin": f857_bin, "c2_y_5s": y857_5s, "c2_f_5s": f857_5s,
        "c3_y": y863, "c3_folds": f863_disj, "c3_prof_groups": prof_groups, "c3_naive_lgb": p_naive_lgb,
    }
    for k, p in c1_preds.items():
        npz_dict[f"c1_prob_{k}"] = p
    for k, p in c2b_preds.items():
        npz_dict[f"c2b_prob_{k}"] = p
    for k, p in c2s_preds.items():
        npz_dict[f"c2s_prob_{k}"] = p
    for k, p in c3_preds.items():
        npz_dict[f"c3_prob_{k}"] = p

    replay_path = RES_DIR / "nephro_prism_replay.npz"
    np.savez_compressed(replay_path, **npz_dict)
    replay_sha = hashlib.sha256(replay_path.read_bytes()).hexdigest()

    summary = {
        "benchmark_id": "nephrology-ckd-uci",
        "device": str(DEVICE),
        "runtime_sec": round(time.time() - t0, 2),
        "total_clinical_records": int(len(df336) + len(df857) + len(df863)),
        "data_manifest": man,
        "cohort1_uci336_ckd_400": {
            "n_patients": int(len(y336)),
            "n_ckd": int(y336.sum()),
            "n_features": int(X336_assay.shape[1]),
            "mean_simplex_weights": c1_w,
            "track_n1_assay_only_metrics": c1_metrics,
            "paired_wilcoxon_nll_vs_prism": c1_tests,
            "mondrian_conformal_ckd": c1_mc,
            "track_n2_missingness_shortcut_audit": c1_miss_audit,
        },
        "cohort2_uci857_ckd_risk_200": {
            "n_patients": int(len(df857)),
            "n_ckd": int(y857_bin.sum()),
            "stage_counts": {f"s{i+1}": int((y857_5s == i).sum()) for i in range(5)},
            "n_features": int(X857.shape[1]),
            "track_k1_binary_ckd": {
                "mean_simplex_weights": c2b_w,
                "metrics": c2b_metrics,
                "mondrian_conformal": c2b_mc,
            },
            "track_k2_5stage_kdigo": {
                "mean_simplex_weights": c2s_w,
                "metrics": c2s_metrics,
                "paired_wilcoxon_nll_vs_prism": c2s_tests,
                "mondrian_conformal_5stage": c2s_mc,
            },
        },
        "cohort3_uci863_maternal_1014": {
            "n_visits": int(len(df863)),
            "n_unique_profiles": n_unique_prof,
            "class_counts": {"low": int((y863 == 0).sum()), "mid": int((y863 == 1).sum()), "high": int((y863 == 2).sum())},
            "n_features": int(X863.shape[1]),
            "hostile_test_corruption_drift": c3_drift,
            "mean_simplex_weights": c3_w,
            "track_m1_profile_disjoint_metrics": c3_metrics,
            "paired_wilcoxon_nll_vs_prism": c3_tests,
            "mondrian_conformal_3class": c3_mc,
            "track_m2_duplicate_profile_leakage_audit": c3_dup_audit,
            "null_shuffled_5seed": c3_null,
        },
        "artifacts": {
            "replay_npz": {
                "path": "results/nephro_prism_replay.npz",
                "bytes": int(replay_path.stat().st_size),
                "sha256": replay_sha,
            }
        },
    }
    sum_path = RES_DIR / "nephro_prism_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved summary ({sum_path.stat().st_size:,} B) & replay ({replay_path.stat().st_size:,} B) in {summary['runtime_sec']:.1f}s")


if __name__ == "__main__":
    run_all()
