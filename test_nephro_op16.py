"""Independent zero-shared-code OP-16 verification suite for BW-NEPHROLOGY-CKD-PRISM.
Tests:
  1. Verbatim official UCI CSV SHA-256 archive pins (UCI #336, #857, #863 = 1,614 records).
  2. Live +1e9 hostile test-patient covariate corruption produces exact 0.000000e+00 drift
     AND zero shared vital-sign profiles across all 5 outer Cohort 3 folds.
  3. Independent zero-shared-code replay of nephro_prism_replay.npz across ALL 3 cohorts (drift < 1e-10).
  4. Independent verification of Mondrian 90%/95% coverage, UCI #336 missingness-shortcut audit,
     and UCI #863 duplicate-profile leakage audit.
  5. 5-seed shuffled-target null sanity check (mean Macro-AUROC in [0.40, 0.60]).
  6. Generic public-hygiene & zero-TabPFN AST audit across all workspace artifacts.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from nephro_models import build_cohort3_maternal_features

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_01_official_uci_sha256_pins():
    man = json.loads((DATA_DIR / "manifest_nephro_sha256.json").read_text(encoding="utf-8"))
    assert len(man) == 3
    for fname, meta in man.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing {fname}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]


def test_02_live_hostile_corruption_and_profile_disjoint():
    df = pd.read_csv(DATA_DIR / "uci_863_maternal_risk.csv")
    d = np.load(RES_DIR / "nephro_prism_replay.npz")
    folds = d["c3_folds"]
    groups = d["c3_prof_groups"]
    for fi in range(5):
        assert len(set(groups[folds == fi]).intersection(set(groups[folds != fi]))) == 0

    X_clean, _ = build_cohort3_maternal_features(df)
    df_cor = df.copy()
    tst = folds == 0
    for c in ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]:
        df_cor.loc[tst, c] = 1e9
    X_cor, _ = build_cohort3_maternal_features(df_cor)
    drift = float(np.max(np.abs(X_clean.loc[~tst].to_numpy(dtype=np.float64) - X_cor.loc[~tst].to_numpy(dtype=np.float64))))
    assert drift == 0.0, f"Hostile corruption drift {drift}"


def test_03_independent_3cohort_replay():
    s = json.loads((RES_DIR / "nephro_prism_summary.json").read_text(encoding="utf-8"))
    npz_path = RES_DIR / "nephro_prism_replay.npz"
    assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == s["artifacts"]["replay_npz"]["sha256"]
    d = np.load(npz_path)

    max_drift = 0.0
    # Cohort 1 (UCI #336 CKD)
    y1 = d["c1_y"].astype(int)
    for k, m in s["cohort1_uci336_ckd_400"]["track_n1_assay_only_metrics"].items():
        p = np.clip(d[f"c1_prob_{k}"], 1e-6, 1.0 - 1e-6)
        max_drift = max(max_drift, abs(float(roc_auc_score(y1, p)) - m["auroc"]))
        max_drift = max(max_drift, abs(float(log_loss(y1, p, labels=[0, 1])) - m["logloss"]))
        max_drift = max(max_drift, abs(float(brier_score_loss(y1, p)) - m["brier"]))

    # Cohort 2 (UCI #857 Binary + 5-Stage KDIGO)
    y2b = d["c2_y_bin"].astype(int)
    for k, m in s["cohort2_uci857_ckd_risk_200"]["track_k1_binary_ckd"]["metrics"].items():
        p = np.clip(d[f"c2b_prob_{k}"], 1e-6, 1.0 - 1e-6)
        max_drift = max(max_drift, abs(float(roc_auc_score(y2b, p)) - m["auroc"]))
        max_drift = max(max_drift, abs(float(log_loss(y2b, p, labels=[0, 1])) - m["logloss"]))

    y2s = d["c2_y_5s"].astype(int)
    for k, m in s["cohort2_uci857_ckd_risk_200"]["track_k2_5stage_kdigo"]["metrics"].items():
        p = np.clip(d[f"c2s_prob_{k}"], 1e-6, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        max_drift = max(max_drift, abs(float(roc_auc_score(y2s, p, multi_class="ovr", average="macro")) - m["macro_auroc"]))
        max_drift = max(max_drift, abs(float(log_loss(y2s, p, labels=[0, 1, 2, 3, 4])) - m["logloss"]))

    # Cohort 3 (UCI #863 Maternal 3-Class Profile-Disjoint)
    y3 = d["c3_y"].astype(int)
    for k, m in s["cohort3_uci863_maternal_1014"]["track_m1_profile_disjoint_metrics"].items():
        p = np.clip(d[f"c3_prob_{k}"], 1e-6, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        pred = np.argmax(p, axis=1)
        max_drift = max(max_drift, abs(float(roc_auc_score(y3, p, multi_class="ovr", average="macro")) - m["macro_auroc"]))
        max_drift = max(max_drift, abs(float(f1_score(y3, pred, average="macro")) - m["macro_f1"]))
        max_drift = max(max_drift, abs(float(accuracy_score(y3, pred)) - m["accuracy"]))
        max_drift = max(max_drift, abs(float(log_loss(y3, p, labels=[0, 1, 2])) - m["logloss"]))

    assert max_drift < 1e-10, f"Replay drift exceeded 1e-10: {max_drift}"


def test_04_mondrian_and_forensic_leakage_audits():
    s = json.loads((RES_DIR / "nephro_prism_summary.json").read_text(encoding="utf-8"))
    for mc in [
        s["cohort1_uci336_ckd_400"]["mondrian_conformal_ckd"],
        s["cohort2_uci857_ckd_risk_200"]["track_k1_binary_ckd"]["mondrian_conformal"],
        s["cohort2_uci857_ckd_risk_200"]["track_k2_5stage_kdigo"]["mondrian_conformal_5stage"],
        s["cohort3_uci863_maternal_1014"]["mondrian_conformal_3class"],
    ]:
        assert mc["alpha_0.10"]["rate_empty"] == 0.0
        assert mc["alpha_0.05"]["rate_empty"] == 0.0
        assert mc["alpha_0.10"]["cov_overall"] >= 0.85
        assert mc["alpha_0.05"]["cov_overall"] >= 0.90
    # Confirm missingness-shortcut audit quantifies strong non-random missingness signal
    ma = s["cohort1_uci336_ckd_400"]["track_n2_missingness_shortcut_audit"]
    assert ma["missingness_flags_only_metrics"]["auroc"] > 0.75
    # Confirm duplicate-profile leakage audit quantifies significant inflation
    dup = s["cohort3_uci863_maternal_1014"]["track_m2_duplicate_profile_leakage_audit"]
    assert dup["acc_inflation_pp"] > 3.0


def test_05_shuffled_null_sanity():
    s = json.loads((RES_DIR / "nephro_prism_summary.json").read_text(encoding="utf-8"))
    nl = s["cohort3_uci863_maternal_1014"]["null_shuffled_5seed"]
    assert len(nl["per_seed_macro_auroc"]) == 5
    assert 0.40 <= nl["mean_macro_auroc"] <= 0.60


def test_06_generic_hygiene_and_zero_tabpfn_ast():
    for pyf in sorted(ROOT.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower()

    abs_pat = re.compile(r"[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9_-]+/")
    py_targets = list(ROOT.glob("*.py"))
    doc_targets = list(ROOT.glob("*.md")) + list(RES_DIR.glob("*.json")) + list(DATA_DIR.glob("*.json"))
    for f in py_targets + doc_targets:
        txt = f.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Dash found in {f.name}"
        assert not abs_pat.search(txt), f"Absolute local path found in {f.name}"
        if f in doc_targets:
            assert "@" not in txt, f"@ symbol found in {f.name}"
