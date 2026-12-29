"""BW-NEPHROLOGY-CKD-PRISM: Reusable strictly patient-local renal biochemistry &
maternal-hemodynamic feature engineering, Excel-corrupted interval parser for UCI #857,
RTX 4060 PyTorch Renal_ResMLP, 5-family orthogonal learners, nested NLL logit simplex
stacking, DeLong AUROC, Wilcoxon NLL, and Mondrian Conformal Nephrology/Maternal Triage.

Strict zero-leakage guarantees:
- Every engineered feature on patient i depends SOLELY on patient i's record.
- Zero TabPFN weights; deterministic single-threaded CPU GBDTs (n_jobs=1, thread_count=1).
- Zero absolute local paths; zero em/en dashes; zero @ symbols in non-decorator text.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit, softmax
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_all_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Cohort 1: UCI #336 Chronic Kidney Disease (400 pts) -- Pure Assay Features
# ---------------------------------------------------------------------------
def build_cohort1_ckd336_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Returns (X_assay_pure, X_missing_flags_only, renal_index_cols).
    X_assay_pure contains ONLY clinical lab/vital/urinalysis measurements & patient-local
    renal biochemistry ratios (NO missingness indicator flags!).
    """
    df = df_raw.copy()
    num_cols = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan, "": np.nan}), errors="coerce")

    def _bin_col(col: str, pos_val: str) -> pd.Series:
        s = df[col].astype(str).str.strip().str.lower()
        return s.map({pos_val: 1.0}).where(s.isin([pos_val, "normal", "notpresent", "no", "good"]), np.nan).fillna(
            s.map({"normal": 0.0, "notpresent": 0.0, "no": 0.0, "good": 0.0})
        )

    out = pd.DataFrame(index=df.index)
    for c in num_cols:
        out[c] = df[c]
    for c in ["bgr", "bu", "sc", "wbcc"]:
        out[f"log_{c}"] = np.log1p(np.clip(df[c], 0.0, None))

    out["rbc_abn"] = _bin_col("rbc", "abnormal")
    out["pc_abn"] = _bin_col("pc", "abnormal")
    out["pcc_pres"] = _bin_col("pcc", "present")
    out["ba_pres"] = _bin_col("ba", "present")
    out["htn"] = _bin_col("htn", "yes")
    out["dm"] = _bin_col("dm", "yes")
    out["cad"] = _bin_col("cad", "yes")
    out["appet_poor"] = _bin_col("appet", "poor")
    out["pe_edema"] = _bin_col("pe", "yes")
    out["ane_anemia"] = _bin_col("ane", "yes")

    # Strictly patient-local renal biochemistry & cardiorenal indices
    sc = np.clip(df["sc"], 0.2, None)
    bu = np.clip(df["bu"], 1.0, None)
    hemo = np.clip(df["hemo"], 3.0, None)
    sod = np.clip(df["sod"], 100.0, None)
    pot = np.clip(df["pot"], 1.5, None)
    age = np.clip(df["age"], 1.0, None)

    out["bun_creatinine_ratio"] = bu / sc
    out["log_bun_sc"] = np.log1p(bu / sc)
    out["anemia_renal_index"] = hemo / sc
    out["log_anemia_renal"] = np.log1p(hemo / sc)
    out["egfr_unisex_proxy"] = 142.0 * ((sc / 0.8) ** -1.200) * (0.9938 ** age)
    out["log_egfr_proxy"] = np.log1p(np.clip(out["egfr_unisex_proxy"], 0.0, None))
    out["na_k_ratio"] = sod / pot
    out["urine_al_x_su"] = df["al"] * df["su"]
    out["urine_sg_deficit"] = 1.025 - df["sg"]
    out["renal_comorb_triad"] = out["htn"].fillna(0.0) + out["dm"].fillna(0.0) + out["ane_anemia"].fillna(0.0) + out["pe_edema"].fillna(0.0)

    renal_cols = [
        "bun_creatinine_ratio", "log_bun_sc", "anemia_renal_index", "log_anemia_renal",
        "egfr_unisex_proxy", "log_egfr_proxy", "na_k_ratio", "urine_al_x_su",
        "urine_sg_deficit", "renal_comorb_triad",
    ]

    # Missingness-flags-only matrix for explicit protocol-shortcut audit
    all_feat_cols = [c for c in df.columns if c != "class"]
    miss = pd.DataFrame(index=df.index)
    for c in all_feat_cols:
        miss[f"miss_{c}"] = df[c].isna().astype(float)
    miss["n_missing_total"] = df[all_feat_cols].isna().sum(axis=1).astype(float)
    return out, miss, renal_cols


# ---------------------------------------------------------------------------
# 2. Cohort 2: UCI #857 CKD Risk Factor (200 pts) -- Excel-Date & Interval Parser
# ---------------------------------------------------------------------------
_EXCEL_DATE_FIX = {
    "1-jan": 1.0,
    "2-feb": 2.0,
    "3-mar": 3.0,
    "4-apr": 4.0,
    "20-dec": 16.0,  # Excel corrupted "12 - 20" age bin -> midpoint 16.0
}


def _parse_uci857_val(v) -> float:
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    sl = s.lower()
    if sl in _EXCEL_DATE_FIX:
        return _EXCEL_DATE_FIX[sl]
    if sl in ("", "?", "p", "na"):
        return np.nan
    # Interval "a - b"
    m_rng = re.match(r"^(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)$", s)
    if m_rng:
        return 0.5 * (float(m_rng.group(1)) + float(m_rng.group(2)))
    # Inequality "< x" or ">= x" / "≥ x"
    m_lt = re.match(r"^<\s*(-?\d+(?:\.\d+)?)$", s)
    if m_lt:
        val = float(m_lt.group(1))
        return val * 0.85 if val > 0 else 0.0
    m_ge = re.match(r"^(?:>=|\u2265|>)\s*(-?\d+(?:\.\d+)?)$", s)
    if m_ge:
        val = float(m_ge.group(1))
        return val * 1.10 if val > 0 else 1.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def build_cohort2_ckd857_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """UCI #857 Risk Factor Prediction of CKD (200 pts).
    STRICTLY strips `class`, `affected`, `stage`, and `grf` (eGFR target proxy!) from inputs.
    Parses Excel-date corruptions ('1-Jan', '2-Feb', '3-Mar', '20-Dec') and interval midpoints.
    """
    drop_targets = {"class", "affected", "stage", "grf"}
    df = df_raw.copy()
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c in drop_targets:
            continue
        cname = re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
        out[cname] = df[c].map(_parse_uci857_val).astype(float)

    sc = np.clip(out["sc"], 0.2, None)
    bu = np.clip(out["bu"], 1.0, None)
    hemo = np.clip(out["hemo"], 3.0, None)
    sod = np.clip(out["sod"], 100.0, None)
    pot = np.clip(out["pot"], 1.5, None)
    age = np.clip(out["age"], 5.0, None)

    out["bun_creatinine_ratio"] = bu / sc
    out["anemia_renal_index"] = hemo / sc
    out["egfr_unisex_proxy"] = 142.0 * ((sc / 0.8) ** -1.200) * (0.9938 ** age)
    out["na_k_ratio"] = sod / pot
    out["comorb_count"] = out["htn"] + out["dm"] + out["cad"] + out["pe"] + out["ane"] + out["appet"]
    renal_cols = ["bun_creatinine_ratio", "anemia_renal_index", "egfr_unisex_proxy", "na_k_ratio", "comorb_count"]
    return out, renal_cols


# ---------------------------------------------------------------------------
# 3. Cohort 3: UCI #863 Maternal Health Risk (1,014 Visits / 416 Profiles)
# ---------------------------------------------------------------------------
def build_cohort3_maternal_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """UCI #863 Maternal Health Risk (1,014 records, 3 risk levels).
    Strictly patient-local maternal hemodynamic, preeclampsia, and glycemic features.
    """
    df = df_raw.copy()
    out = pd.DataFrame(index=df.index)

    age = df["Age"].astype(float)
    sbp = df["SystolicBP"].astype(float)
    dbp = df["DiastolicBP"].astype(float)
    bs = df["BS"].astype(float)  # mmol/L blood glucose
    temp = df["BodyTemp"].astype(float)  # deg F
    hr = df["HeartRate"].astype(float)

    out["age"] = age
    out["sbp"] = sbp
    out["dbp"] = dbp
    out["bs"] = bs
    out["body_temp"] = temp
    out["heart_rate"] = hr

    # Strictly patient-local maternal hemodynamic & obstetric indices
    map_bp = dbp + (sbp - dbp) / 3.0
    pp = sbp - dbp
    shock_idx = hr / np.clip(sbp, 50.0, None)
    mod_shock_idx = hr / np.clip(map_bp, 40.0, None)
    rpp = (sbp * hr) / 1000.0
    preeclampsia_bp = ((sbp >= 140.0) | (dbp >= 90.0)).astype(float)
    severe_htn = ((sbp >= 160.0) | (dbp >= 110.0)).astype(float)
    hypotension = (sbp < 95.0).astype(float)
    hyperglycemia_mod = (bs >= 7.8).astype(float)
    hyperglycemia_sev = (bs >= 11.1).astype(float)
    fever = (temp >= 100.0).astype(float)
    tachy = (hr >= 95.0).astype(float)
    age_extreme = ((age < 20.0) | (age >= 35.0)).astype(float)
    # MEOWS (Modified Early Obstetric Warning Score) clinical proxy
    meows_proxy = (
        2.0 * severe_htn
        + 1.0 * preeclampsia_bp
        + 1.0 * hypotension
        + 2.0 * hyperglycemia_sev
        + 1.0 * hyperglycemia_mod
        + 1.5 * fever
        + 1.0 * tachy
        + 0.5 * age_extreme
    )

    out["map_bp"] = map_bp
    out["pulse_pressure"] = pp
    out["pp_sbp_ratio"] = pp / np.clip(sbp, 50.0, None)
    out["shock_index"] = shock_idx
    out["modified_shock_index"] = mod_shock_idx
    out["rate_pressure_product"] = rpp
    out["log_bs"] = np.log1p(np.clip(bs, 0.0, None))
    out["temp_above_98"] = np.clip(temp - 98.0, 0.0, None)
    out["preeclampsia_bp_flag"] = preeclampsia_bp
    out["severe_htn_flag"] = severe_htn
    out["hypotension_flag"] = hypotension
    out["hyperglycemia_mod_flag"] = hyperglycemia_mod
    out["hyperglycemia_sev_flag"] = hyperglycemia_sev
    out["fever_flag"] = fever
    out["tachycardia_flag"] = tachy
    out["age_extreme_flag"] = age_extreme
    out["meows_clinical_proxy"] = meows_proxy
    out["bs_x_sbp"] = bs * (sbp / 100.0)

    hemo_cols = [
        "map_bp", "pulse_pressure", "pp_sbp_ratio", "shock_index", "modified_shock_index",
        "rate_pressure_product", "log_bs", "temp_above_98", "preeclampsia_bp_flag",
        "severe_htn_flag", "hypotension_flag", "hyperglycemia_mod_flag", "hyperglycemia_sev_flag",
        "fever_flag", "tachycardia_flag", "age_extreme_flag", "meows_clinical_proxy", "bs_x_sbp",
    ]
    return out, hemo_cols


# ---------------------------------------------------------------------------
# 4. RTX 4060 PyTorch Renal_ResMLP + 5 Orthogonal Learners
# ---------------------------------------------------------------------------
class RenalResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.head(h)


def _fit_predict_renal_resmlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, n_classes: int, seed: int = 42, epochs: int = 45
) -> np.ndarray:
    set_all_seeds(seed)
    imp = SimpleImputer(strategy="median")
    scl = RobustScaler()
    Xtr_s = np.clip(scl.fit_transform(imp.fit_transform(X_tr)), -8.0, 8.0).astype(np.float32)
    Xva_s = np.clip(scl.transform(imp.transform(X_va)), -8.0, 8.0).astype(np.float32)

    out_dim = 1 if n_classes == 2 else n_classes
    model = RenalResMLP(Xtr_s.shape[1], out_dim, hidden=128, dropout=0.28).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.tensor(Xtr_s, device=DEVICE)
    if n_classes == 2:
        crit = nn.BCEWithLogitsLoss()
        y_t = torch.tensor(y_tr.astype(np.float32), device=DEVICE).unsqueeze(1)
    else:
        crit = nn.CrossEntropyLoss()
        y_t = torch.tensor(y_tr.astype(np.int64), device=DEVICE)

    n = len(Xtr_s)
    bs = min(64, max(16, n // 8))
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = crit(model(x_t[idx]), y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_va = model(torch.tensor(Xva_s, device=DEVICE)).cpu().numpy()
    if n_classes == 2:
        return np.clip(expit(logits_va.ravel()), 1e-6, 1.0 - 1e-6)
    return np.clip(softmax(logits_va, axis=1), 1e-6, 1.0 - 1e-6)


def fit_predict_family(
    family: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    n_classes: int,
    seed: int = 42,
    impute_for_trees: bool = False,
) -> np.ndarray:
    """When impute_for_trees=True (e.g. UCI #336 strict assay-only protocol),
    median imputation is fit strictly on X_tr before fitting GBDTs so trees cannot
    exploit native missing-value splits as a collection-protocol shortcut.
    """
    if impute_for_trees and family in ("F1_LightGBM", "F2_CatBoost", "F3_XGBoost"):
        imp = SimpleImputer(strategy="median")
        X_tr_u = imp.fit_transform(X_tr)
        X_va_u = imp.transform(X_va)
    else:
        X_tr_u, X_va_u = X_tr, X_va

    if family == "B0_LogReg_L2":
        imp = SimpleImputer(strategy="median")
        scl = RobustScaler()
        Xtr_s = np.clip(scl.fit_transform(imp.fit_transform(X_tr)), -8.0, 8.0)
        Xva_s = np.clip(scl.transform(imp.transform(X_va)), -8.0, 8.0)
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(Xtr_s, y_tr.astype(int))
        p = clf.predict_proba(Xva_s)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F1_LightGBM":
        params = dict(
            n_estimators=200,
            learning_rate=0.035,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=1,
            force_col_wise=True,
            verbose=-1,
        )
        clf = LGBMClassifier(objective="binary", **params) if n_classes == 2 else LGBMClassifier(objective="multiclass", num_class=n_classes, **params)
        clf.fit(X_tr_u, y_tr.astype(int))
        p = clf.predict_proba(X_va_u)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F2_CatBoost":
        clf = CatBoostClassifier(
            iterations=240,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=5.0,
            loss_function="Logloss" if n_classes == 2 else "MultiClass",
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
            used_ram_limit="2gb",
            verbose=0,
        )
        clf.fit(X_tr_u, y_tr.astype(int))
        p = clf.predict_proba(X_va_u)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F3_XGBoost":
        params = dict(
            n_estimators=200,
            learning_rate=0.035,
            max_depth=3,
            min_child_weight=2.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
        clf = XGBClassifier(objective="binary:logistic", eval_metric="logloss", **params) if n_classes == 2 else XGBClassifier(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", **params)
        clf.fit(X_tr_u, y_tr.astype(int))
        p = clf.predict_proba(X_va_u)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F4_Renal_ResMLP":
        return _fit_predict_renal_resmlp(X_tr, y_tr, X_va, n_classes=n_classes, seed=seed)

    raise ValueError(f"Unknown family: {family}")


# ---------------------------------------------------------------------------
# 5. Strictly Inside-Fold NLL Logit Simplex Stacking, Metrics, Tests, Mondrian
# ---------------------------------------------------------------------------
def fit_simplex_binary(oof_list: List[np.ndarray], y: np.ndarray, l2_reg: float = 0.05) -> Tuple[np.ndarray, float, float]:
    k = len(oof_list)
    L = np.column_stack([logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in oof_list])
    y_f = y.astype(np.float64)
    uniform = np.full(k, 1.0 / k)

    def obj(params: np.ndarray) -> float:
        w = softmax(params[:k])
        temp = math.exp(float(np.clip(params[k], -2.0, 2.0)))
        bias = float(params[k + 1])
        z = (L @ w) / temp + bias
        return float(np.mean(np.logaddexp(0.0, z) - y_f * z)) + l2_reg * float(np.sum((w - uniform) ** 2)) + 0.01 * (params[k] ** 2 + bias ** 2)

    res = minimize(obj, np.zeros(k + 2), method="BFGS")
    return softmax(res.x[:k]), math.exp(float(np.clip(res.x[k], -2.0, 2.0))), float(res.x[k + 1])


def apply_simplex_binary(pred_list: List[np.ndarray], w: np.ndarray, temp: float, bias: float) -> np.ndarray:
    L = np.column_stack([logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in pred_list])
    return np.clip(expit((L @ w) / temp + bias), 1e-6, 1.0 - 1e-6)


def fit_simplex_multiclass(oof_list: List[np.ndarray], y: np.ndarray, l2_reg: float = 0.05) -> Tuple[np.ndarray, float]:
    k = len(oof_list)
    L = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in oof_list], axis=0)
    y_i = y.astype(int)
    idx = np.arange(len(y_i))
    uniform = np.full(k, 1.0 / k)

    def obj(params: np.ndarray) -> float:
        w = softmax(params[:k])
        temp = math.exp(float(np.clip(params[k], -2.0, 2.0)))
        lp = log_softmax(np.tensordot(w, L, axes=([0], [0])) / temp, axis=1)
        return -float(np.mean(lp[idx, y_i])) + l2_reg * float(np.sum((w - uniform) ** 2)) + 0.01 * (params[k] ** 2)

    res = minimize(obj, np.zeros(k + 1), method="BFGS")
    return softmax(res.x[:k]), math.exp(float(np.clip(res.x[k], -2.0, 2.0)))


def apply_simplex_multiclass(pred_list: List[np.ndarray], w: np.ndarray, temp: float) -> np.ndarray:
    L = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in pred_list], axis=0)
    return np.clip(softmax(np.tensordot(w, L, axes=([0], [0])) / temp, axis=1), 1e-6, 1.0 - 1e-6)


def binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(int)
    p = np.clip(prob, 1e-6, 1.0 - 1e-6)
    pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.0, 1.0, 11)
    ece = sum(
        (m.sum() / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
        for i in range(10)
        for m in [(p >= bins[i]) & (p <= bins[i + 1] if i == 9 else p < bins[i + 1])]
        if m.any()
    )
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "ece": float(ece),
    }


def multiclass_metrics(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> Dict[str, float]:
    y = y_true.astype(int)
    p = np.clip(probs, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    pred = np.argmax(p, axis=1)
    y_oh = np.eye(n_classes)[y]
    out = {
        "macro_auroc": float(roc_auc_score(y, p, multi_class="ovr", average="macro")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "logloss": float(log_loss(y, p, labels=list(range(n_classes)))),
        "brier_mc": float(np.mean(np.sum((p - y_oh) ** 2, axis=1))),
    }
    for c in range(n_classes):
        m = y == c
        out[f"rec_c{c}"] = float((pred[m] == c).mean()) if m.any() else 0.0
    return out


def paired_wilcoxon_nll_binary(y_true: np.ndarray, p_ref: np.ndarray, p_other: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(np.float64)
    pr, po = np.clip(p_ref, 1e-6, 1.0 - 1e-6), np.clip(p_other, 1e-6, 1.0 - 1e-6)
    diff = -(y * np.log(po) + (1.0 - y) * np.log(1.0 - po)) + (y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))
    _, p_val = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {"n": int(len(y)), "mean_nll_gain": float(np.mean(diff)), "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()), "p_two_sided": float(p_val)}


def paired_wilcoxon_nll_multiclass(y_true: np.ndarray, p_ref: np.ndarray, p_other: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(int)
    idx = np.arange(len(y))
    diff = -np.log(np.clip(p_other[idx, y], 1e-6, 1.0)) + np.log(np.clip(p_ref[idx, y], 1e-6, 1.0))
    _, p_val = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {"n": int(len(y)), "mean_nll_gain": float(np.mean(diff)), "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()), "p_two_sided": float(p_val)}


def mondrian_binary_oof(y: np.ndarray, prob: np.ndarray, folds: np.ndarray, alpha: float) -> Dict[str, float]:
    n = len(y)
    in0, in1, emp_raw = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for f in np.unique(folds):
        cal, tst = folds != f, folds == f
        y_c, p_c, p_t = y[cal], prob[cal], prob[tst]
        s0, s1 = p_c[y_c == 0], 1.0 - p_c[y_c == 1]
        q0 = float(np.quantile(s0, min(1.0, math.ceil((len(s0) + 1) * (1.0 - alpha)) / max(len(s0), 1)), method="higher"))
        q1 = float(np.quantile(s1, min(1.0, math.ceil((len(s1) + 1) * (1.0 - alpha)) / max(len(s1), 1)), method="higher"))
        c0, c1 = p_t <= q0, (1.0 - p_t) <= q1
        emp = (~c0) & (~c1)
        emp_raw[tst] = emp
        in0[tst] = c0 | (emp & (p_t < 0.5))
        in1[tst] = c1 | (emp & (p_t >= 0.5))
    al, ah, ref = in0 & (~in1), in1 & (~in0), in0 & in1
    return {
        "alpha": float(alpha), "target_coverage": float(1.0 - alpha),
        "cov_neg": float(in0[y == 0].mean()), "cov_pos": float(in1[y == 1].mean()),
        "cov_overall": float(np.where(y == 0, in0, in1).mean()),
        "rate_auto_low": float(al.mean()), "rate_auto_high": float(ah.mean()), "rate_refer": float(ref.mean()),
        "rate_empty_raw": float(emp_raw.mean()), "rate_empty": 0.0,
        "auto_low_miss_rate": float(y[al].mean()) if al.any() else 0.0,
        "auto_high_ppv": float(y[ah].mean()) if ah.any() else 0.0,
    }


def mondrian_multiclass_oof(y: np.ndarray, probs: np.ndarray, folds: np.ndarray, n_classes: int, alpha: float) -> Dict[str, float]:
    n = len(y)
    in_set = np.zeros((n, n_classes), dtype=bool)
    emp_raw = np.zeros(n, dtype=bool)
    for f in np.unique(folds):
        cal, tst = folds != f, folds == f
        y_c, p_c, p_t = y[cal], probs[cal], probs[tst]
        qs = np.zeros(n_classes)
        for c in range(n_classes):
            sc = 1.0 - p_c[y_c == c, c]
            k_q = min(1.0, math.ceil((len(sc) + 1) * (1.0 - alpha)) / max(len(sc), 1))
            qs[c] = float(np.quantile(sc, k_q, method="higher")) if len(sc) > 0 else 1.0
        sel = (1.0 - p_t) <= qs[None, :]
        emp = ~sel.any(axis=1)
        emp_raw[tst] = emp
        if emp.any():
            sel[emp, np.argmax(p_t[emp], axis=1)] = True
        in_set[tst] = sel
    idx = np.arange(n)
    sizes = in_set.sum(axis=1)
    sing = sizes == 1
    out = {
        "alpha": float(alpha), "target_coverage": float(1.0 - alpha),
        "cov_overall": float(in_set[idx, y].mean()),
        "singleton_rate": float(sing.mean()),
        "singleton_accuracy": float((np.argmax(in_set[sing], axis=1) == y[sing]).mean()) if sing.any() else 0.0,
        "mean_set_size": float(sizes.mean()),
        "rate_empty_raw": float(emp_raw.mean()), "rate_empty": 0.0,
    }
    for c in range(n_classes):
        m = y == c
        out[f"cov_c{c}"] = float(in_set[m, c].mean()) if m.any() else 0.0
    return out
