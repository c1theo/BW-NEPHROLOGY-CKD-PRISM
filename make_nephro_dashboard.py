"""Generate crisp 300-DPI 4-panel Clinical Nephrology & Maternal-Renal Safety Dashboard
for BW-NEPHROLOGY-CKD-PRISM across ALL 3 Official Verbatim UCI Cohorts (1,614 Records).
Portable relative paths only; zero em/en dashes; zero @ symbols.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard() -> Path:
    s = json.loads((RES_DIR / "nephro_prism_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: Cohort 3 Maternal Health Risk (1,014 / 416 Disjoint Profiles) + Duplicate Audit ---
    ax = axes[0, 0]
    m3 = s["cohort3_uci863_maternal_1014"]["track_m1_profile_disjoint_metrics"]
    dup = s["cohort3_uci863_maternal_1014"]["track_m2_duplicate_profile_leakage_audit"]
    ord3 = [
        ("Clinical_MEOWS_Proxy", "Clinical MEOWS Proxy"),
        ("B0_LogReg_L2", "L2 LogReg"),
        ("F4_Renal_ResMLP", "Renal-ResMLP (GPU)"),
        ("Abl_NoMaternalHemo", "Abl: No Maternal Hemo"),
        ("F1_LightGBM", "LightGBM"),
        ("F3_XGBoost", "XGBoost"),
        ("F2_CatBoost", "CatBoost"),
        ("Abl_NoNeural", "Abl: No Neural"),
        ("Abl_EqualAvg", "Abl: Equal Avg"),
        ("BW_NEPHRO_PRISM", "BW-NEPHRO-PRISM"),
    ]
    yp = np.arange(len(ord3))
    mf1s = [m3[k]["macro_f1"] for k, _ in ord3]
    lls = [m3[k]["logloss"] for k, _ in ord3]
    cols = ["#94A3B8", "#64748B", "#6366F1", "#F59E0B", "#3B82F6", "#3B82F6", "#3B82F6", "#0EA5E9", "#0EA5E9", "#059669"]
    bars = ax.barh(yp, mf1s, height=0.64, color=cols)
    nv_f1 = dup["naive_row_cv_lgb"]["macro_f1"]
    ax.axvline(nv_f1, color="#DC2626", linestyle="--", linewidth=1.3,
               label=f"Naive Row-CV Duplicate Leak ({nv_f1:.4f}, +{dup['macro_f1_inflation_pp']:.1f} pp)")
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for _, lbl in ord3], fontsize=7.1)
    ax.set_xlim(max(0.35, min(mf1s) - 0.06), min(1.02, max(max(mf1s), nv_f1) + 0.06))
    ax.set_ylim(-0.6, len(ord3) + 0.8)
    ax.set_xlabel("Strict Profile-Disjoint 3-Class Macro-F1 (416 Unique Profiles)")
    ax.set_title("A. Maternal Risk UCI-863 Profile-Disjoint & Duplicate Audit")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v, ll, col in zip(bars, mf1s, lls, cols):
        if v < 0.56:
            ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.4f} (LL {ll:.2f})", va="center", ha="left", fontsize=6.2, fontweight="bold", color="#0F172A")
        else:
            tcol = "#0F172A" if col in ("#94A3B8", "#F59E0B") else "white"
            ax.text(v - 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f} (LL {ll:.2f})", va="center", ha="right", fontsize=6.2, fontweight="bold", color=tcol)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.3)

    # --- Panel B: Cohort 2 UCI #857 5-Stage KDIGO Severity (N = 200, Zero grf/stage/affected) ---
    ax = axes[0, 1]
    m2s = s["cohort2_uci857_ckd_risk_200"]["track_k2_5stage_kdigo"]["metrics"]
    ord2 = [
        ("B0_LogReg_L2", "L2 LogReg"),
        ("F4_Renal_ResMLP", "Renal-ResMLP (GPU)"),
        ("Abl_NoRenalIndices", "Abl: No Renal Ratios"),
        ("F1_LightGBM", "LightGBM"),
        ("F3_XGBoost", "XGBoost"),
        ("F2_CatBoost", "CatBoost"),
        ("Abl_NoNeural", "Abl: No Neural"),
        ("Abl_EqualAvg", "Abl: Equal Avg"),
        ("BW_NEPHRO_PRISM", "BW-NEPHRO-PRISM"),
    ]
    yp2 = np.arange(len(ord2))
    mauc2 = [m2s[k]["macro_auroc"] for k, _ in ord2]
    ll2 = [m2s[k]["logloss"] for k, _ in ord2]
    cols2 = ["#64748B", "#6366F1", "#F59E0B", "#3B82F6", "#3B82F6", "#3B82F6", "#0EA5E9", "#0EA5E9", "#059669"]
    bars2 = ax.barh(yp2, mauc2, height=0.62, color=cols2)
    ax.set_yticks(yp2)
    ax.set_yticklabels([lbl for _, lbl in ord2], fontsize=7.2)
    ax.set_xlim(max(0.50, min(mauc2) - 0.06), min(1.06, max(mauc2) + 0.14))
    ax.set_xlabel("5-Fold 5-Stage KDIGO Macro-AUROC (Zero eGFR/grf Inputs)")
    ax.set_title("B. CKD Risk UCI-857 5-Stage KDIGO Severity (N = 200)")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v, ll in zip(bars2, mauc2, ll2):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f} (LL {ll:.2f})", va="center", ha="left", fontsize=6.5, fontweight="bold", color="#0F172A")

    # --- Panel C: Cohort 1 UCI #336 CKD Assay-Only vs 5.24x Missingness-Shortcut Audit ---
    ax = axes[1, 0]
    m1 = s["cohort1_uci336_ckd_400"]["track_n1_assay_only_metrics"]
    ma = s["cohort1_uci336_ckd_400"]["track_n2_missingness_shortcut_audit"]
    c1_lbls = [
        "Missing Flags\nONLY (0 Labs!)",
        "L2 LogReg\nAssay-Only",
        "ResMLP\nAssay-Only",
        "LightGBM\nAssay-Only",
        "CatBoost\nAssay-Only",
        "BW-PRISM\nAssay-Only",
    ]
    c1_aucs = [
        ma["missingness_flags_only_metrics"]["auroc"],
        m1["B0_LogReg_L2"]["auroc"],
        m1["F4_Renal_ResMLP"]["auroc"],
        m1["F1_LightGBM"]["auroc"],
        m1["F2_CatBoost"]["auroc"],
        m1["BW_NEPHRO_PRISM"]["auroc"],
    ]
    c1_lls = [
        ma["missingness_flags_only_metrics"]["logloss"],
        m1["B0_LogReg_L2"]["logloss"],
        m1["F4_Renal_ResMLP"]["logloss"],
        m1["F1_LightGBM"]["logloss"],
        m1["F2_CatBoost"]["logloss"],
        m1["BW_NEPHRO_PRISM"]["logloss"],
    ]
    c1_cols = ["#EF4444", "#64748B", "#6366F1", "#3B82F6", "#0EA5E9", "#059669"]
    xc1 = np.arange(len(c1_lbls))
    b_c1 = ax.bar(xc1, c1_aucs, width=0.56, color=c1_cols, alpha=0.92)
    ax.set_xticks(xc1)
    ax.set_xticklabels(c1_lbls, fontsize=6.7)
    ax.set_ylim(0.70, 1.07)
    ax.set_ylabel("5-Fold ROC-AUC (UCI #336 CKD, N = 400)")
    ax.set_title(f"C. CKD UCI-336 Assay-Only vs {ma['missingness_ratio_ckd_vs_notckd']:.1f}x Missingness Shortcut")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v, ll in zip(b_c1, c1_aucs, c1_lls):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}\n(LL {ll:.3f})", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#0F172A")

    # --- Panel D: 3-Cohort Out-of-Fold Mondrian Conformal Coverage (90% & 95%) ---
    ax = axes[1, 1]
    mc1_90 = s["cohort1_uci336_ckd_400"]["mondrian_conformal_ckd"]["alpha_0.10"]
    mc1_95 = s["cohort1_uci336_ckd_400"]["mondrian_conformal_ckd"]["alpha_0.05"]
    mc2b_90 = s["cohort2_uci857_ckd_risk_200"]["track_k1_binary_ckd"]["mondrian_conformal"]["alpha_0.10"]
    mc2b_95 = s["cohort2_uci857_ckd_risk_200"]["track_k1_binary_ckd"]["mondrian_conformal"]["alpha_0.05"]
    mc2s_90 = s["cohort2_uci857_ckd_risk_200"]["track_k2_5stage_kdigo"]["mondrian_conformal_5stage"]["alpha_0.10"]
    mc2s_95 = s["cohort2_uci857_ckd_risk_200"]["track_k2_5stage_kdigo"]["mondrian_conformal_5stage"]["alpha_0.05"]
    mc3_90 = s["cohort3_uci863_maternal_1014"]["mondrian_conformal_3class"]["alpha_0.10"]
    mc3_95 = s["cohort3_uci863_maternal_1014"]["mondrian_conformal_3class"]["alpha_0.05"]

    d_lbls = [
        "CKD-336\nAll",
        "CKD-857\nBinary",
        "CKD-857\n5-Stage",
        "Maternal\nLow",
        "Maternal\nMid",
        "Maternal\nHigh",
    ]
    v90 = [
        mc1_90["cov_overall"] * 100.0, mc2b_90["cov_overall"] * 100.0, mc2s_90["cov_overall"] * 100.0,
        mc3_90["cov_c0"] * 100.0, mc3_90["cov_c1"] * 100.0, mc3_90["cov_c2"] * 100.0,
    ]
    v95 = [
        mc1_95["cov_overall"] * 100.0, mc2b_95["cov_overall"] * 100.0, mc2s_95["cov_overall"] * 100.0,
        mc3_95["cov_c0"] * 100.0, mc3_95["cov_c1"] * 100.0, mc3_95["cov_c2"] * 100.0,
    ]
    xd = np.arange(len(d_lbls))
    wd = 0.36
    b90 = ax.bar(xd - wd / 2, v90, width=wd, color="#0EA5E9", label="90% Target (0.0% Empty Sets)")
    b95 = ax.bar(xd + wd / 2, v95, width=wd, color="#059669", label="95% Target (0.0% Empty Sets)")
    ax.axhline(90.0, color="#0284C7", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axhline(95.0, color="#065F46", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=6.9)
    ax.set_ylim(78.0, 107.0)
    ax.set_ylabel("Class-Conditional Empirical Coverage (%)")
    ax.set_title("D. Out-of-Fold Mondrian Conformal Triage (All 3 Cohorts)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(b90, v90):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, color="#0369A1", fontweight="bold")
    for b, v in zip(b95, v95):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, color="#065F46", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.4)

    fig.suptitle(
        "BespokeWorks BW-NEPHROLOGY-CKD-PRISM: Clinical Nephrology, KDIGO Staging & Maternal Safety (1,614 Records)",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_path = RES_DIR / "fig1_bw_nephrology_ckd_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI Nephrology dashboard -> {out_path} ({out_path.stat().st_size:,} B)")
    return out_path


if __name__ == "__main__":
    build_dashboard()
