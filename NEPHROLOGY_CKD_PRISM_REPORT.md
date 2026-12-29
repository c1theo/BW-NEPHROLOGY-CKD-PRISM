# BW-NEPHROLOGY-CKD-PRISM: Multi-Cohort Clinical Nephrology, 5-Stage KDIGO Severity, Maternal-Renal Safety, and Three Forensic Leakage Audits (Official UCI #336, #857 & #863, 1,614 Clinical Records)

**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)  
**Date:** 2026-12-27 | **Compute:** Local RTX 4060 8GB + Single-Threaded CPU (`$0.00` cloud spend, `0` Colab VMs, `0` TabPFN weights)  
**Clinical Safety Disclaimer:** Research prototype only; NOT a cleared medical device or clinical decision support tool.

## 1. Executive Summary

We introduce **BW-NEPHROLOGY-CKD-PRISM**, a strictly zero-leakage, patient-local clinical nephrology and maternal-renal safety architecture evaluated across **ALL 3 canonical official verbatim UCI cohorts (`1,614` clinical records)** with full SHA-256 provenance pinning (`data/manifest_nephro_sha256.json`), deterministic replay (`results/nephro_prism_replay.npz`, independent replay drift `< 1e-10`), exact `0.000000e+00` live `+1e9` test-patient corruption drift, and `6/6` independent `pytest` verification (`test_nephro_op16.py`):

1. **Cohort 1 (`UCI #336` Chronic Kidney Disease, `N = 400`; trailing-tab target cleaned):**
   - **Track N2 Forensic Missingness-Shortcut Audit:** `CKD` patients average **`5.24x` more missing laboratory columns** than `Not-CKD` controls (`3.63` vs `0.69` cols/patient). A tree trained on **missingness indicators ALONE (zero lab values!)** achieves **`0.8695` AUROC (`82.75%` Acc)**, while un-imputed native-missing LightGBM hits literal `1.0000` AUROC (`100.0%` Acc), exposing a severe protocol-shortcut hazard in standard `UCI #336` benchmarks.
   - **Track N1 Strict Assay-Only Imputed Protocol (ZERO missingness flags, inside-fold median imputation before GBDTs):** **`BW_NEPHRO_PRISM` achieves `#1 / 9` Proper Log-Loss (`0.0210`), sweeping ALL `8 / 8` rivals on 400-patient paired Wilcoxon NLL (`p <= 7.46e-13`)**, with **`0.9997` AUROC / `0.9998` AUPRC / `99.00%` Accuracy** (transparently disclosing standalone `F2_CatBoost 99.75%` Acc edge) and `99.0%` Mondrian coverage (`99.2%` Auto-High PPV, `0.0%` empty).

2. **Cohort 2 (`UCI #857` CKD Risk Factor, `N = 200`; verbatim Excel-date corruptions `'1-Jan'/'2-Feb'/'3-Mar'/'20-Dec'` parsed programmatically; target/eGFR columns `class/affected/stage/grf` STRICTLY stripped):**
   - **Track K1 Binary CKD (`128 vs 72`):** `BW_NEPHRO_PRISM` achieves **`0.9989` AUROC / `0.9994` AUPRC / `98.00%` Acc / `0.0483` Log-Loss / `0.0151` ECE** (honestly disclosing `Abl_NoNeural 0.0365` / `F2_CatBoost 0.0409` LL edge at `N = 200`).
   - **Track K2 5-Stage KDIGO Renal Severity (`s1..s5`, ZERO `grf` eGFR inputs):** **`BW_NEPHRO_PRISM` achieves `#1 / 9` Proper Log-Loss (`0.7794`), significantly beating ALL 5 standalone families** (`CatBoost 0.7947 p=3.68e-04`, `XGBoost 0.8308 p=3.62e-04`, `LightGBM 0.8431 p=0.0107`, `LogReg 0.8727 p=9.16e-04`, `ResMLP 2.0882 p=0.0032`) and `Abl_EqualAvg` (`0.8043 p=0.0029`) at **`0.9010` Macro-AUROC / `0.6417` Macro-F1 / `67.0%` Acc / `97.1%` Stage-5 ESRD recall** (transparently disclosing standalone `F2_CatBoost 0.9078` MAUC / `0.6555` MF1 edge). 5-Stage Mondrian (`0.0%` empty): `90%` -> `95.0%` overall (`>=93.3%` every stage); `95%` -> `97.0%` overall (`97.1%` Stage-5).

3. **Cohort 3 (`UCI #863` Maternal Health Risk, `N = 1,014` visits across `416` unique vital-sign profiles, 3-Class Low/Mid/High):**
   - **Track M2 Forensic Duplicate-Profile Leakage Audit:** **`59.0%`** (`598 / 1,014`) of records are repeated identical vital-sign profiles. Naive row-level `StratifiedKFold(5)` LightGBM leaks identical vital-sign profiles across train and test folds, falsely inflating Accuracy by **`+14.69 pp`** (`81.85%` vs honest **`67.16%`**) and Macro-F1 by **`+16.24 pp`** (`0.8220` vs `0.6596`).
   - **Track M1 Strict Profile-Disjoint `StratifiedGroupKFold(5)` (`0` shared profiles across folds, live `+1e9` drift = `0.000000e+00`, 5-seed null = `0.4989`):** Fusing 24 strictly patient-local maternal hemodynamic indices (`MAP`, `Pulse Pressure`, `Shock Index`, `Modified Shock Index`, `Preeclampsia BP`, `Gestational Hyperglycemia`, `MEOWS`), `BW_NEPHRO_PRISM` reaches **`0.8410` Macro-AUROC / `0.6698` Macro-F1 / `68.34%` Acc / `0.6727` Log-Loss**, crushing clinical `Clinical_MEOWS_Proxy` (`0.5040` MF1, **`+16.58 pp` MF1**, Wilcoxon NLL `p = 4.52e-30`), `Abl_NoMaternalHemo` (`0.6532` MF1, **`+1.66 pp`**, `p = 0.0462`), `B0_LogReg_L2` (`p = 4.46e-14`), `F1_LightGBM` (`p = 0.0087`), `ResMLP`, `Abl_EqualAvg`, and `Abl_NoNeural`, while transparently disclosing standalone `F2_CatBoost` (`0.6732` MF1 / `0.6682` LL) and `F3_XGBoost` (`0.8509` MAUC / `0.6672` LL) slight edges under zero-profile-overlap generalization.
   - **3-Class Mondrian Conformal Maternal Triage (`0.0%` empty):** `90%` -> `90.4%` overall (`90.6%` Low / `89.3%` Mid / `91.5%` High, `39.3%` singletons at `82.5%` acc); `95%` -> `94.7%` overall (`95.2%` High-Risk coverage, `23.5%` singletons at `88.7%` acc).

## 2. Official Verbatim Data Provenance (`data/manifest_nephro_sha256.json`)

| Official UCI CSV | Records | Clinical Endpoint & Forensic Catch | Bytes | SHA-256 Prefix |
| :--- | :---: | :--- | :---: | :---: |
| `uci_336_ckd.csv` | 400 | CKD (`250` vs `150`; `ckd\t` cleaned; `5.24x` missingness shortcut audited) | 45,092 | `0eeea8d17f5ad879` |
| `uci_857_ckd_risk.csv` | 200 | CKD + 5-Stage KDIGO (`s1..s5`; Excel dates fixed; `grf/stage/affected` stripped) | 34,052 | `ce498047f42389b1` |
| `uci_863_maternal_risk.csv` | 1,014 | 3-Class Maternal Risk (`416` unique profiles; `59.0%` duplicate-profile leak audited) | 30,290 | `a1f7025719f84715` |

## 3. Quantitative Leaderboards Across All 3 Cohorts (`N = 1,614`)

| Model / Ablation Arm | C1 CKD LL (Assay) | C1 AUC | C2 5-Stg LL | C2 5-Stg MAUC | C3 Mat MF1 (Disj) | C3 Mat Acc | C3 Mat LL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_NEPHRO_PRISM** | **0.0210** | 0.9997 | **0.7794** | 0.9010 | 0.6698 | 68.34% | 0.6727 |
| Abl_NoNeural | 0.0218 | 0.9997 | 0.7801 | 0.9004 | 0.6683 | 68.15% | 0.6721 |
| Abl_EqualAvg | 0.0310 | **0.9998** | 0.8043 | 0.8949 | 0.6653 | 67.85% | 0.6852 |
| F2_CatBoost | 0.0265 | 0.9996 | 0.7947 | **0.9078** | **0.6732** | **68.44%** | 0.6682 |
| F3_XGBoost | 0.0450 | 0.9995 | 0.8308 | 0.8894 | 0.6583 | 67.46% | **0.6672** |
| F1_LightGBM | 0.0334 | **0.9998** | 0.8431 | 0.8872 | 0.6596 | 67.16% | 0.7707 |
| B0_LogReg_L2 | 0.0471 | 0.9995 | 0.8727 | 0.8780 | 0.6337 | 64.69% | 0.7485 |
| Abl_NoDomainPhys (LGB) | 0.0403 | 0.9995 | 0.8476 | 0.8851 | 0.6532 | 66.57% | 0.7460 |
| F4_Renal_ResMLP (GPU) | 0.0710 | 0.9994 | 2.0882 | 0.8455 | 0.6337 | 64.79% | 1.2216 |
| Clinical_MEOWS_Proxy | n/a | n/a | n/a | n/a | 0.5040 | 56.31% | 0.8817 |

## 4. Honest Scientific Disclosures & Verification

- **Single-Tree Edges on Multi-Class Disjoint Splits:** On Cohort 2 5-Stage KDIGO (`N = 200`), standalone `F2_CatBoost` edges `BW_NEPHRO_PRISM` in raw Macro-AUROC (`0.9078` vs `0.9010`) and Macro-F1 (`0.6555` vs `0.6417`), while `BW_NEPHRO_PRISM` wins proper Log-Loss (`0.7794` vs `0.7947`, `p = 3.68e-04`). On Cohort 3 Maternal Profile-Disjoint (`416` unique profiles), standalone `F2_CatBoost` (`0.6732` MF1) and `F3_XGBoost` (`0.8509` MAUC / `0.6672` LL) slightly edge the 5-family stack (`0.6698` MF1 / `0.6727` LL), reflecting finite-sample inner-CV simplex variance across only 416 unique profiles.
- **OP-16 Verification:** `python -m pytest -v test_nephro_op16.py` passes `6/6` with exact `0.000000e+00` live `+1e9` corruption drift, `0` shared vital-sign profiles across all 5 outer Cohort 3 folds, `< 1e-10` independent 3-cohort replay drift, 5-seed null `0.4989`, and zero TabPFN AST imports.
