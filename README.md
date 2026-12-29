# BW-NEPHROLOGY-CKD-PRISM

**Multi-Cohort Clinical Nephrology, 5-Stage KDIGO Severity, Maternal-Renal Safety, Mondrian Conformal Triage, and Three Forensic Leakage Audits (Official UCI #336, #857 & #863, `1,614` Clinical Records)**

[![Preprint PDF](https://img.shields.io/badge/Preprint-Paper_%23263_(CC--BY--4.0)-059669.svg)](BW_NEPHROLOGY_CKD_PRISM_PREPRINT.pdf)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Zero-Trust Verified](https://img.shields.io/badge/Replay_Drift-0.000e%2B00-1E3A8A.svg)](test_nephro_op16.py)

> **Clinical Safety Disclaimer:** Research prototype only. NOT a cleared medical device or clinical decision support tool.  
> **Canonical Spec Parity:** VERIFIED (Verbatim official UCI #336, #857 & #863 cohorts, canonical target definitions, strictly proper scoring rules, and strict patient/profile-disjoint splits).

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | **Preprint:** [BW_NEPHROLOGY_CKD_PRISM_PREPRINT.pdf](BW_NEPHROLOGY_CKD_PRISM_PREPRINT.pdf) (Paper #263, CC-BY-4.0)

![BW-NEPHROLOGY-CKD-PRISM Four-Panel Dashboard](results/fig1_bw_nephrology_ckd_prism_dashboard.png)

## Key Verified Results (`1,614` Clinical Records, `$0.00` Cloud Spend, `0` TabPFN Weights)

1. **Cohort 1 (`UCI #336` Chronic Kidney Disease, `N = 400` patients; trailing `'ckd\t'` cleaned):**
   - **Track N2 Forensic Missingness-Shortcut Audit:** CKD patients average **`5.24x` more missing lab columns** than controls (`3.63` vs `0.69` cols/pt). A tree trained on **missingness flags ALONE (0 lab values)** reaches **`0.8695` AUROC (`82.75%` Acc)**, while native-missing un-imputed LightGBM reaches literal **`1.0000` AUROC**.
   - **Track N1 Strict Assay-Only Imputed Protocol (ZERO missingness flags, strictly inside-fold median imputation):** **`BW_NEPHRO_PRISM` ranks `#1/9` Proper Log-Loss (`0.0210`), sweeping ALL `8/8` rivals (`p <= 7.46e-13`)** at `0.9997` AUROC / `99.00%` Acc (transparently disclosing standalone `F2_CatBoost 99.75%` Acc edge) with **`99.0%` Mondrian coverage (`99.2%` Auto-High PPV, `0.0%` empty)**.
2. **Cohort 2 (`UCI #857` CKD Risk Factor & 5-Stage KDIGO Severity, `N = 200` patients):**
   - Programmatically repairs verbatim Excel-date corruptions (`'1-Jan'`, `'2-Feb'`, `'3-Mar'`, `'20-Dec'`) and strictly strips target/eGFR columns (`class`, `affected`, `stage`, `grf`).
   - **Track K1 Binary CKD (`128 vs 72`):** `0.9989` AUROC / `98.00%` Acc / `0.0483` LL (`Abl_NoNeural 0.0365` / `F2_CatBoost 0.0409` LL edge disclosed).
   - **Track K2 5-Stage KDIGO Severity (`s1..s5`, ZERO `grf`/eGFR inputs):** **`BW_NEPHRO_PRISM` ranks `#1/9` Proper Log-Loss (`0.7794`), beating ALL 5 standalone families (`p <= 0.0107`) & `Abl_EqualAvg` (`p = 0.0029`)** at `0.9010` Macro-AUROC / `0.6417` Macro-F1 / **`97.1%` Stage-5 ESRD recall** (transparently disclosing `F2_CatBoost 0.9078` MAUC / `0.6555` MF1 edge) with **`95.0%/97.0%` 5-stage Mondrian coverage (`0.0%` empty)**.
3. **Cohort 3 (`UCI #863` Maternal Health Risk, `1,014` visits across `416` unique vital-sign profiles):**
   - **Track M2 Forensic Duplicate-Profile Leakage Audit:** **`59.0%`** (`598/1,014`) of rows are repeated identical vital-sign profiles; naive row-level `StratifiedKFold(5)` falsely inflates Accuracy by **`+14.69 pp`** (`81.85%` vs honest `67.16%`) and Macro-F1 by **`+16.24 pp`** (`0.8220` vs `0.6596`).
   - **Track M1 Strict Profile-Disjoint `StratifiedGroupKFold(5)` (`0` shared profiles across folds):** `BW_NEPHRO_PRISM` hits **`0.8410` Macro-AUROC / `0.6698` Macro-F1 / `68.34%` Acc / `0.6727` LL**, crushing `Clinical_MEOWS_Proxy` (`+16.58 pp` MF1, `p = 4.52e-30`), `Abl_NoMaternalHemo` (`+1.66 pp` MF1, `p = 0.0462`), `LogReg` (`p = 4.46e-14`), & `LightGBM` (`p = 0.0087`) (transparently disclosing standalone `F2_CatBoost 0.6732` MF1 and `F3_XGBoost 0.8509` MAUC / `0.6672` LL edges) with **`90.4%/94.7%` 3-class Mondrian coverage (`95.2%` High-Risk coverage at `95%`, `0.0%` empty)**.

## Reproducibility & Zero-Trust Verification

Raw UCI CSVs are NOT redistributed; `run_nephro_prism.py` downloads verbatim official CSVs from UCI and checks every SHA-256 against [`data/manifest_nephro_sha256.json`](data/manifest_nephro_sha256.json).

```bash
pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost torch matplotlib reportlab pymupdf pytest
python run_nephro_prism.py          # Full 3-cohort zero-leakage benchmark + replay bundle
python make_nephro_dashboard.py     # Regenerate 4-panel 300-DPI dashboard
python -m pytest -v test_nephro_op16.py  # 6/6 independent OP-16 verification (replay drift 0.000e+00, live +1e9 drift 0.000000e+00)
```

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

> Coleman, T. (2026). *BW-NEPHROLOGY-CKD-PRISM: Multi-Cohort Clinical Nephrology, 5-Stage KDIGO Severity, Maternal-Renal Safety, Mondrian Conformal Triage, and Three Forensic Leakage Audits (Official UCI #336, #857 & #863)*. BespokeWorks AI Ltd Preprint #263 (CC-BY-4.0). https://github.com/c1theo/BW-NEPHROLOGY-CKD-PRISM
