# Venue & Reproducibility Checklist: Paper #263 (BW-NEPHROLOGY-CKD-PRISM)

- **Canonical Spec Parity:** VERIFIED (Verbatim official UCI #336, #857 & #863 CSVs, canonical target definitions, strictly proper Log-Loss / Macro-AUROC / Macro-F1 evaluation, and strict patient/profile-disjoint splits).
- **Target Venues:** npj Digital Medicine, Kidney International Reports, CJASN, Journal of Biomedical Informatics, ML4H / CHIL.
- **License:** CC-BY-4.0 (Preprint & Figure) | MIT (Code).
- **Clinical Safety Disclaimer:** Research prototype only; NOT a cleared medical device or clinical decision support tool.
- **Official Verbatim UCI SHA-256 Pins (`data/manifest_nephro_sha256.json`):**
  - `uci_336_ckd.csv` (`45,092 B`): `0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694`
  - `uci_857_ckd_risk.csv` (`34,052 B`): `ce498047f42389b133f257e57d54daec83fde51b90e533b3043f74642035b046`
  - `uci_863_maternal_risk.csv` (`30,290 B`): `a1f7025719f84715096e0d1f95ae2e56b57809b9b15449e1836c96a7d976ae9b`
- **Deterministic Replay Bundle:** `results/nephro_prism_replay.npz` (`220,564 B`, SHA-256 `7cde93169e6dadc3f2035591c846c1fcdfae80fafad68cc37512f263788dbfc0`).
- **Verification Suite:** `python -m pytest -v test_nephro_op16.py` (`6/6` PASS: SHA-256 pins, live `+1e9` test-patient corruption drift `0.000000e+00`, `0` shared vital-sign profiles across all 5 outer Cohort 3 folds, `0.000e+00` independent zero-shared-code 3-cohort replay across `1,614` clinical records, 3 forensic leakage audits, 5-seed null `0.4989 +/- 0.0169`, generic hygiene across all `*.py/*.md/*.json` & zero TabPFN AST audit).
- **Public Verification Repo:** `https://github.com/c1theo/BW-NEPHROLOGY-CKD-PRISM`
- **Compute & Budget Disclosure:** Local RTX 4060 8GB + CPU (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), `$0.00` cloud spend, `0` Colab VMs, `0` TabPFN weights.
