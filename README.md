# Probabilistic Classifier Reliability

**Probability Calibration, Conformal Prediction, and Cost-Sensitive Decision Analysis Across Clinical Genomics and Credit Risk**

High ranking accuracy (ROC-AUC) alone does not guarantee that a probabilistic classifier can be trusted in high-stakes decisions. This repository implements a unified reliability framework — combining **probability calibration**, **distribution-free conformal prediction**, **cost-sensitive decision thresholding**, and **temporal distribution-shift evaluation** — with core statistical routines written **from scratch in pure NumPy**, and evaluates it end-to-end across two structurally distinct domains:

1. **Clinical Genomics ([ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/)):** Pathogenic vs. benign classification of missense SNVs using the [`research-v3`](https://github.com/erenahmet17/clinvar-pathogenicity-classifier) XGBoost model trained on 9 dbNSFP scores after diagnosing and removing allele-frequency circularity (`65,883` labeled variants + `4,541` October temporal release + `296,417` Variants of Uncertain Significance).
2. **Credit Risk ([LendingClub](https://www.kaggle.com/datasets/wordsforthewise/lending-club)):** 36-month personal loan default prediction (`198,979` unique resolved loans) comparing 23 vs. 60 features in 2014 (`Logistic Regression` & `XGBoost`) and temporal transfer from 2011 (`9.93%` default rate) to January 2016 (`14.35%` default rate).

<p align="center">
  <img src="figures/framework_overview.png" alt="Unified Reliability Framework Overview" width="760">
</p>

---

## Key Findings at a Glance

| Reliability Dimension | ClinVar Genomics (Variant Test / Oct Shift) | LendingClub Credit Risk (2014 B / Jan 2016 Shift) |
| :--- | :--- | :--- |
| **Positive Class Rate** | `38.00%` (Oct: `34.00%`) | `13.75%` (Jan 2016: `14.35%`) |
| **Base Model ROC-AUC** | `0.9706` (Oct: `0.9727`) | `0.6803` (Jan 2016 LR: `0.6385`) |
| **Aggregate Raw ECE ($M = 10$)** | `0.0092` (within noise floor; Oct: `0.0191`) | `0.0048` (Jan 2016 LR: `0.0327`) |
| **Critical Calibration Pitfall** | Missing-AF subgroup has `ECE = 0.1237` (opposite-sign biases cancel out globally) | Platt & isotonic maps fitted on 2011 loans **worsened** Brier & ECE under Jan 2016 shift |
| **95% Standard Conformal (All / Pos.)** | `94.87%` / `92.95%` (`8.38%` uncertain sets) | `94.89%` / `62.82%` (`40.67%` uncertain sets) |
| **95% Class-Conditional (All / Pos.)** | `95.19%` / `94.70%` (`9.20%` uncertain sets) | `95.03%` / `95.82%` (`77.49%` uncertain sets) |
| **Cost Reduction at $r = 10$ ($0.5 \to t^*$)** | `0.4760 -> 0.2226` (`-53.2%`) | `1.3727 -> 0.7463` (`-45.6%`) |
| **Domain-Specific Decision Finding** | Missing-AF subgroup regret jumps to `150` cost units / 1,000 variants | Fixed class-average threshold lowered fixed cost yet cut realized nominal cash by **`-$524,340`** |
| **Temporal Shift (95% Std $\to$ Weighted)** | `95.07% -> 94.76%` (ACI: `94.87%`) | `92.72% -> 93.76%` (partial recovery under conditional drift) |

---

## Visual Highlights

### 1. Strong Aggregate Calibration Masks Severe Subgroup Bias & Decision Regret (ClinVar)
On the ClinVar variant test set ($n = 5,261$), raw XGBoost probabilities sit right inside the finite-sample ECE noise floor (`0.0092`, vs. 500-draw perfect-calibration mean `0.0087`). Yet splitting by gnomAD allele frequency (AF) availability reveals severe opposite-sign biases — severe underconfidence when AF is missing (`ECE = 0.1237`) and overconfidence when AF is observed (`ECE = 0.0489`) — which cancel out in aggregate ECE but translate into **150–181 units of decision regret per 1,000 variants** at $c_{\text{FN}} / c_{\text{FP}} = 10$.

<p align="center">
  <img src="figures/clinvar_subgroup_calibration.png" alt="ClinVar Subgroup Calibration" width="840">
</p>

<p align="center">
  <img src="figures/clinvar_decision_regret.png" alt="ClinVar Decision Regret by Subgroup" width="840">
</p>

### 2. Minority-Class Coverage vs. Uncertainty Trade-Off (LendingClub)
Under 95% target coverage on LendingClub 2014 (`13.75%` default rate, `AUC = 0.6803`), standard split conformal prediction achieves `94.89%` overall coverage by covering `100%` of fully paid loans while missing over a third of defaults (`62.82%` default coverage). **Class-conditional (Mondrian) conformal prediction** restores default coverage to `95.82%`, at the cost of flagging `77.49%` of loans as ambiguous `{0, 1}` sets (leaving `22.51%` single-label decisions). Under January 2016 temporal shift, density-ratio weighted conformal partially recovers coverage (`92.72% -> 93.76%`) but cannot reach `95%` because conditional default risk $P(Y=1 \mid X)$ shifted alongside covariates.

<p align="center">
  <img src="figures/lendingclub_conformal_coverage.png" alt="LendingClub Conformal Coverage and Single-Label Rates" width="840">
</p>

### 3. Fixed Cost-Ratio Thresholding vs. Realized Nominal Cash Flow (LendingClub)
Calibrating fixed class-average gains (`c_FP = 15.95%` of funded principal) and default losses (`c_FN = 35.04%`) on 2014 loans yields a theoretical rejection threshold of $t^* = 31.28\%$. Moving from $0.50 \to 31.28\%$ lowers the fixed-cost objective (`4.815% -> 4.801%`), **yet reduces realized nominal net cash by `$524,339.95` (`-$16.13/loan`, 95% bootstrap CI `[-$24.26, -$7.91]`)**. The 708 newly rejected fully paid loans near the risk boundary carried higher interest rates (`23.37%` realized net return vs. `15.95%` portfolio average), demonstrating that risk-based pricing heterogeneity breaks constant-cost decision rules.

<p align="center">
  <img src="figures/lendingclub_cash_impact.png" alt="LendingClub Realized Nominal Cash Difference per Loan" width="840">
</p>

---

## Repository Structure

```text
probabilistic-classifier-reliability/
├── kod/                              # Pure NumPy reliability core & ClinVar analysis pipeline
│   ├── metrikler.py                  # Brier score, ECE, reliability bin stats, ECE noise floor
│   ├── uyumlu.py                     # Split, class-conditional, group-conditional, APS, weighted, ACI
│   ├── karar.py                      # Bayes threshold t*, expected/observed cost, oracle threshold, regret
│   ├── kapsama_ozeti.py              # Coverage & prediction-set distribution summaries
│   ├── veri.py                       # ClinVar research-v3 split loader (portable via CLINVAR_REPO_DIR)
│   ├── ekim_ham_skor.py              # October release raw-score inference helper
│   ├── vus_veri.py                   # 296,417 VUS & reclassified-VUS cohort preparation
│   ├── analiz_01_kalibrasyon.py      # Raw calibration & subgroup diagnostics
│   ├── analiz_02_kalibrasyon_yontemleri.py  # Global & diagnostic group-wise Platt / isotonic scaling
│   ├── analiz_03_uyumlu_tahmin.py    # Split & conditional conformal + 100-split stability
│   ├── analiz_04_karar_esigi.py      # Cost-sensitive thresholds & subgroup regret
│   ├── analiz_05_zamansal.py         # Temporal validation, density-ratio weighting & ACI
│   ├── analiz_06_vus.py              # VUS prediction-set evaluation
│   ├── analiz_07_aps.py              # Randomized Adaptive Prediction Sets (100 seeds)
│   ├── analiz_08_tavtigian.py        # Bayesian probability-interval calibration (Wilson CIs)
│   └── grafikler.py, aps_grafik.py, tavtigian_grafik.py, vus_grafikleri.py
├── lendingclub/                      # End-to-end LendingClub credit-risk study
│   ├── kod/
│   │   ├── 01_veri_hazirligi.ipynb   # Leakage audit, 2014 (23/60 feat) & 2011->2016 splits
│   │   ├── 02_model_secimi.ipynb     # 5-fold stratified CV (LR & XGBoost)
│   │   ├── 03_son_modeller.ipynb     # Final test evaluation & paired bootstrap (37 credit-bureau features)
│   │   ├── 04_kalibrasyon.ipynb      # Platt & isotonic scaling, decile risk groups, 2016 degradation
│   │   ├── 05_uyumlu_tahmin.ipynb    # Standard, class-conditional & APS conformal sets + 100 splits
│   │   ├── 06_karar_esigi.ipynb      # Fixed cost ratios, recovery-based thresholds & nominal USD cash
│   │   ├── 07_zamansal_kayma.ipynb   # Out-of-fold period classifier & weighted conformal under drift
│   │   ├── modelleme.py, kalibrasyon.py, kredi_kapsama.py, kredi_karar.py, kredi_tahsilat.py
│   │   ├── kayma_verisi.py, kayma_agirlik.py, kayma_kapsama.py
│   │   └── model_grafik.py, kalibrasyon_grafik.py, kapsama_grafik.py, karar_grafik.py, kayma_grafik.py
│   ├── ciktilar/                     # Aggregated LendingClub experiment summary CSVs
│   └── veri/hazir/ozellikler.json    # Exact 23 / 60 / 18 feature lists
├── ciktilar/                         # Aggregated ClinVar experiment summary CSVs
├── figures/                          # Showcase figures rendered for this README
├── requirements.txt
└── LICENSE
```

*(Module and CSV identifiers are preserved in Turkish to maintain exact reproducibility with the underlying analysis pipeline.)*

---

## Reproducing the Experiments

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Datasets (Excluded from Git due to Size)
- **ClinVar base predictions (`research-v3`):** Generated via the companion repository [`clinvar-pathogenicity-classifier`](https://github.com/erenahmet17/clinvar-pathogenicity-classifier). Point `CLINVAR_REPO_DIR` to your local clone (defaults to `../ClinVar`), then run `kod/analiz_01_kalibrasyon.py` through `kod/analiz_08_tavtigian.py`.
- **LendingClub raw loans:** Download `accepted_2007_to_2018Q4.csv.gz` from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club), place it under `lendingclub/veri/ham/`, and execute notebooks `01_veri_hazirligi.ipynb` through `07_zamansal_kayma.ipynb` in order.

All aggregated result tables (`ciktilar/*.csv` and `lendingclub/ciktilar/*.csv`) are already committed so every reported metric can be inspected directly without downloading raw datasets.

---

## Core References
- Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML.
- Platt (1999), *Probabilistic Outputs for Support Vector Machines*; Zadrozny & Elkan (2002), *Transforming Classifier Scores into Accurate Multiclass Probability Estimates*, KDD.
- Vovk, Gammerman & Shafer (2005), *Algorithmic Learning in a Random World*; Angelopoulos & Bates (2023), *Conformal Prediction: A Gentle Introduction*.
- Romano, Sesia & Candès (2020), *Classification with Valid and Adaptive Coverage (APS)*, NeurIPS.
- Tibshirani et al. (2019), *Conformal Prediction Under Covariate Shift*, NeurIPS; Gibbs & Candès (2021), *Adaptive Conformal Inference Under Distribution Shift*, NeurIPS.
- Elkan (2001), *The Foundations of Cost-Sensitive Learning*, IJCAI.
- Tavtigian et al. (2018), *Modeling the ACMG/AMP Variant Classification Guidelines as a Bayesian Classification Framework*, Genetics in Medicine; Grimm et al. (2015), *Circularity in Missense Variant Evaluation*, Human Mutation.

## License
[MIT License](LICENSE) — Ahmet Eren Tutus
