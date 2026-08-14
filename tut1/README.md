# User Authentication using Biometric Features — README

## 1. Files
- `biometric_authentication.py` — complete implementation (single script, run top to bottom).
- `outputs/` — all generated plots (PNG) and the results summary (`F_results_summary.txt`).

## 2. Dataset Handling
The provided `biomet_data.csv` stores data as **144 rows × 1000 columns**, i.e.
each **column** is one 144‑dimensional feature vector belonging to one image sample
(not each row, as one might assume at first glance). We therefore transpose the
matrix to get **1000 samples × 144 features**.

The 1000 columns are organized in **consecutive blocks of 10** — the first 10
columns are User 1's 10 samples, the next 10 are User 2's, and so on for 100 users.
This was verified empirically: the mean Euclidean distance between samples within
the same 10‑column block (~560) is far lower than between blocks (~1400–1500),
confirming intra‑user samples cluster together as expected.

For each user, samples 1–5 (columns 0–4 of their block) are used as the
**enrollment/training set**, and samples 6–10 are used as the **test/probe set**,
per the assignment instructions.

## 3. Pipeline
1. **Reshape** data to `(100 users, 10 samples, 144 features)`, split into
   `train` (5 enrollment samples/user) and `test` (5 probe samples/user).
2. **Template generation**: each user's template = mean of their 5 enrollment
   feature vectors → `(100, 144)` template matrix.
3. **Matching**: every one of the 500 test samples (100 users × 5) is compared
   against all 100 templates:
   - Comparison against its *own* user's template → **genuine score** (500 total)
   - Comparison against the other 99 templates → **imposter score** (49,500 total)
   - Computed with both **Euclidean distance** and **Cosine similarity**.
4. **Distributions (A, B)**: genuine vs. imposter score histograms for each metric.
5. **FAR / FRR (C, D)**: threshold is swept across the observed score range.
   - Euclidean (distance, lower = more similar): accept if `score ≤ threshold`.
   - Cosine (similarity, higher = more similar): accept if `score ≥ threshold`.
6. **ROC (E)**: True Acceptance Rate (`1 − FRR`) plotted against FAR across all thresholds.
7. **EER & Decidability Index (F)**:
   - EER = point where the FAR and FRR curves cross (found via linear interpolation
     of the sign change of `FAR − FRR`).
   - Decidability index `d' = |μ_genuine − μ_imposter| / sqrt((σ²_genuine + σ²_imposter)/2)`.

## 4. Results (from this run)

| Metric | Euclidean Distance | Cosine Similarity |
|---|---|---|
| EER | 11.68% | 8.31% |
| Decidability Index (d') | 1.76 | 1.93 |

## 5. Which measure performs better?
**Cosine similarity outperforms Euclidean distance** on this dataset: it achieves
a lower Equal Error Rate (8.31% vs 11.68%) and a higher decidability index
(1.93 vs 1.76), meaning it produces better-separated, more distinguishable
genuine and imposter score distributions. This is a common outcome for
high-dimensional feature vectors, where cosine similarity is less sensitive to
overall magnitude/scale differences between feature vectors (e.g. varying
illumination or contrast across capture sessions) and instead focuses on the
*direction*/pattern of the feature vector, which is more discriminative for
identity.

## 6. Comparison Plots (Euclidean vs Cosine, overlaid)
Since Euclidean distance (lower = better) and cosine similarity (higher = better)
live on different scales, direct comparison plots normalize both to a common
`[0, 1]` "genuineness" scale (1 = most similar) purely for visual overlay —
the underlying FAR/FRR/EER numbers are still computed on raw scores.

- `G1_genuine_comparison.png` — genuine score distributions, both metrics overlaid.
- `G2_imposter_comparison.png` — imposter score distributions, both metrics overlaid.
- `G3_ROC_comparison.png` — both ROC curves on one plot (visually confirms Cosine
  dominates Euclidean — its curve sits above and to the left).
- `G4_FAR_FRR_comparison.png` — FAR and FRR curves for both metrics on a shared
  normalized threshold axis.
- `G5_EER_dprime_comparison.png` — bar chart comparing EER and decidability index
  side by side.

## 7. How to Run
```bash
python3 biometric_authentication.py
```
Requires: `numpy`, `matplotlib`. Output plots are written to `outputs/`.
