"""
=====================================================================================
Advanced Biometric Systems and Security (AI461) - Assignment 1
User Authentication using Biometric Features
=====================================================================================

Author : Atharv Gupta
Roll No: U23AI084

PROBLEM STATEMENT
------------------
We are given a feature file containing 144-dimensional feature vectors extracted
from biometric images of 100 users. Each user contributed 10 image samples:
    - 5 samples captured at ENROLLMENT time      -> used as TRAINING set
    - 5 samples captured 6 months later           -> used as TEST set

For every test sample we compute a match score against:
    (a) its own user's enrollment template  -> GENUINE score
    (b) every other user's enrollment template -> IMPOSTER score

Two similarity/distance measures are evaluated independently:
    1. Euclidean Distance   (smaller value  = more similar)
    2. Cosine Similarity    (larger value   = more similar)

For each measure we report:
    A. Genuine score distribution
    B. Imposter score distribution
    C. FAR (False Acceptance Rate) vs threshold
    D. FRR (False Rejection Rate) vs threshold
    E. ROC curve (TAR vs FAR)
    F. Equal Error Rate (EER) and Decidability Index (d')

=====================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ------------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------------
import os

DATA_FILE = "biomet_data - biomet_data.csv"

OUTPUT_DIR = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
N_USERS     = 100
N_SAMPLES   = 10           # per user (5 enrollment + 5 test)
N_ENROLL    = 5
N_TEST      = 5
N_FEATURES  = 144
N_THRESH    = 500          # resolution of the threshold sweep

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------------------------------
# STEP 1: LOAD AND RESHAPE THE DATA
# ------------------------------------------------------------------------------------
# The CSV is stored as (144 features x 1000 samples), i.e. each COLUMN is one
# 144-D feature vector for one image sample. Columns are grouped in consecutive
# blocks of 10 -> the first 10 columns belong to user 1, the next 10 to user 2,
# and so on (verified empirically: within-user distances << across-user distances).
raw = np.loadtxt(DATA_FILE, delimiter=",")            # shape (144, 1000)
print(f"Raw data shape (features x samples): {raw.shape}")

samples = raw.T                                        # shape (1000, 144)
data = samples.reshape(N_USERS, N_SAMPLES, N_FEATURES)  # (100, 10, 144)
print(f"Reshaped data (users x samples x features): {data.shape}")

train = data[:, :N_ENROLL, :]   # (100, 5, 144)  enrollment / training set
test  = data[:, N_ENROLL:, :]   # (100, 5, 144)  probe / test set


# ------------------------------------------------------------------------------------
# STEP 2: BUILD ONE TEMPLATE PER USER
# ------------------------------------------------------------------------------------
# The enrollment template of a user is the mean of that user's 5 training
# feature vectors. This is a very common, simple template-generation strategy.
templates = train.mean(axis=1)   # (100, 144)


# ------------------------------------------------------------------------------------
# STEP 3: MATCHING (SCORE) FUNCTIONS
# ------------------------------------------------------------------------------------
def euclidean_distance(a, b):
    """Euclidean distance between two feature vectors. LOWER => more similar."""
    return np.linalg.norm(a - b)


def cosine_similarity(a, b):
    """Cosine similarity between two feature vectors. HIGHER => more similar."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ------------------------------------------------------------------------------------
# STEP 4: GENERATE GENUINE AND IMPOSTER SCORES
# ------------------------------------------------------------------------------------
# For every test sample (500 total = 100 users x 5 test samples):
#   - compare against its OWN template          -> 1 genuine score
#   - compare against the OTHER 99 templates    -> 99 imposter scores
#
# Total genuine comparisons  = 100 x 5             = 500
# Total imposter comparisons = 100 x 5 x 99         = 49,500
genuine_euclid, imposter_euclid = [], []
genuine_cosine, imposter_cosine = [], []

for user_id in range(N_USERS):
    for t in range(N_TEST):
        probe = test[user_id, t]
        for tmpl_id in range(N_USERS):
            d_euc = euclidean_distance(probe, templates[tmpl_id])
            d_cos = cosine_similarity(probe, templates[tmpl_id])
            if tmpl_id == user_id:
                genuine_euclid.append(d_euc)
                genuine_cosine.append(d_cos)
            else:
                imposter_euclid.append(d_euc)
                imposter_cosine.append(d_cos)

genuine_euclid  = np.array(genuine_euclid)
imposter_euclid = np.array(imposter_euclid)
genuine_cosine  = np.array(genuine_cosine)
imposter_cosine = np.array(imposter_cosine)

print(f"\nGenuine comparisons : {len(genuine_euclid)}  (expected 500)")
print(f"Imposter comparisons: {len(imposter_euclid)}  (expected 49500)")


# ------------------------------------------------------------------------------------
# STEP 5 (A & B): GENUINE / IMPOSTER SCORE DISTRIBUTIONS
# ------------------------------------------------------------------------------------
def plot_distributions(genuine, imposter, title, xlabel, fname):
    plt.figure(figsize=(7, 5))
    plt.hist(genuine, bins=40, alpha=0.6, density=True, color="seagreen", label="Genuine")
    plt.hist(imposter, bins=40, alpha=0.6, density=True, color="firebrick", label="Imposter")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Probability Density")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close()


plot_distributions(genuine_euclid, imposter_euclid,
                    "Genuine vs Imposter Distribution (Euclidean Distance)",
                    "Euclidean Distance", "A_B_distribution_euclidean.png")

plot_distributions(genuine_cosine, imposter_cosine,
                    "Genuine vs Imposter Distribution (Cosine Similarity)",
                    "Cosine Similarity", "A_B_distribution_cosine.png")


# ------------------------------------------------------------------------------------
# STEP 6 (C, D & E): FAR, FRR, and ROC
# ------------------------------------------------------------------------------------
def compute_far_frr(genuine, imposter, thresholds, higher_is_similar):
    """
    Sweep thresholds and compute FAR (False Acceptance Rate) and
    FRR (False Rejection Rate) at each threshold.

    - If higher_is_similar=True  (cosine): accept if score >= threshold
    - If higher_is_similar=False (Euclidean): accept if score <= threshold
    """
    far = np.zeros(len(thresholds))
    frr = np.zeros(len(thresholds))

    for i, t in enumerate(thresholds):
        if higher_is_similar:
            far[i] = np.mean(imposter >= t)      # imposters wrongly accepted
            frr[i] = np.mean(genuine < t)         # genuine wrongly rejected
        else:
            far[i] = np.mean(imposter <= t)
            frr[i] = np.mean(genuine > t)
    return far, frr


# Euclidean thresholds: sweep from 0 to max score observed
euc_all = np.concatenate([genuine_euclid, imposter_euclid])
euc_thresholds = np.linspace(euc_all.min(), euc_all.max(), N_THRESH)
far_euc, frr_euc = compute_far_frr(genuine_euclid, imposter_euclid,
                                    euc_thresholds, higher_is_similar=False)

# Cosine thresholds: similarity naturally lies in [-1, 1] (here mostly (0,1])
cos_all = np.concatenate([genuine_cosine, imposter_cosine])
cos_thresholds = np.linspace(cos_all.min(), cos_all.max(), N_THRESH)
far_cos, frr_cos = compute_far_frr(genuine_cosine, imposter_cosine,
                                    cos_thresholds, higher_is_similar=True)


def plot_far_frr(thresholds, far, frr, title, fname):
    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, far, label="FAR", color="crimson")
    plt.plot(thresholds, frr, label="FRR", color="navy")
    plt.title(title)
    plt.xlabel("Threshold")
    plt.ylabel("Error Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close()


plot_far_frr(euc_thresholds, far_euc, frr_euc,
             "FAR & FRR vs Threshold (Euclidean Distance)",
             "C_D_far_frr_euclidean.png")

plot_far_frr(cos_thresholds, far_cos, frr_cos,
             "FAR & FRR vs Threshold (Cosine Similarity)",
             "C_D_far_frr_cosine.png")


def plot_roc(far, frr, title, fname):
    tar = 1 - frr
    # sort by FAR for a clean monotonic curve
    order = np.argsort(far)
    plt.figure(figsize=(6, 6))
    plt.plot(far[order], tar[order], color="darkorange", lw=2)
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)  # chance line
    plt.title(title)
    plt.xlabel("False Acceptance Rate (FAR)")
    plt.ylabel("True Acceptance Rate (TAR = 1 - FRR)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close()


plot_roc(far_euc, frr_euc, "ROC Curve (Euclidean Distance)", "E_ROC_euclidean.png")
plot_roc(far_cos, frr_cos, "ROC Curve (Cosine Similarity)", "E_ROC_cosine.png")


# ------------------------------------------------------------------------------------
# STEP 7 (F): EQUAL ERROR RATE (EER) AND DECIDABILITY INDEX (d')
# ------------------------------------------------------------------------------------
def compute_eer(thresholds, far, frr):
    """
    EER is the point where FAR == FRR. We find the threshold index where the
    difference (FAR - FRR) changes sign and linearly interpolate.
    """
    diff = far - frr
    idx = np.where(np.diff(np.sign(diff)))[0]
    if len(idx) == 0:
        # fall back: point of minimum |FAR - FRR|
        i = np.argmin(np.abs(diff))
        return (far[i] + frr[i]) / 2, thresholds[i]

    i = idx[0]
    # linear interpolation between i and i+1
    x0, x1 = thresholds[i], thresholds[i + 1]
    f0, f1 = diff[i], diff[i + 1]
    t_eer = x0 - f0 * (x1 - x0) / (f1 - f0)
    far_at_eer = np.interp(t_eer, thresholds, far)
    frr_at_eer = np.interp(t_eer, thresholds, frr)
    eer = (far_at_eer + frr_at_eer) / 2
    return eer, t_eer


def decidability_index(genuine, imposter):
    """d' = |mu_genuine - mu_imposter| / sqrt((var_genuine + var_imposter) / 2)"""
    mu_g, mu_i = np.mean(genuine), np.mean(imposter)
    var_g, var_i = np.var(genuine), np.var(imposter)
    return abs(mu_g - mu_i) / np.sqrt((var_g + var_i) / 2)


eer_euc, t_eer_euc = compute_eer(euc_thresholds, far_euc, frr_euc)
eer_cos, t_eer_cos = compute_eer(cos_thresholds, far_cos, frr_cos)

dprime_euc = decidability_index(genuine_euclid, imposter_euclid)
dprime_cos = decidability_index(genuine_cosine, imposter_cosine)

results_summary = f"""
=====================================================================================
FINAL RESULTS SUMMARY
=====================================================================================
Metric                         | Euclidean Distance   | Cosine Similarity
--------------------------------------------------------------------------------------
Equal Error Rate (EER)         | {eer_euc*100:6.2f} %            | {eer_cos*100:6.2f} %
Threshold at EER               | {t_eer_euc:8.4f}            | {t_eer_cos:8.4f}
Decidability Index (d')        | {dprime_euc:8.4f}            | {dprime_cos:8.4f}
Genuine mean / std             | {np.mean(genuine_euclid):.3f} / {np.std(genuine_euclid):.3f}      | {np.mean(genuine_cosine):.3f} / {np.std(genuine_cosine):.3f}
Imposter mean / std            | {np.mean(imposter_euclid):.3f} / {np.std(imposter_euclid):.3f}      | {np.mean(imposter_cosine):.3f} / {np.std(imposter_cosine):.3f}
=====================================================================================

Interpretation:
- LOWER EER  => better system performance.
- HIGHER d'  => better separability between genuine and imposter distributions.
"""

print(results_summary)

with open(os.path.join(OUTPUT_DIR, "F_results_summary.txt"), "w") as f:
    f.write(results_summary)

# Combined EER/threshold plot (error-rate curves crossing at EER) for both metrics
def plot_eer(thresholds, far, frr, eer, t_eer, title, fname):
    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, far, label="FAR", color="crimson")
    plt.plot(thresholds, frr, label="FRR", color="navy")
    plt.axvline(t_eer, color="green", linestyle="--", label=f"EER threshold = {t_eer:.3f}")
    plt.axhline(eer, color="gray", linestyle=":", label=f"EER = {eer*100:.2f}%")
    plt.title(title)
    plt.xlabel("Threshold")
    plt.ylabel("Error Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close()


plot_eer(euc_thresholds, far_euc, frr_euc, eer_euc, t_eer_euc,
          "EER (Euclidean Distance)", "F_EER_euclidean.png")
plot_eer(cos_thresholds, far_cos, frr_cos, eer_cos, t_eer_cos,
          "EER (Cosine Similarity)", "F_EER_cosine.png")

# ------------------------------------------------------------------------------------
# STEP 8: SIDE-BY-SIDE COMPARISON PLOTS (Euclidean vs Cosine)
# ------------------------------------------------------------------------------------
# Since Euclidean scores are distances and Cosine scores are similarities, we
# normalize both to a common [0, 1] "genuineness" scale purely for overlay
# comparison plots: for Euclidean we flip and min-max normalize so that
# 1 = most similar (matches the cosine convention of "higher = more similar").
def normalize_similarity(genuine, imposter, higher_is_similar):
    all_scores = np.concatenate([genuine, imposter])
    lo, hi = all_scores.min(), all_scores.max()
    if higher_is_similar:
        g = (genuine - lo) / (hi - lo)
        i = (imposter - lo) / (hi - lo)
    else:
        g = 1 - (genuine - lo) / (hi - lo)
        i = 1 - (imposter - lo) / (hi - lo)
    return g, i


genuine_euclid_norm, imposter_euclid_norm = normalize_similarity(
    genuine_euclid, imposter_euclid, higher_is_similar=False)
genuine_cosine_norm, imposter_cosine_norm = normalize_similarity(
    genuine_cosine, imposter_cosine, higher_is_similar=True)

# --- 8.1 Genuine score comparison (normalized) ---
plt.figure(figsize=(7, 5))
plt.hist(genuine_euclid_norm, bins=40, alpha=0.55, density=True,
         color="steelblue", label="Genuine - Euclidean")
plt.hist(genuine_cosine_norm, bins=40, alpha=0.55, density=True,
         color="darkorange", label="Genuine - Cosine")
plt.title("Genuine Score Comparison: Euclidean vs Cosine (normalized)")
plt.xlabel("Normalized Similarity (1 = most similar)")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "G1_genuine_comparison.png"), dpi=150)
plt.close()

# --- 8.2 Imposter score comparison (normalized) ---
plt.figure(figsize=(7, 5))
plt.hist(imposter_euclid_norm, bins=40, alpha=0.55, density=True,
         color="steelblue", label="Imposter - Euclidean")
plt.hist(imposter_cosine_norm, bins=40, alpha=0.55, density=True,
         color="darkorange", label="Imposter - Cosine")
plt.title("Imposter Score Comparison: Euclidean vs Cosine (normalized)")
plt.xlabel("Normalized Similarity (1 = most similar)")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "G2_imposter_comparison.png"), dpi=150)
plt.close()

# --- 8.3 Combined ROC comparison ---
tar_euc = 1 - frr_euc
tar_cos = 1 - frr_cos
order_euc = np.argsort(far_euc)
order_cos = np.argsort(far_cos)

plt.figure(figsize=(6.5, 6.5))
plt.plot(far_euc[order_euc], tar_euc[order_euc], color="steelblue", lw=2,
         label=f"Euclidean (EER={eer_euc*100:.2f}%)")
plt.plot(far_cos[order_cos], tar_cos[order_cos], color="darkorange", lw=2,
         label=f"Cosine (EER={eer_cos*100:.2f}%)")
plt.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Chance line")
plt.title("ROC Comparison: Euclidean vs Cosine")
plt.xlabel("False Acceptance Rate (FAR)")
plt.ylabel("True Acceptance Rate (TAR = 1 - FRR)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "G3_ROC_comparison.png"), dpi=150)
plt.close()

# --- 8.4 FAR/FRR vs normalized threshold comparison ---
# Normalize threshold axes to [0, 1] so both curves can share an x-axis,
# using the same "1 = most similar" convention as above.
euc_all_min, euc_all_max = euc_all.min(), euc_all.max()
thr_euc_norm = 1 - (euc_thresholds - euc_all_min) / (euc_all_max - euc_all_min)
cos_all_min, cos_all_max = cos_all.min(), cos_all.max()
thr_cos_norm = (cos_thresholds - cos_all_min) / (cos_all_max - cos_all_min)

plt.figure(figsize=(7.5, 5.5))
plt.plot(thr_euc_norm, far_euc, color="steelblue", lw=2, linestyle="-", label="FAR - Euclidean")
plt.plot(thr_euc_norm, frr_euc, color="steelblue", lw=2, linestyle="--", label="FRR - Euclidean")
plt.plot(thr_cos_norm, far_cos, color="darkorange", lw=2, linestyle="-", label="FAR - Cosine")
plt.plot(thr_cos_norm, frr_cos, color="darkorange", lw=2, linestyle="--", label="FRR - Cosine")
plt.title("FAR/FRR Comparison: Euclidean vs Cosine (normalized threshold)")
plt.xlabel("Normalized Threshold (1 = most similar)")
plt.ylabel("Error Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "G4_FAR_FRR_comparison.png"), dpi=150)
plt.close()

# --- 8.5 EER & Decidability Index bar chart comparison ---
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

axes[0].bar(["Euclidean", "Cosine"], [eer_euc * 100, eer_cos * 100],
            color=["steelblue", "darkorange"])
axes[0].set_title("Equal Error Rate (EER) Comparison")
axes[0].set_ylabel("EER (%)")
for i, v in enumerate([eer_euc * 100, eer_cos * 100]):
    axes[0].text(i, v + 0.1, f"{v:.2f}%", ha="center", fontweight="bold")
axes[0].grid(alpha=0.3, axis="y")

axes[1].bar(["Euclidean", "Cosine"], [dprime_euc, dprime_cos],
            color=["steelblue", "darkorange"])
axes[1].set_title("Decidability Index (d') Comparison")
axes[1].set_ylabel("d'")
for i, v in enumerate([dprime_euc, dprime_cos]):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
axes[1].grid(alpha=0.3, axis="y")

plt.suptitle("Performance Comparison: Euclidean vs Cosine")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "G5_EER_dprime_comparison.png"), dpi=150)
plt.close()

print("Comparison plots saved: G1_genuine_comparison.png, G2_imposter_comparison.png, "
      "G3_ROC_comparison.png, G4_FAR_FRR_comparison.png, G5_EER_dprime_comparison.png")

print(f"\nAll plots and results saved to: {OUTPUT_DIR}")
