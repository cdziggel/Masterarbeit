import os
import sys
sys.path.append(r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer")
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import itertools
from sklearn.metrics import roc_auc_score
from scipy.stats import entropy
from scipy.ndimage import binary_fill_holes, label
from scipy.special import softmax
from FastSurferCNN.data_loader import data_utils as du

SUBREGIONS = {
    "necrotic":   [1],
    "edema":      [2],
    "enhancing":  [4],
}

FASTSURFER_CLASSES = {
    # Subcortical (lh)
    1:  "Cortical-WM (lh)",
    2:  "Lateral-Ventricle (lh)",
    3:  "Inf-Lat-Ventricle (lh)",
    4:  "Cerebellar-WM (lh)",
    5:  "Cerebellar-Cortex (lh)",
    6:  "Thalamus (lh)",
    7:  "Caudate (lh)",
    8:  "Putamen (lh)",
    9:  "Pallidum (lh)",
    10: "3rd-Ventricle",
    11: "4th-Ventricle",
    12: "Brain-Stem",
    13: "Hippocampus (lh)",
    14: "Amygdala (lh)",
    15: "CSF",
    16: "Accumbens (lh)",
    17: "Ventral-DC (lh)",
    18: "Choroid-Plexus (lh)",
    # Subcortical (rh)
    19: "Cortical-WM (rh)",
    20: "Lateral-Ventricle (rh)",
    21: "Inf-Lat-Ventricle (rh)",
    22: "Cerebellar-WM (rh)",
    23: "Cerebellar-Cortex (rh)",
    24: "Thalamus (rh)",
    25: "Caudate (rh)",
    26: "Putamen (rh)",
    27: "Pallidum (rh)",
    28: "Hippocampus (rh)",
    29: "Amygdala (rh)",
    30: "Accumbens (rh)",
    31: "Ventral-DC (rh)",
    32: "Choroid-Plexus (rh)",
    33: "WM-hypointensities",
    # Cortical (lh)
    34: "caudalanteriorcingulate (lh)",
    35: "caudalmiddlefrontal (lh)",
    36: "cuneus (lh)",
    37: "entorhinal (lh)",
    38: "fusiform (lh)",
    39: "inferiorparietal (lh)",
    40: "inferiortemporal (lh)",
    41: "isthmuscingulate (lh)",
    42: "lateraloccipital (lh)",
    43: "lateralorbitofrontal (lh)",
    44: "lingual (lh)",
    45: "medialorbitofrontal (lh)",
    46: "middletemporal (lh)",
    47: "parahippocampal (lh)",
    48: "paracentral (lh)",
    49: "parsopercularis (lh)",
    50: "parsorbitalis (lh)",
    51: "parstriangularis (lh)",
    52: "pericalcarine (lh)",
    53: "postcentral (lh)",
    54: "posteriorcingulate (lh)",
    55: "precentral (lh)",
    56: "precuneus (lh)",
    57: "rostralanteriorcingulate (lh)",
    58: "rostralmiddlefrontal (lh)",
    59: "superiorfrontal (lh)",
    60: "superiorparietal (lh)",
    61: "superiortemporal (lh)",
    62: "supramarginal (lh)",
    63: "transversetemporal (lh)",
    # Cortical (rh)
    64: "insula (lh)",
    65: "caudalanteriorcingulate (rh)",
    66: "cuneus (rh)",
    67: "isthmuscingulate (rh)",
    68: "lateralorbitofrontal (rh)",
    69: "lingual (rh)",
    70: "medialorbitofrontal (rh)",
    71: "parahippocampal (rh)",
    72: "paracentral (rh)",
    73: "pericalcarine (rh)",
    74: "postcentral (rh)",
    75: "posteriorcingulate (rh)",
    76: "precentral (rh)",
    77: "precuneus (rh)",
    78: "superiorfrontal (rh)",
    # Background
    0:  "Background",
}


# ─────────────────────────────────────────────
# Laden
# ─────────────────────────────────────────────

def load_prob(prob_path):
    diff_x, diff_y, diff_z = 16, 101, 16
    prob = np.load(prob_path)
    prob = prob[int(diff_x/2):,  int(diff_y/2+1):,  int(diff_z/2+1):,  :]
    prob = prob[:prob.shape[0]-int(diff_x/2),
                :prob.shape[1]-int(diff_y/2),
                :prob.shape[2]-int(diff_z/2-1), :]
    prob = softmax(prob, axis=-1)

    prob = np.swapaxes(prob, 1, 2)
    prob = np.flip(prob, axis=2)
    prob = np.flip(prob, axis=1)

    prob = np.flip(prob, axis=0)
    return prob

def load_nifti(path):
    arr = np.asarray(nib.load(path).get_fdata())
    arr = np.flip(arr, axis=0)
    return arr

# ─────────────────────────────────────────────
# Hilfsfunktionen
# ─────────────────────────────────────────────

def safe_mean(arr: np.ndarray) -> float:
    arr = np.asarray(arr)
    return float(arr.mean()) if arr.size else float("nan")


def safe_auc(y_true, y_score, max_voxels=200_000, seed=0):
    y_true  = np.asarray(y_true).astype(np.int8)
    y_score = np.asarray(y_score).astype(np.float32)

    if np.unique(y_true).size < 2:
        return np.nan

    n = y_true.size
    if n > max_voxels:
        rng   = np.random.default_rng(seed)
        idx   = rng.choice(n, size=max_voxels, replace=False)
        y_true  = y_true[idx]
        y_score = y_score[idx]
        if np.unique(y_true).size < 2:
            return np.nan

    return float(roc_auc_score(y_true, y_score))


def largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, num = label(mask)
    if num == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == np.argmax(counts)


def build_foreground_mask_from_t1(t1: np.ndarray, threshold: float = 1e-6) -> np.ndarray:
    mask = np.abs(t1) > threshold
    mask = binary_fill_holes(mask)
    mask = largest_component(mask)
    return mask.astype(bool)


# ─────────────────────────────────────────────
# Unsicherheitsmetriken
# ─────────────────────────────────────────────

def compute_entropy(prob: np.ndarray) -> np.ndarray:
    ent   = entropy(prob, axis=-1)
    C     = prob.shape[-1]
    return (ent / np.log(C)).astype(np.float32)


def compute_variation_ratio(prob: np.ndarray) -> np.ndarray:
    return (1.0 - np.max(prob, axis=-1)).astype(np.float32)


def compute_probability_margin(prob: np.ndarray) -> np.ndarray:
    sorted_p = np.sort(prob, axis=-1)
    p1 = sorted_p[..., -1]
    p2 = sorted_p[..., -2]
    return (1.0 - (p1 - p2)).astype(np.float32)


# ─────────────────────────────────────────────
# Berechnung & Speichern
# ─────────────────────────────────────────────

def compute_metrics_for_all_cases(data_root, out_root, prob_filename="probs_t1.npy"):
    os.makedirs(out_root, exist_ok=True)

    for case_id in sorted(os.listdir(data_root)):
        case_dir = os.path.join(data_root, case_id)
        if not os.path.isdir(case_dir):
            continue

        prob_path = os.path.join(case_dir, prob_filename)
        if not os.path.exists(prob_path):
            print(f"Keine Probs gefunden: {case_id}")
            continue

        print(f"Berechne Metriken: {case_id}")

        prob = load_prob(prob_path)

        ent = compute_entropy(prob)
        vr  = compute_variation_ratio(prob)
        pm  = compute_probability_margin(prob)

        out_case = os.path.join(out_root, case_id)
        os.makedirs(out_case, exist_ok=True)

        np.save(os.path.join(out_case, "entropy.npy"),           ent)
        np.save(os.path.join(out_case, "variation_ratio.npy"),   vr)
        np.save(os.path.join(out_case, "probability_margin.npy"), pm)


# ─────────────────────────────────────────────
# Auswertung
# ─────────────────────────────────────────────

def analyze_dataset(data_root, metrics_root, t1_filename="t1"):
    results = []

    for case_id in sorted(os.listdir(metrics_root)):
        case_metrics = os.path.join(metrics_root, case_id)
        if not os.path.isdir(case_metrics):
            continue

        ent_path = os.path.join(case_metrics, "entropy.npy")
        vr_path  = os.path.join(case_metrics, "variation_ratio.npy")
        pm_path  = os.path.join(case_metrics, "probability_margin.npy")

        if not all(os.path.exists(p) for p in [ent_path, vr_path, pm_path]):
            print(f"Fehlende Metriken: {case_id}")
            continue

        ent = np.load(ent_path)
        vr  = np.load(vr_path)
        pm  = np.load(pm_path)

        gt_path = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
        if not os.path.exists(gt_path):
            print(f"Keine GT gefunden: {case_id}")
            continue
        gt = np.asarray(nib.load(gt_path).get_fdata())
        gt =  load_nifti(gt_path)

        t1_path = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")
        if not os.path.exists(t1_path):
            print(f"Kein T1 gefunden: {case_id}")
            continue
        t1 = np.asarray(nib.load(t1_path).get_fdata())
        t1 = load_nifti(t1_path)
        foreground_mask = build_foreground_mask_from_t1(t1)

        tumor_mask = gt > 0
        nec_mask   = gt == 1
        ede_mask   = gt == 2
        enh_mask   = gt == 4

        res = {
            "case_id": case_id,

            "tumor_mean_entropy":    safe_mean(ent[tumor_mask]),
            "necrotic_mean_entropy": safe_mean(ent[nec_mask]),
            "edema_mean_entropy":    safe_mean(ent[ede_mask]),
            "enhancing_mean_entropy":safe_mean(ent[enh_mask]),

            "tumor_mean_vr":         safe_mean(vr[tumor_mask]),
            "necrotic_mean_vr":      safe_mean(vr[nec_mask]),
            "edema_mean_vr":         safe_mean(vr[ede_mask]),
            "enhancing_mean_vr":     safe_mean(vr[enh_mask]),

            "tumor_mean_pm":         safe_mean(pm[tumor_mask]),
            "necrotic_mean_pm":      safe_mean(pm[nec_mask]),
            "edema_mean_pm":         safe_mean(pm[ede_mask]),
            "enhancing_mean_pm":     safe_mean(pm[enh_mask]),

            "tumor_volume":          int(tumor_mask.sum()),
            "necrotic_volume":       int(nec_mask.sum()),
            "edema_volume":          int(ede_mask.sum()),
            "enhancing_volume":      int(enh_mask.sum()),

            "auc_entropy": safe_auc(
                tumor_mask[foreground_mask].astype(int).ravel(),
                ent[foreground_mask].ravel(),
                seed=hash(case_id) % (2**32)
            ),
            "auc_vr": safe_auc(
                tumor_mask[foreground_mask].astype(int).ravel(),
                vr[foreground_mask].ravel(),
                seed=hash(case_id) % (2**32)
            ),
            "auc_pm": safe_auc(
                tumor_mask[foreground_mask].astype(int).ravel(),
                pm[foreground_mask].ravel(),
                seed=hash(case_id) % (2**32)
            ),
        }

        results.append(res)

    return pd.DataFrame(results)


# ─────────────────────────────────────────────
# Vorhergesagte Klassen
# ─────────────────────────────────────────────

def analyze_predicted_classes(data_root, prob_root=None, prob_filename="probs_t1.npy", t1_filename="t1", top_k=10):
    prob_root = prob_root or data_root 
    tumor_counts_all   = {}
    healthy_counts_all = {}

    for case_id in sorted(os.listdir(prob_root)):
        case_dir_prob = os.path.join(prob_root, case_id)
        case_dir_data = os.path.join(data_root, case_id)
        if not os.path.isdir(case_dir_prob):
            continue

        prob_path = os.path.join(case_dir_prob, prob_filename)  
        gt_path   = os.path.join(case_dir_data, f"{case_id}_seg.nii.gz")  
        t1_path   = os.path.join(case_dir_data, f"{case_id}_{t1_filename}.nii.gz")  

        if not all(os.path.exists(p) for p in [prob_path, gt_path, t1_path]):
            print(f"Fehlende Dateien: {case_id}")
            continue

        print(f"Klassen: {case_id}")

        prob = load_prob(prob_path)
        

        gt = load_nifti(gt_path)
        t1 = load_nifti(t1_path)

        foreground_mask = build_foreground_mask_from_t1(t1)
        tumor_mask      = gt > 0
        healthy_mask    = foreground_mask & (gt == 0)

        if not np.any(tumor_mask) or not np.any(healthy_mask):
            continue

        pred = np.argmax(prob, axis=-1)

        for cls, cnt in enumerate(np.bincount(pred[tumor_mask],   minlength=prob.shape[-1])):
            if cnt > 0:
                tumor_counts_all[cls]   = tumor_counts_all.get(cls, 0)   + int(cnt)
        for cls, cnt in enumerate(np.bincount(pred[healthy_mask], minlength=prob.shape[-1])):
            if cnt > 0:
                healthy_counts_all[cls] = healthy_counts_all.get(cls, 0) + int(cnt)

    all_classes   = sorted(set(tumor_counts_all) | set(healthy_counts_all))
    total_tumor   = sum(tumor_counts_all.values())
    total_healthy = sum(healthy_counts_all.values())

    rows = []
    for cls in all_classes:
        tumor_freq   = tumor_counts_all.get(cls, 0)   / total_tumor   if total_tumor   > 0 else 0.0
        healthy_freq = healthy_counts_all.get(cls, 0) / total_healthy if total_healthy > 0 else 0.0
        rows.append({
            "class_id":     cls,
            "tumor_freq":   tumor_freq,
            "healthy_freq": healthy_freq,
            "combined_freq": tumor_freq + healthy_freq,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("combined_freq", ascending=False).head(top_k)
    df = df.sort_values("class_id").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────

def plot_predicted_classes(df_classes, class_names=None, save_path="predicted_classes_tumor_vs_healthy.png"):
    classes      = df_classes["class_id"].values.astype(int)
    healthy_freq = df_classes["healthy_freq"].values
    tumor_freq   = df_classes["tumor_freq"].values

    if class_names:
        class_labels = [class_names.get(c, str(c)) for c in classes]
    else:
        class_labels = [str(c) for c in classes]

    x     = np.arange(len(classes))
    width = 0.38

    plt.figure(figsize=(14, 5))
    plt.bar(x - width/2, healthy_freq, width, label="Kein Tumor")
    plt.bar(x + width/2, tumor_freq,   width, label="Tumor")
    plt.xlabel("Klassen", fontsize=14)
    plt.ylabel("Relative Häufigkeit", fontsize=14)
    plt.xticks(x, class_labels, fontsize=10, rotation=30, ha="right")
    plt.yticks(fontsize=14)
    plt.grid(axis="y", alpha=0.7)
    plt.gca().set_axisbelow(True)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")


def plot_uncertainty_comparison(df, save_path="uncertainty_comparison.png"):
    """Boxplot: Entropie/VR/PM im Tumor vs. gesundem Gewebe."""
    metrics = [
        ("tumor_mean_entropy", "Entropie"),
        ("tumor_mean_vr",      "Variation Ratio"),
        ("tumor_mean_pm",      "Prob. Margin"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, title) in zip(axes, metrics):
        vals = df[col].dropna().values
        ax.boxplot(vals, patch_artist=True)
        ax.set_title(title, fontsize=13)
        ax.set_ylabel("Unsicherheit", fontsize=12)
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")


def main():
    data_root = "data"
    prob_root = r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer\Output"

    # T1
    df_t1 = analyze_predicted_classes(
        data_root, prob_root=prob_root,
        prob_filename="probs_t1.npy", t1_filename="t1"
    )
    plot_predicted_classes(df_t1, class_names=FASTSURFER_CLASSES,
                           save_path="predicted_classes_t1.png")

    # T1ce
    df_t1ce = analyze_predicted_classes(
        data_root, prob_root=prob_root,
        prob_filename="probs_t1ce.npy", t1_filename="t1ce"
    )
    plot_predicted_classes(df_t1ce, class_names=FASTSURFER_CLASSES,
                           save_path="predicted_classes_t1ce.png")

    # T2
    df_t2 = analyze_predicted_classes(
        data_root, prob_root=prob_root,
        prob_filename="probs_flair.npy", t1_filename="t2"
    )
    plot_predicted_classes(df_t2, class_names=FASTSURFER_CLASSES,
                           save_path="predicted_classes_t2.png")

    # FLAIR
    df_flair = analyze_predicted_classes(
        data_root, prob_root=prob_root,
        prob_filename="probs_flair.npy", t1_filename="flair"
    )
    plot_predicted_classes(df_flair, class_names=FASTSURFER_CLASSES,
                           save_path="predicted_classes_flair.png")


if __name__ == "__main__":
    main()