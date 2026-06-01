import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from scipy.stats import entropy
from scipy.ndimage import binary_fill_holes, label
from scipy.special import softmax
import itertools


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

def safe_mean(arr):
    arr = np.asarray(arr)
    return float(arr.mean()) if arr.size else float("nan")


def safe_auc(y_true, y_score, max_voxels=200_000, seed=0):
    y_true  = np.asarray(y_true).astype(np.int8)
    y_score = np.asarray(y_score).astype(np.float32)
    if np.unique(y_true).size < 2:
        return np.nan
    n = y_true.size
    if n > max_voxels:
        rng    = np.random.default_rng(seed)
        idx    = rng.choice(n, size=max_voxels, replace=False)
        y_true  = y_true[idx]
        y_score = y_score[idx]
        if np.unique(y_true).size < 2:
            return np.nan
    return float(roc_auc_score(y_true, y_score))


def build_foreground_mask(t1, threshold=1e-6):
    mask = np.abs(t1) > threshold
    mask = binary_fill_holes(mask)
    labeled, num = label(mask)
    if num == 0:
        return mask.astype(bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return (labeled == np.argmax(counts)).astype(bool)


# ─────────────────────────────────────────────
# Unsicherheitsmetriken
# ─────────────────────────────────────────────

def compute_metrics(prob):
    C   = prob.shape[-1]
    ent = (entropy(prob, axis=-1) / np.log(C)).astype(np.float32)
    vr  = (1.0 - np.max(prob, axis=-1)).astype(np.float32)
    sorted_p = np.sort(prob, axis=-1)
    pm  = (1.0 - (sorted_p[..., -1] - sorted_p[..., -2])).astype(np.float32)
    return ent, vr, pm


# ─────────────────────────────────────────────
# Berechnung & Speichern
# ─────────────────────────────────────────────

def compute_all_metrics(data_root, out_root, prob_root=None, prob_filename="probs_t1.npy", suffix="", overwrite=False):
    prob_root = prob_root or data_root  
    os.makedirs(out_root, exist_ok=True)

    for case_id in sorted(os.listdir(prob_root)):  
        case_dir  = os.path.join(prob_root, case_id)  
        prob_path = os.path.join(case_dir, prob_filename)
        if not os.path.isdir(case_dir) or not os.path.exists(prob_path):
            continue

        out_case = os.path.join(out_root, case_id)
        os.makedirs(out_case, exist_ok=True)


        print(f"Berechne: {case_id}")
        prob = load_prob(prob_path)
        ent, vr, pm = compute_metrics(prob)

        np.save(os.path.join(out_case, f"entropy{suffix}.npy"),            ent)
        np.save(os.path.join(out_case, f"variation_ratio{suffix}.npy"),    vr)
        np.save(os.path.join(out_case, f"probability_margin{suffix}.npy"), pm)


# ─────────────────────────────────────────────
# Auswertung
# ─────────────────────────────────────────────

def analyze_dataset(data_root, metrics_root, t1_filename="t1", suffix=""):
    results = []

    for case_id in sorted(os.listdir(metrics_root)):
        out_case = os.path.join(metrics_root, case_id)
        paths = {
            "ent": os.path.join(out_case, f"entropy{suffix}.npy"),
            "vr":  os.path.join(out_case, f"variation_ratio{suffix}.npy"),
            "pm":  os.path.join(out_case, f"probability_margin{suffix}.npy"),
        }
        if not all(os.path.exists(p) for p in paths.values()):
            print(f"Fehlende Metriken: {case_id}")
            continue

        ent = np.load(paths["ent"])
        vr  = np.load(paths["vr"])
        pm  = np.load(paths["pm"])

        gt_path = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
        t1_path = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")
        if not os.path.exists(gt_path) or not os.path.exists(t1_path):
            print(f"Fehlende Dateien: {case_id}")
            continue

        gt = load_nifti(gt_path)
        t1 = load_nifti(t1_path)

        fg   = build_foreground_mask(t1)
        masks = {
            "tumor":     gt > 0,
            "healthy":   fg & (gt == 0),
            "necrotic":  gt == 1,
            "edema":     gt == 2,
            "enhancing": gt == 4,
        }

        res = {"case_id": case_id}

        for region, mask in masks.items():
            for m in ["ent", "vr", "pm"]:
                metric_name = {"ent": "entropy", "vr": "vr", "pm": "pm"}[m]
                res[f"{region}_mean_{metric_name}"] = safe_mean(
                    {"ent": ent, "vr": vr, "pm": pm}[m][mask]
                )

        for region in ["tumor", "necrotic", "edema", "enhancing"]:
            res[f"{region}_volume"] = int(masks[region].sum())

        y_true = masks["tumor"][fg].astype(int).ravel()
        for m, arr in [("entropy", ent), ("vr", vr), ("pm", pm)]:
            res[f"auc_{m}"] = safe_auc(
                y_true, arr[fg].ravel(),
                seed=hash(case_id) % (2**32)
            )

        results.append(res)

    return pd.DataFrame(results)


def build_compare_df(df):

    rows = []
    for region, label_name in [
        ("necrotic",  "Nekrotisch"),
        ("edema",     "Edema"),
        ("enhancing", "Fortgeschritten"),
    ]:
        row = {"Region": label_name}
        for m in ["entropy", "vr", "pm"]:
            col  = f"{region}_mean_{m}"
            vals = df[col].dropna().values
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"]  = float(np.std(vals))
        row["n"] = int(len(df))
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────

def _boxplot(data, labels, ylabel, save_path):
    plt.figure(figsize=(5, 4))
    plt.boxplot(data, labels=labels, patch_artist=True,
                boxprops=dict(facecolor="#5DADE2", color="black"),
                medianprops=dict(color="black"),
                whiskerprops=dict(color="black"),
                capprops=dict(color="black"))
    plt.xticks(rotation=30, fontsize=14)
    plt.yticks(fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.grid(axis="y", linestyle="-", alpha=0.7)
    plt.gca().set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")


def plot_all_boxplots(df):
    regions = ["healthy", "necrotic", "edema", "enhancing"]
    labels  = ["Kein Tumor", "Nekrotisch", "Edema", "Fortgeschritten"]

    for metric, ylabel, filename in [
        ("entropy", "Normierte Entropie",  "boxplot_subregions_entropy.png"),
        ("vr",      "Variation Ratio",     "boxplot_subregions_vr.png"),
        ("pm",      "Probability Margin",  "boxplot_subregions_pm.png"),
    ]:
        _boxplot(
            data=[df[f"{r}_mean_{metric}"].dropna().values for r in regions],
            labels=labels,
            ylabel=ylabel,
            save_path=filename,
        )


def plot_compare_subregions(compare_df):
    labels = compare_df["Region"].values
    x      = np.arange(len(labels))
    width  = 0.25

    plt.figure(figsize=(7, 4))
    for i, (m, label_name) in enumerate([
        ("entropy", "Entropie"),
        ("vr",      "Variation Ratio"),
        ("pm",      "Probability Margin"),
    ]):
        plt.bar(x + (i-1)*width, compare_df[f"{m}_mean"], width,
                yerr=compare_df[f"{m}_std"], capsize=6, label=label_name)

    plt.xticks(x, labels, fontsize=14)
    plt.yticks(fontsize=14)
    plt.ylabel("Mittlere Unsicherheit", fontsize=14)
    plt.grid(axis="y", linestyle="-", alpha=0.7)
    plt.gca().set_axisbelow(True)
    plt.legend(fontsize=14, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    plt.tight_layout()
    plt.savefig("compare_subregions.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gespeichert: compare_subregions_t1.png")


def plot_volume_vs_entropy(df):
    plt.figure(figsize=(5, 4))
    for region, label_name, color in [
        ("necrotic",  "Nekrotisch",     "#5DE264"),
        ("edema",     "Edema",          "#7C76D7"),
        ("enhancing", "Fortgeschritten","#F54141"),
    ]:
        plt.scatter(df[f"{region}_volume"], df[f"{region}_mean_entropy"],
                    label=label_name, alpha=0.7, color=color)
    plt.xlabel("Volumen", fontsize=14)
    plt.ylabel("Normierte Entropie", fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(alpha=0.7)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig("scatter_volume_entropy.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gespeichert: scatter_volume_entropy.png")


def main():
    data_root = "data"
    out_root  = "derived/metrics"
    prob_root = r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer\Output"

    # T1
    compute_all_metrics(data_root, out_root,
                        prob_root=prob_root,
                        prob_filename="probs_t1.npy",
                        suffix="_t1")
    df_t1 = analyze_dataset(data_root, out_root,
                             t1_filename="t1", suffix="_t1")
    df_t1.to_csv("results_t1.csv", index=False)
    plot_all_boxplots(df_t1, suffix="_t1")
    plot_compare_subregions(build_compare_df(df_t1), suffix="_t1")
    plot_volume_vs_entropy(df_t1, suffix="_t1")

    # T1ce
    compute_all_metrics(data_root, out_root,
                        prob_root=prob_root,
                        prob_filename="probs_t1ce.npy",
                        suffix="_t1ce")
    df_t1ce = analyze_dataset(data_root, out_root,
                               t1_filename="t1ce", suffix="_t1ce")
    df_t1ce.to_csv("results_t1ce.csv", index=False)
    plot_all_boxplots(df_t1ce, suffix="_t1ce")
    plot_compare_subregions(build_compare_df(df_t1ce), suffix="_t1ce")
    plot_volume_vs_entropy(df_t1ce, suffix="_t1ce")

    # FLAIR
    compute_all_metrics(data_root, out_root,
                        prob_root=prob_root,
                        prob_filename="probs_flair.npy",
                        suffix="_flair")
    df_flair = analyze_dataset(data_root, out_root,
                                t1_filename="flair", suffix="_flair")
    df_flair.to_csv("results_flair.csv", index=False)
    plot_all_boxplots(df_flair, suffix="_flair")
    plot_compare_subregions(build_compare_df(df_flair), suffix="_flair")
    plot_volume_vs_entropy(df_flair, suffix="_flair")

    # T2
    compute_all_metrics(data_root, out_root,
                        prob_root=prob_root,
                        prob_filename="probs_flair.npy",  
                        suffix="_t2")
    df_t2 = analyze_dataset(data_root, out_root,
                             t1_filename="t2", suffix="_t2")
    df_t2.to_csv("results_t2.csv", index=False)
    plot_all_boxplots(df_t2, suffix="_t2")
    plot_compare_subregions(build_compare_df(df_t2), suffix="_t2")
    plot_volume_vs_entropy(df_t2, suffix="_t2")


if __name__ == "__main__":
    main()