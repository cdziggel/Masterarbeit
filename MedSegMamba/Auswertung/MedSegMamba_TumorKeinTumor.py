import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc
from scipy.stats import entropy
from scipy.ndimage import binary_fill_holes, label
from scipy.special import softmax
from nilearn.image import resample_img
from scipy.stats import wilcoxon, sem
SUBREGIONS = {
    "necrotic":  1,
    "edema":     2,
    "enhancing": 4,
}


# ─────────────────────────────────────────────
# Laden
# ─────────────────────────────────────────────

def load_prob(prob_path, nu_mgz_path, gt_path):
    gt_img     = nib.load(gt_path)
    lia_affine = nib.load(nu_mgz_path).affine
    prob_raw   = np.load(prob_path).astype(np.float32)

    prob = np.zeros(gt_img.shape + (32,), dtype=np.float32)
    for c in range(32):
        prob_img     = nib.Nifti1Image(prob_raw[c], affine=lia_affine)
        prob[..., c] = resample_img(prob_img,
                                    target_affine=gt_img.affine,
                                    target_shape=gt_img.shape,
                                    interpolation='linear').get_fdata()
        
        
    prob = prob[::-1, :, :, :]
    prob = np.clip(prob, 0, 1)
    
    prob = np.ascontiguousarray(prob)

    brain = prob.sum(axis=-1) > 0
    print(f"Prob shape: {prob.shape}")
    print(f"Max prob Median: {np.median(prob.max(axis=-1)[brain]):.4f}")

    return prob



def load_nifti(path):
    arr = np.asarray(nib.load(path).get_fdata())
    arr = np.flip(arr, axis=0)
    return arr

# ─────────────────────────────────────────────
# Hilfsfunktionen
# ─────────────────────────────────────────────

def safe_mean(arr):
    arr = np.asarray(arr, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else np.nan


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
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return np.nan


def build_foreground_mask(t1, threshold=1e-6):
    mask = np.abs(t1) > threshold
    mask = binary_fill_holes(mask)
    labeled, num = label(mask)
    if num == 0:
        return mask.astype(bool)
    counts    = np.bincount(labeled.ravel())
    counts[0] = 0
    return (labeled == np.argmax(counts)).astype(bool)


# ─────────────────────────────────────────────
# Unsicherheitsmetriken
# ─────────────────────────────────────────────

def compute_metrics(prob):

    C    = prob.shape[-1]
    ent  = (entropy(prob, axis=-1) / np.log(C)).astype(np.float32)
    vr   = (1.0 - np.max(prob, axis=-1)).astype(np.float32)
    top2 = np.partition(prob, -2, axis=-1)[..., -2:]
    pm   = (1.0 - (np.max(top2, axis=-1) - np.min(top2, axis=-1))).astype(np.float32)
    return ent, vr, pm


# ─────────────────────────────────────────────
# Berechnung 
# ─────────────────────────────────────────────

NU_MGZ_ROOT = r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer\FS_Preprocessed"

def compute_all_metrics(data_root, out_root, prob_root,
                        prob_filename="probs.npy", suffix="",
                        nu_mgz_suffix=""):
    os.makedirs(out_root, exist_ok=True)

    for case_id in sorted(os.listdir(prob_root)):
        case_dir  = os.path.join(prob_root, case_id)
        prob_path = os.path.join(case_dir, prob_filename)
        if not os.path.isdir(case_dir) or not os.path.exists(prob_path):
            continue


        base_id = case_id.replace("_t1ce", "")

        nu_mgz_path = os.path.join(NU_MGZ_ROOT, case_id + nu_mgz_suffix, "mri", "nu.mgz")
        gt_path     = os.path.join(data_root, base_id, f"{base_id}_seg.nii.gz")

        if not os.path.exists(nu_mgz_path):
            print(f"nu.mgz nicht gefunden: {case_id}, skipping")
            continue
        if not os.path.exists(gt_path):
            print(f"GT nicht gefunden: {base_id}, skipping")
            continue

        out_case = os.path.join(out_root, base_id)
        if all(os.path.exists(os.path.join(out_case, f"{m}{suffix}.npy"))
               for m in ["entropy", "variation_ratio", "probability_margin"]):
            print(f"Skipping {case_id} (already done)")
            continue

        print(f"Berechne: {case_id}")
        prob        = load_prob(prob_path, nu_mgz_path, gt_path)
        ent, vr, pm = compute_metrics(prob)

        os.makedirs(out_case, exist_ok=True)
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

        gt_path = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
        t1_path = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")
        if not os.path.exists(gt_path) or not os.path.exists(t1_path):
            print(f"Fehlende Dateien: {case_id}")
            continue

        ent = np.load(paths["ent"])
        vr  = np.load(paths["vr"])
        pm  = np.load(paths["pm"])

        gt = load_nifti(gt_path)
        t1 = load_nifti(t1_path)

        fg    = build_foreground_mask(t1)
        masks = {
            "tumor":      gt > 0,
            "healthy":    fg & (gt == 0),
            "background": ~fg,
            "necrotic":   gt == 1,
            "edema":      gt == 2,
            "enhancing":  gt == 4,
        }

        res = {"case_id": case_id}

        for region, mask in masks.items():
            for m_name, arr in [("entropy", ent), ("vr", vr), ("pm", pm)]:
                res[f"{region}_mean_{m_name}"] = safe_mean(arr[mask])

        for region in ["tumor", "necrotic", "edema", "enhancing"]:
            res[f"{region}_volume"] = int(masks[region].sum())

        y_true = masks["tumor"][fg].astype(int).ravel()
        for m_name, arr in [("entropy", ent), ("vr", vr), ("pm", pm)]:
            res[f"auc_{m_name}"] = safe_auc(
                y_true, arr[fg].ravel(),
                seed=hash(case_id) % (2**32)
            )

        results.append(res)

    return pd.DataFrame(results)


def build_compare_df(df):
   
    rows = []
    for m_name, label_name in [
        ("entropy", "Entropie"),
        ("vr",      "Variation Ratio"),
        ("pm",      "Probability Margin"),
    ]:
        healthy = df[f"healthy_mean_{m_name}"].dropna().values.astype(np.float64)
        tumor   = df[f"tumor_mean_{m_name}"].dropna().values.astype(np.float64)
        rows.append({
            "maß":          label_name,
            "healthy_mean": float(np.mean(healthy)) if healthy.size else np.nan,
            "healthy_std":  float(np.std(healthy))  if healthy.size else np.nan,
            "tumor_mean":   float(np.mean(tumor))   if tumor.size   else np.nan,
            "tumor_std":    float(np.std(tumor))     if tumor.size   else np.nan,
            "n_cases":      int(len(df)),
        })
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


def plot_all_boxplots(df, suffix=""):
    regions = ["healthy", "necrotic", "edema", "enhancing"]
    labels  = ["Kein Tumor", "Nekrotisch", "Edema", "Fortgeschritten"]
    for m_name, ylabel, filename in [
        ("entropy", "Normierte Entropie",  f"boxplot_entropy{suffix}.png"),
        ("vr",      "Variation Ratio",     f"boxplot_vr{suffix}.png"),
        ("pm",      "Probability Margin",  f"boxplot_pm{suffix}.png"),
    ]:
        _boxplot(
            data=[df[f"{r}_mean_{m_name}"].dropna().values for r in regions],
            labels=labels,
            ylabel=ylabel,
            save_path=filename,
        )


def plot_compare_tumor_healthy(compare_df, save_path="compare_entropy_vr_pm.png"):
    labels = compare_df["maß"].values
    x      = np.arange(len(labels))
    width  = 0.35

    plt.figure(figsize=(7, 4))
    plt.bar(x - width/2, compare_df["healthy_mean"], width,
            yerr=compare_df["healthy_std"], capsize=6, label="Kein Tumor")
    plt.bar(x + width/2, compare_df["tumor_mean"],   width,
            yerr=compare_df["tumor_std"],   capsize=6, label="Tumor")
    plt.xticks(x, labels, fontsize=14)
    plt.yticks(fontsize=14)
    plt.ylabel("Mittlere Unsicherheit", fontsize=14)
    plt.grid(axis="y", linestyle="-", alpha=0.7)
    plt.gca().set_axisbelow(True)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")



def plot_hist_entropy(df, data_root, metrics_root, t1_filename="t1ce", suffix="",
                      save_path="hist_entropy.png"):
    all_tumor   = []
    all_healthy = []

    for case_id in df["case_id"]:
        ent_path = os.path.join(metrics_root, case_id, f"entropy{suffix}.npy")
        gt_path  = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
        t1_path  = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")
        if not all(os.path.exists(p) for p in [ent_path, gt_path, t1_path]):
            continue

        ent = np.load(ent_path)
        gt  = load_nifti(gt_path)
        t1  = load_nifti(t1_path)

        fg = build_foreground_mask(t1)
        all_tumor.append(ent[gt > 0])
        all_healthy.append(ent[fg & (gt == 0)])

    all_tumor   = np.concatenate(all_tumor)
    all_healthy = np.concatenate(all_healthy)

    plt.figure(figsize=(6, 4))
    plt.hist(all_healthy, bins=100, alpha=0.6, density=True, label="Kein Tumor")
    plt.hist(all_tumor,   bins=100, alpha=0.6, density=True, label="Tumor")
    plt.xlabel("Normierte Entropie", fontsize=14)
    plt.ylabel("Dichte", fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(alpha=0.7)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")


def plot_volume_vs_entropy(df, save_path="scatter_volume_entropy.png"):
    plt.figure(figsize=(5, 4))
    for region, label_name, color in [
        ("necrotic",  "Nekrotisch",      "#5DE264"),
        ("edema",     "Edema",           "#7C76D7"),
        ("enhancing", "Fortgeschritten", "#F54141"),
    ]:
        df_plot = df.dropna(subset=[f"{region}_volume", f"{region}_mean_entropy"])
        plt.scatter(df_plot[f"{region}_volume"], df_plot[f"{region}_mean_entropy"],
                    label=label_name, alpha=0.7, color=color)
    plt.xlabel("Volumen (Voxel)", fontsize=14)
    plt.ylabel("Normierte Entropie", fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(alpha=0.7)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")




def plot_roc_curves(df, data_root, metrics_root, t1_filename="t1ce", suffix="",
                    save_path="mean_roc_curves.png"):
    mean_fpr = np.linspace(0, 1, 100)
    tprs     = {"entropy": [], "vr": [], "pm": []}
    aucs     = {"entropy": [], "vr": [], "pm": []}

    for case_id in df["case_id"]:
        out_case = os.path.join(metrics_root, case_id)
        paths = {
            "entropy": os.path.join(out_case, f"entropy{suffix}.npy"),
            "vr":      os.path.join(out_case, f"variation_ratio{suffix}.npy"),
            "pm":      os.path.join(out_case, f"probability_margin{suffix}.npy"),
        }
        if not all(os.path.exists(p) for p in paths.values()):
            continue

        gt_path = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
        t1_path = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")
        if not os.path.exists(gt_path) or not os.path.exists(t1_path):
            continue

        ent = np.load(paths["entropy"])
        vr  = np.load(paths["vr"])
        pm  = np.load(paths["pm"])

        gt = load_nifti(gt_path)
        t1 = load_nifti(t1_path)

        fg     = build_foreground_mask(t1)
        y_true = (gt > 0)[fg].astype(int).ravel()

        if np.unique(y_true).size < 2:
            continue

        for m_name, arr in [("entropy", ent), ("vr", vr), ("pm", pm)]:
            scores = np.nan_to_num(arr[fg].ravel(), nan=0.0)
            fpr, tpr, _ = roc_curve(y_true, scores)
            tprs[m_name].append(np.interp(mean_fpr, fpr, tpr))
            aucs[m_name].append(auc(fpr, tpr))

    plt.figure(figsize=(6, 5))
    colors = {"entropy": "#1f77b4", "vr": "#ff7f0e", "pm": "#2ca02c"}

    for m_name, label_name in [
        ("entropy", "Entropie"),
        ("vr",      "Variation Ratio"),
        ("pm",      "Probability Margin"),
    ]:
        mean_tpr = np.mean(tprs[m_name], axis=0)
        mean_auc = np.mean(aucs[m_name])
        std_tpr  = np.std(tprs[m_name], axis=0)
        std_auc  = np.std(aucs[m_name])

        
        plt.plot(mean_fpr, mean_tpr, color=colors[m_name],
                 label=f"{label_name} (AUC={mean_auc:.3f} ± {std_auc:.3f})",
                 linewidth=2)

       
        plt.fill_between(mean_fpr,
                         mean_tpr - std_tpr,
                         mean_tpr + std_tpr,
                         color=colors[m_name], alpha=0.15)

    plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(alpha=0.7)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gespeichert: {save_path}")

   
    return aucs


def wilcoxon_test(aucs_dict_seq1, aucs_dict_seq2, seq1_name="T1", seq2_name="T1ce"):

    print(f"\nWilcoxon-Test: {seq1_name} vs. {seq2_name}")
    print("-" * 50)
    for m_name, label_name in [
        ("entropy", "Entropie"),
        ("vr",      "Variation Ratio"),
        ("pm",      "Probability Margin"),
    ]:
        a1 = np.array(aucs_dict_seq1[m_name])
        a2 = np.array(aucs_dict_seq2[m_name])

        min_len = min(len(a1), len(a2))
        a1, a2  = a1[:min_len], a2[:min_len]

        if len(a1) < 2:
            print(f"{label_name}: Zu wenige Daten")
            continue

        stat, p = wilcoxon(a1, a2)
        sig     = "signifikant (p<0.05)" if p < 0.05 else "nicht signifikant"
        print(f"{label_name}: p={p:.4f} → {sig}")
        print(f"  {seq1_name} AUC: {np.mean(a1):.3f} ± {np.std(a1):.3f}")
        print(f"  {seq2_name} AUC: {np.mean(a2):.3f} ± {np.std(a2):.3f}")


def compute_ece(prob, gt_brats, fg_mask, n_bins=10):
    u          = fg_mask
    konfidenz  = np.max(prob, axis=-1)[u].ravel()
    vorhersage = (np.max(prob, axis=-1) > 0.5)[u].ravel()
    wahrheit   = (gt_brats == 0)[u].ravel()
    korrekt    = (vorhersage == wahrheit).astype(float)

    bin_grenzen = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n   = len(konfidenz)

    for i in range(n_bins):
        in_bin = (konfidenz >= bin_grenzen[i]) & (konfidenz < bin_grenzen[i + 1])
        if in_bin.sum() == 0:
            continue
        acc_bin  = korrekt[in_bin].mean()
        conf_bin = konfidenz[in_bin].mean()
        ece     += (in_bin.sum() / n) * np.abs(acc_bin - conf_bin)

    return float(ece)


def analyze_ece(data_root, prob_root, t1_filename="t1",
                prob_filename="probs.npy", n_bins=10, suffix="_t1"):
    ece_values = []

    for case_id in sorted(os.listdir(prob_root)):
        case_dir = os.path.join(prob_root, case_id)
        prob_path = os.path.join(case_dir, prob_filename)
        if not os.path.isdir(case_dir) or not os.path.exists(prob_path):
            continue

        base_id = case_id.replace("_t1ce", "")

        gt_path     = os.path.join(data_root, base_id, f"{base_id}_seg.nii.gz")
        t1_path     = os.path.join(data_root, base_id, f"{base_id}_{t1_filename}.nii.gz")
        nu_mgz_path = os.path.join(NU_MGZ_ROOT, case_id, "mri", "nu.mgz")

        if not all(os.path.exists(p) for p in [prob_path, gt_path, t1_path, nu_mgz_path]):
            print(f"Fehlende Dateien: {case_id}")
            print(f"  prob:   {os.path.exists(prob_path)}")
            print(f"  gt:     {os.path.exists(gt_path)}")
            print(f"  t1:     {os.path.exists(t1_path)}")
            print(f"  nu_mgz: {os.path.exists(nu_mgz_path)}")
            continue

        print(f"ECE berechne: {case_id}")
        prob = load_prob(prob_path, nu_mgz_path, gt_path)
        gt   = load_nifti(gt_path)
        t1   = load_nifti(t1_path)
        fg   = build_foreground_mask(t1)

        ece = compute_ece(prob, gt, fg, n_bins=n_bins)
        ece_values.append({"case_id": base_id, "ece": ece})

    df = pd.DataFrame(ece_values)
    if df.empty:
        print(f"Keine ECE-Werte für {suffix}")
        return df

    df.to_csv(f"ece{suffix}.csv", index=False)
    print(f"\nECE {suffix}: {df['ece'].mean():.4f} ± {df['ece'].std():.4f}")
    return df



# ─────────────────────────────────────────────
# AUSEC
# ─────────────────────────────────────────────

def compute_ausec(uncertainty, error_mask, fg_mask, n_steps=100):
    u = uncertainty[fg_mask].ravel().astype(np.float32)
    e = error_mask[fg_mask].ravel().astype(np.float32)
    n = len(u)

    fractions = np.linspace(0, 1, n_steps, endpoint=False)

   
    sorted_idx   = np.argsort(u)[::-1]
    se_curve     = []

    oracle_idx   = np.argsort(e)[::-1]
    oracle_curve = []

    for frac in fractions:
        k = int(frac * n)
        remaining_se     = sorted_idx[k:]
        remaining_oracle = oracle_idx[k:]

        se_curve.append(e[remaining_se].mean() if len(remaining_se) > 0 else 0.0)
        oracle_curve.append(e[remaining_oracle].mean() if len(remaining_oracle) > 0 else 0.0)

    se_curve     = np.array(se_curve)
    oracle_curve = np.array(oracle_curve)


    ausec = np.trapezoid(se_curve - oracle_curve, fractions)

    return float(ausec), fractions, se_curve, oracle_curve


def analyze_ausec(data_root, metrics_root, t1_filename="t1",
                  suffix="_t1", n_steps=100):
    ausec_values = {"entropy": [], "vr": [], "pm": []}

    for case_id in sorted(os.listdir(metrics_root)):
        out_case = os.path.join(metrics_root, case_id)
        paths = {
            "entropy": os.path.join(out_case, f"entropy{suffix}.npy"),
            "vr":      os.path.join(out_case, f"variation_ratio{suffix}.npy"),
            "pm":      os.path.join(out_case, f"probability_margin{suffix}.npy"),
        }
        gt_path = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
        t1_path = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")

        if not all(os.path.exists(p) for p in [gt_path, t1_path]):
            continue
        if not all(os.path.exists(p) for p in paths.values()):
            continue

        print(f"AUSEC berechne: {case_id}")
        gt = load_nifti(gt_path)
        t1 = load_nifti(t1_path)
        fg = build_foreground_mask(t1)

        error_mask = (gt > 0).astype(float)

        for m_name, arr_path in paths.items():
            uncertainty = np.load(arr_path)
            ausec, _, _, _ = compute_ausec(uncertainty, error_mask, fg, n_steps=n_steps)
            ausec_values[m_name].append(ausec)

    
    for m_name, label_name in [
        ("entropy", "Entropie"),
        ("vr",      "Variation Ratio"),
        ("pm",      "Probability Margin"),
    ]:
        vals = ausec_values[m_name]
        print(f"  {label_name}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    return ausec_values


def orientation_check(data_root, metrics_root, t1_filename, suffix, case_id=None):
    
    
    if case_id is None:
        for cid in sorted(os.listdir(metrics_root)):
            ent_path = os.path.join(metrics_root, cid, f"entropy{suffix}.npy")
            gt_path  = os.path.join(data_root, cid, f"{cid}_seg.nii.gz")
            if os.path.exists(ent_path) and os.path.exists(gt_path):
                ent_tmp = np.load(ent_path)
                gt_tmp  = load_nifti(gt_path)
                if (gt_tmp > 0).any():
                    case_id = cid
                    break

    print(f"Orientation Check für: {case_id}")
    ent_path = os.path.join(metrics_root, case_id, f"entropy{suffix}.npy")
    gt_path  = os.path.join(data_root, case_id, f"{case_id}_seg.nii.gz")
    t1_path  = os.path.join(data_root, case_id, f"{case_id}_{t1_filename}.nii.gz")

    ent = np.load(ent_path)
    gt  = load_nifti(gt_path)
    t1  = load_nifti(t1_path)

    
    tumor_per_slice = [(gt[:, :, s] > 0).sum() for s in range(gt.shape[2])]
    best_s = 104
    print(f"  Bester Slice: {best_s}")

    t1_sl  = t1[:, :, best_s]
    gt_sl  = gt[:, :, best_s]
    ent_sl = ent[:, :, best_s]

    
    ent_thresh = np.percentile(ent_sl[t1_sl > 0], 90) if (t1_sl > 0).any() else 0

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor='black')

  
    axes[0].imshow(t1_sl, cmap='gray', origin='lower')
    axes[0].set_title('T1', color='white', fontsize=12)

 
    axes[1].imshow(t1_sl, cmap='gray', origin='lower')
    axes[1].imshow(np.ma.masked_where(gt_sl == 0, gt_sl),
                   cmap='cool', alpha=0.7, origin='lower')
    axes[1].set_title('GT', color='white', fontsize=12)

    
    axes[2].imshow(t1_sl, cmap='gray', origin='lower')
    axes[2].imshow(np.ma.masked_where(ent_sl < ent_thresh, ent_sl),
                   cmap='hot', alpha=0.7, origin='lower')
    axes[2].set_title('Entropie (Top 10%)', color='white', fontsize=12)

    axes[3].imshow(t1_sl, cmap='gray', origin='lower')
    axes[3].imshow(np.ma.masked_where(gt_sl == 0, gt_sl),
                   cmap='cool', alpha=0.5, origin='lower')
    axes[3].imshow(np.ma.masked_where(ent_sl < ent_thresh, ent_sl),
                   cmap='hot', alpha=0.4, origin='lower')
    axes[3].set_title('Overlay', color='white', fontsize=12)

    for ax in axes:
        ax.axis('off')
        ax.set_facecolor('black')

    plt.tight_layout()
    plt.savefig("orientation_check_auswertung.png", dpi=150,
                bbox_inches='tight', facecolor='black')
    plt.close()
    print("  Gespeichert: orientation_check_auswertung.png")


def main():
    data_root    = "data"
    metrics_root = "derived/metrics_mamba"
    prob_root    = r"\\wsl.localhost\Ubuntu\home\chris\MedSegMamba\Output"

    # T1
    compute_all_metrics(data_root, metrics_root,
                        prob_root=prob_root,
                        prob_filename="probs.npy",
                        suffix="_t1_mamba")
    orientation_check(data_root, metrics_root,
                      t1_filename="t1", suffix="_t1_mamba")
    df_t1   = analyze_dataset(data_root, metrics_root,
                               t1_filename="t1", suffix="_t1_mamba")
    aucs_t1 = plot_roc_curves(df_t1, data_root, metrics_root,
                               t1_filename="t1", suffix="_t1_mamba",
                               save_path="mean_roc_curves_t1_mamba.png")
    for m_name, label_name in [("entropy", "Entropie"), ("vr", "Variation Ratio"), ("pm", "Probability Margin")]:
        print(f"T1 {label_name}: {np.mean(aucs_t1[m_name]):.3f} ± {np.std(aucs_t1[m_name]):.3f}")
    plot_compare_tumor_healthy(build_compare_df(df_t1),
                               save_path="compare_entropy_vr_pm_t1_mamba.png")
    plot_all_boxplots(df_t1, suffix="_t1_mamba")
    plot_hist_entropy(df_t1, data_root, metrics_root,
                      t1_filename="t1", suffix="_t1_mamba",
                      save_path="hist_entropy_t1_mamba.png")
    plot_volume_vs_entropy(df_t1, save_path="scatter_volume_entropy_t1_mamba.png")
    df_ece_t1 = analyze_ece(data_root, prob_root,
                             t1_filename="t1",
                             prob_filename="probs.npy",
                             suffix="_t1_mamba")
    ausec_t1 = analyze_ausec(data_root, metrics_root,
                              t1_filename="t1", suffix="_t1_mamba")

    # T1ce 
    compute_all_metrics(data_root, metrics_root,
                        prob_root=prob_root,
                        prob_filename="probs.npy",
                        suffix="_t1ce_mamba")
    orientation_check(data_root, metrics_root,
                      t1_filename="t1ce", suffix="_t1ce_mamba")
    df_t1ce   = analyze_dataset(data_root, metrics_root,
                                 t1_filename="t1ce", suffix="_t1ce_mamba")
    aucs_t1ce = plot_roc_curves(df_t1ce, data_root, metrics_root,
                                 t1_filename="t1ce", suffix="_t1ce_mamba",
                                 save_path="mean_roc_curves_t1ce_mamba.png")
    for m_name, label_name in [("entropy", "Entropie"), ("vr", "Variation Ratio"), ("pm", "Probability Margin")]:
        print(f"T1ce {label_name}: {np.mean(aucs_t1ce[m_name]):.3f} ± {np.std(aucs_t1ce[m_name]):.3f}")
    plot_compare_tumor_healthy(build_compare_df(df_t1ce),
                               save_path="compare_entropy_vr_pm_t1ce_mamba.png")
    plot_all_boxplots(df_t1ce, suffix="_t1ce_mamba")
    plot_hist_entropy(df_t1ce, data_root, metrics_root,
                      t1_filename="t1ce", suffix="_t1ce_mamba",
                      save_path="hist_entropy_t1ce_mamba.png")
    plot_volume_vs_entropy(df_t1ce, save_path="scatter_volume_entropy_t1ce_mamba.png")
    df_ece_t1ce = analyze_ece(data_root, prob_root,
                               t1_filename="t1ce",
                               prob_filename="probs.npy",
                               suffix="_t1ce_mamba")
    ausec_t1ce = analyze_ausec(data_root, metrics_root,
                                t1_filename="t1ce", suffix="_t1ce_mamba")

    # Wilcoxon ROC-AUC
    wilcoxon_test(aucs_t1, aucs_t1ce, seq1_name="T1", seq2_name="T1ce")

    # Wilcoxon AUSEC
   
    wilcoxon_test(ausec_t1, ausec_t1ce, seq1_name="T1", seq2_name="T1ce")

    #  Wilcoxon ECE
   
    from scipy.stats import wilcoxon as scipy_wilcoxon
    stat, p = scipy_wilcoxon(df_ece_t1["ece"], df_ece_t1ce["ece"])
    sig = "signifikant (p<0.05)" if p < 0.05 else "nicht signifikant"
   

if __name__ == "__main__":
    main()