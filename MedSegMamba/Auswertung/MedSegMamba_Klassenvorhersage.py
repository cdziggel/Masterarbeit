import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes, label
from nilearn.image import resample_img

NU_MGZ_ROOT = r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer\FS_Preprocessed"

MAMBA_CLASSES = {
    0:  "Background",
    4:  "Left-Lateral-Ventricle",
    5:  "Left-Inf-Lat-Ventricle",
    7:  "Left-Cerebellum-WM",
    8:  "Left-Cerebellum-Cortex",
    10: "Left-Thalamus",
    11: "Left-Caudate",
    12: "Left-Putamen",
    13: "Left-Pallidum",
    14: "3rd-Ventricle",
    15: "4th-Ventricle",
    16: "Brain-Stem",
    17: "Left-Hippocampus",
    18: "Left-Amygdala",
    24: "CSF",
    26: "Left-Accumbens",
    28: "Left-VentralDC",
    31: "Left-Choroid-Plexus",
    43: "Right-Lateral-Ventricle",
    44: "Right-Inf-Lat-Ventricle",
    46: "Right-Cerebellum-WM",
    47: "Right-Cerebellum-Cortex",
    49: "Right-Thalamus",
    50: "Right-Caudate",
    51: "Right-Putamen",
    52: "Right-Pallidum",
    53: "Right-Hippocampus",
    54: "Right-Amygdala",
    58: "Right-Accumbens",
    60: "Right-VentralDC",
    63: "Right-Choroid-Plexus",
    77: "WM-hypointensities",
}

ORIG_MAPPING = {
    0: 0, 4: 1, 5: 2, 7: 3, 8: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9,
    15: 10, 16: 11, 17: 12, 18: 13, 24: 14, 26: 15, 28: 16, 31: 17,
    43: 18, 44: 19, 46: 20, 47: 21, 49: 22, 50: 23, 51: 24, 52: 25,
    53: 26, 54: 27, 58: 28, 60: 29, 63: 30, 77: 31
}
REVERSED_MAPPING = {v: k for k, v in ORIG_MAPPING.items()}


def load_prob_mamba(prob_path, nu_mgz_path, gt_path):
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
    return prob


def load_nifti(path):
    arr = np.asarray(nib.load(path).get_fdata())
    return np.flip(arr, axis=0)


def largest_component(mask):
    labeled, num = label(mask)
    if num == 0:
        return mask
    counts    = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == np.argmax(counts)


def build_foreground_mask(t1, threshold=1e-6):
    mask = np.abs(t1) > threshold
    mask = binary_fill_holes(mask)
    return largest_component(mask).astype(bool)


def analyze_predicted_classes(data_root, prob_root, t1_filename="t1ce", top_k=10):
    tumor_counts_all   = {}
    healthy_counts_all = {}

    for case_id in sorted(os.listdir(prob_root)):
        case_dir  = os.path.join(prob_root, case_id)
        prob_path = os.path.join(case_dir, "probs.npy")
        
        base_id     = case_id.replace("_t1ce", "")
        gt_path     = os.path.join(data_root, base_id, f"{base_id}_seg.nii.gz")
        t1_path     = os.path.join(data_root, base_id, f"{base_id}_{t1_filename}.nii.gz")
        nu_mgz_path = os.path.join(NU_MGZ_ROOT, case_id, "mri", "nu.mgz")

        if not all(os.path.exists(p) for p in [prob_path, gt_path, t1_path, nu_mgz_path]):
            print(f"Fehlende Dateien: {case_id}")
            continue

        print(f"Klassen: {case_id}")
        prob = load_prob_mamba(prob_path, nu_mgz_path, gt_path)
        gt   = load_nifti(gt_path)
        t1   = load_nifti(t1_path)

        fg           = build_foreground_mask(t1)
        tumor_mask   = gt > 0
        healthy_mask = fg & (gt == 0)

        if not np.any(tumor_mask) or not np.any(healthy_mask):
            continue

        pred_internal = np.argmax(prob, axis=-1)
        pred_fs       = np.vectorize(REVERSED_MAPPING.get)(pred_internal)

        for cls, cnt in enumerate(np.bincount(pred_fs[tumor_mask].astype(int),
                                              minlength=max(MAMBA_CLASSES)+1)):
            if cnt > 0:
                tumor_counts_all[cls] = tumor_counts_all.get(cls, 0) + int(cnt)

        for cls, cnt in enumerate(np.bincount(pred_fs[healthy_mask].astype(int),
                                              minlength=max(MAMBA_CLASSES)+1)):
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
            "class_id":      cls,
            "tumor_freq":    tumor_freq,
            "healthy_freq":  healthy_freq,
            "combined_freq": tumor_freq + healthy_freq,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("combined_freq", ascending=False).head(top_k)
    df = df.sort_values("class_id").reset_index(drop=True)
    return df

def plot_predicted_classes(df_classes, save_path="predicted_classes_mamba_t1.png"):
    classes      = df_classes["class_id"].values.astype(int)
    healthy_freq = df_classes["healthy_freq"].values
    tumor_freq   = df_classes["tumor_freq"].values
    class_labels = [MAMBA_CLASSES.get(c, str(c)) for c in classes]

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


def main():
    data_root = "data"
    prob_root = r"\\wsl.localhost\Ubuntu\home\chris\MedSegMamba\Output"

    # T1
    df_t1 = analyze_predicted_classes(
        data_root, prob_root, t1_filename="t1"
    )
    print(df_t1)
    plot_predicted_classes(df_t1, save_path="predicted_classes_mamba_t1.png")

    # T1ce
    df_t1ce = analyze_predicted_classes(
        data_root, prob_root, t1_filename="t1ce"
    )
    print(df_t1ce)
    plot_predicted_classes(df_t1ce, save_path="predicted_classes_mamba_t1ce.png")


if __name__ == "__main__":
    main()