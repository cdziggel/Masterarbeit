import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from skimage import measure as ms
from nilearn.image import resample_img
from scipy.stats import entropy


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


def vis_pred_mamba(nu_mgz_path, gt_path, prob_path, case_name, vis_pred_dir=None):
    rgb_img = np.asarray(nib.load(gt_path.replace('seg', 't1')).get_fdata())
    gt      = np.asarray(nib.load(gt_path).get_fdata())
    prob    = load_prob_mamba(prob_path, nu_mgz_path, gt_path)

    if vis_pred_dir is None:
        vis_pred_dir = f"data/{case_name}/vis_output_mamba/"

    save_path = os.path.join(vis_pred_dir, case_name)
    os.makedirs(save_path, exist_ok=True)

    C         = prob.shape[-1]
    ent       = (entropy(prob, axis=-1) / np.log(C)).astype(np.float32)
    vr        = (1.0 - np.max(prob, axis=-1)).astype(np.float32)
    top2      = np.partition(prob, -2, axis=-1)[..., -2:]
    pm        = (1.0 - (np.max(top2, axis=-1) - np.min(top2, axis=-1))).astype(np.float32)

    CMAP = 'inferno'

    def plot_heatmap(fig, ax, data, brain_mask, cmap, title):
        display = np.zeros_like(data)
        display[brain_mask] = data[brain_mask]
        masked = np.ma.masked_where(~brain_mask, display)
        vmin = data[brain_mask].min() if brain_mask.any() else 0
        vmax = data[brain_mask].max() if brain_mask.any() else 1
        im = ax.imshow(masked, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
        ax.set_xlim(0, brain_mask.shape[1])
        ax.set_ylim(0, brain_mask.shape[0])
        ax.set_facecolor('black')
        ax.axis('off')
        cbar = fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.02, fraction=0.046)
        cbar.ax.xaxis.set_ticks_position('top')
        cbar.ax.xaxis.set_label_position('top')
        cbar.ax.tick_params(colors='white', labelsize=7)
        cbar.outline.set_edgecolor('white')
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels([f'{vmin:.3f}', f'{vmax:.3f}'])
        ax.set_title(title, color='white', fontsize=9, pad=18)

    def save_slice(t1_sl, gt_sl, ent_sl, vr_sl, pm_sl, filename):
        if t1_sl.max() == 0:
            return
        brain_mask = ent_sl > 0
        if not brain_mask.any():
            return

        h, w = t1_sl.shape

        fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor='black')
        fig.subplots_adjust(wspace=0.05, left=0.02, right=0.98, top=0.95, bottom=0.05)

        plot_heatmap(fig, axes[0], ent_sl, brain_mask, CMAP)
        plot_heatmap(fig, axes[1], vr_sl,  brain_mask, CMAP)
        plot_heatmap(fig, axes[2], pm_sl,  brain_mask, CMAP)
        axes[3].imshow(t1_sl, cmap='gray', origin='lower')
        axes[3].set_xlim(0, w)
        axes[3].set_ylim(0, h)
        axes[3].set_facecolor('black')
        axes[3].axis('off')
        

        for label in np.unique(gt_sl):
            if label == 0:
                continue
            mask = (gt_sl == label).astype(np.uint8)
            for contour in ms.find_contours(mask, 0.5):
                axes[3].plot(contour[:, 1], contour[:, 0], color='lime', linewidth=1.5)

        plt.savefig(filename, dpi=150, bbox_inches='tight',
                    pad_inches=0.2, facecolor='black')
        plt.close(fig)

    axial_path = os.path.join(save_path, 'axial')
    os.makedirs(axial_path, exist_ok=True)
    for s in range(rgb_img.shape[2]):
        save_slice(
            t1_sl  = np.rot90(rgb_img[:, :, s], k=1),
            gt_sl  = np.rot90(gt[:, :, s],      k=1),
            ent_sl = np.rot90(np.flip(ent[:, :, s], axis=0), k=1),
            vr_sl  = np.rot90(np.flip(vr[:, :, s],  axis=0), k=1),
            pm_sl  = np.rot90(np.flip(pm[:, :, s],  axis=0), k=1),
            filename = os.path.join(axial_path, str(s).zfill(3) + '.png')
        )

    print(f"Gespeichert: {save_path}")


def plot_segmentation_mamba(nu_mgz_path, gt_path, prob_path, case_name,
                             lut_path=r"\\wsl.localhost\Ubuntu\usr\local\freesurfer\FreeSurferColorLUT.txt",
                             save_dir=None):
    rgb_img = np.asarray(nib.load(gt_path.replace('seg', 't1')).get_fdata())
    prob    = load_prob_mamba(prob_path, nu_mgz_path, gt_path)

    seg_internal = np.argmax(prob, axis=-1)


    orig_mapping_dict = {
        0: 0, 4: 1, 5: 2, 7: 3, 8: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9,
        15: 10, 16: 11, 17: 12, 18: 13, 24: 14, 26: 15, 28: 16, 31: 17,
        43: 18, 44: 19, 46: 20, 47: 21, 49: 22, 50: 23, 51: 24, 52: 25,
        53: 26, 54: 27, 58: 28, 60: 29, 63: 30, 77: 31
    }
    reversed_dict = {v: k for k, v in orig_mapping_dict.items()}
    seg_fs = np.vectorize(reversed_dict.get)(seg_internal)

    colors = {}
    with open(lut_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 5:
                try:
                    label_id = int(parts[0])
                    r, g, b  = int(parts[2]), int(parts[3]), int(parts[4])
                    colors[label_id] = (r/255., g/255., b/255.)
                except ValueError:
                    continue

    max_label   = max(colors.keys()) + 1
    color_array = np.zeros((max_label, 3))
    for label_id, rgb in colors.items():
        color_array[label_id] = rgb

    if save_dir is None:
        save_dir = f"data/{case_name}/segmentation_mamba_noskull"
    os.makedirs(save_dir, exist_ok=True)

    pad = 10
    for s in range(rgb_img.shape[2]):
        t1_sl  = np.rot90(rgb_img[:, :, s], k=1)
        seg_sl = np.rot90(np.flip(seg_fs[:, :, s], axis=0), k=1)

        if t1_sl.max() == 0:
            continue

        seg_rgb       = color_array[seg_sl.astype(int)]
        brain_mask    = t1_sl > 0
        has_structure = seg_sl > 0

        seg_rgb[seg_sl == 0] = [0, 0, 0]
        seg_rgb[~brain_mask] = [0, 0, 0]

        t1_norm = (t1_sl - t1_sl[brain_mask].min()) / (t1_sl[brain_mask].max() - t1_sl[brain_mask].min() + 1e-8)
        t1_norm = np.clip(t1_norm, 0, 1)
        t1_rgb  = np.stack([t1_norm] * 3, axis=-1)

    
        alpha = 0.7
        blend = np.where(has_structure[:, :, np.newaxis],
                         alpha * seg_rgb + (1 - alpha) * t1_rgb,
                         t1_rgb)
        blend[~brain_mask] = 0

        blend_padded = np.pad(blend, ((pad, pad), (pad, pad), (0, 0)),
                              mode='constant', constant_values=0)

        plt.figure(figsize=(5, 5), facecolor='black')
        ax = plt.gca()
        ax.imshow(blend_padded, origin='lower')
        ax.set_facecolor('black')
        ax.axis('off')
        plt.savefig(os.path.join(save_dir, str(s).zfill(3) + '.png'),
                    dpi=300, facecolor='black')
        plt.close()

    print(f"Gespeichert: {save_dir}")


def main():
    case_name   = "BraTS2021_00005"
    gt_path     = f"data/{case_name}/{case_name}_seg.nii.gz"

    # T1
    nu_mgz_path_t1 = r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer\FS_Preprocessed\BraTS2021_00005\mri\nu.mgz"
    prob_path_t1   = r"\\wsl.localhost\Ubuntu\home\chris\MedSegMamba\Output\BraTS2021_00005\probs.npy"

    vis_pred_mamba(nu_mgz_path_t1, gt_path, prob_path_t1, case_name,
                   vis_pred_dir=f"data/{case_name}/vis_output_mamba_t1/")

    # T1ce
    nu_mgz_path_t1ce = r"\\wsl.localhost\Ubuntu\home\chris\FastSurfer\FS_Preprocessed\BraTS2021_00005_t1ce\mri\nu.mgz"
    prob_path_t1ce   = r"\\wsl.localhost\Ubuntu\home\chris\MedSegMamba\Output\BraTS2021_00005_t1ce\probs.npy"

    vis_pred_mamba(nu_mgz_path_t1ce, gt_path, prob_path_t1ce, case_name,
                   vis_pred_dir=f"data/{case_name}/vis_output_mamba_t1ce/")


if __name__ == "__main__":
    main()