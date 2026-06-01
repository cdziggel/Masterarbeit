import os
import numpy as np
import nibabel as nib
from PIL import Image
from scipy.stats import entropy
from scipy.special import softmax
import matplotlib.pyplot as plt
from skimage import measure as ms


def load_prob(prob_path):
    diff_x = 16
    diff_y = 101
    diff_z = 16
    prob = np.load(prob_path)
    prob = prob[int(diff_x/2):, int(diff_y/2+1):, int(diff_z/2+1):, :]
    prob = prob[:prob.shape[0]-int(diff_x/2), :prob.shape[1]-int(diff_y/2), :prob.shape[2]-int(diff_z/2-1), :]
    prob = softmax(prob, axis=-1)
    return prob  


def vis_pred(item, vis_pred_dir=None):
    rgb_img = item[0]  
    gt      = item[1]  
    rgb_img = np.flip(rgb_img, axis=0)
    gt      = np.flip(gt, axis=0)
    prob    = load_prob(item[3])

    def rearrange(arr):
        arr = np.swapaxes(arr, 1, 2)
        arr = np.flip(arr, axis=2)
        arr = np.flip(arr, axis=1)
        return arr

    prob = rearrange(prob)

    if vis_pred_dir is None:
        vis_pred_dir = f"data/{item[2]}/vis_output/"

    save_path = os.path.join(vis_pred_dir, item[2])
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    C         = prob.shape[-1]
    ent       = (entropy(prob, axis=-1) / np.log(C)).astype(np.float32)
    dist      = 1 - np.max(prob, axis=-1)
    var_ratio = np.sum(prob * (1 - prob), axis=-1)

    CMAP = 'inferno'

    def plot_heatmap(fig, ax, data, brain_mask, cmap):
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

    def save_slice(t1_sl, gt_sl, ent_sl, dist_sl, var_sl, filename):
        if t1_sl.max() == 0:
            return
        brain_mask = ent_sl > 0
        if not brain_mask.any():
            return
       
        h, w = t1_sl.shape
        
        fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor='black')
        fig.subplots_adjust(wspace=0.05, left=0.02, right=0.98, top=0.95, bottom=0.05)

        plot_heatmap(fig, axes[0], ent_sl,  brain_mask, CMAP)
        plot_heatmap(fig, axes[1], dist_sl, brain_mask, CMAP)
        plot_heatmap(fig, axes[2], var_sl,  brain_mask, CMAP)

        axes[3].imshow(t1_sl, cmap='gray', origin='lower')
        axes[3].set_xlim(0, w)  
        axes[3].set_ylim(0, h)  
        axes[3].set_facecolor('black')
        axes[3].axis('off')
        axes[3].set_title('(d) Ground Truth', color='white', fontsize=9, pad=18)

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
            t1_sl   = np.rot90(rgb_img[:, :, s],               k=1),
            gt_sl   = np.rot90(gt[:, :, s],                    k=1),
            ent_sl  = np.rot90(np.flip(ent[:, :, s],       axis=0), k=1),
            dist_sl = np.rot90(np.flip(dist[:, :, s],      axis=0), k=1),
            var_sl  = np.rot90(np.flip(var_ratio[:, :, s], axis=0), k=1),
            filename = os.path.join(axial_path, str(s).zfill(3) + '.png')
            
        )
            

    print(f"Gespeichert: {save_path}")

def align_to(target, source):
    target_shape = tuple(np.asarray(target).shape[:3])
    if source.shape == target_shape:
        return source
    for perm in itertools.permutations([0, 1, 2]):
        if tuple(source.shape[i] for i in perm) == target_shape:
            return np.transpose(source, perm)
    raise ValueError(f"Kann {source.shape} nicht auf {target_shape} ausrichten.")

def load_fastsurfer_colors(lut_path):
    import pandas as pd
    lut_df = pd.read_csv(lut_path, sep='\t')
    n = len(lut_df)
    colors = np.zeros((n, 3))
    for i, row in lut_df.iterrows():
        colors[i] = [row['R'] / 255.0, row['G'] / 255.0, row['B'] / 255.0]
    return colors


def plot_segmentation(item, lut_path=None, save_dir="segmentation"):
    rgb_img = item[0]
    prob    = load_prob(item[3])

    def rearrange(arr):
        arr = np.swapaxes(arr, 1, 2)
        arr = np.flip(arr, axis=2)
        arr = np.flip(arr, axis=1)
        return arr

    prob    = rearrange(prob)
    rgb_img = np.flip(rgb_img, axis=0)
    seg     = np.argmax(prob, axis=-1)

    if lut_path and os.path.exists(lut_path):
        colors_seg = load_fastsurfer_colors(lut_path)
        n_classes  = prob.shape[-1]
        if len(colors_seg) < n_classes:
            extra = np.random.rand(n_classes - len(colors_seg), 3)
            colors_seg = np.vstack([colors_seg, extra])
    else:
        np.random.seed(42)
        colors_seg = np.random.rand(prob.shape[-1], 3)
        colors_seg[0] = [0, 0, 0]

    os.makedirs(save_dir, exist_ok=True)
    pad = 10

    for s in range(rgb_img.shape[2]):
        t1_sl  = np.rot90(rgb_img[:, :, s], k=1)
        seg_sl = np.rot90(np.flip(seg[:, :, s], axis=0), k=1)

        if t1_sl.max() == 0:
            continue

        seg_rgb    = colors_seg[seg_sl]
        brain_mask = t1_sl > 0
        seg_rgb[~brain_mask] = 0

        t1_norm = (t1_sl - t1_sl.min()) / (t1_sl.max() - t1_sl.min() + 1e-8)
        t1_rgb  = np.stack([t1_norm] * 3, axis=-1)

        alpha = 0.7
        blend = np.where(brain_mask[:, :, np.newaxis],
                         alpha * seg_rgb + (1 - alpha) * t1_rgb,
                         t1_rgb)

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
    case_name = "BraTS2021_00005"
    gt_path   = f"data/{case_name}/{case_name}_seg.nii.gz"
    gt        = np.asarray(nib.load(gt_path).get_fdata())

   
    sequences = {
        "t1":   f"data/{case_name}/{case_name}_t1.nii.gz",
        "t1ce": f"data/{case_name}/{case_name}_t1ce.nii.gz",
        "flair": f"data/{case_name}/{case_name}_flair.nii.gz",
        "t2":   f"data/{case_name}/{case_name}_t2.nii.gz",
    }

  
    prob_paths = {
        "t1":   "data/BraTS2021_00005/probs_t1.npy",
        "t1ce": "data/BraTS2021_00005/probs_t1ce.npy",
        "flair": "data/BraTS2021_00005/probs_flair.npy",
        "t2":   "data/BraTS2021_00005/probs_t2.npy",
    }

    lut_path = "FastSurfer_ColorLUT.tsv"

    for seq_name, t1_path in sequences.items():
        print(f"\nVerarbeite Sequenz: {seq_name}")
        rgb_img  = np.asarray(nib.load(t1_path).get_fdata())
        prob_path = prob_paths[seq_name]

        item = (rgb_img, gt, case_name, prob_path)

       
        print(f"  Erstelle Heatmaps für {seq_name}...")
        vis_pred(item, vis_pred_dir=f"data/{case_name}/vis_output_{seq_name}/")

        print(f"  Erstelle Segmentierungen für {seq_name}...")
        plot_segmentation(item, lut_path=lut_path,
                          save_dir=f"data/{case_name}/segmentation_{seq_name}")



if __name__ == "__main__":
    main()