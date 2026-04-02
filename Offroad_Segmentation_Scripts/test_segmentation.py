"""
Segmentation Inference / Evaluation Script  (FIXED)
====================================================
Compatible with  train_segmentation_improved.py

Fixes applied vs. original test_segmentation.py
------------------------------------------------
1. Backbone: "small" (vits14, 384-dim) -> "base" (vitb14_reg, 768-dim)
2. Model class: SegmentationHeadConvNeXt (wrong)
             -> SegmentationHead (FPN-style, exactly matches training)
3. Classes: 10 -> 11  (added Flowers class 600)
4. Metrics: added cross-entropy loss, per-class accuracy, full summary
5. Mask transform: uses NEAREST interpolation (no label-smearing)
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import cv2
import os
import argparse
from tqdm import tqdm

plt.switch_backend('Agg')


# ============================================================================
# Class Mapping  — must be identical to training
# ============================================================================

value_map = {
    0:     0,   # Background
    100:   1,   # Trees
    200:   2,   # Lush Bushes
    300:   3,   # Dry Grass
    500:   4,   # Dry Bushes
    550:   5,   # Ground Clutter
    600:   6,   # Flowers          <-- was missing in old test script!
    700:   7,   # Logs
    800:   8,   # Rocks
    7100:  9,   # Landscape
    10000: 10,  # Sky
}

class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Flowers', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

n_classes = len(value_map)   # 11

# Color palette (11 colours)
color_palette = np.array([
    [0,   0,   0  ],  # Background    - black
    [34,  139, 34 ],  # Trees         - forest green
    [0,   255, 0  ],  # Lush Bushes   - lime
    [210, 180, 140],  # Dry Grass     - tan
    [139, 90,  43 ],  # Dry Bushes    - brown
    [128, 128, 0  ],  # Ground Clutter- olive
    [255, 20,  147],  # Flowers       - deep pink
    [139, 69,  19 ],  # Logs          - saddle brown
    [128, 128, 128],  # Rocks         - gray
    [160, 82,  45 ],  # Landscape     - sienna
    [135, 206, 235],  # Sky           - sky blue
], dtype=np.uint8)

# Class weights matching training (used for loss computation)
CLASS_WEIGHTS = torch.tensor([
    0.0,  # 0: Background (ignore)
    1.0,  # 1: Trees
    1.5,  # 2: Lush Bushes
    0.8,  # 3: Dry Grass
    1.5,  # 4: Dry Bushes
    1.2,  # 5: Ground Clutter
    4.0,  # 6: Flowers
    4.0,  # 7: Logs
    1.5,  # 8: Rocks
    0.5,  # 9: Landscape
    0.3,  # 10: Sky
], dtype=torch.float32)


# ============================================================================
# Helpers
# ============================================================================

def convert_mask(mask):
    """Convert raw pixel values to class IDs."""
    arr = np.array(mask, dtype=np.int32)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)


def mask_to_color(mask):
    """Convert a class-ID mask (H×W) to an RGB image."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(n_classes):
        color_mask[mask == class_id] = color_palette[class_id]
    return color_mask


# ============================================================================
# Dataset
# ============================================================================

class MaskDataset(Dataset):
    def __init__(self, data_dir, img_size):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.data_ids  = sorted(os.listdir(self.image_dir))
        self.h, self.w = img_size
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        image = Image.open(os.path.join(self.image_dir, data_id)).convert("RGB")
        mask  = Image.open(os.path.join(self.masks_dir, data_id))
        mask  = convert_mask(mask)

        # Resize: bilinear for image, nearest for mask (no label smearing)
        image = image.resize((self.w, self.h), Image.BILINEAR)
        mask  = mask.resize((self.w, self.h), Image.NEAREST)

        image = TF.to_tensor(image)
        image = self.normalize(image)

        mask_arr    = np.array(mask, dtype=np.uint8)
        mask_tensor = torch.from_numpy(mask_arr).long()

        return image, mask_tensor, data_id


# ============================================================================
# Model — MUST match train_segmentation_improved.py exactly
# ============================================================================

class SegmentationHead(nn.Module):
    """
    FPN-style segmentation head (identical to training script).
    stem -> depthwise block1 -> 2× upsample -> block2 -> 2× upsample -> block3 -> classifier
    """
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        # Depthwise separable block with residual
        self.block1 = nn.Sequential(
            nn.Conv2d(256, 256, 7, padding=3, groups=256),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        self.classifier = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block1(x) + x   # residual
        x = self.up1(x)
        x = self.block2(x)
        x = self.up2(x)
        x = self.block3(x)
        return self.classifier(x)


# ============================================================================
# Metrics
# ============================================================================

def compute_iou(pred, target, num_classes=n_classes, ignore_index=0):
    """Mean IoU, optionally ignoring background (class 0)."""
    pred    = torch.argmax(pred, dim=1).view(-1)
    target  = target.view(-1)

    iou_per_class = []
    for c in range(num_classes):
        if c == ignore_index:
            iou_per_class.append(float('nan'))
            continue
        p = pred == c
        t = target == c
        intersection = (p & t).sum().float()
        union        = (p | t).sum().float()
        iou_per_class.append(float('nan') if union == 0
                             else (intersection / union).item())

    return np.nanmean(iou_per_class), iou_per_class


def compute_dice(pred, target, num_classes=n_classes, smooth=1e-6):
    """Mean Dice score per class."""
    pred   = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)

    dice_per_class = []
    for c in range(num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum()
        score = (2 * inter + smooth) / (p.sum() + t.sum() + smooth)
        dice_per_class.append(score.item())

    return float(np.mean(dice_per_class)), dice_per_class


def compute_pixel_accuracy(pred, target, ignore_index=0):
    """Overall pixel accuracy (excluding background)."""
    pred_classes = torch.argmax(pred, dim=1)
    valid_mask   = target != ignore_index
    correct      = (pred_classes == target) & valid_mask
    return correct.sum().float() / valid_mask.sum().float() if valid_mask.sum() > 0 else torch.tensor(0.0)


def compute_per_class_accuracy(pred, target, num_classes=n_classes, ignore_index=0):
    """Per-class pixel accuracy."""
    pred_classes = torch.argmax(pred, dim=1).view(-1)
    target_flat  = target.view(-1)
    acc_per_class = []
    for c in range(num_classes):
        if c == ignore_index:
            acc_per_class.append(float('nan'))
            continue
        t_mask   = target_flat == c
        correct  = (pred_classes[t_mask] == c).float().sum()
        total    = t_mask.float().sum()
        acc_per_class.append(float('nan') if total == 0
                             else (correct / total).item())
    return acc_per_class


# ============================================================================
# Visualisation
# ============================================================================

def save_prediction_comparison(img_tensor, gt_mask, pred_mask, output_path, data_id):
    img  = img_tensor.cpu().numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = np.moveaxis(img, 0, -1) * std + mean
    img  = np.clip(img, 0, 1)

    gt_color   = mask_to_color(gt_mask.cpu().numpy().astype(np.uint8))
    pred_color = mask_to_color(pred_mask.cpu().numpy().astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img);       axes[0].set_title('Input');        axes[0].axis('off')
    axes[1].imshow(gt_color);  axes[1].set_title('Ground Truth'); axes[1].axis('off')
    axes[2].imshow(pred_color);axes[2].set_title('Prediction');   axes[2].axis('off')
    plt.suptitle(f'Sample: {data_id}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_metrics_summary(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # ---- Text file ----
    fp = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(fp, 'w') as f:
        f.write("EVALUATION RESULTS\n" + "=" * 60 + "\n\n")
        f.write(f"  Mean IoU (excl. BG):  {results['mean_iou']:.4f}\n")
        f.write(f"  Mean Dice:            {results['mean_dice']:.4f}\n")
        f.write(f"  Pixel Accuracy:       {results['pixel_acc']:.4f}\n")
        f.write(f"  Mean CE Loss:         {results['mean_loss']:.4f}\n\n")

        f.write("=" * 60 + "\n")
        f.write(f"{'Class':<22} {'IoU':>8} {'Dice':>8} {'Acc':>8}\n")
        f.write("-" * 50 + "\n")
        for i, name in enumerate(class_names):
            iou  = results['class_iou'][i]
            dice = results['class_dice'][i]
            acc  = results['class_acc'][i]
            iou_s  = f"{iou:.4f}"  if not np.isnan(iou)  else "  N/A  "
            dice_s = f"{dice:.4f}" if not np.isnan(dice) else "  N/A  "
            acc_s  = f"{acc:.4f}"  if not np.isnan(acc)  else "  N/A  "
            f.write(f"  {name:<20} {iou_s:>8} {dice_s:>8} {acc_s:>8}\n")

    print(f"\nSaved evaluation metrics to {fp}")

    # ---- Per-class IoU bar chart ----
    fig, ax = plt.subplots(figsize=(12, 6))
    valid_iou = [0 if np.isnan(v) else v for v in results['class_iou']]
    bars = ax.bar(range(n_classes), valid_iou,
                  color=[color_palette[i] / 255 for i in range(n_classes)],
                  edgecolor='black')
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylabel('IoU')
    ax.set_title(f'Per-Class IoU   (Mean: {results["mean_iou"]:.4f})')
    ax.set_ylim(0, 1)
    ax.axhline(y=results['mean_iou'], color='red', linestyle='--', label='Mean IoU')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_iou.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ---- 3-metric grouped bar chart ----
    x    = np.arange(n_classes)
    w    = 0.28
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - w,   [0 if np.isnan(v) else v for v in results['class_iou']],  w, label='IoU',  color='steelblue')
    ax.bar(x,       [0 if np.isnan(v) else v for v in results['class_dice']], w, label='Dice', color='darkorange')
    ax.bar(x + w,   [0 if np.isnan(v) else v for v in results['class_acc']],  w, label='Acc',  color='seagreen')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Score')
    ax.set_title('Per-Class  IoU / Dice / Accuracy')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved charts to {output_dir}/")


# ============================================================================
# Main
# ============================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description='Offroad segmentation evaluation (fixed)')
    parser.add_argument('--model_path',  type=str,
                        default=os.path.join(script_dir, 'segmentation_head_best.pth'),
                        help='Path to trained weights (.pth). '
                             'Use segmentation_head_best.pth for best val IoU checkpoint, '
                             'or segmentation_head.pth for the final epoch.')
    parser.add_argument('--data_dir',    type=str,
                        default=os.path.join(script_dir, '..', 'Offroad_Segmentation_testImages'),
                        help='Path to test / validation dataset')
    parser.add_argument('--output_dir',  type=str, default='./predictions')
    parser.add_argument('--batch_size',  type=int, default=2)
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of comparison visualisations to save')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Image size — identical to training
    w = int(((960 / 2) // 14) * 14)   # 476
    h = int(((540 / 2) // 14) * 14)   # 266

    # ---------- Dataset ----------
    print(f"Loading dataset from {args.data_dir}...")
    valset     = MaskDataset(args.data_dir, img_size=(h, w))
    val_loader = DataLoader(valset, batch_size=args.batch_size,
                            shuffle=False, num_workers=2, pin_memory=True)
    print(f"Loaded {len(valset)} samples")

    # ---------- Backbone: BASE (768-dim) — must match training ----------
    print("Loading DINOv2 backbone...")
    BACKBONE_SIZE = "base"   # <-- FIXED: was "small"
    backbone_archs = {
        "small": "vits14",
        "base":  "vitb14_reg",
        "large": "vitl14_reg",
        "giant": "vitg14_reg",
    }
    backbone_name  = f"dinov2_{backbone_archs[BACKBONE_SIZE]}"
    backbone_model = torch.hub.load("facebookresearch/dinov2", backbone_name)
    backbone_model.eval()
    backbone_model.to(device)
    print("Backbone loaded successfully!")

    # Probe embedding dimension
    sample_img, _, _ = valset[0]
    with torch.no_grad():
        out = backbone_model.forward_features(sample_img.unsqueeze(0).to(device))
    n_embedding = out["x_norm_patchtokens"].shape[2]
    print(f"Embedding dimension: {n_embedding}")   # expected 768

    # ---------- Load model (FPN SegmentationHead — same as training) ----------
    print(f"Loading model from {args.model_path}...")
    classifier = SegmentationHead(
        in_channels=n_embedding,
        out_channels=n_classes,       # 11
        tokenW=w // 14,
        tokenH=h // 14,
    )
    classifier.load_state_dict(torch.load(args.model_path, map_location=device))
    classifier.to(device).eval()
    print("Model loaded successfully!")

    # ---------- Loss function (weighted CE, matches training) ----------
    loss_fn = nn.CrossEntropyLoss(
        weight=CLASS_WEIGHTS.to(device), ignore_index=0
    )

    # ---------- Output sub-dirs ----------
    masks_dir       = os.path.join(args.output_dir, 'masks')
    masks_color_dir = os.path.join(args.output_dir, 'masks_color')
    comparisons_dir = os.path.join(args.output_dir, 'comparisons')
    for d in (masks_dir, masks_color_dir, comparisons_dir):
        os.makedirs(d, exist_ok=True)

    # ---------- Evaluation loop ----------
    print(f"\nRunning evaluation on {len(valset)} images...")

    iou_scores, dice_scores, pixel_accs, ce_losses = [], [], [], []
    all_class_iou, all_class_dice, all_class_acc   = [], [], []
    sample_count = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Evaluating", unit="batch")
        for imgs, labels, data_ids in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            feats   = backbone_model.forward_features(imgs)["x_norm_patchtokens"]
            logits  = classifier(feats)
            outputs = F.interpolate(logits, size=imgs.shape[2:],
                                    mode="bilinear", align_corners=False)

            # Loss
            ce_losses.append(loss_fn(outputs, labels).item())

            # Metrics
            mean_iou,  class_iou  = compute_iou(outputs, labels)
            mean_dice, class_dice = compute_dice(outputs, labels)
            px_acc                = compute_pixel_accuracy(outputs, labels).item()
            cls_acc               = compute_per_class_accuracy(outputs, labels)

            iou_scores.append(mean_iou)
            dice_scores.append(mean_dice)
            pixel_accs.append(px_acc)
            all_class_iou.append(class_iou)
            all_class_dice.append(class_dice)
            all_class_acc.append(cls_acc)

            predicted_masks = torch.argmax(outputs, dim=1)

            # Save predictions
            for i in range(imgs.shape[0]):
                data_id   = data_ids[i]
                base_name = os.path.splitext(data_id)[0]

                pred_mask = predicted_masks[i].cpu().numpy().astype(np.uint8)
                Image.fromarray(pred_mask).save(
                    os.path.join(masks_dir, f'{base_name}_pred.png'))
                cv2.imwrite(
                    os.path.join(masks_color_dir, f'{base_name}_pred_color.png'),
                    cv2.cvtColor(mask_to_color(pred_mask), cv2.COLOR_RGB2BGR))

                if sample_count < args.num_samples:
                    save_prediction_comparison(
                        imgs[i], labels[i], predicted_masks[i],
                        os.path.join(comparisons_dir,
                                     f'sample_{sample_count}_comparison.png'),
                        data_id)
                sample_count += 1

            pbar.set_postfix(iou=f"{mean_iou:.3f}", loss=f"{ce_losses[-1]:.3f}")

    # ---------- Aggregate ----------
    results = {
        'mean_iou':   float(np.nanmean(iou_scores)),
        'mean_dice':  float(np.nanmean(dice_scores)),
        'pixel_acc':  float(np.mean(pixel_accs)),
        'mean_loss':  float(np.mean(ce_losses)),
        'class_iou':  list(np.nanmean(all_class_iou,  axis=0)),
        'class_dice': list(np.nanmean(all_class_dice, axis=0)),
        'class_acc':  list(np.nanmean(all_class_acc,  axis=0)),
    }

    # ---------- Print summary ----------
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Mean IoU (excl. BG):  {results['mean_iou']:.4f}")
    print(f"  Mean Dice:            {results['mean_dice']:.4f}")
    print(f"  Pixel Accuracy:       {results['pixel_acc']:.4f}")
    print(f"  Mean CE Loss:         {results['mean_loss']:.4f}")
    print("=" * 60)
    print(f"\n{'Class':<22} {'IoU':>8} {'Dice':>8} {'Acc':>8}")
    print("-" * 50)
    for i, name in enumerate(class_names):
        iou  = results['class_iou'][i]
        dice = results['class_dice'][i]
        acc  = results['class_acc'][i]
        print(f"  {name:<20} "
              f"{'N/A':>8}" if np.isnan(iou)  else f"  {name:<20} {iou:>8.4f}",
              end="")
        print(f" {dice:>8.4f} {acc:>8.4f}" if not np.isnan(dice) else "")

    save_metrics_summary(results, args.output_dir)

    print(f"\nDone!  Processed {len(valset)} images.")
    print(f"Outputs -> {args.output_dir}/")
    print("  masks/              raw class-ID masks")
    print("  masks_color/        RGB visualisations")
    print(f"  comparisons/        first {args.num_samples} side-by-side comparisons")
    print("  evaluation_metrics.txt")
    print("  per_class_iou.png   per_class_metrics.png")


if __name__ == "__main__":
    main()
