"""
Segmentation Training Script - IMPROVED VERSION
All optimizations applied directly based on baseline analysis:
  - Baseline Val IoU: 0.2936 (10 epochs, no augmentation, SGD, no class weighting)
  - Target: >0.55+ mIoU

Key changes from baseline:
  1. Class-weighted CrossEntropyLoss (critical - Logs/Flowers are nearly 0 IoU)
  2. Backbone upgraded small -> base (768-dim vs 384-dim features)
  3. n_epochs 10 -> 40 (model was still improving at epoch 10)
  4. SGD -> AdamW optimizer
  5. Cosine LR scheduler added
  6. Data augmentation: RandomHorizontalFlip, ColorJitter, RandomRotation, RandomResizedCrop
  7. Deeper segmentation head with FPN-style upsampling
  8. Save best checkpoint by val IoU
  9. Mask augmentation uses nearest-neighbor (no interpolation artifacts)
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import cv2
import os
import random
from tqdm import tqdm

plt.switch_backend('Agg')


# ============================================================================
# Utility
# ============================================================================

def save_image(img, filename):
    img = np.array(img)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = np.moveaxis(img, 0, -1)
    img = (img * std + mean) * 255
    cv2.imwrite(filename, img[:, :, ::-1])


# ============================================================================
# Class Mapping
# ============================================================================

value_map = {
    0: 0,        # Background (ignored in scoring but kept)
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    600: 6,      # Flowers  <-- NOTE: added, was missing in baseline!
    700: 7,      # Logs
    800: 8,      # Rocks
    7100: 9,     # Landscape
    10000: 10    # Sky
}
n_classes = len(value_map)  # 11

# ---- CLASS WEIGHTS -----------------------------------------------------------
# Computed from dataset distribution hints (doc says Logs=700, Flowers=600 are rare)
# Dominant: Sky (10), Landscape (9), Dry Grass (3) -> lower weights
# Rare:     Logs (7), Flowers (6)                  -> higher weights
# Background (0) ignored -> weight 0
CLASS_WEIGHTS = torch.tensor([
    0.0,   # 0: Background (ignore)
    1.0,   # 1: Trees
    1.5,   # 2: Lush Bushes
    0.8,   # 3: Dry Grass (common)
    1.5,   # 4: Dry Bushes
    1.2,   # 5: Ground Clutter
    6.0,   # 6: Flowers (rare) //OG 4
    6.0,   # 7: Logs (rare) // OG 4
    1.5,   # 8: Rocks
    0.5,   # 9: Landscape (dominant)
    0.3,   # 10: Sky (most dominant)
], dtype=torch.float32)


def convert_mask(mask):
    """Convert raw mask pixel values to class IDs."""
    arr = np.array(mask, dtype=np.int32)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)


# ============================================================================
# Joint Augmentation Dataset
# ============================================================================

class MaskDataset(Dataset):
    def __init__(self, data_dir, img_size, augment=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.data_ids = sorted(os.listdir(self.image_dir))
        self.h, self.w = img_size
        self.augment = augment

        # Image-only transforms
        self.color_jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1
        )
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

        # --- Resize (nearest for mask to avoid interpolation artifacts) ---
        image = image.resize((self.w, self.h), Image.BILINEAR)
        mask  = mask.resize((self.w, self.h), Image.NEAREST)

        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)

            # Random vertical flip
            if random.random() > 0.3:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)

            if random.random() > 0.7:
                image = TF.adjust_brightness(image, random.uniform(0.7, 1.3)) #extra

            # Random rotation (-15 to +15 degrees)
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask  = TF.rotate(mask,  angle, interpolation=TF.InterpolationMode.NEAREST)

            # Random crop & resize (scale 80-100%)
            scale = random.uniform(0.80, 1.0)
            crop_h = int(self.h * scale)
            crop_w = int(self.w * scale)
            i = random.randint(0, self.h - crop_h)
            j = random.randint(0, self.w - crop_w)
            image = TF.resized_crop(image, i, j, crop_h, crop_w, (self.h, self.w),
                                    interpolation=TF.InterpolationMode.BILINEAR)
            mask  = TF.resized_crop(mask,  i, j, crop_h, crop_w, (self.h, self.w),
                                    interpolation=TF.InterpolationMode.NEAREST)

            # Color jitter (image only)
            image = self.color_jitter(image)

            # Random Gaussian blur
            if random.random() > 0.5:
                image = image.filter(__import__('PIL.ImageFilter', fromlist=['GaussianBlur']).GaussianBlur(radius=1))

        image = TF.to_tensor(image)
        image = self.normalize(image)

        # Mask to tensor: keep as uint8, scale 0-10
        mask_arr = np.array(mask, dtype=np.uint8)
        mask_tensor = torch.from_numpy(mask_arr).long()

        return image, mask_tensor


# ============================================================================
# Model: Deeper Segmentation Head with FPN-style upsampling
# ============================================================================

class SegmentationHead(nn.Module):
    """
    Improved segmentation head:
    - Deeper feature extraction
    - Progressive upsampling (x2 at two stages) for finer boundaries
    - Batch normalisation for stable training
    """
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        # Depthwise separable block
        self.block1 = nn.Sequential(
            nn.Conv2d(256, 256, 7, padding=3, groups=256),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        # Upsample x2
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

        # Upsample x2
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
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)

    iou_per_class = []
    for c in range(num_classes):
        if c == ignore_index:
            continue
        p = pred == c
        t = target == c
        intersection = (p & t).sum().float()
        union = (p | t).sum().float()
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append((intersection / union).item())

    return np.nanmean(iou_per_class)


def compute_dice(pred, target, num_classes=n_classes, smooth=1e-6):
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    scores = []
    for c in range(num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum()
        score = (2 * inter + smooth) / (p.sum() + t.sum() + smooth)
        scores.append(score.item())
    return np.mean(scores)


def compute_pixel_accuracy(pred, target):
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().item()


def evaluate_metrics(model, backbone, loader, device):
    model.eval()
    ious, dices, accs = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Evaluating", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            feats = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = model(feats)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            ious.append(compute_iou(outputs, labels))
            dices.append(compute_dice(outputs, labels))
            accs.append(compute_pixel_accuracy(outputs, labels))
    model.train()
    return np.mean(ious), np.mean(dices), np.mean(accs)


# ============================================================================
# Plotting
# ============================================================================

def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0,0].plot(history['train_loss'], label='Train'); axes[0,0].plot(history['val_loss'], label='Val')
    axes[0,0].set_title('Loss'); axes[0,0].set_xlabel('Epoch'); axes[0,0].legend(); axes[0,0].grid(True)

    axes[0,1].plot(history['train_iou'], label='Train'); axes[0,1].plot(history['val_iou'], label='Val')
    axes[0,1].set_title('mIoU'); axes[0,1].set_xlabel('Epoch'); axes[0,1].legend(); axes[0,1].grid(True)

    axes[1,0].plot(history['train_dice'], label='Train'); axes[1,0].plot(history['val_dice'], label='Val')
    axes[1,0].set_title('Dice Score'); axes[1,0].set_xlabel('Epoch'); axes[1,0].legend(); axes[1,0].grid(True)

    axes[1,1].plot(history['train_pixel_acc'], label='Train'); axes[1,1].plot(history['val_pixel_acc'], label='Val')
    axes[1,1].set_title('Pixel Accuracy'); axes[1,1].set_xlabel('Epoch'); axes[1,1].legend(); axes[1,1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_metrics_curves.png'), dpi=150)
    plt.close()
    print(f"Saved plots to {output_dir}/all_metrics_curves.png")


def save_history_to_file(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    fp = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(fp, 'w') as f:
        f.write("TRAINING RESULTS (IMPROVED)\n" + "="*60 + "\n\n")
        f.write(f"  Final Val IoU:      {history['val_iou'][-1]:.4f}\n")
        f.write(f"  Best Val IoU:       {max(history['val_iou']):.4f} (Epoch {np.argmax(history['val_iou'])+1})\n")
        f.write(f"  Final Val Dice:     {history['val_dice'][-1]:.4f}\n")
        f.write(f"  Final Val Accuracy: {history['val_pixel_acc'][-1]:.4f}\n\n")
        f.write("="*60 + "\nPer-Epoch History:\n" + "-"*100 + "\n")
        f.write("{:<8}{:<12}{:<12}{:<12}{:<12}{:<12}{:<12}\n".format(
            "Epoch","TrainLoss","ValLoss","TrainIoU","ValIoU","TrainDice","ValDice"))
        f.write("-"*100 + "\n")
        for i in range(len(history['train_loss'])):
            f.write("{:<8}{:<12.4f}{:<12.4f}{:<12.4f}{:<12.4f}{:<12.4f}{:<12.4f}\n".format(
                i+1, history['train_loss'][i], history['val_loss'][i],
                history['train_iou'][i], history['val_iou'][i],
                history['train_dice'][i], history['val_dice'][i]))
    print(f"Saved metrics to {fp}")


# ============================================================================
# Main
# ============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ---------- Hyperparameters ----------
    BACKBONE_SIZE  = "base"      # CHANGE: small->base (768-dim vs 384-dim)
    batch_size     = 4           # increase to 4 if VRAM allows
    n_epochs       = 15          # CHANGE: 10->21
    lr             = 3e-4        # slightly higher for AdamW
    weight_decay   = 1e-4

    # w = int(((960 / 2) // 14) * 14)   # 476  //OG
    # h = int(((540 / 2) // 14) * 14)   # 266

    w = int((960 // 14) * 14)   # ~952
    h = int((540 // 14) * 14)   # ~532

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'train_stats_improved')
    os.makedirs(output_dir, exist_ok=True)

    # ---------- Datasets ----------
    data_dir = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset', 'train')
    val_dir  = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset', 'val')

    trainset = MaskDataset(data_dir, img_size=(h, w), augment=True)
    valset   = MaskDataset(val_dir,  img_size=(h, w), augment=False)

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                               num_workers=2, pin_memory=True)
    val_loader   = DataLoader(valset,   batch_size=batch_size, shuffle=False,
                               num_workers=2, pin_memory=True)

    print(f"Train: {len(trainset)} | Val: {len(valset)}")

    # ---------- Backbone ----------
    print(f"Loading DINOv2-{BACKBONE_SIZE} backbone...")
    backbone_archs = {
        "small": "vits14",
        "base":  "vitb14_reg",   # 768-dim - significantly better features
        "large": "vitl14_reg",
        "giant": "vitg14_reg",
    }
    backbone_name = f"dinov2_{backbone_archs[BACKBONE_SIZE]}"
    backbone = torch.hub.load("facebookresearch/dinov2", backbone_name)
    backbone.eval()
    backbone.to(device)
    print("Backbone loaded!")

    # Probe embedding dim
    with torch.no_grad():
        sample_imgs, _ = next(iter(train_loader))
        feats = backbone.forward_features(sample_imgs.to(device))["x_norm_patchtokens"]
        for param in backbone.parameters():
            param.requires_grad = False
    n_embedding = feats.shape[2]
    print(f"Embedding dim: {n_embedding}  |  Patch tokens shape: {feats.shape}")

    # ---------- Model ----------
    classifier = SegmentationHead(
        in_channels=n_embedding,
        out_channels=n_classes,
        tokenW=w // 14,
        tokenH=h // 14,
    ).to(device)

    # ---------- Loss: weighted CrossEntropy ----------
    weights = CLASS_WEIGHTS.to(device)
    # loss_fct = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=0) //OG
    from torch.nn import functional as F
    def focal_loss(logits, labels, gamma=2.0):
        ce = F.cross_entropy(logits, labels, weight=weights, ignore_index=0, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** gamma * ce).mean()

    loss_fct = focal_loss
    # Optionally swap for Focal Loss (uncomment below):
    # from torch.nn import functional as F
    # def focal_loss(logits, labels, gamma=2.0):
    #     ce = F.cross_entropy(logits, labels, weight=weights, ignore_index=0, reduction='none')
    #     pt = torch.exp(-ce)
    #     return ((1 - pt) ** gamma * ce).mean()
    # loss_fct = focal_loss

    # ---------- Optimizer: AdamW ----------
    optimizer = optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)

    # ---------- LR Scheduler: cosine ----------
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

    # ---------- Training ----------
    history = {k: [] for k in [
        'train_loss','val_loss','train_iou','val_iou',
        'train_dice','val_dice','train_pixel_acc','val_pixel_acc'
    ]}

    best_val_iou = 0.0
    best_epoch   = 0
    best_model_path = os.path.join(script_dir, "segmentation_head_best.pth")

    print("\nStarting training...")
    print("="*80)

    for epoch in range(n_epochs):
        # --- Train ---
        classifier.train()
        train_losses = []

        pbar = tqdm(train_loader, desc=f"E{epoch+1:02d}/{n_epochs} [Train]", leave=False)
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            with torch.no_grad():
                feats = backbone.forward_features(imgs)["x_norm_patchtokens"]

            logits  = classifier(feats)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)

            loss = loss_fct(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # --- Val loss ---
        classifier.eval()
        val_losses = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                feats   = backbone.forward_features(imgs)["x_norm_patchtokens"]
                logits  = classifier(feats)
                outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
                val_losses.append(loss_fct(outputs, labels).item())

        # --- Metrics (every epoch) ---
        train_iou, train_dice, train_acc = evaluate_metrics(classifier, backbone, train_loader, device)
        val_iou,   val_dice,   val_acc   = evaluate_metrics(classifier, backbone, val_loader,   device)

        scheduler.step()

        # Store
        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(np.mean(val_losses))
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)
        history['train_dice'].append(train_dice)
        history['val_dice'].append(val_dice)
        history['train_pixel_acc'].append(train_acc)
        history['val_pixel_acc'].append(val_acc)

        # Save best
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_epoch   = epoch + 1
            torch.save(classifier.state_dict(), best_model_path)

        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1:02d}/{n_epochs} | "
              f"TrainLoss={np.mean(train_losses):.4f} | ValLoss={np.mean(val_losses):.4f} | "
              f"TrainIoU={train_iou:.4f} | ValIoU={val_iou:.4f} | "
              f"ValDice={val_dice:.4f} | LR={current_lr:.2e} | "
              f"{'* BEST' if val_iou == best_val_iou else ''}")

    # --- Save final ---
    final_model_path = os.path.join(script_dir, "segmentation_head.pth")
    torch.save(classifier.state_dict(), final_model_path)
    save_training_plots(history, output_dir)
    save_history_to_file(history, output_dir)

    print("\n" + "="*80)
    print(f"Training complete!")
    print(f"  Best Val IoU:  {best_val_iou:.4f} at epoch {best_epoch}")
    print(f"  Final Val IoU: {history['val_iou'][-1]:.4f}")
    print(f"  Best model saved: {best_model_path}")
    print(f"  Final model saved: {final_model_path}")
    print("="*80)


if __name__ == "__main__":
    main()
