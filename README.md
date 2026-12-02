# Offroad Segmentation - Ignite 2k26

## Overview
This repository contains the codebase for offroad segmentation, aiming to detect and segment offroad terrains from images. This project is developed as part of a hackathon (Ignite 2k26).

## Directory Structure
- `Offroad_Segmentation_Scripts/`: Contains the primary scripts for training, preprocessing, or running the model constraints.
- `Offroad_Segmentation_Training_Dataset/`: *(Ignored in Git)* Make sure to place your training dataset imagery and annotations here locally.
- `Offroad_Segmentation_testImages/`: *(Ignored in Git)* Make sure to place your verification and test images here locally.

## Training and evaluation

The training script uses DINOv2 features and a segmentation head. Each training and validation split needs matching images and masks in `Color_Images/` and `Segmentation/`. Place the splits under `Offroad_Segmentation_Training_Dataset/train/` and `Offroad_Segmentation_Training_Dataset/val/`.

From the repository root, with Python and a compatible PyTorch installation:

```bash
python -m pip install torch torchvision numpy matplotlib pillow opencv-python tqdm
python Offroad_Segmentation_Scripts/train_segmentation.py
python Offroad_Segmentation_Scripts/test_segmentation.py --model_path Offroad_Segmentation_Scripts/segmentation_head_best.pth --data_dir Offroad_Segmentation_Training_Dataset/val
```

Training downloads the DINOv2 backbone through PyTorch Hub. Evaluation requires the trained head and labeled data.

![Example segmentation comparison](Offroad_Segmentation_Scripts/predictions/comparisons/sample_0_comparison.png)
