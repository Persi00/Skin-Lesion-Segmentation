import torch
from torchvision import tv_tensors
import torchvision.transforms.v2 as v2
 
_dtype_map = {tv_tensors.Image: torch.float32, tv_tensors.Mask: torch.long}

train_tf = v2.Compose([
        v2.RandomResizedCrop(
            size=(512, 512),
            scale=(0.5, 1.0),
            ratio=(9/16, 16/9),
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        v2.RandomHorizontalFlip(),
        v2.RandomPerspective(distortion_scale=0.3, p=0.4),
        v2.RandomAffine(degrees=15, translate=(0.05, 0.05), shear=5, interpolation=v2.InterpolationMode.BILINEAR),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        v2.RandomGrayscale(p=0.1),
        v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.3),
        v2.ToDtype(_dtype_map, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        v2.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0),
    ])

val_tf = v2.Compose([
        v2.Resize(
            size=(512, 512),
            interpolation=v2.InterpolationMode.BILINEAR,
        ),
        v2.ToDtype(_dtype_map, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])