import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transform(height: int = 512, width: int = 512) -> A.Compose:
    return A.Compose([
        A.RandomResizedCrop(
            size=(height, width),
            scale=(0.5, 1.0),
            ratio=(9/16, 16/9),
            interpolation=1,
            p=1.0,
        ),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=0, p=0.4),
        A.Perspective(scale=(0.02, 0.08), p=0.4),
        A.OneOf([
            A.MotionBlur(blur_limit=(3, 9), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.Defocus(radius=(2, 5), p=1.0),
        ], p=0.6),
        A.OneOf([
            A.GaussNoise(std_range=(0.01, 0.08), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.5),
        A.ImageCompression(quality_range=(30, 90), p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.4, 0.2),
            contrast_limit=(-0.3, 0.3),
            p=0.6,
        ),
        A.RandomGamma(gamma_limit=(60, 140), p=0.4),
        A.RandomShadow(
            shadow_roi=(0, 0.0, 1, 1),
            num_shadows_limit=(1, 2),
            shadow_dimension=4,
            p=0.3,
        ),
        A.HueSaturationValue(
            hue_shift_limit=15,
            sat_shift_limit=25,
            val_shift_limit=15,
            p=0.5,
        ),
        A.ChannelShuffle(p=0.1),
        A.Downscale(
            scale_range=(0.4, 0.9),
            interpolation_pair={"downscale": 0, "upscale": 1},
            p=0.3,
        ),
        A.CoarseDropout(
            num_holes_range=(1, 6),
            hole_height_range=(0.02, 0.10),
            hole_width_range=(0.02, 0.10),
            fill=0,
            p=0.3,
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])


def get_val_transform(height: int = 512, width: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(height=height, width=width),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])

train_tf = get_train_transform()

val_tf = get_val_transform()