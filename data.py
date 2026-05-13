import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import tv_tensors
from PIL import Image as PILImage
from transforms import train_tf, val_tf
import lightning as L

class SkinDataset(Dataset):
    def __init__(self, ids, images_dir, masks_dir, transform=None):
        self.ids        = ids
        self.images_dir = images_dir
        self.masks_dir  = masks_dir
        self.transform  = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name     = self.ids[idx]
        pil_img  = PILImage.open(os.path.join(self.images_dir, name + ".jpg")).convert("RGB")
        pil_mask = PILImage.open(os.path.join(self.masks_dir,  name + "_segmentation.png")).convert("L")

        image = torch.from_numpy(np.array(pil_img).astype(np.uint8))
        mask  = torch.from_numpy(np.array(pil_mask).astype(np.uint8))

        if self.transform:
            transformed = self.transform(image=image.numpy(), mask=mask.numpy())
            image = transformed["image"]
            mask = transformed["mask"]

        mask = (mask > 0).long().squeeze(0)
        return image, mask

class SkinDataModule(L.LightningDataModule):
    def __init__(self, images_dir, masks_dir, batch_size, val_split=0.1, seed=42):
        super().__init__()
        self.images_dir = images_dir
        self.masks_dir  = masks_dir
        self.batch_size = batch_size
        self.val_split  = val_split
        self.seed       = seed

    def setup(self):
        all_ids   = sorted(f[:-4] for f in os.listdir(self.images_dir) if f.endswith(".jpg"))
        generator = torch.Generator().manual_seed(self.seed)
        perm      = torch.randperm(len(all_ids), generator=generator).tolist()
        n_val     = int(len(all_ids) * self.val_split)
        train_ids = [all_ids[i] for i in perm[n_val:]]
        val_ids   = [all_ids[i] for i in perm[:n_val]]

        self.train_ds = SkinDataset(train_ids, self.images_dir, self.masks_dir, transform=train_tf)
        self.val_ds   = SkinDataset(val_ids,   self.images_dir, self.masks_dir, transform=val_tf)

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=4, shuffle=True, num_workers=2, drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=1, shuffle=False, num_workers=2)