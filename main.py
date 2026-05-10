import torch
import lightning as L
from lightning.pytorch.callbacks import StochasticWeightAveraging, ModelCheckpoint
from model import SegmentationModel
from data import SkinDataModule

IMAGES_DIR  = "images"
MASKS_DIR   = "labels"
NUM_CLASSES = 2
BATCH_SIZE  = 4
EPOCHS      = 40
LR          = 2e-4
VAL_SPLIT   = 0.1
SWA_START   = 15/40
SWA_LR      = 1e-4

if __name__ == "__main__":
    datamodule = SkinDataModule(IMAGES_DIR, MASKS_DIR, BATCH_SIZE, VAL_SPLIT)
    model      = SegmentationModel(NUM_CLASSES, LR)

    callbacks = [
        StochasticWeightAveraging(swa_lrs=SWA_LR, swa_epoch_start=SWA_START),
        ModelCheckpoint(monitor="val_loss", mode="min", filename="best-{epoch:02d}-{val_loss:.4f}"),
    ]

    trainer = L.Trainer(
        max_epochs=EPOCHS,
        callbacks=callbacks,
        accelerator="gpu",
        devices=1,
        log_every_n_steps=1,
    )

    trainer.fit(model, datamodule=datamodule)
    torch.save(model.state_dict(), "swa_model.pth")