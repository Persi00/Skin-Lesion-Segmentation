import torch
import torchvision.models as models
from loss import DiceLoss
import lightning as L

class SegmentationModel(L.LightningModule):
    def __init__(self, num_classes, lr):
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self.model = models.segmentation.deeplabv3_mobilenet_v3_large(
            num_classes=num_classes,
        )

        self.criterion = DiceLoss()

    def forward(self, x):
        return self.model(x)["out"]

    def training_step(self, batch, batch_idx):
        images, masks = batch
        loss = self.criterion(self(images), masks)
        self.log("train_loss", loss, on_epoch=True, on_step=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, masks = batch
        loss = self.criterion(self(images), masks)
        self.log("val_loss", loss, on_epoch=True, on_step=False, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.01)
        return {"optimizer": optimizer}