import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        input = input[:, 1, :, :]
        input = torch.sigmoid(input)
        score = 2 * (input * target).sum() / (input.sum() + target.sum() + 1e-6)
        return 1-score