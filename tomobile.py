import torch
from torch.utils.mobile_optimizer import optimize_for_mobile
from model import SegmentationModel

segmodel = SegmentationModel.load_from_checkpoint("best_checkpoint.ckpt", weights_only=False)
segmodel.eval()
segmodel.cpu()
model = segmodel.model
model.eval()
model.cpu()

scripted = torch.jit.script(model)
optimized_model = optimize_for_mobile(scripted)
optimized_model._save_for_lite_interpreter("model.ptl")