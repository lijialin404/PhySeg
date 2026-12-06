from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from model.lora import build_model as build_lora, load_lora_state
from model.network import PhySeg
from model.refiner import Refiner, SpatialRefineOutput
from eval.common import run_test
from utils.geometry import _inverse_grid

class SingleMaskUpdateHead(Refiner):
    def __init__(self, *, width, max_logit_residual):
        super().__init__(width=width, max_logit_residual=max_logit_residual)
        for stage in self.stages[:-1]:
            stage.residual_head = nn.Identity()

    def forward(self, coarse_logits, roi_boxes, output_size, *, decoder_features):
        height, width = output_size
        sizes = self.stage_sizes
        base = F.interpolate(coarse_logits.float(), size=(height, width),
                             mode="bilinear", align_corners=False)
        details = self._detail_features(decoder_features, roi_boxes, sizes, height, width)
        guidance = self._guidance(decoder_features, roi_boxes, sizes, height, width)

        state = None
        for index, size in enumerate(sizes):
            if index == 0:
                inputs = self.semantic_seed(torch.cat((guidance[index], details[index]), dim=1))
            else:
                inputs = torch.cat((self._resize(state, size), guidance[index], details[index]), dim=1)
            coarse_roi = self._sample(base, roi_boxes, size, height, width)
            state, stage_output = self.stages[index](inputs, coarse_roi)

        delta = (self.max_logit_residual * torch.tanh(stage_output)).float()
        grid, valid = _inverse_grid(roi_boxes.float(), height, width)
        residual = F.grid_sample(delta, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        residual = residual * valid.to(residual.dtype)
        return SpatialRefineOutput(base + residual, base, residual, roi_boxes.float(), sizes)

def abr_predictor(cfg, lora, head, device):
    settings = SimpleNamespace(**lora["config"])
    settings.checkpoint = cfg.checkpoint
    settings.image_size = cfg.image_size
    base = build_lora(settings, device=device)
    load_lora_state(base, lora["lora_state"])
    refiner = SingleMaskUpdateHead(width=cfg.refiner_width, max_logit_residual=cfg.max_logit_residual)
    refiner.load_state_dict(head["head_state"])
    model = PhySeg(base, refiner, cfg.context_scale).to(device).eval()

    def predict(batch):
        return model(batch["image"].to(device), batch["box"].to(device),
                     roi_boxes=batch["roi_box"].to(device))

    return predict

if __name__ == "__main__":
    run_test("PhySeg abR val", "stage2_abR", abr_predictor, seed=4, split="val")

# PhySeg abR val seed=0  mIoU=92.06%  Dice=95.79%  BF1=67.61%  BF2=84.15%  BF4=95.68%
# PhySeg abR val seed=1  mIoU=92.09%  Dice=95.81%  BF1=67.67%  BF2=84.14%  BF4=95.72%
# PhySeg abR val seed=2  mIoU=92.11%  Dice=95.82%  BF1=67.72%  BF2=84.16%  BF4=95.63%
# PhySeg abR val seed=3  mIoU=92.20%  Dice=95.87%  BF1=68.97%  BF2=84.91%  BF4=95.77%
# PhySeg abR val seed=4  mIoU=92.11%  Dice=95.82%  BF1=67.51%  BF2=84.05%  BF4=95.70%
