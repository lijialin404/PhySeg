"""Evaluate PhySeg on the PhySegD test split."""

from eval.common import run_test
from model.network import build_model


def physeg_predictor(cfg, lora, head, device):
    model = build_model(cfg, device, source_lora=lora)
    model.refine_head.load_state_dict(head["head_state"])
    model.eval()

    def predict(batch):
        return model(
            batch["image"].to(device), batch["box"].to(device),
            roi_boxes=batch["roi_box"].to(device),
        )

    return predict


if __name__ == "__main__":
    run_test("PhySeg", "stage2", physeg_predictor, seed="paper")
    # run_test("PhySeg", "stage2", physeg_predictor, seed="0")
# PhySeg paper  mIoU=91.87%  Dice=95.68%  BF1=68.32%  BF2=84.02%  BF4=95.19%
# PhySeg seed=0  mIoU=91.92%  Dice=95.70%  BF1=68.51%  BF2=84.24%  BF4=95.35%
# PhySeg seed=1  mIoU=91.98%  Dice=95.74%  BF1=68.44%  BF2=84.08%  BF4=95.30%
# PhySeg seed=2  mIoU=91.72%  Dice=95.55%  BF1=67.90%  BF2=83.78%  BF4=95.09%
# PhySeg seed=3  mIoU=91.85%  Dice=95.66%  BF1=68.32%  BF2=84.03%  BF4=95.24%
# PhySeg seed=4  mIoU=91.84%  Dice=95.66%  BF1=68.05%  BF2=83.72%  BF4=95.13%
