"""Evaluate fine-tuned BPR with SAM2+LoRA box prompts on the PhySegD test split."""

from types import SimpleNamespace

import numpy as np
import torch

from eval.common import WEIGHTS, evaluate_masks, print_metrics
from eval.other.bpr import build_bpr
from model.lora import build_model as build_lora, load_lora_state
from model.sam2.postprocess import masks_from_logits
from train import DATA_ROOT, SAM2_CHECKPOINT


def refine(model, mmcv, proposals, rgb, coarse, device):
    mask = coarse.astype(np.uint8)
    boxes = proposals(mask)[:, :4].astype(int)
    if not len(boxes):
        return coarse

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    prob_sum = np.zeros_like(mask, dtype=np.float32)
    count = np.zeros_like(prob_sum)
    for start in range(0, len(boxes), 32):
        group = boxes[start:start + 32]
        images, masks = [], []
        for x, y, x2, y2 in group:
            patch = mmcv.imresize(rgb[y:y2, x:x2], (128, 128))
            images.append(mmcv.imnormalize(patch, mean, std, to_rgb=False))
            masks.append(mmcv.imresize(mask[y:y2, x:x2], (128, 128), interpolation="nearest"))
        images = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device)
        masks = torch.from_numpy(np.stack(masks)).to(device=device, dtype=torch.float32)
        meta = [dict(ori_shape=(64, 64, 3), flip=False)] * len(group)
        probabilities = model.simple_test(images, meta, [masks], rescale=True)
        for (x, y, x2, y2), prob in zip(group, probabilities):
            prob_sum[y:y2, x:x2] += prob
            count[y:y2, x:x2] += 1

    covered = count > 0
    mask[covered] = prob_sum[covered] / count[covered] > 0.5
    return mask.astype(bool)


@torch.inference_mode()
def run_test(seed, device="cuda", data_root=DATA_ROOT):
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    checkpoint = torch.load(WEIGHTS / "stage1" / f"seed_{seed}" / "best.pt", map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(**checkpoint["config"])
    cfg.checkpoint = SAM2_CHECKPOINT
    sam = build_lora(cfg, device=device).eval()
    load_lora_state(sam, checkpoint["lora_state"])
    del checkpoint
    bpr, mmcv, proposals = build_bpr(WEIGHTS / "stageBPR" / f"seed_{seed}" / "iter_160000.pth", device)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def predict_mask(batch):
        images = batch["image"]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = sam.forward_logits(images.to(device), boxes=batch["box"].to(device))
        coarse = masks_from_logits(logits, images.shape[-2:], threshold=cfg.mask_threshold)[0, 0].cpu().numpy()
        rgb = ((images[0] * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        return refine(bpr, mmcv, proposals, rgb, coarse, device)

    metrics = evaluate_masks(predict_mask, cfg, data_root, device, "test", seed=seed)
    print_metrics("BPR", seed, metrics)


if __name__ == "__main__":
    run_test(seed=4)

# BPR seed=0  mIoU=91.80%  Dice=95.64%  BF1=67.76%  BF2=83.38%  BF4=94.98%
# BPR seed=1  mIoU=91.79%  Dice=95.64%  BF1=67.62%  BF2=83.32%  BF4=95.06%
# BPR seed=2  mIoU=91.61%  Dice=95.49%  BF1=67.91%  BF2=83.32%  BF4=94.82%
# BPR seed=3  mIoU=91.78%  Dice=95.63%  BF1=68.04%  BF2=83.59%  BF4=95.12%
# BPR seed=4  mIoU=91.69%  Dice=95.58%  BF1=67.43%  BF2=83.27%  BF4=94.83%
