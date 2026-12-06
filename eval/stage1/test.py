"""Evaluate the box-prompted SAM2+LoRA baseline on PhySegD."""

import argparse
from pathlib import Path
import sys

import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage2")]

from common.metrics import KEYS, score
from config import LoRAConfig
from data import COCOInstanceDataset
from lora import build_model, load_lora_state
from sam2.postprocess import masks_from_logits


@torch.inference_mode()
def run_test(seed, device, data_root, split):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    path = ROOT / "weights" / "stage1" / f"seed_{seed}" / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = LoRAConfig(**checkpoint["config"])
    cfg.checkpoint = LoRAConfig.checkpoint
    model = build_model(cfg, device=device).eval()
    load_lora_state(model, checkpoint["lora_state"])
    del checkpoint

    dataset = COCOInstanceDataset(data_root, split, cfg.image_size, train=False, cache_size=cfg.cache_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=cfg.num_workers if device.type == "cuda" else 0,
                        pin_memory=device.type == "cuda")
    totals = dict.fromkeys(KEYS, 0.0)
    for batch in tqdm(loader, desc=f"{split.capitalize()} seed={seed}", unit="instance", leave=False):
        image = batch["image"].to(device)
        box = batch["box"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model.forward_logits(image, boxes=box, encoder_trainable=False)
        prediction = masks_from_logits(logits, image.shape[-2:], threshold=cfg.mask_threshold)
        metrics = score(prediction[0, 0].cpu().numpy(), batch["mask"][0].numpy(), {})
        for key in KEYS:
            totals[key] += metrics[key]

    means = {key: totals[key] / len(dataset) for key in KEYS}
    print(f"SAM2+LoRA {split} seed={seed}  mIoU={means['iou']:.2%}  Dice={means['dice']:.2%}  "
          f"BF1={means['bf_1']:.2%}  BF2={means['bf_2']:.2%}  BF4={means['bf_4']:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", "--seeds", dest="seeds", type=int, nargs="+",
                        choices=range(5), default=list(range(5)))
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--data-root", type=Path, default=Path(LoRAConfig.data_root))
    args = parser.parse_args()
    for seed in args.seeds:
        run_test(seed, torch.device(args.device), args.data_root, args.split)
