from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from train import DATA_ROOT, SAM2_CHECKPOINT
from utils.data import COCOInstanceDataset
from utils.metrics import KEYS, score

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"

@torch.inference_mode()
def evaluate_masks(predict_mask, cfg, data_root, device, split, *, seed):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    dataset = COCOInstanceDataset(
        data_root, split, cfg.image_size, train=False,
        context_scale=getattr(cfg, "context_scale", 1.25),
    )
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=cfg.num_workers if device.type == "cuda" else 0,
        pin_memory=device.type == "cuda",
    )
    totals = dict.fromkeys(KEYS, 0.0)
    for batch in tqdm(loader, desc=f"{split.capitalize()} seed={seed}", unit="instance", leave=False):
        mask = predict_mask(batch)
        metrics = score(mask, batch["mask"][0].numpy(), {})
        for key in KEYS:
            totals[key] += metrics[key]
    return {key: total / len(dataset) for key, total in totals.items()}

def print_metrics(name, seed, metrics):
    print(
        f"{name} seed={seed}  mIoU={metrics['iou']:.2%}  Dice={metrics['dice']:.2%}  "
        f"BF1={metrics['bf_1']:.2%}  BF2={metrics['bf_2']:.2%}  BF4={metrics['bf_4']:.2%}"
    )

def load_predictor(stage, seed, build_predictor, device):
    seed_dir = f"seed_{seed}"
    head = torch.load(WEIGHTS / stage / seed_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(**head["config"])
    cfg.checkpoint = SAM2_CHECKPOINT
    if "source_lora" in head:
        lora = head["source_lora"]
    else:
        lora = torch.load(WEIGHTS / "stage1" / seed_dir / "best.pt", map_location="cpu", weights_only=False)
    return cfg, build_predictor(cfg, lora, head, device)

def run_test(name, stage, build_predictor, seed, *, split="test", device="cuda", data_root=DATA_ROOT):
    device = torch.device(device)
    cfg, predict = load_predictor(stage, seed, build_predictor, device)

    def predict_mask(batch):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = predict(batch)
        return (logits[0, 0] > cfg.mask_threshold).cpu().numpy()

    metrics = evaluate_masks(predict_mask, cfg, data_root, device, split, seed=seed)
    print_metrics(name, seed, metrics)
