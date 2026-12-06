"""Train SAM2.1 Large with Q/V LoRA on PhySegD."""

import json
import random
from dataclasses import asdict

import numpy as np
import torch

from .config import DEVICE, RUNS_DIR, LoRAConfig

from model.lora import QueryValueLoRALinear, build_model, lora_state_dict
from model.sam2.postprocess import upsample_mask_logits
from utils.data import build_loaders
from utils.losses import lora_loss
from utils.runtime import save_checkpoint, train_epoch, validate

def predict_logits(model, batch, device):
    image = batch["image"].to(device, non_blocking=True)
    boxes = batch["box"].to(device, non_blocking=True)
    low, _ = model.forward_logits(image, boxes=boxes, encoder_trainable=False)
    return upsample_mask_logits(low, batch["mask"].shape[-2:])

def training_loss(model, batch, cfg, device):
    image = batch["image"].to(device, non_blocking=True)
    boxes = batch["box"].to(device, non_blocking=True)
    target = batch["mask"].to(device, non_blocking=True)
    logits, quality = model.forward_logits(image, boxes=boxes, encoder_trainable=True)
    loss, _, _ = lora_loss(logits, target, quality, cfg)
    return loss

def main():
    cfg = LoRAConfig()
    device = torch.device(DEVICE)
    output = RUNS_DIR / f"seed_{cfg.seed}" / "LoRA"
    output.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.random.default_generator.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    train_loader, val_loader = build_loaders(cfg, device)
    model = build_model(cfg, device=device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best = -1.0
    for epoch in range(1, cfg.epochs + 1):
        model.eval()
        for module in model.modules():
            if isinstance(module, QueryValueLoRALinear):
                module.dropout.train()
        loss = train_epoch(
            model, train_loader, optimizer, cfg, epoch, device, training_loss,
            accumulation_steps=cfg.accumulation_steps,
        )
        iou = validate(model, val_loader, cfg, device, predict_logits)
        improved = iou > best
        best = max(best, iou)
        record = dict(epoch=epoch, train_loss=loss, val_instance_macro_iou=iou, best_val_instance_macro_iou=best)
        payload = dict(config=asdict(cfg), lora_state=lora_state_dict(model))
        if improved:
            save_checkpoint(output / "best.pt", payload)
        save_checkpoint(output / "last.pt", payload)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
