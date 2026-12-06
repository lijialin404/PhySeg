import json
import random
from dataclasses import asdict

import numpy as np
import torch

from .config import DEVICE, RUNS_DIR, Config

from model.network import build_model
from utils.data import build_loaders
from utils.losses import segmentation_loss
from utils.runtime import save_checkpoint, train_epoch, validate

def predict_logits(model, batch, device):
    image = batch["image"].to(device, non_blocking=True)
    box = batch["box"].to(device, non_blocking=True)
    roi = batch["roi_box"].to(device, non_blocking=True)
    return model.forward_refined(image, box, roi_boxes=roi).logits

def training_loss(model, batch, cfg, device):
    target = batch["mask"].to(device, non_blocking=True)
    logits = predict_logits(model, batch, device)
    loss, _ = segmentation_loss(logits, target, cfg)
    return loss

def main():
    cfg = Config()
    device = torch.device(DEVICE)
    source = torch.load(cfg.source_lora_checkpoint, map_location="cpu", weights_only=False)
    output = RUNS_DIR / f"seed_{cfg.seed}" / "PhySeg"
    output.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.random.default_generator.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    train_loader, val_loader = build_loaders(cfg, device)
    model = build_model(cfg, device, source)
    del source
    optimizer = torch.optim.AdamW(model.refine_head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg.cosine_epochs, eta_min=cfg.minimum_learning_rate,
    )
    best = -1.0
    print(f"seed={cfg.seed} source={cfg.source_lora_checkpoint} device={device}", flush=True)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss = train_epoch(model, train_loader, optimizer, cfg, epoch, device, training_loss)
        iou = validate(model, val_loader, cfg, device, predict_logits)
        improved = iou > best
        best = max(best, iou)
        record = dict(epoch=epoch, train_loss=loss, val_instance_macro_iou=iou, best_val_instance_macro_iou=best)
        scheduler.step()
        payload = dict(
            config=asdict(cfg),
            head_state=model.refine_head.state_dict(),
            source_lora=model.source_lora,
        )
        if improved:
            save_checkpoint(output / "best.pt", payload)
        save_checkpoint(output / "last.pt", payload)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
