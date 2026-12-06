import torch

def train_epoch(model, loader, optimizer, cfg, epoch, device, compute_loss, *, accumulation_steps=1):
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    steps = len(loader)
    total = torch.zeros((), dtype=torch.float64, device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = compute_loss(model, batch, cfg, device)
        group_start = (step - 1) // accumulation_steps * accumulation_steps
        group_size = min(accumulation_steps, steps - group_start)
        (loss / group_size).backward()
        if step == group_start + group_size:
            torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total.add_(loss.detach().double())
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"epoch={epoch:02d} step={step}/{steps} loss={float(total / step):.6f}", flush=True)
    return float(total / steps)


@torch.inference_mode()
def validate(model, loader, cfg, device, predict_logits):
    model.eval()
    values = []
    for batch in loader:
        target = batch["mask"].to(device, non_blocking=True).bool()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = predict_logits(model, batch, device)
        prediction = logits[:, 0] > cfg.mask_threshold
        intersection = (prediction & target).flatten(1).sum(1)
        union = (prediction | target).flatten(1).sum(1)
        values.extend(i / max(u, 1) for i, u in zip(intersection.tolist(), union.tolist()))
    return sum(values) / len(values)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
