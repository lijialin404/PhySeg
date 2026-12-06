from dataclasses import dataclass
from pathlib import Path

from train import DATA_ROOT, SAM2_CHECKPOINT

DEVICE = "cuda"
RUNS_DIR = Path(__file__).resolve().parent / "runs"


@dataclass
class LoRAConfig:
    data_root: str = DATA_ROOT
    checkpoint: str = SAM2_CHECKPOINT
    image_size: int = 1024
    batch_size: int = 1
    accumulation_steps: int = 1
    num_workers: int = 2
    prefetch_factor: int = 4
    grad_clip: float = 1.0
    mask_threshold: float = 0.0
    box_noise: float = 0.1
    box_noise_bound: int = 20
    model_size: str = "large"
    epochs: int = 15
    cache_size: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    seed: int = 0
    focal_weight: float = 20.0
    dice_weight: float = 1.0
    iou_weight: float = 1.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    iou_use_l1_loss: bool = True
