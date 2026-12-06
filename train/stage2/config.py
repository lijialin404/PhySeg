"""PhySeg Full training defaults for the frozen SAM2+LoRA backbone."""

from dataclasses import dataclass
from pathlib import Path

from train import DATA_ROOT, SAM2_CHECKPOINT, SOURCE_LORA_CHECKPOINT

DEVICE = "cuda"
RUNS_DIR = Path(__file__).resolve().parent / "runs"


@dataclass
class Config:
    seed: int = 0
    data_root: str = DATA_ROOT
    checkpoint: str = SAM2_CHECKPOINT
    source_lora_checkpoint: str = SOURCE_LORA_CHECKPOINT
    image_size: int = 1024
    batch_size: int = 1
    epochs: int = 15
    num_workers: int = 2
    cache_size: int = 2
    prefetch_factor: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    cosine_epochs: int = 15
    minimum_learning_rate: float = 1e-6
    grad_clip: float = 1.0
    mask_threshold: float = 0.0
    box_noise: float = 0.1
    box_noise_bound: int = 20
    focal_weight: float = 1.0
    dice_weight: float = 1.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    refiner_width: int = 64
    context_scale: float = 1.25
    max_logit_residual: float = 8.0
