import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DEFAULT_SEED = 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune the COCO-pretrained YOLO26s detector on PhySegD.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    model = YOLO(str(ROOT.parents[1] / "weights" / "_yolo26" / "weights" / "yolo26s.pt"))
    model.train(
        data=str(ROOT / "physegd.yaml"),
        epochs=15,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        seed=args.seed,
        flipud=0.5,
        project=str(ROOT / "runs"),
        name=f"seed_{args.seed}",
    )
