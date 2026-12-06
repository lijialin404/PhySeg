"""Evaluate YOLO-prompted PhySeg masks on PhySegD test with COCO segmentation AP."""

from eval.common import load_predictor
from eval.stage2.physeg_test import physeg_predictor
from train import DATA_ROOT
from utils.data import roi_box_from_prompt
from .yolo_mask_eval import make_parser, run_test


def load_physeg(seed, device):
    cfg, refine = load_predictor("stage2", seed, physeg_predictor, device)

    def predict(image, box, original_size):
        roi = roi_box_from_prompt(box, original_size, cfg.image_size, cfg.context_scale)
        return refine({"image": image, "box": box[None], "roi_box": roi[None]})

    return cfg, predict


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--seed", type=int, choices=range(5), default=0, help="PhySeg seed")
    run_test("PhySeg", load_physeg, DATA_ROOT, parser.parse_args())


if __name__ == "__main__":
    main()

# YOLO → PhySeg test seed=0  conf=0.001  images=976  predictions=2655  mask_AP=82.66%  AP50=92.99%  AP75=91.31%  APs=N/A  APm=38.48%  APl=88.38%
