"""Shared YOLO prompts and COCO segmentation AP for the PhySegD test split."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.transforms import functional as TF
from tqdm import tqdm
from ultralytics import YOLO
from eval.common import WEIGHTS

YOLO_WEIGHTS = WEIGHTS / "_yolo26/runs/seed_0/weights/best.pt"


def predict_masks(image, boxes, predict, cfg, device):
    """Scale detector boxes to SAM input coordinates, then return masks in original image coordinates."""
    width, height = image.size
    size = cfg.image_size
    tensor = TF.resize(TF.to_tensor(image), [size, size], antialias=True)
    tensor = TF.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[None].to(device)
    for box in boxes * boxes.new_tensor([size / width, size / height] * 2):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction = predict(tensor, box, (height, width))
        if prediction.dtype == torch.bool:  # BPR returns an already thresholded mask.
            mask = F.interpolate(prediction.byte(), size=(height, width), mode="nearest-exact")
        else:
            logits = F.interpolate(prediction.float(), size=(height, width), mode="bilinear", align_corners=False)
            mask = (logits > cfg.mask_threshold).byte()
        yield mask_utils.encode(np.asfortranarray(mask[0, 0].cpu().numpy()))


@torch.inference_mode()
def predict_instances(detector, predict, cfg, image_dir, records, conf, device, model_name):
    predictions = []
    for record in tqdm(records, desc=f"YOLO → {model_name}", unit="image"):
        with Image.open(image_dir / record["file_name"]) as source:
            image = source.convert("RGB")
        result = detector.predict(image, imgsz=640, conf=conf, device=str(device),
                                  verbose=False, save=False)[0]
        detections = result.boxes.cpu()
        if len(detections) == 0:
            continue
        masks = predict_masks(image, detections.xyxy, predict, cfg, device)
        for mask, category, confidence in zip(masks, detections.cls.tolist(), detections.conf.tolist(), strict=True):
            mask["counts"] = mask["counts"].decode("ascii")
            predictions.append({
                "image_id": record["id"],
                "category_id": int(category) + 1,  # prepare_data.py maps PhySegD IDs 1–15 to YOLO IDs 0–14.
                "score": confidence,
                "segmentation": mask,
            })
    return predictions


def mask_ap(ground_truth, predictions):
    with redirect_stdout(StringIO()):
        detections = ground_truth.loadRes(predictions) if predictions else COCO()
        evaluator = COCOeval(ground_truth, detections, iouType="segm")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    names = ("mask_AP", "AP50", "AP75", "APs", "APm", "APl")
    return dict(zip(names, evaluator.stats[:6], strict=True))


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--conf", type=float, default=0.001, help="Minimum YOLO score retained for mask AP")
    parser.add_argument("--yolo-weights", type=Path, default=YOLO_WEIGHTS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser


def run_test(model_name, load_predictor, data_root, args):
    device = torch.device(args.device)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)

    detector = YOLO(str(args.yolo_weights))
    cfg, predict = load_predictor(args.seed, device)
    root = Path(data_root)
    with redirect_stdout(StringIO()):
        ground_truth = COCO(str(root / "annotations/instances_test.json"))
    predictions = predict_instances(detector, predict, cfg, root / "images/test",
                                    ground_truth.imgs.values(), args.conf, device, model_name)
    metrics = mask_ap(ground_truth, predictions)
    scores = "  ".join(f"{name}={value:.2%}" if value >= 0 else f"{name}=N/A" for name, value in metrics.items())
    print(f"YOLO → {model_name} test seed={args.seed}  conf={args.conf:g}  images={len(ground_truth.imgs)}  "
          f"predictions={len(predictions)}  {scores}")
