import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "PhySeg_main" / "PhySeg" / "Data" / "PhySegD"
DATASET = HERE / "dataset"

def prepare_split(split):
    annotation_file = SOURCE / "annotations" / f"instances_{split}.json"
    data = json.loads(annotation_file.read_text(encoding="utf-8"))
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    by_image = defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)

    for image in data["images"]:
        name = image["file_name"]
        image_path = image_dir / name
        if not image_path.exists():
            image_path.hardlink_to(SOURCE / "images" / split / name)

        width, height = image["width"], image["height"]
        lines = []
        for ann in by_image[image["id"]]:
            x, y, w, h = ann["bbox"]
            cx, cy = (x + w / 2) / width, (y + h / 2) / height
            cls = ann["category_id"] - 1
            lines.append(f"{cls} {cx:.9f} {cy:.9f} {w / width:.9f} {h / height:.9f}\n")
        (label_dir / name).with_suffix(".txt").write_text("".join(lines), encoding="utf-8")

    print(f"{split}: {len(data['images'])} images, {len(data['annotations'])} boxes")
    return data["categories"]

def main():
    categories = prepare_split("train")
    for split in ("val", "test"):
        prepare_split(split)
    names = [f"  {c['id'] - 1}: {c['name']}" for c in sorted(categories, key=lambda c: c["id"])]
    config = [f"path: {DATASET.as_posix()}", "train: images/train", "val: images/val",
              "test: images/test", "names:", *names]
    (HERE / "physegd.yaml").write_text("\n".join(config) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
