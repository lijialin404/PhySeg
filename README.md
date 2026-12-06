 # PhySeg: Progressively Refining SAM for Accurate Phytoplankton Segmentation
 
[![arXiv](https://img.shields.io/badge/arXiv-2610.36722-b31b1b.svg)](https://arxiv.org/abs/2610.36722)

Official implementation of **Progressively Refining SAM for Accurate Phytoplankton Segmentation**.

> **Progressively Refining SAM for Accurate Phytoplankton Segmentation**  
> Jialin Li, Jinkun Jiang, Yuezun Li\*, and Junyu Dong  
> School of Computer Science and Technology, Ocean University of China, Qingdao, China  
> \* Corresponding author
>
> **Abstract:**  
> Accurate phytoplankton segmentation is essential for ecological monitoring, yet it remains largely underexplored due to the subtle visual characteristics of phytoplankton and the scarcity of pixel-level annotations. To address these challenges, we propose PhySeg, a SAM-based segmentation framework equipped with a lightweight refinement module that progressively restores fine-grained details through multi-scale feature fusion. In addition, we construct a phytoplankton segmentation dataset by manually annotating instance-level masks for an existing dataset, providing a valuable resource for future research. Experimental results demonstrate that PhySeg improves segmentation accuracy, validating the effectiveness of the proposed module.
---
![PhySeg](fig/figure_overview.jpg)
---
![PhySegD](fig/figure_sample.jpg)
---

## Weights and dataset
You can download our model weights and dataset using the links below.
- [Google Drive](https://drive.google.com/drive/folders/1d2GD9iq-gfpvJN87MiyIyzhT18dSqpii?usp=sharing)
- [Baidu Netdisk](https://pan.baidu.com/s/1JG6GgShm_nqAKz8wGFUynw?pwd=1234) · Extraction code: `1234`

**For weights.** Please extract the checkpoint archives into `weights/` at the repository root. The `paper/` folders contain the original checkpoints used in Table 2. The `seed_0/` through `seed_4/` folders contain checkpoints from the five retraining runs.
| Directory | Contents |
| --- | --- |
| `weights/stage1/` | SAM2+LoRA adapters |
| `weights/stage2/` | PhySeg refiner checkpoints with their corresponding LoRA adapters |
| `weights/stagehq/` | Fine-tuned HQ-SAM2 checkpoints |
| `weights/stageBPR/` | Fine-tuned BPR checkpoints (`iter_160000.pth`) |
| `weights/stage2_abR/` | PhySeg ablation checkpoints with a mask update only at the final stage |
| `weights/_yolo26/` | YOLO26s detector weights for generating box prompts |

To evaluate the original PhySeg model, use `weights/stage2/paper/best.pt`. For a retrained model, use the corresponding seed folder, e.g., `weights/stage2/seed_0/best.pt`. Both use the pretrained SAM2.1 Large backbone (`sam2.1_hiera_large.pt`), whose path is set by `SAM2_CHECKPOINT` in `train/__init__.py`.

**For dataset.** PhySegD extends PMID2019 with **11,990 manually annotated instance masks across 9,824 images**, covering **15 genus-level categories**.
| Split | Images | Instances |
|---|---:|---:|
| Training | 6,880 | 8,378 |
| Validation | 1,968 | 2,395 |
| Test | 976 | 1,217 |
| **Total** | **9,824** | **11,990** |

Organize the COCO-format dataset as follows:

```text
data/PhySegD/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json
└── images/
    ├── train/
    ├── val/
    └── test/
```

## Framework: PhySeg
### 1) Installation

```bash
conda create -n physeg python=3.12.13 -y
conda activate physeg
python -m pip install -r requirements.txt
```

### 2) Two-stage training

Run both commands from the repository root. Before training, set `DATA_ROOT` to your PhySegD directory and `SAM2_CHECKPOINT` to the path of `sam2.1_hiera_large.pt` in `train/__init__.py`.

#### Stage 1. LoRA adaptation

```bash
python -m train.stage1.train
```

#### Stage 2. Progressive refinement

```bash
python -m train.stage2.train
```

### 3) Evaluation

The `eval/` directory contains scripts for evaluating SAM2+LoRA, PhySeg, and the comparison methods on PhySegD. Five-seed test results and code are reported in [eval/README.md](eval/README.md).

## Citation
```bibtex
@article{li2026physeg,
  title={Progressively Refining {SAM} for Accurate Phytoplankton Segmentation},
  author={Li, Jialin and Jiang, Jinkun and Li, Yuezun and Dong, Junyu},
  journal={arXiv preprint arXiv:2610.36722},
  year={2026},
  url={https://arxiv.org/abs/2610.36722}
}
```
