import collections.abc
import sys
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import ModuleType

import torch

from . import config
from .proposals import proposals


@lru_cache(maxsize=1)
def bpr_runtime():
    vendor = Path(__file__).resolve().parent / "vendor"
    old_path = sys.path.copy()
    try:
        sys.path.insert(0, str(vendor))
        # Compatibility for the original MMCV 1.1.6 runtime.
        flow = ModuleType("mmcv._flow_warp_ext")
        flow.flow_warp_c = None
        sys.modules.setdefault(flow.__name__, flow)
        six = ModuleType("torch._six")
        six.container_abcs = collections.abc
        six.string_classes, six.int_classes = (str, bytes), (int,)
        sys.modules.setdefault(six.__name__, six)

        import mmcv
        from mmcv.utils.parrots_wrapper import SyncBatchNorm

        SyncBatchNorm._specify_ddp_gpu_num = lambda self, gpu_size: None
        import_module("mmseg.models.backbones.hrnet_refine")
        import_module("mmseg.models.decode_heads.fcn_head")
        import_module("mmseg.models.segmentors.encoder_decoder_refine")
        from mmseg.models.builder import build_segmentor
    finally:
        sys.path[:] = old_path
    return mmcv, build_segmentor


def build_bpr(checkpoint, device):
    mmcv, build_segmentor = bpr_runtime()
    model = build_segmentor(
        mmcv.ConfigDict(dict(config.model, pretrained=None)),
        train_cfg=None, test_cfg=mmcv.ConfigDict(config.test_cfg),
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved.get("state_dict", saved)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    model.output_float = True
    return model.to(device).eval(), mmcv, proposals
