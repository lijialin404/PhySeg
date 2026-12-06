# HQ decoder operations adapted from HQ-SAM 2.
# Copyright (c) Meta Platforms, Inc. and affiliates. See model/sam2/LICENSE.

from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn

from model.lora import build_model, load_lora_state
from model.sam2.modeling.sam2_utils import LayerNorm2d, MLP
from model.sam2.postprocess import upsample_mask_logits


DEFAULT_SEED = 4


def build_hq_decoder(sam_decoder, state, device):
    decoder = deepcopy(sam_decoder)
    dim = decoder.transformer_dim
    decoder.hf_token = nn.Embedding(1, dim)
    decoder.hf_mlp = MLP(dim, dim, dim // 8, 3)
    decoder.embedding_maskfeature = nn.Sequential(
        nn.Conv2d(dim // 8, dim // 4, 3, padding=1),
        LayerNorm2d(dim // 4),
        nn.GELU(),
        nn.Conv2d(dim // 4, dim // 8, 3, padding=1),
    )
    decoder.load_state_dict(state)
    return decoder.to(device).eval()


def hq_logits(decoder, embedding, high_resolution, image_pe, sparse, dense):
    batch_size, channels, height, width = embedding.shape
    tokens = torch.cat((decoder.obj_score_token.weight, decoder.iou_token.weight,
                        decoder.mask_tokens.weight, decoder.hf_token.weight), dim=0)
    tokens = torch.cat((tokens.unsqueeze(0).expand(batch_size, -1, -1), sparse), dim=1)
    positions = image_pe.expand(batch_size, -1, -1, -1)
    hidden, source = decoder.transformer(embedding + dense, positions, tokens)
    source = source.transpose(1, 2).reshape(batch_size, channels, height, width)
    up1, norm, act1, up2, act2 = decoder.output_upscaling
    feature4, feature8 = high_resolution
    upscaled = act1(norm(up1(source) + feature8))
    upscaled = act2(up2(upscaled) + feature4)

    first_mask = 2  # The object-score and IoU tokens precede the SAM mask tokens.
    sam_weights = torch.stack([
        mlp(hidden[:, first_mask + i]) for i, mlp in enumerate(decoder.output_hypernetworks_mlps)
    ], dim=1)
    hq_weights = decoder.hf_mlp(hidden[:, first_mask + decoder.num_mask_tokens]).unsqueeze(1)
    sam_masks = sam_weights @ upscaled.flatten(2)
    hq_mask = hq_weights @ decoder.embedding_maskfeature(upscaled).flatten(2)
    return (sam_masks[:, :1] + hq_mask).reshape(batch_size, 1, *upscaled.shape[-2:])


def hq_predictor(cfg, lora, head, device):
    lora_cfg = SimpleNamespace(**lora["config"])
    lora_cfg.checkpoint, lora_cfg.image_size = cfg.checkpoint, cfg.image_size
    sam = build_model(lora_cfg, device).eval()
    load_lora_state(sam, lora["lora_state"])
    decoder = build_hq_decoder(sam.sam_mask_decoder, head["hq_state"], device)

    def predict(batch):
        image = batch["image"].to(device)
        embedding, high_resolution = sam.encode_image(image)
        prompt_encoder = sam.sam_prompt_encoder
        sparse, dense = prompt_encoder(batch["box"].to(device))
        logits = hq_logits(decoder, embedding, high_resolution, prompt_encoder.get_dense_pe(), sparse, dense)
        return upsample_mask_logits(logits, image.shape[-2:])

    return predict


if __name__ == "__main__":
    from eval.common import parse_args, run_test
    run_test("HQ-SAM2", "stagehq", hq_predictor, parse_args(__doc__, default_seed=DEFAULT_SEED))

# HQ-SAM2 seed=0  mIoU=91.63%  Dice=95.54%  BF1=67.72%  BF2=83.70%  BF4=95.15%
# HQ-SAM2 seed=1  mIoU=91.77%  Dice=95.62%  BF1=68.03%  BF2=83.87%  BF4=95.23%
# HQ-SAM2 seed=2  mIoU=91.40%  Dice=95.37%  BF1=67.04%  BF2=83.25%  BF4=94.98%
# HQ-SAM2 seed=3  mIoU=91.76%  Dice=95.61%  BF1=68.14%  BF2=84.06%  BF4=95.27%
# HQ-SAM2 seed=4  mIoU=91.63%  Dice=95.54%  BF1=67.43%  BF2=83.14%  BF4=94.77%
