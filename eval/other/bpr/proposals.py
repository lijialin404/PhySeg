import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms


def proposals(mask):
    tensor = torch.Tensor(mask)[None, None]
    boundary = F.conv2d(tensor, tensor.new_ones((1, 1, 3, 3)), padding=1)
    strength = (torch.minimum(torch.abs(boundary - 9), torch.abs(boundary)) / 4.5)[0, 0].numpy()
    ys, xs = np.where(strength)
    dets = np.stack([xs - 32, ys - 32, xs + 32, ys + 32, strength[ys, xs]]).T
    indices = nms(torch.from_numpy(np.ascontiguousarray(dets[:, :4], np.float32)),
                  torch.from_numpy(np.ascontiguousarray(dets[:, 4], np.float32)), 0.25).numpy()
    dets = dets[indices].copy()
    height, width = mask.shape
    for axis, edge in ((0, width), (1, height)):
        outside = dets[:, axis] < 0
        dets[outside, axis], dets[outside, axis + 2] = 0, 64
        outside = dets[:, axis + 2] >= edge
        dets[outside, axis], dets[outside, axis + 2] = edge - 1 - 64, edge - 1
    return dets
