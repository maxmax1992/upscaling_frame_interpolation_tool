"""Original RIFE backward warp, without a shape-keyed cache during ONNX tracing."""
import torch
import torch.nn.functional as F


def warp(image, flow):
    h, w = image.shape[2:]
    x = torch.linspace(-1, 1, w, device=image.device, dtype=image.dtype)
    y = torch.linspace(-1, 1, h, device=image.device, dtype=image.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), 0).unsqueeze(0)
    norm = torch.cat((flow[:, :1] * (2 / (w - 1)), flow[:, 1:2] * (2 / (h - 1))), 1)
    return F.grid_sample(image, (grid + norm).permute(0, 2, 3, 1),
                         mode="bilinear", padding_mode="border", align_corners=True)
