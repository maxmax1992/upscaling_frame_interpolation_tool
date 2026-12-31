"""Export the explicit speed/quality tradeoff used by the browser's Fast mode.

RIFE 4.26 estimates motion at 1/4 width and height. The final image is warped
at source resolution in FP32. Model convolutions use FP16; every grid and
sampling operation uses FP32 to retain subpixel coordinate precision.
Run with data/webgpu-export/bin/python scripts/export_rife_fast.py.
"""
import hashlib
import json

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
import torch.nn.functional as F

from export_rife_webgpu import ROOT, URL, ARCHIVE_SHA, load_model
import rife.ifnet as ifnet
from rife.warp import warp


class FastInference(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = load_model().half()

    def forward(self, img0, img1, timestep):
        flows, mask, _ = self.net.net(torch.cat((img0.half(), img1.half()), 1),
                                      timestep.half(), scale_list=[16, 8, 4, 2, 1])
        # A fused WebGPU shader upsamples these five channels, applies sigmoid,
        # and warps/blends the original full-resolution endpoint textures.
        return torch.cat((flows[-1].float(), mask.float()), 1)


def pad_first_convolution(model):
    # ORT 1.30 NHWC mishandles the 15-channel stride-2 Conv on the tested
    # Apple GPU. Appending one zero channel and zero weights preserves the
    # mathematical result and passes the full-resolution FP32 pixel oracle.
    node = next(n for n in model.graph.node if n.op_type == 'Conv'
                and 'block0/conv0/conv0.0/conv0.0.0' in n.name)
    weight = next(t for t in model.graph.initializer if t.name == node.input[1])
    array = numpy_helper.to_array(weight)
    assert array.shape[1] == 15
    weight.CopyFrom(numpy_helper.from_array(np.pad(array, ((0, 0), (0, 1), (0, 0), (0, 0))), weight.name))
    model.graph.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 1, 0, 0], np.int64), 'pad15to16'))
    old_input = node.input[0]
    node.input[0] += '_padded'
    position = list(model.graph.node).index(node)
    model.graph.node.insert(position, helper.make_node('Pad', [old_input, 'pad15to16'],
                            [node.input[0]], name='pad15to16', mode='constant'))


def load_fast_model():
    # Scope the monkey patch to callers that explicitly choose this model.
    ifnet.warp = lambda image, flow: warp(image.float(), flow.float()).to(image.dtype)
    return FastInference().eval()


def main():
    torch.set_num_threads(4)
    model = load_fast_model()
    args = (torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256), torch.tensor([[[[.2]]]]))
    path = ROOT / 'webgpu/models/rife-v4.26-fast.onnx'
    with torch.inference_mode():
        torch.onnx.export(model, args, str(path), opset_version=16, dynamo=False,
                          input_names=['img0', 'img1', 'timestep'], output_names=['output'],
                          dynamic_axes={n: {2: 'height', 3: 'width'} for n in ('img0', 'img1', 'output')})
    graph = onnx.load(path)
    pad_first_convolution(graph)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    manifest = dict(model='RIFE 4.26 Fast', source=URL, sourceSha256=ARCHIVE_SHA, opset=16,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                    dtype='mixed float16/float32', motionScale=.25, warpPrecision='float32',
                    padding='motion input to multiple of 64', scales=[16, 8, 4, 2, 1],
                    inputs=['img0', 'img1', 'timestep'], output='flowMask', outputChannels=5, layout='NHWC', zeroChannelPadding=True)
    path.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
