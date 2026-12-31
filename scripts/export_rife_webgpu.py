"""Reproduce the browser model: torch==2.8.0 onnx==1.19.0 onnxruntime==1.23.2.

Download the original 4.26 checkpoint, strictly load all weights, export dynamic
spatial dimensions, and compare two shapes/four timesteps against PyTorch.
No training or model approximation. Inputs are zero-padded to multiples of 64.
"""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from rife.ifnet import IFNet

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/webgpu-model-source"
URL = "https://huggingface.co/hzwer/RIFE/resolve/01fdc7e97404120c243c3ea7b427046e5dc7643e/RIFEv4.26_0921.zip"
ARCHIVE_SHA = "1fa9b9cda3d9b8c3e301359e2595960902f97bf926c08598b0e9957a3f3f760e"


class Inference(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = IFNet()

    def forward(self, img0, img1, timestep):
        return self.net(torch.cat((img0, img1), 1), timestep,
                        scale_list=[16, 8, 4, 2, 1])[-1][-1]


def load_model():
    SOURCE.mkdir(parents=True, exist_ok=True)
    archive = SOURCE / "RIFEv4.26_0921.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        checkpoint = SOURCE / "flownet.pkl"
        checkpoint.write_bytes(z.read("RIFEv4.26_0921/flownet.pkl"))
    model = Inference().eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = {k.removeprefix("module."): v for k, v in weights.items()}
    # The published training checkpoint includes two explicitly unused modules.
    weights = {k: v for k, v in weights.items() if not k.startswith(("teacher.", "caltime."))}
    model.net.load_state_dict(weights, strict=True)
    return model


def main():
    torch.set_num_threads(4)
    torch.manual_seed(426)
    model = load_model()
    path = ROOT / "webgpu/models/rife-v4.26.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    args = (torch.rand(1, 3, 128, 192), torch.rand(1, 3, 128, 192), torch.tensor([[[[0.4]]]]))
    with torch.inference_mode():
        torch.onnx.export(model, args, str(path), opset_version=16, dynamo=False,
                          input_names=["img0", "img1", "timestep"], output_names=["output"],
                          dynamic_axes={n: {2: "height", 3: "width"} for n in ("img0", "img1", "output")})
    onnx.checker.check_model(onnx.load(path))
    config = ort.SessionOptions()
    config.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=config, providers=["CPUExecutionProvider"])
    checks = []
    with torch.inference_mode():
        for h, w in [(128, 192), (192, 256)]:
            a, b = torch.rand(1, 3, h, w), torch.rand(1, 3, h, w)
            for t in [.2, .4, .6, .8]:
                step = torch.tensor([[[[t]]]])
                expected = model(a, b, step).numpy()
                actual = session.run(None, dict(img0=a.numpy(), img1=b.numpy(), timestep=step.numpy()))[0]
                error = np.abs(actual - expected)
                checks.append(dict(height=h, width=w, timestep=t, mae=float(error.mean()), max=float(error.max())))
                print(checks[-1], flush=True)
                # Random noise stresses warp-coordinate rounding. Real-image
                # browser parity is checked separately before shipping.
                assert error.mean() < 2e-4 and error.max() < .02, checks[-1]
    manifest = dict(model="RIFE 4.26", source=URL, sourceSha256=ARCHIVE_SHA, opset=16,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                    dtype="float32", padding="zero, right/bottom to multiple of 64", scales=[16, 8, 4, 2, 1],
                    inputs=["img0", "img1", "timestep"], checks=checks)
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
