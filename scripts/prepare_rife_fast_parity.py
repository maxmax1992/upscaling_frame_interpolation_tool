"""Independent FP32 final-warp oracles for the mixed-precision Fast model."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from export_rife_fast import load_fast_model
from rife.warp import warp

root = Path(__file__).resolve().parents[1]
data = root / 'data/webgpu-tests'
torch.set_num_threads(4)
model = load_fast_model()
cases = json.loads((data / 'parity-cases.json').read_text())
with torch.inference_mode():
    for c in cases:
        h,w=c['height'],c['width']; images=[]; small=[]
        for i in [c['index'],c['index']+1]:
            rgba=np.frombuffer((data/f'input-{i}.rgba').read_bytes(),np.uint8).reshape(h,w,4)
            x=torch.from_numpy(rgba[:,:,:3].copy()).permute(2,0,1)[None].float()/255
            images.append(x)
            x=F.pad(x,(0,(-w)%4,0,(-h)%4))
            x=F.interpolate(x,scale_factor=.25,mode='bilinear',align_corners=False)
            small.append(F.pad(x,(0,(-x.shape[3])%64,0,(-x.shape[2])%64)))
        fields=model(*small,torch.tensor([[[[c['timestep']]]]]))
        fields=F.interpolate(fields,scale_factor=4.,mode='bilinear',align_corners=False)[:,:,:h,:w]
        mask=torch.sigmoid(fields[:,4:5]); flow=fields[:,:4]*4
        out=warp(images[0],flow[:,:2])*mask+warp(images[1],flow[:,2:])*(1-mask)
        rgb=np.rint(np.clip(out[0].permute(1,2,0).numpy(),0,1)*255).astype(np.uint8)
        rgba=np.concatenate((rgb,np.full((h,w,1),255,np.uint8)),2)
        name='fast-'+c['oracle'];(data/name).write_bytes(rgba.tobytes());print(name,flush=True)
