"""A small unconditional DDPM with the noise parameterization."""
from pathlib import Path
import torch, json
from torch import nn
import numpy as np, math
from copy import deepcopy
root=Path(__file__).parent
torch.set_num_threads(3)
torch.manual_seed(174)
torch.set_float32_matmul_precision("high")
device='cuda' if torch.cuda.is_available() else 'cpu'
print(device,flush=True)
images=torch.from_numpy(np.fromfile(root/'dd21-train.bin','uint8').reshape(-1,576)).float().to(device)/127.5-1
T=1000
b=torch.cat((torch.zeros(1,dtype=torch.float64),torch.linspace(.0001,.02,T,dtype=torch.float64)))
a=1-b
ab=a.cumprod(0)
prev=ab[:-1]
var=torch.cat((torch.zeros(1,dtype=torch.float64),b[1:]*(1-prev)/(1-ab[1:])))
sigma=var.sqrt()
A=ab.sqrt()
B=(1-ab).sqrt()
w0=torch.cat((torch.zeros(1,dtype=torch.float64),b[1:]*prev.sqrt()/(1-ab[1:])))
wt=torch.cat((torch.zeros(1,dtype=torch.float64),a[1:].sqrt()*(1-prev)/(1-ab[1:])))
clock=torch.arange(0,1001)[:,None].float()/1000
harmonics=clock*torch.pi*torch.arange(1,16)
timecode=torch.cat((A.float()[:,None], B.float()[:,None],torch.sin(harmonics),torch.cos(harmonics)),1).to(device)
At=A.float().to(device);Bt=B.float().to(device)
class Block(nn.Module):
 def __init__(self,width):
  super().__init__()
  self.f=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
  self.cond=nn.Linear(32,width)
 def forward(self,v,time):
  return v+self.f(torch.nn.functional.silu(v+self.cond(time)[:,:,None,None]))
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  self.front=nn.Conv2d(1,32,3,padding=1)
  self.mid=nn.ModuleList([Block(32) for _ in range(6)])
  self.down=nn.ModuleList([nn.Conv2d(32,32,4,2,1) for _ in range(2)])
  self.up=nn.ModuleList([nn.ConvTranspose2d(32,32,4,2,1) for _ in range(2)])
  self.cat=nn.ModuleList([nn.Conv2d(64,32,1) for _ in range(2)])
  self.back=nn.Sequential(nn.SiLU(),nn.Conv2d(32,1,3,padding=1))
 def forward(self,x,t):
  z=timecode[t]
  y=self.front(x.reshape(-1,1,24,24))
  y1=self.mid[0](y,z)
  y2=self.mid[1](self.down[0](y1),z)
  y=self.mid[3](self.mid[2](self.down[1](y2),z),z)
  y=self.mid[4](self.cat[0](torch.cat([self.up[0](y),y2],1)),z)
  y=self.mid[5](self.cat[1](torch.cat([self.up[1](y),y1],1)),z)
  return self.back(y).flatten(1)
model=Model().to(device,memory_format=torch.channels_last)
ema=deepcopy(model).requires_grad_(False)
ck=root/'dd22u-noise.pt'
model.load_state_dict(torch.load(ck,weights_only=True,map_location=device))
model.eval()
i=225
X0=torch.tensor(np.fromfile(root/'dd21-forward.bin','uint8',count=576,offset=576*2)).reshape(1,576).double()/127.5-1
eps=torch.randn((1,576),generator=torch.Generator().manual_seed(71),dtype=torch.float64)
xt=A[i]*X0+B[i]*eps
with torch.no_grad():
 pred=model(xt.float().to(device),torch.tensor([i],device=device)).double().cpu()
sigma=B[i]
print('t',i,'signal',A[i].item(),'sigma',B[i].item())
s_target=-(xt-A[i]*X0)/sigma**2
s_theta=-pred/sigma
assert torch.allclose(s_target,-eps/sigma)
assert torch.allclose(((eps-pred)**2).sum(),sigma**2*((s_target-s_theta)**2).sum())
print('per pixel mse',((eps-pred)**2).mean().item(),'weighted score error',sigma**2*((s_target-s_theta)**2).mean().item())
def quant(x,m=1):return (127.5*(x[0]/m+1)).round().clamp(0,255).byte().tolist()
(root/'dd28-digit.json').write_text(json.dumps(dict(clean=quant(X0),noisy=quant(xt),real=quant(eps,2.5),pred=quant(pred,2.5))))
np.savez(root/'dd28-check.npz',xt=xt,eps=eps,est=pred,x0=X0,sigma=B[i],a=A[i])
