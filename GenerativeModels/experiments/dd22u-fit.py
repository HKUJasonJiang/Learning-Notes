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
xt=torch.tensor(np.fromfile(root/'dd22-test.bin','float64')).reshape(1,576)
x0=torch.tensor(np.fromfile(root/'dd21-forward.bin','uint8',count=576,offset=576)).reshape(1,576).double()/127.5-1
i=200
noise=(xt-A[i]*x0)/B[i]
target=wt[i]*xt+w0[i]*x0
snap=[]
@torch.no_grad()
def capture(k):
 y=ema(xt.float().to(device),torch.tensor([200],device=device)).double().cpu()
 mu=(xt-b[i]/B[i]*y)/a[i].sqrt()
 dist=((target-mu)/sigma[i]).norm().item()
 mse=(noise-y).square().mean().item()
 kl=dist**2/2
 w=(b[i]**2/(2*var[i]*a[i]*(1-ab[i]))).item()
 assert abs(kl-576*mse*w)<1e-9
 snap.append(dict(k=k,dist=dist,mse=mse,kl=kl,pred=y[0].numpy().round(5).tolist()))
 if k%500==0:print(k,kl,mse,flush=True)
if not ck.exists():
 steps=6400
 opt=torch.optim.AdamW(model.parameters(),lr=.0015)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00010)
 capture(0)
 for it in range(1,steps+1):
  x=images[torch.randint(len(images),(64,),device=device)]
  t=torch.randint(1,T+1,(len(x),),device=device)
  eps=torch.randn_like(x)
  noisy=At[t,None]*x+Bt[t,None]*eps
  guess=model(noisy,t)
  loss=(guess-eps).square().mean()
  opt.zero_grad(set_to_none=True)
  loss.backward()
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
  opt.step();sched.step()
  with torch.no_grad():
   torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),max(.009,3/(5+it)))
  if it<=80 or (it<=200 and it%5==0) or it%25==0:capture(it)
 print('final loss',loss.item(),flush=True)
 torch.save(ema.state_dict(),ck)
 (root/'dd22u-monitor.json').write_text(json.dumps(dict(snap=snap,noise=noise[0].numpy().round(5).tolist(),sigma=sigma[200].item())))
else:ema.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
ema.eval()
with torch.no_grad():
 n=36
 rng=torch.Generator(device='cpu').manual_seed(917)
 x=torch.randn(n,576,generator=rng,dtype=torch.float64)
 hist=torch.empty((1001,n,576),dtype=torch.float32)
 hist[T]=x
 err=0
 for i in range(T,0,-1):
  eps=ema(x.float().to(device),torch.full((n,),i,device=device,dtype=torch.long)).double().cpu()
  xhat=((x-B[i]*eps)/A[i]).clamp(-1,1)
  eps=(x-A[i]*xhat)/B[i]
  mu=(x-b[i]/B[i]*eps)/a[i].sqrt()
  err=max(err,(mu-(w0[i]*xhat+wt[i]*x)).abs().max().item())
  z=torch.randn((n,576),generator=rng,dtype=torch.float64) if i>1 else torch.zeros_like(x)
  x=mu+sigma[i]*z
  hist[i-1]=x
 print('max agreement error of two parameterizations',err,flush=True)
 assert err<1e-8 and torch.isfinite(hist).all()
 arr=((hist+1)*127.5).round().clamp(0,255).to(torch.uint8).numpy()
 arr.tofile(root/'dd22u-reverse.bin')
 np.save(root/'dd22u-floats.npy',hist.numpy())
 D=torch.cdist(x.float(),images.cpu()).reshape(n,3,-1).min(-1).values/24
 print('sample id, closest digit, RMSE',flush=True)
 for i,line in enumerate(D):
  print(i,[1,2,7][line.argmin()],round(float(line.min()),3))
 (root/'dd22u-quality.json').write_text(json.dumps(D.tolist()))





