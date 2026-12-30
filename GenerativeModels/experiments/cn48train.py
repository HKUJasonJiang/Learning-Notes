"""Two-stage flow matching, synthetic 32x32 hand-drawn sevens.
Frozen U-Net plus a trainable copy of the encoder, with spatial injection and zero convolutions."""
from pathlib import Path
import math,time,copy,json,sys
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
root=Path(__file__).parent
dev="cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(3)
torch.manual_seed(48029)
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32=True
W=32
Y,X=torch.meshgrid(*(torch.arange(W,device=dev)+.5,)*2,indexing='ij')
# Independent total width, stroke placement and slant. The guide never includes the width.
def seven(n,mode=None):
    r=torch.rand((12,n,1,1),device=dev)*2-1
    if mode is not None:
        r.zero_()
        r[0,:,0,0]=torch.as_tensor(mode,device=dev)
    a=r[0]
    x1,y1=5.2+1.5*a+1.4*r[1],5.5+1.65*a+1.35*r[2]
    x2,y2=23+2.25*a+1.6*r[3],4.3-.7*a+1.2*r[4]
    x3,y3=13.7-5.25*a+2.5*r[5],27.3+.96*r[6]
    width=1.69+.66*r[7]
    def seg(x,y,a,b):
        u,v=a-x,b-y
        t=(((X-x)*u+(Y-y)*v)/(u*u+v*v)).clamp(0,1)
        return (((X-(x+t*u))**2+(Y-(y+t*v))**2)).sqrt()
    def curved(x,y,u,v,offx,offy):
        mx,my=.5*(x+u)+offx,.5*(y+v)+offy
        return torch.minimum(seg(x,y,mx,my),seg(mx,my,u,v))
    d1=curved(x1,y1,x2,y2,0,.58*r[8])
    d2=curved(x2,y2,x3,y3,-.65+.87*r[9],0)
    d=torch.minimum(d1,d2)
    guide=(-.5*(d/.7)**2).exp()
    clean=torch.sigmoid((width-d)/.21)
    return (2*clean[:,None]-1),guide[:,None]
def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.SiLU(),nn.Conv2d(o,o,3,padding=1),nn.SiLU())
class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Conv2d(2,16,3,padding=1)
        self.high=block(16,16)
        self.mid=block(16,32)
        self.low=block(32,48)
    def forward(self,xt,h=0):
        a=self.high(self.proj(xt)+h)
        b=self.mid(F.avg_pool2d(a,2))
        d=self.low(F.avg_pool2d(b,2))
        return a,b,d
class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=Enc()
        self.b=block(80,32)
        self.a=block(48,16)
        self.out=nn.Conv2d(16,1,3,padding=1)
    def forward(self,xt,control=None,scale=1.):
        a,b,d=self.enc(xt)
        if control is not None:
            a,b,d=[p+scale*q for p,q in zip((a,b,d),control)]
        y=self.b(torch.cat((b,F.interpolate(d,scale_factor=2)),1))
        y=self.a(torch.cat((a,F.interpolate(y,scale_factor=2)),1))
        return self.out(y)
def zero(i,o):
    p=nn.Conv2d(i,o,1)
    nn.init.zeros_(p.weight); nn.init.zeros_(p.bias)
    return p
class Controller(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.enc=copy.deepcopy(base.enc).requires_grad_(True)
        self.g=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.SiLU(),zero(16,16))
        self.proj=nn.ModuleList([zero(i,i) for i in [16,32,48]])
    def forward(self,xt,c):
        return [p(y) for p,y in zip(self.proj,self.enc(xt,self.g(c)))]
def prep(m):
    return m.to(device=dev,memory_format=torch.channels_last)
def state(x,t):
    return torch.cat((x,torch.ones_like(x)*(t*2-1)),1).contiguous(memory_format=torch.channels_last)
def train(model,control,steps):
    tr=control if control is not None else model
    name='cn48-' + ('control' if control is not None else 'base') + '.pt'
    if (root/name).exists():
        tr.load_state_dict(torch.load(root/name,map_location=dev,weights_only=True))
        return
    opt=torch.optim.AdamW(tr.parameters(),lr=.0016,weight_decay=1.e-5,fused=dev=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000085)
    start=time.monotonic()
    avg=copy.deepcopy(tr).requires_grad_(False)
    B=96
    for i in range(steps):
        x1,c=seven(B)
        x0=torch.randn_like(x1)
        t=torch.rand((B,1,1,1),device=dev)
        xt=state(torch.lerp(x0,x1,t),t)
        h=control(xt,c) if control is not None else None
        out=model(xt,h)
        loss=F.mse_loss(out,x1-x0)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(tr.parameters(),1.0)
        opt.step();sched.step()
        with torch.no_grad():torch._foreach_lerp_(list(avg.parameters()),list(tr.parameters()),.022)
        if (i+1)%500==0 or i==0:print(name,i+1,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
    tr.load_state_dict(avg.state_dict());torch.save(tr.state_dict(),root/name)
@torch.no_grad()
def sample(model,controller,N=64):
    torch.manual_seed(48002)
    x=torch.randn(32,1,W,W,device=dev).repeat_interleave(3,0)
    _,c=seven(x.shape[0],[-.94,.94,0]*32)
    mask=torch.tensor([1.,1.,0.]*32,device=dev)[:,None,None,None]
    paths=[x.clone()];vs=[];cf=[]
    for k in range(N):
        xx=state(x,k/N)
        v=model(xx,controller(xx,c),mask)
        # Same location queries along the baseline path, just change the spatial guide.
        probes=state(x[2::3].repeat_interleave(3,0),k/N)
        cf.append(model(probes,controller(probes,c),mask))
        x=x+v/N
        paths.append(x);vs.append(v)
    def stack(lst):return torch.stack(lst)[:,:,0].reshape(len(lst),-1,3,W,W).cpu().numpy()
    data=dict(paths=stack(paths),v=stack(vs),cf=stack(cf),guide=c[:2,0].cpu().numpy())
    np.savez_compressed(root/'cn48-images.npz',**data)
    print('Image states',data['paths'].shape,flush=True)
if __name__=='__main__':
    print(dev,flush=True)
    net=prep(Base())
    train(net,None,4500);net.eval().requires_grad_(False)
    cn=prep(Controller(net))
    train(net,cn,3000);cn.eval().requires_grad_(False)
    torch.set_float32_matmul_precision("highest")
    sample(net,cn)

