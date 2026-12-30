from pathlib import Path
from copy import deepcopy
import numpy as np, math, torch,time,json
from torch import nn
from torch.nn import functional as F
root=Path(__file__).resolve().parent
torch.manual_seed(37841)
torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
if device=='cuda':torch.set_float32_matmul_precision('high')
print(device,flush=True)
# Local coordinates, with a fixed translation from (-4.1,0) to (+4.1,0)
# restored after integration. A straight line in local coordinates is
# a straight line in global coordinates.
def two_distributions(n):
    eps=torch.randn((n,4), device=device)
    u=torch.rand((n,2), device=device)
    phi=(2*u[:,0]-1)*1.38
    source=torch.stack((.55-1.32*torch.cos(phi),1.48*torch.sin(phi)),1) + .205*eps[:,:2]
    label=(u[:,1]>.5).float()
    a=-.36+.96*label
    C,S=a.cos(),a.sin()
    x=.51*eps[:,2];y=.32*eps[:,3]
    target=torch.stack((C*x-S*y+2.03*(label-.5),S*x+C*y+1.56*(.5-label)),1)
    return source,target
def net():
    return nn.Sequential(nn.Linear(3,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),
                         nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2)).to(device)
model=net()
average=deepcopy(model).requires_grad_(False).eval()
opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1.e-6,fused=(device=='cuda'))
steps=12500 if device=='cuda' else 6000
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=0.000075)
t0=time.time()
def input_fn(x,t):return torch.cat([x,2*t-1],dim=1)
for i in range(steps):
    n=2048 if device=='cuda' else 1024
    a,b=two_distributions(n)
    t=torch.rand((n,1),device=device)
    target_velocity=b-a
    z=a+t*target_velocity
    loss=F.mse_loss(model(input_fn(z,t)),target_velocity)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    schedule.step()
    with torch.no_grad():torch._foreach_lerp_(list(average.parameters()),list(model.parameters()),.012)
    if (i+1)%2500==0:print(i+1,round(loss.item(),4),round(time.time()-t0,2),flush=True)
torch.save(average.state_dict(),root/'fm38-trained.pt')
@torch.no_grad()
def solve(y,m=140):
    dt=1/m
    def vel(y,t):return average(input_fn(y,torch.full_like(y[:,:1],t)))
    record=[y]
    for i in range(m):
        t=i*dt
        k1=vel(y,t)
        k2=vel(y+.5*dt*k1,t+.5*dt)
        k3=vel(y+.5*dt*k2,t+.5*dt)
        k4=vel(y+dt*k3,t+dt)
        y=y+dt/6*(k1+2*k2+2*k3+k4)
        record.append(y)
    return torch.stack(record).cpu().numpy()
torch.manual_seed(38001)
if device=='cuda':torch.set_float32_matmul_precision('highest')
a,b=two_distributions(12288)
paths=solve(a)
target=b.cpu().numpy()
def stats(p):
    return dict(mean=p.mean(0).round(4).tolist(),cov=np.cov(p.T).round(4).tolist(),
       left=float((p[:,0]<0).mean()),modes=[p[m].mean(0).round(3).tolist() for m in [p[:,0]<0,p[:,0]>=0]])
metrics={'training_steps':steps,'ODE_steps':len(paths)-1,'n':len(target),'initial':stats(paths[0]),'target':stats(target),'sample':stats(paths[-1])}
q=np.linspace(0,math.pi,48,endpoint=False); proj=np.stack([np.cos(q),np.sin(q)])
w1=np.abs(np.sort(paths[-1]@proj,axis=0)-np.sort(target@proj,axis=0)).mean()
metrics['projected_w1']=float(w1)
print(metrics)
(root/'fm38-stats.json').write_text(json.dumps(metrics,indent=1))
np.savez(root/'fm38-paths.npz',paths=paths,target=target)
np.set_printoptions(precision=2)
for i in [0,1,2,3,4,5]:
 x=paths[:,i,:];print(i,x[::35].round(2))
print('limits',paths[:,:420,:].min(axis=(0,1)),paths[:,:420,:].max(axis=(0,1)))
