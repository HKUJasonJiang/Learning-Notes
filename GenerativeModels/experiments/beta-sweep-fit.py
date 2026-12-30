"""Gaussian VAE on exactly the 539 ordered images of the previous AE example."""
from pathlib import Path
import json, numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
import math,sys
torch.set_num_threads(2)
base=Path(__file__).parent
dest=base/'beta-data'
dest.mkdir(exist_ok=True)
ae=json.loads((base/'ae-data/probe17.json').read_text())
X,Y=load_digits(return_X_y=True)
rows=ae['sampleIds']
x=torch.tensor(X[rows]/16,dtype=torch.float32)
assert x.shape==(539,64) and np.allclose(x.numpy(),ae['input']) and np.array_equal(Y[rows],ae['classes'])
configs=[(27,.22,780),(31,.26,750),(49,.20,770),(12,.245,720)]
def network():
    return nn.Sequential(nn.Sequential(nn.Linear(64,40),nn.Tanh(),nn.Linear(40,16),nn.Tanh(),nn.Linear(16,4)),
                         nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,40),nn.Tanh(),nn.Linear(40,64),nn.Sigmoid()))
def extract(net,x):
    a,v=net[0](x).chunk(2,dim=1)
    return a, torch.exp(v/2), .5*(a.square()+v.exp()-v-1).sum(-1)
def test(beta,s=12):
    seed,tau,n=configs[3]
    seed=s
    torch.manual_seed(seed)
    net=network()
    if beta==1 and s==12:
        net.load_state_dict(torch.load(base/'vae-data/v3.pt',map_location='cpu',weights_only=True))
    else:
        opt=torch.optim.Adam(net.parameters(),lr=.008)
        for t in range(n):
            opt.zero_grad()
            mu,sd,kl=extract(net,x)
            z=mu+sd*torch.randn(2,len(x),2)
            y=net[1](z)
            objective=((y-x).square().sum(-1)/(2*tau**2)+beta*kl).mean()
            objective.backward();opt.step()
    net.eval()
    with torch.no_grad():
        mu,sd,kl=extract(net,x)
        eps=torch.randn(128,len(x),2,generator=torch.Generator().manual_seed(335))
        z=mu+sd*eps
        pred=net[1](z)
        err=(pred-x).square().mean(-1).mean(0)
        pred0=net[1](mu)
        e0=(pred0-x).square().mean(-1)
        dql=(.5*(mu**2+sd**2-2*sd.log()-1)).mean(0)
        z1=torch.cartesian_prod(torch.arange(-1.5,1.6,.5),torch.arange(-1.5,1.6,.5))
        grid=net[1](z1)
        def j(t):return t.numpy().tolist()
        demo=ae['chosen']
        data=dict(beta=beta,seed=seed,tau=tau,n=n,mean_kl=float(kl.mean()),kl_dims=j(dql),mse=float(err.mean()),mse0=float(e0.mean()),recon=j(pred0),grid=j(grid),mu=j(mu),sd=j(sd),mse_x=j(err),kl=j(kl))
        print('beta',beta,'KL',data['mean_kl'],'dim KL',np.round(j(dql),4),'MSE sampled',data['mse'],'MSE of mean recon',data['mse0'],'7 mu,sd',mu[demo[2]].numpy().round(3),sd[demo[2]].numpy().round(3),flush=True)
        (dest/f'b{beta}-{s}.json').write_text(json.dumps(data,separators=(',',':')))
        if beta==1 and s==12:
            orig=json.loads((base/'vae-data/v3.json').read_text())
            assert np.allclose(orig['mu'],j(mu),atol=1e-5)
        torch.save(net.state_dict(),dest/f'b{beta}-{s}.pt')
if __name__=='__main__':
    for seed in [12,31,49]:
        for b in [.01,.05,.1,.25,.5,2,8,32]:
            if not (dest/f'b{b}-{seed}.pt').exists():
                test(b,seed)

