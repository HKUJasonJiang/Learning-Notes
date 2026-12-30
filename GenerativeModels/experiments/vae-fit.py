"""Gaussian VAE on exactly the 539 ordered images of the previous AE example."""
from pathlib import Path
import json, numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
import math,sys
torch.set_num_threads(2)
base=Path(__file__).parent
dest=base/'vae-data'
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
def train(c):
    seed,tau,n=configs[c];torch.manual_seed(seed)
    net=network()
    opt=torch.optim.Adam(net.parameters(),lr=.008)
    for t in range(n):
        opt.zero_grad()
        mu,sd,kl=extract(net,x)
        z=mu+sd*torch.randn(2,len(x),2)
        y=net[1](z)
        # Exact Gaussian log likelihood up to its fixed additive constant.
        objective=((y-x).square().sum(-1)/(2*tau**2)+kl).mean()
        objective.backward();opt.step()
    with torch.no_grad():
        mu,sd,kl=extract(net,x)
        gm=mu.mean(0);cov=mu.T@mu/len(mu)-gm[:,None]*gm[None,:]+torch.diag(sd.square().mean(0))
        tg=torch.Generator().manual_seed(546)
        eps=torch.randn(len(x),2,generator=tg)
        z=mu+sd*eps
        y=net[1](z)
        idx=ae['chosen']
        pr=torch.randn(14,2,generator=torch.Generator().manual_seed(84))
        sample=net[1](pr)
        e=torch.randn(36,2,generator=torch.Generator().manual_seed(166))
        ee=mu[idx[0]]+sd[idx[0]]*e
        def j(a):return a.numpy().astype(float).tolist()
        weights=[dict(w=j(net[1][k].weight),b=j(net[1][k].bias)) for k in [0,2,4]]
        data={'seed':seed,'tau':tau,'steps':n,'mu':j(mu),'sd':j(sd),'kl':j(kl),'eps':j(eps),'z':j(z),'recon':j(y[idx]),'prior':j(pr),'generated':j(sample),'noise':j(e),'samples':j(ee),'images':j(net[1](ee)),'mean':j(gm),'cov':j(cov),'decoder':weights}
        torch.save(net.state_dict(),dest/f'v{c}.pt')
        (dest/f'v{c}.json').write_text(json.dumps(data,separators=(',',':')))
        print(c,'moments',np.round(j(gm),2),np.round(j(cov),2),'zero',np.round(j(mu[idx[0]]),2),np.round(j(sd[idx[0]]),2),'MSE',float((y-x).square().mean()),'KL',float(kl.mean()),'range',float(z.abs().max()),flush=True)
if __name__=='__main__':
    for c in (list(map(int,sys.argv[1:])) or range(len(configs))):train(c)

