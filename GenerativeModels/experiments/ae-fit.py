"""Unconditional, deterministic autoencoder. Labels select the teaching subset,
but are not passed to the autoencoder or to the training loss."""
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import json,sys
from sklearn.datasets import load_digits
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
root=Path(__file__).resolve().parent/'ae-data'
root.mkdir(exist_ok=True)
torch.set_num_threads(2)
xx,yy=load_digits(return_X_y=True)
configs=[('017',32,370),('013',8,345),('016',5,385),('017',6,495),('019',8,430),('037',17,325),('017',73,355),('014',66,445)]
def do(c):
    chars,seed,n=configs[c]
    dgt=[int(i) for i in chars]
    torch.manual_seed(seed)
    rows=np.where(np.isin(yy,dgt))[0]
    y=yy[rows]
    X=torch.tensor(xx[rows]/16,dtype=torch.float32)
    enc=nn.Sequential(nn.Linear(64,40),nn.Tanh(),nn.Linear(40,16),nn.Tanh(),nn.Linear(16,2))
    dec=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,40),nn.Tanh(),nn.Linear(40,64),nn.Sigmoid())
    net=nn.Sequential(enc,dec)
    opt=torch.optim.Adam(net.parameters(),lr=.009)
    for i in range(n):
        opt.zero_grad()
        loss=(net(X)-X).square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z=enc(X).numpy()
        r=net(X).numpy()
        data=X.numpy()
        err=np.mean((data-r)**2,1)
        centers=np.vstack([np.median(z[y==d],axis=0) for d in dgt])
        hull=ConvexHull(centers)
        # Select a point INSIDE the triangle spanned by the three group centres,
        # maximizing its distance to any observed encoding, using a dense grid.
        w=np.array([(a/100,b/100,(100-a-b)/100) for a in range(10,81) for b in range(10,91-a)])
        G=w@centers
        gap=cdist(G,z).min(1)
        h=G[np.argmax(gap)]
        decoded=dec(torch.Tensor(h)).numpy()
        near=np.argsort(np.linalg.norm(z-h,axis=1))[:3]
        ids=[int(np.where(y==d)[0][np.argmin(err[y==d])]) for d in dgt]
        xy=lambda x:np.round(x.astype(float),6).tolist()
        res=dict(id=c,seed=seed,steps=n,digits=dgt,sampleIds=rows.tolist(),classes=y.tolist(),z=xy(z),input=xy(data),recon=xy(r),centers=xy(centers),gap=xy(h),decoded=xy(decoded),errors=xy(err),chosen=ids,allMSE=float(err.mean()),nearest=float(max(gap)),gapWeights=xy(w[np.argmax(gap)]))
        dest=root/f'probe{c}'
        dest.with_suffix('.json').write_text(json.dumps(res))
        torch.save(net.state_dict(),dest.with_suffix('.pt'))
        print(c,dgt,len(y),'MSE',round(err.mean(),4),'empty area',round(max(gap),2),'relative gap', round(max(gap)/np.ptp(z,axis=0).max(),2),'new code',np.round(h,2),'mean brightness',round(decoded.mean(),2),'number of corner predictions',np.sum(decoded>.6),flush=True)
for c in (list(map(int,sys.argv[1:])) or range(len(configs))):do(c)

