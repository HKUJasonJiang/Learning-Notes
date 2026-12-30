from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent
v=0.91; amp=.54; k=2*np.pi/4.60; phi=-1.64
scale=58;w=450;h=251
n=60
g=np.array([.04,.28])
T=6; fps=25; nsteps=6; dt=1/(nsteps*fps)
def f(X):
 return np.stack([v*np.ones_like(X[...,0]),v*amp*k*np.cos(k*X[...,0]+phi)],axis=-1)
def scene(seed):
 rng=np.random.default_rng(seed)
 base=np.array([.92,amp*np.sin(.92*k+phi)])
 # Stratify starting positions over a small patch near the inlet.
 r=np.sqrt(np.linspace(0,1,n)); theta=2*np.pi*np.arange(n)*.61803398875
 init=base+np.stack([r*.56*np.cos(theta),r*.36*np.sin(theta)],axis=-1)
 dw=rng.normal(size=(T*fps*nsteps,n,2))*np.sqrt(dt)
 paths=np.zeros((len(dw)+1,len(g),n,2))
 paths[0]=init
 for j,d in enumerate(dw):
  paths[j+1]=paths[j]+f(paths[j])*dt+g[:,None,None]*d
 Y=paths[::nsteps]*np.array([scale,-scale])+np.array([0,h/2])
 return Y,paths,dw
def stats(P):
 spread=np.sqrt(P.var(2).sum(-1))
 clipped=((P<4)|(P>[w-4,h-4])).any(axis=3)
 return spread,clipped
if __name__=='__main__':
 for seed in range(31,71):
  vframes,paths,dw=scene(seed)
  s,c=stats(vframes)
  if c[-1].sum()==0 and c.sum()<5 and np.all(vframes[:,1,0,1]>44) and np.all(vframes[:,1,0,1]<224):
   print(seed,'clip',c.sum(),'spread',s[-1].round(1),vframes[-1,:,0].round(1).flatten(),'median',np.median(vframes[-1,1],axis=0).round(1))
def produce(seed):
 grid,paths,dw=scene(seed)
 spread,clip=stats(grid)
 print(seed,'peak clipped:',clip.sum((-1,-2)).max(),'initial & final RMS radius in plot pixels',spread[[0,-1]])
 stoch=paths[1:]-paths[:-1]-f(paths[:-1])*dt
 assert np.array_equal(paths[0,0],paths[0,1])
 assert np.allclose(stoch[:,1],(g[1]/g[0])*stoch[:,0])
 assert np.allclose(stoch[:,0]/g[0],dw)
 np.savez_compressed(root/'sde31-sim.npz',paths=paths,dw=dw,dt=dt)
 obj=dict(v=v,amp=amp,k=k,phi=phi,scale=scale,w=w,h=h,n=n,g=g.tolist(),T=T,fps=fps,seed=seed,frames=grid.round(3).tolist())
 (root/'sde31-flow.json').write_text(json.dumps(obj,separators=(',',':')))

