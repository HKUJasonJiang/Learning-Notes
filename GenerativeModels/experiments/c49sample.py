"""Paired ensemble on the same initial noises, 64 deterministic Euler steps."""
from cn48train import *
couple=16
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
net=prep(Base());net.load_state_dict(torch.load(root/'cn48-base.pt',map_location=dev,weights_only=True))
cn=prep(Controller(net));cn.load_state_dict(torch.load(root/'cn48-control.pt',map_location=dev,weights_only=True))
net.eval().requires_grad_(False);cn.eval().requires_grad_(False)
data=np.load(root/'cn48-images.npz')
x0=torch.tensor(data['paths'][0,0,0],device=dev)[None,None].repeat(2,1,1,1)
g=torch.tensor(data['guide'],device=dev)[:,None]
# Coordinate 1: mean whiteness of the background, centred. Coordinate 2:
# difference of ink on the portions specific to each guide, with a fixed scale.
m0=(g.sum(0)<.012).float()
m1=((g[0]>.30)&(g[1]<.07)).float()
m2=((g[1]>.30)&(g[0]<.07)).float()
P=torch.stack([-torch.ones_like(m0)/m0.numel(),.26*(m1/m1.sum()-m2/m2.sum())]).flatten(1)
L=torch.linalg.pinv(P)
def project(x):
    return x.flatten(-3)@P.T

N=1024
def stats(im):
    # Fit the stroke line horizontally by row through the middle section of each 7.
    # Horizontal centroid in each row, then line-fit x(y) in rows 9 through 22.
    ink=np.clip((1+im)*.5,0,1)
    crop=ink[...,9:23,:]
    mass=crop.sum(-1)
    center=(crop*(np.arange(32)+.5)).sum(-1)/np.maximum(mass,.001)
    h=np.arange(14)-6.5
    slope=-(center*h).sum(-1)/(h**2).sum()
    angle=np.degrees(np.arctan(slope))
    width=(mass.mean(-1)/np.sqrt(1+slope**2))
    print('angle, width, row min')
    for i in range(3):
        print('condition',i, np.percentile(angle[i],[0,5,50,95,100]).round(2),np.percentile(width[i],[0,5,50,95,100]).round(2),mass[i].min())
    return angle,width
@torch.no_grad()
def run():
    # The first seed is the same starting tensor as the earlier demonstration.
    seeds=np.arange(48002,48002+N)
    initial=torch.stack([torch.randn(1,32,32,generator=torch.Generator(device=dev).manual_seed(int(i)),device=dev) for i in seeds])
    print('mismatch from earlier starter', (initial[0]-x0[0]).abs().max().item(),flush=True)
    batch=64; start=time.time()
    paths=[];vs=[];final=[];subset=[]
    def vel(x,t,b):
        z=state(x,t)
        if t<.25:return net(z)
        h=cn(z,torch.cat([torch.zeros_like(x[:b]),g[:1].expand(b,-1,-1,-1),g[1:].expand(b,-1,-1,-1)]))
        weight=torch.tensor([0,1,1],device=dev).float().repeat_interleave(b)[:,None,None,None]
        return net(z,h,weight)
    for a in range(0,N,batch):
        b=len(initial[a:a+batch])
        x=initial[a:a+batch].clone()
        pts=[];vector=[]
        for i in range(65):
            if i==16:
                x=x.repeat(3,1,1,1)
            y=x if i>=16 else x.repeat(3,1,1,1)
            pts.append(project(y).reshape(3,b,2))
            if a==0:subset.append(y.reshape(3,b,32,32)[:,:12].clone())
            if i==64:break
            v=vel(x,i/64,b)
            vector.append(project(v if i>=16 else v.repeat(3,1,1,1)).reshape(3,b,2))
            x=x+v/64
        paths.append(torch.stack(pts));vs.append(torch.stack(vector))
        final.append(x.reshape(3,b,32,32))
        if not (a+b)%256:print('samples',a+b,'elapsed',round(time.time()-start,2),flush=True)
    paths=torch.cat(paths,2).cpu().numpy()
    vs=torch.cat(vs,2).cpu().numpy()
    final=torch.cat(final,1).cpu().numpy()
    subset=torch.stack(subset).cpu().numpy()
    assert np.array_equal(paths[:17,0],paths[:17,2])
    assert (np.abs(np.diff(paths,axis=0)-vs/64).max()<1e-5)
    print('range',paths.min((0,1,2)),paths.max((0,1,2)),flush=True)
    for j in range(3):
        print('xy',j,np.quantile(paths[-1,j],[.01,.05,.5,.95,.99],axis=0).round(3),flush=True)
    angle,width=stats(final)
    np.savez(root/'c49data.npz',paths=paths,vs=vs,final=final,images=subset,guide=g[:,0].cpu().numpy(),seeds=seeds,angle=angle,width=width)
run()

