"""Illustrative inference model in minutes after 07:00, given a reported arrival of 08:00."""
from pathlib import Path
import math, json
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp
from scipy.optimize import minimize,minimize_scalar
from scipy.integrate import quad
from scipy.stats import norm
# Use a continuous noisy time measurement, with fixed route durations.
startMean,startSd=35.,20.
travel=np.array([30.,20.])
reportSd=2.8
weights=np.array([.8,.2])
arrival=60.
sigma=(1/startSd**2 + 1/reportSd**2)**(-.5)
m=(startMean/startSd**2 + (arrival-travel)/reportSd**2)*sigma**2
evidence=weights*norm.pdf(arrival,startMean+travel,(startSd**2+reportSd**2)**.5)
p=evidence/evidence.sum()
assert np.allclose(p,weights)
logEvidence=math.log(evidence.sum())
const=math.log(2*math.pi)/2
def joint(z):
    zz=(z-startMean)/startSd
    logprior= -.5*zz**2-math.log(startSd)-const
    return logprior+np.logaddexp(*(math.log(a)-math.log(reportSd)-const-.5*((arrival-z-b)/reportSd)**2 for a,b in zip(weights,travel)))
def logposterior(z):
    return np.logaddexp(*(math.log(a)-math.log(sigma)-const-.5*((z-b)/sigma)**2 for a,b in zip(p,m)))
for pt in range(0,61):
    assert abs(logposterior(pt)-(joint(pt)-logEvidence))<1e-10
t,w=roots_hermitenorm(480)
w/=math.sqrt(2*math.pi)
def cost(mu,s):
    # Negative ELBO uses joint only.
    return -.5-const-math.log(s)-w@joint(mu+s*t)
def exact(mu,s):
    return quad(lambda a:math.exp(-a*a/2-const)*(-a*a/2-const-math.log(s)-logposterior(mu+s*a)),-12,12,epsabs=2.e-11,limit=200)[0]
solutions=[minimize(lambda v:cost(v[0],np.exp(v[1])),[i,math.log(j)],method="BFGS",tol=1e-9) for i in (23,30,34,40,44) for j in (1.2,3,5,7)]
sln=min(solutions,key=lambda v:v.fun)
res=[sln.x[0],np.exp(sln.x[1])]
# Cross-check using the normalized distribution and adaptive numerical integration.
check=minimize(lambda a:exact(*a),res,method='Nelder-Mead',tol=1.0e-9)
assert np.allclose(check.x,res,atol=1e-5) and abs(exact(*res)-cost(*res)-logEvidence)<1.e-10
path=[[23.,5.8]]
for i in range(14):
    mu,s=path[-1]
    if i%2==0:mu=minimize_scalar(lambda x:cost(x,s),bounds=(10,57),method='bounded',options={'xatol':1e-10}).x
    else:s=minimize_scalar(lambda x:cost(mu,x),bounds=(.5,15),method='bounded',options={'xatol':1e-10}).x
    path.append([mu,s])
path=path[:7]+[res]
movie=[]
for i,(a,b,n) in enumerate(zip(path,path[1:],[30,26,14,13,8,7,5])):
    for k in range(1,n+1):
        u=.5-.5*math.cos(k*math.pi/n)
        mu,s=[(1-u)*v+u*y for v,y in zip(a,b)]
        movie.append([mu,s,cost(mu,s)+logEvidence,(5 if k<n else [60,38,19,12,9,7,145][i])])
assert np.max(np.diff([a[2] for a in movie]))<1e-8
out={'means':m.tolist(),'sigma':sigma,'weights':p.tolist(),'durations':travel.tolist(),'reportSd':reportSd,'trace':[[float(a),float(b),float(cost(a,b)+logEvidence)] for a,b in path],'movie':movie}
print('means',m,'component sd',sigma,'final',res,'independent check',check.x)
print('coordinate steps',np.array(out['trace']))
Path(__file__).with_name('gaussian-vi.json').write_text(json.dumps(out))

