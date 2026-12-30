"""Evaluate the ELBO directly. The posterior and evidence are used only for independent checks."""
from pathlib import Path
import json, math
import numpy as np
from scipy.special import roots_hermitenorm
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import norm
wd=Path(__file__).parent
m=json.loads((wd/'gaussian-vi.json').read_text())
nodes,w=roots_hermitenorm(560)
w/=np.sqrt(2*np.pi)
def ll(z):
    logp=[math.log(prob)+norm.logpdf(60.,z+d,m['reportSd']) for d,prob in zip(m['durations'],m['weights'])]
    return np.logaddexp(*logp)
def joint(z): return norm.logpdf(z,35.,20.)+ll(z)
def elbo(mu,sd):
    t=mu+sd*nodes
    return float(w@(joint(t)-norm.logpdf(t,mu,sd)))
fit=minimize(lambda v:-elbo(v[0],np.exp(v[1])),[23,math.log(5.8)],method='BFGS',tol=1e-7)
print(fit.x[0],np.exp(fit.x[1]),-fit.fun)
# Reference value for verifying the identity with the independently computed KL.
lp=math.log(quad(lambda z:np.exp(joint(z)),-100.,150.,epsabs=1e-13)[0])
def addscore(t):
    mu,sd,kl=t[:3]
    val=elbo(mu,sd)
    assert abs(lp-val-kl)<5.e-8
    assert val<=lp+1.e-7
    return [mu,sd,val]+t[3:]
v={key:[addscore(t) for t in m[key]] for key in ['trace','movie']}
assert min(np.diff([t[2] for t in v['movie']]))>-1e-7
assert np.allclose(v['trace'][-1],[fit.x[0],np.exp(fit.x[1]),-fit.fun],rtol=1e-5)
print('log evidence', lp, 'nats')
print('p(x|z) for z=30 or 40',np.exp(ll(np.array([30.,40.]))))
print(np.array(v['trace']))
(wd/'elbo-fit.json').write_text(json.dumps(v))
