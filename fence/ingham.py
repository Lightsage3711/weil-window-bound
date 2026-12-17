# Test Lemma 2.3 constant: for gap>=delta, min eig of Gram of e^{2pi i lam t} on [0,a], a=2/delta, vs 3/(2 pi^2 delta)
import numpy as np
rng=np.random.default_rng(1)
d=1.0; a=2/d; worst=1e9
def gram(L):
    D=L[:,None]-L[None,:]
    with np.errstate(invalid='ignore',divide='ignore'):
        G=np.where(D==0,a,(np.exp(2j*np.pi*D*a)-1)/(2j*np.pi*D))
    return G
for trial in range(3000):
    n=rng.integers(5,80)
    gaps=d+rng.exponential(rng.choice([0.01,0.1,0.5,2]),n-1)*(rng.random(n-1)<rng.random())
    L=np.concatenate([[0],np.cumsum(gaps)])
    e=np.linalg.eigvalsh(gram(L)).min(); worst=min(worst,e)
for n in (10,50,200):  # pure lattice
    L=np.arange(n)*d; worst=min(worst,np.linalg.eigvalsh(gram(L)).min())
print("worst min eig",worst,"  claimed bound 3/(2pi^2)=",3/(2*np.pi**2),"  1/7=",1/7)
