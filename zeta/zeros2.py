# Zeta zeros on (10, Tmax]: bracket sign changes of Z(t) with a vectorised Riemann-Siegel formula,
# polish each with mpmath.siegelz + brentq, verify the total count with mpmath.nzeros.
import sys, numpy as np, mpmath as mp, json, time
from scipy.optimize import brentq
mp.mp.dps=15
Tmax=float(sys.argv[1]); out=sys.argv[2]
def theta(t): return t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)+7/(5760*t**3)
def Zrs(t):
    t=np.asarray(t,float); N=np.floor(np.sqrt(t/(2*np.pi))).astype(int); Nm=N.max()
    n=np.arange(1,Nm+1)[:,None]
    th=theta(t)
    terms=np.where(n<=N[None,:], np.cos(th[None,:]-t[None,:]*np.log(n))/np.sqrt(n), 0.0)
    p=np.sqrt(t/(2*np.pi))-N
    psi=np.cos(2*np.pi*(p*p-p-1/16))/np.cos(2*np.pi*p)
    return 2*terms.sum(0)+(-1.0)**(N-1)*(t/(2*np.pi))**(-0.25)*psi
t0=time.time()
zs=[]
a=float(sys.argv[3]) if len(sys.argv)>3 else 10.0
while a<Tmax:
    b=min(Tmax,a+200)
    sp=2*np.pi/np.log(max(a,20)/(2*np.pi))
    grid=np.arange(a,b,sp/12)
    vals=np.concatenate([Zrs(grid[i:i+4000]) for i in range(0,len(grid),4000)])
    idx=np.where(np.sign(vals[:-1])!=np.sign(vals[1:]))[0]
    for i in idx:
        lo,hi=grid[i],grid[i+1]
        f=lambda u: float(mp.siegelz(u))
        flo,fhi=f(lo),f(hi)
        if flo*fhi>0:  # RS bracket off; widen locally
            continue
        zs.append(brentq(f,lo,hi,xtol=1e-12))
    a=b
zs=np.array(sorted(zs))
Nexp=int(mp.nzeros(Tmax))
print(f"found {len(zs)} zeros up to {Tmax}, nzeros says {Nexp}; time {time.time()-t0:.0f}s; min gap {np.diff(zs).min():.4f}")
json.dump(list(zs),open(out,'w'))
