# Extended (no truncation) version of the supinf4 construction; index-paired comparison with cos(hz)
import sys, os, numpy as np
from scipy.special import lambertw
# Selection rule (Section 2): 'U' (default) minimises |U_{k-1}+d_k|, U=sum d_j (Rule U);
# 'q' is the old rule, minimising |S_{k-1}+d_k/q_k|, S=sum d_j/q_j.
# Choose with the environment variable FENCE_RULE=q|U or a trailing argument --rule=q|U.
RULE=os.environ.get("FENCE_RULE","U")
for _arg in list(sys.argv):
    if _arg.startswith("--rule="): RULE=_arg.split("=",1)[1]; sys.argv.remove(_arg)
RULE={"u":"U","w":"q"}.get(RULE,RULE); assert RULE in ("U","q"), RULE
lam=float(sys.argv[1]); a=float(sys.argv[2]); Tend_R=float(sys.argv[3])
R=4*np.pi*lam**2; c=R/2; h=np.log(lam); Tr=25*R; Tend=Tend_R*R
th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)+7/(5760*t**3)
Ns=lambda t: th(t)/np.pi+1
dNs=lambda t: np.log(t/(2*np.pi))/(2*np.pi)
def Dd(t):
    t=np.asarray(t,float); out=np.zeros_like(t); m=t>R
    out[m]=(t[m]*np.arccosh(t[m]/R)-np.sqrt(t[m]**2-R*R))/(2*np.pi); return out
def dDd(t):
    t=np.asarray(t,float); out=np.zeros_like(t); m=t>R; out[m]=np.arccosh(t[m]/R)/(2*np.pi); return out
ramp=lambda t: np.clip(np.log(np.maximum(t,R)/R)/np.log(Tr/R),0,1)
dramp=lambda t: np.where((t>R)&(t<Tr),1/(t*np.log(Tr/R)),0.0)
Nt=lambda t: Ns(t)-Dd(t)-a*ramp(t)
dNt=lambda t: dNs(t)-dDd(t)-a*dramp(t)
def solve(F,dF,targets,guess):
    t=guess.copy()
    for _ in range(60):
        step=(F(t)-targets)/dF(t); t=t-step
        t=np.maximum(t,7.0)
        if np.max(np.abs(step))<1e-11*np.max(t): break
    return t
# fence
nmax=int(Ns(Tend*1.01))+2
n=np.arange(1,nmax+1,dtype=float); m=n-0.5-7/8
g=np.where(m>0.5, 2*np.pi*m/np.real(lambertw(np.maximum(m,0.5)/np.e)), 12.0)
fence=solve(Ns,dNs,n-0.5,g)
assert np.all(np.diff(fence)>0)
locked=fence[fence<R]; k0=len(locked)
kmax=int(Nt(np.array([Tend]))[0])
k=np.arange(k0+1,kmax+1,dtype=float)
q=solve(Nt,dNt,k-0.5,(k-0.5)*np.pi/h)
chosen=np.empty_like(q); run=0.0; last=locked[-1]
forced=np.zeros(len(q),bool); nfallback=0
J=np.searchsorted(fence,q)
for i in range(len(q)):
    j=J[i]; lo_=fence[j-1]; hi_=fence[j]
    cands=[x for x in (lo_,hi_) if x>last+1e-9]
    if len(cands)==1: forced[i]=True
    if not cands: cands=[fence[np.searchsorted(fence,last)+1]]; nfallback+=1
    qk=q[i]; wk=1/qk if RULE=="q" else 1.0   # ties go to the lower candidate (listed first)
    best=min(cands,key=lambda x: abs(run+(x-qk)*wk))
    run+=(best-qk)*wk; chosen[i]=best; last=best
dsel=chosen-q; Ssum=np.cumsum(dsel/q); Usum=np.cumsum(dsel)   # both running sums, whatever the rule
Lam=np.concatenate([locked,chosen]); K=len(Lam)
mu=(np.arange(1,K+1)-0.5)*np.pi/h
dL=np.diff(Lam); y=dL.min()
print(f"rule={RULE} lam={lam} a={a} K={K} Tend={Tend_R}R  min gap {y:.3f} (pi/3h={np.pi/(3*h):.3f}); mean(Lam-mu) over last 1000: {np.mean(Lam[-1000:]-mu[-1000:]):+.3f} (pi/2h={np.pi/(2*h):.3f}); max|S| {np.abs(Ssum).max():.2e} max|U| {np.abs(Usum).max():.2f}")
# where is min gap
i=np.argmin(dL); print(f"  min gap at t={Lam[i]:.0f} = {Lam[i]/R:.1f}R")
def logPhi(x):
    z=x+1j*y; out=[]
    for zz in z:
        s=np.sum(np.log(np.abs(1-zz**2/Lam**2))-np.log(np.abs(1-zz**2/mu**2)))
        out.append(s+np.log(abs(np.cos(h*zz))))
    return np.array(out)
xs=np.concatenate([[0.0],R*np.geomspace(0.5,Tend_R/30,14)])
# refine to sample at node midpoints near each x to avoid hitting zeros: use midpoints
mid=(Lam[1:]+Lam[:-1])/2
xs2=np.array([mid[np.argmin(np.abs(mid-x))] if x>0 else 0.0 for x in xs])
lp=logPhi(xs2)
u=np.minimum(xs2/R,1); tt=np.arccos(u); P=np.where(xs2<R,-c*(1-(np.sin(tt)-tt*np.cos(tt))),-c)
for x,l,p in zip(xs2,lp,P):
    print(f"  x={x/R:9.2f}R  log|Phi|={l:+10.3f}  dev={l-p:+8.3f}  log(x/R)={np.log(max(x,1e-9)/R):+6.2f}")
