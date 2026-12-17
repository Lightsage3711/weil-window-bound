# Check (P1): forced runs, run length bound l_max <= rho_bar*Delta*+1 (D(R+Delta*)=1), and |S| <= (1+l_max)*mu
import sys, numpy as np
from scipy.optimize import brentq
lam=float(sys.argv[1]); Tend_R=float(sys.argv[2])
src=open("ext.py").read().split("chosen=np.empty_like")[0].replace("lam=float(sys.argv[1]); a=float(sys.argv[2]); Tend_R=float(sys.argv[3])","a=0.875")
exec(src)
chosen=np.empty_like(q); run=0.0; last=locked[-1]; forced=np.zeros(len(q),bool); S=np.empty(len(q))
J=np.searchsorted(fence,q)
for i in range(len(q)):
    j=J[i]; lo_=fence[j-1]; hi_=fence[j]; qk=q[i]
    cands=[x for x in (lo_,hi_) if x>last+1e-9]
    assert cands, "fallback needed"
    if len(cands)==1: forced[i]=True
    best=min(cands,key=lambda x: abs(run+(x-qk)/qk))
    run+=(best-qk)/qk; chosen[i]=best; last=best; S[i]=run
# runs
lmax=0;cur=0;where=0
for i,f in enumerate(forced):
    cur=cur+1 if f else 0
    if cur>lmax: lmax=cur; where=q[i]
mu=np.max(np.abs(chosen-q)/q)
D1=lambda d: (( (R+d)*np.arccosh((R+d)/R)-np.sqrt((R+d)**2-R*R))/(2*np.pi))-1
Dst=brentq(D1,1e-9,10*R)
rhob=h/np.pi+0.12
print(f"lam={lam:g}: forced={forced.sum()} l_max={lmax} (at {where/R:.3f}R)  bound rho_bar*Delta*+1={rhob*Dst+1:.1f}  Delta*={Dst:.1f} (3.54 R^(1/3)={3.54*R**(1/3):.1f})")
print(f"   max|S|={np.max(np.abs(S)):.3e}  (1+l_max)*mu={(1+lmax)*mu:.3e}  mu={mu:.3e}  s(R)/R={2*np.pi/np.log(R/(2*np.pi))/R:.3e}")
print(f"   forced choices beyond: max q of forced = {q[forced].max()/R:.2f}R")
