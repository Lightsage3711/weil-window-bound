# Check (P1): forced runs, run length bound l_max <= rho_bar*Delta*+1 (D(R+Delta*)=1), and |S| <= (1+l_max)*mu.
# Uses the selection loop of ext.py (rule from FENCE_RULE or a trailing --rule=q|U; default U).
# Under Rule U it also checks Lemma W1 / W2 (Appendix A, Step 3) and |U| <= (1+l_max) g*.
import sys, numpy as np
from scipy.optimize import brentq
lam=float(sys.argv[1]); Tend_R=float(sys.argv[2])
src=open("ext.py").read().split("def logPhi")[0].replace("lam=float(sys.argv[1]); a=float(sys.argv[2]); Tend_R=float(sys.argv[3])","a=0.875")
exec(src)
assert nfallback==0, "fallback needed"
# runs
lmax=0;cur=0;where=0
for i,f in enumerate(forced):
    cur=cur+1 if f else 0
    if cur>lmax: lmax=cur; where=q[i]
lo=fence[J-1]; hi=fence[J]; gq=hi-lo
mu=np.max(gq/q)                      # over both neighbours (as in (P1))
gstar=1.05*2*np.pi/np.log(R/(2*np.pi))
D1=lambda d: (( (R+d)*np.arccosh((R+d)/R)-np.sqrt((R+d)**2-R*R))/(2*np.pi))-1
Dst=brentq(D1,1e-9,10*R)
rhob=h/np.pi+0.12
print(f"rule={RULE} lam={lam:g}: forced={forced.sum()} l_max={lmax} (at {where/R:.3f}R)  bound rho_bar*Delta*+1={rhob*Dst+1:.1f}  Delta*={Dst:.1f} (3.54 R^(1/3)={3.54*R**(1/3):.1f})")
print(f"   max|S|={np.max(np.abs(Ssum)):.3e}  (1+l_max)*mu={(1+lmax)*mu:.3e}  mu={mu:.3e}  s(R)/R={2*np.pi/np.log(R/(2*np.pi))/R:.3e}")
print(f"   max U={Usum.max()/gstar:.2f} g*, min U={Usum.min()/gstar:+.2f} g*  (bound (1+l_max)g* = {1+lmax} g*, Lemma W2: min U >= -0.5 g*)  g*={gstar:.4f}")
up=dsel>0; Uprev=np.concatenate([[0.0],Usum[:-1]])
w1i=np.all(Usum[up&~forced]<np.maximum(q-lo,hi-q)[up&~forced]+1e-12)
w1ii=np.all(Usum[~up]>=-gq[~up]/2-1e-12)
prevup=np.concatenate([[False],up[:-1]])
w1iii=np.all(prevup[forced]) and np.all(up[forced])
print(f"   Lemma W1 (i) {w1i}  (ii) {w1ii}  (iii forced => previous up, forced is up) {w1iii}")
print(f"   forced choices beyond: max q of forced = {q[forced].max()/R:.2f}R")
