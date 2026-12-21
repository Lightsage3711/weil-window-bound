# Measure the pairing term T4 = sum_k [f(lambda_k) - f(q_k)], f(t)=log|1-z^2/t^2|, z=x+iy, y=pi/(4h),
# split as in Section 3: (a) q_k <= |z|/2, (b) |z|/2 < q_k < 2|z|, (c) q_k >= 2|z|.
# x runs over nodes, quarter points and midpoints in [0, 6R] and a log grid out to Tend/20.
# Usage: python3 t4.py <lam> <Tend_R> [--rule=q|U]   (T1-T3 do not depend on the selection rule; T4 does)
import sys, numpy as np
lam=float(sys.argv[1]); Tend_R=float(sys.argv[2])
src=open("ext.py").read().split("def logPhi")[0].replace("lam=float(sys.argv[1]); a=float(sys.argv[2]); Tend_R=float(sys.argv[3])","a=0.875")
exec(src)
yv=np.pi/(4*h)
L6=Lam[Lam<6*R]
xs=np.concatenate([L6,(L6[1:]+L6[:-1])/2,(3*L6[1:]+L6[:-1])/4,(L6[1:]+3*L6[:-1])/4,R*np.geomspace(6,Tend_R/20,200)])
xs=xs[xs>=0.3*R]
nz=dsel!=0; lk=chosen[nz]; qk=q[nz]
res=np.empty((len(xs),4))
for i0 in range(0,len(xs),200):
    z=(xs[i0:i0+200]+1j*yv)[:,None]
    term=np.log(np.abs(1-z**2/lk**2))-np.log(np.abs(1-z**2/qk**2))
    az=np.abs(z)
    A=qk<=az/2; C=qk>=2*az; B=~A&~C
    res[i0:i0+200]=np.stack([term.sum(1),(term*A).sum(1),(term*B).sum(1),(term*C).sum(1)],1)
names=["T4","T4(a)","T4(b)","T4(c)"]
print(f"rule={RULE} lam={lam:g} Tend={Tend_R}R y={yv:.3f}  x in [0.3R,{max(6,Tend_R/20):g}R], {len(xs)} points")
for j,nm in enumerate(names):
    v=res[:,j]; print(f"   {nm:6s} min {v.min():+7.3f} (at {xs[np.argmin(v)]/R:.3f}R)  max {v.max():+7.3f} (at {xs[np.argmax(v)]/R:.3f}R)  max|.| {np.abs(v).max():.3f}")
