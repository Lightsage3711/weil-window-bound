# The "moment of truth": Theorem F's construction on actual zeta zeros.
# Below R: all zeros. Above R: for each target q_k pick a zero >= prev + pi/(4h), from the two zeros adjacent to q_k,
# greedily minimising |sum d/q|; fallback = smallest admissible zero. Beyond Tcut: the cos(hz) lattice (as in the fence numerics).
import sys, json, numpy as np
lam=float(sys.argv[1]); zfile=sys.argv[2]; Tcut_R=float(sys.argv[3])
src=open("ext.py").read().split("chosen=np.empty_like")[0].replace("lam=float(sys.argv[1]); a=float(sys.argv[2]); Tend_R=float(sys.argv[3])","a=0.875; Tend_R=%f"%Tcut_R)
exec(src)                                   # gives R,c,h, targets q (from k0 of the fence!), helpers
Z=np.array(json.load(open(zfile))); assert Z[-1]>Tcut_R*R, "need zeros beyond cutoff"
lockedZ=Z[Z<R]; k0z=len(lockedZ)
# targets must continue the count of the locked zeros: recompute targets from k0z
kmax=int(Nt(np.array([Tcut_R*R]))[0])
k=np.arange(k0z+1,kmax+1,dtype=float)
q=solve(Nt,dNt,k-0.5,(k-0.5)*np.pi/h)
sep=np.pi/(4*h)
chosen=[];run=0.0;last=lockedZ[-1];forced=0;fallback=0;S=[]
for qk in q:
    j=np.searchsorted(Z,qk); cands=[x for x in (Z[j-1],Z[j]) if x>=last+sep]
    if not cands:
        x=Z[np.searchsorted(Z,last+sep)]; fallback+=1; cands=[x]
    elif len(cands)==1: forced+=1
    best=min(cands,key=lambda x: abs(run+(x-qk)/qk)); run+=(best-qk)/qk; chosen.append(best); last=best; S.append(run)
chosen=np.array(chosen)
Lam=np.concatenate([lockedZ,chosen]); K=len(Lam)
mu=(np.arange(1,K+1)-0.5)*np.pi/h
dL=np.diff(Lam); delta=dL.min()
d=chosen-q
print(f"lam={lam:g} c={c:.1f} R={R:.1f}: zeros below R={k0z}, targets={len(q)}, forced={forced}, fallback={fallback}")
print(f"  min gap delta={delta:.3f} at t={Lam[np.argmin(dL)]:.1f} (pi/4h={sep:.3f}); max|d|={np.abs(d).max():.3f}; max|S|={np.max(np.abs(S)):.2e}")
print(f"  index offset at cutoff: mean(Lam-mu) last 200 = {np.mean(Lam[-200:]-mu[-200:]):+.3f}")
y=min(delta,np.pi/(4*h))
def logPhi(xs):
    import subprocess
    Lam.astype(float).tofile('_L.bin'); mu.astype(float).tofile('_M.bin'); np.asarray(xs,float).tofile('_P.bin')
    subprocess.run(['./logphi','_L.bin','_M.bin','_P.bin',repr(float(y)),repr(float(h)),'_O.bin'],check=True)
    return np.fromfile('_O.bin')
sel=Lam<4*R; L4=Lam[sel]
pts=np.concatenate([L4,(L4[1:]+L4[:-1])/2,(3*L4[1:]+L4[:-1])/4,(L4[1:]+3*L4[:-1])/4,np.linspace(0,30,601),R*np.geomspace(4,Tcut_R/2,200)])
lp=logPhi(pts)
ax=np.abs(pts); u=np.minimum(ax/R,1); tt=np.arccos(u); P=np.where(ax<R,-c*(1-(np.sin(tt)-tt*np.cos(tt))),-c)
dev=lp-P; lsup=2*lp.max(); linf=2*lp.min(); ds=delta*h/np.pi
print(f"  y={y:.3f}; log sup w={lsup:+.2f} at x={pts[np.argmax(lp)]:.2f}; log inf w={linf:+.2f} at {pts[np.argmin(lp)]/R:.3f}R")
print(f"  deviation: min {dev.min():+.2f} at {pts[np.argmin(dev)]/R:.2f}R, max {dev.max():+.2f} at {pts[np.argmax(dev)]/R:.2f}R")
print(f"  log(sup/inf)-2c = {lsup-linf-2*c:+.2f};  IMPLIED ln eps_zeta >= {np.log(2*h)-np.log(7*ds)-8*np.pi-(lsup-linf):.1f}   (-2c={-2*c:.1f})")
np.save(f"Lamz2_{lam:g}.npy",Lam)
