# Hypothesis-H statistics: drift D, running sum U, forced/fallback, longest forced run, separation, for many lambda
import json, numpy as np
from scipy.special import lambertw
Z=np.array(json.load(open('z12100.json')))
def stats(lam,Tcut):
    R=4*np.pi*lam**2; c=R/2; h=np.log(lam); Tr=25*R
    th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
    Ns=lambda t: th(t)/np.pi+1; dNs=lambda t: np.log(t/(2*np.pi))/(2*np.pi)
    Dd=lambda t: np.where(t>R,(t*np.arccosh(np.maximum(t,R)/R)-np.sqrt(np.maximum(t*t-R*R,0)))/(2*np.pi),0)
    dDd=lambda t: np.where(t>R,np.arccosh(np.maximum(t,R)/R)/(2*np.pi),0)
    ramp=lambda t: np.clip(np.log(np.maximum(t,R)/R)/np.log(25),0,1)
    dramp=lambda t: np.where((t>R)&(t<Tr),1/(t*np.log(25)),0.0)
    Nt=lambda t: Ns(t)-Dd(t)-0.875*ramp(t); dNt=lambda t: dNs(t)-dDd(t)-0.875*dramp(t)
    locked=Z[Z<R]; k0=len(locked); kmax=int(Nt(np.array([Tcut]))[0])
    k=np.arange(k0+1,kmax+1,dtype=float); q=(k-0.5)*np.pi/h
    for _ in range(60):
        st=(Nt(q)-(k-0.5))/dNt(q); q=q-st
        if np.max(np.abs(st))<1e-10*q.max(): break
    sep=np.pi/(4*h); U=0.0; last=locked[-1]; forced=fb=0; run=lmax=0; d=[]; Us=[]
    for qk in q:
        j=np.searchsorted(Z,qk); cands=[x for x in (Z[j-1],Z[j]) if x>=last+sep]
        if not cands: cands=[Z[np.searchsorted(Z,last+sep)]]; fb+=1; run+=1
        elif len(cands)==1: forced+=1; run+=1
        else: run=0
        lmax=max(lmax,run)
        b=min(cands,key=lambda x: abs(U+x-qk)); U+=b-qk; last=b; d.append(b-qk); Us.append(U)
    d=np.array(d); return dict(lam=lam,c=c,ncand=len(q),forced=forced,fallback=fb,lmax=lmax,D=np.abs(d).max(),U=np.abs(Us).max(),
        meanZgapR=2*np.pi/np.log(R/(2*np.pi)), tgt=np.pi/h)
print(" lam    c     targets forced fallb lmax   D     U    D/zero-gap-at-R")
for lam in np.arange(5.75,8.01,0.25):
    R=4*np.pi*lam**2; s=stats(lam,min(29.5*R,12090))
    print(f"{s['lam']:4.2f} {s['c']:7.1f} {s['ncand']:6d} {s['forced']:5d} {s['fallback']:4d} {s['lmax']:4d} {s['D']:6.2f} {s['U']:6.2f}   {s['D']/s['meanZgapR']:.2f}")
