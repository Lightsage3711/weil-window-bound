# Noise-shaping test: greedy (first-order sigma-delta) vs look-ahead (beam search / trellis) selection of zeros.
# Objective of look-ahead: minimise the running maximum of |U| (U = sum of displacements), keeping separation pi/(4h).
import json, sys, numpy as np, heapq
Z=np.array(json.load(open('z12100.json')))
def targets(lam,Tcut):
    R=4*np.pi*lam**2; h=np.log(lam); Tr=25*R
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
    return R,h,locked,q
def cands(qk,last,sep,wide):
    j=np.searchsorted(Z,qk); lo=max(0,j-wide); hi=min(len(Z),j+wide)
    c=[x for x in Z[lo:hi] if x>=last+sep]
    if not c: c=[Z[np.searchsorted(Z,last+sep)]]
    return c
def greedy(q,last,sep):
    U=0;Um=0;D=0;fb=0
    for qk in q:
        j=np.searchsorted(Z,qk); c=[x for x in (Z[j-1],Z[j]) if x>=last+sep]
        if not c: c=[Z[np.searchsorted(Z,last+sep)]]; fb+=1
        b=min(c,key=lambda x: abs(U+x-qk)); U+=b-qk; last=b; Um=max(Um,abs(U)); D=max(D,abs(b-qk))
    return Um,D,fb
def beam(q,last,sep,B=200,wide=2):
    # state: (runmax|U|, |U|, U, last, Dmax)
    states=[(0.0,0.0,0.0,last,0.0)]
    for qk in q:
        new={}
        for (rm,au,U,l,Dm) in states:
            for x in cands(qk,l,sep,wide):
                d=x-qk; U2=U+d; key=(round(x,9),round(U2,3))
                s=(max(rm,abs(U2)),abs(U2),U2,x,max(Dm,abs(d)))
                if key not in new or s<new[key]: new[key]=s
        states=heapq.nsmallest(B,new.values())
    best=min(states); return best[0],best[4]
for lam in [float(a) for a in sys.argv[1:]]:
    R,h,locked,q=targets(lam,min(29.5*4*np.pi*lam**2,12090))
    sep=np.pi/(4*h)
    g=greedy(q,locked[-1],sep); b=beam(q,locked[-1],sep,B=1000,wide=3)
    print(f"lam={lam:4.2f}: greedy max|U|={g[0]:6.2f} D={g[1]:.2f} fallbacks={g[2]:2d} | look-ahead max|U|={b[0]:6.2f} D={b[1]:.2f}")
