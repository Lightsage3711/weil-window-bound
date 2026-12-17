# Staircase + dodge: aim at zero number k + round(D + 7/8 ramp); if that breaks the separation, take a neighbour
# (one zero earlier or later) that keeps the separation, choosing the one that keeps |U| smallest.
import json, numpy as np
Z=np.array(json.load(open('z412k.json')))
th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
def run(lam,Tc=1.6):
    R=4*np.pi*lam**2; h=np.log(lam); sep=np.pi/(4*h)
    Ns=lambda t: th(t)/np.pi+1; dNs=lambda t: np.log(t/(2*np.pi))/(2*np.pi)
    et=lambda t: np.arccosh(np.maximum(t,R)/R)
    Dd=lambda t: (np.maximum(t,R)*et(t)-np.sqrt(np.maximum(t*t-R*R,0)))/(2*np.pi); dDd=lambda t: et(t)/(2*np.pi)
    ramp=lambda t: np.clip(np.log(np.maximum(t,R)/R)/np.log(25),0,1); dramp=lambda t: np.where((t>R)&(t<25*R),1/(t*np.log(25)),0.0)
    Nt=lambda t: Ns(t)-Dd(t)-0.875*ramp(t); dNt=lambda t: dNs(t)-dDd(t)-0.875*dramp(t)
    k0=int(np.sum(Z<R)); kmax=int(Nt(np.array([Tc*R]))[0])
    k=np.arange(k0+1,kmax+1,dtype=float); q=(k-0.5)*np.pi/h
    for _ in range(60):
        st=(Nt(q)-(k-0.5))/dNt(q); q=q-st
        if np.max(np.abs(st))<1e-10*q.max(): break
    aim=(k.astype(int)+np.round(Dd(q)+0.875*ramp(q)).astype(int))-1
    last=Z[k0-1]; jl=k0-1; U=0.0; Um=0.0; dodges=0; dm=0
    for i,qk in enumerate(q):
        opts=[j for j in (aim[i]-1,aim[i],aim[i]+1,aim[i]+2) if j>jl and Z[j]>=last+sep]
        if not opts: opts=[int(np.searchsorted(Z,last+sep))]
        pref={aim[i]:0,aim[i]+1:1,aim[i]-1:2,aim[i]+2:3}; j=min(opts,key=lambda j: pref.get(j,9))
        if j!=aim[i]: dodges+=1
        U+=Z[j]-qk; Um=max(Um,abs(U)); dm=max(dm,abs(Z[j]-qk)); last=Z[j]; jl=j
    return R,Um,dm,dodges,len(q)
print(" lam        R   peak|U|  peak|U|/R^(1/3)  max|x-q|  dodges/targets")
for lam in [7,10,14,20,28,33,40,50,60,70]:
    R,Um,dm,dg,n=run(lam); print(f"{lam:4d} {R:8.0f}  {Um:8.2f}     {Um/R**(1/3):6.3f}        {dm:5.2f}     {dg}/{n}",flush=True)
