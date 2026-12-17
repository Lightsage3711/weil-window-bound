# Same greedy junction test, but with the 7/8 ramp laid out in rapidity: r = min(1, eta/eta0) instead of log(t/R)/log 25.
import json, numpy as np, math
Z=np.array(json.load(open('z412k.json')))
th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
def run(lam,mode,eta0=0.6,Tc=1.6):
    R=4*np.pi*lam**2; h=np.log(lam); sep=np.pi/(4*h)
    Ns=lambda t: th(t)/np.pi+1; dNs=lambda t: np.log(t/(2*np.pi))/(2*np.pi)
    et=lambda t: np.arccosh(np.maximum(t,R)/R)
    Dd=lambda t: (np.maximum(t,R)*et(t)-np.sqrt(np.maximum(t*t-R*R,0)))/(2*np.pi)
    dDd=lambda t: et(t)/(2*np.pi)
    if mode=='log':
        ramp=lambda t: np.clip(np.log(np.maximum(t,R)/R)/np.log(25),0,1); dramp=lambda t: np.where((t>R)&(t<25*R),1/(t*np.log(25)),0.0)
    else:
        ramp=lambda t: np.minimum(et(t)/eta0,1)
        dramp=lambda t: np.where((t>R)&(et(t)<eta0),1/(eta0*np.sqrt(np.maximum(t*t-R*R,1e-12))),0.0)
    Nt=lambda t: Ns(t)-Dd(t)-0.875*ramp(t); dNt=lambda t: dNs(t)-dDd(t)-0.875*dramp(t)
    k0=int(np.sum(Z<R)); kmax=int(Nt(np.array([Tc*R]))[0])
    k=np.arange(k0+1,kmax+1,dtype=float); q=(k-0.5)*np.pi/h
    lo=np.full_like(q,R); hi=np.full_like(q,Tc*R*1.05)
    for _ in range(80):   # bisection (ramp derivative is singular at R)
        mid=(lo+hi)/2; f=Nt(mid)-(k-0.5); hi=np.where(f>0,mid,hi); lo=np.where(f>0,lo,mid)
    q=(lo+hi)/2
    last=Z[k0-1]; U=0.0; Um=0.0
    for qk in q:
        j=np.searchsorted(Z,qk); c=[jj for jj in (j-1,j) if Z[jj]>=last+sep]
        if not c: c=[int(np.searchsorted(Z,last+sep))]
        jj=min(c,key=lambda jj: abs(U+Z[jj]-qk)); U+=Z[jj]-qk; last=Z[jj]; Um=max(Um,abs(U))
    return R,Um
print(" lam        R   peak|U| log ramp   peak|U| rapidity ramp (eta0=0.6)   R^(1/3)")
for lam in [7,10,14,20,28,33,40,50,60,70]:
    R,a=run(lam,'log'); _,b=run(lam,'eta'); print(f"{lam:4d} {R:8.0f}   {a:9.1f}        {b:9.1f}                      {R**(1/3):6.1f}",flush=True)
