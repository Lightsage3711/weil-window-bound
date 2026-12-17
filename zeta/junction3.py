# "Rapidity staircase" rule: target k takes zero number k0 + k + m_k with m_k = round(D(q_k) + 7/8 ramp(q_k)).
# No search, no greed: the skip count follows the smooth deficit exactly. Report peak |U| over [R, 1.6R] and close pairs.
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
    m=np.maximum.accumulate(np.round(Dd(q)+0.875*ramp(q)).astype(int))
    j=(k.astype(int)+m)-1; x=Z[j]; d=x-q; U=np.cumsum(d)
    gaps=np.diff(np.concatenate([[Z[k0-1]],x])); viol=int(np.sum(gaps<sep)); rep=int(np.sum(gaps<=0))
    return R,np.abs(U).max(),np.abs(d).max(),viol,rep
print(" lam        R   peak|U|  peak|U|/R^(1/3)  max|x-q|  gaps < separation  repeated zeros")
for lam in [7,10,14,20,28,33,40,50,60,70]:
    R,Um,dm,v,r=run(lam); print(f"{lam:4d} {R:8.0f}  {Um:8.2f}     {Um/R**(1/3):6.3f}        {dm:5.2f}      {v:5d}            {r}",flush=True)
