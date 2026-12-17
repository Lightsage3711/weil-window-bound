# Junction analysis in rapidity: greedy matching just above the reach R, for many lambda.
# eta = arccosh(t/R); D(t) = (R/2pi)(eta cosh eta - sinh eta); excess skips E = m - D, U = running sum of (x - q).
import json, numpy as np, math, sys
Z=np.array(json.load(open('z412k.json')))
th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
def run(lam,Tc=1.6):
    R=4*np.pi*lam**2; h=np.log(lam); Tr=25*R; sep=np.pi/(4*h)
    Ns=lambda t: th(t)/np.pi+1; dNs=lambda t: np.log(t/(2*np.pi))/(2*np.pi)
    Dd=lambda t: np.where(t>R,(t*np.arccosh(np.maximum(t,R)/R)-np.sqrt(np.maximum(t*t-R*R,0)))/(2*np.pi),0)
    dDd=lambda t: np.where(t>R,np.arccosh(np.maximum(t,R)/R)/(2*np.pi),0)
    ramp=lambda t: np.clip(np.log(np.maximum(t,R)/R)/np.log(25),0,1); dramp=lambda t: np.where((t>R)&(t<Tr),1/(t*np.log(25)),0.0)
    Nt=lambda t: Ns(t)-Dd(t)-0.875*ramp(t); dNt=lambda t: dNs(t)-dDd(t)-0.875*dramp(t)
    k0=int(np.sum(Z<R)); kmax=int(Nt(np.array([Tc*R]))[0])
    k=np.arange(k0+1,kmax+1,dtype=float); q=(k-0.5)*np.pi/h
    for _ in range(60):
        st=(Nt(q)-(k-0.5))/dNt(q); q=q-st
        if np.max(np.abs(st))<1e-10*q.max(): break
    last=Z[k0-1]; U=0.0; Us=np.empty(len(q)); Es=np.empty(len(q)); fb=0
    for i,qk in enumerate(q):
        j=np.searchsorted(Z,qk); c=[jj for jj in (j-1,j) if Z[jj]>=last+sep]
        if not c: c=[int(np.searchsorted(Z,last+sep))]; fb+=1
        jj=min(c,key=lambda jj: abs(U+Z[jj]-qk)); U+=Z[jj]-qk; last=Z[jj]; Us[i]=U
        Es[i]=(jj+1)-(k0+i+1)   # zeros skipped so far (m)
    D=Dd(q); E=Es-D; eta=np.arccosh(np.maximum(q/R,1))
    ip=np.argmax(np.abs(Us))
    return dict(lam=lam,R=R,Upk=abs(Us[ip]),eta_pk=eta[ip],s_pk=q[ip]-R,Emax=E.max(),Emean_j=E[eta<0.6].mean(),fb=fb,
                U12=abs(Us[np.searchsorted(q,1.2*R)]),U15=np.abs(Us[np.searchsorted(q,1.5*R):]).max())
rows=[]
for lam in [5,7,10,14,20,28,33,40,50,60,70]:
    r=run(lam); rows.append(r)
    print(f"lam={lam:3d} R={r['R']:8.0f}  peak|U|={r['Upk']:7.1f} at eta={r['eta_pk']:.3f} (s={r['s_pk']:7.0f})  max excess skips E={r['Emax']:.2f}  mean E (eta<0.6)={r['Emean_j']:.2f}  |U| beyond 1.5R <= {r['U15']:.1f}",flush=True)
json.dump(rows,open('junction.json','w'))
R=np.array([r['R'] for r in rows]); U=np.array([r['Upk'] for r in rows]); s=np.array([r['s_pk'] for r in rows]); E=np.array([r['Emean_j'] for r in rows])
for name,y in [('peak U',U),('peak position s',s),('mean excess E',E)]:
    a,b=np.polyfit(np.log(R[2:]),np.log(np.maximum(y[2:],1e-9)),1); print(f"fit {name} ~ R^{a:.3f}")
