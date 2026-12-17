import sys,json,numpy as np,subprocess
lam=float(sys.argv[1]);Tc=float(sys.argv[2]);B=sys.argv[3]
Z=np.array(json.load(open('z412k.json')))
R=4*np.pi*lam**2;h=np.log(lam);Tr=25*R
th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
Ns=lambda t: th(t)/np.pi+1; dNs=lambda t: np.log(t/(2*np.pi))/(2*np.pi)
Dd=lambda t: np.where(t>R,(t*np.arccosh(np.maximum(t,R)/R)-np.sqrt(np.maximum(t*t-R*R,0)))/(2*np.pi),0)
dDd=lambda t: np.where(t>R,np.arccosh(np.maximum(t,R)/R)/(2*np.pi),0)
ramp=lambda t: np.clip(np.log(np.maximum(t,R)/R)/np.log(25),0,1)
dramp=lambda t: np.where((t>R)&(t<Tr),1/(t*np.log(25)),0.0)
Nt=lambda t: Ns(t)-Dd(t)-0.875*ramp(t); dNt=lambda t: dNs(t)-dDd(t)-0.875*dramp(t)
locked=Z[Z<R];k0=len(locked);kmax=int(Nt(np.array([Tc*R]))[0])
k=np.arange(k0+1,kmax+1,dtype=float);q=(k-0.5)*np.pi/h
for _ in range(60):
    st=(Nt(q)-(k-0.5))/dNt(q);q=q-st
    if np.max(np.abs(st))<1e-10*q.max():break
Z.tofile('_Z.bin');q.tofile('_q.bin')
print(f"lam={lam} R={R:.1f} R^(1/3)={R**(1/3):.1f} targets={len(q)} (to {Tc}R)",flush=True)
subprocess.run(['./beam','_Z.bin','_q.bin',repr(float(locked[-1])),repr(float(np.pi/(4*h))),B,sys.argv[4] if len(sys.argv)>4 else '3'])
