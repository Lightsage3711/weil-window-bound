# Decompose log|Phi(x+iy)| - P(x) into T1 (model), T2 (E0 smooth offset), T34 (sawtooth+pairing) and compare with explicit bounds.
import sys, numpy as np
from scipy.integrate import quad
lam=float(sys.argv[1]); a=0.875; Tend_R=float(sys.argv[2])
src=open("ext.py").read().split("def logPhi")[0].replace("lam=float(sys.argv[1]); a=float(sys.argv[2]); Tend_R=float(sys.argv[3])","")
exec(src)
yv=np.pi/(4*h)
assert y>=yv, (y,yv)
y=yv
p1=fence[0]
Nmodel=lambda t: t/(2*np.pi)*np.log(t/(2*np.pi*np.e))-Dd(np.array([t]))[0]
def E0(t):
    if t<p1: return -Nmodel(t)
    return Nt(np.array([t]))[0]-Nmodel(t)
def fp(t,z): # d/dt log|1-z^2/t^2|
    return np.real(1/(t-z)+1/(t+z))-2/t
def logPhi(z):
    return np.sum(np.log(np.abs(1-z**2/Lam**2))-np.log(np.abs(1-z**2/mu**2)))+np.log(abs(np.cos(h*z)))
def model(z,x):
    # ∫ f dN_model = ∫ f rho_model dt ; rho_model = log(t/2pi)/2pi - 1_{t>R} arccosh(t/R)/2pi
    rho=lambda t: np.log(t/(2*np.pi))/(2*np.pi)-(np.arccosh(t/R)/(2*np.pi) if t>R else 0.0)
    f=lambda t: np.log(abs(1-z**2/t**2))*rho(t)
    br=sorted(set([1e-9,max(abs(x)-3,1e-6),abs(x)+1e-9,abs(x)+3,R,4*R,40*R]))
    s=sum(quad(f,u,v,limit=500,points=None)[0] for u,v in zip(br[:-1],br[1:]))
    s+=quad(f,br[-1],np.inf,limit=500)[0]
    return s
def T2(z,x):
    g=lambda t: -E0(t)*fp(t,z)
    br=sorted(set([1e-9,p1-1e-9,p1+1e-9,max(abs(x)-3,1e-6),abs(x),abs(x)+3,R,25*R]))
    s=sum(quad(g,u,v,limit=500)[0] for u,v in zip(br[:-1],br[1:]))
    s+=quad(g,25*R,np.inf,limit=500)[0]
    return s
mid=(Lam[1:]+Lam[:-1])/2
L=np.log(c)
print(f"lam={lam} c={c:.1f} logc={L:.2f} h={h:.3f} y={y:.3f} p1={p1:.3f}")
for xr in (0,0.05,0.3,0.7,1.0,1.1,2,5,14,30,100):
    x=xr*R
    if x>0: x=mid[np.argmin(np.abs(mid-x))]
    z=x+1j*y
    u=min(abs(x)/R,1); tt=np.arccos(u); P=-c*(1-(np.sin(tt)-tt*np.cos(tt))) if abs(x)<R else -c
    tot=logPhi(z)-P; m=model(z,x)-P; e0=T2(z,x)
    print(f" x={x/R:7.3f}R dev={tot:+7.2f}  T1={m:+6.2f}  T2={e0:+6.2f}  T34={tot-m-e0:+6.2f}")
