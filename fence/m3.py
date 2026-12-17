# M3: shift of model term M(z)=∫ log|1-z^2/t^2| sigma(t) dt, sigma=rho_model-h/pi, from real x to x+iy; compare with bound (y/2)log(R/max(|x|,y)) + y*C
import numpy as np
from scipy.integrate import quad
for lam in (3,7,10):
    h=np.log(lam); R=4*np.pi*lam**2; c=R/2
    y=np.pi/(3*h)
    sig=lambda t: np.log(t/(2*np.pi))/(2*np.pi)-h/np.pi-(np.arccosh(t/R)/(2*np.pi) if t>R else 0.0)
    # dM/deta = ∫ [eta/((t-x)^2+eta^2)+eta/((t+x)^2+eta^2)] sigma(t) dt
    def dM(x,eta):
        f=lambda t: (eta/((t-x)**2+eta**2)+eta/((t+x)**2+eta**2))*sig(t)
        pts=sorted(set([1e-12,abs(x)-5*eta if abs(x)>5*eta else 1e-6,abs(x),abs(x)+5*eta,R,2*R]))
        s=0; 
        for a,b in zip(pts[:-1],pts[1:]): s+=quad(f,a,b,limit=400)[0]
        s+=quad(f,pts[-1],np.inf,limit=400)[0]
        return s
    out=[]
    for x in (0.0,0.5,5.0,0.3*R,0.9*R,R,1.1*R,3*R,30*R):
        etas=np.linspace(1e-4,y,9); vals=[dM(x,e) for e in etas]
        shift=np.trapezoid(vals,etas)
        bound=(y/2)*np.log(R/max(abs(x),y))
        out.append(f"x={x/R:6.3f}R shift={shift:+.3f} (y/2)log(R/max(x,y))={max(bound,0):.3f}")
    print(f"lam={lam} y={y:.3f}"); print("\n".join("  "+o for o in out))
