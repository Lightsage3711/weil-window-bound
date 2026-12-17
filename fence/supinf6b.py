import sys, numpy as np
exec(open("ext.py").read().split("def logPhi")[0])
import os
if os.environ.get("YOVR"): y=float(os.environ["YOVR"])
def logw_half(x, yy):
    z=x+1j*yy; out=np.empty(len(x))
    for i in range(0,len(x),500):
        zz=z[i:i+500,None]
        out[i:i+500]=np.sum(np.log(np.abs(1-zz**2/Lam**2))-np.log(np.abs(1-zz**2/mu**2)),axis=1)+np.log(np.abs(np.cos(h*z[i:i+500])))
    return out
sel=Lam<6*R; L6=Lam[sel]
pts=np.concatenate([L6,(L6[1:]+L6[:-1])/2,(3*L6[1:]+L6[:-1])/4,(L6[1:]+3*L6[:-1])/4,np.linspace(0,60,1201),-np.linspace(0,3*R,800),R*np.geomspace(6,Tend_R/20,300)])
lp=logw_half(pts,y)
ax=np.abs(pts); u=np.minimum(ax/R,1); tt=np.arccos(u); P=np.where(ax<R,-c*(1-(np.sin(tt)-tt*np.cos(tt))),-c)
dev=lp-P
lsup=2*lp.max(); linf=2*lp.min()
ds=y*h/np.pi
print(f"lam={lam:.0f} a={a} c={c:.1f} logc={np.log(c):.2f} y=delta={y:.3f} K={K}")
print(f"  log sup w={lsup:+.3f} at x={pts[np.argmax(lp)]:.2f}; log inf w={linf:+.3f} at {pts[np.argmin(lp)]/R:.3f}R; log(sup/inf)-2c={lsup-linf-2*c:+.2f}")
print(f"  dev: min {dev.min():+.2f} at {pts[np.argmin(dev)]/R:.2f}R ; max {dev[ax>0.3*R].max():+.2f} at {pts[np.argmax(np.where(ax>0.3*R,dev,-1e9))]/R:.1f}R ; max|dev| over x>=R/2 {np.abs(dev[ax>=R/2]).max():.2f}")
print(f"  implied ln eps >= {np.log(2*h)-np.log(7*ds)-8*np.pi-(lsup-linf):.1f}  (-2c={-2*c:.1f})")
