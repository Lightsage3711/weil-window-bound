# Full weight build at lambda with look-ahead (beam) selection and sep = delta_R/2
import numpy as np, json, sys, heapq
exec(open('lookahead.py').read().split("for lam in")[0])
lam=float(sys.argv[1]); Tc=float(sys.argv[2])
R,h,locked,q=targets(lam,Tc); c=R/2
dR=np.diff(locked).min(); sep=dR/2
# beam with parent pointers
layers=[]; states=[(0.0,0.0,0.0,locked[-1],0.0,-1,-1.0)]
for qk in q:
    new={}
    for si,(rm,au,U,l,Dm,par,x0) in enumerate(states):
        for x in cands(qk,l,sep,2):
            d=x-qk; U2=U+d; key=(round(x,9),round(U2,3))
            s=(max(rm,abs(U2)),abs(U2),U2,x,max(Dm,abs(d)),si,x)
            if key not in new or s<new[key]: new[key]=s
    states=heapq.nsmallest(200,new.values()); layers.append(states)
best=min(range(len(states)),key=lambda i: states[i]); path=[]
for L in range(len(layers)-1,-1,-1):
    s=layers[L][best]; path.append(s[6]); best=s[5]
chosen=np.array(path[::-1]); Lam=np.concatenate([locked,chosen]); K=len(Lam)
mu=(np.arange(1,K+1)-0.5)*np.pi/h; delta=np.diff(Lam).min(); y=delta
U=np.cumsum(chosen-q)
def logPhi(xs):
    z=xs+1j*y; out=np.empty(len(xs))
    for i in range(0,len(xs),300):
        zz=z[i:i+300,None]
        out[i:i+300]=np.sum(np.log(np.abs(1-zz**2/Lam**2))-np.log(np.abs(1-zz**2/mu**2)),axis=1)+np.log(np.abs(np.cos(h*z[i:i+300])))
    return out
L4=Lam[Lam<4*R]
pts=np.concatenate([L4,(L4[1:]+L4[:-1])/2,(3*L4[1:]+L4[:-1])/4,(L4[1:]+3*L4[:-1])/4,np.linspace(0,30,601),R*np.geomspace(4,Tc/R/2,150)])
lp=logPhi(pts); ax=np.abs(pts); u=np.minimum(ax/R,1); tt=np.arccos(u); P=np.where(ax<R,-c*(1-(np.sin(tt)-tt*np.cos(tt))),-c)
dev=lp-P; lsup=2*lp.max(); linf=2*lp.min(); ds=delta*h/np.pi
print(f"lam={lam}: sep={sep:.3f}, delta={delta:.3f}, max|U|={np.abs(U).max():.2f}, D={np.abs(chosen-q).max():.2f}")
print(f"  max deviation {dev.max():.2f} at {pts[np.argmax(dev)]/R:.2f}R; inf w at {pts[np.argmin(lp)]/R:.3f}R; log(sup/inf)-2c={lsup-linf-2*c:+.2f}")
print(f"  IMPLIED ln eps_zeta >= {np.log(2*h)-np.log(7*ds)-8*np.pi-(lsup-linf):.1f}  (-2c={-2*c:.1f}; greedy rule gave -622.2; true -581.0)")
