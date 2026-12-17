# Bounds after referee 8: sharper written-out B3, full T4(b) (near-node count, log|t+z| and -2log t parts), budget 1.5
import mpmath as mp, sys
mp.mp.dps=30
p1=mp.mpf('14.5179')
def total(lam):
    lam=mp.mpf(lam); h=mp.log(lam); c=2*mp.pi*lam**2; R=2*c; y=mp.pi/(4*h); L=mp.log(c)
    s=lambda t: 2*mp.pi/mp.log(t/(2*mp.pi))
    per=max(mp.mpf('1.1')*mp.pi/h, s(R)*mp.mpf('1.05'))
    rho=h/mp.pi+mp.mpf('0.12')
    Sinf=3*s(p1)/8; m=min(mp.pi/h,s(R))
    B1=mp.pi/4+(y/2)*(mp.log(R/y)+mp.mpf('1.8'))
    B2f=mp.mpf(7)/8*(2*mp.log(50*R/p1)+mp.mpf('2.3'))+mp.mpf('0.1')
    B2n=(p1/mp.pi)*(1+mp.log(2*mp.pi*mp.e/p1))+2*mp.log(p1/y)+mp.mpf('1.1')
    B3=mp.log(mp.sqrt(m**2+y**2)/y)+4*Sinf/m+9*Sinf/p1+max(mp.mpf('0.5'),Sinf/m)
    nnear=mp.floor(4*per*rho)+1
    B4n=nnear*mp.log(3*per/y)
    B4s=mp.mpf('1.05')*s(R)*rho*(mp.log(2)+2*mp.log(4))+mp.mpf('0.2')
    Bb=max(mp.mpf('1.01')*(s(max(R,x/2))+s(x))*rho*(mp.log(x*rho)+1) for x in [R*mp.mpf(10)**(k/mp.mpf(20)) for k in range(0,400)])
    tot=B1+B2f+B2n+B3+B4n+B4s+mp.mpf('1.5')+Bb
    return tot,L,h,dict(B1=B1,B2f=B2f,B2n=B2n,B3=B3,B4n=B4n,nnear=nnear,B4s=B4s,Bb=Bb)
A=mp.mpf(sys.argv[1]) if len(sys.argv)>1 else mp.mpf(7)
worst=(1e9,None)
for e in [mp.log10(3)]+[x/8 for x in range(4,801)]:
    tot,L,h,_=total(mp.mpf(10)**e); C1=A*L+8*mp.log(h)+60
    if C1-tot<worst[0]: worst=(C1-tot,float(e))
for lam in (3,5,7,10,16,100):
    tot,L,h,d=total(lam); C1=A*L+8*mp.log(h)+60
    print(lam, f"total={float(tot):.1f} C1={float(C1):.1f}", {k:round(float(v),2) for k,v in d.items()})
print("A=",A,"min margin",round(float(worst[0]),2),"at 10^",round(worst[1],2))
for e in (100,1000,10000):
    tot,L,h,_=total(mp.mpf(10)**e); print(f"lam=10^{e}: total/log c = {float(tot/L):.3f}")
