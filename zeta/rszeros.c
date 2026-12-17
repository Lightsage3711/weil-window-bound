// Zeta zeros on (a, b] via Riemann-Siegel Z(t) (main sum + C0 correction), sign-change scan + Illinois refine.
// usage: rszeros a b out.bin
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double DIV=16;
static double *lnn,*isq; static int NMAX;
static double theta(double t){return t/2*log(t/(2*M_PI))-t/2-M_PI/8+1/(48*t)+7/(5760*t*t*t);}
static double Z(double t){
  double tau=t/(2*M_PI), s=sqrt(tau); int N=(int)floor(s); double th=theta(t), sum=0;
  for(int n=1;n<=N;n++) sum+=cos(th-t*lnn[n])*isq[n];
  double p=s-N, C0=cos(2*M_PI*(p*p-p-1.0/16))/cos(2*M_PI*p);
  if(fabs(cos(2*M_PI*p))<1e-6){ double e=1e-5; double pa=p+e,pb=p-e;
    C0=0.5*(cos(2*M_PI*(pa*pa-pa-1.0/16))/cos(2*M_PI*pa)+cos(2*M_PI*(pb*pb-pb-1.0/16))/cos(2*M_PI*pb)); }
  return 2*sum+((N-1)%2?-1:1)*pow(tau,-0.25)*C0;
}
int main(int argc,char**argv){
  double a=atof(argv[1]), b=atof(argv[2]); if(argc>4) DIV=atof(argv[4]); FILE*f=fopen(argv[3],"wb");
  NMAX=(int)sqrt(b/(2*M_PI))+3; lnn=malloc(sizeof(double)*(NMAX+1)); isq=malloc(sizeof(double)*(NMAX+1));
  for(int n=1;n<=NMAX;n++){lnn[n]=log(n);isq[n]=1/sqrt(n);}
  double t=a, zt=Z(t); long cnt=0;
  while(t<b){
    double step=2*M_PI/log(t/(2*M_PI))/DIV; double t2=t+step; if(t2>b)t2=b; double z2=Z(t2);
    if((zt<0)!=(z2<0)){ double lo=t,hi=t2,flo=zt,fhi=z2; int side=0;
      for(int it=0;it<60 && hi-lo>1e-11;it++){ double m=(lo*fhi-hi*flo)/(fhi-flo); double fm=Z(m);
        if((fm<0)==(flo<0)){lo=m;flo=fm; if(side==-1)fhi/=2; side=-1;} else {hi=m;fhi=fm; if(side==1)flo/=2; side=1;} }
      double r=0.5*(lo+hi); fwrite(&r,8,1,f); cnt++; }
    t=t2; zt=z2;
  }
  fclose(f); fprintf(stderr,"%ld zeros in (%g,%g]\n",cnt,a,b); return 0;
}
