// log|Phi(x+iy)| = sum_j log|1-z^2/Lam_j^2| - log|1-z^2/mu_j^2|  + log|cos(h z)|
// usage: logphi Lam.bin mu.bin pts.bin y h out.bin
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
static double* rd(const char*f,long*n){FILE*F=fopen(f,"rb");fseek(F,0,SEEK_END);*n=ftell(F)/8;rewind(F);double*a=malloc(*n*8);fread(a,8,*n,F);fclose(F);return a;}
int main(int argc,char**argv){
  long K,K2,P; double*L=rd(argv[1],&K),*M=rd(argv[2],&K2),*X=rd(argv[3],&P); double y=atof(argv[4]),h=atof(argv[5]);
  double *iL2=malloc(K*8),*iM2=malloc(K*8); for(long j=0;j<K;j++){iL2[j]=1/(L[j]*L[j]);iM2[j]=1/(M[j]*M[j]);}
  double*out=malloc(P*8);
  #pragma omp parallel for schedule(dynamic,64)
  for(long i=0;i<P;i++){
    double complex z=X[i]+I*y; double complex z2=z*z; double zr=creal(z2), zi=cimag(z2);
    double acc=0, prod=1; int c=0;
    for(long j=0;j<K;j++){
      double ar=1-zr*iL2[j], ai=-zi*iL2[j], br=1-zr*iM2[j], bi=-zi*iM2[j];
      prod*= (ar*ar+ai*ai)/(br*br+bi*bi);
      if(++c==16){acc+=log(prod);prod=1;c=0;}
    }
    acc+=log(prod);
    out[i]=0.5*acc+log(cabs(ccos(h*z)));
  }
  FILE*F=fopen(argv[6],"wb");fwrite(out,8,P,F);fclose(F);return 0;
}
