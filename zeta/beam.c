// beam search over zero choices minimising running max|U|, U = sum (x - q_k); also greedy. usage: beam Z.bin q.bin last sep B wide
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double* rd(const char*f,long*n){FILE*F=fopen(f,"rb");fseek(F,0,SEEK_END);*n=ftell(F)/8;rewind(F);double*a=malloc(*n*8);if(fread(a,8,*n,F)){};fclose(F);return a;}
typedef struct{double rm,au,U,D;long xi;}S;
static int cmp(const void*a,const void*b){const S*x=a,*y=b; if(x->rm!=y->rm)return x->rm<y->rm?-1:1; if(x->au!=y->au)return x->au<y->au?-1:1; if(x->xi!=y->xi) return x->xi<y->xi?-1:1; return 0;}
static long lb(double*Z,long n,double v){long lo=0,hi=n;while(lo<hi){long m=(lo+hi)/2;if(Z[m]<v)lo=m+1;else hi=m;}return lo;}
int main(int c,char**v){long nZ,nq;double*Z=rd(v[1],&nZ),*q=rd(v[2],&nq);double last=atof(v[3]),sep=atof(v[4]);int B=atoi(v[5]),W=atoi(v[6]);
 // greedy
 {double U=0,Um=0,D=0,l=last;long fb=0; for(long k=0;k<nq;k++){long j=lb(Z,nZ,q[k]);double best=0;int have=0;
   for(long jj=j-1;jj<=j;jj++){ if(jj<0||jj>=nZ)continue; double x=Z[jj]; if(x<l+sep)continue; if(!have||fabs(U+x-q[k])<fabs(U+best-q[k])){best=x;have=1;}}
   if(!have){best=Z[lb(Z,nZ,l+sep)];fb++;} U+=best-q[k];l=best;if(fabs(U)>Um)Um=fabs(U);if(fabs(best-q[k])>D)D=fabs(best-q[k]);}
  printf("greedy: max|U|=%.2f maxd=%.2f fallbacks=%ld\n",Um,D,fb);}
 S*cur=malloc(sizeof(S)*B),*nw=malloc(sizeof(S)*B*(2*W+2));int nc=1;cur[0]=(S){0,0,0,0,lb(Z,nZ,last)};
 // xi stores index of last chosen zero; for start use value 'last' explicitly
 double startlast=last;
 for(long k=0;k<nq;k++){int nn=0;long j=lb(Z,nZ,q[k]);
  for(int s=0;s<nc;s++){double l=(k==0)?startlast:Z[cur[s].xi];int any=0;
   for(long jj=j-W;jj<j+W;jj++){if(jj<0||jj>=nZ)continue;double x=Z[jj];if(x<l+sep)continue;any=1;double U2=cur[s].U+x-q[k];
     double rm=fmax(cur[s].rm,fabs(U2));nw[nn++]=(S){rm,fabs(U2),U2,fmax(cur[s].D,fabs(x-q[k])),jj};}
   if(!any){long jj=lb(Z,nZ,l+sep);double x=Z[jj];double U2=cur[s].U+x-q[k];nw[nn++]=(S){fmax(cur[s].rm,fabs(U2)),fabs(U2),U2,fmax(cur[s].D,fabs(x-q[k])),jj};}}
  qsort(nw,nn,sizeof(S),cmp);
  // dedupe same (xi, U within 1e-3)
  int m=0;for(int i=0;i<nn&&m<B;i++){int dup=0;for(int t=0;t<m;t++)if(cur[t].xi==nw[i].xi&&fabs(cur[t].U-nw[i].U)<1e-3){dup=1;break;}if(!dup)cur[m++]=nw[i];}
  nc=m;}
 printf("look-ahead (B=%d): max|U|=%.2f maxd=%.2f\n",B,cur[0].rm,cur[0].D);return 0;}
