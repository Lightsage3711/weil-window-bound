/* Fast assembly of the per-mode sums for the CCM Weil-form Galerkin matrix (replaces fast2.Gsum for the
   archimedean quadrature nodes and the prime nodes).  MPFR, OpenMP over nodes.
   stdin:  prec K nseg  h_string  ngl  then ngl lines "x w" (Gauss-Legendre on [-1,1])  then nprime lines "n p" (prime powers n=p^a <= lambda^2), terminated by "0 0"
   stdout: c0, S0, then K lines "T_i D_i" (i=0..K-1; T_0=D_0=0) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpfr.h>
#include <omp.h>
#define RND MPFR_RNDN
static char buf[1<<16];
static void rd(mpfr_t x){ if(scanf("%65535s",buf)!=1){fprintf(stderr,"read\n");exit(1);} mpfr_set_str(x,buf,10,RND); }
int main(){
  long prec; int K,nseg,ngl;
  if(scanf("%ld %d %d",&prec,&K,&nseg)!=3) return 1;
  mpfr_set_default_prec(prec);
  mpfr_t h,L,k1; mpfr_inits(h,L,k1,(mpfr_ptr)0); rd(h); mpfr_mul_ui(L,h,2,RND);
  mpfr_const_pi(k1,RND); mpfr_div(k1,k1,h,RND);              /* k_i = pi i / h */
  if(scanf("%d",&ngl)!=1) return 1;
  mpfr_t *gx=malloc(ngl*sizeof(mpfr_t)),*gw=malloc(ngl*sizeof(mpfr_t));
  for(int j=0;j<ngl;j++){ mpfr_init(gx[j]); mpfr_init(gw[j]); rd(gx[j]); rd(gw[j]); }
  /* prime nodes */
  int np=0,cap=4096; long *pn=malloc(cap*sizeof(long)),*pp=malloc(cap*sizeof(long));
  while(1){ long n,p; if(scanf("%ld %ld",&n,&p)!=2) break; if(n==0) break; pn[np]=n; pp[np]=p; np++; }
  long nq=(long)nseg*ngl, ntot=nq+np;
  int nth=omp_get_max_threads();
  mpfr_t *Tt=malloc((size_t)nth*K*sizeof(mpfr_t)),*Dt=malloc((size_t)nth*K*sizeof(mpfr_t)),*S0t=malloc(nth*sizeof(mpfr_t)),*c0t=malloc(nth*sizeof(mpfr_t));
  for(int t=0;t<nth;t++){ for(int i=0;i<K;i++){ mpfr_init_set_ui(Tt[(size_t)t*K+i],0,RND); mpfr_init_set_ui(Dt[(size_t)t*K+i],0,RND);} mpfr_init_set_ui(S0t[t],0,RND); mpfr_init_set_ui(c0t[t],0,RND); }
  #pragma omp parallel
  {
    int t=omp_get_thread_num();
    mpfr_t u,W,Wd,a,b,half,tmp,den,e2,c1,s1,c,s,cn,tmp2,x;
    mpfr_set_default_prec(prec); mpfr_inits2(prec,u,W,Wd,a,b,half,tmp,den,e2,c1,s1,c,s,cn,tmp2,x,(mpfr_ptr)0);
    mpfr_t *T=Tt+(size_t)t*K,*D=Dt+(size_t)t*K;
    #pragma omp for schedule(dynamic,64)
    for(long q=0;q<ntot;q++){
      if(q<nq){
        long m=q/ngl; int j=q%ngl;
        mpfr_mul_si(a,L,m,RND); mpfr_div_si(a,a,nseg,RND);
        mpfr_mul_si(b,L,m+1,RND); mpfr_div_si(b,b,nseg,RND);
        mpfr_sub(half,b,a,RND); mpfr_div_ui(half,half,2,RND);        /* (b-a)/2 */
        mpfr_add(u,a,b,RND); mpfr_div_ui(u,u,2,RND); mpfr_fma(u,half,gx[j],u,RND);
        mpfr_mul(x,gw[j],half,RND);                                  /* wu */
        mpfr_mul_si(e2,u,-2,RND); mpfr_exp(e2,e2,RND);               /* e^{-2u} */
        mpfr_ui_sub(den,1,e2,RND);
        mpfr_mul(tmp,x,e2,RND); mpfr_mul_ui(tmp,tmp,2,RND); mpfr_div(tmp,tmp,den,RND); mpfr_add(c0t[t],c0t[t],tmp,RND);
        mpfr_div_si(tmp,u,-2,RND); mpfr_exp(tmp,tmp,RND);            /* e^{-u/2} */
        mpfr_mul(W,x,tmp,RND); mpfr_mul_si(W,W,-2,RND); mpfr_div(W,W,den,RND);
      } else {
        long r=q-nq; mpfr_set_si(u,pn[r],RND); mpfr_log(u,u,RND);
        mpfr_set_si(tmp,pp[r],RND); mpfr_log(tmp,tmp,RND);
        mpfr_set_si(tmp2,pn[r],RND); mpfr_sqrt(tmp2,tmp2,RND);
        mpfr_div(W,tmp,tmp2,RND); mpfr_mul_si(W,W,-2,RND);
      }
      mpfr_mul_ui(tmp,h,2,RND); mpfr_sub(tmp,tmp,u,RND);             /* 2h-u */
      mpfr_mul(Wd,W,tmp,RND); mpfr_add(S0t[t],S0t[t],Wd,RND);
      mpfr_mul(tmp,k1,u,RND); mpfr_sin_cos(s1,c1,tmp,RND);
      mpfr_set(c,c1,RND); mpfr_set(s,s1,RND);
      for(int i=1;i<K;i++){
        mpfr_fma(T[i],W,s,T[i],RND); mpfr_fma(D[i],Wd,c,D[i],RND);
        mpfr_mul(cn,c,c1,RND); mpfr_fms(cn,s,s1,cn,RND); mpfr_neg(cn,cn,RND);   /* c*c1 - s*s1 */
        mpfr_mul(tmp2,s,c1,RND); mpfr_fma(s,c,s1,tmp2,RND);                      /* s*c1 + c*s1 */
        mpfr_set(c,cn,RND);
      }
    }
    mpfr_clears(u,W,Wd,a,b,half,tmp,den,e2,c1,s1,c,s,cn,tmp2,x,(mpfr_ptr)0);
  }
  for(int t=1;t<nth;t++){ mpfr_add(S0t[0],S0t[0],S0t[t],RND); mpfr_add(c0t[0],c0t[0],c0t[t],RND);
    for(int i=0;i<K;i++){ mpfr_add(Tt[i],Tt[i],Tt[(size_t)t*K+i],RND); mpfr_add(Dt[i],Dt[i],Dt[(size_t)t*K+i],RND);} }
  int digs=(int)(prec*0.30103)+10;
  mpfr_out_str(stdout,10,digs,c0t[0],RND); putchar('\n');
  mpfr_out_str(stdout,10,digs,S0t[0],RND); putchar('\n');
  for(int i=0;i<K;i++){ mpfr_out_str(stdout,10,digs,Tt[i],RND); putchar(' '); mpfr_out_str(stdout,10,digs,Dt[i],RND); putchar('\n'); }
  return 0;
}
