#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

extern int32_t ronin_q4k_gemv_ffi(const uint8_t *, size_t, size_t, const float *, float *);
_Static_assert(sizeof(block_q4_K)==144,"Q4_K layout mismatch");
_Static_assert(sizeof(block_q8_K)==292,"Q8_K layout mismatch");

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return (double)ts.tv_sec*1.0e9+(double)ts.tv_nsec;
}
static int read_exact(const char *path,void *dst,size_t bytes) {
    FILE *f=fopen(path,"rb"); if(!f){perror(path);return 0;}
    size_t n=fread(dst,1,bytes,f); int ok=n==bytes&&fgetc(f)==EOF; fclose(f); return ok;
}
static double median(double *v,int n) {
    for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(v[j]<v[i]){double t=v[i];v[i]=v[j];v[j]=t;}
    return v[n/2];
}
static void ggml_gemv(const block_q4_K *w,const float *x,block_q8_K *a,float *out,size_t k,size_t rows) {
    const size_t blocks=k/256;
    quantize_row_q8_K_ref(x,a,(int64_t)k);
    for(size_t row=0;row<rows;row++)
        ggml_vec_dot_q4_K_q8_K((int)k,&out[row],0,w+row*blocks,0,a,0,1);
}
int main(int argc,char **argv) {
    ggml_cpu_init();
    if(argc!=5){fprintf(stderr,"usage: %s matrix.bin input.f32 K rows\n",argv[0]);return 64;}
    const size_t k=strtoull(argv[3],NULL,10), rows=strtoull(argv[4],NULL,10);
    if(!k||!rows||k%256)return 65;
    const size_t blocks=k/256, weight_bytes=rows*blocks*sizeof(block_q4_K);
    block_q4_K *weights=malloc(weight_bytes);
    float *input=malloc(k*sizeof(float)),*reference=malloc(rows*sizeof(float)),*ronin=malloc(rows*sizeof(float));
    block_q8_K *activation=malloc(blocks*sizeof(block_q8_K));
    if(!weights||!input||!reference||!ronin||!activation)return 70;
    if(!read_exact(argv[1],weights,weight_bytes)||!read_exact(argv[2],input,k*sizeof(float)))return 66;
    ggml_gemv(weights,input,activation,reference,k,rows);
    int rc=ronin_q4k_gemv_ffi((const uint8_t*)weights,k,rows,input,ronin);
    if(rc){fprintf(stderr,"Ronin GEMV status=%d\n",rc);return 2;}
    float max_abs=0.0f,max_rel=0.0f;
    for(size_t i=0;i<rows;i++){
        float e=fabsf(reference[i]-ronin[i]);
        if(e>max_abs)max_abs=e;
        float rel=e/fmaxf(fabsf(reference[i]),1.0e-20f);if(rel>max_rel)max_rel=rel;
        if(!isfinite(reference[i])||!isfinite(ronin[i])||e>5.0e-5f*fmaxf(fabsf(reference[i]),1.0f)){
            fprintf(stderr,"mismatch row=%zu ggml=%.9g ronin=%.9g abs=%.9g\n",i,reference[i],ronin[i],e);return 3;
        }
    }
    const int reps=21,iterations=3;double gt[reps],rt[reps];volatile float sink=0.0f;
    for(int warm=0;warm<3;warm++){
        ggml_gemv(weights,input,activation,reference,k,rows);
        if(ronin_q4k_gemv_ffi((const uint8_t*)weights,k,rows,input,ronin))return 4;
        sink+=reference[warm%rows]+ronin[warm%rows];
    }
    for(int rep=0;rep<reps;rep++)for(int arm=0;arm<2;arm++){
        int which=(arm+rep)%2;double start=now_ns();
        for(int it=0;it<iterations;it++){
            if(which==0)ggml_gemv(weights,input,activation,reference,k,rows);
            else if(ronin_q4k_gemv_ffi((const uint8_t*)weights,k,rows,input,ronin))return 5;
        }
        double ns=(now_ns()-start)/(double)iterations;
        sink+=which==0?reference[(rep*7)%rows]:ronin[(rep*7)%rows];
        if(which==0)gt[rep]=ns;else rt[rep]=ns;
    }
    double gm=median(gt,reps),rm=median(rt,reps);
    printf("benchmark=full_q4k_matrix_gemv_same_runner\nK=%zu\nrows=%zu\nblocks_per_row=%zu\n",k,rows,blocks);
    printf("ggml_dispatch_median_ns=%.3f\nronin_native_gemv_median_ns=%.3f\n",gm,rm);
    printf("speedup_ronin_over_ggml_dispatch=%.6f\nmax_absolute_error=%.9g\nmax_relative_error=%.9g\n",gm/rm,max_abs,max_rel);
    printf("repetitions=%d\niterations_per_arm=%d\nparity=PASS\nsink=%.9g\n",reps,iterations,(float)sink);
    free(weights);free(input);free(reference);free(ronin);free(activation);return 0;
}
