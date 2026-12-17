#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern float ronin_q4k_row_dot_q8k_ffi(const uint8_t *, const uint8_t *, size_t);
extern uint8_t ronin_q4k_simd_kind_ffi(void);
_Static_assert(sizeof(block_q4_K) == 144, "Q4_K layout mismatch");
_Static_assert(sizeof(block_q8_K) == 292, "Q8_K layout mismatch");

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
}
static int read_exact(const char *path, void *dst, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    size_t n = fread(dst, 1, bytes, f);
    int ok = n == bytes && fgetc(f) == EOF;
    fclose(f);
    return ok;
}
static double median(double *v, int n) {
    for (int i=0;i<n;i++) for (int j=i+1;j<n;j++) if(v[j]<v[i]) { double t=v[i];v[i]=v[j];v[j]=t; }
    return v[n/2];
}
int main(int argc, char **argv) {
    // quants.c uses the CPU FP16 lookup table; initialize it exactly as the
    // upstream runtime does before invoking the generic scalar dot oracle.
    ggml_cpu_init();
    if (argc != 4) { fprintf(stderr,"usage: %s q4k-row.bin input.f32 input_features\n",argv[0]); return 64; }
    size_t k=(size_t)strtoull(argv[3],NULL,10);
    if (!k || k%256) return 65;
    size_t blocks=k/256, wb=blocks*sizeof(block_q4_K), ab=blocks*sizeof(block_q8_K);
    block_q4_K *w=malloc(wb); float *x=malloc(k*sizeof(float)); block_q8_K *a=malloc(ab);
    if(!w||!x||!a) return 70;
    if(!read_exact(argv[1],w,wb)||!read_exact(argv[2],x,k*sizeof(float))) return 66;
    quantize_row_q8_K_ref(x,a,(int64_t)k);
    fprintf(stderr,"input0=%.9g q4_d=%u q4_dmin=%u q4_q0=%u q8_d=%.9g q8_q0=%d q8_bsum0=%d\n",
        x[0], (unsigned)w[0].d, (unsigned)w[0].dmin, (unsigned)w[0].qs[0],
        a[0].d, (int)a[0].qs[0], (int)a[0].bsums[0]);
    float ggml=0, ggml_generic=0;
    float ronin=ronin_q4k_row_dot_q8k_ffi((const uint8_t*)w,(const uint8_t*)a,blocks);
    ggml_vec_dot_q4_K_q8_K((int)k,&ggml,0,w,0,a,0,1);
    ggml_vec_dot_q4_K_q8_K_generic((int)k,&ggml_generic,0,w,0,a,0,1);
    float error=fabsf(ggml_generic-ronin),tol=5.0e-5f*fmaxf(fabsf(ggml_generic),1.0f);
    fprintf(stderr,"diagnostic ggml_optimized=%.9g ggml_generic=%.9g ronin=%.9g\n",ggml,ggml_generic,ronin);
    if(!isfinite(ggml_generic)||!isfinite(ronin)||error>tol) {
        fprintf(stderr,"generic parity failed ggml=%.9g ronin=%.9g abs=%.9g tol=%.9g\n",ggml_generic,ronin,error,tol); return 2;
    }
    const int reps=21,iterations=2000;
    double gt[reps],ot[reps],rt[reps]; volatile float sink=0;
    for(int warm=0;warm<100;warm++) {
        ggml_vec_dot_q4_K_q8_K_generic((int)k,&ggml_generic,0,w,0,a,0,1);
        ggml_vec_dot_q4_K_q8_K((int)k,&ggml,0,w,0,a,0,1);
        ronin=ronin_q4k_row_dot_q8k_ffi((const uint8_t*)w,(const uint8_t*)a,blocks);
        sink+=ggml_generic+ggml+ronin;
    }
    for(int rep=0;rep<reps;rep++) {
        // Rotate the first arm to reduce systematic order/cache bias.
        for(int arm=0;arm<3;arm++) {
            int which=(arm+rep)%3; // 0=generic, 1=upstream dispatch, 2=Ronin
            float accumulator=0.0f;
            double start=now_ns();
            for(int i=0;i<iterations;i++) {
                float value;
                if(which==0) ggml_vec_dot_q4_K_q8_K_generic((int)k,&value,0,w,0,a,0,1);
                else if(which==1) ggml_vec_dot_q4_K_q8_K((int)k,&value,0,w,0,a,0,1);
                else value=ronin_q4k_row_dot_q8k_ffi((const uint8_t*)w,(const uint8_t*)a,blocks);
                accumulator+=value;
            }
            double ns=(now_ns()-start)/(double)iterations;
            sink+=accumulator;
            if(which==0) gt[rep]=ns;
            else if(which==1) ot[rep]=ns;
            else rt[rep]=ns;
        }
    }
    double gm=median(gt,reps),om=median(ot,reps),rm=median(rt,reps);
    printf("benchmark=single_real_q4k_row_gemv_kernel_only\n");
    printf("ronin_simd_kind=%u\n",(unsigned)ronin_q4k_simd_kind_ffi());
    printf("reference_generic=compiled_pinned_ggml_vec_dot_q4_K_q8_K_generic\n");
    printf("reference_upstream_dispatch=compiled_pinned_ggml_vec_dot_q4_K_q8_K\n");
    printf("upstream_commit=756aea708a097e27c1aa437c4f1a2059c592ab8a\n");
    printf("input_features=%zu\nq4k_blocks=%zu\nrepetitions=%d\niterations_per_arm_per_repetition=%d\n",k,blocks,reps,iterations);
    printf("ggml_generic_median_ns=%.3f\nggml_dispatch_median_ns=%.3f\nronin_median_ns=%.3f\n",gm,om,rm);
    printf("speedup_ronin_over_generic=%.6f\nspeedup_ronin_over_ggml_dispatch=%.6f\n",gm/rm,om/rm);
    printf("absolute_output_error=%.9g\nparity=PASS\nsink=%.9g\n",error,(float)sink);
    return 0;
}