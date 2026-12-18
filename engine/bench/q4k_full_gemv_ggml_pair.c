#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int32_t ronin_q4k_gemv_ffi(const uint8_t *, size_t, size_t, const float *, float *);\nextern int32_t ronin_q4k_gemv_parallel_ffi(const uint8_t *, size_t, size_t, const float *, float *, size_t);
static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return (double)ts.tv_sec*1.0e9+(double)ts.tv_nsec;
}
static int read_exact(const char *p,void *dst,size_t n) {
    FILE *f=fopen(p,"rb"); if(!f){perror(p);return 0;}
    size_t got=fread(dst,1,n,f); int ok=got==n&&fgetc(f)==EOF; fclose(f); return ok;
}
static double median(double *v,int n) {
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(v[j]<v[i]){double t=v[i];v[i]=v[j];v[j]=t;}
    return v[n/2];
}
static float max_error(const float *a,const float *b,size_t n) {
    float m=0;for(size_t i=0;i<n;i++){float e=fabsf(a[i]-b[i]);if(e>m)m=e;}return m;
}
int main(int argc,char **argv) {
    ggml_cpu_init();
    if(argc!=5){fprintf(stderr,"usage: %s matrix.bin input.f32 K ROWS\n",argv[0]);return 64;}
    size_t k=strtoull(argv[3],NULL,10), rows=strtoull(argv[4],NULL,10);
    if(!k||!rows||k%256)return 65;
    size_t matrix_bytes=rows*(k/256)*144;
    uint8_t *matrix=malloc(matrix_bytes);float *input=malloc(k*sizeof(float));
    float *ronin=malloc(rows*sizeof(float)),*reference=malloc(rows*sizeof(float));
    if(!matrix||!input||!ronin||!reference)return 70;
    if(!read_exact(argv[1],matrix,matrix_bytes)||!read_exact(argv[2],input,k*sizeof(float)))return 66;
    int rc=ronin_q4k_gemv_parallel_ffi(matrix,k,rows,input,ronin,4);
    if(rc){fprintf(stderr,"Ronin GEMV status=%d\n",rc);return 2;}

    struct ggml_init_params params={.mem_size=(size_t)1024*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(params);
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,(int64_t)k,(int64_t)rows);
    struct ggml_tensor *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,(int64_t)k,1);
    memcpy(ggml_get_data(w),matrix,matrix_bytes);
    memcpy(ggml_get_data(x),input,k*sizeof(float));
    struct ggml_tensor *y=ggml_mul_mat(ctx,w,x);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    if(ggml_graph_compute_with_ctx(ctx,graph,4)!=GGML_STATUS_SUCCESS){fprintf(stderr,"GGML graph failed\n");return 3;}
    memcpy(reference,ggml_get_data_f32(y),rows*sizeof(float));
    float err=max_error(ronin,reference,rows);
    float maxv=0;for(size_t i=0;i<rows;i++)if(fabsf(reference[i])>maxv)maxv=fabsf(reference[i]);
    float tolerance=5e-4f*fmaxf(maxv,1.0f);
    printf("benchmark=full_q4k_matrix_vector_projection\ninput_features=%zu\noutput_features=%zu\n",k,rows);
    printf("max_absolute_error=%.9g\ntolerance=%.9g\n",err,tolerance);
    if(!isfinite(err)||err>tolerance){puts("parity=FAIL");return 4;}
    puts("parity=PASS");

    const int reps=15, iterations=8; double gt[15],rt[15]; volatile float sink=0.0f;
    for(int warm=0;warm<1;warm++){if(ggml_graph_compute_with_ctx(ctx,graph,4)!=GGML_STATUS_SUCCESS)return 5;rc=ronin_q4k_gemv_parallel_ffi(matrix,k,rows,input,ronin,4);if(rc)return 6;}
    for(int rep=0;rep<reps;rep++)for(int arm=0;arm<2;arm++){
        int which=(rep+arm)%2; double start=now_ns();
        for(int it=0;it<iterations;it++){
            if(which==0){if(ggml_graph_compute_with_ctx(ctx,graph,4)!=GGML_STATUS_SUCCESS)return 7;sink+=ggml_get_data_f32(y)[rep%rows];}
            else {rc=ronin_q4k_gemv_parallel_ffi(matrix,k,rows,input,ronin,4);if(rc)return 8;sink+=ronin[rep%rows];}
        }
        double ns=(now_ns()-start)/iterations;
        if(which==0)gt[rep]=ns;else rt[rep]=ns;
    }
    double gm=median(gt,reps),rm=median(rt,reps);
    printf("ggml_full_projection_median_ns=%.3f\nronin_full_projection_median_ns=%.3f\n",gm,rm);
    printf("speedup_ronin_over_ggml_full_projection=%.6f\ntiming_sink=%.9g\n",gm/rm,(float)sink);
    ggml_free(ctx);free(matrix);free(input);free(ronin);free(reference);return 0;
}
