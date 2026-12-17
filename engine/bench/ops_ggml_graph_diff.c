#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern int32_t ronin_rms_norm_ffi(const float *, const float *, float *, size_t, float);
extern int32_t ronin_silu_ffi(const float *, float *, size_t);
extern int32_t ronin_swiglu_ffi(const float *, const float *, float *, size_t);
extern int32_t ronin_residual_add_ffi(const float *, const float *, float *, size_t);

static float sig_a(int i) { return sinf((float)i*0.0137f)*2.1f + cosf((float)i*0.0031f)*0.4f; }
static float sig_b(int i) { return 0.75f + sinf((float)i*0.001f)*0.2f; }
static float sig_c(int i) { return sinf((float)i*0.017f)*3.0f - 0.2f; }
static float sig_d(int i) { return cosf((float)i*0.009f)*1.3f; }
static float sig_e(int i) { return sinf((float)i*0.005f)*0.1f; }
static float max_error(const float *a,const float *b,int n) {
    float m=0.0f; for(int i=0;i<n;++i) { float e=fabsf(a[i]-b[i]); if(e>m)m=e; } return m;
}
int main(void) {
    const int n=2560;
    struct ggml_init_params p={.mem_size=64*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(p); if(!ctx)return 2;
    struct ggml_tensor *x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    struct ggml_tensor *w=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    struct ggml_tensor *g=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    struct ggml_tensor *u=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    struct ggml_tensor *r=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    float *xd=ggml_get_data_f32(x),*wd=ggml_get_data_f32(w),*gd=ggml_get_data_f32(g),*ud=ggml_get_data_f32(u),*rd=ggml_get_data_f32(r);
    for(int i=0;i<n;++i){xd[i]=sig_a(i);wd[i]=sig_b(i);gd[i]=sig_c(i);ud[i]=sig_d(i);rd[i]=sig_e(i);}
    struct ggml_tensor *norm=ggml_mul(ctx,ggml_rms_norm(ctx,x,1.0e-6f),w);
    struct ggml_tensor *silu=ggml_silu(ctx,g);
    struct ggml_tensor *swiglu=ggml_mul(ctx,silu,u);
    struct ggml_tensor *resid=ggml_add(ctx,swiglu,r);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,norm); // norm is an independent branch; explicitly schedule it for evaluation.
    ggml_build_forward_expand(graph,resid);
    enum ggml_status st=ggml_graph_compute_with_ctx(ctx,graph,4);
    if(st!=GGML_STATUS_SUCCESS){fprintf(stderr,"GGML graph status=%d\\n",(int)st);ggml_free(ctx);return 3;}
    float rn[2560],rs[2560],rg[2560],rr[2560];
    if(ronin_rms_norm_ffi(xd,wd,rn,n,1.0e-6f)||ronin_silu_ffi(gd,rs,n)||
       ronin_swiglu_ffi(gd,ud,rg,n)||ronin_residual_add_ffi(ggml_get_data_f32(swiglu),rd,rr,n)){
       ggml_free(ctx);return 4;
    }
    float en=max_error(rn,ggml_get_data_f32(norm),n);
    float es=max_error(rs,ggml_get_data_f32(silu),n);
    float eg=max_error(rg,ggml_get_data_f32(swiglu),n);
    float er=max_error(rr,ggml_get_data_f32(resid),n);
    printf("benchmark=transformer_scalar_ops_compiled_ggml_graph_diff\\n");
    printf("hidden_size=%d\\nrms_norm_max_abs_error=%.9g\\nsilu_max_abs_error=%.9g\\nswiglu_max_abs_error=%.9g\\nresidual_max_abs_error=%.9g\\n",n,en,es,eg,er);
    int fail=en>2.0e-5f||es>2.0e-5f||eg>2.0e-5f||er>2.0e-5f;
    puts(fail?"parity=FAIL":"parity=PASS"); ggml_free(ctx); return fail?1:0;
}
