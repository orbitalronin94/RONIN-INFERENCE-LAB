#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

extern int32_t ronin_gated_delta_net_sequence_ffi(
    const float *, const float *, const float *, const float *, const float *,
    float *, size_t, size_t, size_t, size_t, size_t, float *);

static float sample(int i, float a, float b) {
    return sinf((float)i*a)*0.4f + cosf((float)i*b)*0.15f;
}
static float max_error(const float *a,const float *b,int n) {
    float m=0.0f;
    for(int i=0;i<n;i++){float e=fabsf(a[i]-b[i]);if(e>m)m=e;}
    return m;
}
int main(void) {
    ggml_cpu_init();
    const int d=8, hk=2, hv=4, nt=3, gate_width=1;
    const int qn=nt*hk*d, vn=nt*hv*d, gn=nt*hv, sn=hv*d*d;
    struct ggml_init_params p={.mem_size=8*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(p);
    struct ggml_tensor *q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,hk,nt,1);
    struct ggml_tensor *k=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,hk,nt,1);
    struct ggml_tensor *v=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,hv,nt,1);
    struct ggml_tensor *g=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,gate_width,hv,nt,1);
    struct ggml_tensor *b=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,1,hv,nt,1);
    struct ggml_tensor *s=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,d,hv,1);
    float *qd=ggml_get_data_f32(q),*kd=ggml_get_data_f32(k),*vd=ggml_get_data_f32(v);
    float *gd=ggml_get_data_f32(g),*bd=ggml_get_data_f32(b),*sd=ggml_get_data_f32(s);
    for(int i=0;i<qn;i++){qd[i]=sample(i,0.13f,0.037f);kd[i]=sample(i,0.091f,0.023f);}
    for(int i=0;i<vn;i++)vd[i]=sample(i,0.17f,0.031f);
    for(int i=0;i<gn;i++)gd[i]=-0.01f-0.001f*(i%hv);
    for(int i=0;i<gn;i++)bd[i]=0.55f+0.03f*(i%hv);
    float initial[sn],ronin_state[sn],ronin_out[vn];
    for(int i=0;i<sn;i++)initial[i]=sample(i,0.071f,0.019f)*0.05f;
    memcpy(sd,initial,sizeof(initial));memcpy(ronin_state,initial,sizeof(initial));

    struct ggml_tensor *result=ggml_gated_delta_net_ext(ctx,q,k,v,g,b,s,NULL,NULL,NULL,NULL,false);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,result);
    if(ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS){ggml_free(ctx);return 2;}
    const float *ref=ggml_get_data_f32(result);
    if(ggml_nelements(result)<vn+sn){fprintf(stderr,"unexpected output size=%lld\n",(long long)ggml_nelements(result));ggml_free(ctx);return 3;}
    int rc=ronin_gated_delta_net_sequence_ffi(qd,kd,vd,gd,bd,ronin_state,nt,hk,hv,d,gate_width,ronin_out);
    if(rc){fprintf(stderr,"Ronin sequence FFI status=%d\n",rc);ggml_free(ctx);return 4;}
    float out_err=max_error(ronin_out,ref,vn);
    float state_err=max_error(ronin_state,ref+vn,sn);
    printf("benchmark=gated_delta_net_grouped_multitoken_ggml_diff\noutput_max_abs_error=%.9g\nstate_max_abs_error=%.9g\n",out_err,state_err);
    int ok=out_err<=2e-5f&&state_err<=2e-5f;
    puts(ok?"parity=PASS":"parity=FAIL");ggml_free(ctx);return ok?0:1;
}
