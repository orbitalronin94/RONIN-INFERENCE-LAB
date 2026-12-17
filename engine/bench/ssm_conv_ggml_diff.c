#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
extern int32_t ronin_ssm_conv_window_ffi(const float *, const float *, size_t, size_t, float *);
int main(void) {
    ggml_cpu_init();
    const int channels=7, kernel=4, n=channels*kernel;
    struct ggml_init_params p={.mem_size=1<<20,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(p);
    struct ggml_tensor *sx=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,kernel,channels);
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,kernel,channels);
    float *x=ggml_get_data_f32(sx), *wd=ggml_get_data_f32(w);
    for(int i=0;i<n;i++){ x[i]=sinf(i*0.17f)*0.7f; wd[i]=cosf(i*0.11f)*0.4f; }
    struct ggml_tensor *out=ggml_ssm_conv(ctx,sx,w);
    struct ggml_cgraph *g=ggml_new_graph(ctx); ggml_build_forward_expand(g,out);
    if(ggml_graph_compute_with_ctx(ctx,g,1)!=GGML_STATUS_SUCCESS) return 2;
    float ronin[channels];
    int rc=ronin_ssm_conv_window_ffi(x,wd,channels,kernel,ronin);
    if(rc) return 3;
    const float *ref=ggml_get_data_f32(out); float err=0;
    for(int i=0;i<channels;i++){float e=fabsf(ronin[i]-ref[i]);if(e>err)err=e;}
    printf("benchmark=ssm_conv_window_compiled_ggml_diff\nmax_abs_error=%.9g\n",err);
    puts(err<=1e-7f?"parity=PASS":"parity=FAIL");
    ggml_free(ctx); return err<=1e-7f?0:1;
}
