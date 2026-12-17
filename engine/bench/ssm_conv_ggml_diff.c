#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern int32_t ronin_ssm_conv_window_ffi(const float *, const float *, size_t, size_t, float *);
extern int32_t ronin_ssm_conv_sequence_ffi(float *, const float *, const float *, size_t, size_t, size_t, float *);

int main(void) {
    ggml_cpu_init();
    const int channels=7, kernel=4, tokens=3, temporal=kernel-1+tokens;
    const int n=channels*kernel;
    struct ggml_init_params p={.mem_size=1<<20,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(p);
    struct ggml_tensor *sx=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,temporal,channels);
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,kernel,channels);
    float *x=ggml_get_data_f32(sx), *wd=ggml_get_data_f32(w);
    for(int c=0;c<channels;c++) {
        for(int t=0;t<temporal;t++) x[c*temporal+t]=sinf((c*11+t)*0.17f)*0.7f;
        for(int k=0;k<kernel;k++) wd[c*kernel+k]=cosf((c*7+k)*0.11f)*0.4f;
    }
    struct ggml_tensor *out=ggml_ssm_conv(ctx,sx,w);
    struct ggml_cgraph *g=ggml_new_graph(ctx); ggml_build_forward_expand(g,out);
    if(ggml_graph_compute_with_ctx(ctx,g,1)!=GGML_STATUS_SUCCESS) return 2;
    const float *ref=ggml_get_data_f32(out);

    float window_in[channels*kernel], window_out[channels];
    for(int c=0;c<channels;c++) for(int k=0;k<kernel;k++) window_in[c*kernel+k]=x[c*temporal+k];
    if(ronin_ssm_conv_window_ffi(window_in,wd,channels,kernel,window_out)) return 3;
    float window_err=0;
    for(int c=0;c<channels;c++) { float e=fabsf(window_out[c]-ref[c]); if(e>window_err)window_err=e; }

    float history[channels*(kernel-1)], input[channels*tokens], seq_out[channels*tokens];
    for(int c=0;c<channels;c++) {
        for(int t=0;t<kernel-1;t++) history[c*(kernel-1)+t]=x[c*temporal+t];
        for(int t=0;t<tokens;t++) input[c*tokens+t]=x[c*temporal+(kernel-1)+t];
    }
    if(ronin_ssm_conv_sequence_ffi(history,input,wd,channels,kernel,tokens,seq_out)) return 4;
    float seq_err=0;
    for(int t=0;t<tokens;t++) for(int c=0;c<channels;c++) {
        float e=fabsf(seq_out[c*tokens+t]-ref[t*channels+c]); if(e>seq_err)seq_err=e;
    }
    float state_err=0;
    for(int c=0;c<channels;c++) for(int t=0;t<kernel-1;t++) {
        float e=fabsf(history[c*(kernel-1)+t]-x[c*temporal+tokens+t]); if(e>state_err)state_err=e;
    }
    printf("benchmark=ssm_conv_streaming_compiled_ggml_diff\nwindow_max_abs_error=%.9g\nsequence_max_abs_error=%.9g\nstate_max_abs_error=%.9g\n",window_err,seq_err,state_err);
    int ok=window_err<=2e-7f && seq_err<=2e-7f && state_err==0.0f;
    puts(ok?"parity=PASS":"parity=FAIL");
    ggml_free(ctx); return ok?0:1;
}
