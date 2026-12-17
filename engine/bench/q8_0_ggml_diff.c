#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-cpu/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int32_t ronin_q8_0_quantize_ffi(const float *, uint8_t *);
extern float ronin_q8_0_dot_ffi(const uint8_t *, const uint8_t *);
extern float ronin_q8_0_row_dot_ffi(const uint8_t *, const uint8_t *, size_t);
extern uint8_t ronin_q8_0_simd_kind_ffi(void);

_Static_assert(sizeof(block_q8_0) == 34, "Q8_0 block layout mismatch");

static uint32_t rng = 0x9e3779b9u;
static uint32_t next_u32(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec*1.0e9+(double)ts.tv_nsec;
}
static double median(double *v,int n) {
    for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(v[j]<v[i]) {double t=v[i];v[i]=v[j];v[j]=t;}
    return v[n/2];
}

int main(void) {
    ggml_cpu_init();
    const int samples = 4096;
    int quantize_mismatches = 0, dot_mismatches = 0;
    int scale_mismatches = 0, value_mismatches = 0;
    float max_abs_error = 0.0f;

    for (int sample = 0; sample < samples; ++sample) {
        float x[32], y[32];
        for (int i = 0; i < 32; ++i) {
            x[i] = ((int32_t)next_u32() / 2147483648.0f) * 4.0f;
            y[i] = ((int32_t)next_u32() / 2147483648.0f) * 2.0f;
        }
        block_q8_0 gx, gy;
        uint8_t rx[34], ry[34];
        quantize_row_q8_0_generic(x, &gx, 32);
        quantize_row_q8_0_generic(y, &gy, 32);
        if (ronin_q8_0_quantize_ffi(x, rx) || ronin_q8_0_quantize_ffi(y, ry)) return 2;

        const uint16_t rxd = (uint16_t)rx[0] | ((uint16_t)rx[1] << 8);
        const uint16_t ryd = (uint16_t)ry[0] | ((uint16_t)ry[1] << 8);
        const int xscale = gx.d != rxd, yscale = gy.d != ryd;
        if (xscale || yscale) ++scale_mismatches;
        int local_value_diffs = 0;
        for (int j = 0; j < 32; ++j) {
            local_value_diffs += gx.qs[j] != (int8_t)rx[j+2];
            local_value_diffs += gy.qs[j] != (int8_t)ry[j+2];
        }
        value_mismatches += local_value_diffs;
        if (memcmp(&gx, rx, sizeof(gx)) || memcmp(&gy, ry, sizeof(gy))) {
            if (quantize_mismatches < 8) {
                int first_x = -1, first_y = -1;
                for (int j = 0; j < 32; ++j) {
                    if (first_x < 0 && gx.qs[j] != (int8_t)rx[j+2]) first_x = j;
                    if (first_y < 0 && gy.qs[j] != (int8_t)ry[j+2]) first_y = j;
                }
                fprintf(stderr, "Q8_DEBUG sample=%d gx_d=%04x rx_d=%02x%02x first_x=%d x=%.9g gx_q=%d rx_q=%d gy_d=%04x ry_d=%02x%02x first_y=%d y=%.9g gy_q=%d ry_q=%d\n",
                    sample, (unsigned)gx.d, rx[1], rx[0], first_x,
                    first_x >= 0 ? x[first_x] : 0.0, first_x >= 0 ? gx.qs[first_x] : 0, first_x >= 0 ? (int8_t)rx[first_x+2] : 0,
                    (unsigned)gy.d, ry[1], ry[0], first_y,
                    first_y >= 0 ? y[first_y] : 0.0, first_y >= 0 ? gy.qs[first_y] : 0, first_y >= 0 ? (int8_t)ry[first_y+2] : 0);
            }
            ++quantize_mismatches;
        }

        float gd_generic = 0.0f, gd_dispatch = 0.0f;
        ggml_vec_dot_q8_0_q8_0_generic(32, &gd_generic, 0, &gx, 0, &gy, 0, 1);
        ggml_vec_dot_q8_0_q8_0(32, &gd_dispatch, 0, &gx, 0, &gy, 0, 1);
        const float rd = ronin_q8_0_dot_ffi(rx, ry);
        const float error = fabsf(gd_dispatch - rd);
        if (error > max_abs_error) max_abs_error = error;
        if (!isfinite(rd) || error > 2.0e-6f * fmaxf(fabsf(gd_dispatch), 1.0f)) ++dot_mismatches;
        const float generic_error = fabsf(gd_generic - rd);
        if (generic_error > 1.0e-5f * fmaxf(fabsf(gd_generic), 1.0f)) {
            fprintf(stderr, "generic_reference_rounding_outlier sample=%d error=%.9g\n", sample, generic_error);
        }
    }
    const int bench_k=2560, bench_blocks=bench_k/32;
    block_q8_0 *bench_x=malloc((size_t)bench_blocks*sizeof(block_q8_0));
    block_q8_0 *bench_y=malloc((size_t)bench_blocks*sizeof(block_q8_0));
    if(!bench_x||!bench_y) return 70;
    for(int block=0;block<bench_blocks;block++) {
        float bx[32],by[32];
        for(int i=0;i<32;i++) {
            int index=block*32+i;
            bx[i]=sinf(index*0.017f)*2.0f;
            by[i]=cosf(index*0.011f)*1.5f;
        }
        quantize_row_q8_0_generic(bx,&bench_x[block],32);
        quantize_row_q8_0_generic(by,&bench_y[block],32);
    }
    float ggml_row=0.0f;
    ggml_vec_dot_q8_0_q8_0(bench_k,&ggml_row,0,bench_x,0,bench_y,0,1);
    const float ronin_row=ronin_q8_0_row_dot_ffi(
        (const uint8_t*)bench_x,(const uint8_t*)bench_y,(size_t)bench_blocks);
    const float row_error=fabsf(ggml_row-ronin_row);
    if(!isfinite(ronin_row)||row_error>2.0e-6f*fmaxf(fabsf(ggml_row),1.0f)) {
        fprintf(stderr,"row parity failed ggml=%.9g ronin=%.9g error=%.9g\n",ggml_row,ronin_row,row_error);
        return 3;
    }
    double ggml_times[21], ronin_times[21]; volatile float sink=0.0f;
    for(int rep=0;rep<21;rep++) for(int arm=0;arm<2;arm++) {
        int which=(arm+rep)%2; double start=now_ns();
        for(int it=0;it<2000;it++) {
            float value;
            if(which==0) ggml_vec_dot_q8_0_q8_0(bench_k,&value,0,bench_x,0,bench_y,0,1);
            else value=ronin_q8_0_row_dot_ffi(
                (const uint8_t*)bench_x,(const uint8_t*)bench_y,(size_t)bench_blocks);
            sink+=value;
        }
        double ns=(now_ns()-start)/2000.0;
        if(which==0) ggml_times[rep]=ns; else ronin_times[rep]=ns;
    }
    double gm=median(ggml_times,21), rm=median(ronin_times,21);
    printf("benchmark=q8_0_row_2560_compiled_ggml_differential_and_paired_kernel\n");
    printf("ronin_simd_kind=%u\n",(unsigned)ronin_q8_0_simd_kind_ffi());
    printf("ggml_dispatch_median_ns=%.3f\nronin_simd_median_ns=%.3f\n",gm,rm);
    printf("speedup_ronin_over_ggml_dispatch=%.6f\nrow_absolute_error=%.9g\ntiming_sink=%.9g\n",gm/rm,row_error,(float)sink);
    printf("benchmark=q8_0_compiled_ggml_differential_only\n");
    printf("samples=%d\nquantize_mismatches=%d\nscale_mismatches=%d\nvalue_mismatches=%d\n",
        samples, quantize_mismatches, scale_mismatches, value_mismatches);
    printf("dot_mismatches_vs_dispatch=%d\nmax_absolute_dot_error_vs_dispatch=%.9g\n", dot_mismatches, max_abs_error);
    if (quantize_mismatches || dot_mismatches) { puts("parity=FAIL"); return 1; }
    puts("parity=PASS");
    free(bench_x); free(bench_y);
    return 0;
}
