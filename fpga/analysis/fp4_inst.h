// ES 250 instrumentation interface of the software-only golden-model copy (llama_fp4_inst.cpp).
#pragma once
#include <stdint.h>
#include <vector>
#include "llama_fp4.h"

struct CacheDump {              // appended by rope_store in (position, layer) order
    std::vector<float> kf, vf;  // values handed to the cache quantizer (keys after RoPE): 32 per row
    std::vector<int32_t> kq, vq;// integer codes: 32 per row
    std::vector<int8_t> ke, ve; // power-of-two exponents: 4 per row
};
extern int g_kb, g_vb;          // cache payload bits (keys, values); 8 = the hardware
extern double g_cls_acc[FP_VOCAB];
extern int g_exf;
extern double g_rsf;
extern CacheDump *g_dump;
int fp4_selftest(void);
float fp4_cls_bh(void);
