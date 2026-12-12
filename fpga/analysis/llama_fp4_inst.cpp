// FP4 llama2 accelerator (stories260K) for the Opal Kelly XEM7310 (Artix-7 xc7a75t).
// Same numerics as llama/fp4 (Urbana), wider datapath: 128 FP4 MACs per cycle and all 8
// attention heads per pass. Vitis HLS source and bit-exact golden model.
//
// Numerics (this code is the definition; the board must reproduce it bit for bit):
//  * weights   : FP4 E2M1 codes, blocks of 16, block scale m*2^e (4+4 bits), one float per
//                tensor (BH = base/2); RMSNorm gains folded into the weights (convert.py).
//  * matmul    : activations quantized to int8 with a power-of-two scale; the dot product is
//                exact integer arithmetic: sum_blocks (sum_i kw_i*x_i) * m << e. The integer
//                result becomes float by i2f48 (round-to-nearest-even) and one fmul.
//  * RMSNorm   : only its scalar 1/sqrt(mean(x^2)+1e-5) is needed (gain folded, int8
//                quantization is scale invariant); mean(x^2) uses the quantized x, exactly.
//  * attention : q, k, v quantized per head to int8 with power-of-two scales; K/V cache int8
//                on chip. Scores are integers; softmax uses a 2^(i/256) table (T16) on a
//                fixed-point exponent; the weighted sum of V is an integer accumulation.
//  * SwiGLU    : sigmoid(h) = 1 / (1 + 2^(-h*log2 e)) with the 2^(i/256) float table (TF).
//  * argmax    : on the classifier's integer dot products (the output scale is positive).
// Floats are only combined by single IEEE-754 add/mul/div/sqrt operations (-ffp-contract=off);
// the bit-level helpers flush subnormals to zero like the FPGA floating-point cores.
// The golden outputs come from running this file as C++ (Vitis HLS C simulation).
// ---------------------------------------------------------------------------------------------
// ES 250 INSTRUMENTED COPY of xem7310/fp4/llama_fp4.cpp (repository commit 642fc49). Software
// only; not for synthesis. Changes, all marked "ES250":
//   1. the K/V cache payload width is a run-time parameter (g_kb, g_vb bits, 2..24). With
//      g_kb = g_vb = 8 every operation is the original one and the golden tokens are reproduced.
//   2. the cache arrays and the attention accumulators are 64-bit so wider codes cannot overflow.
//   3. the classifier's integer dot products are kept, so full next-token logits can be exported.
//   4. the values written to the cache (before and after quantization) can be recorded.
// Weights (FP4 E2M1), activations (int8, power-of-two scales), the query quantization, the
// table softmax and every other approximation are untouched.
// ---------------------------------------------------------------------------------------------
#include "llama_fp4.h"
#include "model_rom.h"
#include <ap_int.h>
#include <math.h>
#include "fp4_inst.h"

// ES250: instrumentation state
int g_kb = 8, g_vb = 8;                 // cache payload bits for keys and values
double g_cls_acc[FP_VOCAB];             // classifier integer dot products of the last forward
int g_exf = 0;                          // exponent of the classifier's int8 input
double g_rsf = 1.0;                     // final RMSNorm scalar 1/sqrt(mean(x^2)+1e-5), in double
CacheDump *g_dump = 0;                  // if set, rope_store records what it writes

typedef ap_int<8> s8;
typedef ap_int<40> acc_t;   // matmul accumulators, |.| < 2^38
typedef ap_int<48> aacc_t;  // attention value accumulators, |.| < 2^40

// ------------------------------------------------------------------ exact bit-level helpers
static inline uint32_t f2u(float f) {
    union { float f; uint32_t u; } c;
    c.f = f;
    return c.u;
}
static inline float u2f(uint32_t u) {
    union { float f; uint32_t u; } c;
    c.u = u;
    return c.f;
}

// f * 2^e (exact), flushing results that would be subnormal to signed zero
static float ldexp_b(float f, int e) {
#pragma HLS INLINE
    uint32_t u = f2u(f);
    uint32_t s = u & 0x80000000u;
    int E = (int)((u >> 23) & 255u);
    if (E == 0) return u2f(s);
    int E2 = E + e;
    if (E2 <= 0) return u2f(s);
    if (E2 >= 255) return u2f(s | 0x7f800000u);
    return u2f(s | ((uint32_t)E2 << 23) | (u & 0x7fffffu));
}

// |v| < 2^47 -> float, round to nearest, ties to even
static float i2f48(aacc_t v) {
#pragma HLS INLINE
    if (v == 0) return 0.0f;
    bool neg = v < 0;
    ap_uint<48> a = neg ? (ap_uint<48>)(-v) : (ap_uint<48>)v;
    int lz = a.countLeadingZeros();
    int msb = 47 - lz;
    ap_uint<48> n = a << lz;                 // leading one at bit 47
    ap_uint<24> mant = n(47, 24);
    bool half = n[23];
    bool sticky = n(22, 0) != 0;
    ap_uint<25> m2 = (ap_uint<25>)mant + (ap_uint<25>)((half && (sticky || mant[0])) ? 1 : 0);
    if (m2[24]) {
        m2 = m2 >> 1;
        msb++;
    }
    uint32_t bits = (neg ? 0x80000000u : 0u) | ((uint32_t)(msb + 127) << 23) |
                    (uint32_t)m2(22, 0).to_uint();
    return u2f(bits);
}

// smallest e with amax <= 127 * 2^e, for amax given as |x| bits; FP_SENT if amax is zero
static int pow2exp(uint32_t ab) {
#pragma HLS INLINE
    int E = (int)((ab >> 23) & 255u);
    if (E == 0) return FP_SENT;
    uint32_t M = (ab & 0x7fffffu) | 0x800000u;
    int e = E - 133 + (M > (127u << 17) ? 1 : 0);
    return e < -127 ? -127 : e;
}

// round-half-away-from-zero(x / 2^e), clamped to [-127, 127]
static int roundq(float x, int e) {
#pragma HLS INLINE
    uint32_t u = f2u(x);
    int E = (int)((u >> 23) & 255u);
    if (E == 0 || e == FP_SENT) return 0;
    uint32_t M = (u & 0x7fffffu) | 0x800000u;
    int sh = 150 - E + e;
    int r;
    if (sh <= 0) r = 127;
    else if (sh > 24) r = 0;
    else r = (int)((M + (1u << (sh - 1))) >> sh);
    if (r > 127) r = 127;
    return (u >> 31) ? -r : r;
}

// ES250: the same two functions for a general code range [-qmax, qmax]
static int pow2exp_q(uint32_t ab, int qmax) {
    int E = (int)((ab >> 23) & 255u);
    if (E == 0) return FP_SENT;
    double amax = (double)u2f(ab);
    int e = ilogb(amax) - ilogb((double)qmax) - 1;
    while (ldexp((double)qmax, e) < amax) e++;
    return e < -127 ? -127 : e;
}
static int roundq_q(float x, int e, int qmax) {
    uint32_t u = f2u(x);
    int E = (int)((u >> 23) & 255u);
    if (E == 0 || e == FP_SENT) return 0;
    double r = floor(ldexp(fabs((double)x), -e) + 0.5);
    if (r > qmax) r = qmax;
    return (u >> 31) ? -(int)r : (int)r;
}
// ES250: self-test, the general functions equal the originals at qmax = 127
int fp4_selftest(void) {
    uint32_t s = 12345u;
    int bad = 0;
    for (int i = 0; i < 2000000; i++) {
        s = s * 1664525u + 1013904223u;
        uint32_t ab = s & 0x7fffffffu;
        if (((ab >> 23) & 255u) == 255u) continue;
        s = s * 1664525u + 1013904223u;
        uint32_t xb = s;
        if (((xb >> 23) & 255u) == 255u) continue;
        int e0 = pow2exp(ab), e1 = pow2exp_q(ab, 127);
        if (e0 != e1) bad++;
        int ee = (int)(((ab >> 23) & 255u)) - 133 + (int)(s % 5u) - 2; // exponents near x's own
        if (roundq(u2f(xb), e0) != roundq_q(u2f(xb), e0, 127)) bad++;
        uint32_t xb2 = (xb & 0x807fffffu) | (ab & 0x7f800000u);       // same binade as amax
        if (roundq(u2f(xb2), ee) != roundq_q(u2f(xb2), ee, 127)) bad++;
    }
    return bad;
}

// floor(x * 2^se), magnitude clamped to 2^20
static int floor_s(float x, int se) {
#pragma HLS INLINE
    uint32_t u = f2u(x);
    int E = (int)((u >> 23) & 255u);
    if (E == 0) return 0;
    uint32_t M = (u & 0x7fffffu) | 0x800000u;
    int sh = 150 - E - se;
    uint32_t mag;
    bool frac;
    if (sh <= 0) {
        mag = (sh < -7) ? (1u << 20) : (M << (-sh));
        frac = false;
    } else if (sh >= 25) {
        mag = 0;
        frac = true;
    } else {
        mag = M >> sh;
        frac = (M & ((1u << sh) - 1u)) != 0;
    }
    if (mag > (1u << 20)) mag = 1u << 20;
    int m = (int)mag;
    return (u >> 31) ? -m - (frac ? 1 : 0) : m;
}

static inline uint32_t fabs_bits(float f) { return f2u(f) & 0x7fffffffu; }

// kw * x for one FP4 code (kw = 2*E2M1 value in {0,1,2,3,4,6,8,12}), no multiplier
static inline ap_int<13> wmul(ap_uint<4> code, s8 x) {
#pragma HLS INLINE
    ap_int<13> xx = x, m;
    switch ((int)code(2, 0)) {
    case 0: m = 0; break;
    case 1: m = xx; break;
    case 2: m = xx * 2; break;
    case 3: m = xx * 3; break;
    case 4: m = xx * 4; break;
    case 5: m = xx * 6; break;
    case 6: m = xx * 8; break;
    default: m = xx * 12; break;
    }
    return code[3] ? (ap_int<13>)(-m) : m;
}

// same as wmul, with x3 = 3*x precomputed once per activation (shared by all weight rows)
static inline ap_int<13> wmul3(ap_uint<4> code, s8 x, ap_int<10> x3) {
#pragma HLS INLINE
    ap_int<13> xx = x, t = x3;
    ap_int<13> tab[8] = {0, xx, (ap_int<13>)(xx << 1), t, (ap_int<13>)(xx << 2),
                         (ap_int<13>)(t << 1), (ap_int<13>)(xx << 3), (ap_int<13>)(t << 2)};
#pragma HLS ARRAY_PARTITION variable = tab complete
    ap_int<13> m = tab[(int)code(2, 0)];
    return code[3] ? (ap_int<13>)(-m) : m;
}

// ------------------------------------------------------------------ on-chip state
static float x[FP_DIM];             // residual stream            (8 banks)
static float o[FP_DIM];             // attention output           (8 banks)
static float ybufE[FP_DIM / 2];     // matmul rows for residual: even rows
static float ybufO[FP_DIM / 2];     //                            odd rows
static float qkvbE[16][4];          // q heads 0-7, k 8-11, v 12-15: even elements
static float qkvbO[16][4];          //                               odd elements
static float hb[FP_HIDP];           // SwiGLU output              (8 banks)
static s8 mq0[64], mq1[64], mq2[64];             // quantized matmul input, 3 slices
static ap_int<10> m30[64], m31[64], m32[64];     // 3 * the same values
static int s2;                      // sum q^2 of the last quant()
static s8 qi[FP_DIM];               // quantized, rotated q       (registers)
static int eq[FP_NH];
// K/V cache rows: 32 int8 + 4 exponents (288-bit words); layers 0-3 and layer 4 are separate
// memories so each packs into block RAM without a mostly-empty power-of-two depth.
// ES250: one array per component, 32 codes (up to 24 bits) + 4 exponents per row
static int32_t kcq[FP_NL][FP_SEQ][32], vcq[FP_NL][FP_SEQ][32];
static int kce[FP_NL][FP_SEQ][4], vce[FP_NL][FP_SEQ][4];
static int ekmax[FP_NL][FP_NKV];    // max key exponent over cached positions
static int evmin[FP_NL][FP_NKV];    // min value exponent over cached positions (127 if none)
static int64_t sp[FP_SEQ][FP_NH];   // rescaled attention scores, all 8 heads (ES250: 64-bit)

// ------------------------------------------------------------------ blocks
// byte k of ROM word w (0..2175) of lane 0 (even chunks) or lane 1 (odd chunks)
static inline ap_uint<8> rom(int lane, int w, int k) {
#pragma HLS INLINE
    ap_uint<8> m = lane ? CROMB_M[w & 2047][k] : CROMA_M[w & 2047][k];
    ap_uint<8> t = CROMT[(lane << 7) | (w & 127)][k];
    return w < 2048 ? m : t;
}
static int8_t pq[3][64];   // ES250: plain copy of mq0..mq2 for the native dot product
static inline void mq_set(int i, int q) {
#pragma HLS INLINE
    s8 v = (s8)q;
    ap_int<10> v3 = (ap_int<10>)(v * 3);
    pq[i >> 6][i & 63] = (int8_t)q;   // ES250
    if (i < 64) { mq0[i] = v; m30[i] = v3; }
    else if (i < 128) { mq1[i - 64] = v; m31[i - 64] = v3; }
    else { mq2[i - 128] = v; m32[i - 128] = v3; }
}

// byte k of ROM word w of a fixed lane (0 = CROMA, even chunks; 1 = CROMB, odd chunks);
// the lane is a template parameter so HLS sees one read per ROM per lane
template <int LANE> static inline ap_uint<8> romL(int w, int k) {
#pragma HLS INLINE
    ap_uint<8> m = LANE ? CROMB_M[w & 2047][k] : CROMA_M[w & 2047][k];
    ap_uint<8> t = CROMT[(LANE << 7) | (w & 127)][k];
    return w < 2048 ? m : t;
}

// FP4 dot product of ROM word w of lane LANE with input slice seg
// ES250: the same exact integer sum written with native integers (the ap_int version is ~20x
// slower in software). |block sum| < 2^15, |block sum * m| < 2^19, |acc| < 2^39: no overflow.
template <int LANE> static acc_t chunk_dot(int w, int seg) {
    static const int KW[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const uint8_t *row = w < 2048 ? (LANE ? CROMB_M[w & 2047] : CROMA_M[w & 2047])
                                  : CROMT[(LANE << 7) | (w & 127)];
    const int8_t *xq = pq[seg];
    int64_t acc = 0;
    for (int b = 0; b < 4; b++) {
        int bs = 0;
        for (int i = 0; i < 16; i++) {
            int j = 16 * b + i;
            int byte = row[j >> 1];
            int code = (j & 1) ? (byte >> 4) : (byte & 15);
            int m = KW[code & 7] * (int)xq[j];
            bs += (code & 8) ? -m : m;
        }
        int sc = row[32 + b];
        acc += (int64_t)(bs * (sc & 15)) << (sc >> 4);
    }
    return (acc_t)acc;
}

enum { MM_QKV = 0, MM_WO = 1, MM_W13 = 2, MM_W2 = 3, MM_CLS = 4 };

// The single matmul engine (XEM7310 version): two 64-weight chunks per cycle, 128 FP4 MACs.
// Pair p reads chunk cbase+2p from ROM lane A and chunk cbase+2p+1 from lane B (same word;
// every cbase is even). Integer sums are exact, so the result is bit-identical to one chunk
// per cycle; each output row still goes through the same i2f48, ldexp and one fmul.
//   QKV: rows 2p, 2p+1 (q 0-63, k 64-95, v 96-127)          -> qkvbE / qkvbO
//   WO : rows 2p, 2p+1                                       -> ybufE / ybufO
//   W13: lane A = w1 row p, lane B = w3 row p                -> hb[p] (SwiGLU)
//   W2 : row r = chunks 3r..3r+2 (input slices 0,1,2); 3 pairs make rows 2k, 2k+1:
//        ph0: A=row 2k s0, B=row 2k s1   ph1: A=row 2k s2 (done), B=row 2k+1 s0
//        ph2: A=row 2k+1 s1, B=row 2k+1 s2 (done)            -> ybufE[k] / ybufO[k]
//   CLS: rows 2p, 2p+1, returns the first index of the maximum (run.c argmax)
static int matmul(int mode, int cbase, int npairs, int ex, float c0, float c1, float c2) {
#pragma HLS INLINE off
    acc_t best = 0, racc = 0;
    int besti = 0, ph = 0, k2 = 0;
mm_loop:
    for (int p = 0; p < npairs; p++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 32 max = 256
        int i = 2 * p;
        bool w2 = mode == MM_W2;
        int segA = w2 ? (ph == 0 ? 0 : (ph == 1 ? 2 : 1)) : 0;
        int segB = w2 ? (ph == 0 ? 1 : (ph == 1 ? 0 : 2)) : 0;
        int w = (cbase >> 1) + p;
        acc_t aA = chunk_dot<0>(w, segA);
        acc_t aB = chunk_dot<1>(w, segB);
        acc_t convA = aA, convB = aB, r = racc;
        if (w2) {
            if (ph == 0) {
                racc = aA + aB;
            } else if (ph == 1) {
                convA = r + aA;
                racc = aB;
            } else {
                convB = (acc_t)(r + aA) + aB;
            }
        }
        float cq = i < 64 ? c0 : (i < 96 ? c1 : c2);
        float cA = mode == MM_QKV ? cq : c0;
        float cB = mode == MM_QKV ? cq : (mode == MM_W13 ? c1 : c0);
        float yA = ldexp_b(i2f48(convA), ex) * cA;
        float yB = ldexp_b(i2f48(convB), ex) * cB;
        if (mode == MM_QKV) {
            qkvbE[i >> 3][(i & 7) >> 1] = yA;
            qkvbO[i >> 3][(i & 7) >> 1] = yB;
        } else if (mode == MM_WO) {
            ybufE[p] = yA;
            ybufO[p] = yB;
        } else if (w2) {
            if (ph == 1) ybufE[k2] = yA;
            if (ph == 2) ybufO[k2] = yB;
        } else if (mode == MM_W13) {
            float h1 = yA, h3 = yB;
            float u = h1 * LOG2E;
            int kk = floor_s(u2f(f2u(u) ^ 0x80000000u), 8); // floor(-h1*log2e*256)
            if (kk < -4096) kk = -4096;
            if (kk > 4095) kk = 4095;
            float e2 = ldexp_b(TF[kk & 255], kk >> 8);      // ~ 2^(-h1*log2e) = exp(-h1)
            float den = 1.0f + e2;
            float sig = 1.0f / den;
            hb[p] = (h1 * sig) * h3;
        } else { // MM_CLS: the pair's max (ties to the lower row), then a strict compare
            g_cls_acc[i] = (double)aA.to_int64();       // ES250
            g_cls_acc[i + 1] = (double)aB.to_int64();   // ES250
            bool tb = aB > aA;
            acc_t cand = tb ? aB : aA;
            int ci = tb ? i + 1 : i;
            if (p == 0 || cand > best) {
                best = cand;
                besti = ci;
            }
        }
        if (ph == 2) k2++;
        ph = ph == 2 ? 0 : ph + 1;
    }
    return besti;
}

static void residual() {
#pragma HLS INLINE off
res:
    for (int j = 0; j < FP_DIM / 2; j++) {
#pragma HLS PIPELINE II = 1
        x[2 * j] = x[2 * j] + ybufE[j];
        x[2 * j + 1] = x[2 * j + 1] + ybufO[j];
    }
}

// quantize x (src 0, 64), o (src 1, 64) or hb (src 2, 192) into the matmul input slices;
// returns the power-of-two exponent and sets s2 = sum q^2
static int quant(int src, int ngroups) {
#pragma HLS INLINE off
    uint32_t amax = 0;
q_max:
    for (int g = 0; g < 2 * ngroups; g++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 16 max = 48
        uint32_t m = 0;
        for (int k = 0; k < 4; k++) {
            int j = 4 * g + k;
            float v = src == 2 ? hb[j] : (src == 1 ? o[j & 63] : x[j & 63]);
            uint32_t a = fabs_bits(v);
            m = a > m ? a : m;
        }
        amax = m > amax ? m : amax;
    }
    int e = pow2exp(amax);
    int ss = 0;
q_q:
    for (int g = 0; g < 2 * ngroups; g++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 16 max = 48
        int part = 0;
        for (int k = 0; k < 4; k++) {
            int j = 4 * g + k;
            float v = src == 2 ? hb[j] : (src == 1 ? o[j & 63] : x[j & 63]);
            int q = roundq(v, e);
            mq_set(j, q);
            ap_int<15> sq = (ap_int<8>)q * (ap_int<8>)q;
#pragma HLS BIND_OP variable = sq op = mul impl = fabric
            part += (int)sq;
        }
        ss += part;
    }
    s2 = ss;
    return e;
}

// RMSNorm scalar 1/sqrt(mean(x^2) + 1e-5) from the quantized x (exact: x = q * 2^e)
static float rms_scale(int e) {
#pragma HLS INLINE off
    float ss = ldexp_b(i2f48(s2), 2 * e - 6); // sum(q^2) * 2^(2e) / 64
    ss = ss + 1e-5f;
    return 1.0f / sqrtf(ss);
}

// x = dequantized embedding row = classifier row `token` (ROM word 1920 + token/2)
static void load_embedding(int token) {
#pragma HLS INLINE off
    int w = 1920 + (token >> 1), lane = token & 1;
emb:
    for (int j = 0; j < FP_DIM; j++) {
#pragma HLS PIPELINE II = 1
        ap_uint<8> byte = rom(lane, w, j >> 1);
        ap_uint<4> code = (j & 1) ? byte(7, 4) : byte(3, 0);
        ap_uint<8> sc = rom(lane, w, 32 + (j >> 4));
        int kw = (int)wmul(code, 1) * (int)sc(3, 0);
        x[j] = ldexp_b(i2f48(kw), (int)sc(7, 4)) * CLS_BH;
    }
}

// o = x * final RMSNorm gain (the classifier weights are the unscaled embedding)
static void final_gain() {
#pragma HLS INLINE off
fg:
    for (int j = 0; j < FP_DIM; j++) {
#pragma HLS PIPELINE II = 1
        o[j] = x[j] * GF[j];
    }
}

// RoPE on q, k; quantize q (per head), k and v (per kv head); store k, v in the cache
// ES250: same arithmetic as the original; the cache groups use the selected code width.
static void rope_store(int l, int pos) {
    float cs[8];
    for (int i = 0; i < 8; i++) cs[i] = ROPE[pos * 8 + i];
    float rv[16][8];
    int ge[16];
    const int kqmax = (1 << (g_kb - 1)) - 1, vqmax = (1 << (g_vb - 1)) - 1;
    for (int g = 0; g < 16; g++) {
        float v[8];
        for (int k = 0; k < 4; k++) {
            v[2 * k] = qkvbE[g][k];
            v[2 * k + 1] = qkvbO[g][k];
        }
        if (g < 12) { // q heads and k groups get RoPE; freq index = pair index within the head
            for (int f = 0; f < 4; f++) {
                float v0 = v[2 * f], v1 = v[2 * f + 1];
                float c = cs[2 * f], s = cs[2 * f + 1];
                v[2 * f] = v0 * c - v1 * s;
                v[2 * f + 1] = v0 * s + v1 * c;
            }
        }
        uint32_t a = 0;
        for (int k = 0; k < 8; k++) {
            uint32_t b = fabs_bits(v[k]);
            a = b > a ? b : a;
            rv[g][k] = v[k];
        }
        ge[g] = g < 8 ? pow2exp(a) : pow2exp_q(a, g < 12 ? kqmax : vqmax);
    }
    for (int g = 0; g < 16; g++) {
        for (int k = 0; k < 8; k++) {
            if (g < 8) qi[8 * g + k] = (s8)roundq(rv[g][k], ge[g]);
            else if (g < 12) kcq[l][pos][8 * (g - 8) + k] = roundq_q(rv[g][k], ge[g], kqmax);
            else vcq[l][pos][8 * (g - 12) + k] = roundq_q(rv[g][k], ge[g], vqmax);
        }
        if (g < 8) eq[g] = ge[g];
        else if (g < 12) kce[l][pos][g - 8] = ge[g];
        else vce[l][pos][g - 12] = ge[g];
    }
    if (g_dump) {
        for (int g = 8; g < 16; g++)
            for (int k = 0; k < 8; k++) (g < 12 ? g_dump->kf : g_dump->vf).push_back(rv[g][k]);
        for (int i = 0; i < 32; i++) {
            g_dump->kq.push_back(kcq[l][pos][i]);
            g_dump->vq.push_back(vcq[l][pos][i]);
        }
        for (int g = 0; g < 4; g++) {
            g_dump->ke.push_back((int8_t)kce[l][pos][g]);
            g_dump->ve.push_back((int8_t)vce[l][pos][g]);
        }
    }
    for (int g = 0; g < FP_NKV; g++) {
        int ek = kce[l][pos][g], ev = vce[l][pos][g];
        int evm = ev == FP_SENT ? 127 : ev;
        if (pos == 0) {
            ekmax[l][g] = ek;
            evmin[l][g] = evm;
        } else {
            ekmax[l][g] = ek > ekmax[l][g] ? ek : ekmax[l][g];
            evmin[l][g] = evm < evmin[l][g] ? evm : evmin[l][g];
        }
    }
}

// ES250: int64 -> float, round to nearest even (i2f48 where it is defined)
static float i2f_any(int64_t v) {
    if (v < ((int64_t)1 << 46) && v > -((int64_t)1 << 46)) return i2f48((aacc_t)v);
    return (float)v;
}

// multi-head attention over positions 0..pos of layer l; result in o[]
// ES250: 64-bit scores and accumulators; shift clamps widened (identical results for 8-bit codes).
static void attention(int l, int pos) {
    int ekm[FP_NKV], evm[FP_NKV];
    for (int g = 0; g < FP_NKV; g++) {
        ekm[g] = ekmax[l][g];
        evm[g] = evmin[l][g];
    }
    int64_t mxg[FP_NH];
    // pass A: integer scores rescaled to the layer's max key exponent; running max per head
    for (int t = 0; t <= pos; t++) {
        for (int h = 0; h < FP_NH; h++) {
            int g = h >> 1;
            int64_t s = 0;
            for (int i = 0; i < FP_HS; i++) s += (int64_t)(int)qi[8 * h + i] * (int64_t)kcq[l][t][8 * g + i];
            int sh = ekm[g] - kce[l][t][g];
            if (sh > 62) sh = 62;                      // original: 24, for 18-bit scores
            int64_t sv = s >> sh;
            sp[t][h] = sv;
            mxg[h] = (t == 0 || sv > mxg[h]) ? sv : mxg[h];
        }
    }
    // pass C: softmax numerators from the 2^(i/256) table, integer weighted sum of V
    // per head: k = floor(d * A) with A = C0 * 2^(ekmax + eq + 8) = mA * 2^eA exactly
    uint32_t mA[FP_NH];
    int eA[FP_NH], evg[FP_NH];
    int64_t acc[FP_NH][FP_HS];
    uint64_t S[FP_NH];
    for (int h = 0; h < FP_NH; h++) {
        int g = h >> 1;
        uint32_t ab = f2u(ldexp_b(C0, ekm[g] + eq[h] + 8));
        int E = (int)((ab >> 23) & 255u);
        bool zero = E == 0 || eq[h] == FP_SENT || ekm[g] == FP_SENT;
        mA[h] = zero ? 0u : ((ab & 0x7fffffu) | 0x800000u);
        eA[h] = zero ? 0 : E - 150;
        evg[h] = evm[g];
        S[h] = 0;
        for (int i = 0; i < FP_HS; i++) acc[h][i] = 0;
    }
    for (int t = 0; t <= pos; t++) {
        for (int h = 0; h < FP_NH; h++) {
            int g = h >> 1;
            int64_t d = sp[t][h] - mxg[h];                   // <= 0
            int64_t prod = d * (int64_t)mA[h];               // exact
            int k;
            if (eA[h] >= 0) k = prod == 0 ? 0 : -4097;
            else {
                int r = -eA[h] > 62 ? 62 : -eA[h];           // original: 44, for a 45-bit product
                int64_t kq = prod >> r;
                k = kq < -4097 ? -4097 : (int)kq;
            }
            uint32_t p = 0;
            uint32_t pp = 0;
            if (k >= -4096) {
                uint32_t T = T16[k & 255];
                int hi = k >> 8; // -16 .. 0
                p = T >> (-hi);
                int ev = vce[l][t][g];
                if (ev != FP_SENT) {
                    int sh = ev - evg[h] + hi;
                    pp = sh >= 0 ? (uint32_t)(T << (sh > 8 ? 8 : sh)) : (uint32_t)(T >> (-sh > 16 ? 16 : -sh));
                }
            }
            S[h] += p;
            for (int i = 0; i < FP_HS; i++) acc[h][i] += (int64_t)pp * (int64_t)vcq[l][t][8 * g + i];
        }
    }
    float rS[FP_NH];
    for (int h = 0; h < FP_NH; h++) rS[h] = 1.0f / i2f_any((int64_t)S[h]);
    for (int j = 0; j < FP_DIM; j++) {
        int h = j >> 3;
        o[j] = ldexp_b(i2f_any(acc[h][j & 7]), evg[h]) * rS[h];
    }
}

int fp4_forward(int token, int pos) {
#pragma HLS INLINE off
    load_embedding(token);
layers:
    for (int l = 0; l < FP_NL; l++) {
        int cl = l * 768; // chunks per layer: qkv 128, wo 64, w13 384, w2 192
        int ex = quant(0, 8);
        float rs = rms_scale(ex);
        matmul(MM_QKV, cl, 64, ex, BH[l][0] * rs, BH[l][1] * rs, BH[l][2] * rs);
        rope_store(l, pos);
        attention(l, pos);
        int eo = quant(1, 8);
        matmul(MM_WO, cl + 128, 32, eo, BH[l][3], 0.0f, 0.0f);
        residual();
        int ex2 = quant(0, 8);
        float rs2 = rms_scale(ex2);
        matmul(MM_W13, cl + 192, 192, ex2, BH[l][4] * rs2, BH[l][5] * rs2, 0.0f);
        int eh = quant(2, 24);
        matmul(MM_W2, cl + 576, 96, eh, BH[l][6], 0.0f, 0.0f);
        residual();
    }
    // ES250: the final RMSNorm scalar the hardware skips (argmax does not need it), in double
    double ss = 0.0;
    for (int j = 0; j < FP_DIM; j++) ss += (double)x[j] * (double)x[j];
    g_rsf = 1.0 / sqrt(ss / FP_DIM + 1e-5);
    final_gain();
    int exf = quant(1, 8); // argmax is invariant to the positive RMSNorm scale
    g_exf = exf;           // ES250
    return matmul(MM_CLS, 3840, 256, exf, 0.0f, 0.0f, 0.0f);
}

void llama_fp4(const int prompt[FP_MAXPROMPT], int n_prompt, int steps, int tokens[FP_SEQ],
               int *n_out) {
#pragma HLS INTERFACE mode = s_axilite port = prompt bundle = control
#pragma HLS INTERFACE mode = s_axilite port = n_prompt bundle = control
#pragma HLS INTERFACE mode = s_axilite port = steps bundle = control
#pragma HLS INTERFACE mode = s_axilite port = tokens bundle = control
#pragma HLS INTERFACE mode = s_axilite port = n_out bundle = control
#pragma HLS INTERFACE mode = s_axilite port = return bundle = control
#pragma HLS ARRAY_PARTITION variable = x cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = o cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = hb cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = qkvbE complete dim = 2
#pragma HLS ARRAY_PARTITION variable = qkvbO complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mq0 complete
#pragma HLS ARRAY_PARTITION variable = mq1 complete
#pragma HLS ARRAY_PARTITION variable = mq2 complete
#pragma HLS ARRAY_PARTITION variable = m30 complete
#pragma HLS ARRAY_PARTITION variable = m31 complete
#pragma HLS ARRAY_PARTITION variable = m32 complete
#pragma HLS ARRAY_PARTITION variable = qi complete
#pragma HLS ARRAY_PARTITION variable = eq complete
#pragma HLS ARRAY_PARTITION variable = ekmax complete dim = 2
#pragma HLS ARRAY_PARTITION variable = evmin complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = sp complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = kc complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = vc complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = kc4 complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = vc4 complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = CROMA_M complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = CROMB_M complete dim = 2
#pragma HLS ARRAY_RESHAPE variable = CROMT complete dim = 2
#pragma HLS BIND_STORAGE variable = CROMA_M type = rom_1p impl = bram
#pragma HLS BIND_STORAGE variable = CROMB_M type = rom_1p impl = bram
#pragma HLS BIND_STORAGE variable = CROMT type = rom_2p impl = bram
#pragma HLS ARRAY_PARTITION variable = T16 complete
    if (n_prompt < 1 || n_prompt > FP_MAXPROMPT || steps < 1 || steps > FP_SEQ) {
        *n_out = -1;
        return;
    }
    for (int i = 0; i < n_prompt; i++) {
        if (prompt[i] < 0 || prompt[i] >= FP_VOCAB) {
            *n_out = -1;
            return;
        }
    }
    int token = prompt[0], n = 0;
gen:
    for (int pos = 0; pos < steps; pos++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 256 avg = 256
        int a = fp4_forward(token, pos);
        tokens[pos] = a;
        n = pos + 1;
        int next = pos < n_prompt - 1 ? prompt[pos + 1] : a;
        if (next == 1) break;
        token = next;
    }
    *n_out = n;
}

float fp4_cls_bh(void) { return CLS_BH; } // ES250
