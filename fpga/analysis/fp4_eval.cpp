// ES 250 driver for the instrumented golden model.
//   fp4_eval golden <golden_dir>
//       run the on-chip generate loop for the 8 golden prompts and compare token for token.
//   fp4_eval tf <tokens.i32> <n_seq> <T_file> <T_run> <out_prefix> <kb> <vb> [dump]
//       teacher-force each sequence for T_run positions (<= 256) and write, per position, the
//       logits implied by the classifier's integer outputs (float32, n x T_run x 512) and the
//       hardware argmax (int32). With "dump", also the cache contents:
//       .kf/.vf float32 [n][T][5][32] values handed to the cache quantizer, .kq/.vq int32 codes,
//       .ke/.ve int8 exponents [n][T][5][4].
// logit_i = acc_i * 2^exf * CLS_BH * rsf: acc_i is the integer dot product the hardware compares,
// exf its input exponent, CLS_BH the classifier scale, rsf the final RMSNorm scalar restored in
// double precision (the hardware omits it because argmax does not depend on it).
#include "fp4_inst.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <vector>

static std::vector<int> ints(const std::string &p) {
    std::vector<int> v;
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) return v;
    int x;
    while (fread(&x, 4, 1, f) == 1) v.push_back(x);
    fclose(f);
    return v;
}
template <class T> static void put(const std::string &p, const std::vector<T> &v) {
    FILE *f = fopen(p.c_str(), "wb");
    if (!f || fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) { fprintf(stderr, "write %s failed\n", p.c_str()); exit(1); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "see the header of fp4_eval.cpp\n"); return 2; }
    std::string mode = argv[1];
    int st = fp4_selftest();
    if (st) { printf("SELFTEST FAIL: %d mismatches against the original quantizer\n", st); return 1; }
    if (mode == "golden") {
        const char *names[8] = {"s260K", "c260_1", "c260_2", "c260_3", "c260_4", "c260_5", "c260_6", "c260_7"};
        int bad = 0;
        long npos = 0;
        for (int c = 0; c < 8; c++) {
            std::vector<int> g = ints(std::string(argv[2]) + "/" + names[c] + ".tokens");
            if (g.size() < 3) { printf("missing %s\n", names[c]); return 2; }
            int np = g[0], ng = g[1];
            int prompt[FP_MAXPROMPT] = {0}, toks[FP_SEQ] = {0}, nout = 0;
            for (int i = 0; i < np; i++) prompt[i] = g[2 + i];
            llama_fp4(prompt, np, FP_SEQ, toks, &nout);
            int mism = nout != ng;
            for (int i = 0; i < nout && i < ng; i++) mism += toks[i] != g[2 + np + i];
            printf("%-8s %3d positions %s\n", names[c], nout, mism ? "MISMATCH" : "identical to golden");
            bad += mism;
            npos += nout;
        }
        printf("selftest ok; golden check %s (%ld positions, kb=%d vb=%d)\n", bad ? "FAIL" : "PASS", npos, g_kb, g_vb);
        return bad != 0;
    }
    if (mode != "tf" || argc < 9) { fprintf(stderr, "bad arguments\n"); return 2; }
    std::vector<int> tk = ints(argv[2]);
    int n = atoi(argv[3]), Tf = atoi(argv[4]), T = atoi(argv[5]);
    std::string out = argv[6];
    g_kb = atoi(argv[7]);
    g_vb = atoi(argv[8]);
    bool dump = argc > 9 && !strcmp(argv[9], "dump");
    if ((long)tk.size() < (long)n * Tf || T > FP_SEQ || T > Tf) { fprintf(stderr, "bad sizes\n"); return 2; }
    CacheDump cd;
    if (dump) g_dump = &cd;
    std::vector<float> lg((size_t)n * T * FP_VOCAB);
    std::vector<int> am((size_t)n * T);
    const double bh = (double)fp4_cls_bh();
    long neq = 0;
    for (int s = 0; s < n; s++) {
        for (int pos = 0; pos < T; pos++) {
            int a = fp4_forward(tk[(size_t)s * Tf + pos], pos);
            am[(size_t)s * T + pos] = a;
            double sc = ldexp(1.0, g_exf) * bh * g_rsf;
            float *row = &lg[((size_t)s * T + pos) * FP_VOCAB];
            int best = 0;
            for (int i = 0; i < FP_VOCAB; i++) {
                row[i] = (float)(g_cls_acc[i] * sc);
                if (g_cls_acc[i] > g_cls_acc[best]) best = i;
            }
            neq += best == a;
        }
    }
    put(out + ".logits", lg);
    put(out + ".argmax", am);
    if (dump) {
        put(out + ".kf", cd.kf); put(out + ".vf", cd.vf);
        put(out + ".kq", cd.kq); put(out + ".vq", cd.vq);
        put(out + ".ke", cd.ke); put(out + ".ve", cd.ve);
    }
    printf("kb=%d vb=%d: %d sequences x %d positions; exported argmax equals hardware argmax at %ld/%ld positions\n",
           g_kb, g_vb, n, T, neq, (long)n * T);
    return 0;
}
