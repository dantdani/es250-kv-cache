// Tokenize a TinyStories text file with llama2.c's own encode() (run.c, unmodified).
// Stories are separated by "<|endoftext|>"; each is stripped and encoded with BOS, no EOS,
// exactly like llama2.c's tinystories.py pretokenization.
// Output: int32 n_stories, then per story: int32 length, int32 tokens[length].
// build: gcc -O2 -DTESTING -I<dir with run.c> -o tok_encode tok_encode.c -lm
#ifndef TESTING
#define TESTING
#endif
#include "run.c"

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s tokenizer.bin vocab_size text.txt out.bin\n", argv[0]);
        return 1;
    }
    int vocab = atoi(argv[2]);
    Tokenizer tok;
    build_tokenizer(&tok, argv[1], vocab);
    FILE *f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[3]); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(sz + 1);
    if (fread(buf, 1, sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); return 1; }
    buf[sz] = 0;
    fclose(f);
    FILE *o = fopen(argv[4], "wb");
    int n = 0;
    fwrite(&n, 4, 1, o);
    const char *sep = "<|endoftext|>";
    size_t seplen = strlen(sep);
    char *p = buf;
    int *toks = malloc((sz + 8) * sizeof(int));
    while (p && *p) {
        char *e = strstr(p, sep);
        char *end = e ? e : buf + sz;
        char *a = p, *b = end;                       // strip whitespace
        while (a < b && (*a == ' ' || *a == '\n' || *a == '\r' || *a == '\t')) a++;
        while (b > a && (b[-1] == ' ' || b[-1] == '\n' || b[-1] == '\r' || b[-1] == '\t')) b--;
        if (b > a) {
            char saved = *b;
            *b = 0;
            int nt = 0;
            encode(&tok, a, 1, 0, toks, &nt);
            *b = saved;
            fwrite(&nt, 4, 1, o);
            fwrite(toks, 4, nt, o);
            n++;
        }
        p = e ? e + seplen : NULL;
    }
    fseek(o, 0, SEEK_SET);
    fwrite(&n, 4, 1, o);
    fclose(o);
    fprintf(stderr, "encoded %d stories\n", n);
    return 0;
}
