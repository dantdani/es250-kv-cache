"""
Token recoverability from the compressed cache, extended to more formats and text sources (11 December 2026).
Llama-style models (RoPE, pre-norm): the first layer's value row of a position is v(s) = W_V norm(E[s]), a function
of that position's token alone, and every format here quantizes a value row on its own. So the stored row is Q(v(s)).

Per format:
  vocabulary   number of distinct stored rows among all |V| tokens, tokens that share their stored row with another
  per corpus   probability that a corpus token is in such a collision class, residual entropy H(S | Q(v(S))) under the
               corpus unigram distribution (a per-position bound: it ignores what the rest of the cache says)
  end to end   the actual cache of real text is computed by the model, quantized, and every token is read back by
               exact match of its stored first-layer value row against the quantized vocabulary table
What this establishes: recoverability on the tested text and the exact collision structure of the first-layer value
map over the vocabulary. It does not establish injectivity of the whole cache map for tokens in a collision class
(deeper layers or the keys may still separate them; not tested).

  python injectivity_ext.py --model Qwen/Qwen2.5-0.5B --device cuda:0 --corpora ../data/corpora --out ../results/injectivity/qwen05b.json
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "companion"))
import quantizers
import text_sources
from injectivity_test import row_classes
from stream_stats import HF

CONFIGS = ["none", "fp16", "fp8", "int:8:32", "int:6:32", "int:4:32", "int:3:32", "int:2:32", "int:1:32",
           "pow2:8:8:per_token", "pow2:4:8:per_token", "mxfp4", "e2m1:16"]


def main():
    import memcap
    memcap.apply()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--corpora", default=os.path.join(HERE, "..", "data", "corpora"))
    ap.add_argument("--datasets", nargs="+", default=["wikitext2", "c4", "fineweb_edu", "pg19"])
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--unigram_docs", type=int, default=1000)
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    be = HF(a.model, "float32", a.device)
    assert not be.gpt2, "position-dependent first layer: use companion/injectivity_gpt2.py"
    V, C, T = be.vocab, be.H * be.d, a.seq_len
    layer0 = be.model.model.layers[0]
    with torch.no_grad():
        E = be.model.model.embed_tokens.weight
        v = layer0.self_attn.v_proj(layer0.input_layernorm(E)).view(V, be.H, be.d).transpose(0, 1).unsqueeze(0).contiguous()   # [1, H, V, d]
    res = dict(model=a.model, vocab=V, n_layers=be.L, n_kv_heads=be.H, head_dim=be.d, numbers_per_token=2 * be.L * C,
               log2_vocab=math.log2(V), configs={}, corpora={})
    tables, classes = {}, {}
    for c in a.configs:
        fn, bits, _ = quantizers.make(c)
        with torch.no_grad():
            _, vq = fn(v, v)
        rows = vq[0].transpose(0, 1).reshape(V, C).contiguous().cpu()
        inv, cnt = row_classes(rows)
        tables[c] = rows.numpy(); classes[c] = (inv, cnt)
        res["configs"][c] = dict(bits=bits, distinct=int(len(cnt)), colliding_tokens=int((cnt[inv] > 1).sum()), largest_class=int(cnt.max()))
        print(f"{c:20s} bits {bits:5.2f}  distinct rows {len(cnt)}/{V}  tokens in a collision class {int((cnt[inv] > 1).sum())}  largest class {int(cnt.max())}", flush=True)
    for ds in a.datasets:
        docs = text_sources.load_docs(a.corpora, ds)
        enc = be.encode_batch([t for _, t in docs[:a.unigram_docs]])
        flat = np.concatenate([np.asarray(e, dtype=np.int64) for e in enc])[:4_000_000]
        p = np.bincount(flat, minlength=V).astype(float); p /= p.sum()
        seqs, meta = text_sources.windows_from_docs(docs, be.encode_batch, a.windows, T, 7, ds in text_sources.FIRST_WINDOW_ONLY)
        seqs = torch.as_tensor(seqs, dtype=torch.long)
        with torch.no_grad():
            v0 = torch.cat([be.kv(seqs[i:i + 16])[0][1].float() for i in range(0, len(seqs), 16)])          # layer 1 values [S, H, T, d]
        flat_tab = v[0].transpose(0, 1).reshape(V, C)
        dev = float((v0.transpose(1, 2).reshape(len(seqs), T, C) - flat_tab[seqs.to(a.device)]).abs().max())
        r = dict(tokens_for_unigram=int(len(flat)), distinct_tokens=int((p > 0).sum()), windows=int(len(seqs)), seq_len=T,
                 documents=len(set(m[0] for m in meta)), max_abs_dev_cached_vs_table=dev, configs={})
        for c in a.configs:
            fn, _, _ = quantizers.make(c)
            inv, cnt = classes[c]
            pc = np.bincount(inv, weights=p, minlength=len(cnt))
            nz = p > 0
            h = float((p[nz] * np.log2(pc[inv][nz] / p[nz])).sum())
            with torch.no_grad():
                _, v0q = fn(v0, v0)
            rows = v0q.transpose(1, 2).reshape(len(seqs) * T, C).contiguous().cpu().numpy()
            lut = {}
            tab = tables[c]
            for tid in range(V):
                lut.setdefault(tab[tid].tobytes(), []).append(tid)
            ok = amb = miss = 0
            bad = []                                             # rows with no exact match in the table
            ids = seqs.reshape(-1).numpy()
            for i in range(len(ids)):
                cand = lut.get(rows[i].tobytes())
                if cand is None:
                    miss += 1; bad.append(i)
                elif len(cand) > 1:
                    amb += 1
                elif cand[0] == int(ids[i]):
                    ok += 1
                else:
                    miss += 1
            near = 0
            if bad:                                              # the cache and the table can differ in the last bit on a GPU:
                tb = torch.as_tensor(tab, device=a.device).double()   # decode those rows by the nearest table row instead
                rb = torch.as_tensor(rows[bad], device=a.device).double()
                for j0 in range(0, len(bad), 256):
                    nn_ = torch.cdist(rb[j0:j0 + 256], tb).argmin(1).cpu().numpy()
                    near += int((nn_ == ids[bad[j0:j0 + 256]]).sum())
                del tb, rb
            r["configs"][c] = dict(no_exact_match=len(bad), recovered_by_nearest_row=near, p_token_in_collision_class=float(p[cnt[inv] > 1].sum()), residual_token_entropy_bits=h,
                                   tokens=int(len(ids)), recovered=ok, ambiguous=amb, unmatched=miss)
            print(f"  {ds:12s} {c:20s} P(collision class) {float(p[cnt[inv] > 1].sum()):.2e}  H(S|Q(v(S))) {h:.2e} bits  "
                  f"read back {ok}/{len(ids)}, ambiguous {amb}, unmatched {miss}", flush=True)
            del lut
        res["corpora"][ds] = r
    res["elapsed_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
