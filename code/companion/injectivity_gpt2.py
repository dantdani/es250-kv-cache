"""
E0 for GPT-2, where position is added to the token embedding before the first layer.

The first-layer value row of position i is  v(a, i) = W_V . LN(wte[a] + wpe[i]):  a function of the token AND of
its position. The row index in the cache is the position, so a decoder knows i, and the question becomes, for each
position i separately: are the |V| stored rows {Q(v(a, i)) : a in vocabulary} pairwise distinct?
Enumerating every position is 51 million rows, so a set of positions is tested, and tokens of real text are read
back from the quantized cache at those positions.

  python injectivity_gpt2.py --model openai-community/gpt2 --out ../results/injectivity_gpt2.json
"""
import argparse, json, math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantizers
from injectivity_test import row_classes, distinct_rows, residual_entropy, corpus_unigram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai-community/gpt2")
    ap.add_argument("--configs", nargs="+", default=["none", "int:8:32", "int:4:32", "int:3:32", "int:2:32", "int:1:32", "intsym:4:32", "e2m1:16", "mxfp4"])
    ap.add_argument("--positions", type=int, nargs="+", default=[0, 1, 2, 7, 31, 127, 255, 511, 1023])
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    cfg = model.config
    H, L, vocab, D = cfg.n_head, cfg.n_layer, cfg.vocab_size, cfg.n_embd
    d = D // H
    tr = model.transformer
    p, n_corpus, tok = corpus_unigram(a.model, vocab)
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt").input_ids[0]
    T = cfg.n_positions
    pick = np.sort(np.random.default_rng(0).choice(len(ids) // T, size=min(a.windows, len(ids) // T), replace=False))
    seqs = torch.stack([ids[i * T:(i + 1) * T] for i in pick])
    res = dict(model=a.model, vocab=vocab, n_layers=L, n_heads=H, head_dim=d, numbers_per_token=2 * L * H * d, positions=a.positions,
               windows=int(len(seqs)), corpus_tokens=int(n_corpus), configs={c: {} for c in a.configs})
    print(f"{a.model}: vocab {vocab}, layers {L}, heads {H}, head dim {d}; {len(seqs)} windows of {T} tokens")
    with torch.no_grad():
        v0 = torch.cat([getattr(c := model(seqs[i:i + 8], use_cache=True).past_key_values, "self_attention_cache", c).layers[0].values
                        for i in range(0, len(seqs), 8)], 0)                            # [S, H, T, d]
        dev = 0.0
        for i in a.positions:
            vi = tr.h[0].attn.c_attn(tr.h[0].ln_1(tr.wte.weight + tr.wpe.weight[i]))[:, 2 * D:]      # [V, D]
            vi = vi.view(vocab, H, d).transpose(0, 1).unsqueeze(0).contiguous()                       # [1, H, V, d]
            cached = v0[:, :, i].transpose(0, 1).unsqueeze(0).contiguous()                            # [1, H, S, d]: windows as the token axis
            dev = max(dev, float((cached[0].transpose(0, 1).reshape(len(seqs), D) - vi[0].transpose(0, 1).reshape(vocab, D)[seqs[:, i]]).abs().max()))
            for c in a.configs:
                fn, bits, parsed = quantizers.make(c)
                assert parsed["layout"] != "per_channel"
                rows = fn(vi, vi)[1][0].transpose(0, 1).reshape(vocab, D)
                n, coll = distinct_rows(rows)
                h, pcoll = residual_entropy(rows, p)
                table = rows.contiguous().numpy()
                lut = {}
                for tid in range(vocab):
                    lut.setdefault(table[tid].tobytes(), []).append(tid)
                got = fn(cached, cached)[1][0].transpose(0, 1).reshape(len(seqs), D).contiguous().numpy()
                ok = amb = miss = 0
                for s in range(len(seqs)):
                    cand = lut.get(got[s].tobytes())
                    if cand is None: miss += 1
                    elif len(cand) > 1: amb += 1
                    elif cand[0] == int(seqs[s, i]): ok += 1
                    else: miss += 1
                res["configs"][c][str(i)] = dict(bits=bits, distinct=n, colliding_tokens=coll, p_colliding=pcoll, residual_token_entropy_bits=h,
                                                 recovered=ok, ambiguous=amb, unmatched=miss, tokens=int(len(seqs)))
            print(f"  position {i:4d}: " + "  ".join(f"{c} {res['configs'][c][str(i)]['distinct']}/{vocab} H={res['configs'][c][str(i)]['residual_token_entropy_bits']:.1e} "
                                                    f"rec {res['configs'][c][str(i)]['recovered']}/{len(seqs)}" for c in a.configs[:4]), flush=True)
        res["max_dev_cached_vs_table"] = dev
    for c in a.configs:
        r = res["configs"][c].values()
        print(f"{c:14s} distinct min {min(x['distinct'] for x in r)}/{vocab}  max residual entropy {max(x['residual_token_entropy_bits'] for x in r):.2e} bits  "
              f"recovered {sum(x['recovered'] for x in r)}/{sum(x['tokens'] for x in r)}  ambiguous {sum(x['ambiguous'] for x in r)}  unmatched {sum(x['unmatched'] for x in r)}")
    print(f"max |cached row - table row| {dev:.2e}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
