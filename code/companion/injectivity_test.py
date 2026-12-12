"""
E0: is the quantized KV cache still an injective function of the token sequence?

In a pre-norm RoPE transformer the first layer's value row of position i is
    V_1[i] = W_V . norm(E[s_i]),
a function of the token s_i alone. With a per-token value quantizer (the KIVI layout, and the
FPGA format), the stored row is Q(V_1[i]) = Q(v(s_i)). So if the |V| quantized rows
{Q(v(a)) : a in vocabulary} are pairwise distinct, the compressed cache Z determines every cached
token, hence the whole cache X: H(X | Z) = 0 on the support, at that bit width.

This script enumerates the vocabulary and counts distinct rows, per quantizer config.
It also truncates to the first m sign bits to show where injectivity finally breaks.

  python injectivity_test.py --model HuggingFaceTB/SmolLM2-135M \
      --configs none int:8:32 int:4:32 int:3:32 int:2:32 int:1:32 intsym:4:32 e2m1:16 mxfp4
"""
import argparse, json, math, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM
import quantizers


def row_classes(m):
    """m: [N, D] tensor -> (class id per row, class sizes)."""
    a = np.ascontiguousarray(m.numpy())
    v = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    return inv.ravel(), cnt


def distinct_rows(m):
    """m: [N, D] tensor -> (#distinct rows, #rows that share their value with another row)."""
    inv, cnt = row_classes(m)
    return len(cnt), int((cnt[inv] > 1).sum())


def residual_entropy(m, p):
    """H(S | Q(v(S))) in bits and P(S in a collision class), for token probabilities p."""
    inv, cnt = row_classes(m)
    pc = np.bincount(inv, weights=p, minlength=len(cnt))
    nz = p > 0
    h = float((p[nz] * np.log2(pc[inv][nz] / p[nz])).sum())
    return h, float(p[cnt[inv] > 1].sum())


def corpus_unigram(model_name, vocab):
    """Token frequencies of the WikiText-2 test split under this model's tokenizer."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="np").input_ids[0]
    c = np.bincount(ids, minlength=vocab).astype(float)
    return c / c.sum(), len(ids), tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--configs", nargs="+", default=["none", "int:8:32", "int:4:32", "int:3:32", "int:2:32",
                                                     "int:1:32", "intsym:4:32", "e2m1:16", "mxfp4"])
    ap.add_argument("--recover", type=int, default=0, help="number of text windows for the end-to-end token recovery test")
    ap.add_argument("--recover_len", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    cfg = model.config
    H = cfg.num_attention_heads
    Hkv = getattr(cfg, "num_key_value_heads", H)
    d = cfg.hidden_size // H
    L = cfg.num_hidden_layers
    vocab = cfg.vocab_size
    layer0 = model.model.layers[0]
    with torch.no_grad():
        E = model.model.embed_tokens.weight                      # [V, hidden]
        v = layer0.self_attn.v_proj(layer0.input_layernorm(E))   # [V, Hkv*d]
        v = v.view(vocab, Hkv, d).transpose(0, 1).unsqueeze(0).contiguous()   # [1, Hkv, V, d], vocab as the token axis
        n_emb, dup_emb = distinct_rows(E)
    per_token_numbers = 2 * L * Hkv * d
    print(f"{a.model}: vocab {vocab}, layers {L}, kv heads {Hkv}, head dim {d}")
    print(f"  cache numbers per token: {per_token_numbers};  token identity: {math.log2(vocab):.1f} bits")
    print(f"  distinct embedding rows: {n_emb}/{vocab} ({dup_emb} tokens share an embedding with another token)")
    res = dict(model=a.model, vocab=vocab, n_layers=L, n_kv_heads=Hkv, head_dim=d,
               numbers_per_token=per_token_numbers, distinct_embeddings=n_emb, tokens_with_duplicate_embedding=dup_emb,
               configs={})
    p, n_corpus, tok = corpus_unigram(a.model, vocab)
    print(f"  corpus for token frequencies: WikiText-2 test, {n_corpus} tokens, {int((p > 0).sum())} distinct")
    print(f"\n{'config':14s} {'bits/elem':>9s} {'stored bits/token':>18s} {'distinct layer-1 V rows':>24s} "
          f"{'colliding tokens':>17s} {'P(colliding)':>13s} {'H(S|Q(v(S))) bits':>18s}")
    with torch.no_grad():
        for c in a.configs:
            fn, bits, parsed = quantizers.make(c)
            assert parsed["layout"] != "per_channel", "value grouping must be per token for this test"
            _, vq = fn(v, v)                                      # V is grouped along head_dim: each token on its own
            rows = vq[0].transpose(0, 1).reshape(vocab, Hkv * d)
            n, coll = distinct_rows(rows)
            h, pcoll = residual_entropy(rows, p)
            res["configs"][c] = dict(bits=bits, distinct=n, colliding_tokens=coll,
                                     stored_bits_per_token=bits * per_token_numbers,
                                     p_colliding=pcoll, residual_token_entropy_bits=h)
            print(f"{c:14s} {bits:9.2f} {bits*per_token_numbers:18.0f} {n:>17d}/{vocab} {coll:17d} {pcoll:13.2e} {h:18.2e}")
            if c == a.configs[-1]:
                inv, cnt = row_classes(rows)
                ids = np.nonzero(cnt[inv] > 1)[0]
                print(f"  colliding tokens under {c}: " + ", ".join(f"{i}:{tok.convert_ids_to_tokens(int(i))!r}" for i in ids[:24]))
                res["colliding_token_ids_last_config"] = [int(i) for i in ids]

        # where does injectivity break? keep only the sign of the first m coordinates of v(a)
        flat = v[0].transpose(0, 1).reshape(vocab, Hkv * d)
        print("\nsign bits of the first m coordinates of the layer-1 value row (m bits per token):")
        res["sign_bits"] = {}
        for m in (8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, Hkv * d):
            if m > Hkv * d:
                continue
            n, coll = distinct_rows((flat[:, :m] > 0).to(torch.uint8))
            res["sign_bits"][m] = dict(distinct=n, colliding_tokens=coll)
            print(f"  m = {m:4d}: {n:6d}/{vocab} distinct, {coll:6d} tokens collide")
    # end to end: quantize the cache of real text and read the tokens back from the stored first-layer value rows
    if a.recover:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        ids = tok("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt").input_ids[0]
        T = a.recover_len
        pick = np.sort(np.random.default_rng(0).choice(len(ids) // T, size=a.recover, replace=False))
        seqs = [ids[i * T:(i + 1) * T] for i in pick]
        print(f"\ntoken recovery from the quantized cache of {a.recover} windows x {T} tokens (exact row match against the quantized vocabulary table):")
        res["recovery"] = {}
        with torch.no_grad():
            caches = []
            for x in seqs:
                c = model(x.unsqueeze(0), use_cache=True).past_key_values
                k0, v0 = (c.layers[0].keys, c.layers[0].values) if hasattr(c, "layers") else (c.key_cache[0], c.value_cache[0])
                caches.append((k0, v0))
            # the cached first-layer value row equals the table row of its token
            dev = max(float((v0[0].transpose(0, 1).reshape(T, Hkv * d) - flat[x]).abs().max()) for x, (_, v0) in zip(seqs, caches))
            print(f"  max |cached V_1[i] - v(s_i)| over all positions: {dev:.2e}")
            res["max_dev_cached_vs_table"] = dev
            for c in a.configs:
                fn, bits, _ = quantizers.make(c)
                _, vq = fn(v, v)
                table = vq[0].transpose(0, 1).reshape(vocab, Hkv * d).contiguous().numpy()
                lut = {}
                for tid in range(vocab):
                    lut.setdefault(table[tid].tobytes(), []).append(tid)
                ok = amb = miss = 0
                for x, (k0, v0) in zip(seqs, caches):
                    _, v0q = fn(k0, v0)
                    rows = v0q[0].transpose(0, 1).reshape(T, Hkv * d).contiguous().numpy()
                    for i in range(T):
                        cand = lut.get(rows[i].tobytes())
                        if cand is None: miss += 1
                        elif len(cand) > 1: amb += 1
                        elif cand[0] == int(x[i]): ok += 1
                        else: miss += 1
                n = len(seqs) * T
                res["recovery"][c] = dict(tokens=n, recovered=ok, ambiguous=amb, unmatched=miss)
                print(f"  {c:14s} recovered {ok}/{n} tokens exactly, {amb} ambiguous, {miss} unmatched")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
