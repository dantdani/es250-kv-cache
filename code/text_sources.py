"""
Token sequences for the expanded runs (11 December 2026), with a manifest of where every sequence came from.

    seqs, meta = get_sequences(name, encode, n, T, seed, corpora_dir, ...)

`encode(text) -> list[int]` is the model's tokenizer without special tokens. `meta` has one entry per
sequence: (document id, token offset inside the document). Sequences are ordered so that the first k
sequences come from as many different documents as possible: a pass over the shuffled documents takes one
window from each, the next pass a second window, and so on. Windows never overlap.

Sources (text is read from <corpora_dir>/<name>.jsonl, written once by prepare_corpora.py):
    wikitext2      WikiText-2 raw, train + validation + test; a document is an article
    c4             C4 English validation, shard 0; a document is a web page (first window only)
    fineweb_edu    FineWeb-Edu sample-10BT, first rows of shard 0; a document is a page (first window only)
    pg19           PG-19 test books; many windows per book, so few independent documents
    tinystories    TinyStories validation text; a document is a story (only used with other tokenizers)
Synthetic (no text):
    syn_uniform    tokens drawn uniformly from the ids that occur in WikiText-2 under this tokenizer
    syn_unigram    tokens drawn independently from the WikiText-2 unigram distribution
"""
import json, os
import numpy as np

FIRST_WINDOW_ONLY = {"c4", "fineweb_edu"}


def load_docs(corpora_dir, name):
    docs = []
    with open(os.path.join(corpora_dir, name + ".jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs.append((d["id"], d["text"]))
    return docs


def windows_from_docs(docs, encode_batch, n, T, seed, first_only, skip=0, max_docs=None):
    """docs: list of (id, text). Returns int64 array [m, T] (m <= n) and a list of (doc id, offset)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    if max_docs:
        order = order[:max_docs]
    toks = {}                                               # document index -> token ids (lazy, in batches)
    out, meta = [], []

    def ensure(idx_list):
        need = [i for i in idx_list if i not in toks]
        for j in range(0, len(need), 256):
            part = need[j:j + 256]
            enc = encode_batch([docs[i][1] for i in part])
            for i, e in zip(part, enc):
                toks[i] = np.asarray(e, dtype=np.int64)

    if first_only:
        for j in range(0, len(order), 512):
            part = [int(i) for i in order[j:j + 512]]
            ensure(part)
            for i in part:
                if len(toks[i]) >= skip + T:
                    out.append(toks[i][skip:skip + T]); meta.append((docs[i][0], skip))
                    if len(out) == n:
                        return np.stack(out), meta
                toks[i] = None
        return (np.stack(out) if out else np.zeros((0, T), np.int64)), meta
    ensure([int(i) for i in order])
    nwin = {int(i): (len(toks[int(i)]) - skip) // T for i in order}
    offs = {i: rng.permutation(k) for i, k in nwin.items() if k > 0}     # window order inside each document
    p = 0
    while len(out) < n:
        added = False
        for i in order:
            i = int(i)
            if i in offs and p < len(offs[i]):
                o = skip + int(offs[i][p]) * T
                out.append(toks[i][o:o + T]); meta.append((docs[i][0], o)); added = True
                if len(out) == n:
                    break
        if not added:
            break
        p += 1
    return (np.stack(out) if out else np.zeros((0, T), np.int64)), meta


def get_sequences(name, encode_batch, n, T, seed, corpora_dir, vocab_ids=None):
    if name in ("syn_uniform", "syn_unigram"):
        docs = load_docs(corpora_dir, "wikitext2")
        enc = encode_batch([t for _, t in docs[:200]])
        flat = np.concatenate([np.asarray(e, dtype=np.int64) for e in enc])
        ids, cnt = np.unique(flat, return_counts=True)
        rng = np.random.default_rng(seed)
        p = None if name == "syn_uniform" else cnt / cnt.sum()
        seqs = rng.choice(ids, size=(n, T), p=p)
        return seqs, [(f"{name}:{i}", 0) for i in range(n)]
    docs = load_docs(corpora_dir, name)
    return windows_from_docs(docs, encode_batch, n, T, seed, name in FIRST_WINDOW_ONLY)
