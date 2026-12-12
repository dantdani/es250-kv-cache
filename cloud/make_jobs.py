"""Job list of the 11 December sweep, in priority order. Writes JSON lines to stdout:
    python cloud/make_jobs.py > results/queue/jobs.jsonl      (safe while the queue runs: finished jobs keep their markers)
"""
import json
M = [("qwen05b", "Qwen/Qwen2.5-0.5B", 1), ("smol360m", "HuggingFaceTB/SmolLM2-360M", 1), ("qwen7b", "Qwen/Qwen2.5-7B", 2),
     ("smol135m", "HuggingFaceTB/SmolLM2-135M", 1), ("gpt2", "openai-community/gpt2", 1), ("mistral7b", "mistralai/Mistral-7B-v0.1", 2),
     ("gpt2medium", "openai-community/gpt2-medium", 1), ("tinyllama11b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", 1),
     ("qwen15b", "Qwen/Qwen2.5-1.5B", 1), ("gpt2large", "openai-community/gpt2-large", 1), ("smol17b", "HuggingFaceTB/SmolLM2-1.7B", 1),
     ("gpt2xl", "openai-community/gpt2-xl", 1)]
HFID = {t: h for t, h, _ in M}; W = {t: w for t, _, w in M}
PY = ".venv_gpu/bin/python"
CORE = "int:2:32 int:3:32 int:4:32 int:6:32 int:8:32 fp16 pow2:8:8:per_token pow2:4:8:per_token int:4:32:per_token int:4:32@k int:4:32@v int:8:32@k int:8:32@v"
BITS = " ".join(f"int:{b}:32" for b in range(1, 9)) + " fp16 pow2:8:8:per_token pow2:4:8:per_token int:4:32:per_token"
jobs = []


def stats(ds, n, T):
    for t, h, w in M:
        jobs.append(dict(id=f"stats_{t}_{ds}", w=w, cmd=f"{PY} code/stream_stats.py --device cuda:0 --corpora data/corpora --model {h} "
                                                       f"--dataset {ds} --n_seqs {n} --seq_len {T} --out results/stream/{t}/{ds}"))


def cuts2k(t):
    return "128 256 512 1022" if t.startswith("gpt2") else "128 256 512 1024 2046" if t == "tinyllama11b" else "128 256 512 1024 2048"


WIDE = {"gpt2large", "gpt2xl", "smol17b", "gpt2medium"}   # many channels: these need a whole GPU for KL/TV and coders


def pred(tag, t, args):
    jobs.append(dict(id=f"pred_{t}_{tag}", w=2 if t in WIDE - {"gpt2medium"} else W[t], cmd=f"{PY} code/pred_stream.py --device cuda:0 --corpora data/corpora --model {HFID[t]} "
                                                       f"{args} --out results/pred/{t}/{tag}"))


stats("wikitext2_orig", 48, 256)
stats("c4", 4096, 512)
stats("wikitext2", 4096, 512)
for t, _, _ in M:                                    # main KL/TV runs: 1,024 independent documents, 1-8 bits, keys / values, persistent, greedy
    pred("fineweb_2k", t, f"--dataset fineweb_edu --n_seqs 1024 --cuts {cuts2k(t)} --kept_n 256 --gen_n 256")
for t, h, w in M:                                    # token recoverability: more formats, four text sources (RoPE models)
    if not t.startswith("gpt2"):
        jobs.append(dict(id=f"inj_{t}", w=w, cmd=f"{PY} code/injectivity_ext.py --device cuda:0 --corpora data/corpora --model {h} --out results/injectivity/{t}.json"))
for t, h, w in M:                                    # coders with memory (calibration / evaluation documents), all models
    jobs.append(dict(id=f"coders_{t}", w=2 if t in WIDE else w, cmd=f"cd code && ../{PY} coders.py --model {h} --dataset wikitext2 --corpora ../data/corpora --n_cal 64 --n_eval 64 "
                                                f"--seq_len 512 --device cuda:0 --dtype float32 --batch 32 --mem_gb 20 --out ../results/coders_gpu/{t}_wikitext2.json"))
stats("fineweb_edu", 4096, 512)
stats("generated", 1024, 512)
for t, c in [("qwen05b", "4096 8192 16384"), ("smol360m", "4096 8190"), ("qwen7b", "4096 8192"), ("smol135m", "4096 8190"),
             ("mistral7b", "4096 8192"), ("qwen15b", "4096 8192 16384"), ("smol17b", "4096 8190")]:
    pred("pg19_long", t, f"--dataset pg19 --n_seqs 100 --cuts {c} --kept_n 16 --gen_n 0 --configs {CORE}")
    jobs[-1]["w"] = 2                                # long contexts need a whole GPU
stats("pg19", 4096, 512)
for t in ("qwen05b", "smol360m", "gpt2", "qwen7b"):  # inference precision controls
    c = "512 1022" if t == "gpt2" else "512 2048"
    pred("prec_cmp", t, f"--dataset fineweb_edu --n_seqs 256 --cuts {c} --kept_n 0 --gen_n 0 --configs {CORE} --compare_dtype bfloat16 float16")
    for dt in ("bfloat16", "float16"):
        pred(f"prec_{dt}", t, f"--dataset fineweb_edu --n_seqs 256 --cuts {c} --kept_n 64 --gen_n 0 --configs {CORE} --dtype {dt}")
stats("syn_unigram", 1024, 512)
stats("syn_uniform", 1024, 512)
for t, _, _ in M:                                    # second text source for the KL/TV curves
    pred("wikitext2_2k", t, f"--dataset wikitext2 --n_seqs 512 --cuts {cuts2k(t)} --kept_n 0 --gen_n 0 --configs {BITS}")
for j in jobs:
    if j["id"].startswith("stats_") and j["id"].endswith("_generated") and j["id"].split("_")[1] in WIDE:
        j["w"] = 2
    if j["w"] == 1:                                  # two jobs per GPU: cap each at 48% of the card
        j["cmd"] = j["cmd"].replace(PY, "ES250_MEM_FRACTION=0.48 " + PY, 1) if not j["cmd"].startswith("cd code") else j["cmd"].replace("../" + PY, "ES250_MEM_FRACTION=0.48 ../" + PY, 1)
    print(json.dumps(j))
