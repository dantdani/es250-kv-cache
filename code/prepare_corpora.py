"""
Write the text corpora used by stream_stats.py as <out>/<name>.jsonl (one {"id", "text"} per line).
Run once per machine; the selection is deterministic, so every machine gets the same documents.

    python prepare_corpora.py --out ../data/corpora [--only wikitext2 c4 ...] [--tinystories path/to/TinyStories-valid.txt]

    wikitext2    Salesforce/wikitext, wikitext-2-raw-v1, train + validation + test, split into articles
    c4           allenai/c4, en/c4-validation.00000-of-00008.json.gz, first 30,000 pages
    fineweb_edu  HuggingFaceFW/fineweb-edu, sample/10BT/000_00000.parquet, first 30,000 rows
    pg19         emozilla/pg19-test (the 100 test books of PG-19)
    tinystories  local TinyStories-valid.txt, first 30,000 stories
"""
import argparse, gzip, json, os, re


def write(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, t in rows:
            f.write(json.dumps({"id": i, "text": t}, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"{path}: {sum(1 for _ in open(path, encoding='utf-8'))} documents, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def wikitext2():
    from datasets import load_dataset
    rows = []
    for split in ("train", "validation", "test"):
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        cur, k = [], 0
        for line in ds["text"]:
            if re.match(r"^ = [^=].* = \n?$", line) and cur:        # a top-level title starts a new article
                rows.append((f"wikitext2/{split}/{k}", "".join(cur).strip())); k += 1; cur = []
            cur.append(line)
        if cur:
            rows.append((f"wikitext2/{split}/{k}", "".join(cur).strip()))
    return [(i, t) for i, t in rows if t]


def c4(n=30000):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for k, line in enumerate(f):
            if k >= n:
                break
            d = json.loads(line)
            rows.append((f"c4/validation-00000/{k}|{d.get('url', '')}", d["text"]))
    return rows


def fineweb_edu(n=30000):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    rows = []
    with fs.open("datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet", "rb") as f:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["id", "text"]).to_pydict()
            for i, x in zip(t["id"], t["text"]):
                rows.append((f"fineweb_edu/sample-10BT-000_00000/{i}", x))
            if len(rows) >= n:
                break
    return rows[:n]


def pg19():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("emozilla/pg19-test", "data/test-00000-of-00001-29a571947c0b5ccc.parquet", repo_type="dataset")
    t = pq.read_table(p).to_pydict()
    return [(f"pg19/test/{k}|{t['short_book_title'][k]}", t["text"][k]) for k in range(len(t["text"]))]


def tinystories(path, n=30000):
    raw = open(path, encoding="utf-8", errors="replace").read()
    parts = [s.strip() for s in raw.split("<|endoftext|>")]
    parts = [s for s in parts[1:-1] if s][:n]
    return [(f"tinystories/valid/{k}", s) for k, s in enumerate(parts)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=["wikitext2", "c4", "fineweb_edu", "pg19"])
    ap.add_argument("--tinystories", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fns = dict(wikitext2=wikitext2, c4=c4, fineweb_edu=fineweb_edu, pg19=pg19)
    for name in a.only:
        path = os.path.join(a.out, name + ".jsonl")
        if os.path.exists(path):
            print(f"{path}: exists", flush=True)
            continue
        try:
            write(path, fns[name]())
        except Exception as e:                                    # one corpus failing must not stop the others
            print(f"!!! {name} failed: {type(e).__name__}: {e}", flush=True)
    if a.tinystories:
        path = os.path.join(a.out, "tinystories.jsonl")
        if not os.path.exists(path):
            write(path, tinystories(a.tinystories))
