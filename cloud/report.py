"""Compute report from the queue markers fetched by cloud/fetch.sh.
    python cloud/report.py [--price_per_hour X]      (X = the instance's hourly price from the Lambda console)
Writes results/compute/jobs.csv and results/compute/summary.json. A job that needs a whole GPU (w = 2) is charged one
GPU for its duration; the others share a GPU in pairs and are charged half."""
import argparse, csv, glob, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--price_per_hour", type=float, default=None); ap.add_argument("--instance_start_utc", default="16:26")
a = ap.parse_args()
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
q = os.path.join(root, "results", "queue_remote")
jobs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(q, "jobs.jsonl")) if l.strip()}
rows, tot = [], {}
for f in sorted(glob.glob(os.path.join(q, "*.done")) + glob.glob(os.path.join(q, "*.failed"))):
    d = json.load(open(f)); j = jobs.get(d["id"], {})
    kind = d["id"].split("_")[0]
    gpu_s = d["seconds"] * (1.0 if j.get("w", 1) == 2 else 0.5)
    rows.append(dict(id=d["id"], kind=kind, status=os.path.splitext(f)[1][1:], gpu=d["gpu"], seconds=round(d["seconds"], 1), gpu_seconds=round(gpu_s, 1), finished_utc=d["finished"]))
    t = tot.setdefault(kind, dict(jobs=0, seconds=0.0, gpu_hours=0.0)); t["jobs"] += 1; t["seconds"] += d["seconds"]; t["gpu_hours"] += gpu_s / 3600
st = json.load(open(os.path.join(q, "status.json"))) if os.path.exists(os.path.join(q, "status.json")) else {}
os.makedirs(os.path.join(root, "results", "compute"), exist_ok=True)
with open(os.path.join(root, "results", "compute", "jobs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
s = dict(jobs_total=len(jobs), finished=len(rows), failed=[r["id"] for r in rows if r["status"] == "failed"], queue_counts=st.get("counts"),
         queue_time_utc=st.get("time"), by_kind=tot, gpu_hours_used=sum(t["gpu_hours"] for t in tot.values()), n_gpus=4,
         last_finish_utc=max(r["finished_utc"] for r in rows), price_per_hour=a.price_per_hour)
json.dump(s, open(os.path.join(root, "results", "compute", "summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in s.items() if k != "failed"}, indent=1)); print("failed:", s["failed"])
