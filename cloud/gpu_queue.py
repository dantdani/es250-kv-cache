"""
Dynamic job queue for a multi-GPU box. One process, two slots per GPU.

    python cloud/gpu_queue.py --jobs results/queue/jobs.jsonl --gpus 0 1 2 3

jobs.jsonl: one JSON object per line: {"id": "...", "w": 1 or 2, "cmd": "..."}. w = 2 jobs need a whole GPU.
A free slot takes the first pending job that fits its GPU. GPUs listed in --big prefer w = 2 jobs while any
are pending, the others prefer w = 1 jobs; a GPU takes the other kind as soon as its own kind runs out.
The file is re-read whenever a slot is free, so jobs can be appended while the queue runs.
Per job: results/queue/<id>.done or .failed (JSON: exit code, seconds, GPU), log in results/logs/jobs/<id>.log.
Create results/queue/STOP to let running jobs finish and exit. status.json is rewritten on every change.
"""
import argparse, json, os, subprocess, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True)
ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--big", type=int, nargs="*", default=[0, 1])
ap.add_argument("--slots", type=int, default=2)
a = ap.parse_args()
Q = os.path.dirname(os.path.abspath(a.jobs))
LOGS = os.path.join(Q, "..", "logs", "jobs")
os.makedirs(LOGS, exist_ok=True)
lock = threading.Lock()
used = {g: 0 for g in a.gpus}
running = {}
t_start = time.time()


def read_jobs():
    out = []
    try:
        for line in open(a.jobs):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    except FileNotFoundError:
        pass
    return out


def state(j):
    for s in ("done", "failed"):
        if os.path.exists(os.path.join(Q, f"{j['id']}.{s}")):
            return s
    return "running" if j["id"] in running else "pending"


def write_status():
    jobs = read_jobs()
    st = {}
    for j in jobs:
        st.setdefault(state(j), []).append(j["id"])
    json.dump(dict(time=time.strftime("%H:%M:%S"), uptime_s=time.time() - t_start, counts={k: len(v) for k, v in st.items()},
                   running={k: v for k, v in running.items()}, failed=st.get("failed", []), pending=st.get("pending", [])[:400]),
              open(os.path.join(Q, "status.json"), "w"), indent=1)


def pick(g):
    jobs = [j for j in read_jobs() if state(j) == "pending"]
    free = a.slots - used[g]
    fit = [j for j in jobs if j.get("w", 1) <= free]
    if not fit:
        return None
    pref = 2 if g in a.big else 1
    mine = [j for j in fit if j.get("w", 1) == pref]
    if mine:
        return mine[0]
    if any(j.get("w", 1) == pref for j in jobs):          # my kind is pending but does not fit yet: keep the GPU for it
        return None
    return fit[0]


def worker(g):
    while not os.path.exists(os.path.join(Q, "STOP")):
        with lock:
            j = pick(g)
            if j:
                w = j.get("w", 1)
                used[g] += w
                running[j["id"]] = dict(gpu=g, started=time.strftime("%H:%M:%S"))
                write_status()
        if not j:
            time.sleep(5)
            continue
        t0 = time.time()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        with open(os.path.join(LOGS, j["id"] + ".log"), "a") as lf:
            rc = subprocess.call(j["cmd"], shell=True, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        with lock:
            used[g] -= w
            running.pop(j["id"], None)
            json.dump(dict(id=j["id"], rc=rc, seconds=time.time() - t0, gpu=g, finished=time.strftime("%H:%M:%S")),
                      open(os.path.join(Q, f"{j['id']}.{'done' if rc == 0 else 'failed'}"), "w"))
            write_status()
        print(f"{time.strftime('%H:%M:%S')} gpu{g} {j['id']} rc={rc} {time.time() - t0:.0f}s", flush=True)


ths = [threading.Thread(target=worker, args=(g,), daemon=True) for g in a.gpus for _ in range(a.slots)]
for t in ths:
    t.start()
    time.sleep(0.5)
for t in ths:
    t.join()
