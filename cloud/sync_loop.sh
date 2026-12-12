#!/bin/bash
# Every 5 minutes: copy finished results from the instance and refresh every table. Exits when the queue is empty,
# when a job has failed, or after the given number of minutes (default 30).
#   bash cloud/sync_loop.sh ubuntu@<ip> [minutes]
HOST=${1:?host}; MAXMIN=${2:-30}
cd "$(dirname "$0")/.."; PY=.venv/bin/python; T0=$(date +%s)
while true; do
  bash cloud/fetch.sh "$HOST" > /dev/null 2>&1
  (cd code && ../$PY analyze_stream.py --runs ../results/stream --out ../results/analysis > /dev/null 2>&1
   ls ../results/pred/*/*/meta.json > /dev/null 2>&1 && ../$PY analyze_pred.py --runs ../results/pred --out ../results/analysis_pred > /dev/null 2>&1
   [ -f make_stream_figs.py ] && ../$PY make_stream_figs.py --analysis ../results/analysis --out ../results/figures_stream > /dev/null 2>&1
   [ -f make_pred_figs.py ] && [ -f ../results/analysis_pred/oneshot.csv ] && ../$PY make_pred_figs.py --analysis ../results/analysis_pred --out ../results/figures_pred > /dev/null 2>&1)
  $PY cloud/matrix.py > /dev/null 2>&1; $PY cloud/report.py > /dev/null 2>&1
  S=$($PY -c "
import json, glob
jobs = [json.loads(l)['id'] for l in open('results/queue_remote/jobs.jsonl') if l.strip()]
done = {f.split('/')[-1][:-5] for f in glob.glob('results/queue_remote/*.done')}; failed = {f.split('/')[-1][:-7] for f in glob.glob('results/queue_remote/*.failed')}
run = len(json.load(open('results/queue_remote/status.json')).get('running', {}))
print(len(done), run, len([j for j in jobs if j not in done and j not in failed]) - run, len(failed))")
  set -- $S
  echo "$(date +%H:%M) done $1 running $2 pending $3 failed $4"
  [ "$4" != "0" ] && { echo "FAILED JOBS"; exit 0; }
  [ "$2" = "0" ] && [ "$3" -le 0 ] && { echo "QUEUE EMPTY"; exit 0; }
  [ $(( ($(date +%s) - T0) / 60 )) -ge "$MAXMIN" ] && exit 0
  sleep 300
done
