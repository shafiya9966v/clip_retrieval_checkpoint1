"""Time the real `search` command: cold start, then 3 warm passes.

Usage: python bench.py <name>      (writes results/cp4_<name>_*.json)
No answer or result caching is used; the operating system may cache files.
"""
import json
import re
import subprocess
import sys
import time

import numpy as np

from clip_retrieval.contact_sheet import build_contact_sheet

INDEX, PASSES = "index_cp3", 3
name = sys.argv[1]

with open("all_public.json", encoding="utf-8-sig") as f:
    queries = json.load(f)
n = len(queries)
warmup = {"id": "warmup", "text": queries[0]["text"]}
with open("queries_bench.json", "w", encoding="utf-8") as f:
    json.dump([warmup] + queries * PASSES, f)

command = [sys.executable, "-u", "main.py", "search", "--index", INDEX,
           "--queries", "queries_bench.json", "--out", "bench_answers.json"]
line_re = re.compile(r"\[search\] (\S+): (?:FOUND|NOT_FOUND) .*latency=([\d.]+)ms")

start = time.perf_counter()
cold_s, latencies = None, []
with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
        match = line_re.match(line)
        if not match:
            continue
        if match.group(1) == "warmup":
            cold_s = time.perf_counter() - start
        else:
            latencies.append(float(match.group(2)) / 1000)
if proc.returncode != 0 or len(latencies) != n * PASSES:
    raise SystemExit(f"Benchmark failed: {len(latencies)} timings")

with open("bench_answers.json", encoding="utf-8") as f:
    answers = json.load(f)[1:]
passes = [answers[i * n:(i + 1) * n] for i in range(PASSES)]

report = {
    "queries": n,
    "passes": PASSES,
    "cold_start_s": round(cold_s, 2),
    "warm_median_s": round(float(np.median(latencies)), 2),
    "warm_p95_s": round(float(np.percentile(latencies, 95)), 2),
    "warm_mean_s": round(float(np.mean(latencies)), 2),
    "answers_same_in_all_passes": passes[0] == passes[1] == passes[2],
    "latencies_s": [round(x, 3) for x in latencies],
}
with open(f"results/cp4_{name}_timing.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
with open(f"results/cp4_{name}_answers.json", "w", encoding="utf-8") as f:
    json.dump(passes[0], f, indent=2)

with open(f"{INDEX}/frames_meta.json", encoding="utf-8") as f:
    frame_ids = {(m["video_id"], m["timestamp_s"]): m["frame_index"] for m in json.load(f)}
entries = []
for a in passes[0]:
    if a["status"] == "FOUND":
        entries.append({**a, "frame_index": frame_ids[(a["video_id"], a["time_s"])]})
    else:
        entries.append(a)
build_contact_sheet(entries, INDEX, f"results/cp4_{name}_sheet.png")

print({k: v for k, v in report.items() if k != "latencies_s"})