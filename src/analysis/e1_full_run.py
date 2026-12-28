"""E1 full run: items 1-3 repeated with the selected candidate (Qwen4), 120b runs reused.

User approval 17.12.2026, total cap 6.77 USD (PLAN.md 6.3 pilot result):
  1. val/test originals and derived items: ONE process at a time, same concurrency as the
     original Phase 2 runs (serial, datasets one after another), for latency.
  2. train parts afterwards, 6 parallel (never together with step 1).
Per-run cap = the pilot-based estimate x 1.25; the whole run never exceeds 6.77 USD.
Test scores stay hidden (--hide-scores); afterwards health only (src.analysis.run_health).

  python -m src.analysis.e1_full_run serial
  python -m src.analysis.e1_full_run train [--parallel 6] [--datasets hotpotqa musique]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.budget import ledger
from src.config import load_config

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen/qwen4-35b-a3b"
SHORT = "qwen4"
TOTAL_CAP = 6.77
CEIL = 1.25
EST = {  # results/p2_e1_pilot_report.json, rerun_items_1_3.qwen4.parts (est_usd)
    ("hotpotqa", "main"): 0.1404, ("hotpotqa", "cache_eval"): 0.2063, ("hotpotqa", "train"): 0.8714,
    ("musique", "main"): 0.5072, ("musique", "cache_eval"): 0.7055, ("musique", "train"): 2.9836,
}


def spent_full(cfg):
    return sum(e["cost_usd"] for k, e in ledger(cfg)["per_log"].items()
               if k.startswith(f"p2_e1full_{SHORT}_"))


def cmd_for(ds, kind, part=None):
    py = sys.executable
    if kind == "train":
        dname, name = f"{ds}_p2t{part}", f"p2_e1full_{SHORT}_train_{ds}_p2t{part}"
        cap = EST[(ds, "train")] / 6 * CEIL
        extra = ["--splits", "train"]
    else:
        dname, name = f"{ds}_p2", f"p2_e1full_{SHORT}_{kind}_{ds}_p2"
        cap = EST[(ds, kind)] * CEIL
        extra = ["--splits", "val", "test"] + (["--cache-eval"] if kind == "cache_eval" else [])
    out = ROOT / "logs" / f"{name}.jsonl"
    cmd = [py, "-m", "src.run_agent", "--out", str(out), "--dataset", dname, *extra,
           "--models", MODEL, "--max-cost-usd", f"{cap:.4f}", "--hide-scores", "--check-after", "50"]
    return cmd, out, cap


def guard(cfg, caps):
    s = spent_full(cfg)
    if s + sum(caps) > TOTAL_CAP + 1e-9:
        raise SystemExit(f"E1 full run: spent {s:.4f} + caps {sum(caps):.4f} > {TOTAL_CAP}")


def serial():
    cfg = load_config()
    order = [(ds, k) for k in ("main", "cache_eval") for ds in ("hotpotqa", "musique")]
    for ds, kind in order:
        cmd, out, cap = cmd_for(ds, kind)
        guard(cfg, [cap])
        con = out.with_suffix(".console.txt")
        print(">>", out.name, "cap", round(cap, 4), time.strftime("%H:%M:%S"), flush=True)
        with open(con, "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        tail = con.read_text(encoding="utf-8", errors="replace")[-600:]
        print("   exit", rc, "|", tail.strip().splitlines()[-1] if tail.strip() else "", flush=True)
        if rc != 0 or "STOP" in tail.splitlines()[-1]:
            raise SystemExit(f"{out.name}: stopped (exit {rc}); see {con.name}")


def train(parallel, datasets):
    cfg = load_config()
    jobs = [(ds, k) for ds in datasets for k in range(1, 7)]
    running = []
    while jobs or running:
        while jobs and len(running) < parallel:
            ds, k = jobs.pop(0)
            cmd, out, cap = cmd_for(ds, "train", k)
            guard(cfg, [cap] + [c for _, _, c in running])
            con = out.with_suffix(".console.txt")
            f = open(con, "a", encoding="utf-8")
            print(">>", out.name, "cap", round(cap, 4), time.strftime("%H:%M:%S"), flush=True)
            running.append((subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT), out, cap))
            time.sleep(20)   # stagger start-up (model loading)
        time.sleep(15)
        for p, out, cap in list(running):
            if p.poll() is not None:
                print("   done", out.name, "exit", p.returncode, time.strftime("%H:%M:%S"), flush=True)
                running.remove((p, out, cap))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["serial", "train"])
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique"])
    a = ap.parse_args()
    serial() if a.step == "serial" else train(a.parallel, a.datasets)
