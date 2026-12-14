#!/usr/bin/env python3
"""Read-only Colab watchdog. Emits JSON observations and verifiable terminal results."""
import argparse
import json
import math
import re
import time

from sakae_launch import Colab, HEART, LOG, Transport, legacy_worker
from sakae_sync import temporary


def observe(c, attempt, previous=None, now=None, *, legacy=False):
    endpoint = c.status()
    if endpoint is None:
        return {"phase": "absent", "alerts": ["session missing"]}
    with temporary(c.directory) as tmp:
        try:
            c.download("/content/" + ("sakar_heartbeat.json" if legacy else HEART), tmp / "beat")
            h = json.loads((tmp / "beat").read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            return {"phase": "unknown", "alerts": ["heartbeat unavailable"]}
        if h.get("run_id") != c.run_id or h.get("attempt") != attempt:
            return {"phase": "unknown", "alerts": ["heartbeat belongs to another attempt"]}
        alarms = set()
        try:
            c.download("/content/" + ("sakar_train.log" if legacy else LOG), tmp / "log")
            with (tmp / "log").open(errors="replace") as log:
                for line in log:
                    if re.search(r"\bnan\b|non[- ]finite", line, re.I):
                        alarms.add("NaN")
                    if re.search(r"\boom\b|out of memory|OutOfMemoryError", line, re.I):
                        alarms.add("OOM")
        except (OSError, Transport):
            alarms.add("training log unavailable")
    now = time.time() if now is None else now
    phase = h["phase"]
    ts = h["timestamp"]
    step = h["step"]
    if not math.isfinite(ts) or ts > now + 30 or type(step) is not int or step < 0:
        raise ValueError("invalid heartbeat timestamp or step")
    age = now - ts
    if phase not in {"finished", "failed"}:
        if age > 120:
            alarms.add("heartbeat stale")
        if phase == "training" and now - h["progress_at"] > 120:
            alarms.add("step stalled")
    if h.get("failed_phase") == "artifact_integrity":
        alarms.add("artifact integrity failure")
    elif h.get("sync_error"):
        alarms.add("artifact transfer requires retry")
    rate = delta = eta = None
    if previous and previous.get("attempt") == attempt:
        dt = ts - previous["timestamp"]
        if dt > 0:
            rate = (step - previous["step"]) / dt
            if h.get("vram_gib") is not None and previous.get("vram_gib") is not None:
                delta = (h["vram_gib"] - previous["vram_gib"]) * 60 / dt
            if rate > 0 and h["total_steps"] >= step:
                eta = (h["total_steps"] - step) / rate
    code = h.get("exit_code")
    if phase == "finished" and (type(code) is not int or code != 0):
        raise ValueError("terminal heartbeat missing verified exit code zero")
    if phase == "failed" and (type(code) is not int or code == 0):
        raise ValueError("failed heartbeat missing nonzero exit code")
    return dict(h, endpoint=endpoint, alerts=sorted(alarms), heartbeat_age_s=round(age, 2),
                steps_per_s=rate, eta_s=eta, vram_gib_per_min=delta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval", type=float, default=15)
    a = p.parse_args()
    c = Colab(a.run_id)
    previous = None
    while True:
        record = json.loads((c.directory / "intent.json").read_bytes())
        try:
            sample = observe(c, record["attempt"], previous, legacy=legacy_worker(record))
        except (Transport, FileNotFoundError) as e:
            sample = {"phase": "unknown", "alerts": [str(e)]}
        print(json.dumps(sample), flush=True)
        if sample["phase"] == "finished":
            return
        if sample["phase"] == "failed":
            raise SystemExit(1)
        if a.once:
            raise SystemExit(2 if sample["alerts"] else 0)
        if sample.get("timestamp") is not None:
            previous = sample
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
