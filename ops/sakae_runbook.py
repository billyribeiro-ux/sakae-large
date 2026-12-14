#!/usr/bin/env python3
"""Recoverable controller. Its durable intent binds one run to one spec and VM attempt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import subprocess
import os
import fcntl
import time
import uuid

from sakae_launch import (AllocationRefused, Busy, Colab, ResourceGate, Transport, dispatch, pid_lock,
                          legacy_worker, stage_app, unlocked_after_loss, validate_spec, vm_cache_ready, vm_gate)
from sakae_monitor import observe
import sakae_sync as sync


def read_record(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def write(c, record):
    sync.atomic(c.directory / "intent.json", sync.canonical(record))


class OutboxUnavailable(Transport):
    pass


class Outbox:
    def __init__(self, c, record):
        self.c = c
        prefix = "sakar" if legacy_worker(record) else "sakae"
        self.root = f"/content/{prefix}-outbox-{record['attempt']}/"

    def get(self, key, dest):
        try:
            self.c.download(self.root + sync.safe_key(key), dest)
        except (Transport, OSError) as exc:
            raise OutboxUnavailable(f"unreadable outbox key {key}: {exc}") from exc


def pull(c, store, record, final=False, *, owner_gone=False):
    """Enumerate only completed checkpoint commits. A disappearing VM never commits partial data."""
    source = Outbox(c, record)
    report_path = c.directory / "quarantine" / (record["attempt"] + ".json")
    report = read_record(report_path) or {"attempt": record["attempt"], "candidates": {}}
    rejected = report["candidates"]

    def quarantine(candidate, exc):
        if not owner_gone:
            raise Transport(f"outbox candidate unreadable: {candidate}: {exc}") from exc
        rejected[candidate] = str(exc)
        sync.atomic(report_path, sync.canonical(report))
        print(json.dumps({"phase": "outbox quarantined", "candidate": candidate,
                          "attempt": record["attempt"], "reason": str(exc)}), flush=True)

    prefix = record["prefix"]
    keys = []
    try:
        listing = source.root + prefix + "/checkpoints"
        rows = [] if listing in rejected else c.call("ls", listing).splitlines()
    except FileNotFoundError:
        rows = []
    except (Transport, OSError) as exc:
        quarantine(listing, exc)
        rows = []
    for row in rows:
        if re.fullmatch(r"(sft|divpo)-\d{12}/", row):
            keys.append(prefix + "/checkpoints/" + row + sync.SUMS)
    if final:
        keys.append(prefix + "/final/" + sync.SUMS)
    for key in keys:
        if key in record["mirrored"] or key in rejected:
            continue
        try:
            if key.startswith(prefix + "/checkpoints/"):
                stage, step = key.split("/")[-2].split("-")
                body = sync.checkpoint_body(source, prefix, stage, int(step), key)
            else:
                body = sync.load_manifest(source, key)
                if body["identity"] != prefix or body["kind"] != "final":
                    raise sync.IntegrityError("wrong outbox final identity")
        except (sync.IntegrityError, OutboxUnavailable) as exc:
            quarantine(key, exc)
            continue
        for attempt in range(1, 4):
            try:
                sync.mirror(source, store, key, body)
            except (sync.SourceIntegrityError, OutboxUnavailable) as exc:
                quarantine(key, exc)
                break
            except sync.IntegrityError as exc:
                if attempt == 3:
                    raise sync.IntegrityError(f"mirror {key} failed after {attempt} attempts: {exc}") from exc
            else:
                record["mirrored"].append(key)
                write(c, record)
                break
    return bool(rejected)


def pull_current(run_id, store):
    c = Colab(run_id)
    with pid_lock(c.directory):
        r = read_record(c.directory / "intent.json")
        if not r:
            raise ValueError("run has no pending intent")
        configured = sync.backend(r["payload"]["spec"]["store"])
        if not isinstance(store, sync.Files) or not isinstance(configured, sync.Files) or (
                store.root.resolve() != configured.root.resolve()):
            raise ValueError("pull requires this run's configured file mirror")
        status = observe(c, r["attempt"], legacy=legacy_worker(r))
        pull(c, store, r, final=status["phase"] == "finished")


def upload_chunks(c, store, bodies, attempt):
    hashes = {part for body in bodies if body for f in body["files"].values() for part in f["parts"]}
    with sync.temporary(c.directory) as tmp:
        for h in sorted(hashes):
            path = tmp / "block"
            sync.checked_get(store, "objects/" + h, path, h)
            c.call("upload", path, f"/content/.sakae-{attempt}-{h}", timeout=600)


def plan(c, store, spec, record):
    nf4 = sync.cache_manifest(store, spec["cache_pin"])
    with sync.temporary(c.directory) as tmp:
        step, _, resume = sync.latest(store, record["prefix"], tmp)
    record.update(nf4=nf4, step=step, resume=resume)
    write(c, record)


def prepare(c, store, spec, bundle, record):
    nf4, step, resume = (record[k] for k in ("nf4", "step", "resume"))
    vm_gate(c, spec["gpu"])
    app, app_hash = stage_app(c, record["attempt"])
    # Staging paths are unique. Only the detached lock owner can install these inputs.
    attempt = record["attempt"]
    if isinstance(store, sync.Files):
        upload_chunks(c, store, [None if vm_cache_ready(c, nf4) else nf4, resume], attempt)
    remote_bundle = f"/content/.sakae-bundle-{attempt}.tar"
    parts = []
    if bundle.stat().st_size <= sync.CHUNK:
        c.call("upload", bundle, remote_bundle, timeout=600)
    else:
        with sync.temporary(c.directory) as tmp, bundle.open("rb") as src:
            while block := src.read(sync.CHUNK):
                part = tmp / "part"
                part.write_bytes(block)
                name = remote_bundle + "." + str(len(parts))
                c.call("upload", part, name, timeout=600)
                parts.append((name, sync.digest(block)))
    payload = dict(bundle=remote_bundle, run_id=c.run_id, attempt=attempt, spec=spec,
                   prefix=record["prefix"], nf4=nf4, resume=resume, step=step, bundle_parts=parts)
    if c.name.startswith("sakar-"):
        payload["legacy_lock"] = True
    record.update(phase="issuing", app=app, app_hash=app_hash, payload=payload)
    write(c, record)


def final_valid(store, prefix, directory):
    key = prefix + "/final/" + sync.SUMS
    available = set(store.keys(prefix))
    if key not in available:
        return False
    body = sync.load_manifest(store, key)
    if body["kind"] != "final" or body["identity"] != prefix:
        raise sync.IntegrityError("wrong final artifact")
    required = body.get("checkpoints")
    if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
        raise sync.IntegrityError("invalid final checkpoint inventory")
    checkpoints = {k: (stage, step) for stage, step, k in sync.checkpoint_keys(store, prefix)}
    if not set(required).issubset(checkpoints):
        raise sync.IntegrityError("final artifact has missing checkpoint commits")
    for key in dict.fromkeys(required):
        stage, step = checkpoints[key]
        checkpoint = sync.checkpoint_body(store, prefix, stage, step, key)
        with sync.temporary(directory) as tmp:
            sync.restore(store, checkpoint, tmp / "checkpoint")
    with sync.temporary(directory) as tmp:
        sync.restore(store, body, tmp / "final")
    return True


def new_attempt(c, prefix, endpoint, *, preempted_endpoint=None):
    record = dict(prefix=prefix, attempt=uuid.uuid4().hex, phase="preparing", endpoint=endpoint,
                  mirrored=[])
    if preempted_endpoint:
        record["preempted_endpoint"] = preempted_endpoint
    write(c, record)
    return record


def allocate(c, record, spec):
    # An interrupted allocation can have billed a server without saving the endpoint.
    # Persist ambiguity across controller restarts. Never allocate again without reconciliation.
    with c.status_lock():
        endpoint = c._status()
        if endpoint is None:
            seed = c.read_assignment(c.directory / "assignment.json")
            if seed:
                record["retired_endpoint"] = seed[c.name]["endpoint"]
            record.pop("preempted_endpoint", None)
            record["phase"] = "allocating"
            write(c, record)
            try:
                c.call("new", "--gpu", spec["gpu"], "--high-mem", timeout=300)
            except AllocationRefused as e:
                if "retired_endpoint" in record:
                    record["preempted_endpoint"] = record.pop("retired_endpoint")
                record["phase"] = "preparing"
                write(c, record)
                raise ResourceGate(str(e)) from e
            endpoint = c._status()
    if not endpoint:
        raise Transport("allocation result unknown")
    record.pop("retired_endpoint", None)
    record.update(endpoint=endpoint, phase="preparing")
    write(c, record)


def drive(c, spec, bundle, *, launch_only=False, interval=15, retry_limit=3):
    validate_spec(spec)
    record = read_record(c.directory / "intent.json")
    if launch_only and record:
        raise Busy("run already submitted; use sakae_runbook.py to reconcile")
    if sync.sha(bundle) != spec["bundle_sha256"]:
        raise sync.IntegrityError("local bundle SHA-256 mismatch")
    prefix = f"runs/{c.run_id}/{sync.digest(sync.canonical(spec))}"
    if record and record["prefix"] != prefix:
        raise ValueError("run ID already bound to a different immutable spec")
    store = sync.backend(spec["store"])
    previous = None
    while True:
        try:
            if not record or record["phase"] == "done":
                if final_valid(store, prefix, c.directory):
                    return "finished"
                if record:
                    raise sync.IntegrityError("completed run lost its final artifact")
            endpoint = c.status()
            if record and record["phase"] == "allocating":
                if endpoint is None:
                    raise Transport("allocation unresolved; awaiting saved assignment")
                record.pop("retired_endpoint", None)
                record.update(phase="preparing", endpoint=endpoint)
                write(c, record)
            if not record or endpoint != record.get("endpoint"):
                if record and final_valid(store, prefix, c.directory):
                    record["phase"] = "done"
                    write(c, record)
                    return "finished"
                preempted = record.get("endpoint") if record and endpoint is None else None
                record = new_attempt(c, prefix, endpoint, preempted_endpoint=preempted)
                previous = None
            if "nf4" not in record:
                plan(c, store, spec, record)
            if endpoint is None:
                allocate(c, record, spec)
            if record["phase"] == "preparing":
                prepare(c, store, spec, bundle, record)
            if record["phase"] == "issuing":
                # Retry the SAME token after a lost acknowledgment, never a second job.
                try:
                    dispatch(c, record["app"], record["app_hash"], record["payload"])
                except Busy as exc:
                    if launch_only:
                        raise
                    raise Transport("another VM token holds the lock") from exc
                record.update(phase="running", issued_at=time.time())
                write(c, record)
                if launch_only:
                    return "submitted"
            legacy = legacy_worker(record)
            sample = observe(c, record["attempt"], previous, legacy=legacy)
            print(json.dumps(sample), flush=True)
            if sample["phase"] == "absent":
                continue
            if sample.get("timestamp") is not None:
                previous = sample
            stale = "heartbeat stale" in sample["alerts"]
            unknown = sample["phase"] == "unknown" and time.time() - record["issued_at"] > 120
            terminal = sample["phase"] in {"failed", "finished"}
            gone = (stale or unknown or terminal) and unlocked_after_loss(
                c, record["attempt"], legacy=legacy, terminal=terminal)
            rejected = False
            if isinstance(store, sync.Files):
                rejected = pull(c, store, record, final=sample["phase"] == "finished", owner_gone=gone)
            if gone and sample.get("failed_phase") == "artifact_integrity":
                raise RuntimeError(f"artifact integrity failure: {sample.get('error')}")
            if gone and (stale or unknown or rejected):
                record = new_attempt(c, prefix, record["endpoint"])
                previous = None
                continue
            if sample["phase"] == "failed":
                if not gone:
                    time.sleep(interval)
                    continue
                if sample.get("failed_phase") in {"preparing", "restoring", "training"}:
                    retries = record.get("recovery_retries", 0)
                    if retries < retry_limit:
                        time.sleep(interval)
                        record = new_attempt(c, prefix, record["endpoint"])
                        record["recovery_retries"] = retries + 1
                        write(c, record)
                        continue
                raise RuntimeError(f"trainer failed with exit {sample['exit_code']}: {sample.get('error')}")
            if sample["phase"] == "finished":
                if not final_valid(store, prefix, c.directory):
                    raise sync.IntegrityError("exit zero without verified durable final archive")
                record["phase"] = "done"
                write(c, record)
                return "finished"
        except ResourceGate as e:
            retries = record.get("gate_retries", 0)
            if launch_only or retries >= retry_limit:
                raise
            print(json.dumps({"phase": "preflight blocked", "detail": str(e)}), flush=True)
            record["gate_retries"] = retries + 1
            write(c, record)
        except (Transport, OSError, subprocess.SubprocessError) as e:
            # A timeout is not proof of preemption. Only status can establish loss.
            if launch_only:
                raise
            print(json.dumps({"phase": "reconciling", "detail": str(e)}), flush=True)
        time.sleep(interval)


def guard(c, fd, interval):
    """Hand the same open PID lock to a detached host reconciler, without an unlock gap."""
    with (c.directory / "controller.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-u", __file__, "--run-id", c.run_id,
                          "--interval", str(interval), "--inherited-lock", str(fd)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, pass_fds=(fd,))


def controller_cli(launch_only=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--spec", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--interval", type=float, default=15)
    p.add_argument("--inherited-lock", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.interval <= 0:
        p.error("positive poll interval required")
    c = Colab(a.run_id)
    try:
        if a.inherited_lock is None:
            lock_context = pid_lock(c.directory)
        else:
            lock_context = os.fdopen(a.inherited_lock, "r+")
            if not os.path.samestat(os.fstat(a.inherited_lock), (c.directory/"controller.pid").stat()):
                p.error("invalid inherited controller lock")
            fcntl.flock(a.inherited_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_context.seek(0)
            lock_context.truncate()
            lock_context.write(str(os.getpid()) + "\n")
            lock_context.flush()
        with lock_context as lock:
            if launch_only and (c.directory / "intent.json").exists():
                raise Busy("duplicate submission")
            saved = c.directory / "inputs.json"
            if a.spec and a.bundle:
                spec = validate_spec(json.loads(a.spec.read_bytes()))
                inputs = {"spec": spec, "bundle": str(a.bundle.resolve())}
                if saved.exists() and read_record(saved)["spec"] != spec:
                    raise ValueError("run ID already has a different spec")
                sync.atomic(saved, sync.canonical(inputs))
            elif a.spec or a.bundle or not saved.is_file():
                p.error("first invocation requires --spec and --bundle")
            inputs = read_record(saved)
            try:
                result = drive(c, inputs["spec"], Path(inputs["bundle"]),
                               launch_only=launch_only, interval=a.interval)
            except Transport:
                if launch_only and (c.directory / "intent.json").exists():
                    guard(c, lock.fileno(), a.interval)
                raise
            if launch_only and result == "submitted":
                guard(c, lock.fileno(), a.interval)
            print(result)
    except Busy as e:
        p.exit(75, f"{e}\n")


if __name__ == "__main__":
    controller_cli()
