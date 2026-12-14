#!/usr/bin/env python3
"""Verified snapshots. A manifest is the commit record, published after its objects."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import uuid
from urllib.parse import unquote

REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
REAP = "4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0"
NF4 = {"dense_common.safetensors", *(f"layer_{i:02}.pt" for i in range(48))}
SUMS = "REMOTE_SHA256SUMS.json"
CHUNK = 16 << 20
SCRATCH = Path(__file__).resolve().parent


class IntegrityError(ValueError):
    pass


def checkpoint_manifest(key):
    parts = key.rsplit("/", 3)
    return len(parts) >= 3 and parts[-3] == "checkpoints" and parts[-1] == SUMS


def object_digest(key):
    if not safe_key(key).startswith("objects/"):
        return None
    value = key.removeprefix("objects/")
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise IntegrityError("invalid content-addressed key")
    return value


def safe_key(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.\-/]+", key) or any(
        p in {"", ".", ".."} for p in key.split("/")
    ):
        raise IntegrityError(f"unsafe object path {key!r}")
    return key


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@contextmanager
def temporary(parent=None):
    with tempfile.TemporaryDirectory(dir=parent or SCRATCH) as directory:
        yield Path(directory)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary(path.parent) as tmp:
        staged = tmp / "value"
        with staged.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        staged.replace(path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Files:
    """Local durable mirror, also used as the VM outbox for pull mode."""
    chunked = True

    def __init__(self, root):
        self.root = Path(root)

    def get(self, key, dest):
        shutil.copyfile(self.root / safe_key(key), dest)

    def put(self, key, src):
        dest = self.root / safe_key(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest_key = object_digest(key)
        immutable = bool(digest_key or checkpoint_manifest(key))
        expected = digest_key or sha(src)
        # Keep the lock inode stable across replacement, process death and retries.
        with (dest.with_name("." + dest.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            exists = dest.exists()
            if immutable and exists:
                if sha(dest) == expected:
                    self.sync_parent(dest)
                    return
                if not digest_key:
                    raise IntegrityError(f"checkpoint manifest conflict: {key}")
            with temporary(dest.parent) as tmp:
                staged = tmp / "data"
                shutil.copyfile(src, staged)
                if sha(staged) != expected:
                    raise IntegrityError(f"staged digest mismatch: {key}")
                with staged.open("rb") as stream:
                    os.fsync(stream.fileno())
                if immutable and not exists:
                    try:
                        os.link(staged, dest)
                    except FileExistsError:
                        pass  # Verify the winning installation below.
                else:
                    # An existing digest reaches here only after verifying it is corrupt.
                    os.replace(staged, dest)
                if sha(dest) != expected:
                    raise IntegrityError(f"installed object digest mismatch: {key}")
                self.sync_parent(dest)

    @staticmethod
    def sync_parent(dest):
        fd = os.open(dest.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def keys(self, prefix):
        base = self.root / safe_key(prefix)
        return [str(p.relative_to(self.root)) for p in base.rglob(SUMS)]


class GCS:
    chunked = False

    def __init__(self, uri):
        if not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]*(?:/[\w.-]+)*", uri):
            raise ValueError("invalid gs:// store")
        self.uri = uri
        self.tool = ["gcloud", "storage"] if shutil.which("gcloud") else ["gsutil"]

    def get(self, key, dest):
        result = subprocess.run([*self.tool, "cp", self.uri + "/" + safe_key(key), dest],
                                capture_output=True, text=True)
        if result.returncode:
            if any(s in result.stderr.lower() for s in ("no urls matched", "did not match any",
                                                         "matched no objects", "notfoundexception: 404")):
                raise FileNotFoundError(key)
            raise OSError(f"GCS read failed for {key} (exit {result.returncode})")

    def promote(self, staged_key, key, verified_local):
        if object_digest(key) or checkpoint_manifest(key):
            source = self.uri + "/" + safe_key(staged_key)
            dest = self.uri + "/" + key
            if self.tool == ["gsutil"]:
                args = ["-h", "x-goog-if-generation-match:0", "cp"]
            else:
                args = ["cp", "--if-generation-match=0"]
            result = subprocess.run([*self.tool, *args, source, dest], capture_output=True)
            if result.returncode:
                # A competing writer or lost ACK is safe only with verified final bytes.
                with temporary() as tmp:
                    checked_get(self, key, tmp / "winner", sha(verified_local))
            subprocess.run([*self.tool, "rm", source], check=True)
            return
        subprocess.run([*self.tool, "mv", self.uri + "/" + safe_key(staged_key),
                        self.uri + "/" + safe_key(key)], check=True)

    def put(self, key, src):
        if (expected := object_digest(key)) or checkpoint_manifest(key):
            return verified_put(self, key, src, expected or sha(src))
        subprocess.run([*self.tool, "cp", src, self.uri + "/" + safe_key(key)], check=True)

    def keys(self, prefix):
        pattern = f"{self.uri}/{safe_key(prefix)}/**/{SUMS}"
        result = subprocess.run([*self.tool, "ls", pattern], capture_output=True, text=True)
        if result.returncode:
            if ("matched no objects" in result.stderr.lower() or
                    "did not match any urls" in result.stderr.lower()):
                return []
            raise OSError(f"GCS listing failed for {prefix} (exit {result.returncode})")
        return [line.removeprefix(self.uri + "/") for line in result.stdout.splitlines()
                if line.startswith(self.uri + "/")]


class Hub:
    chunked = False

    def __init__(self, repo):
        from huggingface_hub import HfApi
        self.api = HfApi()
        self.repo = repo
        if self.api.repo_info(repo, repo_type="model").private is not True:
            raise ValueError("HF store must be a private model repository")

    def get(self, key, dest):
        # A fresh directory and force_download make upload verification an independent read.
        from huggingface_hub.errors import RemoteEntryNotFoundError
        with temporary(Path(dest).parent) as tmp:
            try:
                path = self.api.hf_hub_download(self.repo, safe_key(key), local_dir=tmp,
                                                force_download=True)
            except RemoteEntryNotFoundError as e:
                raise FileNotFoundError(key) from e
            except Exception as e:
                raise OSError(f"HF read failed for {key}") from e
            Path(path).replace(dest)

    def promote(self, staged_key, key, verified_local):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        immutable = bool(object_digest(key) or checkpoint_manifest(key))
        for attempt in range(3):
            try:
                options = {}
                operations = [CommitOperationDelete(path_in_repo=safe_key(staged_key))]
                if immutable:
                    head = self.api.repo_info(self.repo, repo_type="model").sha
                    if not head:
                        raise IntegrityError("missing HF parent commit")
                    options["parent_commit"] = head
                if not immutable or not self.api.file_exists(self.repo, key, revision=head):
                    operations.insert(0, CommitOperationAdd(path_in_repo=safe_key(key),
                                                            path_or_fileobj=str(verified_local)))
                self.api.create_commit(repo_id=self.repo, commit_message="Commit verified Sakae object",
                                       operations=operations, **options)
                return
            except Exception as e:
                if (not immutable or attempt == 2 or
                        getattr(getattr(e, "response", None), "status_code", None) not in {409, 412}):
                    raise OSError(f"HF commit failed for {key}") from e

    def put(self, key, src):
        if (expected := object_digest(key)) or checkpoint_manifest(key):
            return verified_put(self, key, src, expected or sha(src))
        try:
            self.api.upload_file(repo_id=self.repo, path_or_fileobj=str(src),
                                 path_in_repo=safe_key(key), commit_message="Stage Sakae object")
        except Exception as e:
            raise OSError(f"HF upload failed for {key}") from e

    def keys(self, prefix):
        return [p for p in self.api.list_repo_files(self.repo)
                if p.startswith(safe_key(prefix) + "/") and p.endswith("/" + SUMS)]


def backend(uri):
    if uri.startswith("hf://"):
        return Hub(uri[5:])
    if uri.startswith("gs://"):
        return GCS(uri.rstrip("/"))
    if uri.startswith("file:///"):
        return Files(unquote(uri[7:]))
    raise ValueError("expected file:///absolute/path, hf://owner/private-repo or gs://bucket/prefix")


def checked_get(store, key, dest, expected):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with temporary(dest.parent) as tmp:
        stage = tmp / "incoming"
        for attempt in range(3):
            store.get(key, stage)
            if sha(stage) == expected:
                stage.replace(dest)
                return
        raise IntegrityError(f"SHA-256 mismatch: {key} after three reads")


def verified_put(store, key, path, expected):
    key_hash = object_digest(key)
    if (key_hash and key_hash != expected) or sha(path) != expected:
        raise IntegrityError(f"source changed before upload: {key}")
    with temporary() as tmp:
        remote = "staging/" + uuid.uuid4().hex if hasattr(store, "promote") else key
        readback = tmp / "readback"
        if (key_hash or checkpoint_manifest(key)) and remote != key:
            try:
                checked_get(store, key, readback, expected)
                return
            except FileNotFoundError:
                pass
        for attempt in range(3):
            store.put(remote, path)
            try:
                checked_get(store, remote, readback, expected)
                break
            except IntegrityError:
                if attempt == 2:
                    raise
        if remote != key:
            store.promote(remote, key, readback)
            checked_get(store, key, readback, expected)


def save_manifest(store, key, body):
    raw = canonical(body)
    wire = canonical({"sha256": digest(raw), "snapshot": body})
    with temporary() as tmp:
        path = tmp / "manifest"
        path.write_bytes(wire)
        verified_put(store, key, path, digest(wire))
    return digest(raw)


def load_manifest(store, key, pin=None):
    with temporary() as tmp:
        store.get(key, tmp / "manifest")
        try:
            record = json.loads((tmp / "manifest").read_bytes())
            body = record["snapshot"]
            value = digest(canonical(body))
            if value != record["sha256"] or (pin is not None and pin != value):
                raise IntegrityError("manifest SHA-256 mismatch")
            if (body["version"] != 1 or not body["files"] or body["kind"] not in {"checkpoint","final","nf4"}
                    or not isinstance(body["identity"], str) or type(body["step"]) is not int):
                raise IntegrityError("unsupported or empty snapshot")
            for name, item in body["files"].items():
                safe_key(name)
                if not item["parts"] or not all(re.fullmatch("[0-9a-f]{64}", h)
                                                for h in [item["sha256"], *item["parts"]]):
                    raise IntegrityError("invalid digest")
            return body
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise IntegrityError(f"invalid manifest {key}: {e}") from e


def snapshot(store, paths, identity, kind, step=0):
    files = {}
    with temporary() as tmp:
        for name, path in sorted(paths.items()):
            safe_key(name)
            path = Path(path)
            if not path.is_file() or path.is_symlink():
                raise IntegrityError(f"missing regular file {path}")
            if store.chunked:
                full = hashlib.sha256()
                parts = []
                with path.open("rb") as stream:
                    while True:
                        data = stream.read(CHUNK)
                        if not data and parts:
                            break
                        full.update(data)
                        h = digest(data)
                        block = tmp / "part"
                        block.write_bytes(data)
                        verified_put(store, "objects/" + h, block, h)
                        parts.append(h)
                        if not data:
                            break
                file_hash = full.hexdigest()
            else:
                file_hash = sha(path)
                verified_put(store, "objects/" + file_hash, path, file_hash)
                parts = [file_hash]
            files[name] = {"sha256": file_hash, "parts": parts}
    return dict(version=1, identity=identity, kind=kind, step=step, files=files)


def cache(store, directory):
    if not all((directory / name).is_file() and (directory / name).stat().st_size
               for name in NF4):
        raise IntegrityError("incomplete NF4 cache")
    body = snapshot(store, {name: directory / name for name in NF4}, REVISION + "/" + REAP, "nf4")
    pin = digest(canonical(body))
    save_manifest(store, f"nf4/{pin}/{SUMS}", body)
    return pin


def cache_manifest(store, pin):
    body = load_manifest(store, f"nf4/{pin}/{SUMS}", pin)
    if (body["kind"] != "nf4" or body["identity"] != REVISION + "/" + REAP or
            set(body["files"]) != NF4):
        raise IntegrityError("NF4 revision, manifest or shard inventory mismatch")
    return body


def restore(store, body, dest, workers=4):
    """Stage a complete directory on the same filesystem; existing trees must verify."""
    dest = Path(dest)
    files = body["files"]
    if dest.exists():
        if all((dest / n).is_file() and sha(dest / n) == entry["sha256"]
               for n, entry in files.items()):
            return
        raise IntegrityError(f"existing directory differs: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with temporary(dest.parent) as tmp:
        stage = tmp / "snapshot"
        stage.mkdir()

        def one(item):
            name, entry = item
            target = stage / safe_key(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if entry["parts"] == [entry["sha256"]]:
                checked_get(store, "objects/" + entry["sha256"], target, entry["sha256"])
                return
            with temporary(tmp) as buf, target.open("wb") as out:
                for part in entry["parts"]:
                    checked_get(store, "objects/" + part, buf / "part", part)
                    with (buf / "part").open("rb") as stream:
                        shutil.copyfileobj(stream, out)
            if sha(target) != entry["sha256"]:
                raise IntegrityError(f"assembled SHA-256 mismatch: {name}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, files.items()))
        os.rename(stage, dest)


def checkpoint_keys(store, prefix):
    keys = store.keys(prefix + "/checkpoints")
    pattern = re.compile(re.escape(prefix) + r"/checkpoints/(sft|divpo)-([0-9]{12})/" + SUMS + "$")
    candidates = [(m[1], int(m[2]), k) for k in keys if (m := pattern.fullmatch(k))]
    return sorted(candidates, key=lambda item: (item[0] == "divpo", item[1]), reverse=True)


def checkpoint_body(store, prefix, stage, step, key):
    body = load_manifest(store, key)
    cursors = body.get("cursors")
    if (not isinstance(cursors, dict) or set(cursors) != {"sft","divpo"}
            or any(type(n) is not int or n < 0 for n in cursors.values())
            or step <= 0 or step % 50 or body["step"] != step or body["kind"] != "checkpoint"
            or body["identity"] != prefix or body.get("stage") != stage
            or cursors[stage] != step):
        raise IntegrityError("checkpoint identity/cadence mismatch")
    return body


def latest(store, prefix, dest):
    candidates = checkpoint_keys(store, prefix)
    failures = []
    for stage, step, key in candidates:
        try:
            body = checkpoint_body(store, prefix, stage, step, key)
            location = dest / f"{stage}-{step}"
            restore(store, body, location)
            return step, location, body
        except (IntegrityError, FileNotFoundError) as e:
            failures.append(str(e))
            print(f"Rejected checkpoint {step}: {e}", flush=True)
    if failures:
        raise IntegrityError("all committed checkpoints invalid")
    return 0, None, None


class SourceIntegrityError(IntegrityError):
    """A mirror source supplied bytes inconsistent with its manifest."""


def mirror(source, target, key, body):
    """Verify each source file in order, publish immutable parts, then commit."""
    with temporary() as tmp:
        block = tmp / "part"
        for name, entry in body["files"].items():
            assembled = hashlib.sha256()
            for part in entry["parts"]:
                try:
                    checked_get(source, "objects/" + part, block, part)
                except IntegrityError as exc:
                    raise SourceIntegrityError(str(exc)) from exc
                # File-backed VM outboxes use bounded parts.
                with block.open("rb") as stream:
                    while data := stream.read(1 << 20):
                        assembled.update(data)
                verified_put(target, "objects/" + part, block, part)
            if assembled.hexdigest() != entry["sha256"]:
                raise SourceIntegrityError(f"assembled SHA-256 mismatch: {name}")
    save_manifest(target, key, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["cache", "restore-cache", "pull", "restore-final"])
    parser.add_argument("--store", required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--reap-manifest", type=Path)
    parser.add_argument("--run-id")
    a = parser.parse_args()
    store = backend(a.store)
    if a.action == "pull":
        from sakae_runbook import pull_current
        if not a.run_id:
            parser.error("pull requires --run-id")
        pull_current(a.run_id, store)
    elif not a.directory:
        parser.error("--directory required")
    elif a.action == "restore-final":
        from sakae_launch import Colab
        if not a.run_id:
            parser.error("restore-final requires --run-id")
        c = Colab(a.run_id)
        receipt = json.loads((c.directory / "intent.json").read_bytes())
        body = load_manifest(store, receipt["prefix"] + "/final/" + SUMS)
        if body["identity"] != receipt["prefix"] or body["kind"] != "final":
            raise IntegrityError("invalid final manifest")
        restore(store, body, a.directory)
    elif a.action == "cache":
        if not a.reap_manifest or sha(a.reap_manifest) != REAP:
            parser.error("cache seeding requires the pinned --reap-manifest")
        print(cache(store, a.directory))
    else:
        if not a.pin:
            parser.error("--pin required")
        restore(store, cache_manifest(store, a.pin), a.directory)


if __name__ == "__main__":
    main()
