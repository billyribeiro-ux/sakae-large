#!/usr/bin/env python3
"""Use the shared SFT qualification checks on v2, keeping v1 bundles supported."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
V2 = (ROOT / "config/SAKAE_LOCK_V2.json").is_file()

if __name__ == "__main__":
    import os
    import sys
    if V2:
        script = ROOT / "scripts/local_pre_gpu_gate.py"
        os.execv(sys.executable, [sys.executable, "-B", str(script), "--sft-only", *sys.argv[1:]])
    audit = ROOT / "data_audit"
    local_python = audit / ".work/py/bin/python"
    python = str(local_python) if local_python.is_file() else sys.executable
    os.execv(python, [python, "-B", str(audit / "sft_gate.py"), *sys.argv[1:]])
elif V2:
    from scripts.local_pre_gpu_gate import *
else:
    # Keep the existing import path for users of the audit Python API.
    from data_audit.sft_gate import *
