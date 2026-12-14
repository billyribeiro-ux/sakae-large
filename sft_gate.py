#!/usr/bin/env python3
"""Repository entry point for the maintained data-audit gate."""

if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path

    audit = Path(__file__).resolve().parent / "data_audit"
    local_python = audit / ".work/py/bin/python"
    python = str(local_python) if local_python.is_file() else sys.executable
    os.execv(python, [python, "-B", str(audit / "sft_gate.py"), *sys.argv[1:]])
else:
    # Keep the existing import path for users of the audit Python API.
    from data_audit.sft_gate import *
