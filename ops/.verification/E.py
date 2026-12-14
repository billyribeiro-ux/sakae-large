import os
import json, tempfile
from pathlib import Path
from unittest.mock import patch
import contextlib, io
from types import SimpleNamespace
from colab_cli.common import State
from colab_cli.commands.session import status as cli_status
import sakar_launch as l

with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, patch.object(l, "OPS", Path(d).resolve()):
    c = l.Colab("audit")
    backup = c.directory / "assignment.json"
    calls = []
    def offline(op):
        assert op == "status"
        calls.append(op)
        fake = State()
        fake.config_path = str(c.config)
        fake._client = SimpleNamespace(list_assignments=lambda: [SimpleNamespace(endpoint="fictional")])
        buf = io.StringIO()
        with patch("colab_cli.common.state", fake), contextlib.redirect_stdout(buf):
            cli_status(session=c.name)
        return buf.getvalue()
    c.call = offline
    for label, raw in [
        ("missing", None), ("bad JSON", b"{"), ("foreign key", b'{"unrelated":{}}'),
        ("missing CLI fields", json.dumps({c.name: {"endpoint":"fictional"}}).encode()),
        ("empty with no prior assignment", b"")
    ]:
        c.config.unlink(missing_ok=True)
        backup.unlink(missing_ok=True)
        if raw is not None:
            c.config.write_bytes(raw)
        if label == "missing CLI fields":
            backup.write_text(json.dumps({c.name: dict(name=c.name, endpoint="fictional",
                                                      url="https://example.invalid", token="dummy")}))
        calls.clear()
        try:
            result = str(c.status())
        except (ValueError, l.Transport) as exc:
            result = str(exc)
        print(label, "=>", result, "| status calls", len(calls), "| backup", backup.exists())
        if label == "missing CLI fields":
            print("backup still has required CLI fields:", "url" in json.loads(backup.read_bytes())[c.name])
    c.config.unlink(missing_ok=True)
    (c.directory / "intent.json").write_text('{"endpoint":"fictional"}')
    try:
        c.status()
    except l.Transport as exc:
        print("lost both assignment records =>", str(exc))