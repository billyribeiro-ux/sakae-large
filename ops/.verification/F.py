import os
import ast, json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import sakar_launch as l

with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, patch.object(l, "OPS", Path(d).resolve()):
    root = l.OPS
    c = l.Colab("audit")
    entry = root / "colab"
    entry.write_text("#!" + sys.executable + "\n" + """
import json, os, sys
from pathlib import Path
cfg = Path(sys.argv[2])
isolated = cfg.parent / 'cli' / 'sessions.json'
assert os.path.expanduser('~/.config/colab-cli/sessions.json') == str(isolated)
isolated.parent.mkdir(exist_ok=True)
from colab_cli.state import StateStore
assert StateStore().path == str(isolated)
assert StateStore(str(cfg)).path == str(cfg)
print(json.dumps(sys.argv[1:]))
""")
    entry.chmod(0o700)
    sample = "sample path's ! {example} $var"
    with patch.dict(os.environ, PATH=str(root), SAKAR_COLAB_AUTH="adc"):
        for op in ("new","status","exec","ls","upload","download"):
            vector = json.loads(c.call(op, sample))
            assert vector == ["--config",str(c.config),"--auth=adc",op,"-s",c.name,sample]
            print(op, "private config + explicit name + literal argument OK")
        try:
            c.call("ssh")
        except ValueError as exc:
            print("operation blocked:", str(exc))
    cells = []
    class Capture:
        def call(self, op, **kw):
            cells.append(kw["code"])
            return "SAKAR_ACCEPTED"
    l.dispatch(Capture(), sample, "f"*64, {"label":sample})
    tree = ast.parse(cells[0])
    args = [ast.literal_eval(x) for x in tree.body[-1].value.args]
    print("dispatch literal round-trip:", args[0] == args[2]["label"] == sample)