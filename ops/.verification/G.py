import os
import ast, inspect
from pathlib import Path
from importlib.metadata import version
from colab_cli.commands.execution import exec_command
import sakar_launch as l
print("google-colab-cli", version("google-colab-cli"))
class Probe:
    def call(self, op, *args, **kw):
        print("cache probe:", op, "CLI args:", args, "host timeout:", kw["timeout"])
        return "SAKAR_CACHE_READY"
l.vm_cache_ready(Probe(), {"files":{}})
print("CLI exec timeout default:", inspect.signature(exec_command).parameters["timeout"].default)
for p in sorted(Path("ops").glob("*.py")):
    tree = ast.parse(p.read_text())
    lines = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == "subprocess"
                   and n.func.attr in {"run","Popen","check_output","call","check_call"})
    print(p.name, "subprocess call lines:", lines)