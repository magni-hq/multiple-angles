"""Check service entry points without a GPU or Modal credentials."""
import ast
from pathlib import Path


def test_public_weights_by_default():
    root = Path(__file__).resolve().parents[1]
    defaults = []
    for path in ("engine/api.py", "modal_apps/serve.py"):
        for node in ast.walk(ast.parse((root / path).read_text())):
            if isinstance(node, ast.FunctionDef) and node.name in ("__init__", "main"):
                for arg, value in zip(node.args.args[::-1], node.args.defaults[::-1]):
                    if arg.arg == "mode":
                        defaults.append(ast.literal_eval(value))
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "mode":
                defaults.extend(ast.literal_eval(k.value) for k in node.value.keywords if k.arg == "default")
    assert defaults == ["turbo-max"] * 3
