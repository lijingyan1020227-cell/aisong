"""Verify zero external pretrained models or weights exist inside generation/training/serving."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_MODULES = {
    "transformers",
    "diffusers",
    "audiocraft",
    "encodec",
    "dac",
    "faster_whisper",
    "demucs",
    "timm",
    "bark",
    "musicgen",
}

FORBIDDEN_ATTRS = {"from_pretrained", "load_pretrained"}


def test_zero_pretrained_ast() -> None:
    root = Path(__file__).resolve().parent.parent / "omnisonic"
    target_dirs = ["models", "losses", "train", "serve", "conditioners_utils", "cli", "studio"]

    for sub in target_dirs:
        for py_file in (root / sub).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in FORBIDDEN_MODULES, f"Forbidden import '{top}' in {py_file}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in FORBIDDEN_MODULES, f"Forbidden from-import '{top}' in {py_file}"
                elif isinstance(node, ast.Attribute):
                    assert node.attr not in FORBIDDEN_ATTRS, f"Forbidden call '.{node.attr}' in {py_file}"
                    if node.attr == "load" and isinstance(node.value, ast.Attribute) and node.value.attr == "hub":
                        raise AssertionError(f"Forbidden torch.hub.load in {py_file}")
