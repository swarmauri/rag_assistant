"""Regression tests for configuration generation from the installed package."""

import json
import subprocess
import sys
from importlib.resources import files

import pytest
import yaml


@pytest.mark.parametrize("extension", ["json", "yaml", "yml"])
def test_generate_config_from_another_directory(tmp_path, extension):
    output = tmp_path / f"generated.{extension}"
    # A fresh process ensures generation does not depend on any cached imports.
    result = subprocess.run(
        [sys.executable, "-m", "rag_assistant.main", "generate", "-o", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    expected = json.loads(
        files("rag_assistant")
        .joinpath("template")
        .joinpath("config_template.json")
        .read_text(encoding="utf-8")
    )
    actual = (
        json.loads(output.read_text())
        if extension == "json"
        else yaml.safe_load(output.read_text())
    )
    assert actual == expected
