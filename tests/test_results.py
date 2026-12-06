import json
from pathlib import Path

import pytest
from jsonschema import ValidationError, validate

from maclerate.cli import main
from maclerate.results import build_table, private_text

RESULTS = Path(__file__).resolve().parent.parent / "results"
SCHEMA = json.loads((RESULTS / "schema.json").read_text())
FILES = sorted(p for p in RESULTS.glob("*.json") if p.name != "schema.json")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_results_file_matches_schema_and_is_private(path):
    validate(json.loads(path.read_text()), SCHEMA)
    assert private_text(path) is None


def test_schema_rejects_a_malformed_file():
    bad = json.loads(FILES[0].read_text())
    del bad["matmul_tflops"]["fp16"]
    with pytest.raises(ValidationError):
        validate(bad, SCHEMA)


def test_failed_precision_string_is_valid():
    doc = json.loads(FILES[0].read_text())
    doc["matmul_tflops"]["fp16"] = "failed: RuntimeError"
    validate(doc, SCHEMA)


def test_home_path_and_email_are_flagged(tmp_path):
    f = tmp_path / "x.json"
    f.write_text('{"python": "/Users/someone/venv/bin/python"}')
    assert private_text(f) == "/Users/someone"
    f.write_text('{"a": "me@example.com"}')
    assert private_text(f) == "me@example.com"


def test_table_is_deterministic_and_handles_failed(tmp_path):
    doc = json.loads(FILES[0].read_text())
    (tmp_path / "a.json").write_text(json.dumps(doc))
    doc["system"]["chip"] = "Apple M1"
    doc["matmul_tflops"]["fp16"] = "failed: RuntimeError"
    (tmp_path / "b.json").write_text(json.dumps(doc))
    t = build_table(tmp_path)
    assert t == build_table(tmp_path)
    assert t.index("Apple M1") < t.index("Apple M3 Pro")
    assert "failed: RuntimeError" in t


def test_committed_table_is_up_to_date():
    block = (RESULTS / "TABLE.md").read_text()
    assert block == build_table(RESULTS)


def test_cli_table(capsys):
    main(["table", str(RESULTS)])
    assert capsys.readouterr().out == build_table(RESULTS)
