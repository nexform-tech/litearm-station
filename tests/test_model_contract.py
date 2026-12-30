"""Vendored model contract schema digest must match model-online/contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SHA256 = "757bed319b40ce3b978d9a24ef8d049b2a215c2bbc99ecde7dcf17c7577f7c1f"


def test_vendored_model_contract_schema_matches_digest() -> None:
    path = ROOT / "contracts" / "model-contract.v1.schema.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SCHEMA_SHA256
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema["properties"]["engine"]["required"] == ["version", "config_contract"]


def test_dreamapi_wire_fixture_is_vendored_and_consistent() -> None:
    raw = (ROOT / "contracts" / "dreamapi-wire.v1.json").read_text(encoding="utf-8")
    assert hashlib.sha256(raw.encode()).hexdigest() == (
        "04cc520b6c19c307b6ea7695dcc9d45675531cc0b83adaee6b6334f206ae3f39"
    )
    fixture = json.loads(raw)
    assert fixture["cases"]["contract_mismatch"]["response"]["status"]["reason"] == "contract_mismatch"
