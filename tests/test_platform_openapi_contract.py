"""Phase 3: station's vendored generated SDK matches the platform OpenAPI document."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from litearm_station._vendor import litearm_platform_generated as generated

ROOT = Path(__file__).resolve().parents[1]
OPENAPI_SHA256 = "5f58f639aab40fc5ce12180116a3364851ae3ca5017295b04479848503be7fa9"


def test_vendored_openapi_and_generated_digest_match() -> None:
    raw = (ROOT / "contracts" / "platform-openapi.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == OPENAPI_SHA256
    assert generated.OPENAPI_DIGEST == f"sha256:{OPENAPI_SHA256}"
    spec = json.loads(raw.decode("utf-8"))
    assert spec["openapi"].startswith("3.1")
    assert {"register_device", "acquire_lease", "heartbeat", "get_device"} <= set(
        generated.OPERATIONS
    )


def test_generated_device_model_validates_and_preserves_extra_fields() -> None:
    payload = {
        "id": "dev_1",
        "name": "Arm",
        "serial": "LA4-1",
        "model": "LiteArm V4",
        "status": "ONLINE",
        "online": True,
        "last_seen_at": None,
        "firmware_version": "1.8.0",
        "sdk_version": "2.1.0",
        "capabilities": {"embodiment": "litearm"},
        "created_at": "2026-12-30T00:00:00.000Z",
    }
    model = generated.MODEL_CLASSES["Device"].from_dict(payload)
    assert model.id == "dev_1"
    assert model.reported_status is None
    restored = model.to_dict()
    assert restored["online"] is True
    assert restored["serial"] == "LA4-1"
    lease = generated.MODEL_CLASSES["DeviceLeaseState"].from_dict(
        {
            "device_id": "dev_1",
            "session_id": "session-1",
            "expires_at": "2026-12-30T00:00:30.000Z",
            "fencing_token": 2,
        }
    )
    assert lease.fencing_token == 2
