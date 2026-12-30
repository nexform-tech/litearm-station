"""Generated API operations from sdk/api/openapi.json; do not edit by hand."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping
from urllib.parse import quote, urlencode

from .models import MODEL_CLASSES


class GeneratedApiError(Exception):
    def __init__(self, status: int, body: bytes, headers: Mapping[str, str]) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body
        self.headers = dict(headers)


@dataclass(frozen=True)
class Operation:
    operation_id: str
    method: str
    path: str
    request_schema: str | None
    response_schema: str | None
    path_params: tuple[str, ...]
    query_params: tuple[tuple[str, bool], ...]
    header_params: tuple[str, ...]


OPERATIONS: dict[str, Operation] = {
    'acquire_lease': Operation(
        operation_id='acquire_lease',
        method='POST',
        path='/devices/{id}/lease',
        request_schema='DeviceLease',
        response_schema='DeviceLeaseState',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'cancel_training_job': Operation(
        operation_id='cancel_training_job',
        method='POST',
        path='/training-jobs/{id}/cancel',
        request_schema=None,
        response_schema=None,
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'complete_dataset': Operation(
        operation_id='complete_dataset',
        method='POST',
        path='/datasets/{id}/complete',
        request_schema=None,
        response_schema='Dataset',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'create_dataset': Operation(
        operation_id='create_dataset',
        method='POST',
        path='/datasets',
        request_schema='CreateDataset',
        response_schema='CreateDatasetResponse',
        path_params=(),
        query_params=(),
        header_params=('Idempotency-Key',),
    ),
    'create_training_job': Operation(
        operation_id='create_training_job',
        method='POST',
        path='/training-jobs',
        request_schema='CreateTrainingJob',
        response_schema='CreateTrainingJobResponse',
        path_params=(),
        query_params=(),
        header_params=('Idempotency-Key',),
    ),
    'delete_device': Operation(
        operation_id='delete_device',
        method='DELETE',
        path='/devices/{id}',
        request_schema=None,
        response_schema=None,
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'get_billing_balance': Operation(
        operation_id='get_billing_balance',
        method='GET',
        path='/billing/balance',
        request_schema=None,
        response_schema='BillingBalance',
        path_params=(),
        query_params=(),
        header_params=(),
    ),
    'get_billing_ledger': Operation(
        operation_id='get_billing_ledger',
        method='GET',
        path='/billing/ledger',
        request_schema=None,
        response_schema='LedgerList',
        path_params=(),
        query_params=(('from', False), ('to', False), ('limit', False), ('cursor', False)),
        header_params=(),
    ),
    'get_dataset': Operation(
        operation_id='get_dataset',
        method='GET',
        path='/datasets/{id}',
        request_schema=None,
        response_schema='Dataset',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'get_device': Operation(
        operation_id='get_device',
        method='GET',
        path='/devices/{id}',
        request_schema=None,
        response_schema='Device',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'get_models_id': Operation(
        operation_id='get_models_id',
        method='GET',
        path='/models/{id}',
        request_schema=None,
        response_schema='Model',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'get_models_id_artifact': Operation(
        operation_id='get_models_id_artifact',
        method='GET',
        path='/models/{id}/artifact',
        request_schema=None,
        response_schema='ArtifactDownload',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'get_models_id_artifact_download': Operation(
        operation_id='get_models_id_artifact_download',
        method='GET',
        path='/models/{id}/artifact/download',
        request_schema=None,
        response_schema=None,
        path_params=('id',),
        query_params=(('token', True),),
        header_params=(),
    ),
    'get_training_job': Operation(
        operation_id='get_training_job',
        method='GET',
        path='/training-jobs/{id}',
        request_schema=None,
        response_schema='TrainingJob',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'get_usage': Operation(
        operation_id='get_usage',
        method='GET',
        path='/usage',
        request_schema=None,
        response_schema='UsageSummary',
        path_params=(),
        query_params=(('from', False), ('to', False)),
        header_params=(),
    ),
    'get_usage_export': Operation(
        operation_id='get_usage_export',
        method='GET',
        path='/usage/export',
        request_schema=None,
        response_schema=None,
        path_params=(),
        query_params=(('from', False), ('to', False)),
        header_params=(),
    ),
    'heartbeat': Operation(
        operation_id='heartbeat',
        method='POST',
        path='/devices/{id}/heartbeat',
        request_schema='Heartbeat',
        response_schema='Device',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'list_datasets': Operation(
        operation_id='list_datasets',
        method='GET',
        path='/datasets',
        request_schema=None,
        response_schema='DatasetList',
        path_params=(),
        query_params=(('limit', False), ('cursor', False)),
        header_params=(),
    ),
    'list_devices': Operation(
        operation_id='list_devices',
        method='GET',
        path='/devices',
        request_schema=None,
        response_schema='DeviceList',
        path_params=(),
        query_params=(('limit', False), ('cursor', False)),
        header_params=(),
    ),
    'list_models': Operation(
        operation_id='list_models',
        method='GET',
        path='/models',
        request_schema=None,
        response_schema='ModelList',
        path_params=(),
        query_params=(('limit', False), ('cursor', False)),
        header_params=(),
    ),
    'list_training_jobs': Operation(
        operation_id='list_training_jobs',
        method='GET',
        path='/training-jobs',
        request_schema=None,
        response_schema='TrainingJobList',
        path_params=(),
        query_params=(('limit', False), ('cursor', False)),
        header_params=(),
    ),
    'me': Operation(
        operation_id='me',
        method='GET',
        path='/me',
        request_schema=None,
        response_schema='Me',
        path_params=(),
        query_params=(),
        header_params=(),
    ),
    'meta': Operation(
        operation_id='meta',
        method='GET',
        path='/meta',
        request_schema=None,
        response_schema='Meta',
        path_params=(),
        query_params=(),
        header_params=(),
    ),
    'open_upload_session': Operation(
        operation_id='open_upload_session',
        method='POST',
        path='/datasets/{id}/upload',
        request_schema=None,
        response_schema='CreateDatasetResponse',
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'put_uploads_token': Operation(
        operation_id='put_uploads_token',
        method='PUT',
        path='/uploads/{token}',
        request_schema=None,
        response_schema='Dataset',
        path_params=('token',),
        query_params=(),
        header_params=(),
    ),
    'register_device': Operation(
        operation_id='register_device',
        method='POST',
        path='/devices/register',
        request_schema='RegisterDevice',
        response_schema='Device',
        path_params=(),
        query_params=(),
        header_params=('Idempotency-Key',),
    ),
    'release_lease': Operation(
        operation_id='release_lease',
        method='DELETE',
        path='/devices/{id}/lease',
        request_schema=None,
        response_schema=None,
        path_params=('id',),
        query_params=(('session_id', True),),
        header_params=(),
    ),
    'rotate_device_credentials': Operation(
        operation_id='rotate_device_credentials',
        method='POST',
        path='/devices/{id}/credentials/rotate',
        request_schema=None,
        response_schema=None,
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
    'unbind_device': Operation(
        operation_id='unbind_device',
        method='DELETE',
        path='/devices/{id}/credentials',
        request_schema=None,
        response_schema=None,
        path_params=('id',),
        query_params=(),
        header_params=(),
    ),
}


Send = Callable[[str, str, dict[str, str], bytes | None], tuple[int, bytes, Mapping[str, str]]]


class GeneratedClient:
    """Low-level operation client shared by the SDK and the station adapter."""

    def __init__(self, base_url: str, send: Send) -> None:
        self.base_url = base_url.rstrip("/")
        self._send = send

    def operation(self, operation_id: str) -> Operation:
        try:
            return OPERATIONS[operation_id]
        except KeyError as exc:
            raise KeyError(f"unknown generated operation: {operation_id}") from exc

    def request_url(self, operation_id: str, *, path_params: Mapping[str, Any] | None = None, query: Mapping[str, Any] | None = None) -> str:
        spec = self.operation(operation_id)
        path = spec.path
        for name in spec.path_params:
            if not path_params or name not in path_params:
                raise ValueError(f"missing path parameter {name!r} for {operation_id}")
            path = path.replace("{" + name + "}", quote(str(path_params[name]), safe=""))
        pairs = [
            (name, value)
            for name, value in (query or {}).items()
            if value is not None
        ]
        suffix = ("?" + urlencode(pairs)) if pairs else ""
        return f"{self.base_url}{path}{suffix}"

    def build_body(self, operation_id: str, json_body: Any) -> bytes | None:
        spec = self.operation(operation_id)
        if json_body is None:
            if spec.request_schema:
                raise ValueError(f"operation {operation_id} requires a JSON body")
            return None
        return json.dumps(json_body, ensure_ascii=False).encode("utf-8")

    def parse_response(self, operation_id: str, status: int, body: bytes, headers: Mapping[str, str]) -> Any:
        spec = self.operation(operation_id)
        if not 200 <= status < 300:
            raise GeneratedApiError(status, body, headers)
        if not body:
            return None
        payload = json.loads(body.decode("utf-8"))
        model_name = spec.response_schema
        if model_name and model_name in MODEL_CLASSES and isinstance(payload, dict):
            MODEL_CLASSES[model_name].from_dict(payload)
        return payload

    def call(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, Any] | None = None,
        query: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
    ) -> Any:
        spec = self.operation(operation_id)
        url = self.request_url(operation_id, path_params=path_params, query=query)
        body = self.build_body(operation_id, json_body)
        request_headers = {"Accept": "application/json", **(dict(headers or {}))}
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        status, response_body, response_headers = self._send(spec.method, url, request_headers, body)
        return self.parse_response(operation_id, status, response_body, response_headers)


__all__ = ["GeneratedApiError", "GeneratedClient", "OPERATIONS", "Operation"]
