"""Generated API models from sdk/api/openapi.json; do not edit by hand."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class ModelValidationError(ValueError):
    """A response object does not match the generated OpenAPI model."""


def _require(data: Mapping[str, Any], key: str, model: str) -> Any:
    if key not in data:
        raise ModelValidationError(f"{model} is missing required field {key!r}")
    return data[key]


@dataclass
class ArtifactDownload:
    url: str | None = None
    expires_at: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArtifactDownload":
        if not isinstance(data, Mapping):
            raise ModelValidationError("ArtifactDownload must be a JSON object")
        values: dict[str, Any] = {}
        values['url'] = data.get('url')
        values['expires_at'] = data.get('expires_at')
        values['size_bytes'] = data.get('size_bytes')
        values['sha256'] = data.get('sha256')
        known = {'url', 'expires_at', 'size_bytes', 'sha256'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['url'] = self.url
        out['expires_at'] = self.expires_at
        out['size_bytes'] = self.size_bytes
        out['sha256'] = self.sha256
        return out


@dataclass
class BillingBalance:
    mode: str | None = None
    currency: str | None = None
    balance_nanos: int | None = None
    reserved_nanos: int | None = None
    available_nanos: int | None = None
    updated_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BillingBalance":
        if not isinstance(data, Mapping):
            raise ModelValidationError("BillingBalance must be a JSON object")
        values: dict[str, Any] = {}
        values['mode'] = data.get('mode')
        values['currency'] = data.get('currency')
        values['balance_nanos'] = data.get('balance_nanos')
        values['reserved_nanos'] = data.get('reserved_nanos')
        values['available_nanos'] = data.get('available_nanos')
        values['updated_at'] = data.get('updated_at')
        known = {'mode', 'currency', 'balance_nanos', 'reserved_nanos', 'available_nanos', 'updated_at'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['mode'] = self.mode
        out['currency'] = self.currency
        out['balance_nanos'] = self.balance_nanos
        out['reserved_nanos'] = self.reserved_nanos
        out['available_nanos'] = self.available_nanos
        out['updated_at'] = self.updated_at
        return out


@dataclass
class CreateDataset:
    name: str
    task: str
    manifest: DatasetManifest
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CreateDataset":
        if not isinstance(data, Mapping):
            raise ModelValidationError("CreateDataset must be a JSON object")
        values: dict[str, Any] = {}
        values['name'] = _require(data, 'name', 'CreateDataset')
        values['task'] = _require(data, 'task', 'CreateDataset')
        values['manifest'] = _require(data, 'manifest', 'CreateDataset')
        known = {'name', 'task', 'manifest'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['name'] = self.name
        out['task'] = self.task
        out['manifest'] = self.manifest
        return out


@dataclass
class CreateDatasetResponse:
    dataset: Dataset | None = None
    upload: UploadSession | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CreateDatasetResponse":
        if not isinstance(data, Mapping):
            raise ModelValidationError("CreateDatasetResponse must be a JSON object")
        values: dict[str, Any] = {}
        values['dataset'] = data.get('dataset')
        values['upload'] = data.get('upload')
        known = {'dataset', 'upload'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['dataset'] = self.dataset
        out['upload'] = self.upload
        return out


@dataclass
class CreateTrainingJob:
    dataset_id: str
    base_model: str
    suffix: str
    hyperparameters: dict[str, Any] | None = None
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CreateTrainingJob":
        if not isinstance(data, Mapping):
            raise ModelValidationError("CreateTrainingJob must be a JSON object")
        values: dict[str, Any] = {}
        values['dataset_id'] = _require(data, 'dataset_id', 'CreateTrainingJob')
        values['base_model'] = _require(data, 'base_model', 'CreateTrainingJob')
        values['suffix'] = _require(data, 'suffix', 'CreateTrainingJob')
        values['hyperparameters'] = data.get('hyperparameters')
        values['note'] = data.get('note')
        known = {'dataset_id', 'base_model', 'suffix', 'hyperparameters', 'note'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['dataset_id'] = self.dataset_id
        out['base_model'] = self.base_model
        out['suffix'] = self.suffix
        out['hyperparameters'] = self.hyperparameters
        out['note'] = self.note
        return out


@dataclass
class CreateTrainingJobResponse:
    job: TrainingJob | None = None
    handoff: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CreateTrainingJobResponse":
        if not isinstance(data, Mapping):
            raise ModelValidationError("CreateTrainingJobResponse must be a JSON object")
        values: dict[str, Any] = {}
        values['job'] = data.get('job')
        values['handoff'] = data.get('handoff')
        known = {'job', 'handoff'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['job'] = self.job
        out['handoff'] = self.handoff
        return out


@dataclass
class Dataset:
    id: str | None = None
    name: str | None = None
    task: str | None = None
    status: str | None = None
    episodes: int | None = None
    frames: int | None = None
    fps: int | None = None
    size_bytes: int | None = None
    codebase_version: str | None = None
    manifest: dict[str, Any] | None = None
    checksum: str | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Dataset":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Dataset must be a JSON object")
        values: dict[str, Any] = {}
        values['id'] = data.get('id')
        values['name'] = data.get('name')
        values['task'] = data.get('task')
        values['status'] = data.get('status')
        values['episodes'] = data.get('episodes')
        values['frames'] = data.get('frames')
        values['fps'] = data.get('fps')
        values['size_bytes'] = data.get('size_bytes')
        values['codebase_version'] = data.get('codebase_version')
        values['manifest'] = data.get('manifest')
        values['checksum'] = data.get('checksum')
        values['error'] = data.get('error')
        values['created_at'] = data.get('created_at')
        values['updated_at'] = data.get('updated_at')
        known = {'id', 'name', 'task', 'status', 'episodes', 'frames', 'fps', 'size_bytes', 'codebase_version', 'manifest', 'checksum', 'error', 'created_at', 'updated_at'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['id'] = self.id
        out['name'] = self.name
        out['task'] = self.task
        out['status'] = self.status
        out['episodes'] = self.episodes
        out['frames'] = self.frames
        out['fps'] = self.fps
        out['size_bytes'] = self.size_bytes
        out['codebase_version'] = self.codebase_version
        out['manifest'] = self.manifest
        out['checksum'] = self.checksum
        out['error'] = self.error
        out['created_at'] = self.created_at
        out['updated_at'] = self.updated_at
        return out


@dataclass
class DatasetList:
    data: list[Dataset] | None = None
    next_cursor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DatasetList":
        if not isinstance(data, Mapping):
            raise ModelValidationError("DatasetList must be a JSON object")
        values: dict[str, Any] = {}
        values['data'] = data.get('data')
        values['next_cursor'] = data.get('next_cursor')
        known = {'data', 'next_cursor'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['data'] = self.data
        out['next_cursor'] = self.next_cursor
        return out


@dataclass
class DatasetManifest:
    codebase_version: str
    fps: int
    episodes: int
    frames: int
    size_bytes: int
    sha256: str
    video_keys: list[str] | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DatasetManifest":
        if not isinstance(data, Mapping):
            raise ModelValidationError("DatasetManifest must be a JSON object")
        values: dict[str, Any] = {}
        values['codebase_version'] = _require(data, 'codebase_version', 'DatasetManifest')
        values['fps'] = _require(data, 'fps', 'DatasetManifest')
        values['episodes'] = _require(data, 'episodes', 'DatasetManifest')
        values['frames'] = _require(data, 'frames', 'DatasetManifest')
        values['size_bytes'] = _require(data, 'size_bytes', 'DatasetManifest')
        values['sha256'] = _require(data, 'sha256', 'DatasetManifest')
        values['video_keys'] = data.get('video_keys')
        values['state_dim'] = data.get('state_dim')
        values['action_dim'] = data.get('action_dim')
        known = {'codebase_version', 'fps', 'episodes', 'frames', 'size_bytes', 'sha256', 'video_keys', 'state_dim', 'action_dim'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['codebase_version'] = self.codebase_version
        out['fps'] = self.fps
        out['episodes'] = self.episodes
        out['frames'] = self.frames
        out['size_bytes'] = self.size_bytes
        out['sha256'] = self.sha256
        out['video_keys'] = self.video_keys
        out['state_dim'] = self.state_dim
        out['action_dim'] = self.action_dim
        return out


@dataclass
class Device:
    id: str
    name: str
    serial: str
    model: str
    status: str
    last_seen_at: str | None
    firmware_version: str
    sdk_version: str
    capabilities: Any
    created_at: str
    online: bool | None = None
    derived_status: str | None = None
    reported_status: str | None = None
    live_online: bool | None = None
    lease_active: bool | None = None
    last_heartbeat_at: str | None = None
    live_last_seen_at: str | None = None
    registered_at: str | None = None
    first_registered_by_key_id: str | None = None
    bound_key_id: str | None = None
    registered_by_key_changed_at: str | None = None
    registered_via: str | None = None
    credential_prefix: str | None = None
    credential_created_at: str | None = None
    device_token: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Device":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Device must be a JSON object")
        values: dict[str, Any] = {}
        values['id'] = _require(data, 'id', 'Device')
        values['name'] = _require(data, 'name', 'Device')
        values['serial'] = _require(data, 'serial', 'Device')
        values['model'] = _require(data, 'model', 'Device')
        values['status'] = _require(data, 'status', 'Device')
        values['last_seen_at'] = _require(data, 'last_seen_at', 'Device')
        values['firmware_version'] = _require(data, 'firmware_version', 'Device')
        values['sdk_version'] = _require(data, 'sdk_version', 'Device')
        values['capabilities'] = _require(data, 'capabilities', 'Device')
        values['created_at'] = _require(data, 'created_at', 'Device')
        values['online'] = data.get('online')
        values['derived_status'] = data.get('derived_status')
        values['reported_status'] = data.get('reported_status')
        values['live_online'] = data.get('live_online')
        values['lease_active'] = data.get('lease_active')
        values['last_heartbeat_at'] = data.get('last_heartbeat_at')
        values['live_last_seen_at'] = data.get('live_last_seen_at')
        values['registered_at'] = data.get('registered_at')
        values['first_registered_by_key_id'] = data.get('first_registered_by_key_id')
        values['bound_key_id'] = data.get('bound_key_id')
        values['registered_by_key_changed_at'] = data.get('registered_by_key_changed_at')
        values['registered_via'] = data.get('registered_via')
        values['credential_prefix'] = data.get('credential_prefix')
        values['credential_created_at'] = data.get('credential_created_at')
        values['device_token'] = data.get('device_token')
        known = {'id', 'name', 'serial', 'model', 'status', 'last_seen_at', 'firmware_version', 'sdk_version', 'capabilities', 'created_at', 'online', 'derived_status', 'reported_status', 'live_online', 'lease_active', 'last_heartbeat_at', 'live_last_seen_at', 'registered_at', 'first_registered_by_key_id', 'bound_key_id', 'registered_by_key_changed_at', 'registered_via', 'credential_prefix', 'credential_created_at', 'device_token'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['id'] = self.id
        out['name'] = self.name
        out['serial'] = self.serial
        out['model'] = self.model
        out['status'] = self.status
        out['last_seen_at'] = self.last_seen_at
        out['firmware_version'] = self.firmware_version
        out['sdk_version'] = self.sdk_version
        out['capabilities'] = self.capabilities
        out['created_at'] = self.created_at
        out['online'] = self.online
        out['derived_status'] = self.derived_status
        out['reported_status'] = self.reported_status
        out['live_online'] = self.live_online
        out['lease_active'] = self.lease_active
        out['last_heartbeat_at'] = self.last_heartbeat_at
        out['live_last_seen_at'] = self.live_last_seen_at
        out['registered_at'] = self.registered_at
        out['first_registered_by_key_id'] = self.first_registered_by_key_id
        out['bound_key_id'] = self.bound_key_id
        out['registered_by_key_changed_at'] = self.registered_by_key_changed_at
        out['registered_via'] = self.registered_via
        out['credential_prefix'] = self.credential_prefix
        out['credential_created_at'] = self.credential_created_at
        out['device_token'] = self.device_token
        return out


@dataclass
class DeviceLease:
    session_id: str
    ttl_seconds: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeviceLease":
        if not isinstance(data, Mapping):
            raise ModelValidationError("DeviceLease must be a JSON object")
        values: dict[str, Any] = {}
        values['session_id'] = _require(data, 'session_id', 'DeviceLease')
        values['ttl_seconds'] = data.get('ttl_seconds')
        known = {'session_id', 'ttl_seconds'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['session_id'] = self.session_id
        out['ttl_seconds'] = self.ttl_seconds
        return out


@dataclass
class DeviceLeaseState:
    device_id: str
    session_id: str
    expires_at: str
    fencing_token: int
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeviceLeaseState":
        if not isinstance(data, Mapping):
            raise ModelValidationError("DeviceLeaseState must be a JSON object")
        values: dict[str, Any] = {}
        values['device_id'] = _require(data, 'device_id', 'DeviceLeaseState')
        values['session_id'] = _require(data, 'session_id', 'DeviceLeaseState')
        values['expires_at'] = _require(data, 'expires_at', 'DeviceLeaseState')
        values['fencing_token'] = _require(data, 'fencing_token', 'DeviceLeaseState')
        known = {'device_id', 'session_id', 'expires_at', 'fencing_token'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['device_id'] = self.device_id
        out['session_id'] = self.session_id
        out['expires_at'] = self.expires_at
        out['fencing_token'] = self.fencing_token
        return out


@dataclass
class DeviceList:
    data: list[Device] | None = None
    next_cursor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeviceList":
        if not isinstance(data, Mapping):
            raise ModelValidationError("DeviceList must be a JSON object")
        values: dict[str, Any] = {}
        values['data'] = data.get('data')
        values['next_cursor'] = data.get('next_cursor')
        known = {'data', 'next_cursor'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['data'] = self.data
        out['next_cursor'] = self.next_cursor
        return out


@dataclass
class Error:
    error: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Error":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Error must be a JSON object")
        values: dict[str, Any] = {}
        values['error'] = _require(data, 'error', 'Error')
        known = {'error'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['error'] = self.error
        return out


@dataclass
class Heartbeat:
    status: str | None = None
    firmware_version: str | None = None
    sdk_version: str | None = None
    capabilities: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Heartbeat":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Heartbeat must be a JSON object")
        values: dict[str, Any] = {}
        values['status'] = data.get('status')
        values['firmware_version'] = data.get('firmware_version')
        values['sdk_version'] = data.get('sdk_version')
        values['capabilities'] = data.get('capabilities')
        known = {'status', 'firmware_version', 'sdk_version', 'capabilities'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['status'] = self.status
        out['firmware_version'] = self.firmware_version
        out['sdk_version'] = self.sdk_version
        out['capabilities'] = self.capabilities
        return out


@dataclass
class LedgerEntry:
    id: str | None = None
    kind: str | None = None
    amount_nanos: int | None = None
    balance_after_nanos: int | None = None
    currency: str | None = None
    note: str | None = None
    reservation_id: str | None = None
    usage_id: str | None = None
    created_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LedgerEntry":
        if not isinstance(data, Mapping):
            raise ModelValidationError("LedgerEntry must be a JSON object")
        values: dict[str, Any] = {}
        values['id'] = data.get('id')
        values['kind'] = data.get('kind')
        values['amount_nanos'] = data.get('amount_nanos')
        values['balance_after_nanos'] = data.get('balance_after_nanos')
        values['currency'] = data.get('currency')
        values['note'] = data.get('note')
        values['reservation_id'] = data.get('reservation_id')
        values['usage_id'] = data.get('usage_id')
        values['created_at'] = data.get('created_at')
        known = {'id', 'kind', 'amount_nanos', 'balance_after_nanos', 'currency', 'note', 'reservation_id', 'usage_id', 'created_at'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['id'] = self.id
        out['kind'] = self.kind
        out['amount_nanos'] = self.amount_nanos
        out['balance_after_nanos'] = self.balance_after_nanos
        out['currency'] = self.currency
        out['note'] = self.note
        out['reservation_id'] = self.reservation_id
        out['usage_id'] = self.usage_id
        out['created_at'] = self.created_at
        return out


@dataclass
class LedgerList:
    data: list[LedgerEntry] | None = None
    next_cursor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LedgerList":
        if not isinstance(data, Mapping):
            raise ModelValidationError("LedgerList must be a JSON object")
        values: dict[str, Any] = {}
        values['data'] = data.get('data')
        values['next_cursor'] = data.get('next_cursor')
        known = {'data', 'next_cursor'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['data'] = self.data
        out['next_cursor'] = self.next_cursor
        return out


@dataclass
class Me:
    key: dict[str, Any]
    tenant: dict[str, Any]
    limits: dict[str, Any]
    device_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Me":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Me must be a JSON object")
        values: dict[str, Any] = {}
        values['key'] = _require(data, 'key', 'Me')
        values['tenant'] = _require(data, 'tenant', 'Me')
        values['limits'] = _require(data, 'limits', 'Me')
        values['device_id'] = data.get('device_id')
        known = {'key', 'tenant', 'limits', 'device_id'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['key'] = self.key
        out['tenant'] = self.tenant
        out['limits'] = self.limits
        out['device_id'] = self.device_id
        return out


@dataclass
class Meta:
    api_version: str | None = None
    app: str | None = None
    auth: str | None = None
    services: dict[str, Any] | None = None
    datasets: dict[str, Any] | None = None
    limits: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Meta":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Meta must be a JSON object")
        values: dict[str, Any] = {}
        values['api_version'] = data.get('api_version')
        values['app'] = data.get('app')
        values['auth'] = data.get('auth')
        values['services'] = data.get('services')
        values['datasets'] = data.get('datasets')
        values['limits'] = data.get('limits')
        known = {'api_version', 'app', 'auth', 'services', 'datasets', 'limits'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['api_version'] = self.api_version
        out['app'] = self.app
        out['auth'] = self.auth
        out['services'] = self.services
        out['datasets'] = self.datasets
        out['limits'] = self.limits
        return out


@dataclass
class Model:
    id: str | None = None
    name: str | None = None
    base_model: str | None = None
    dataset_id: str | None = None
    inference_mode: str | None = None
    visibility: str | None = None
    status: str | None = None
    artifact: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Model":
        if not isinstance(data, Mapping):
            raise ModelValidationError("Model must be a JSON object")
        values: dict[str, Any] = {}
        values['id'] = data.get('id')
        values['name'] = data.get('name')
        values['base_model'] = data.get('base_model')
        values['dataset_id'] = data.get('dataset_id')
        values['inference_mode'] = data.get('inference_mode')
        values['visibility'] = data.get('visibility')
        values['status'] = data.get('status')
        values['artifact'] = data.get('artifact')
        values['created_at'] = data.get('created_at')
        values['updated_at'] = data.get('updated_at')
        known = {'id', 'name', 'base_model', 'dataset_id', 'inference_mode', 'visibility', 'status', 'artifact', 'created_at', 'updated_at'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['id'] = self.id
        out['name'] = self.name
        out['base_model'] = self.base_model
        out['dataset_id'] = self.dataset_id
        out['inference_mode'] = self.inference_mode
        out['visibility'] = self.visibility
        out['status'] = self.status
        out['artifact'] = self.artifact
        out['created_at'] = self.created_at
        out['updated_at'] = self.updated_at
        return out


@dataclass
class ModelList:
    data: list[Model] | None = None
    next_cursor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelList":
        if not isinstance(data, Mapping):
            raise ModelValidationError("ModelList must be a JSON object")
        values: dict[str, Any] = {}
        values['data'] = data.get('data')
        values['next_cursor'] = data.get('next_cursor')
        known = {'data', 'next_cursor'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['data'] = self.data
        out['next_cursor'] = self.next_cursor
        return out


@dataclass
class RegisterDevice:
    serial: str
    name: str | None = None
    model: str | None = None
    firmware_version: str | None = None
    sdk_version: str | None = None
    capabilities: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegisterDevice":
        if not isinstance(data, Mapping):
            raise ModelValidationError("RegisterDevice must be a JSON object")
        values: dict[str, Any] = {}
        values['serial'] = _require(data, 'serial', 'RegisterDevice')
        values['name'] = data.get('name')
        values['model'] = data.get('model')
        values['firmware_version'] = data.get('firmware_version')
        values['sdk_version'] = data.get('sdk_version')
        values['capabilities'] = data.get('capabilities')
        known = {'serial', 'name', 'model', 'firmware_version', 'sdk_version', 'capabilities'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['serial'] = self.serial
        out['name'] = self.name
        out['model'] = self.model
        out['firmware_version'] = self.firmware_version
        out['sdk_version'] = self.sdk_version
        out['capabilities'] = self.capabilities
        return out


@dataclass
class TrainingJob:
    id: str | None = None
    dataset_id: str | None = None
    status: str | None = None
    provider: str | None = None
    base_model: str | None = None
    suffix: str | None = None
    note: str | None = None
    hyperparameters: dict[str, Any] | None = None
    progress: dict[str, Any] | None = None
    error: str | None = None
    model_id: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingJob":
        if not isinstance(data, Mapping):
            raise ModelValidationError("TrainingJob must be a JSON object")
        values: dict[str, Any] = {}
        values['id'] = data.get('id')
        values['dataset_id'] = data.get('dataset_id')
        values['status'] = data.get('status')
        values['provider'] = data.get('provider')
        values['base_model'] = data.get('base_model')
        values['suffix'] = data.get('suffix')
        values['note'] = data.get('note')
        values['hyperparameters'] = data.get('hyperparameters')
        values['progress'] = data.get('progress')
        values['error'] = data.get('error')
        values['model_id'] = data.get('model_id')
        values['created_at'] = data.get('created_at')
        values['updated_at'] = data.get('updated_at')
        values['started_at'] = data.get('started_at')
        values['finished_at'] = data.get('finished_at')
        known = {'id', 'dataset_id', 'status', 'provider', 'base_model', 'suffix', 'note', 'hyperparameters', 'progress', 'error', 'model_id', 'created_at', 'updated_at', 'started_at', 'finished_at'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['id'] = self.id
        out['dataset_id'] = self.dataset_id
        out['status'] = self.status
        out['provider'] = self.provider
        out['base_model'] = self.base_model
        out['suffix'] = self.suffix
        out['note'] = self.note
        out['hyperparameters'] = self.hyperparameters
        out['progress'] = self.progress
        out['error'] = self.error
        out['model_id'] = self.model_id
        out['created_at'] = self.created_at
        out['updated_at'] = self.updated_at
        out['started_at'] = self.started_at
        out['finished_at'] = self.finished_at
        return out


@dataclass
class TrainingJobList:
    data: list[TrainingJob] | None = None
    next_cursor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingJobList":
        if not isinstance(data, Mapping):
            raise ModelValidationError("TrainingJobList must be a JSON object")
        values: dict[str, Any] = {}
        values['data'] = data.get('data')
        values['next_cursor'] = data.get('next_cursor')
        known = {'data', 'next_cursor'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['data'] = self.data
        out['next_cursor'] = self.next_cursor
        return out


@dataclass
class UploadSession:
    provider: str | None = None
    method: str | None = None
    url: str | None = None
    expires_at: str | None = None
    max_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UploadSession":
        if not isinstance(data, Mapping):
            raise ModelValidationError("UploadSession must be a JSON object")
        values: dict[str, Any] = {}
        values['provider'] = data.get('provider')
        values['method'] = data.get('method')
        values['url'] = data.get('url')
        values['expires_at'] = data.get('expires_at')
        values['max_bytes'] = data.get('max_bytes')
        known = {'provider', 'method', 'url', 'expires_at', 'max_bytes'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['provider'] = self.provider
        out['method'] = self.method
        out['url'] = self.url
        out['expires_at'] = self.expires_at
        out['max_bytes'] = self.max_bytes
        return out


@dataclass
class UsageBucket:
    key_id: str | None = None
    key_name: str | None = None
    key_prefix: str | None = None
    datasets_created: int | None = None
    dataset_bytes: int | None = None
    training_jobs: int | None = None
    inference_requests: int | None = None
    inference_action_rows: int | None = None
    inference_input_frames: int | None = None
    inference_input_bytes: int | None = None
    inference_input_tokens: int | None = None
    inference_output_tokens: int | None = None
    inference_billed_nanos: int | None = None
    inference_upstream_nanos: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UsageBucket":
        if not isinstance(data, Mapping):
            raise ModelValidationError("UsageBucket must be a JSON object")
        values: dict[str, Any] = {}
        values['key_id'] = data.get('key_id')
        values['key_name'] = data.get('key_name')
        values['key_prefix'] = data.get('key_prefix')
        values['datasets_created'] = data.get('datasets_created')
        values['dataset_bytes'] = data.get('dataset_bytes')
        values['training_jobs'] = data.get('training_jobs')
        values['inference_requests'] = data.get('inference_requests')
        values['inference_action_rows'] = data.get('inference_action_rows')
        values['inference_input_frames'] = data.get('inference_input_frames')
        values['inference_input_bytes'] = data.get('inference_input_bytes')
        values['inference_input_tokens'] = data.get('inference_input_tokens')
        values['inference_output_tokens'] = data.get('inference_output_tokens')
        values['inference_billed_nanos'] = data.get('inference_billed_nanos')
        values['inference_upstream_nanos'] = data.get('inference_upstream_nanos')
        known = {'key_id', 'key_name', 'key_prefix', 'datasets_created', 'dataset_bytes', 'training_jobs', 'inference_requests', 'inference_action_rows', 'inference_input_frames', 'inference_input_bytes', 'inference_input_tokens', 'inference_output_tokens', 'inference_billed_nanos', 'inference_upstream_nanos'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['key_id'] = self.key_id
        out['key_name'] = self.key_name
        out['key_prefix'] = self.key_prefix
        out['datasets_created'] = self.datasets_created
        out['dataset_bytes'] = self.dataset_bytes
        out['training_jobs'] = self.training_jobs
        out['inference_requests'] = self.inference_requests
        out['inference_action_rows'] = self.inference_action_rows
        out['inference_input_frames'] = self.inference_input_frames
        out['inference_input_bytes'] = self.inference_input_bytes
        out['inference_input_tokens'] = self.inference_input_tokens
        out['inference_output_tokens'] = self.inference_output_tokens
        out['inference_billed_nanos'] = self.inference_billed_nanos
        out['inference_upstream_nanos'] = self.inference_upstream_nanos
        return out


@dataclass
class UsageSummary:
    from_: str | None = None
    to: str | None = None
    totals: dict[str, Any] | None = None
    by_key: list[UsageBucket] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UsageSummary":
        if not isinstance(data, Mapping):
            raise ModelValidationError("UsageSummary must be a JSON object")
        values: dict[str, Any] = {}
        values['from_'] = data.get('from')
        values['to'] = data.get('to')
        values['totals'] = data.get('totals')
        values['by_key'] = data.get('by_key')
        known = {'from', 'to', 'totals', 'by_key'}
        return cls(**values, extra={k: v for k, v in data.items() if k not in known})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out['from'] = self.from_
        out['to'] = self.to
        out['totals'] = self.totals
        out['by_key'] = self.by_key
        return out


MODEL_CLASSES: dict[str, type] = {
    "ArtifactDownload": ArtifactDownload,
    "BillingBalance": BillingBalance,
    "CreateDataset": CreateDataset,
    "CreateDatasetResponse": CreateDatasetResponse,
    "CreateTrainingJob": CreateTrainingJob,
    "CreateTrainingJobResponse": CreateTrainingJobResponse,
    "Dataset": Dataset,
    "DatasetList": DatasetList,
    "DatasetManifest": DatasetManifest,
    "Device": Device,
    "DeviceLease": DeviceLease,
    "DeviceLeaseState": DeviceLeaseState,
    "DeviceList": DeviceList,
    "Error": Error,
    "Heartbeat": Heartbeat,
    "LedgerEntry": LedgerEntry,
    "LedgerList": LedgerList,
    "Me": Me,
    "Meta": Meta,
    "Model": Model,
    "ModelList": ModelList,
    "RegisterDevice": RegisterDevice,
    "TrainingJob": TrainingJob,
    "TrainingJobList": TrainingJobList,
    "UploadSession": UploadSession,
    "UsageBucket": UsageBucket,
    "UsageSummary": UsageSummary,
}
