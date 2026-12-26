"""Shared error types for the station control loop."""

from __future__ import annotations


class RunnerError(Exception):
    """Precondition failed (missing credentials/device, lock held, lease conflict)."""
