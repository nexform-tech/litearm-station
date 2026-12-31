"""Assistant (chat) subsystem for the local GUI daemon.

Optional and provider-agnostic: phase 1 ships an echo provider so the frontend
protocol is exercised without any model dependency.
"""

from .service import AssistantService

__all__ = ["AssistantService"]
