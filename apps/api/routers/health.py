"""Health router — liveness + the live model identity."""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Request

from apps.api.launch_token import from_this_launch
from doc_assistant import __version__, app_settings
from doc_assistant.chat_controller import ChatController
from doc_assistant.providers.embeddings import get_active_model_name
from doc_assistant.providers.providers import answer_route

log = structlog.get_logger(__name__)

router = APIRouter()


@router.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    controller: ChatController = request.app.state.controller
    # ADR-011 (U1c): the effective provider/model, so /api/health reflects a live switch.
    eff_provider, eff_model = app_settings.effective_llm()
    route = answer_route(eff_provider, eff_model)
    return {
        "status": "ok",
        "document_count": _documents(),
        "chunk_count": controller.chunk_count(),
        "model": f"{eff_provider}/{eff_model}",
        # Where an answer's text goes: the status bar says it (GLOSSARY U-010).
        "text_reach": route.reach,
        "text_host": route.host,
        "text_sentence": route.sentence,
        "embedding_model": get_active_model_name(),
        "version": __version__,
        "this_launch": from_this_launch(request),
    }


def _documents() -> int | None:
    """The library's document count; ``None`` when it cannot be read, so health still answers."""
    from doc_assistant.library import count_documents

    try:
        return count_documents()
    except Exception as e:
        log.warning("health_document_count_failed", error=str(e))
        return None
