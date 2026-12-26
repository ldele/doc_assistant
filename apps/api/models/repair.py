"""Repair wire models: what keeps a library closed, and what a repair would move (ADR-062)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

RepairAction = Literal["rebuild-index", "rebuild-library", "new-library", "reset-settings"]


class RepairPreviewPayload(BaseModel):
    """One repair, described before anything moves. Mirrors ``library_repair.RepairPreview``."""

    action: RepairAction
    label: str
    keeps: str
    then: str
    #: The parts that would move, by full path.
    moves: list[str]
    #: Where they would go.
    target: str


class RepairMovePayload(BaseModel):
    source: str
    target: str


class RepairOutcomePayload(BaseModel):
    """What the repair this engine started with did."""

    action: RepairAction
    moves: list[RepairMovePayload]
    #: Why it moved nothing; null when it moved something.
    refused: str | None


class SetAsidePayload(BaseModel):
    """Something an earlier repair moved, still on the disk."""

    path: str
    bytes: int


class RepairStatePayload(BaseModel):
    """GET /api/repair, answered in every state of the library."""

    #: Which library this is about.
    data_home: str
    #: One of the five faults, or null: none, or one that could not be sorted.
    fault: Literal["missing", "in_use", "unreadable", "damaged", "index_damaged"] | None
    #: What the last asked-for check of an open library said; null before any.
    checked: str | None
    repairs: list[RepairPreviewPayload]
    #: *Reset settings*, which is there whatever the library's state; null with none saved.
    reset: RepairPreviewPayload | None
    outcome: RepairOutcomePayload | None
    set_aside: list[SetAsidePayload]
    #: Documents the library lists and search cannot reach; null when that is not known.
    unindexed: int | None
    #: How many more have no file where the library says.
    unindexed_gone: int


class OpenFolderRequest(BaseModel):
    """POST /api/repair/show body: a path from ``set_aside``."""

    path: str
