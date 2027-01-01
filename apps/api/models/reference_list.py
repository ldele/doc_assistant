"""Wire models for marking a paper's reference list on its pages (ADR-077).

Mirrors `doc_assistant.library.reference_marks`; the TypeScript side is
`core/types/referenceList.ts`. Positions are shares of the page's width and height (0 to 1), so
they fit its picture at any size.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from apps.api.models._common import _as_utc

if TYPE_CHECKING:
    from doc_assistant.library.reference_marks import PageSpots, SavedPlace, TriedList

Box = tuple[float, float, float, float]


class PressPayload(BaseModel):
    """A point on a page."""

    page: int = Field(ge=1)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class MarkRequest(BaseModel):
    """The first and the last entry. ``columns`` null: the app says how many it sees."""

    first: PressPayload
    last: PressPayload
    columns: int | None = None


class KeepMarkRequest(MarkRequest):
    columns: int


class SpotPayload(BaseModel):
    """An entry that can be pressed: where it is, and what it opens with."""

    press: PressPayload
    boxes: list[Box]
    text: str


class PageSpotsPayload(BaseModel):
    page: int
    page_count: int
    columns: int
    has_words: bool
    spots: list[SpotPayload]

    @classmethod
    def from_spots(cls, found: PageSpots) -> PageSpotsPayload:
        return cls(**asdict(found))


class TriedEntryPayload(BaseModel):
    number: str | None
    text: str
    change: Literal["new", "renumbered"] | None


class MarkedAreaPayload(BaseModel):
    page: int
    box: Box


class TriedListPayload(BaseModel):
    """What a place gives, before it is kept. ``now``: how many entries the app has. ``gone``:
    how many of those this reading does not hold."""

    first: PressPayload
    last: PressPayload
    first_words: str
    last_words: str
    columns: int
    numbered: bool
    entries: list[TriedEntryPayload]
    skipped: list[int]
    now: int
    gone: int
    areas: list[MarkedAreaPayload]

    @classmethod
    def from_tried(cls, tried: TriedList) -> TriedListPayload:
        areas = [{"page": page, "box": box} for page, box in tried.areas]
        return cls.model_validate({**asdict(tried), "areas": areas})


class MarkedPlacePayload(BaseModel):
    """The mark a list came from. ``lost``: its entries are no longer at their place, so the list
    shown is the app's own."""

    first_page: int
    last_page: int
    marked_at: datetime
    lost: bool

    @classmethod
    def from_place(cls, place: SavedPlace) -> MarkedPlacePayload:
        return cls(
            first_page=place.first.page,
            last_page=place.last.page,
            marked_at=_as_utc(place.marked_at),
            lost=place.lost,
        )
