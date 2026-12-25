"""Tests for the pure core of ``doc_assistant.ingest.figures`` (Feature 4b).

The caption pairer (``pair_caption``), the ADR-1 region chooser
(``select_region_bboxes``) and the path builder (``figure_image_path``) are
exercised directly with synthetic geometry — no PDF, no DB. The impure
boundary (``detect_figure_regions`` / ``render_region`` / the CLI) is covered
by ``tests/integration/ingest/test_figures_extract.py``.
"""

from __future__ import annotations

import pytest

from doc_assistant.ingest import figures
from doc_assistant.ingest.figures import (
    SKIP_CAPTION_SUFFICIENT,
    SKIP_NO_IMAGE,
    VLM_DESCRIBE_ATTEMPTS,
    FigureDescription,
    TextBlock,
    _caption_blocks,
    build_vlm_messages,
    caption_continuations,
    describe_error_reason,
    describe_figure,
    extract_tool_use_input,
    figure_chunk_text,
    figure_image_path,
    figure_tool,
    is_running_text,
    join_under_captions,
    pair_caption,
    select_region_bboxes,
    should_describe,
)

# A region near the top of a 100x100 page; y increases downward.
REGION = (10.0, 10.0, 90.0, 60.0)


# ============================================================
# pair_caption — the heart of the feature
# ============================================================


def test_caption_below_chosen_when_nearer():
    below_near = ("Figure 1: below", (10.0, 62.0, 90.0, 72.0))  # gap 2
    above_far = ("Figure 2: above", (10.0, 0.0, 90.0, 2.0))  # gap 8
    assert pair_caption(REGION, [below_near, above_far]) == below_near


def test_caption_above_chosen_when_nearer():
    # A region lower on the page, with the nearest caption above it.
    region = (10.0, 40.0, 90.0, 90.0)
    above_near = ("Figure 3: above", (10.0, 30.0, 90.0, 38.0))  # gap 2
    below_far = ("Figure 4: below", (10.0, 95.0, 90.0, 99.0))  # gap 5
    assert pair_caption(region, [below_far, above_near]) == above_near


def test_tie_prefers_caption_below():
    below = ("Figure 1: below", (10.0, 62.0, 90.0, 72.0))  # gap 2
    above = ("Figure 2: above", (10.0, 0.0, 90.0, 8.0))  # gap 2 (tie)
    assert pair_caption(REGION, [above, below]) == below


def test_adjacent_caption_has_zero_gap_and_pairs():
    # Caption top exactly at the region bottom => gap 0, still the nearest.
    adjacent = ("Figure 1: flush", (10.0, 60.0, 90.0, 70.0))
    far = ("Figure 2: far", (10.0, 90.0, 90.0, 99.0))
    assert pair_caption(REGION, [far, adjacent]) == adjacent


def test_no_captions_returns_none():
    assert pair_caption(REGION, []) is None


def test_two_regions_two_captions_no_double_assignment():
    """The caller protocol: pair nearest, drop it, pair the next region."""
    region0 = (10.0, 10.0, 90.0, 50.0)
    region1 = (10.0, 120.0, 90.0, 160.0)
    cap0 = ("Figure 1", (10.0, 52.0, 90.0, 60.0))  # near region0
    cap1 = ("Figure 2", (10.0, 162.0, 90.0, 170.0))  # near region1

    captions = [cap0, cap1]
    first = pair_caption(region0, captions)
    assert first == cap0
    captions.remove(first)
    second = pair_caption(region1, captions)
    assert second == cap1
    assert first != second


# ============================================================
# figure_image_path — stable, idempotent filenames
# ============================================================


def test_figure_image_path_shape():
    p = figure_image_path("abc123", 3, 0)
    assert p.name == "page3_fig0.png"
    assert p.parent.name == "abc123"


def test_figure_image_path_is_stable():
    assert figure_image_path("abc", 3, 0) == figure_image_path("abc", 3, 0)


def test_figure_image_path_distinct_per_index_and_page():
    assert figure_image_path("abc", 3, 0) != figure_image_path("abc", 3, 1)
    assert figure_image_path("abc", 3, 0) != figure_image_path("abc", 4, 0)
    assert figure_image_path("abc", 3, 0) != figure_image_path("xyz", 3, 0)


# ============================================================
# select_region_bboxes — ADR-1 geometry chooser
# ============================================================

PAGE = (0.0, 0.0, 100.0, 100.0)  # area 10000; default floor 0.02 => area 200


def test_image_block_kept_subthreshold_dropped():
    big = (10.0, 10.0, 30.0, 30.0)  # area 400, frac 0.04 -> kept
    small = (50.0, 50.0, 58.0, 58.0)  # area 64, frac 0.0064 -> dropped
    out = select_region_bboxes([big, small], [], kind="photo", page_bbox=PAGE)
    assert out == [(big, "image_block")]


def test_multiple_images_in_reading_order():
    lower = (10.0, 60.0, 40.0, 90.0)
    upper = (10.0, 10.0, 40.0, 40.0)
    out = select_region_bboxes([lower, upper], [], kind="photo", page_bbox=PAGE)
    assert [bb for bb, _ in out] == [upper, lower]  # top-down


def test_chart_uses_drawing_union():
    rects = [(10.0, 10.0, 40.0, 40.0), (50.0, 50.0, 80.0, 80.0)]
    out = select_region_bboxes([], rects, kind="chart", page_bbox=PAGE)
    assert out == [((10.0, 10.0, 80.0, 80.0), "drawing_union")]


def test_figure_page_largest_block_fallback():
    # No image, not a chart, but a sizeable drawing => largest_block.
    rect = (10.0, 10.0, 40.0, 40.0)  # area 900, frac 0.09
    out = select_region_bboxes([], [rect], kind="figure", page_bbox=PAGE)
    assert out == [(rect, "largest_block")]


def test_caption_only_when_nothing_qualifies():
    out = select_region_bboxes([], [], kind="figure", page_bbox=PAGE)
    assert out == [(None, "caption_only")]


def test_lone_subthreshold_image_falls_back_to_caption_only():
    tiny = (0.0, 0.0, 14.0, 14.0)  # area 196, frac 0.0196 < 0.02
    out = select_region_bboxes([tiny], [], kind="figure", page_bbox=PAGE)
    assert out == [(None, "caption_only")]


def test_inverted_rect_is_not_emitted():
    # x1 < x0: an `abs()` area check would pass it, but it can't be cropped.
    inverted = (80.0, 10.0, 10.0, 60.0)  # |area| = 70*50 = 3500
    out = select_region_bboxes([], [inverted], kind="chart", page_bbox=PAGE)
    assert out == [(None, "caption_only")]


def test_zero_height_sliver_is_not_emitted():
    # A horizontal rule masquerading as a drawing: no croppable height.
    sliver = (10.0, 50.0, 90.0, 50.0)
    out = select_region_bboxes([], [sliver], kind="figure", page_bbox=PAGE)
    assert out == [(None, "caption_only")]


# ============================================================
# join_under_captions — pieces of one figure (ADR-070)
# ============================================================

CAPTION = ("Figure 1. Panels.", (10.0, 70.0, 90.0, 75.0))


def _join(images=(), drawings=(), captions=(CAPTION,), text=()):
    return join_under_captions(images, drawings, captions, text, page_bbox=PAGE)


def test_a_grid_of_panels_is_one_figure():
    panels = [(10.0, 10.0, 45.0, 35.0), (55.0, 10.0, 90.0, 35.0)]
    panels += [(10.0, 40.0, 45.0, 65.0), (55.0, 40.0, 90.0, 65.0)]
    assert _join(images=panels) == [((10.0, 10.0, 90.0, 65.0), "joined", CAPTION)]


def test_tiles_too_small_alone_make_a_figure_together():
    tiles = [
        (10.0 + 5 * x, 20.0 + 5 * y, 15.0 + 5 * x, 25.0 + 5 * y)
        for x in range(6)
        for y in range(6)
    ]
    assert _join(images=tiles) == [((10.0, 20.0, 40.0, 50.0), "joined", CAPTION)]


def test_one_image_keeps_its_rectangle_and_method():
    # Same rectangle as before the join, so a paid description is carried to it.
    image = (10.0, 20.0, 90.0, 65.0)
    assert _join(images=[image]) == [(image, "image_block", CAPTION)]


def test_running_text_stops_the_join():
    logo = (10.0, 2.0, 30.0, 8.0)
    plot = (10.0, 40.0, 90.0, 65.0)
    prose = (10.0, 15.0, 90.0, 35.0)
    assert _join(images=[logo, plot], text=[prose]) == [(plot, "image_block", CAPTION)]


def test_a_frame_around_running_text_is_not_a_piece():
    frame = (5.0, 5.0, 95.0, 95.0)
    plot = (10.0, 40.0, 90.0, 65.0)
    prose = (10.0, 80.0, 90.0, 90.0)
    assert _join(images=[plot], drawings=[frame], text=[prose]) == [(plot, "image_block", CAPTION)]


def test_a_piece_sharing_no_column_is_left():
    beside = (60.0, 40.0, 90.0, 65.0)
    narrow = ("Figure 1.", (10.0, 50.0, 40.0, 55.0))
    assert _join(images=[beside], captions=[narrow]) == []


def test_stacked_figures_keep_their_own_tiles():
    # The second figure's top row is nearer to the first caption than to the second.
    first = ("Figure 1.", (10.0, 32.0, 90.0, 36.0))
    second = ("Figure 2.", (10.0, 82.0, 90.0, 86.0))
    rows = [(10.0, 10.0, 90.0, 30.0), (10.0, 42.0, 90.0, 54.0), (10.0, 56.0, 90.0, 68.0)]
    rows.append((10.0, 70.0, 90.0, 80.0))
    assert _join(images=rows, captions=[first, second]) == [
        ((10.0, 10.0, 90.0, 30.0), "image_block", first),
        ((10.0, 42.0, 90.0, 80.0), "joined", second),
    ]


def test_a_caption_nearer_the_next_figure_keeps_its_own():
    # Each caption sits under its figure, closer to the figure that follows than to its own.
    first = ("Figure 1.", (10.0, 32.0, 90.0, 36.0))
    second = ("Figure 2.", (10.0, 72.0, 90.0, 76.0))
    images = [(10.0, 10.0, 90.0, 24.0), (10.0, 38.0, 90.0, 66.0)]
    assert [(b, c) for b, _, c in _join(images=images, captions=[first, second])] == [
        (images[0], first),
        (images[1], second),
    ]


def test_captions_over_their_figures_are_followed():
    over = ("Figure 1.", (10.0, 5.0, 90.0, 10.0))
    image = (10.0, 12.0, 90.0, 60.0)
    assert _join(images=[image], captions=[over]) == [(image, "image_block", over)]


def test_side_by_side_columns_stay_apart():
    left = ("Figure 1.", (5.0, 70.0, 45.0, 75.0))
    right = ("Figure 2.", (55.0, 70.0, 95.0, 75.0))
    images = [(5.0, 30.0, 45.0, 65.0), (55.0, 30.0, 95.0, 65.0)]
    assert [(b, c) for b, _, c in _join(images=images, captions=[left, right])] == [
        (images[0], left),
        (images[1], right),
    ]


def test_pieces_below_the_floor_together_make_no_figure():
    assert _join(drawings=[(10.0, 60.0, 20.0, 65.0)]) == []


def test_labels_are_not_running_text_and_prose_is():
    assert not is_running_text(["0.0", "0.5", "1.0", "Epoch"])
    assert not is_running_text(["Encoder", "Decoder", "Attention", "Softmax", "Output layer"] * 3)
    assert is_running_text(
        ["The model reads the source sentence and builds a vector", "for each word."]
    )
    assert not is_running_text([""])


# ============================================================
# Feature 4c — VLM gating, schema, chunk text, tool-use parsing (pure)
# ============================================================


def test_should_describe_skips_caption_only_figure():
    assert should_describe("Figure 1: anything", None) == (False, SKIP_NO_IMAGE)


def test_should_describe_skips_long_caption():
    assert should_describe("x" * 300, "/p/fig.png", min_caption_chars=300) == (
        False,
        SKIP_CAPTION_SUFFICIENT,
    )


def test_should_describe_runs_on_thin_caption():
    assert should_describe("Figure 1.", "/p/fig.png", min_caption_chars=300) == (True, None)


def test_should_describe_zero_threshold_never_skips_for_length():
    # min_caption_chars=0 disables the caption-length skip (the >=1 guard).
    assert should_describe("x" * 999, "/p/fig.png", min_caption_chars=0) == (True, None)


def test_figure_chunk_text_joins_caption_and_description():
    assert figure_chunk_text("Figure 1: foo", "A bar chart.") == "Figure 1: foo\n\nA bar chart."


def test_figure_chunk_text_description_only_when_no_caption():
    assert figure_chunk_text(None, "A bar chart.") == "A bar chart."
    assert figure_chunk_text("Figure 1", "") == "Figure 1"


def test_figure_description_to_text_renders_all_fields():
    fd = FigureDescription(
        figure_type="line plot",
        summary="Accuracy rises with k.",
        key_quantities=["top-20: 78%", "top-100: 85%"],
        axes="x: k, y: accuracy",
        trend="monotonic increase",
    )
    text = fd.to_text()
    assert "Accuracy rises with k." in text
    assert "Figure type: line plot." in text
    assert "Axes: x: k, y: accuracy." in text
    assert "Trend: monotonic increase." in text
    assert "top-20: 78%; top-100: 85%" in text


def test_figure_description_to_text_omits_null_optional_fields():
    fd = FigureDescription(figure_type="micrograph", summary="A cell image.")
    text = fd.to_text()
    assert text == "A cell image. Figure type: micrograph."


def test_figure_description_schema_has_no_confidence_field():
    # The project never surfaces self-reported LLM confidence.
    props = FigureDescription.model_json_schema()["properties"]
    assert "confidence" not in props
    assert set(props) == {"figure_type", "summary", "key_quantities", "axes", "trend"}


def test_figure_tool_wraps_the_schema():
    tool = figure_tool()
    assert tool["name"] == "record_figure_description"
    assert tool["input_schema"]["type"] == "object"
    assert "summary" in tool["input_schema"]["properties"]


def test_build_vlm_messages_has_image_then_text():
    msgs = build_vlm_messages("BASE64DATA", "image/png", "Figure 2: caption")
    content = msgs[0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["data"] == "BASE64DATA"
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[1]["type"] == "text"
    assert "Figure 2: caption" in content[1]["text"]


def test_extract_tool_use_input_from_dict_blocks():
    blocks = [
        {"type": "text", "text": "ignore me"},
        {"type": "tool_use", "name": "record_figure_description", "input": {"summary": "ok"}},
    ]
    assert extract_tool_use_input(blocks) == {"summary": "ok"}


def test_extract_tool_use_input_from_object_blocks():
    class _Block:
        def __init__(self, **kw: object) -> None:
            self.__dict__.update(kw)

    blocks = [_Block(type="tool_use", input={"summary": "ok"})]
    assert extract_tool_use_input(blocks) == {"summary": "ok"}


def test_extract_tool_use_input_raises_without_tool_use():
    import pytest

    with pytest.raises(ValueError, match="no tool_use"):
        extract_tool_use_input([{"type": "text", "text": "nope"}])


# ============================================================
# The shapes the VLM actually returns
# ============================================================


def test_key_quantities_accepts_a_comma_joined_string():
    # The real 2026-08-08 failure: Haiku returns one string, not a list.
    desc = FigureDescription(
        figure_type="plot",
        summary="Membrane response.",
        key_quantities="100 mV, 40 m.mho/cm2, peak at 1-2 msec",
    )
    # Kept whole — splitting on the comma would invent boundaries the model never marked.
    assert desc.key_quantities == ["100 mV, 40 m.mho/cm2, peak at 1-2 msec"]
    assert "Key quantities: 100 mV, 40 m.mho/cm2, peak at 1-2 msec." in desc.to_text()


def test_key_quantities_none_and_blank_become_empty():
    def quantities(value):
        return FigureDescription(figure_type="p", summary="s", key_quantities=value).key_quantities

    assert quantities(None) == []
    assert quantities("  ") == []


def test_key_quantities_coerces_non_string_items():
    desc = FigureDescription(figure_type="p", summary="s", key_quantities=[42, "40 mV"])
    assert desc.key_quantities == ["42", "40 mV"]


def test_key_quantities_still_rejects_a_shape_with_no_reading():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        FigureDescription(figure_type="p", summary="s", key_quantities={"a": 1})


# ============================================================
# A failed VLM call — the reason, and the retry
# ============================================================


def test_error_reason_carries_the_message_not_just_the_type():
    reason = describe_error_reason(ValueError("summary: Field required"))
    assert reason == "error: ValueError: summary: Field required"


def test_error_reason_collapses_newlines_into_one_line():
    # pydantic messages are multi-line; the value has to survive as one DB cell.
    reason = describe_error_reason(ValueError("1 validation error\nsummary\n  Field required"))
    assert "\n" not in reason
    assert "summary Field required" in reason


def test_error_reason_does_not_quote_the_description_it_refused():
    """The reason is stored, shown and logged; the refused value is text about a page."""
    from pydantic import BaseModel, ValidationError

    class Shape(BaseModel):
        summary: int

    with pytest.raises(ValidationError) as refused:
        Shape(summary="ZEBRAPASSAGE")  # type: ignore[arg-type]
    reason = describe_error_reason(refused.value)
    assert "summary: int_parsing" in reason
    assert "ZEBRA" not in reason


def test_error_reason_is_capped_but_keeps_the_head():
    reason = describe_error_reason(ValueError("x" * 999), max_chars=60)
    assert len(reason) == 60
    assert reason.startswith("error: ValueError: xxx")
    assert reason.endswith("...")


def test_error_reason_falls_back_to_the_type_when_there_is_no_message():
    assert describe_error_reason(RuntimeError()) == "error: RuntimeError"


class _FlakyDescriber:
    """Fails its first ``failures`` calls, then returns a description."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def describe(self, **_: object) -> FigureDescription:
        self.calls += 1
        if self.calls <= self.failures:
            raise ValueError(f"transient {self.calls}")
        return FigureDescription(figure_type="plot", summary="ok")


def test_describe_figure_retries_a_transient_failure(tmp_path):
    png = tmp_path / "f.png"
    png.write_bytes(b"png-bytes")
    flaky = _FlakyDescriber(failures=1)

    result = describe_figure(png, "Figure 1.", flaky, model="m")

    assert flaky.calls == 2  # one failure, one success — the pass does not need a re-run
    assert result.summary == "ok"


def test_describe_figure_raises_the_last_failure_when_attempts_run_out(tmp_path):
    import pytest

    png = tmp_path / "f.png"
    png.write_bytes(b"png-bytes")
    always = _FlakyDescriber(failures=99)

    # A deterministic failure must still surface — retrying is not swallowing.
    with pytest.raises(ValueError, match="transient 2"):
        describe_figure(png, None, always, model="m")
    assert always.calls == VLM_DESCRIBE_ATTEMPTS


def test_describe_figure_attempts_one_makes_exactly_one_call(tmp_path):
    import pytest

    png = tmp_path / "f.png"
    png.write_bytes(b"png-bytes")
    always = _FlakyDescriber(failures=99)

    with pytest.raises(ValueError):
        describe_figure(png, None, always, model="m", attempts=1)
    assert always.calls == 1


# ============================================================
# caption_continuations — a caption set across two columns
# ============================================================

# A two-column page: the caption starts the left column under a page-wide figure, in 7 pt type;
# the body is in 8.2 pt.
LEFT_CAPTION = TextBlock(
    "Fig. 2 | Overview of the data. a Counts by", (40.0, 489.0, 295.0, 536.0), 7.0
)


def test_the_rest_of_a_caption_in_the_next_column_is_joined():
    rest = TextBlock("age group and b by organ class.", (306.0, 489.0, 561.0, 530.0), 7.0)
    assert caption_continuations(LEFT_CAPTION, [LEFT_CAPTION, rest]) == [rest]


def test_running_text_beside_a_caption_is_not_joined():
    # Starts on the caption's line, but in the body's type size.
    body = TextBlock(
        "The portal hosts an extensive collection.", (306.0, 489.0, 561.0, 530.0), 8.2
    )
    # In the caption's type size, but on a later line.
    lower = TextBlock("age group and b by organ class.", (306.0, 520.0, 561.0, 560.0), 7.0)
    # Starts on the caption's line in its type size, but runs on far below it.
    long = TextBlock("A note set in small type.", (306.0, 489.0, 561.0, 700.0), 7.0)
    # Overlaps the caption's column.
    level = TextBlock("a label", (200.0, 489.0, 260.0, 497.0), 7.0)
    for other in (body, lower, long, level):
        assert caption_continuations(LEFT_CAPTION, [LEFT_CAPTION, other]) == []


def test_another_caption_beside_a_caption_is_its_own():
    other = TextBlock("Fig. 3 | A second figure.", (306.0, 489.0, 561.0, 520.0), 7.0)
    assert caption_continuations(LEFT_CAPTION, [LEFT_CAPTION, other]) == []


def test_a_caption_over_three_columns_is_joined_left_to_right():
    left = TextBlock("Fig. 1 | Three panels. a The", (20.0, 600.0, 190.0, 640.0), 7.0)
    middle = TextBlock("first, b the second,", (205.0, 600.0, 375.0, 640.0), 7.0)
    right = TextBlock("and c the third.", (390.0, 600.0, 560.0, 630.0), 7.0)
    assert caption_continuations(left, [right, left, middle]) == [middle, right]


class _Page:
    """Enough of a PyMuPDF page for ``_caption_blocks``: ``get_text("dict")``."""

    def __init__(self, blocks: list[tuple[str, tuple[float, float, float, float], float]]):
        self._blocks = blocks

    def get_text(self, kind: str) -> dict[str, object]:
        assert kind == "dict"
        return {
            "blocks": [
                {
                    "type": 0,
                    "bbox": bbox,
                    "lines": [
                        {"spans": [{"text": line, "size": size}]} for line in text.split("|")
                    ],
                }
                for text, bbox, size in self._blocks
            ]
        }


def test_caption_blocks_carry_the_next_column_and_keep_their_own_rectangle():
    page = _Page(
        [
            ("Fig. 2. Overview of the data.|a Counts by", (40.0, 489.0, 295.0, 536.0), 7.0),
            ("age group and|b by organ class.", (306.0, 489.0, 561.0, 530.0), 7.0),
            ("Body text that runs on.", (306.0, 560.0, 561.0, 740.0), 8.2),
        ]
    )
    assert _caption_blocks(page) == [
        (
            "Fig. 2. Overview of the data. a Counts by age group and b by organ class.",
            (40.0, 489.0, 295.0, 536.0),
        )
    ]


def test_a_chart_of_many_marks_is_not_measured_pair_by_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scatter plot can be thousands of separate marks: every mark was compared with the text of
    the page again for each one taken, a minute's work at 10,000 marks."""
    side = 20
    marks = [
        (100.0 + 10 * (k % side), 100.0 + 10 * (k // side), 104.0 + 10 * (k % side), 0.0)
        for k in range(side * side)
    ]
    marks = [(x0, y0, x1, y0 + 4) for x0, y0, x1, _ in marks]
    caption = ("Figure 1: a scatter plot.", (100.0, 320.0, 300.0, 330.0))
    text = [(100.0, 340.0 + 12 * k, 300.0, 350.0 + 12 * k) for k in range(10)]
    real, asked = figures._overlaps, []

    def counted(a: figures.BBox, b: figures.BBox) -> bool:
        asked.append(1)
        return real(a, b)

    monkeypatch.setattr(figures, "_overlaps", counted)
    found = join_under_captions(
        [], marks, [caption], text, page_bbox=(0.0, 0.0, 600.0, 800.0), min_area_fraction=0.01
    )
    assert [(bbox, method) for bbox, method, _ in found] == [((100, 100, 294, 294), "joined")]
    assert len(asked) < 50 * len(marks)
