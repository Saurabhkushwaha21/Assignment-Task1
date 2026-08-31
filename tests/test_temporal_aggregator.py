from src.temporal_aggregator import (
    OCRObservation,
    TemporalAggregator,
)


def make_observation(
    frame: int,
    timestamp: float,
    value: str,
    confidence: float,
    field: str = "frame_1_score",
    status: str = "VALID",
) -> OCRObservation:

    return OCRObservation(
        field_name=field,
        frame_number=frame,
        timestamp_seconds=timestamp,
        raw_text=value,
        normalized_text=value,
        confidence=confidence,
        validation_status=status,
    )


def test_majority_value_becomes_stable() -> None:

    aggregator = TemporalAggregator(
        min_confidence=0.50,
        stability_window=3,
        required_vote_ratio=0.60,
    )

    assert (
        aggregator.add_observation(
            make_observation(
                100,
                3.33,
                "33",
                0.95,
            )
        )
        is None
    )

    assert (
        aggregator.add_observation(
            make_observation(
                105,
                3.50,
                "33",
                0.90,
            )
        )
        is None
    )

    result = aggregator.add_observation(
        make_observation(
            110,
            3.67,
            "38",
            0.99,
        )
    )

    # 33 still has more accumulated confidence
    # than 38.
    assert result is not None
    assert result.value == "33"


def test_repeated_stable_value_is_not_duplicated() -> None:

    aggregator = TemporalAggregator(
        stability_window=3,
    )

    values = [
        (100, "33"),
        (105, "33"),
        (110, "33"),
        (115, "33"),
    ]

    stable_events = []

    for frame, value in values:

        result = aggregator.add_observation(
            make_observation(
                frame,
                frame / 30.0,
                value,
                0.95,
            )
        )

        if result is not None:
            stable_events.append(result)

    assert len(stable_events) == 1
    assert stable_events[0].value == "33"


def test_value_change_is_detected() -> None:

    aggregator = TemporalAggregator(
        stability_window=3,
        required_vote_ratio=0.60,
    )

    values = [
        (100, "33"),
        (105, "33"),
        (110, "33"),
        (115, "38"),
        (120, "38"),
        (125, "38"),
    ]

    stable_events = []

    for frame, value in values:

        result = aggregator.add_observation(
            make_observation(
                frame,
                frame / 30.0,
                value,
                0.95,
            )
        )

        if result is not None:
            stable_events.append(result)

    assert len(stable_events) == 2

    assert stable_events[0].value == "33"
    assert stable_events[1].value == "38"


def test_low_confidence_is_ignored() -> None:

    aggregator = TemporalAggregator(
        min_confidence=0.60,
        stability_window=3,
    )

    result = aggregator.add_observation(
        make_observation(
            100,
            3.33,
            "33",
            0.30,
        )
    )

    assert result is None

    assert (
        aggregator.get_current_value(
            "frame_1_score"
        )
        is None
    )


def test_invalid_observation_is_ignored() -> None:

    aggregator = TemporalAggregator(
        stability_window=3,
    )

    result = aggregator.add_observation(
        make_observation(
            100,
            3.33,
            "999",
            0.99,
            status="INVALID",
        )
    )

    assert result is None

    assert (
        aggregator.get_current_value(
            "frame_1_score"
        )
        is None
    )


def test_empty_value_is_ignored() -> None:

    aggregator = TemporalAggregator()

    result = aggregator.add_observation(
        make_observation(
            100,
            3.33,
            "",
            0.99,
        )
    )

    assert result is None