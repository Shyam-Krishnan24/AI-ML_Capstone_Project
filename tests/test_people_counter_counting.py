import pytest

from src.people_counter import PeopleCounter
from src.byte_tracker import ByteTracker
from src.onnx_detector import PersonDetection


GATE = ((100.0, 100.0), (100.0, 300.0))
INSIDE = (50.0, 200.0)


def test_reentry_and_duplicate_counting():
    counter = PeopleCounter(
        initial_occupancy=0,
        gate_line=GATE,
        inside_reference_point=INSIDE,
        deadband=5.0,
        cooldown_frames=5,
    )

    assert counter.update(1, [80, 100, 100, 200], 0) is None
    entered = counter.update(1, [100, 100, 120, 200], 1)
    assert entered is not None
    assert entered.event == "OUT"

    assert counter.update(1, [80, 100, 100, 200], 10) is not None

    assert counter.update(2, [80, 100, 100, 200], 20) is None
    second_crossing = counter.update(2, [100, 100, 120, 200], 21)
    assert second_crossing is not None
    assert second_crossing.event == "OUT"

    duplicate = counter.update(2, [100, 100, 120, 200], 22)
    assert duplicate is None


def test_people_counter_rejects_invalid_gate():
    with pytest.raises(ValueError, match="different"):
        PeopleCounter(gate_line=((100, 100), (100, 100)))


def test_tracker_preserves_id_for_moving_detection():
    tracker = ByteTracker(
        high_threshold=0.35,
        low_threshold=0.10,
        match_threshold=0.30,
        max_age=30,
        min_hits=1,
    )
    first = tracker.update([
        PersonDetection([100, 100, 140, 200], 0.90),
    ])
    second = tracker.update([
        PersonDetection([102, 101, 142, 201], 0.88),
    ])
    assert len(first) == 1
    assert len(second) == 1
    assert first[0].track_id == second[0].track_id
