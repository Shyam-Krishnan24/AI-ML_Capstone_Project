import csv

from scripts.evaluate_counting import (
    match_events,
    relative_count_accuracy,
    write_results,
)


def test_match_events_matches_nearest_event_one_to_one():
    manual = [
        {"time": 10.0, "event": "IN", "person_id": "GT1"},
        {"time": 20.0, "event": "OUT", "person_id": "GT2"},
    ]
    automated = [
        {"time": 11.0, "event": "IN", "person_id": "7"},
        {"time": 21.0, "event": "OUT", "person_id": "8"},
        {"time": 21.5, "event": "OUT", "person_id": "9"},
    ]
    result = match_events(manual, automated, tolerance_seconds=2.0)
    assert len(result["matches"]) == 2
    assert not result["unmatched_manual"]
    assert result["unmatched_automated"] == [2]


def test_match_events_rejects_direction_mismatch():
    manual = [{"time": 5.0, "event": "IN", "person_id": "GT1"}]
    automated = [{"time": 5.1, "event": "OUT", "person_id": "7"}]
    result = match_events(manual, automated, tolerance_seconds=1.0)
    assert not result["matches"]
    assert result["unmatched_manual"] == [0]
    assert result["unmatched_automated"] == [0]


def test_empty_ground_truth_has_zero_counts_and_unmatched_automated(tmp_path):
    manual = []
    automated = [{"time": 3.0, "event": "IN", "person_id": "12"}]
    result = match_events(manual, automated)
    assert result["manual_counts"] == {"IN": 0, "OUT": 0}
    assert result["automated_counts"] == {"IN": 1, "OUT": 0}
    assert result["unmatched_automated"] == [0]

    result["tolerance_seconds"] = 2.0
    result["manual_file"] = "manual.csv"
    result["automated_file"] = "automated.csv"
    matches_csv, summary_md = write_results(result, tmp_path)
    assert matches_csv.is_file()
    assert summary_md.is_file()


def test_relative_count_accuracy_is_zero_floor():
    assert relative_count_accuracy(10, 8) == 0.8
    assert relative_count_accuracy(2, 5) == 0.0
