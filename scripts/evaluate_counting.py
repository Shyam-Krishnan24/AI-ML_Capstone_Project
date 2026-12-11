"""Compare manual ground-truth crossing events with automated count events."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANUAL = ROOT / "annotations" / "ground_truth_events.csv"
DEFAULT_AUTOMATED = ROOT / "reports" / "people_counter" / "people_counting_events.csv"
DEFAULT_RESULTS = ROOT / "reports" / "counting_evaluation"


def parse_timestamp(value: str) -> float:
    value = str(value).strip()
    if not value:
        return float("nan")
    parts = value.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp: {value}") from exc


def load_manual_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    events = []
    for row in rows:
        direction = str(row.get("event", "")).strip().upper()
        if direction not in {"IN", "OUT"}:
            continue
        time_value = row.get("video_time_seconds")
        if time_value is None:
            time_value = row.get("timestamp")
        events.append({
            "time": parse_timestamp(str(time_value)) if time_value is not None else float("nan"),
            "event": direction,
            "person_id": str(row.get("person_id", row.get("track_id", ""))).strip(),
        })
    return events


def load_automated_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    events = []
    for row in rows:
        direction = str(row.get("event", "")).strip().upper()
        if direction not in {"IN", "OUT"}:
            continue
        time_value = row.get("video_time_seconds")
        if time_value is None:
            time_value = row.get("timestamp")
        events.append({
            "time": parse_timestamp(str(time_value)) if time_value is not None else float("nan"),
            "event": direction,
            "person_id": str(row.get("track_id", row.get("person_id", ""))).strip(),
        })
    return events


def match_events(
    manual_events: Iterable[dict],
    automated_events: Iterable[dict],
    tolerance_seconds: float = 2.0,
) -> dict:
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")

    manual = list(manual_events)
    automated = list(automated_events)
    unmatched_auto = set(range(len(automated)))
    matches = []
    unmatched_manual = []

    for manual_index, manual_event in enumerate(manual):
        candidates = []
        for auto_index in sorted(unmatched_auto):
            auto_event = automated[auto_index]
            if manual_event["event"] != auto_event["event"]:
                continue
            if manual_event["time"] != manual_event["time"]:
                continue
            if auto_event["time"] != auto_event["time"]:
                continue
            difference = abs(manual_event["time"] - auto_event["time"])
            if difference <= tolerance_seconds:
                candidates.append((difference, auto_index))
        if candidates:
            difference, auto_index = min(candidates)
            unmatched_auto.remove(auto_index)
            matches.append({
                "manual_index": manual_index,
                "automated_index": auto_index,
                "direction": manual_event["event"],
                "manual_time": manual_event["time"],
                "automated_time": automated[auto_index]["time"],
                "time_difference": difference,
                "manual_person_id": manual_event["person_id"],
                "automated_track_id": automated[auto_index]["person_id"],
            })
        else:
            unmatched_manual.append(manual_index)

    manual_counts = count_events(manual)
    automated_counts = count_events(automated)
    return {
        "manual_events": manual,
        "automated_events": automated,
        "matches": matches,
        "unmatched_manual": unmatched_manual,
        "unmatched_automated": sorted(unmatched_auto),
        "manual_counts": manual_counts,
        "automated_counts": automated_counts,
    }


def count_events(events: Iterable[dict]) -> dict[str, int]:
    counts = {"IN": 0, "OUT": 0}
    for event in events:
        direction = str(event.get("event", "")).upper()
        if direction in counts:
            counts[direction] += 1
    return counts


def relative_count_accuracy(manual_count: int, automated_count: int) -> float:
    """Relative accuracy = max(0, 1 - absolute_count_error / manual_count).

    This metric is intentionally omitted/undefined when manual_count is zero.
    """
    if manual_count == 0:
        return float("nan")
    return max(0.0, 1.0 - abs(manual_count - automated_count) / manual_count)


def evaluate(
    manual_path: Path = DEFAULT_MANUAL,
    automated_path: Path = DEFAULT_AUTOMATED,
    tolerance_seconds: float = 2.0,
) -> dict:
    manual = load_manual_events(manual_path)
    automated = load_automated_events(automated_path)
    result = match_events(manual, automated, tolerance_seconds)
    result["tolerance_seconds"] = tolerance_seconds
    result["manual_file"] = str(manual_path)
    result["automated_file"] = str(automated_path)
    return result


def write_results(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    matches_csv = output_dir / "counting_evaluation_matches.csv"
    summary_md = output_dir / "counting_evaluation_summary.md"

    with matches_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "match_status", "direction", "manual_time_seconds",
            "automated_time_seconds", "time_difference_seconds",
            "manual_person_id", "automated_track_id",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for match in result["matches"]:
            writer.writerow({
                "match_status": "MATCHED",
                "direction": match["direction"],
                "manual_time_seconds": round(match["manual_time"], 3),
                "automated_time_seconds": round(match["automated_time"], 3),
                "time_difference_seconds": round(match["time_difference"], 3),
                "manual_person_id": match["manual_person_id"],
                "automated_track_id": match["automated_track_id"],
            })
        manual = result["manual_events"]
        automated = result["automated_events"]
        for index in result["unmatched_manual"]:
            event = manual[index]
            writer.writerow({
                "match_status": "UNMATCHED_MANUAL",
                "direction": event["event"],
                "manual_time_seconds": round(event["time"], 3),
            })
        for index in result["unmatched_automated"]:
            event = automated[index]
            writer.writerow({
                "match_status": "UNMATCHED_AUTOMATED",
                "direction": event["event"],
                "automated_time_seconds": round(event["time"], 3),
                "automated_track_id": event["person_id"],
            })

    manual_counts = result["manual_counts"]
    automated_counts = result["automated_counts"]
    in_error = abs(manual_counts["IN"] - automated_counts["IN"])
    out_error = abs(manual_counts["OUT"] - automated_counts["OUT"])
    manual_total = manual_counts["IN"] + manual_counts["OUT"]
    auto_total = automated_counts["IN"] + automated_counts["OUT"]
    total_error = abs(manual_total - auto_total)
    in_accuracy = relative_count_accuracy(manual_counts["IN"], automated_counts["IN"])
    out_accuracy = relative_count_accuracy(manual_counts["OUT"], automated_counts["OUT"])
    total_accuracy = relative_count_accuracy(manual_total, auto_total)
    matched_count = len(result["matches"])

    summary = [
        "# Counting Evaluation Summary",
        "",
        "## Method",
        f"- Manual source: `{result['manual_file']}`",
        f"- Automated source: `{result['automated_file']}`",
        f"- Matching tolerance: {result['tolerance_seconds']:.3f} seconds.",
        "- Events match only when direction is identical and timestamps differ by no more than the tolerance.",
        "- Matching is one-to-one and greedy in manual-annotation order, using the nearest remaining automated event.",
        "- Existing annotations are not assumed to cover every event. Unmatched rows are reported rather than inferred.",
        "",
        "## Results",
        "",
        "| Metric | Manual | Automated | Absolute error | Relative count accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    summary.append(
        f"| IN | {manual_counts['IN']} | {automated_counts['IN']} | {in_error} | "
        f"{in_accuracy * 100:.2f}% |" if manual_counts["IN"] else
        f"| IN | {manual_counts['IN']} | {automated_counts['IN']} | {in_error} | Undefined (manual count is zero) |"
    )
    summary.append(
        f"| OUT | {manual_counts['OUT']} | {automated_counts['OUT']} | {out_error} | "
        f"{out_accuracy * 100:.2f}% |" if manual_counts["OUT"] else
        f"| OUT | {manual_counts['OUT']} | {automated_counts['OUT']} | {out_error} | Undefined (manual count is zero) |"
    )
    summary.append(
        f"| Total events | {manual_total} | {auto_total} | {total_error} | "
        f"{total_accuracy * 100:.2f}% |" if manual_total else
        f"| Total events | {manual_total} | {auto_total} | {total_error} | Undefined (manual count is zero) |"
    )
    summary.extend([
        "",
        f"- Matched events: {matched_count}",
        f"- Unmatched manual events: {len(result['unmatched_manual'])}",
        f"- Unmatched automated events: {len(result['unmatched_automated'])}",
        "",
        "Relative count accuracy is `max(0, 1 - absolute_error / manual_count)` and is not an event-precision metric.",
        "It is only meaningful when the manual count is greater than zero.",
        "",
        "## Limitations",
        "- Ground-truth coverage may be incomplete.",
        "- Timestamps can describe a nearby annotated frame rather than the exact automated crossing instant.",
        "- Re-entry and ID switches are not resolved to a person identity by this event-only comparison.",
    ])
    summary_md.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return matches_csv, summary_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate automated people counts against manual annotations")
    parser.add_argument("--manual", type=Path, default=DEFAULT_MANUAL)
    parser.add_argument("--automated", type=Path, default=DEFAULT_AUTOMATED)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    if not args.manual.exists():
        raise SystemExit(f"Manual ground-truth file not found: {args.manual}")
    if not args.automated.exists():
        raise SystemExit(f"Automated event file not found: {args.automated}")

    result = evaluate(args.manual, args.automated, args.tolerance)
    matches_csv, summary_md = write_results(result, args.output_dir)
    mc = result["manual_counts"]
    ac = result["automated_counts"]
    print("COUNTING EVALUATION")
    print(f"Manual IN: {mc['IN']} | Automated IN: {ac['IN']} | Absolute error: {abs(mc['IN'] - ac['IN'])}")
    print(f"Manual OUT: {mc['OUT']} | Automated OUT: {ac['OUT']} | Absolute error: {abs(mc['OUT'] - ac['OUT'])}")
    print(f"Matched events: {len(result['matches'])}")
    print(f"Unmatched manual: {len(result['unmatched_manual'])}")
    print(f"Unmatched automated: {len(result['unmatched_automated'])}")
    print(f"Matches CSV: {matches_csv}")
    print(f"Summary: {summary_md}")


if __name__ == "__main__":
    main()
