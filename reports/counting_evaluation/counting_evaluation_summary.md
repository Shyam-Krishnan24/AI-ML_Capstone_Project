# Counting Evaluation Summary

## Method
- Manual source: `annotations/ground_truth_events.csv`
- Automated source: `reports/people_counter/people_counting_events.csv`
- Matching tolerance: 2.000 seconds.
- Events match only when direction is identical and timestamps differ by no more than the tolerance.
- Matching is one-to-one and greedy in manual-annotation order, using the nearest remaining automated event.
- Existing annotations are not assumed to cover every event. Unmatched rows are reported rather than inferred.

## Results

| Metric | Manual | Automated | Absolute error | Relative count accuracy |
|---|---:|---:|---:|---:|
| IN | 6 | 5 | 1 | 83.33% |
| OUT | 4 | 2 | 2 | 50.00% |
| Total events | 10 | 7 | 3 | 70.00% |

- Matched events: 5
- Unmatched manual events: 5
- Unmatched automated events: 2

Relative count accuracy is `max(0, 1 - absolute_error / manual_count)` and is not an event-precision metric.
It is only meaningful when the manual count is greater than zero.

## Limitations
- Ground-truth coverage may be incomplete.
- Timestamps can describe a nearby annotated frame rather than the exact automated crossing instant.
- Re-entry and ID switches are not resolved to a person identity by this event-only comparison.
