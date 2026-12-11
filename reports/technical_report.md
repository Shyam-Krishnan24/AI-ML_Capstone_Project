# Store People Counter: Technical Report

## 1. Project overview and problem statement

This project implements an offline system for detecting and tracking people in prerecorded retail/CCTV-style video, counting movements across a calibrated entrance line, and estimating occupancy. The problem is difficult because a person may be partially hidden, overlap another person, leave and re-enter the frame, or be detected intermittently. The project therefore combines person detection, multi-object tracking, directional line-crossing logic, occupancy estimation, video annotation, and report generation.

The result is designed as a college capstone demonstration rather than a certified crowd-management or safety system. It does not connect to a live camera, and this report does not present it as continuously validated against every event in the full video.

## 2. System architecture and workflow

The pipeline is implemented in `scripts/run_people_counter.py` and reuses:

1. `src/onnx_detector.py` for YOLOv8n/ONNX person detection.
2. `src/byte_tracker.py` for custom tracking.
3. `src/people_counter.py` for footpoint line-crossing and occupancy updates.
4. OpenCV for frame decoding and annotated MP4 writing.
5. CSV writers for event, occupancy, track, and candidate reports.

The workflow is: decode a frame, resize and normalize it for the ONNX model, detect person boxes, run the tracker, update the gate counter, draw annotations, and write results. Initial occupancy is estimated from stable tracks visible during the opening two seconds. The full video is then processed once, and the final occupancy is initial occupancy plus IN events minus OUT events.

The Streamlit dashboard is an interface over this pipeline. It may process the existing sample or an uploaded prerecorded video, display final metrics and timelines, and provide CSV downloads. A dashboard run is not a live camera feed.

## 3. Object detection using YOLOv8n ONNX

The detector uses YOLOv8n exported to ONNX and runs through ONNX Runtime's CPU provider. It extracts COCO class 0 (person) detections, applies a confidence threshold of 0.25 and OpenCV NMS at an IoU threshold of 0.40, and returns xyxy boxes.

The detector was evaluated on 11 manually annotated sample frames at an evaluation IoU threshold of 0.50. The existing full-body annotation set produced 72 true positives, 28 false positives, and 34 false negatives:

- Precision: 72.00%
- Recall: 67.92%
- F1-score: 69.90%

This is a limited sample result. It is not full-video detector performance or a claim of real-world generalization. It also uses frame/box evaluation, not tracking or counting accuracy.

## 4. Object tracking using the custom ByteTrack-style implementation

The project uses a custom implementation, not official ByteTrack. `src/byte_tracker.py` predicts track state with a constant-velocity Kalman-style filter, converts detections to center/width/height measurements, and associates detections with tracks using IoU and center-distance similarity.

Association is split into high-confidence detections and low-confidence recovery. A track receives a new ID on an unmatched high-confidence detection, continues for a configurable missed-frame age, and is removed after expiry. The pipeline configuration uses high 0.35, low 0.10, match threshold 0.30, maximum age 30, and minimum one hit.

This implementation has persistent IDs within the tracker lifetime, but there is no appearance embedding or re-identification model. A person who leaves and later re-enters after losing the original track may receive a different ID. Occlusion may fragment a track or create duplicate IDs.

## 5. Line-crossing detection and people counting

The gate is a finite line calibrated in `config/entrance_band.yaml`. For every active track, the counter uses the bottom-centre point of the bounding box. It calculates signed distance from the line and requires a sign change plus a true segment intersection with the finite gate. A deadband and five-frame cooldown reduce repeated detections of the same boundary crossing.

The direction is determined by the previous side and the point on the inside reference side. The counter increments IN or OUT once and updates occupancy. Re-entry can therefore create an additional event if the tracker keeps or recreates a usable track and the footpoint crosses in the required direction.

The existing run generated 5 IN events and 2 OUT events, while initial occupancy was estimated as 7 and final occupancy as 10.

## 6. Initial occupancy estimation

Initial occupancy is estimated from stable tracks first seen within the opening 0.5-second window and present for at least five observations during the opening two seconds. The candidate must also be on the inside side of the calibrated gate. The candidate report records track ID, first frame, observations, footpoint, inside-side status, and selection result.

The current candidate report selected 7 of 9 opening tracks. This is an estimate, not an independently measured ground-truth count. It depends on the opening frames, detector quality, gate calibration, and tracker stability.

## 7. Dataset and annotation methodology

The source is `input/store_cctv.mp4`, a prerecorded 1270x720 CCTV recording at approximately 13.093 FPS and 1452 frames (approximately 110.9 seconds). Detection annotations cover selected frames. Event annotations are stored in `annotations/ground_truth_events.csv` and include frame index, timestamp, IN/OUT direction, a person ID when known, and notes.

The ground truth should be treated as limited, manually recorded event annotations. It contains 10 event rows, 6 IN and 4 OUT. It does not document complete coverage of every person or every event in the full video.

Frame annotations, event annotations, and the final count CSV serve different purposes: frame/box annotations measure detection, event rows compare crossings, and occupancy observations represent a separate state quantity.

## 8. Evaluation methodology and actual results

### 8.1 Detector evaluation

The detector evaluator matches annotated person boxes and predictions at IoU 0.50 using greedy one-to-one matching. It reports precision, recall, and F1. The actual limited-sample result is 72.00% precision, 67.92% recall, and 69.90% F1 as described above.

### 8.2 Counting evaluation

`scripts/evaluate_counting.py` compares manual and automated crossing events with a configurable timestamp tolerance. The project run uses 2.0 seconds. Matching requires the same IN/OUT direction, is one-to-one, and uses the nearest remaining automated event in manual annotation order. Unmatched manual or automated events are reported separately.

Using `annotations/ground_truth_events.csv` and `reports/people_counter/people_counting_events.csv`, the actual result is:

| Metric | Manual | Automated | Absolute error | Relative count accuracy |
|---|---:|---:|---:|---:|
| IN | 6 | 5 | 1 | 83.33% |
| OUT | 4 | 2 | 2 | 50.00% |
| Total | 10 | 7 | 3 | 70.00% |

The relative-count metric is `max(0, 1 - absolute_error / manual_count)`. It is only mathematically meaningful when the manual count is non-zero and is not an event precision/recall metric. It does not prove 70% event accuracy. The 2.0-second one-to-one comparison matched 5 events, left 5 manual events unmatched, and left 2 automated events unmatched.

These figures show count disagreement, but they cannot establish missing-event precision for the whole video because the manual file may not cover every event.

### 8.3 Tracking evaluation

No complete MOT ground-truth identity labels are available. Therefore, this report does not claim a MOTA, HOTA, IDF1, or other tracking accuracy score. The track summary records observed IDs and lifespans but does not prove correct identity association.

## 9. Failure cases and limitations

- **Occlusion:** A person hidden behind a display or another person may miss detections. Prediction may bridge brief gaps, but longer gaps can terminate or split a track.
- **ID switches:** Identity may transfer when overlapping detections are associated incorrectly or when a lost track is recreated.
- **Re-entry:** Re-entry is supported in principle by signed-side changes, but re-identification is not. A re-entering person can receive a new tracker ID.
- **Missed detections:** Low confidence or hidden/full-body absence can produce no track update or no crossing.
- **False detections:** Non-person objects or partial silhouettes could create temporary tracks.
- **Boundary ambiguity:** The footpoint and a finite line cannot perfectly represent all body positions. A person standing on or crossing slowly across the line can produce ambiguous transitions.
- **Initial occupancy:** The estimate is based on opening-frame stability and the calibrated side of the line.
- **Counting coverage:** The existing manual event file is limited and does not cover every possible event.
- **No appearance model:** Similar-looking people cannot be re-associated reliably after prolonged absence.

Privacy and data-quality limitations should also be considered before deployment. The project should use authorized footage and avoid publishing identifiable CCTV captures.

## 10. Future improvements and conclusion

Future work should collect complete event and tracking ground truth, increase frame-level detector annotations, calibrate the gate on additional clips, and evaluate at a range of confidence thresholds and timestamp tolerances. Tracking could benefit from appearance embeddings and re-identification, while counting could use a wider region or a more robust full-body/footpoint model.

Additional work could include staff/customer classification only after collecting and ethically labeling a suitable dataset. The project could also add frame-level active-track summaries and confidence indicators.

The implemented system successfully demonstrates detection, custom tracking, gate crossing, initial occupancy estimation, CSV reporting, an annotated video, a Streamlit interface, and limited detector/counting evaluation. The results are reproducible, but should remain limited to the existing footage and small sample annotations. The central capstone conclusion is that the implementation works end-to-end while known tracking and ground-truth limitations prevent a claim of production-grade counting accuracy.
