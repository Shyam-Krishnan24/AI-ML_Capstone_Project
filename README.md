
# Store People Counter

Store People Counter is an offline Python computer-vision project that detects people in prerecorded CCTV video, assigns persistent tracking IDs with a custom ByteTrack-style tracker, estimates initial occupancy, counts entrance/exit line crossings, and exports annotated video and CSV reports.

This project does not claim to provide live camera tracking. It processes a local video file selected by the user or the existing sample recording.

## Features

- YOLOv8n person detection through ONNX Runtime.
- Custom two-stage, IoU-based `ByteTracker` implementation with Kalman-style motion prediction.
- Persistent tracker IDs and finite gate-line crossing detection.
- Initial occupancy estimation from stable tracks visible in the opening frames.
- Annotated MP4, detailed event CSV, occupancy timeline, and track summary.
- Manual-versus-automated counting evaluation with a documented timestamp tolerance.
- Streamlit dashboard for prerecorded video upload and pipeline execution.
- Synthetic tests for event matching, counting, missing files, re-entry/duplicate behavior, and tracker behavior.

## Architecture and workflow

```text
Video file
  -> OpenCV frame decoding
  -> YOLOv8n ONNX person detection
  -> custom ByteTrack-style tracker
  -> footpoint/gate-line crossing logic
  -> occupancy and IN/OUT counts
  -> annotated MP4 and CSV reports
```

Initial occupancy is estimated separately from stable tracks appearing inside the calibrated side of the entrance during the opening two seconds. The full video is then processed with the same detector, tracker, and `PeopleCounter` logic.

## Folder structure

```text
app.py                         Streamlit dashboard
src/onnx_detector.py           YOLOv8n ONNX detector
src/byte_tracker.py            Custom ByteTrack-style tracker
src/people_counter.py          Line crossing and occupancy logic
scripts/run_people_counter.py  Existing end-to-end pipeline
scripts/evaluate_counting.py   Manual-versus-automated event evaluation
scripts/create_demo_clip.py    Demo clip generator
config/entrance_band.yaml      Calibrated gate line and inside reference
input/store_cctv.mp4           Existing sample (not overwritten)
models/yolov8n.onnx            Required ONNX model
annotations/                  Manual annotations and templates
reports/people_counter/       Existing pipeline outputs
reports/counting_evaluation/  Evaluation outputs
tests/                         pytest suite
```

## Prerequisites

- Linux or Windows 10/11.
- Python 3.10–3.12 is recommended.
- `input/store_cctv.mp4` and `models/yolov8n.onnx` for the default pipeline.
- A desktop environment if you want to open the generated MP4 directly.

## Linux installation

```bash
git clone https://github.com/Shyam-Krishnan24/AI-ML_Capstone_Project.git
cd AI-ML_Capstone_Project

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If OpenCV cannot open video codecs on a minimal Linux installation, install your distribution's FFmpeg/GStreamer codec packages. ONNX Runtime uses CPU execution in this project.

## Windows installation

```powershell
git clone https://github.com/Shyam-Krishnan24/AI-ML_Capstone_Project.git
cd AI-ML_Capstone_Project

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process RemoteSigned` in the current terminal or activate with `.venv\Scripts\Activate.bat`.

## Run the people-counting pipeline

Default sample:

```bash
python -m scripts.run_people_counter
```

Custom paths:

```bash
python -m scripts.run_people_counter \
  --video input/store_cctv.mp4 \
  --model models/yolov8n.onnx \
  --config config/entrance_band.yaml \
  --output-dir reports/people_counter \
  --initial-dir reports/initial_occupancy
```

The pipeline requires a readable video, model, and YAML configuration. Export the four-column submission CSV after the detailed event CSV exists:

```bash
python -m scripts.export_submission_events
```

## Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. The dashboard accepts an uploaded MP4/AVI/MOV/MKV or uses `input/store_cctv.mp4`, runs the existing pipeline, shows metrics and timelines, displays the annotated MP4, and provides CSV downloads.

## Run tests

```bash
python -m pytest -q
```

The suite uses synthetic data for new counting, evaluation, dashboard, and duplicate/re-entry tests and does not modify project footage or annotations.

## Generate the counting evaluation

```bash
python -m scripts.evaluate_counting \
  --manual annotations/ground_truth_events.csv \
  --automated reports/people_counter/people_counting_events.csv \
  --tolerance 2.0 \
  --output-dir reports/counting_evaluation
```

The comparison performs one-to-one greedy matching in manual annotation order. An event is matched only when the direction is the same and the timestamps are within 2.0 seconds. The output is `counting_evaluation_matches.csv` plus `counting_evaluation_summary.md`.

## Generate the demonstration clip

The existing annotated video is the source. The current script extracts 38–68 seconds:

```bash
python -m scripts.create_demo_clip \
  --source reports/people_counter/annotated_people_counter.mp4 \
  --output reports/demo/tracking_demo.mp4 \
  --start 38 \
  --duration 30
```

The segment preserves rendered boxes and IDs; it does not rerun detection or alter the source video.

## Output files

| File | Description |
|---|---|
| `reports/people_counter/annotated_people_counter.mp4` | Detection boxes, tracking IDs, gate line and occupancy annotation |
| `reports/people_counter/people_counting_events.csv` | Detailed IN/OUT crossing events |
| `reports/people_counter/events.csv` | Submission-format timestamp/person/event/headcount CSV |
| `reports/people_counter/occupancy_timeline.csv` | Frame-by-frame occupancy and count timeline |
| `reports/people_counter/track_summary.csv` | Track IDs and first/last observed frames |
| `reports/initial_occupancy/initial_occupancy_candidates.csv` | Initial-occupancy candidate analysis |
| `reports/counting_evaluation/counting_evaluation_matches.csv` | Manual/automated event matches and unmatched events |
| `reports/counting_evaluation/counting_evaluation_summary.md` | Readable count evaluation summary |
| `reports/demo/tracking_demo.mp4` | Short clip generated from the annotated output |
| `reports/technical_report.md` | Capstone technical report |

Generated MP4s and dashboard-run directories are ignored by Git; caches and virtual environments are also ignored.

## Known limitations

- Detection and tracking are CPU-only in the current implementation.
- The entrance line and inside-reference point are calibrated to the existing sample.
- Occlusion, short missed detections, re-entry, and ID switches can affect tracking.
- The counter uses the bottom-centre of the bounding box and may be ambiguous near the gate.
- Ground-truth event annotations are incomplete for a full-video accuracy claim.
- No staff/customer classifier or live-camera integration is implemented.

## Dataset and privacy considerations

Use only footage for which recording and processing are authorized. Remove or retain face-identifying material according to institutional and local privacy requirements. This project stores only derived bounding-box, track, and event information in reports; do not publish footage containing identifiable people without appropriate consent or anonymization.
