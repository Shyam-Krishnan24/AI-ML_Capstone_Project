"""Streamlit dashboard for the offline Store People Counter pipeline."""

from pathlib import Path
import shutil
import tempfile

import pandas as pd
import streamlit as st

from scripts.run_people_counter import ROOT, run_pipeline


DEFAULT_VIDEO = ROOT / "input" / "store_cctv.mp4"
DEFAULT_MODEL = ROOT / "models" / "yolov8n.onnx"
DEFAULT_CONFIG = ROOT / "config" / "entrance_band.yaml"
DEFAULT_OUTPUT = ROOT / "reports" / "people_counter"


def validate_paths(video_path: Path, model_path: Path) -> list[str]:
    errors = []
    if not video_path or not video_path.is_file():
        errors.append(f"Video file could not be loaded: {video_path}")
    elif not validate_video(video_path):
        errors.append(f"Video is missing or invalid: {video_path}")
    if not model_path or not model_path.is_file():
        errors.append(f"Model file could not be loaded: {model_path}")
    return errors


def validate_video(video_path: Path) -> bool:
    try:
        import cv2

        if not video_path.is_file():
            return False
        capture = cv2.VideoCapture(str(video_path))
        opened = capture.isOpened()
        capture.release()
        return opened
    except Exception:
        return False


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


st.set_page_config(
    page_title="Store People Counter",
    page_icon="people",
    layout="wide",
)

st.title("Store People Counter")
st.write(
    "Offline people detection, tracking, line-crossing counting and occupancy "
    "dashboard for prerecorded CCTV footage."
)

st.sidebar.header("Input")
uploaded = st.sidebar.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"],
)
use_sample = st.sidebar.checkbox("Use existing sample video", value=uploaded is None)

if uploaded is not None:
    use_sample = False

model_path = DEFAULT_MODEL
if not model_path.is_file():
    st.error(f"Model file could not be loaded: {model_path}")

if uploaded is not None:
    temp_dir = Path(tempfile.mkdtemp(prefix="people_counter_"))
    video_path = temp_dir / uploaded.name
    with video_path.open("wb") as handle:
        handle.write(uploaded.getbuffer())
    run_output_dir = ROOT / "reports" / "dashboard_runs" / uploaded.name.rsplit(".", 1)[0]
    run_initial_dir = run_output_dir / "initial_occupancy"
else:
    video_path = DEFAULT_VIDEO
    run_output_dir = DEFAULT_OUTPUT
    run_initial_dir = ROOT / "reports" / "initial_occupancy"

st.sidebar.caption(
    "This dashboard processes uploaded or sample prerecorded video. "
    "It does not connect to a live camera."
)

if st.sidebar.button("Run people-counting pipeline", type="primary"):
    errors = validate_paths(video_path, model_path)
    if errors:
        for error in errors:
            st.error(error)
    else:
        with st.spinner("Running detection, tracking and counting..."):
            try:
                result = run_pipeline(
                    video_path=video_path,
                    model_path=model_path,
                    config_path=DEFAULT_CONFIG,
                    output_dir=run_output_dir,
                    initial_dir=run_initial_dir,
                )
                st.session_state["run_result"] = result
                st.success("Pipeline completed.")
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")

result = st.session_state.get("run_result")

if result:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Current / final occupancy", result["final_occupancy"])
    col2.metric("Total IN", result["in_count"])
    col3.metric("Total OUT", result["out_count"])
    col4.metric("Initial occupancy", result["initial_occupancy"])

    tracks_df = read_csv(result["tracks_csv"])
    col5.metric("Unique tracked IDs", int(tracks_df["track_id"].nunique()) if not tracks_df.empty else 0)

    st.subheader("Annotated video")
    if result["annotated_video"].is_file():
        st.video(str(result["annotated_video"]))
    else:
        st.warning("Annotated video was not created.")

    timeline_df = read_csv(result["timeline_csv"])
    events_df = read_csv(result["events_csv"])

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Occupancy timeline")
        if not timeline_df.empty:
            st.line_chart(timeline_df.set_index("video_time_seconds")[["occupancy"]])
        else:
            st.info("Occupancy timeline is unavailable.")
    with chart_col2:
        st.subheader("Event timeline")
        if not events_df.empty:
            event_chart = events_df.copy()
            event_chart["IN"] = (event_chart["event"] == "IN").astype(int)
            event_chart["OUT"] = (event_chart["event"] == "OUT").astype(int)
            st.line_chart(
                event_chart.set_index("video_time_seconds")[["IN", "OUT"]]
            )
        else:
            st.info("No crossing events were generated.")

    st.subheader("Generated reports")
    download_specs = [
        ("People-counting events", result["events_csv"]),
        ("Occupancy timeline", result["timeline_csv"]),
        ("Track summary", result["tracks_csv"]),
    ]
    for label, path in download_specs:
        if path.is_file():
            st.download_button(
                label=f"Download {label} CSV",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=f"download-{path.name}",
            )
else:
    st.info("Choose the sample video or upload a prerecorded video, then run the pipeline.")
