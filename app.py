
"""Streamlit dashboard for the offline Store People Counter pipeline."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd
import streamlit as st

from scripts.run_people_counter import ROOT, run_pipeline


DEFAULT_VIDEO = ROOT / "input" / "store_cctv.mp4"
DEFAULT_MODEL = ROOT / "models" / "yolov8n.onnx"
DEFAULT_CONFIG = ROOT / "config" / "entrance_band.yaml"
DEFAULT_OUTPUT = ROOT / "reports" / "people_counter"
MANUAL_EVENTS = ROOT / "annotations" / "ground_truth_events.csv"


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


def make_browser_video(video_path: Path) -> Path | None:
    """Create an H.264 copy for reliable browser playback."""

    if not video_path.is_file():
        return None

    browser_path = video_path.with_name(
        f"{video_path.stem}_browser.mp4"
    )

    if browser_path.is_file() and (
        browser_path.stat().st_mtime >= video_path.stat().st_mtime
    ):
        return browser_path

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        return None

    command = [
        ffmpeg,
        "-y",
        "-i", str(video_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(browser_path),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        return browser_path if browser_path.is_file() else None

    except (subprocess.CalledProcessError, OSError):
        return None


def display_count_comparison(events_df: pd.DataFrame) -> None:
    """Compare sample-video automated counts with manual annotations."""

    manual_df = read_csv(MANUAL_EVENTS)

    if manual_df.empty or "event" not in manual_df.columns:
        return

    if events_df.empty or "event" not in events_df.columns:
        return

    manual_in = int((manual_df["event"] == "IN").sum())
    manual_out = int((manual_df["event"] == "OUT").sum())

    automated_in = int((events_df["event"] == "IN").sum())
    automated_out = int((events_df["event"] == "OUT").sum())

    manual_total = manual_in + manual_out
    automated_total = automated_in + automated_out

    total_error = abs(manual_total - automated_total)
    agreement = (
        max(0, 1 - total_error / manual_total) * 100
        if manual_total
        else 0
    )

    st.subheader("AI results compared with manual annotations")

    st.caption(
        "This comparison is available for the sample CCTV video. "
        "Manual annotations are a reference, not guaranteed perfect ground truth."
    )

    comparison = pd.DataFrame(
        {
            "Direction": ["People entering", "People leaving", "Total events"],
            "Manual annotations": [
                manual_in,
                manual_out,
                manual_total,
            ],
            "AI detected": [
                automated_in,
                automated_out,
                automated_total,
            ],
        }
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True,
    )

    metric_col1, metric_col2 = st.columns(2)

    metric_col1.metric(
        "Overall count agreement",
        f"{agreement:.1f}%",
        help=(
            "Calculated from the difference between total manual and AI event "
            "counts. This is not object-tracking accuracy."
        ),
    )

    metric_col2.metric(
        "Difference in total counts",
        total_error,
        help="Absolute difference between the manual and AI total event counts.",
    )

    st.info(
        "**How to interpret this:** The AI count may differ from the manual "
        "count because of missed detections, group crossings, occlusion, "
        "incomplete annotations or mistakes during manual counting. "
        "A difference alone does not prove which count is correct."
    )


st.set_page_config(
    page_title="Store People Counter",
    page_icon="people",
    layout="wide",
)

st.title("Store People Counter")

st.write(
    "An AI-powered system that detects and tracks people in prerecorded "
    "CCTV footage and counts people entering and leaving a monitored area."
)

st.sidebar.header("Input")

uploaded = st.sidebar.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"],
)

use_sample = st.sidebar.checkbox(
    "Use existing sample video",
    value=uploaded is None,
)

if uploaded is not None:
    use_sample = False

model_path = DEFAULT_MODEL

if not model_path.is_file():
    st.error(f"Model file could not be loaded: {model_path}")

if uploaded is not None:
    temp_dir = Path(tempfile.mkdtemp(prefix="people_counter_"))
    video_path = temp_dir / Path(uploaded.name).name

    with video_path.open("wb") as handle:
        handle.write(uploaded.getbuffer())

    run_output_dir = (
        ROOT / "reports" / "dashboard_runs" /
        video_path.stem
    )
    run_initial_dir = run_output_dir / "initial_occupancy"

else:
    video_path = DEFAULT_VIDEO
    run_output_dir = DEFAULT_OUTPUT
    run_initial_dir = ROOT / "reports" / "initial_occupancy"

st.sidebar.caption(
    "This dashboard processes prerecorded videos. "
    "It does not connect to a live CCTV camera."
)

if st.sidebar.button(
    "Run people-counting pipeline",
    type="primary",
):
    errors = validate_paths(video_path, model_path)

    if errors:
        for error in errors:
            st.error(error)

    else:
        with st.spinner(
            "Detecting people, tracking movement and counting crossings..."
        ):
            try:
                result = run_pipeline(
                    video_path=video_path,
                    model_path=model_path,
                    config_path=DEFAULT_CONFIG,
                    output_dir=run_output_dir,
                    initial_dir=run_initial_dir,
                )

                st.session_state["run_result"] = result
                st.session_state["run_video_path"] = str(video_path)

                st.success("People-counting analysis completed successfully.")

            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")


result = st.session_state.get("run_result")

if result:

    st.divider()
    st.header("People-counting overview")

    st.caption(
        "The following numbers summarize the latest video-processing run."
    )

    tracks_df = read_csv(result["tracks_csv"])
    events_df = read_csv(result["events_csv"])

    unique_tracks = (
        int(tracks_df["track_id"].nunique())
        if not tracks_df.empty and "track_id" in tracks_df.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Estimated final occupancy",
        result["final_occupancy"],
    )

    col2.metric(
        "People entering",
        result["in_count"],
    )

    col3.metric(
        "People leaving",
        result["out_count"],
    )

    col4.metric(
        "Unique tracking IDs",
        unique_tracks,
    )

    st.caption(
        "A tracking ID represents a detected track, not necessarily a "
        "verified unique person. Initial occupancy is estimated."
    )

    with st.expander("What do these numbers mean?"):
        st.markdown(
            """
            - **Estimated final occupancy:** Estimated number of people
              remaining after processing the video.
            - **People entering:** Number of inward line-crossing events
              detected by the system.
            - **People leaving:** Number of outward line-crossing events
              detected by the system.
            - **Unique tracking IDs:** Number of distinct tracking IDs
              assigned during the video. ID changes can cause one person
              to receive more than one ID.
            """
        )

    st.divider()
    st.header("Annotated video")

    annotated_video = Path(result["annotated_video"])

    if annotated_video.is_file():

        browser_video = make_browser_video(annotated_video)

        if browser_video is not None:
            st.video(str(browser_video))
            st.caption(
                "Browser-compatible H.264 version of the annotated video."
            )

        else:
            st.warning(
                "Could not create a browser-compatible video. "
                "The original annotated video is available below."
            )
            st.video(str(annotated_video))

    else:
        st.warning("Annotated video was not created.")

    st.divider()
    st.header("People movement analysis")

    chart_col1, chart_col2 = st.columns(2)

    timeline_df = read_csv(result["timeline_csv"])

    with chart_col1:
        st.subheader("Occupancy over time")

        if (
            not timeline_df.empty
            and {"video_time_seconds", "occupancy"}.issubset(
                timeline_df.columns
            )
        ):
            st.line_chart(
                timeline_df.set_index("video_time_seconds")[["occupancy"]]
            )
            st.caption(
                "Shows how the estimated number of people inside the "
                "monitored area changes throughout the video."
            )
        else:
            st.info("Occupancy timeline is unavailable.")

    with chart_col2:
        st.subheader("Entry and exit events")

        if (
            not events_df.empty
            and {"video_time_seconds", "event"}.issubset(events_df.columns)
        ):
            event_chart = events_df.copy()
            event_chart["IN"] = (event_chart["event"] == "IN").astype(int)
            event_chart["OUT"] = (event_chart["event"] == "OUT").astype(int)

            st.line_chart(
                event_chart.set_index("video_time_seconds")[["IN", "OUT"]]
            )

            st.caption(
                "Shows where the system recorded people entering and leaving."
            )

        else:
            st.info("No crossing events were generated.")

    st.divider()

    if (
        st.session_state.get("run_video_path") == str(DEFAULT_VIDEO)
        and DEFAULT_VIDEO.is_file()
    ):
        display_count_comparison(events_df)

    st.divider()
    st.header("Event details")

    if not events_df.empty:
        st.dataframe(
            events_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No people-crossing events are available.")

    st.divider()
    st.header("Download reports")

    st.write(
        "Download the generated CSV files for further analysis "
        "or inclusion in the project report."
    )

    download_specs = [
        ("People-counting events", result["events_csv"]),
        ("Occupancy timeline", result["timeline_csv"]),
        ("Track summary", result["tracks_csv"]),
    ]

    download_cols = st.columns(3)

    for index, (label, path) in enumerate(download_specs):
        if path.is_file():
            download_cols[index].download_button(
                label=f"Download {label}",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=f"download-{path.name}",
                use_container_width=True,
            )

else:
    st.info(
        "Choose the sample CCTV video or upload a prerecorded video "
        "from the sidebar, then click **Run people-counting pipeline**."
    )

    st.markdown(
        """
        ### Dashboard features

        - Automatic person detection and tracking.
        - Entry and exit counting.
        - Estimated occupancy monitoring.
        - Annotated video playback.
        - Movement charts and downloadable reports.
        """
    )
