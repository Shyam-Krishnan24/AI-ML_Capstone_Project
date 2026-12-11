"""Create a short demo clip from the existing annotated output video."""

import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "reports" / "people_counter" / "annotated_people_counter.mp4"
DEFAULT_OUTPUT = ROOT / "reports" / "demo" / "tracking_demo.mp4"


def create_demo(source: Path, output: Path, start_seconds: float, duration_seconds: float) -> dict:
    if not source.is_file():
        raise FileNotFoundError(f"Annotated source video not found: {source}")
    if start_seconds < 0 or duration_seconds <= 0:
        raise ValueError("start_seconds must be non-negative and duration_seconds positive")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open annotated video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Invalid source video metadata")

    start_frame = int(round(start_seconds * fps))
    end_frame = int(round((start_seconds + duration_seconds) * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create demo video: {output}")

    frame_index = start_frame
    written = 0
    while frame_index < end_frame:
        ok, frame = capture.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
        frame_index += 1

    capture.release()
    writer.release()
    return {
        "source": source,
        "output": output,
        "fps": fps,
        "start_seconds": start_seconds,
        "duration_seconds": written / fps,
        "frames": written,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a short clip from the annotated output")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", type=float, default=38.0)
    parser.add_argument("--duration", type=float, default=30.0)
    args = parser.parse_args()
    result = create_demo(args.source, args.output, args.start, args.duration)
    print(f"Demo clip created: {result['output']}")
    print(f"Source: {result['source']}")
    print(f"Segment: {result['start_seconds']:.2f}s to "
          f"{result['start_seconds'] + result['duration_seconds']:.2f}s")
    print(f"Frames: {result['frames']} at {result['fps']:.3f} fps")


if __name__ == "__main__":
    main()
