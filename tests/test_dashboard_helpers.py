from pathlib import Path

from app import read_csv, validate_paths, validate_video
from src.onnx_detector import ONNXPersonDetector


def test_validate_missing_paths_reports_both_errors(tmp_path):
    errors = validate_paths(tmp_path / "missing.mp4", tmp_path / "missing.onnx")
    assert len(errors) == 2
    assert "Video" in errors[0]
    assert "Model" in errors[1]


def test_validate_video_rejects_missing_file(tmp_path):
    assert not validate_video(tmp_path / "missing.mp4")


def test_read_csv_missing_file_is_empty(tmp_path):
    assert read_csv(tmp_path / "missing.csv").empty


def test_missing_model_file_is_rejected(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        ONNXPersonDetector(model_path=tmp_path / "missing.onnx")
