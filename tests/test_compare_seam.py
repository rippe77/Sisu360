"""Synthetic diagnostics for the offline seam driver. No reference executable required."""

from pathlib import Path
import sys

import numpy as np
import pytest

import seam_scene as scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import compare_seam as driver


def test_score_reports_failures_separately():
    truth = np.stack([scene.ideal("pole", i) for i in range(21)])
    actual = truth.copy()
    actual[10, :, 315:325] = 105
    actual[12, :, 315:325] = 220
    result = driver.score("pole", 1, truth, actual)
    assert result["frames"] == 21 and result["band_ssim"] < 1
    assert result["pole"]["dropped"] == result["pole"]["double_edges"] == 1
    assert result["pole"]["single_runs"] == 19
    assert result["pole"]["max_position_error"] == 0
    assert result["pole"]["max_width_error"] == 10
    assert result["pole"]["max_peak_loss"] > 50
    assert result["pole"]["midpoint_peak"] < 170
    with pytest.raises(driver.Mismatch, match="count"):
        driver.score("pole", 1, truth, actual[:-1])


def test_reject_incomplete_or_retimed_output():
    stream = dict(index=0, time_base="1/60000", width=640, height=360, codec_name="prores",
                  pix_fmt="yuv422p10le", profile="HQ", color_range="tv", color_space="bt709")
    frames = [dict(stream_index=0, pts=i*2000, width=640, height=360) for i in range(10)]
    report = dict(streams=[stream], frames=frames)
    driver.check_video(report, 10)
    frames[7]["pts"] += 1
    with pytest.raises(driver.Mismatch, match="timestamp"):
        driver.check_video(report, 10)
    frames[7]["pts"] -= 1
    with pytest.raises(driver.Mismatch, match="count"):
        driver.check_video(report, 9)
    stream["color_range"] = "pc"
    with pytest.raises(driver.Mismatch, match="color"):
        driver.check_video(report, 10)


def test_camera_keys_and_duration():
    shot = driver.shot("synthetic.insv", 21, -90)
    assert shot["reference_frame"] == "camera" and shot["lens_profile"] == "bare"
    assert shot["yaw_deg"][0]["value"] == -90 and shot["horizontal_fov_deg"][0]["value"] == 50
    assert shot["virtual_shutter_angle_deg"][0]["value"] == 0
    assert shot["source_time_s"][-1] == dict(frame=21, value=.7, ease="linear")
