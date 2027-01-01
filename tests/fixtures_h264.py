"""Use the H.264 encoders available in the active FFmpeg test SDK."""
import os
import subprocess

import pytest


def software_encoder(*, required=False):
    available = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"]).split()
    for codec in ("libx264", "libopenh264"):
        if codec.encode() in available:
            return codec
    if required:
        pytest.fail("No software H.264 encoder. Set SISU360_TEST_ENCODER for GPU fixtures.")
    pytest.skip("Software H.264 diagnostic needs libx264 or libopenh264")


def fixture_encoder():
    return os.getenv("SISU360_TEST_ENCODER") or software_encoder(
        required=os.getenv("SISU360_TEST_CUDA") == "1"
    )
