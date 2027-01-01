"""Optional installed CPU wheel check on an actual driverless host."""
import os

import numpy as np
import pytest
import sisu360 as s

from fixtures_h264 import software_encoder
from sphere import sphere
from test_time import encode


@pytest.mark.skipif(os.getenv("SISU360_TEST_NO_DRIVER") != "1", reason="requires driverless CPU test environment")
def test_driverless_fallback(tmp_path):
    raw = tmp_path / "chart.y4m"
    sphere(raw)
    # H.264 has a CUDA decoder configuration. The auto path reaches device
    # creation and exercises fallback on a host without a visible GPU.
    path = encode(raw, "chart.mp4", "-i", raw, "-c:v", software_encoder(required=True),
                  "-pix_fmt", "yuv420p")
    options = dict(layout="equirect")
    assert s.inspect(path, backend="cuda", **options).backend == ""
    view = s.View(65, 33)
    with s.open(path, **options) as cpu:
        assert cpu.info.backend == "cpu" and not cpu.info.fallback
        expected = cpu.next().render(view)
    with s.open(path, backend="auto", **options) as auto:
        assert auto.info.backend == "cpu" and auto.info.fallback == "CUDA device unavailable"
        np.testing.assert_array_equal(auto.next().render(view), expected)
        assert auto.downloads == 0
    with pytest.raises(RuntimeError, match="NVDEC device"):
        s.open(path, backend="nvdec", **options)
    with pytest.raises(ValueError, match="CUDA projection was disabled"):
        s.open(path, backend="cuda", **options)
