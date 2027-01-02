"""Native view rendering. FFmpeg shared libraries must be installed separately."""
import os

if os.name == "nt" and os.environ.get("FFMPEG_ROOT"):
    _ffmpeg = os.add_dll_directory(os.path.join(os.environ["FFMPEG_ROOT"], "bin"))

from ._sisu360 import (Frame, Info, Source, View, __version__, inspect, open,
                       pixel_revision, reframe_divisor, Shot, ShotKey, ShotSample,
                       ShotSpec, open_shot)
from ._capture import VideoCapture, render_shot_cuda
