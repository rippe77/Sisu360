"""Share decoded pictures across independent views and contiguous offline requests.

Inputs are absolute presentation timestamps in the opened source's time base.
Keep one owner per source. A random seek must not interrupt an active iterator.
"""
from collections.abc import Mapping


def _tick(value):
    # Reserve INT64_MIN for FFmpeg's unknown timestamp sentinel. Never round a float.
    if type(value) is not int or not -(2**63) < value < 2**63:
        raise ValueError("expected an absolute integer PTS")
    return value


def _angles(pose):
    if not isinstance(pose, Mapping):
        raise ValueError("expected a camera pose")
    # A key may also carry timing and easing. Only spatial fields belong to View.
    return {name: pose[name] for name in ("yaw", "pitch", "roll", "fov") if name in pose}


def from_y_up(pose):
    """Convert a stitched Y-up pose with rightward yaw and upward pitch.

    The roll sign reverses in Sisu360's Y-down image coordinates. Apply this
    explicitly to a Y-up convention, never to an already native camera key.
    """
    angles = _angles(pose)
    if "roll" in angles:
        angles["roll"] = -angles["roll"]
    return angles


def views_at(source, camera_module, pts, angles, size, projection="stereographic", hold="camera"):
    """Seek once for a set of BGR views. The native seek resolves times between frames."""
    width, height = size
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("expected positive integer dimensions")
    views = [camera_module.View(width=width, height=height, projection=projection,
                                stabilization=hold, **_angles(pose)) for pose in angles]
    if not views:
        raise ValueError("expected at least one view")
    frame = source.seek_pts(_tick(pts))
    if frame is None:
        raise ValueError("outside recording")
    return frame.render_views(views)


def frames_at(source, positions):
    """Yield exact frames for one segment. Start a new iterator at each cut.

    Pass actual frame PTS selected by the application, including repeats for
    deliberate holds. A sparse forward sequence decodes intervening pictures.
    No duration, gap or final hold is inferred from a nominal frame rate.
    """
    frame = None
    for target in positions:
        pts = _tick(target)
        if frame is None or pts < frame.pts:
            frame = source.seek_pts(pts)
        else:
            while frame.pts < pts:
                previous = frame.pts
                frame = source.next()
                if frame is None:
                    break
                if frame.pts <= previous:
                    raise ValueError("non-increasing frame PTS")
        if frame is None or frame.pts != pts:
            raise ValueError("missing frame at requested PTS")
        yield frame
