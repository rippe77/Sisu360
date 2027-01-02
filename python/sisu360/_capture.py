"""Stateful virtual camera backed by the native source and frame API."""

from . import _sisu360
from ._sisu360 import View, open as open_source


_VIEW_FIELDS = (
    "width", "height", "yaw", "pitch", "roll", "fov", "projection",
    "stabilization", "bits", "interpolation",
)


def _cuda_opencv(backend):
    if not hasattr(_sisu360, "_device_row_size") or backend != "cuda":
        raise RuntimeError("GPU output requires a CUDA-enabled Sisu360 backend")
    try:
        import cv2 as cv
    except ImportError as error:
        raise RuntimeError("GPU output requires CUDA-enabled OpenCV") from error
    cuda = getattr(cv, "cuda", None)
    if cuda is None or cuda.getCudaEnabledDeviceCount() < 1:
        raise RuntimeError("GPU output requires CUDA-enabled OpenCV and an available GPU")
    return cv


def _cuda_target(view, cv, target, stream):
    row_size = _sisu360._device_row_size(view)
    pixel_type = cv.CV_8UC3 if view.bits == 8 else cv.CV_16UC3
    if not isinstance(target, cv.cuda.GpuMat):
        raise TypeError("expected a cv2.cuda.GpuMat")
    if target.size() != (view.width, view.height) or target.type() != pixel_type:
        raise ValueError("expected a GpuMat with matching size and BGR depth")
    pitch = target.step
    return (target.cudaPtr(), pitch, pitch * (view.height - 1) + row_size,
            cv.cuda.getDevice(), 0 if stream is None else stream.cudaPtr())


def render_shot_cuda(shot, index, out=None, *, stream=None):
    """Draw one shot exposure into a new or caller-owned CUDA OpenCV GpuMat."""
    cv = _cuda_opencv(shot.info.backend)
    view = shot.samples(index)[0].view
    if out is None:
        pixel_type = cv.CV_8UC3 if view.bits == 8 else cv.CV_16UC3
        out = cv.cuda.GpuMat(view.height, view.width, pixel_type)
    shot._render_device_into(index, *_cuda_target(view, cv, out, stream))
    return out


class VideoCapture:
    """Keep one decoded instant available for multiple virtual views.

    Pass source options such as motion=True at open when a stabilized view
    is needed. Serialize calls on each capture. Clean EOF returns False
    from grab and (False, None) from read. Decoder errors propagate.
    """

    def __init__(self, path, *, backend="cpu", view=None, **source_options):
        self._view = View() if view is None else view
        self._frame = None
        self._source = open_source(path, backend=backend, **source_options)

    def _reader(self):
        if self._source is None:
            raise ValueError("capture is closed")
        return self._source

    def _view_for(self, changes):
        if not changes:
            return self._view
        settings = {name: getattr(self._view, name) for name in _VIEW_FIELDS}
        settings.update(changes)
        return View(**settings)

    @property
    def info(self):
        return self._reader().info

    @property
    def decoded(self):
        return self._reader().decoded

    @property
    def pts(self):
        return None if self._frame is None else self._frame.pts

    @property
    def time_base(self):
        return None if self._frame is None else self._frame.time_base

    def set_view(self, **changes):
        """Update the default View without advancing the source."""
        self._view = self._view_for(changes)

    def set_resolution(self, width, height):
        self.set_view(width=width, height=height)

    def set_projection(self, projection):
        self.set_view(projection=projection)

    def set_stabilization(self, stabilization):
        self.set_view(stabilization=stabilization)

    def grab(self):
        self._frame = None
        self._frame = self._reader().next()
        return self._frame is not None

    def seek_pts(self, pts):
        """Hold the picture covering pts. Inspect self.pts for an exact match."""
        reader = self._reader()
        try:
            frame = reader.seek_pts(pts)
        except Exception:
            self._frame = None
            raise
        self._frame = frame
        return frame is not None

    def retrieve(self, *, fine=False, **view):
        if self._frame is None:
            return False, None
        prepared = self._view_for(view)
        if fine:
            return True, self._frame.render_still([prepared])
        return True, self._frame.render(prepared)

    def retrieve_into(self, out, *, stream=None, fine=False, **view):
        """Write into a NumPy or CUDA OpenCV buffer. Use fine=True for reference stills."""
        if self._frame is None:
            return False
        from numpy import ndarray

        prepared = self._view_for(view)
        if isinstance(out, ndarray):
            if stream is not None:
                raise ValueError("a CUDA stream needs a GPU target")
            if fine:
                self._frame.render_still_into([prepared], out)
            else:
                self._frame.render_into(prepared, out)
        else:
            cv = _cuda_opencv(self.info.backend)
            self._render_cuda(prepared, cv, out, stream, fine)
        return True

    def _render_cuda(self, view, cv, target, stream, fine):
        self._frame._render_device_into(view, *_cuda_target(view, cv, target, stream), fine)

    def render_views(self, views, *, fine=False):
        """Render one picture repeatedly. Select fine=True for reference stills."""
        if self._frame is None:
            raise ValueError("grab or seek before rendering views")
        resolved = [
            view if isinstance(view, View) else self._view_for(view) for view in views
        ]
        if fine:
            return [self._frame.render_still([view]) for view in resolved]
        return self._frame.render_views(resolved)

    def read(self, *, fine=False):
        self.grab()
        return self.retrieve(fine=fine)

    def read_into(self, out, *, stream=None, fine=False):
        self.grab()
        return self.retrieve_into(out, stream=stream, fine=fine)

    def read_cuda(self, *, stream=None, fine=False):
        """Advance and return an owning GPU image using CUDA-enabled OpenCV."""
        cv = _cuda_opencv(self.info.backend)
        if not self.grab():
            return False, None
        view = self._view
        _sisu360._device_row_size(view)
        pixel_type = cv.CV_8UC3 if view.bits == 8 else cv.CV_16UC3
        out = cv.cuda.GpuMat(view.height, view.width, pixel_type)
        self._render_cuda(view, cv, out, stream, fine)
        return True, out

    def release(self):
        self._frame = None
        source, self._source = self._source, None
        if source is not None:
            source.close()

    def __enter__(self):
        self._reader()
        return self

    def __exit__(self, *_):
        self.release()
