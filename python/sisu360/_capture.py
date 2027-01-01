"""Stateful virtual camera backed by the native source and frame API."""

from ._sisu360 import View, open as open_source


_VIEW_FIELDS = (
    "width", "height", "yaw", "pitch", "roll", "fov", "projection",
    "stabilization", "bits", "interpolation",
)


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

    def retrieve(self, **view):
        if self._frame is None:
            return False, None
        return True, self._frame.render(self._view_for(view))

    def retrieve_into(self, out, **view):
        if self._frame is None:
            return False
        self._frame.render_into(self._view_for(view), out)
        return True

    def render_views(self, views):
        """Render Views or keyword dictionaries against the same picture."""
        if self._frame is None:
            raise ValueError("grab or seek before rendering views")
        return self._frame.render_views([
            view if isinstance(view, View) else self._view_for(view) for view in views
        ])

    def read(self):
        self.grab()
        return self.retrieve()

    def read_into(self, out):
        self.grab()
        return self.retrieve_into(out)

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
