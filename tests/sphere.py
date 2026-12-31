"""Offline contract. The only test media is an uncompressed synthetic Y4M."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import sisu360 as s


def sphere(path):
    # Longitude sectors centered at front/right/back/left and distinct pole bands.
    y = np.take(np.array([45, 90, 135, 180], np.uint8),
                ((np.arange(360) + 225) // 90) % 4)
    image = np.tile(y, (180, 1))
    image[:15] = 220
    image[-15:] = 25
    with path.open("wb") as file:
        file.write(b"YUV4MPEG2 W360 H180 F25:1 Ip A1:1 C420jpeg\n")
        for index in range(5):
            file.write(b"FRAME\n")
            file.write((image + index).tobytes())
            file.write(bytes([128]) * (360 * 180 // 2))


def reject(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid input accepted")


def test(path):
    reject(lambda: s.open(path))
    with s.open(path, layout="equirect") as source:
        frame = source.next()
        assert frame.pts == 0 and frame.time_base == (1, 25)
        views = [s.View(101, 57, yaw=a) for a in (0, 90, 180, -90, -180, 360)]
        imgs = frame.render_views(views)
        assert source.decoded == 1
        np.testing.assert_array_equal(imgs[2], imgs[4])
        np.testing.assert_array_equal(imgs[0], imgs[5])
        for im, y in zip(imgs, [45, 90, 135, 180]):
            assert abs(float(im[28, 50, 0]) - (y-16)*255/219) < 1
        for proj in ("rectilinear", "stereographic", "panini", "fisheye"):
            for pitch, y in ((90, 220), (-90, 25)):
                out = frame.render(s.View(11, 11, pitch=pitch, projection=proj, bits=16))
                assert out.dtype == np.uint16
                assert abs(float(out[5, 5, 0]) - (y-16)*65535/219) < 1
        reject(lambda: frame.render(s.View(fov=180)))
        reject(lambda: frame.render(s.View(stabilization="world")))
        reject(lambda: source.seek(-1))
        assert source.seek(.079).pts == 1
        assert source.next().pts == 2
        assert source.seek(.16).pts == 4
        assert source.next() is None and source.next() is None
        assert source.seek(0).pts == 0
    reject(source.next)
    np.testing.assert_array_equal(imgs[0], frame.render(views[0]))
    path.write_bytes(b"bad")
    reject(lambda: s.open(path, layout="equirect"))


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        path = Path(root) / "cardinals.y4m"
        sphere(path)
        test(path)
    print("synthetic sphere passed")
