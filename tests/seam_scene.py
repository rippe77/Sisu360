"""Two synthetic MEI sensors and a midpoint camera for seam comparisons.

See the chart definition in docs/validation.md. The right seam uses seam=+1.
For the left seam use seam=-1 and yaw=-90 degrees. Direction reverses time in
the local view, independently of seam. All images are full-range uint8 gray.
"""

from pathlib import Path

import numpy as np


WIDTH, HEIGHT, FOV, FPS = 640, 360, 50, 30
SIZE = 1536
FOCAL = WIDTH / (2 * np.tan(np.radians(FOV / 2)))
DEPTH = {"zero": np.inf, "far": 4, "plane": 1.2, "near": .42, "gain": 4, "tilt": 1.2}
CASES = {**dict.fromkeys(DEPTH, 10), "layers": 10, "wide": 21, "pole": 21, "cut": 16}
STRIP = 460


def _time(case, frame, direction):
    if case not in CASES or direction not in (-1, 1):
        raise ValueError("Invalid scene or direction")
    if not isinstance(frame, (int, np.integer)) or not 0 <= frame < CASES[case]:
        raise ValueError("Frame outside scene")
    return int(frame) if direction == 1 else CASES[case] - 1 - int(frame)


def _texture(u, v, foreground=False):
    edge = (u + 14*np.sin(.045*v) + 126*foreground) % 65
    return (112 + 26*foreground + 30*np.sin(.097*u + .013*v) + 22*np.cos(.143*v - .044*u)
            + 17*np.sin(.263*u + .084*v) + 9*np.cos(.63*u - .32*v)
            + 39*np.clip(3 - np.abs(edge - 28), 0, 1))


def _scene(case, frame, u, v, sign=0, seam=1):
    if case == "cut":
        # Stationary for five frames with a small exposure ramp on both
        # lenses. Literal duplicate frames fail the fork's export checks.
        if frame < 10:
            image = _scene("wide", max(4, frame), u, v, sign, seam)
            return np.maximum(0, image.astype(np.int16) - 2*max(0, 4-frame)).astype(np.uint8)
        # Cut from a moving foreground to a distant scene with unequal gains.
        return _scene("gain", frame - 10, u + 130, v - 80, sign, seam)
    # The physical front/back baseline projects in opposite directions at the
    # two seams. Brightness and vertical offsets stay attached to their lenses.
    disparity = sign * seam * .0165 * FOCAL
    if case not in ("pole", "wide"):
        u = u - 2.25*(frame - 4.5)
    if case in DEPTH:
        if case == "tilt":
            v = v + 1.6*sign
        value = _texture(u - disparity/DEPTH[case], v)
        if case == "gain":
            value += 9*sign
    else:
        background = _texture(u - disparity/8, v)
        p = u - disparity/.70
        if case == "layers":
            mask = ((v + 198) // 53) % 2 == 0
            value = np.where(mask, _texture(p, v, True), background)
        else:
            p = p - 10.5*(frame - 10)
            if case == "pole":
                value = np.where(np.abs(p) < 5, 220, background)
            else:
                value = np.where(np.abs(p) < 54, _texture(p, v, True), background)
    return np.clip(value + .5, 0, 255).astype(np.uint8)


def ideal(case, frame, *, direction=1):
    """Sample the midpoint directly, without projecting or blending sensor images."""
    t = _time(case, frame, direction)
    u = np.arange(WIDTH) - 319.5
    # Preserve the exploratory chart's float32 scanlines and float64 horizontal phase.
    v = np.arange(HEIGHT, dtype=np.float32)[:, None] - 179.5
    return _scene(case, t, u, v)


def _strip(sign, seam):
    if seam not in (-1, 1):
        raise ValueError("Expected seam +1 or -1")
    return slice(SIZE - STRIP, SIZE) if sign == seam else slice(0, STRIP)


def lenses(case, frame, *, seam=1, direction=1):
    """Trace the two sensors independently. Return front first in both views."""
    t = _time(case, frame, direction)
    pair = []
    for sign in (1, -1):
        cols = _strip(sign, seam)
        image = np.full((SIZE, SIZE), 105, np.uint8)
        # Match the original float32 sensor grid. Promote explicitly at the
        # projective scale for consistent type promotion on NumPy 1.x and 2.x.
        x = (np.arange(cols.start, cols.stop, dtype=np.float32) - 768) / 648
        # Bound temporary arrays even when generating an entire sequence.
        for first in range(0, SIZE, 128):
            rows = slice(first, first + 128)
            y = (np.arange(rows.start, rows.stop, dtype=np.float32)[:, None] - 768) / 648
            u = FOCAL * (x*x + y*y - 1).astype(float) / (2*x)
            v = FOCAL * y.astype(float) / (seam*sign*x)
            image[rows, cols] = _scene(case, t, u, v, sign, seam)
        pair.append(image)
    return tuple(pair)


def check_order(front, rear, *, seam=1):
    """Check uncompressed input before any codec or renderer can alter it."""
    for sign, image in ((1, front), (-1, rear)):
        if image.shape != (SIZE, SIZE) or image.dtype != np.uint8:
            raise ValueError("Expected a grayscale lens")
        cols = _strip(sign, seam)
        if (np.any(image[:, :cols.start] != 105) or np.any(image[:, cols.stop:] != 105)
                or np.all(image[:, cols] == 105)):
            raise ValueError("Unexpected lens order or active strip")


def calibration(*, packed=False):
    """Return overrides for append_camera with a full-width factory crop."""
    lens = [1, 648, 648, 768, 768, 0, 0, 90] + [0]*16 + [2*SIZE, SIZE, 0]
    rear = lens.copy()
    rear[3] += SIZE
    # Dual tracks are front first. A packed frame always has front on the left
    # and uses the same profile tag as the other synthetic packed fixtures.
    return {22: "Standard", 54: None, 80: 1 if packed else 2,
            111: "_".join(map(str, [2] + lens + rear + [0]))}


def write_y4m(path, case, *, seam=1, direction=1, frames=None):
    """Write a packed CPU fixture. A contiguous subclip has a fresh PTS origin."""
    from fixtures_camera import append_camera

    if case not in CASES:
        raise ValueError("Unknown scene")
    indices = list(range(CASES[case]) if frames is None else frames)
    if not indices or any(b != a + 1 for a, b in zip(indices, indices[1:])):
        raise ValueError("Expected a contiguous sequence")
    _time(case, indices[0], direction)
    _time(case, indices[-1], direction)
    _strip(1, seam)
    path = Path(path)
    chroma = bytes([128]) * SIZE**2
    with path.open("xb") as file:
        header = f"YUV4MPEG2 W{2*SIZE} H{SIZE} F{FPS}:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n"
        file.write(header.encode("ascii"))
        for index in indices:
            pair = lenses(case, index, seam=seam, direction=direction)
            file.write(b"FRAME\n")
            file.write(np.hstack(pair).tobytes())
            file.write(chroma)
    return append_camera(path, calibration(packed=True), side=SIZE)


def _gray(image):
    if image.shape != (HEIGHT, WIDTH) or image.dtype != np.uint8:
        raise ValueError("Expected a 640 x 360 uint8 grayscale view")
    return image


def band_ssim(reference, actual):
    """Mean local SSIM on [5:355, 296:344] of one aligned pair of gray frames."""
    x = _gray(reference)[:, 291:349].astype(float)
    y = _gray(actual)[:, 291:349].astype(float)
    kernel = np.exp(-.5 * (np.arange(-5, 6)/1.5)**2)
    kernel /= kernel.sum()

    def mean(a):
        window = np.lib.stride_tricks.sliding_window_view
        horizontal = window(a, 11, axis=1) @ kernel
        return window(horizontal, 11, axis=0) @ kernel

    a, b = mean(x), mean(y)
    c1, c2 = (.01*255)**2, (.03*255)**2
    luminance = (2*a*b + c1) / (a*a + b*b + c1)
    var_x, var_y = mean(x*x) - a*a, mean(y*y) - b*b
    structure = (2*(mean(x*y) - a*b) + c2) / (var_x + var_y + c2)
    return float((luminance*structure).mean())


def pole_metrics(image, frame, *, direction=1):
    """Measure bright runs in an 84-column window following the expected pole."""
    t = _time("pole", frame, direction)
    expected = 319.5 + 10.5*(t - 10)
    start = int(expected + .5) - 42
    profile = _gray(image)[5:355, start:start+84].mean(axis=0)
    bright = profile > 170
    edges = np.flatnonzero(np.diff(np.r_[False, bright, False]))
    runs = len(edges)//2
    center = float(start + (edges[0] + edges[1] - 1)/2) if runs == 1 else None
    return dict(runs=runs, peak=float(profile.max()), center=center, width=int(bright.sum()),
                position_error=abs(center - expected) if runs == 1 else None,
                dropped=runs == 0, double_edge=runs > 1)
