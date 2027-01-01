"""Offline relative rotation diagnostic for short, world-stabilized shots.

Set SISU360_ORIGINAL and optionally SISU360_PROXY, then run e.g.
  python examples/imu_drift.py --lens bare --frames 41 --stride 6
Compare solvers with --orientation native and --orientation reframe.
Hold --seam and --interpolation fixed between runs on the same input.

Use a static scene with distant detail around the camera. Four simultaneous
90 degree pinhole views are matched from pixels alone. Positive yaw means the
virtual camera turned right. Net yaw is wrapped to +/-180 degrees. Horizon
error is tilt relative to the first frame. Step angles use the preceding frame.
There is no absolute gravity or heading reference. Moving objects, translation,
rolling shutter, seams and tracking bias can mimic drift even with good coverage.
The thresholds reject inconsistent fits. They cannot establish accuracy.
Images and feature coordinates stay in memory. Only metrics go to stdout.
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 480, 320
YAWS = (0, 90, 180, -90)
F = WIDTH / 2
INLIER_DEG = .2


def rays(points, yaw):
    """Convert pixel centers to rays in the common right, down, forward basis."""
    x, y = ((points - [(WIDTH - 1) / 2, (HEIGHT - 1) / 2]) / F).T
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    v = np.column_stack((c * x + s, y, c - s * x))
    return v / np.linalg.norm(v, axis=1)[:, None]


def matches(previous, current, yaw):
    p = cv2.goodFeaturesToTrack(previous, maxCorners=240, qualityLevel=.015,
                                minDistance=8, blockSize=5)
    if p is None:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, int)
    opts = dict(winSize=(17, 17), maxLevel=3)
    q, ok, error = cv2.calcOpticalFlowPyrLK(previous, current, p, None, **opts)
    valid = (ok[:, 0] > 0) & (error[:, 0] < 18)
    for xy in (p[:, 0], q[:, 0]):
        valid &= ((xy >= 10) & (xy < [WIDTH - 10, HEIGHT - 10])).all(axis=1)
    if not valid.any():
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, int)
    p, q = p[valid, 0], q[valid, 0]
    back, found, _ = cv2.calcOpticalFlowPyrLK(current, previous, q[:, None], None, **opts)
    good = (found[:, 0] > 0) & (np.linalg.norm(p - back[:, 0], axis=1) < .7)
    p, q = p[good], q[good]
    # Limit the votes of a single textured patch.
    cells = (p[:, 0] * 4 // WIDTH + 4 * (p[:, 1] * 3 // HEIGHT)).astype(int)
    use = np.concatenate([np.flatnonzero(cells == k)[:8] for k in range(12)])
    return rays(p[use], yaw), rays(q[use], yaw), cells[use]


def rotation(a, b):
    """Least-squares proper rotation mapping current rays b to previous rays a."""
    u, _, vt = np.linalg.svd(a.swapaxes(-1, -2) @ b)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def angle(cosine):
    return math.degrees(math.acos(float(np.clip(cosine, -1, 1))))


def difference(a, b):
    return angle((np.trace(a.T @ b) - 1) / 2)


def orientation(r):
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    # The projected lens has no useful heading near a vertical pole.
    return dict(yaw_deg=None if abs(r[1, 2]) > .99 else yaw, horizon_deg=angle(r[1, 1]))


def estimate(previous, current):
    groups = [matches(a, b, yaw) for a, b, yaw in zip(previous, current, YAWS)]
    counts = np.array([len(g[0]) for g in groups])
    a, b, cells = (np.concatenate(part) for part in zip(*groups))
    view = np.repeat(np.arange(4), counts)
    stats = dict(tracks=counts.tolist(), views=0)

    def rejected(reason):
        return None, dict(stats, reason=reason)

    if (counts >= 8).sum() < 3:
        return rejected("insufficient tracks")

    # Deterministic three-ray RANSAC. Prefer agreement across views to raw counts.
    indices = np.random.default_rng(42).integers(len(a), size=(96, 3))
    candidates = rotation(a[indices], b[indices])
    limit = 2 * math.sin(math.radians(INLIER_DEG) / 2)
    errors = np.linalg.norm(b @ candidates.swapaxes(1, 2) - a, axis=2)
    votes = errors < limit
    by_view = np.stack([votes[:, view == i].sum(axis=1) for i in range(4)], axis=1)
    supported = by_view >= np.maximum(8, counts * .6)
    best = np.argmax(supported.sum(axis=1) * (len(a) + 1) + votes.sum(axis=1))
    r = candidates[best]
    for _ in range(3):
        errors = np.linalg.norm(b @ r.T - a, axis=1)
        good = errors < limit
        inliers = np.bincount(view[good], minlength=4)
        spread = np.array([len(np.unique(cells[good & (view == i)])) for i in range(4)])
        accepted = (inliers >= np.maximum(8, counts * .6)) & (spread >= 5)
        stats.update(inliers=inliers.tolist(), cells=spread.tolist(), views=int(accepted.sum()))
        if stats["views"] < 3:
            return rejected("inconsistent or clustered tracks")
        use = good & accepted[view]
        r = rotation(a[use], b[use])

    # Parallax often looks like one rotation within a view, but a different
    # one when an opposing view is left out.
    disagreement = 0.
    for i in np.flatnonzero(accepted):
        subset = use & (view != i)
        disagreement = max(disagreement, difference(r, rotation(a[subset], b[subset])))
    residual = np.linalg.norm(b[use] @ r.T - a[use], axis=1)
    stats.update(leave_one_out_deg=disagreement,
                 residual_p95_deg=math.degrees(2 * math.asin(np.percentile(residual, 95) / 2)))
    if disagreement > .05:
        return rejected("view disagreement")
    if difference(r, np.eye(3)) > 5:
        return rejected("large step")
    return r, dict(stats, **orientation(r))


def measure(frames):
    """Consume (seconds, four fixed grayscale views) pairs in temporal order."""
    previous = None
    net = np.eye(3)
    pairs = []
    for t, images in frames:
        if not math.isfinite(t) or len(images) != 4 or any(
                im.shape != (HEIGHT, WIDTH) or im.dtype != np.uint8 for im in images):
            raise ValueError("invalid timestamp or views")
        if previous is None:
            start, first = t, images
        else:
            if t <= last:
                raise ValueError("sample time must increase")
            step, stats = estimate(previous, images)
            pairs.append(dict(stats, elapsed_s=t - start))
            if net is not None:
                net = None if step is None else net @ step
        last, previous = t, images
    if not pairs:
        raise ValueError("at least two samples required")

    # Missing intervals are never silently counted as zero movement.
    valid = [p for p in pairs if "reason" not in p]
    result = dict(coverage=len(valid) / len(pairs), accepted=len(valid), pairs=pairs,
                  duration_s=last - start, net=None, closure_deg=None, step_p95=None)
    if valid:
        result["step_p95"] = {key: float(np.percentile([abs(p[key]) for p in valid], 95))
                              for key in ("yaw_deg", "horizon_deg")}
    if net is not None:
        result["net"] = orientation(net)
        if len(pairs) > 1:
            direct, check = estimate(first, previous)
            if direct is not None:
                result["closure_deg"] = difference(net, direct)
                if result["closure_deg"] > INLIER_DEG:
                    result["net"] = None
                    result["warning"] = "endpoint and accumulated rotations disagree"
            else:
                result["warning"] = f"no endpoint check ({check['reason']})"
    return result


def samples(source, args):
    import sisu360 as s
    views = [s.View(WIDTH, HEIGHT, yaw=yaw, fov=90, stabilization="world",
                    interpolation=args.interpolation) for yaw in YAWS]
    info = source.info
    origin = info.start_pts if args.start_pts is None else args.start_pts
    ticks = info.motion_step_pts
    if not info.imu or ticks < 1 or info.num < 1 or info.den < 1:
        raise ValueError("requires a validated motion track and integral cadence")
    for n in range(1 + (args.frames - 1) * args.stride):
        frame = source.seek_pts(origin) if n == 0 else source.next()
        if frame is None or frame.pts != origin + n * ticks:
            raise ValueError("missing frame or unexpected PTS")
        if n % args.stride == 0:
            images = frame.render_views(views)
            yield ((frame.pts - origin) * info.num / info.den,
                   [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images])


def local_file(key):
    value = os.environ[key]
    if value.startswith(("//", "\\\\")) or "://" in value or not Path(value).is_file():
        raise ValueError("local file required")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", choices=("bare",))
    parser.add_argument("--backend", choices=("cpu", "nvdec", "cuda"), default="cpu")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--orientation", choices=("native", "reframe"), default="native")
    parser.add_argument("--seam", choices=("fixed", "reframe"), default="fixed")
    parser.add_argument("--interpolation", choices=("bilinear", "cubic", "bilinear_2x2", "reframe"),
                        default="bilinear")
    parser.add_argument("--frames", type=int, default=21, help="number of sampled frames")
    parser.add_argument("--stride", type=int, default=3, help="native frames per sample interval")
    parser.add_argument("--start-pts", type=int)
    args = parser.parse_args()
    if not (2 <= args.frames <= 2000 and 1 <= args.stride <= 60):
        parser.error("expected 2..2000 samples and 1..60 frames per interval")
    try:
        import sisu360 as s
        cv2.setNumThreads(1)
        with s.open(local_file("SISU360_ORIGINAL"), backend=args.backend, motion=True,
                    lens=args.lens or "auto", orientation=args.orientation, seam=args.seam,
                    proxy=local_file("SISU360_PROXY") if args.proxy else "") as source:
            if source.info.layout == "insta" and not args.lens:
                parser.error("explicit verified lens required")
            result = measure(samples(source, args))
            result.update(backend=source.info.backend, proxy=source.info.proxy, stride=args.stride,
                          orientation=source.info.orientation, seam=source.info.seam,
                          interpolation=args.interpolation, pixel_revision=s.pixel_revision)
        print(json.dumps(result, allow_nan=False))
    except (KeyError, OSError, ImportError, RuntimeError, ValueError, cv2.error, np.linalg.LinAlgError):
        parser.exit(2, "Motion diagnostic failed. Check local files, timing and requested range.\n")


if __name__ == "__main__":
    main()
