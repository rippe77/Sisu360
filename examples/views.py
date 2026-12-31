"""Read the same instant twice without writing an intermediate file."""
import argparse

import cv2
import numpy as np
import sisu360


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original")
    parser.add_argument("--proxy", default="")
    parser.add_argument("--lens", default="auto")
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()
    with sisu360.open(args.original, proxy=args.proxy, lens=args.lens, backend=args.backend) as source:
        frame = source.next()
        if frame is None:
            raise RuntimeError("empty recording")
        count = source.decoded
        views = [sisu360.View(640, 360, yaw=yaw) for yaw in (0, 90)]
        front, side = frame.render_views(views)
        assert count == source.decoded == source.info.tracks
        print(source.info.model, source.info.backend, frame.pts, frame.time_base, count)
    gray = cv2.cvtColor(front, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(side, frame.render(views[1]))
    print(gray.shape, float(gray.mean()), float(cv2.absdiff(front, side).mean()))


if __name__ == "__main__":
    main()
