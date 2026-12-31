"""Short local smoke benchmark. Decode times count returned track frames."""
import argparse
from time import perf_counter as clock
import numpy as np
import sisu360 as s


def ms(t):
    return (clock() - t) * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original")
    p.add_argument("--proxy", default="")
    p.add_argument("--lens", default="auto")
    p.add_argument("--backend", default="cpu")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--views", type=int, default=1)
    args = p.parse_args()
    views = [s.View(args.width, args.width * 9 // 16, yaw=90*i) for i in range(args.views)]
    start = clock()
    with s.open(args.original, proxy=args.proxy, lens=args.lens, backend=args.backend) as src:
        opened = ms(start)
        t = clock()
        frame = src.seek(0)
        first = ms(t)
        frame.render_views(views)
        print(src.info.model, src.info.backend, "proxy", src.info.proxy,
              "open_ms", round(opened, 2), "seek0_ms", round(first, 2))
        times = []
        for _ in range(args.frames):
            t = clock()
            frame = src.next()
            if frame is None:
                break
            decoded = ms(t)
            count = src.decoded
            frame.render_views(views)
            total = ms(t)
            assert src.decoded == count
            times.append([decoded, total-decoded, total])
        print("frames", len(times), "views", args.views, "width", args.width,
              "decoded", src.decoded, "fps", round(1000/np.mean(times, axis=0)[2], 2))
        print("p50/p95 ms for decode, render+deliver, total")
        print(np.round(np.percentile(times, [50, 95], axis=0), 2))


if __name__ == "__main__":
    main()
