# Third-party notices

Sisu360's own code is distributed under the [MIT license](LICENSE).

## reframe360

Port source: [rippe77/reframe360, local-render-speed, 969555648c4b95d203faa097dd96c83dc4bc9333](https://github.com/rippe77/reframe360/tree/969555648c4b95d203faa097dd96c83dc4bc9333/src).
This fork includes [joshp123/reframe360, 2c32239a7b32960861e955cbecaba8f92b3b77f4](https://github.com/joshp123/reframe360/tree/2c32239a7b32960861e955cbecaba8f92b3b77f4).

The optical mapping, overlap grid and blend in `src/metadata.cpp`, `src/render.cpp`,
`src/seam_samples.cuh`, `src/reference_sampling.cuh`, `src/project.cuh`,
`src/grid.cuh`, `src/reference_orientation.cpp` and `src/reference_view.cuh`
draw on `lens.blood`,
`seam.blood`, `stitch.blood`, `max_eac.blood` and `view.blood`.
The shot-wide lens size selection in `src/render.cpp` follows `clip.blood`
and `view.blood`. The area filter in `src/reduction.cuh` was implemented
independently against measured FFmpeg output.
The I-Log transfer curve, display mapping and trilinear interpolation in
`src/reference_grade.cpp` and `src/reference_grade.cuh` follow
`grade.blood`. The placement of the grade in `src/grid.cuh` and
`src/render.cpp` follows `graded_light` in `stitch.blood`.
The virtual shutter accumulation in `src/grid.cuh` and `src/render.cpp`
follows `Light.develop` and `graded_light` in `stitch.blood`.
The camera and time curves and exposure planning in `src/reference_curve.cpp`
and `src/reference_plan.cpp` follow `camera_path.blood`, `shot_model.blood`,
`shot.blood`, `shot_tools.blood` and `clip.blood`.
The 2× still reduction in `src/render.cpp` follows `averaged_by_twos`
in `shot.blood`.
The matching algorithm in `src/seam.cpp`
and `src/seam.hpp` is translated from `seam.blood` with the temporal update
from `shot.blood`. The experimental motion solver in
`src/reference_orientation.cpp` and `src/reference_orientation.hpp` draws on
`orientation.blood`, `max_orientation.blood`, `geometry.blood` and `clip.blood`.
`tests/reference_orientation.cpp` adapts cases from `orientation_tests.blood`
and `max_tests.blood`. The test-only patch in `tests/reference`
includes context from `seam.blood` and `shot.blood`. The following notice
applies to reframe360 and to portions translated or adapted from it.

```text
MIT License

Copyright (c) 2026 joshp123

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Blood math

The reference camera calculations in `src/reference_trig.cuh` adapt the
bounded double-precision sine, cosine, tangent and arctangent
from the Blood 0.0.24 standard library (`std/math/trig.blood` and
`std/math/atan.blood`, revision `7352f74b360e84a7307298e9c6a71286a68d8a65`).
The arctangent and tangent use [FDLIBM](https://www.netlib.org/fdlibm/) polynomials.

```text
MIT License

Copyright (c) 2026 Anomaly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

```text
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

Developed at SunPro, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this software
is freely granted, provided that this notice is preserved.
```
