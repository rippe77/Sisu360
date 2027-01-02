# Trying a development build and rolling back

Sisu360 0.1.0 is a development version. No release or renderer switch has been approved. The [validation notes](validation.md#offline-cpu-wheel-rehearsal) identify the exact replacement and rollback experiments. Treat a wheel as a specific binary. The same version can describe different commits, FFmpeg builds or CUDA configurations.

The active development SDKs are FFmpeg 9.1 and OpenCV 5.1. Reconfigure from fresh build directories when changing SDKs. Rebuild the extension, C++ library and consumers. Keep the matching shared libraries available to each environment. Rolling back a binary also requires restoring its original runtime dependencies.

The new `Info` fields `motion_frames` and `motion_step_pts` change the C++ structure layout. Recompile all callers even though the development version string is unchanged. Older Python wheels may lack both fields and the motion inspection argument.

Pixel revision 17 corrects [reference camera rounding](validation.md#x4-single-view-rgb48-rounding).
Invalidate cached Sisu360 images from earlier revisions. A change to a
single 16-bit channel can be invisible in an 8-bit preview. Retain the
pinned fork's independent reference checksums for identical requests.

Pixel revision 3 extends the experimental X4 gyro bias estimate to periodic acceleration in camera coordinates. Revision 2 introduced the world-relative model. Invalidate image caches keyed to prior revisions. A camera profile still needs independent validation.

## Before replacing a build

1. Preserve the baseline wheel, matching NumPy wheel, FFmpeg libraries, consumer revision, configuration and catalogue. Use separate temporary environments and projects for trials. Never migrate an existing project in place during qualification.
2. Follow the [build instructions](../README.md#build-and-install) from a clean checkout into a new prefix. Keep CPU and CUDA builds separate. Record the source commit, package hashes, Python ABI, compiler, host, linked FFmpeg configuration and optional driver, toolkit and device. Keep paths and settings private.
3. Rebuild downstream C++ programs against just the new prefix. Use `find_package(Sisu360 CONFIG REQUIRED)` and the exported target. Run `tests/check_install.py` against the installed build with the OpenCV development files available. Do not mix headers and binaries across commits.
4. Run the [offline wheel rehearsal](../README.md#rehearse-a-wheel-update-offline) with `tests/check_wheel.py`, the prior wheel and matching local NumPy. Check both installations and removal. Repeat the synthetic tests on the installed package, including the native GPU tests on a compatible device. Pass `--cuda-fixture` with the synthetic CTest clip to exercise a CUDA candidate during replacement and clean installation. The baseline and rollback checks use the CPU sphere and verify the installed files against the wheel.
5. Check the [recording evidence](support.md) for the exact profile. Compare inspection, source timestamps, projected views, cache invalidation, audio cuts and output verification on a disposable mixed edit. Retain the original media, lens choice and reference executable unchanged. Test with and without the wheel.

## Rollback

Close readers and exit the process that loaded the native extension. Restore the original environment or reinstall the saved wheel and matching runtime libraries in a fresh environment. Rebuild the external C++ consumer against the previous prefix. Repeat the synthetic sphere and installed consumer tests.

For SisuCutAI, retain the legacy renderer and restore the previous local configuration and catalogue. Check the offline doctor and acceptance suite without the experimental package. Verify the original asset IDs, lens questions, alignment, observations, cache keys and a disposable edit before reusing a project. A package rollback cannot restore overwritten project data.

## Promotion criteria

Assess each platform, model, mode, layout, profile, hold, backend and workload independently. Require verified decoding, timing, pose, seam, color, integration and rollback. Record `reference_quality` and `reference_speed` separately. Every applicable check must pass for the same configuration. Missing or ambiguous evidence blocks promotion. Keep the legacy default until the owner explicitly approves a change.

Include the [Sisu360 MIT license](../LICENSE) in both packages. Check `share/Sisu360` in a fresh CMake prefix and the wheel’s `.dist-info/licenses` directory. Before binary distribution review attribution, the actual FFmpeg configuration, bindings and optional NVIDIA components separately.
