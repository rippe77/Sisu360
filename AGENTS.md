# Sisu360 engineering

Start with [the active worklist](docs/superpowers/plans/current.md) and confirm the next task against the checkout. Use the relevant sections of [the execution plan](docs/superpowers/plans/2026-12-31-sisu360.md), [design](docs/superpowers/specs/2026-12-31-sisu360.md) and [measured baseline](docs/feasibility.md) for implementation details. Run the synthetic test before and after each change. Keep the CPU installation functional without Python, CUDA, reframe360 or SisuCutAI. Keep the Python package independently installable. Test through the installed package and a separate CMake consumer.

Use English in the repository. Use Finnish with the owner. Never commit private recordings, paths, samples, settings, derived images, credentials, build products or reports containing private metadata. Use environment variables for local fixtures. Treat camera folders as read-only. Work on one local media job at a time. Use reduced images for visual checks. Use only confirmed lens profiles. A successful render does not establish support. Preserve the reference renderer and the consumer's projects. Follow the consumer repository's instructions before touching it. Keep changes and history separate. Do not publish releases or enable a new default without approval.

Record improvement ideas as they arise in [improvement candidates](docs/improvement-candidates.md). Include the observation, evidence, possible impact and a concrete test. Keep shared reference limitations separate from port defects. Reproduce the pinned reference first and preserve it as a control for later experiments.

## Build and verification

Follow the [Windows and Linux commands](README.md#build-and-install) with separate Ninja builds per compiler. Use C++20 throughout. Verify MSVC and GCC as primary toolchains and Clang and clang-cl for CPU portability. Check the installed C++ consumer with and without OpenCV and test the wheel in a separate environment. Record any untested platform, driver or hardware combination. Target current stable SDKs only. Use FFmpeg 9.1 and OpenCV 5.1 on both platforms. Keep OpenCV optional in the core and use `opencv-python-headless>=5.1,<6` for the regular NumPy/OpenCV checks. Build optional CUDA OpenCV in separate prefixes and Python environments as described in [Task 4a](docs/superpowers/plans/2026-12-31-sisu360.md#task-4a--in-process-python-capture-and-cuda-opencv). Use the pinned setup scripts in `scripts/` for local checks and CI. Upgrade pins and verify both platforms together when the baseline changes. Keep historical evidence and skip legacy dependency matrices. Keep CI manual via `workflow_dispatch` and synthetic only.

Include libavfilter in the FFmpeg SDK for the reference color conversion. Record full-image transfers separately for untagged X4 footage and the tagged BT.709 device path.

Run the fast synthetic checks on Windows during local iterations. Batch Linux builds and installed-package checks at meaningful milestones. Check both platforms promptly for changes to build rules, toolchains, dependencies or platform-specific code. Prefer the manual CI matrix for synthetic coverage when the development machine is busy.

Monitor concurrent activity during performance tests. Use `--host-load` on both sides of comparisons where available. Record aggregate utilization only, include any known concurrent work, and repeat noisy comparisons under comparable load before making optimization decisions. Leave other processes and system scheduling policies alone.

## Sisu360 integration in SisuCutAI

Keep SisuCutAI `main` usable with reframe360 and without Sisu360 installed. Before making an integration change that requires Sisu360 or could break existing workflows, create `sisu360-integration` from SisuCutAI `main` or resume that branch. Prefer a separate Git worktree so the everyday checkout stays on `main`. Commit and push that work only to the integration branch in the SisuCutAI repository.

Keep the changes there until the intended workflow works end to end and passes its quality and performance checks. Before merging, test SisuCutAI with and without Sisu360, including existing projects, reframe360 rendering and rollback. Changing the default renderer requires separate owner approval.

## Git workflow

Use the owner's GitHub noreply address for both author and committer when creating commits for this project. Check both identities before committing. Keep any Git identity settings local to this repository.

Commit and push whenever a meaningful unit of work is complete, including a verified intermediate step within a larger task. Commit more often when useful. Run the relevant checks, review the staged diff and include only changes that belong to that unit. Push to the current branch's configured upstream and verify that the push succeeded. If the push is blocked, keep the local commit and report the blocker.
