"""Translate the pinned fork's synthetic test output into C++ initializers."""

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
import re
import sys


def literal(field: str) -> str:
    if not Decimal(field).is_finite():
        raise ValueError(f"nonfinite reference value: {field}")
    return field if any(marker in field for marker in ".eE") else field + ".0"


def pose(fields: list[str]) -> str:
    variant, hold, centre, row, *values = fields
    x0, x1, x2, y0, y1, y2, z0, z1, z2, heading = map(literal, values)
    return (
        f"    {{{variant}, {hold}, {literal(centre)}, {literal(row)},\n"
        f"     {{{{{x0}, {x1}, {x2}}}, {{{y0}, {y1}, {y2}}}, {{{z0}, {z1}, {z2}}}}},\n"
        f"     {heading}}},"
    )


def seam(fields: list[str]) -> str:
    frame, step, choice, displacement, *colour = fields
    return (
        f"    {{{frame}, {step}, {choice}, {literal(displacement)}, "
        f"{{{', '.join(map(literal, colour))}}}}},"
    )


def max_projection(fields: list[str]) -> str:
    x, y, z, track, offset, u, v = fields
    return (
        f"    {{{{{literal(x)}, {literal(y)}, {literal(z)}}}, {track}, {offset}, "
        f"{literal(u)}, {literal(v)}}},"
    )


def shot(fields: list[str]) -> str:
    start, step, turn, shutter, width, index, *sources = fields
    if not 1 <= len(sources) <= 64:
        raise ValueError(f"invalid shutter sample count: {len(sources)}")
    keys = ", ".join(map(literal, (start, step, turn, shutter)))
    return f"    {{{keys}, {width}, {index}, {{{', '.join(sources)}}}}},"


def lens_size(fields: list[str]) -> str:
    side, width, fov, size = fields
    return f"    {{{side}, {width}, {literal(fov)}, {size}}},"


def spots(fields: list[str]) -> str:
    step, checksum = fields
    return f"    {{{step}, {checksum}u}},"


def grid(fields: list[str]) -> str:
    yaw, row, checksum = fields
    return f"    {{{literal(yaw)}, {row}, {checksum}u}},"


def rays(fields: list[str]) -> str:
    width, height, projection, fov, checksum = fields
    return f"    {{{width}, {height}, {projection}, {literal(fov)}, {checksum}u}},"


def mount(fields: list[str]) -> str:
    x, y, z, side, checksum = fields
    return f"    {{{literal(x)}, {literal(y)}, {literal(z)}, {side}, {checksum}u}},"


def axis(fields: list[str]) -> str:
    yaw, fov, checksum = fields
    return f"    {{{literal(yaw)}, {literal(fov)}, {checksum}u}},"


def cube(fields: list[str]) -> str:
    yaw, pitch, fov, checksum = fields
    return f"    {{{literal(yaw)}, {literal(pitch)}, {literal(fov)}, {checksum}u}},"


def write_vectors(
    log: str, prefix: str, name: str, count: int, format_row: Callable[[list[str]], str]
) -> None:
    records = re.findall(rf"^{prefix},([0-9eE+.,-]+)$", log, re.MULTILINE)
    if len(records) != count:
        raise ValueError(f"expected {count} {name} rows, found {len(records)}")
    rows = (format_row(record.split(",")) for record in records)
    header = (
        "// Generated from reframe360 9695556 (Blood 0.0.24, x86-64, release).\n"
        "// See reframe360-9695556.md for inputs and reproduction.\n"
    )
    Path(__file__).with_name(f"{name}_vectors.inc").write_text(
        header + "\n".join(rows) + "\n", encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    log = Path(sys.argv[1]).read_text(encoding="utf-8-sig")
    write_vectors(log, "SISU_POSE", "orientation", 180, pose)
    write_vectors(log, "SISU_SEAM", "seam", 240, seam)
    write_vectors(log, "SISU_MAX", "max_projection", 96, max_projection)
    write_vectors(log, "SISU_SHOT", "shot", 40, shot)
    write_vectors(log, "SISU_SIZE", "lens_size", 36, lens_size)
    write_vectors(log, "SISU_SPOTS", "spot", 120, spots)
    write_vectors(log, "SISU_GRID", "grid", 38, grid)
    write_vectors(log, "SISU_RAYS", "ray", 40, rays)
    write_vectors(log, "SISU_FOV", "focal", 4, spots)
    write_vectors(log, "SISU_MOUNT", "mount", 8, mount)
    write_vectors(log, "SISU_AXIS", "axis", 6, axis)
    write_vectors(log, "SISU_CUBE", "cube", 32, cube)
    write_vectors(log, "SISU_ILOG", "ilog", 73, spots)
