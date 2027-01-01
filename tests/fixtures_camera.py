"""Artificial dual-lens metadata for parser and timing tests only."""

import struct


def lossless_hevc(encoders):
    """Keep FFmpeg fixture choices identical across local camera charts."""
    if b"libx265" in encoders:
        return ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                "lossless=1:pools=2:bframes=0:log-level=error"]
    elif b"libkvazaar" in encoders:
        return ["-c:v", "libkvazaar", "-kvazaar-params",
                "preset=ultrafast,lossless=1,threads=2,gop=0,transfer=bt709,"
                "colorprim=bt709,colormatrix=bt709"]
    return None


def varint(value):
    if value < 0:
        raise ValueError("unsigned varint expected")
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def fields(values):
    data = bytearray()
    for key, value in values.items():
        if isinstance(value, int):
            data += varint(key << 3) + varint(value)
        elif value is not None:
            if isinstance(value, str):
                value = value.encode("ascii")
            data += varint((key << 3) | 2) + varint(len(value)) + value
    return bytes(data)


def metadata(overrides=None, side=180):
    # Synthetic coefficients are never evidence of camera compatibility.
    lens = [1, side // 2, side // 2, side // 2, side // 2] + [0] * 11 + [side * 2, side, 0]
    values = {
        2: "Insta360 X4",
        24: 123456,
        26: fields({1: 0}),
        27: fields({3: side}),
        54: "_".join(map(str, [2] + lens * 2)),
        68: 6,
        80: 1,
        104: 3,
    }
    values.update(overrides or {})
    return fields(values)


def trailer(data):
    directory = struct.pack("<BBII", 1, 0, len(data), 0)
    footer = bytearray(78)
    struct.pack_into("<I", footer, 2, len(directory))
    struct.pack_into("<I", footer, 38, len(data) + len(directory) + len(footer))
    footer[46:] = b"8db42d694ccc418790edff439fe026bf"
    return data + directory + footer


def append_camera(path, overrides=None, side=180):
    """Append synthetic metadata to a new temporary test recording."""
    with path.open("ab") as out:
        out.write(trailer(metadata(overrides, side)))
    return path
