"""Minimal reader for the binary little-endian PLY files of the AppleQSM Row13 set."""
import numpy as np

_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def read_ply(path):
    with open(path, "rb") as fh:
        props, n = [], 0
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if line.startswith("format") and "binary_little_endian" not in line:
                raise ValueError(f"{path}: only binary little-endian PLY is supported")
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, t, name = line.split()
                props.append((name, _TYPES[t]))
            elif line == "end_header":
                break
        data = np.frombuffer(fh.read(n * np.dtype(props).itemsize), dtype=props, count=n)
    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
    rgb = np.column_stack([data["red"], data["green"], data["blue"]]) if "red" in data.dtype.names else None
    return xyz, rgb
