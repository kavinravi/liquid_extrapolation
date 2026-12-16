"""Read the fixed thermal and pressure schedules without a spreadsheet engine."""

import hashlib
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from contexts import COUNT
from harness.storage import require
from study.run import file_hash

THERMAL = "0e42ce8af6e05cdcd3c8a39eb1e0d54c9478a9623475d1bc64408e3c23d3d3bd"
PRESSURE = {
    "1_Low_Flowrate": "e4092706ff4f233597e95ba5644e1f02f15bf19224f660746dc83d9fffaaeabe",
    "2_Medium_Flowrate": "9e5dbcd0f29f9fc828916559217e5da420674122984f796113de1712a7247c78",
    "3_High_Flowrate": "d714a3abaa07555b35c5ae3cf7220925176302de766beb1346215a040b86dd0f",
}
NAMES = ("thermal", "low", "medium", "high")


def sheet(source, skip, n, step, limits):
    with ZipFile(source) as book:
        rows = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml")).find(
            "{*}sheetData"
        )
    d = len(limits)
    raw = np.full((len(rows) - skip, 1 + 2 * d), np.nan)
    for i, row in enumerate(rows[skip:]):
        for cell in row:
            index = cell.attrib["r"]
            j = ord(index[0]) - ord("A")
            if 0 <= j < raw.shape[1]:
                require(index[1:] == str(i + skip + 1), "Missing row")
                raw[i, j] = float(cell.findtext("{*}v", "nan"))
    require(
        np.isfinite(raw[:n]).all()
        and np.isnan(raw[n:]).all()
        and np.array_equal(raw[:n, 0], step * np.arange(n)),
        "Unexpected sampling",
    )
    u = 2 * raw[:n, 1 : d + 1] / limits - 1
    require(np.abs(u).max() <= 1, "Input outside specified range")
    return u, raw[:n, d + 1 :]


def records(folder):
    path = folder / "cstr24.xlsx"
    require(file_hash(path) == THERMAL, "Changed thermal rig")
    yield NAMES[0], sheet(path, 2, 3131, 0.5, [440, 38, 38, 230])
    path = folder / "pressure/release2.zip"
    require(path.stat().st_size < 600000, "Oversize archive")
    with ZipFile(path) as release:
        require(
            sum(i.file_size for i in release.infolist()) < 1000000, "Oversize release"
        )
        for name, (key, sha) in zip(NAMES[1:], PRESSURE.items(), strict=True):
            data = release.read(
                f"Experimental dataset for system identification of/{key}.zip"
            )
            require(hashlib.sha256(data).hexdigest() == sha, "Changed flow condition")
            with ZipFile(BytesIO(data)) as folder:
                yield (
                    name,
                    sheet(
                        BytesIO(folder.read(f"{key}/Multi_step.xlsx")),
                        1,
                        1201,
                        1,
                        [20, 20],
                    ),
                )


def windows(u, y, dense=False):
    """A setting at sample t applies until t+1. The final sample only supplies a reading."""
    require(
        u.shape == y.shape
        and u.ndim == 2
        and np.isfinite(u).all()
        and np.isfinite(y).all(),
        "Bad signal shapes",
    )
    boundaries = np.r_[
        0, 1 + np.flatnonzero(np.diff(u[:-1], axis=0).any(axis=1)), len(u) - 1
    ]
    index = np.arange(COUNT, len(boundaries) - 3)
    require(len(index) > 0, "Not enough holds")
    edge = boundaries[index[:, None] + np.arange(-COUNT, 4)]
    scale = np.median(np.diff(edge[:, : COUNT + 1]), axis=1)
    if dense:
        edge[:, :COUNT] = edge[:, COUNT : COUNT + 1] + np.arange(-COUNT, 0)
    dt = 0.25 * np.diff(edge) / scale[:, None]
    signal = y[edge[:, 1:]] - y[edge[:, COUNT : COUNT + 1]]
    commands = u[edge[:, :-1]]
    return commands, dt, signal[:, :COUNT], signal[:, COUNT:], edge
