"""Write the B-only MagNet split before touching confirmation targets."""

from pathlib import Path
from flux.data import BANDS, SOURCE, ordinary, read, returns
from harness.storage import require
from scripts.compare import write_csv
from study.run import file_hash


def split():
    seen = set()
    for material in SOURCE:
        data = read(material, responses=False)
        require(not seen.intersection(data.ids), "Duplicate trajectory")
        seen.update(data.ids)
        panels = {}
        for band in BANDS:
            train = data.rows(band, True)
            test = data.rows(band, False)
            require(
                not set(data.group[train]).intersection(data.group[test]),
                "Similar waveforms",
            )
            for i in train:
                panels[i] = "fit_" + band
            for i in test:
                panels[i] = "test_" + band
        windows = {}
        for w, kind in (
            (returns(data), "loop"),
            (ordinary(data, "dense"), "coarse"),
            (ordinary(data, "fast"), "fast"),
        ):
            for i, t, d in zip(w.row, w.start, w.d, strict=True):
                windows.setdefault(i, {}).update(
                    {kind + "_start": int(t), kind + "_ticks": float(d)}
                )
        for i, k in enumerate(data.ids):
            yield dict(
                material=material,
                row=i,
                sequence=k,
                group=int(data.group[i]),
                temp_c=int(data.temp[i]),
                freq_khz=int(data.freq[i]),
                partition=panels.get(i, "unused"),
                **windows.get(i, {}),
            )


if __name__ == "__main__":
    out = Path("results/sweeps/flux_split.csv")
    write_csv(out, list(split()))
    print(file_hash(out))
