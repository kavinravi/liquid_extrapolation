"""Link each compute entry to the earliest Git tree containing its recorded bytes."""

import argparse
from collections import Counter
import csv
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from scripts.gpu_usage import OUT, ROOT, RESULTS, read, check, utc, write

# The original replay ledgers contain only harness-relative hashes.
REMOTE = {
    "c33045f0269160ffb36b68bd06178c953cfa412310c141aba65f2c24ff5d9cfc": "harness2",
    "f4a3a3bb217c8833bf30dc9f13b434e2eddd10a160dbcf4da815ea4ee3570327": "harness3",
    "fb3db78d973efd5cc8347290ea4ba1a2d64025585b108ad4e15370faa25fd066": "harness4",
    "0454a4b1cc8764e9327f673b3860c1a496060e3a9fc4b3e9ea16821bd0c93745": "harness5",
}
CSV = "revisions.csv"


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def replay(workers):
    first = workers[0]["scripts"]
    check(
        len(workers) == 4 and all(w["scripts"] == first for w in workers),
        "Mixed replay code",
    )
    release = REMOTE[digest(first)]
    return {"harness/" + name: h for name, h in first.items()}, release


def inventory():
    old = RESULTS / "study"
    history = read(old / "replay.json.xz")
    for item in csv.DictReader((OUT / "studies.csv").open()):
        source, name = item["source"], item["study"]
        code = identity = folder = ""
        if source == "sweep":
            path = RESULTS / "sweeps" / name / "plan.json"
            plan = read(path)
            identity = plan.pop("identity")
            check(identity == digest(plan), "Study identity mismatch")
            hashes = plan["sources"]
            code = digest(plan["config"])
            scope = "plan"
        elif source == "original":
            path = old / (name + ".json.xz")
            hashes = read(path)["hashes"]
            if "config" in hashes:
                hashes["configs/" + name + ".json"] = hashes.pop("config")
            scope = "original"
        else:
            scope = "replay scripts"
            if source == "verification":
                path = old / "replay.json.xz"
                workers = history[name]
            else:
                check(
                    source == "integration" and name in ("catalog_v4", "catalog_v5"),
                    "Unknown source",
                )
                base = old / "harness" / ("v4" if name == "catalog_v4" else "") / "ml2"
                path = base / "catalog-study.json"
                meta = read(path)
                identity, code = meta["identity"], digest(meta["config"])
                workers = [read(base / f"catalog-verify-{i}.json.xz") for i in range(4)]
            hashes, folder = replay(workers)
        check(
            hashes and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values()),
            "Invalid source set",
        )
        yield (
            dict(
                source=source,
                study=name,
                first=item["first"],
                attempts=item["attempts"],
                failed=item["failed"],
                worker_h=item["worker_h"],
                scope=scope,
                files=str(len(hashes)),
                sources_sha256=digest(hashes),
                study_id=identity,
                config_sha256=code,
                record=str(path.relative_to(ROOT)),
                ml2_package=folder,
            ),
            hashes,
        )


def git(*args, content=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=content)


def trees(names):
    commits = (
        git("log", "--reverse", "--first-parent", "--format=%H %cI", "HEAD")
        .decode()
        .splitlines()
    )
    for entry in commits:
        revision, stamp = entry.split()
        table = {}
        for raw in git("ls-tree", "-rz", revision, "--", *sorted(names)).split(b"\0"):
            if raw:
                meta, path = raw.decode().split("\t", 1)
                mode, kind, oid = meta.split()
                if mode in ("100644", "100755") and kind == "blob":
                    table[path] = oid
        yield revision, stamp, table


def locate(hashes, objects, backups, history):
    fallback = None
    for revision, stamp, tree in history:
        copies = {}
        for name, h in hashes.items():
            oid = objects.get(h)
            if not oid:
                break
            if tree.get(name) == oid:
                continue
            alt = backups.get(h)
            if not alt or tree.get(alt) != oid:
                break
            copies[name] = alt
        else:
            if not copies:
                return revision, stamp, {}
            if fallback is None:
                fallback = revision, stamp, copies
    return fallback or ("", "", {})


@cache
def content_hash(name):
    path = ROOT / name
    check(
        re.fullmatch("[A-Za-z0-9_./-]+", name)
        and ".." not in Path(name).parts
        and not Path(name).is_absolute()
        and not path.is_symlink()
        and path.stat().st_size < 32 * 1024**2,
        "Unexpected source path",
    )
    return sha256(path.read_bytes()).hexdigest()


def records(check_only):
    studies = list(inventory())
    backups = {
        str(p.relative_to(ROOT)) for p in (RESULTS / "study/versions").glob("*.txt")
    }
    backups.update(
        str(p.relative_to(ROOT)) for p in (RESULTS / "sweeps").rglob("*.py.txt")
    )
    backups.add("results/sweeps/response_rule.md.txt")
    names = sorted({n for _, h in studies for n in h} | backups)
    available = {content_hash(n): n for n in sorted(backups)}
    if check_only:
        with (OUT / CSV).open() as f:
            saved = list(csv.DictReader(f))
        check(len(saved) == len(studies), "Incomplete source links")
    else:
        sums = [content_hash(n) for n in names]
        objects = (
            git(
                "hash-object",
                "--no-filters",
                "--stdin-paths",
                content=("\n".join(names) + "\n").encode(),
            )
            .decode()
            .splitlines()
        )
        blobs = dict(zip(sums, objects, strict=True))
        history = list(trees(names))
    for i, (row, h) in enumerate(studies):
        for n, key in h.items():
            check(
                content_hash(n) == key or key in available or row["ml2_package"],
                "Missing evidence for " + n,
            )
        if check_only:
            old = saved[i]
            check(all(old[k] == v for k, v in row.items()), "Compute/source mismatch")
            rev, stamp, links = (
                old["commit"],
                old["committed_at"],
                json.loads(old["restore"]),
            )
        else:
            rev, stamp, links = locate(h, blobs, available, history)
        check(rev or row["ml2_package"], "No checkpoint for " + row["study"])
        check(
            all(
                k in h and v in backups and content_hash(v) == h[k]
                for k, v in links.items()
            ),
            "Wrong stored source",
        )
        if rev:
            check(
                re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", rev) and stamp,
                "Invalid Git evidence",
            )
            when = (
                "undated run"
                if not row["first"]
                else "before"
                if utc(stamp) <= utc(row["first"])
                else "after"
            )
        else:
            when = "remote"
        result = row | dict(
            commit=rev,
            committed_at=stamp,
            timing=when,
            restore=json.dumps(links, sort_keys=True),
        )
        if check_only:
            check(result == saved[i], "Recorded Git link changed")
        yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify recorded hashes and coverage without Git",
    )
    args = p.parse_args()
    data = list(records(args.check))
    if not args.check:
        write(CSV, data)
    print(len(data), "studies", dict(Counter(r["timing"] for r in data)))
