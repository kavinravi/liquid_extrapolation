"""Test noisy actuation treatments and distinguish the nominal and active command counts."""

from itertools import pairwise

from harness.storage import require
from scripts import mixing_active_summary as summary, mixing_jitter as j


def pairs():
    for p in j.LEVELS:
        for cap in j.CAPS:
            yield (j.N, cap, f"repeat{p}"), (j.N, cap, f"stop{p}")
        for policy in (f"naive{p}", f"discount{p}", f"spread{p}", "exact"):
            yield (j.N, 16, f"repeat{p}"), (j.N, 16, policy)
        yield (j.N, 16, f"discount{p}"), (j.N, 16, f"naive{p}")
        yield (j.N, 16, f"stop{p}"), (j.N, 16, f"discount{p}")
        for policy in (f"repeat{p}", f"stop{p}"):
            for a, b in pairwise(j.CAPS):
                yield (j.N, b, policy), (j.N, a, policy)
    for p, q in pairwise(j.LEVELS):
        yield (j.N, 16, f"repeat{q}"), (j.N, 16, f"repeat{p}")


def schedules():
    for n, cap, policy in j.CONDITIONS:
        method, p = ("naive", 0) if policy == "exact" else (policy[:-1], int(policy[-1]))
        tau = 10.0**-p if p else 0
        initial, alloc = j.d.allocation(n, cap)
        active = nominal = 8 * initial
        for t, reps in enumerate(alloc, 1):
            k, h = j.schedule(t, tau, method)
            active += 4 * reps * (k + h)
            nominal += 4 * reps * t
            require(
                active <= nominal and (method == "stop" or active == nominal), "Unexpected padding"
            )
            yield dict(
                labels=n,
                cap=cap,
                policy=policy,
                tau=tau,
                t=t,
                reps=reps,
                repeated=k,
                alternating=h,
                padding=t - k - h,
                active=active,
                nominal=nominal,
                linear_sd=tau * j.variance(k, h) ** 0.5 if method != "spread" else "",
            )


if __name__ == "__main__":
    summary.report(j.PILOT, 59491, j.SEEDS, j.CONDITIONS, pairs, (67, 737))
    summary.write_csv(summary.OUT / (j.PILOT + "_replication") / "schedules.csv", list(schedules()))
