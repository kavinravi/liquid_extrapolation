from harness import get_task
from resonance import installed, law
from scripts.refine_gains import try_smaller


def test_separate_halving_log():
    with installed():
        x, y = get_task("kick_nonlinear").batches(6033, 6, 64)["train"]
    a = list(try_smaller(x.numpy(), y.numpy(), law(6033, True), -(2.0**-30)))
    assert a[-1]["certified"] and a[-1]["matched"]
    assert all(not r["certified"] for r in a[:-1])
    assert [r["delta"] for r in a] == [-(2.0 ** (-31 - i)) for i in range(len(a))]
