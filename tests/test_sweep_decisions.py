from scripts.sweep_decisions import criteria


def test_joint_protocol():
    r = dict(
        all_id="True",
        inference_ready="True",
        family_complete="True",
        retried="False",
        benefit="0.05",
        low="0.01",
        p_holm="0.045",
    )
    assert criteria(r, 1, 0, True)["passes"]
    assert criteria(r, 0.4, 0, False)["passes"]
    assert not criteria(r, 1, 0, False)["passes"]
    assert not criteria(r, 0.2, -1e-6, True)["passes"]
    for key, value in dict(
        all_id="False",
        inference_ready="False",
        family_complete="False",
        retried="True",
        benefit="0.04999",
        low="0",
        p_holm="0.05",
    ).items():
        assert not criteria(r | {key: value}, 1, 0.5, True)["passes"]
