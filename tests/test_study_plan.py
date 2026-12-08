from experiments.study import variants_for


def test_study_plan_matches_protocol():
    depths = variants_for("depth")
    widths = variants_for("width")
    fractions = variants_for("data")
    assert [item[2]["hidden_layers"] for item in depths] == [2, 4, 8, 16]
    assert [item[2]["width"] for item in widths] == [64, 128, 256, 512, 1024]
    assert [item[2]["train_fraction"] for item in fractions] == [0.05, 0.1, 0.25, 0.5, 1.0]
    assert len({item[0] for item in depths + widths + fractions}) == 14
