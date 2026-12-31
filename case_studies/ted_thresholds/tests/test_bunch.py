import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import bunch as B, data as D


def test_smooth_data_is_quiet_and_planted_pile_is_found():
    v = B.honest(200_000, 1, round_share=0)
    assert abs(B.bunching(v, 207_000)["z"]) < 3
    assert B.bunching(B.inject(v, 207_000, 0.5), 207_000)["z"] > 5


def test_groups_and_round_values():
    assert D.group_of("W", "1") == "works" and D.group_of("S", "4").startswith("utilities")
    assert D.group_of("U", "1").startswith("central") and D.group_of("S", "6").startswith("other")
    assert D.is_round([200_000, 207_000]).tolist() == [True, False]
