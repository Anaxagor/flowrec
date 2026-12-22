import pytest
from scripts.beauty_conditional.pilot import budget_steps, select_formulation


def test_equal_step_budget_reserves_all_validations_and_tests():
    # 3 runs, two validations and one test each, 5s/grid, 2s/setup, 1s/update.
    assert budget_steps(3*(2+3*5+10), 3, 5, 2, 1, 2, 100) == 10
    assert budget_steps(40, 3, 5, 2, 1, 2, 100) == 0


def test_tie_uses_tail_and_never_uses_test():
    rows = [{"formulation": "F1", "beam_hv": .20, "beam_tail_ndcg": .10},
            {"formulation": "F2", "beam_hv": .19995, "beam_tail_ndcg": .15},
            {"formulation": "F3", "beam_hv": .18, "beam_tail_ndcg": .19}]
    assert select_formulation(rows, .0001)["formulation"] == "F2"
    with pytest.raises(ValueError):
        select_formulation(rows[:2], .0001)
