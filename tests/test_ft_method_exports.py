"""Public imports must resolve to usable methods even in a fresh interpreter."""

from flowrec import ft_methods


def test_public_method_exports():
    for name in ft_methods.__all__:
        assert getattr(ft_methods, name) is not None, name
    assert ft_methods.GRPOConfig is ft_methods.MiniOneRecConfig
    assert ft_methods.GRPOMethod is ft_methods.MiniOneRecMethod
    assert isinstance(ft_methods.GRPOMethod(ft_methods.GRPOConfig()), ft_methods.FlowRecMethod)
