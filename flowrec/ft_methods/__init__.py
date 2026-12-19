"""Fine-tuning methods for FlowRec."""

from flowrec.ft_methods.base import LOSS_COMPONENTS_KEY, FlowRecMethod, MethodOutput
from flowrec.ft_methods.calibration import (
    calibrate_component_weight,
    calibrate_from_loss_pairs,
    gradient_vector,
    loss_components,
    variant_loss_pairs,
)
from flowrec.ft_methods.gflow import GFlowConfig, GFlowMethod
from flowrec.ft_methods.mini_one_rec import MiniOneRecConfig, MiniOneRecMethod
from flowrec.ft_methods.preference import DPOConfig, DPOMethod
from flowrec.ft_methods.sft import SFTConfig, SFTMethod

# Keep the original public names for the GRPO implementation.
GRPOConfig = MiniOneRecConfig
GRPOMethod = MiniOneRecMethod

__all__ = [
    "LOSS_COMPONENTS_KEY",
    "FlowRecMethod",
    "calibrate_component_weight",
    "calibrate_from_loss_pairs",
    "gradient_vector",
    "loss_components",
    "variant_loss_pairs",
    "DPOConfig",
    "DPOMethod",
    "GFlowConfig",
    "GFlowMethod",
    "GRPOConfig",
    "GRPOMethod",
    "MethodOutput",
    "MiniOneRecConfig",
    "MiniOneRecMethod",
    "SFTConfig",
    "SFTMethod",
]
