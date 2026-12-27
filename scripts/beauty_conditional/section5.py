"""Configuration for the Beauty ablation runs."""
from flowrec.ft_methods.mogfn.calibration import gradients
from flowrec.ft_methods.mogfn.preferences import DISTRIBUTIONS, preference
from flowrec.ft_methods.mogfn.sampling import exploration, policy_paths, auxiliary_only

SAMPLERS = ("curriculum", "curriculum_three", "policy", "target")
RHOS = (.1, .25, .5, 1., 2.)


def metadata(args):
    sampler = args.path_sampler
    policy = sampler == "policy"
    gold = sampler == "curriculum"
    iid = sampler in ("policy", "target")
    draws = args.auxiliary_draws if iid else 3
    return dict(section5=True, rho=args.rho, sft_to_mlp=not args.detach_conditioner,
                omega_train=args.omega_distribution, sampler=sampler if iid else "sasrec_curriculum",
                group_size=1+draws, auxiliary_draws=draws+int(gold), include_positive_in_auxiliary=gold,
                gold_role="sft_and_aux" if gold else "sft_only", replacement=iid,
                exploration_epsilon=args.exploration_epsilon if policy else None, gradient_period=32,
                policy_rng="independent, 1000000000 + epoch sampling key" if iid else None)
