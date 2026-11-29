from collections.abc import Callable

import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch
from pyro.distributions.conditional import ConditionalTransformModule
from pyro.nn import ConditionalAutoRegressiveNN, ConditionalDenseNN

from ..config import FlowConfig

type Builder = Callable[[int, int, FlowConfig], ConditionalTransformModule]

FLOW_BUILDERS: dict[str, Builder] = {}


def register(name: str) -> Callable[[Builder], Builder]:
    def decorator(builder: Builder) -> Builder:
        FLOW_BUILDERS[name] = builder
        return builder

    return decorator


@register("spline_autoregressive")
def _spline_autoregressive(
    dim: int, context_dim: int, cfg: FlowConfig
) -> ConditionalTransformModule:
    """Autoregressive rational spline flow (the thesis model)."""
    param_dims = [cfg.count_bins, cfg.count_bins, cfg.count_bins - 1]
    if cfg.order == "linear":
        param_dims.append(cfg.count_bins)
    net = ConditionalAutoRegressiveNN(
        dim, context_dim, list(cfg.hidden_dims), param_dims=param_dims
    )
    return T.ConditionalSplineAutoregressive(
        dim, net, count_bins=cfg.count_bins, bound=cfg.bound, order=cfg.order
    )


@register("affine_autoregressive")
def _affine_autoregressive(
    dim: int, context_dim: int, cfg: FlowConfig
) -> ConditionalTransformModule:
    """Masked autoregressive flow."""
    net = ConditionalAutoRegressiveNN(dim, context_dim, list(cfg.hidden_dims))
    return T.ConditionalAffineAutoregressive(net)


@register("affine_coupling")
def _affine_coupling(dim: int, context_dim: int, cfg: FlowConfig) -> ConditionalTransformModule:
    """RealNVP affine coupling layer."""
    split = dim // 2
    net = ConditionalDenseNN(
        split, context_dim, list(cfg.hidden_dims), param_dims=[dim - split, dim - split]
    )
    return T.ConditionalAffineCoupling(split, net)


class ConditionalFlow(torch.nn.Module):
    """p(x | context): a stack of conditional transforms on a standard normal.

    Between consecutive transforms the feature order is reversed (if
    ``cfg.permute``), so that every feature can depend on every other.
    """

    # Registered as buffers so that .to(device) moves them with the parameters.
    base_loc: torch.Tensor
    base_scale: torch.Tensor
    reversal: torch.Tensor

    def __init__(self, dim: int, context_dim: int, cfg: FlowConfig) -> None:
        super().__init__()
        self.dim = dim
        self.context_dim = context_dim
        self.transforms = torch.nn.ModuleList(
            [FLOW_BUILDERS[cfg.type](dim, context_dim, cfg) for _ in range(cfg.num_transforms)]
        )
        self.permute = cfg.permute
        self.register_buffer("base_loc", torch.zeros(dim))
        self.register_buffer("base_scale", torch.ones(dim))
        self.register_buffer("reversal", torch.arange(dim - 1, -1, -1))

    def _steps(self) -> list[object]:
        steps: list[object] = []
        for i, transform in enumerate(self.transforms):
            if self.permute and i > 0:
                steps.append(T.Permute(self.reversal))
            steps.append(transform)
        return steps

    def conditional_distribution(self, context: torch.Tensor) -> dist.TransformedDistribution:
        base = dist.Normal(self.base_loc, self.base_scale).to_event(1)
        return dist.ConditionalTransformedDistribution(base, self._steps()).condition(context)

    def log_prob(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Log density of each row of ``x`` given the matching row of ``context``."""
        log_prob: torch.Tensor = self.conditional_distribution(context).log_prob(x)
        return log_prob

    @torch.no_grad()
    def sample(self, context: torch.Tensor, chunk_size: int = 65536) -> torch.Tensor:
        """One sample of x for each row of ``context``."""
        chunks = [
            self.conditional_distribution(c).sample(torch.Size([len(c)]))
            for c in torch.split(context, chunk_size)
        ]
        return torch.cat(chunks) if chunks else context.new_zeros((0, self.dim))
