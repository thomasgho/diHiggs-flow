import pytest
import torch

from dihiggs_flow.config import FlowConfig
from dihiggs_flow.models.flow import FLOW_BUILDERS, ConditionalFlow

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("flow_type", sorted(FLOW_BUILDERS))
def test_log_prob_and_sample(flow_type, device):
    torch.manual_seed(0)
    cfg = FlowConfig(
        type=flow_type,
        num_transforms=3,
        hidden_dims=[16, 16],
        count_bins=4,
    )
    flow = ConditionalFlow(5, 2, cfg).to(device)
    x = torch.randn(64, 5, device=device)
    context = torch.randn(64, 2, device=device)

    log_prob = flow.log_prob(x, context)
    assert log_prob.shape == (64,)
    assert torch.isfinite(log_prob).all()
    log_prob.mean().backward()

    samples = flow.sample(context, chunk_size=10)
    assert samples.shape == (64, 5)
    assert torch.isfinite(samples).all()


def test_each_transform_has_its_own_network():
    flow = ConditionalFlow(5, 2, FlowConfig(num_transforms=3, hidden_dims=[8]))
    networks = [transform.nn for transform in flow.transforms]
    assert len({id(net) for net in networks}) == 3
    per_network = sum(p.numel() for p in networks[0].parameters())
    assert sum(p.numel() for p in flow.parameters()) == 3 * per_network


def test_spline_bound_is_applied():
    flow = ConditionalFlow(5, 2, FlowConfig(bound=7.5, num_transforms=1))
    spline = flow.conditional_distribution(torch.zeros(1, 2)).transforms[0].spline
    assert spline.bound == 7.5


def test_samples_follow_the_context():
    torch.manual_seed(0)
    context = torch.randn(4000, 2)
    x = torch.cat([context, context[:, :1] - context[:, 1:]], dim=1)
    x = x + 0.1 * torch.randn_like(x)
    flow = ConditionalFlow(3, 2, FlowConfig(hidden_dims=[32, 32]))
    optimizer = torch.optim.Adam(flow.parameters(), lr=1e-2)
    for _ in range(300):
        optimizer.zero_grad()
        (-flow.log_prob(x, context).mean()).backward()
        optimizer.step()
    error = (flow.sample(context)[:, :2] - context).abs().mean().item()
    assert error < 0.3
