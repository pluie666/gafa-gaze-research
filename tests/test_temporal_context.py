import torch

from models.rhfd_features import MultiScaleRHFDExtractor
from models.temporal_context import (
    ConfidenceResidualFusion,
    Context3DEncoder,
    TemporalGazeHead,
    rotation_to_neg_z,
    vmf_nll,
)


def test_temporal_head_keeps_batch_and_time_axes():
    model = TemporalGazeHead(input_dim=14, hidden_dim=16)
    result = model(torch.randn(3, 7, 14))
    assert result["direction"].shape == (3, 7, 3)
    assert result["kappa"].shape == (3, 7, 1)
    assert torch.allclose(result["direction"].norm(dim=-1), torch.ones(3, 7), atol=1e-5)


def test_statistics_projection_receives_gradients():
    model = MultiScaleRHFDExtractor(output_dim=8)
    head = torch.nn.functional.normalize(torch.randn(2, 7, 3), dim=-1)
    velocity = torch.randn(2, 7, 2)
    with torch.no_grad():
        raw = model.extract_raw(head, velocity)
    model.project(raw).sum().backward()
    assert model.compress[0].weight.grad is not None
    assert model.gate[0].weight.grad is not None


def test_context_encoder_and_fusion_shapes():
    context_encoder = Context3DEncoder(model_dim=32, heads=4, layers=1)
    context = context_encoder(torch.randn(4, 15, 3), torch.randn(4, 12, 3))
    fusion = ConfidenceResidualFusion(temporal_dim=20)
    fused = fusion(
        torch.nn.functional.normalize(torch.randn(4, 3), dim=-1),
        torch.randn(4, 20),
        context["residual"],
        torch.rand(4, 1),
        torch.rand(4, 1),
        torch.rand(4, 1),
        context["confidence_logit"],
    )
    assert fused["direction"].shape == (4, 3)
    assert torch.all((fused["context_weight"] >= 0) & (fused["context_weight"] <= 1))


def test_rotation_handles_antiparallel_case():
    direction = torch.tensor([[0.0, 0.0, 1.0], [0.2, -0.3, -0.9]])
    direction = torch.nn.functional.normalize(direction, dim=-1)
    rotation = rotation_to_neg_z(direction)
    aligned = torch.einsum("bij,bj->bi", rotation, direction)
    expected = torch.tensor([[0.0, 0.0, -1.0]]).expand_as(aligned)
    assert torch.allclose(aligned, expected, atol=1e-5)


def test_vmf_loss_is_scalar_without_cross_sample_broadcasting():
    direction = torch.nn.functional.normalize(torch.randn(5, 7, 3), dim=-1)
    target = torch.nn.functional.normalize(torch.randn(5, 7, 3), dim=-1)
    loss = vmf_nll(direction, torch.rand(5, 7, 1) + 0.1, target)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
