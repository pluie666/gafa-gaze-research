import torch
from models.pose_residual import normalize_pose, flip_pose, PoseResidualHead


def test_pose_scale_translation_and_flip():
    kp = torch.cat([torch.rand(2, 7, 25, 2) * 100, torch.ones(2, 7, 25, 1)], -1)
    changed = kp.clone()
    changed[..., :2] = changed[..., :2] * 3 + 80
    pose = normalize_pose(kp)
    assert torch.allclose(pose, normalize_pose(changed), atol=1e-5)
    assert torch.equal(pose, flip_pose(flip_pose(pose)))


def test_missing_and_nan_pose():
    kp = torch.zeros(2, 7, 25, 3)
    kp[0, 0, 0, 0] = float('nan')
    pose = normalize_pose(kp)
    assert torch.isfinite(pose).all()
    assert torch.equal(pose, torch.zeros_like(pose))


def test_head_identity_bound_batch_independence_and_gradients():
    torch.manual_seed(4)
    model = PoseResidualHead().eval()
    h = torch.nn.functional.normalize(torch.randn(2, 7, 3), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(2, 7, 3), dim=-1)
    k = torch.ones(2, 7, 1)
    v = torch.randn(2, 7, 2)
    pose = normalize_pose(torch.cat([torch.rand(2, 7, 25, 2), torch.ones(2, 7, 25, 1)], -1))
    pred, _ = model(h, b, k, k, v, pose)
    assert torch.allclose(pred, h, atol=1e-6)
    # First step updates zero-initialized correction; subsequent steps reach encoders.
    (pred - b).square().sum().backward()
    assert model.residual.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.residual.weight.normal_(std=0.2)
    model.zero_grad()
    pred, _ = model(h, b, k, k, v, pose)
    one, _ = model(h[:1], b[:1], k[:1], k[:1], v[:1], pose[:1])
    assert torch.allclose(pred[:1], one, atol=1e-6)
    assert torch.allclose(pred.norm(dim=-1), torch.ones(2, 7), atol=1e-5)
    assert torch.all((pred * h).sum(-1) >= 0.5 - 1e-5)
    (pred - b).square().sum().backward()
    for module in [model.pose[0], model.local[0], model.residual]:
        assert torch.isfinite(module.weight.grad).all()
        assert module.weight.grad.abs().sum() > 0
    assert model.global_temporal.weight_ih_l0.grad.abs().sum() > 0


def test_dataset_flip_keeps_observables_and_target_consistent(monkeypatch):
    from dataloader.pose_gafa import PoseDataset
    image = torch.arange(24).reshape(1, 3, 2, 4).float()
    kp = torch.cat([torch.rand(1, 25, 2), torch.ones(1, 25, 1)], -1)
    sample = dict(image=image, head_mask=image[:, :1], body_dv=torch.ones(1, 2),
                  gaze_dir=torch.tensor([[1., 0., 0.]]), keypoints=kp,
                  head_pos=torch.randn(1, 3))
    monkeypatch.setattr(torch, 'rand', lambda *args: torch.tensor(0.0))
    flipped = PoseDataset([sample], augment=True)[0]
    assert torch.equal(flipped['image'], image.flip(-1))
    assert flipped['gaze_dir'][0, 0] == -1
    assert flipped['body_dv'][0, 0] == -1
    assert torch.equal(flipped['pose'], flip_pose(normalize_pose(kp)))
    assert 'head_pos' not in flipped
