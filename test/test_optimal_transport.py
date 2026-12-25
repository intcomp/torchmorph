import numpy as np
import pytest
import torch

import torchmorph.optimal_transport as ot_impl
from torchmorph import SinkhornSolver, build_cost_matrix

try:
    import ot
except ImportError:  # pragma: no cover - exercised only when POT is absent
    ot = None

# Every test parametrized over DEVICES runs on CPU and, when available, CUDA,
# so both the pure-torch and the fused-kernel implementations are covered.
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    ),
]
LOG_SPACE = [False, True]


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the fused Sinkhorn kernels")


def _require_pot():
    if ot is None:
        pytest.skip("POT is required for baseline Sinkhorn tests")


def _make_positive(shape, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=generator, device=device) + 0.1


def _orient(marginal, label, label_side):
    """Return (source, target) with label on label_side."""
    return (label, marginal) if label_side == "source" else (marginal, label)


def _pot_plan(source, target, cost_matrix, solver):
    return ot.sinkhorn(
        source.detach().cpu().numpy().astype(np.float64),
        target.detach().cpu().numpy().astype(np.float64),
        cost_matrix.detach().cpu().numpy().astype(np.float64),
        reg=solver.epsilon,
        numItermax=solver.max_iter,
        stopThr=1e-9,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_build_cost_matrix(device):
    # 1-D grid: zero diagonal, symmetry, unit spacing
    cost_1d = build_cost_matrix((5,), device=device)
    assert cost_1d.shape == (5, 5)
    assert cost_1d.device.type == device
    assert torch.allclose(cost_1d.diag(), torch.zeros(5, device=device))
    assert torch.allclose(cost_1d, cost_1d.T)
    assert cost_1d[0, 1].item() == pytest.approx(1.0)

    # 2-D grid: adjacent columns are distance 1 apart
    cost_2d = build_cost_matrix((3, 4), device=device)
    assert cost_2d.shape == (12, 12)
    assert torch.allclose(cost_2d, cost_2d.T)
    assert cost_2d[0, 1].item() == pytest.approx(1.0)

    # p-norms differ on diagonal moves: grid points (0, 0) and (1, 1)
    assert build_cost_matrix((2, 2), p=1, device=device)[0, 3].item() == pytest.approx(2.0)
    assert build_cost_matrix((2, 2), p=2, device=device)[0, 3].item() == pytest.approx(2.0**0.5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("log_space", LOG_SPACE)
@pytest.mark.parametrize("n,d", [(1, 4), (3, 6), (2, 16)])
def test_forward_shapes_and_marginals(n, d, log_space, device):
    solver = SinkhornSolver(epsilon=1.5, max_iter=300, log_space=log_space)

    source = _make_positive((n, d), device=device, seed=11)
    target = _make_positive((n, d), device=device, seed=23)

    distance = solver(source, target)
    plan = solver.plan(source, target)
    f, g = solver.potentials(source, target)
    assert distance.shape == (n,)
    assert distance.device.type == device
    assert plan.shape == (n, d, d)
    assert f.shape == (n, d) and g.shape == (n, d)

    a, b, cost_matrix = solver.data_preprocess(source, target)
    assert torch.allclose(distance, (plan * cost_matrix).sum(dim=(-2, -1)), rtol=1e-5, atol=1e-6)
    assert torch.allclose(plan.sum(dim=-1), a, atol=1e-4)
    assert torch.allclose(plan.sum(dim=-2), b, atol=1e-4)


@pytest.mark.parametrize("shape", [(4,), (2, 2, 2), (2, 2, 2, 2)])
def test_forward_rejects_non_2d_inputs(shape):
    solver = SinkhornSolver(epsilon=1.5, max_iter=10)
    source = _make_positive(shape, device="cpu", seed=911)
    target = _make_positive(shape, device="cpu", seed=919)

    with pytest.raises(ValueError, match=r"\(n, d\)"):
        solver(source, target)
    with pytest.raises(ValueError, match=r"\(n, d\)"):
        solver.one_hot_cost(source, target)


def test_forward_rejects_invalid_histogram_shape_and_dtype():
    solver = SinkhornSolver()
    with pytest.raises(ValueError, match="same shape"):
        solver(torch.ones(2, 3), torch.ones(2, 4))
    with pytest.raises(ValueError, match="floating-point"):
        solver(torch.ones(2, 3, dtype=torch.long), torch.ones(2, 3))


def test_forward_rejects_mismatched_cost_matrix():
    solver = SinkhornSolver(epsilon=1.5, max_iter=10)
    source = _make_positive((2, 4), device="cpu", seed=5)
    target = _make_positive((2, 4), device="cpu", seed=7)

    with pytest.raises(ValueError, match="cost_matrix"):
        solver(source, target, cost_matrix=torch.zeros(3, 3))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_distance_matches_pot_sinkhorn(log_space, device):
    _require_pot()
    solver = SinkhornSolver(epsilon=1.5, max_iter=1000, log_space=log_space)

    source = _make_positive((3, 8), device=device, seed=101)
    target = _make_positive((3, 8), device=device, seed=211)
    distance = solver(source, target)

    a, b, cost_matrix = solver.data_preprocess(source, target)
    cost_np = cost_matrix.cpu().numpy()
    expected = torch.tensor(
        [
            float(np.sum(_pot_plan(a[i], b[i], cost_matrix, solver) * cost_np))
            for i in range(a.shape[0])
        ],
        device=device,
        dtype=distance.dtype,
    )
    assert torch.allclose(distance, expected, rtol=5e-3, atol=1e-5)


@pytest.mark.parametrize("sparse", [[0.0, 1.0, 0.0], [0.0, 0.4, 0.6]])
@pytest.mark.parametrize("fixed_side", ["source", "target"])
def test_potentials_rejects_batches_with_exact_rows(sparse, fixed_side):
    dense = torch.tensor([0.2, 0.3, 0.5])
    mixed = torch.stack((dense, dense.new_tensor(sparse)))
    dense_batch = dense.expand_as(mixed)
    source, target = _orient(dense_batch, mixed, fixed_side)
    solver = SinkhornSolver(log_space=True, fixed_side=fixed_side)

    with pytest.raises(ValueError, match="unavailable for exact sparse OT"):
        solver.potentials(source, target)

    f, g = solver.potentials(dense_batch, dense_batch)
    assert f.shape == g.shape == dense_batch.shape
    assert torch.isfinite(f).all() and torch.isfinite(g).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_plan_matches_pot_sinkhorn_grid_cost(log_space, device):
    """A flattened 2-D image with an explicit grid cost matrix matches POT."""
    _require_pot()
    solver = SinkhornSolver(epsilon=1.5, max_iter=1000, log_space=log_space)
    cost_matrix = build_cost_matrix((2, 3), device=device)

    source = _make_positive((1, 6), device=device, seed=307)
    target = _make_positive((1, 6), device=device, seed=401)
    plan = solver.plan(source, target, cost_matrix)

    a, b, _ = solver.data_preprocess(source, target, cost_matrix)
    expected = torch.tensor(
        _pot_plan(a[0], b[0], cost_matrix, solver), device=device, dtype=plan.dtype
    )
    assert torch.allclose(plan[0], expected, rtol=5e-3, atol=1e-5)


@pytest.mark.parametrize("log_space", LOG_SPACE)
@pytest.mark.parametrize("n", [1, 3, 20])  # single-item, partial-tile, and multi-tile batches
def test_fused_cuda_kernels_match_cpu(log_space, n):
    """CUDA float32 inputs dispatch to the fused kernels; results must match CPU."""
    _require_cuda()
    solver = SinkhornSolver(epsilon=1.5, max_iter=1000, log_space=log_space)

    source = _make_positive((n, 6), device="cpu", seed=503)
    target = _make_positive((n, 6), device="cpu", seed=607)

    cpu_distance = solver(source, target)
    cpu_plan = solver.plan(source, target)
    cpu_f, cpu_g = solver.potentials(source, target)
    cuda_distance = solver(source.cuda(), target.cuda())
    cuda_plan = solver.plan(source.cuda(), target.cuda())
    cuda_f, cuda_g = solver.potentials(source.cuda(), target.cuda())

    assert torch.allclose(cuda_distance.cpu(), cpu_distance, rtol=1e-4, atol=1e-5)
    assert torch.allclose(cuda_plan.cpu(), cpu_plan, rtol=1e-4, atol=1e-5)
    assert torch.allclose(cuda_f.cpu(), cpu_f, rtol=1e-4, atol=1e-4)
    assert torch.allclose(cuda_g.cpu(), cpu_g, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_fused_short_run_without_cuda_graph_matches_cpu(log_space):
    """max_iter below the CUDA-graph threshold takes the plain-launch fused path."""
    _require_cuda()
    solver = SinkhornSolver(epsilon=1.5, max_iter=60, log_space=log_space)

    source = _make_positive((2, 6), device="cpu", seed=1409)
    target = _make_positive((2, 6), device="cpu", seed=1423)

    cpu_distance = solver(source, target)
    cuda_distance = solver(source.cuda(), target.cuda())
    assert torch.allclose(cuda_distance.cpu(), cpu_distance, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_dtype_device_combinations_agree(log_space):
    """float32/float64 on CPU/CUDA must all reach the same solution.

    float64 CUDA inputs exercise the torch fallback on the GPU, float32 CUDA
    inputs the fused kernels, and CPU inputs the pure-torch paths.
    """
    solver = SinkhornSolver(epsilon=1.5, max_iter=2000, log_space=log_space)
    source = _make_positive((2, 8), device="cpu", seed=41)
    target = _make_positive((2, 8), device="cpu", seed=43)
    reference = solver(source.double(), target.double())

    combos = [(source, target)]  # cpu float32
    if torch.cuda.is_available():
        combos += [
            (source.cuda(), target.cuda()),  # cuda float32: fused kernels
            (source.cuda().double(), target.cuda().double()),  # cuda float64: torch ops
        ]
    for src, tgt in combos:
        distance = solver(src, tgt)
        tol = 1e-4 if distance.dtype == torch.float32 else 1e-8
        assert torch.allclose(distance.cpu().double(), reference, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_log_space_survives_small_epsilon(device):
    """At this epsilon exp(-C/eps) underflows float32, so only log_space=True is usable.

    On CPU this exercises the torch logsumexp path, on CUDA the fused log kernel.
    """
    _require_pot()
    solver = SinkhornSolver(epsilon=0.1, max_iter=5000, log_space=True)
    cost_matrix = build_cost_matrix((8, 8), device=device)

    source = _make_positive((1, 64), device=device, seed=31)
    target = _make_positive((1, 64), device=device, seed=37)

    f, g = solver.potentials(source, target, cost_matrix)
    assert torch.isfinite(f).all()
    assert torch.isfinite(g).all()

    plan = solver.plan(source, target, cost_matrix)[0]
    a, b, _ = solver.data_preprocess(source, target, cost_matrix)
    assert torch.isfinite(plan).all()
    assert (plan >= 0).all()
    assert torch.allclose(plan.sum(dim=0), b[0], atol=1e-5)
    assert torch.allclose(plan.sum(dim=1), a[0], atol=5e-3)

    cost_np = cost_matrix.cpu().numpy().astype(np.float64)
    pot_plan = ot.bregman.sinkhorn_log(
        a[0].cpu().numpy().astype(np.float64),
        b[0].cpu().numpy().astype(np.float64),
        cost_np,
        reg=solver.epsilon,
        numItermax=solver.max_iter,
        stopThr=1e-12,
    )
    pot_distance = float(np.sum(pot_plan * cost_np))
    distance = solver(source, target, cost_matrix)
    assert distance[0].item() == pytest.approx(pot_distance, rel=2e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_backward_matches_numeric_directional_derivative(log_space, device):
    """Autograd gradients w.r.t. BOTH source and target must match numeric
    derivatives of the entropic cost.

    Runs in float64, i.e. through the torch paths on both CPU and CUDA.
    """
    n, d = 3, 8
    solver = SinkhornSolver(epsilon=1.5, max_iter=3000, log_space=log_space)
    cost_matrix = build_cost_matrix((d,), device=device).double()

    source = _make_positive((n, d), device=device, seed=1009).double().requires_grad_(True)
    target = _make_positive((n, d), device=device, seed=2003).double().requires_grad_(True)
    direction = _make_positive((n, d), device=device, seed=3001).double() - 0.6

    solver(source, target, cost_matrix).sum().backward()
    assert source.grad is not None and target.grad is not None

    def entropic_cost(src, tgt):
        plan = solver.plan(src, tgt, cost_matrix)
        entropy = (plan * plan.clamp(min=1e-300).log()).sum()
        return (plan * cost_matrix).sum() + solver.epsilon * entropy

    eps_fd = 1e-4
    src, tgt = source.detach(), target.detach()
    for grad, plus, minus in [
        (source.grad, (src + eps_fd * direction, tgt), (src - eps_fd * direction, tgt)),
        (target.grad, (src, tgt + eps_fd * direction), (src, tgt - eps_fd * direction)),
    ]:
        analytic = (grad * direction).sum()
        numeric = (entropic_cost(*plus) - entropic_cost(*minus)) / (2 * eps_fd)
        assert torch.allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_backward_through_fused_kernels_matches_cpu(log_space):
    """float32 CUDA backward runs through the fused kernels; grads must match CPU."""
    _require_cuda()
    solver = SinkhornSolver(epsilon=1.5, max_iter=1000, log_space=log_space)

    source = _make_positive((3, 6), device="cpu", seed=1213)
    target = _make_positive((3, 6), device="cpu", seed=1217)

    cpu_source = source.clone().requires_grad_(True)
    cpu_target = target.clone().requires_grad_(True)
    solver(cpu_source, cpu_target).sum().backward()
    cuda_source = source.cuda().requires_grad_(True)
    cuda_target = target.cuda().requires_grad_(True)
    solver(cuda_source, cuda_target).sum().backward()

    for cuda_grad, cpu_grad in [
        (cuda_source.grad, cpu_source.grad),
        (cuda_target.grad, cpu_target.grad),
    ]:
        assert torch.isfinite(cuda_grad).all()
        assert torch.allclose(cuda_grad.cpu(), cpu_grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("log_space", LOG_SPACE)
def test_threshold_early_stopping_reaches_same_solution(log_space, device):
    """threshold > 0 stops the torch paths early without changing the solution."""
    source = _make_positive((2, 8), device=device, seed=1301)
    target = _make_positive((2, 8), device=device, seed=1303)
    source, target = source.double(), target.double()  # force the torch paths

    full = SinkhornSolver(epsilon=1.5, max_iter=5000, log_space=log_space)
    early = SinkhornSolver(epsilon=1.5, max_iter=5000, threshold=1e-12, log_space=log_space)

    assert torch.allclose(early(source, target), full(source, target), rtol=1e-8, atol=1e-10)
    assert torch.allclose(
        early.plan(source, target), full.plan(source, target), rtol=1e-6, atol=1e-10
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_one_hot_cost_matches_exact_ot(device, dtype, one_hot_side):
    """Match exact OT for a batch containing sparse and one-hot marginals."""
    _require_pot()
    marginal = _make_positive((3, 5), device="cpu", seed=1601).to(dtype)
    marginal[:, 2] = 0
    marginal[0] = torch.eye(5, dtype=dtype)[3]  # Both marginals are one-hot in this row.
    source, target = _orient(marginal, torch.eye(5, dtype=dtype)[[0, 4, 2]], one_hot_side)
    # Asymmetry exposes row/column swaps; the transpose also tests non-contiguous input.
    cost_matrix = _make_positive((5, 5), device="cpu", seed=1607).to(dtype).mT
    expected = []
    for a, b in zip(source.double().numpy(), target.double().numpy()):
        expected.append(ot.emd2(a / a.sum(), b / b.sum(), cost_matrix.double().numpy()))

    distance = SinkhornSolver().one_hot_cost(
        source.to(device), target.to(device), cost_matrix.to(device), one_hot_side=one_hot_side
    )
    torch.testing.assert_close(
        distance, torch.tensor(expected, device=device, dtype=dtype), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_one_hot_cost_preprocessing(device, one_hot_side):
    """Check clamping, normalization, default costs and the single-bin case."""
    solver = SinkhornSolver()
    source, target = _orient(
        torch.tensor([[1.0, 3.0, -1.0]], device=device),
        torch.tensor([[0.0, -2.0, 7.0]], device=device),
        one_hot_side,
    )
    distance = solver.one_hot_cost(source, target, one_hot_side=one_hot_side)
    # Normalized mass (1/4, 3/4, 0) travels distances (2, 1, 0).
    torch.testing.assert_close(distance, torch.tensor([1.25], device=device))
    torch.testing.assert_close(
        solver.one_hot_cost(
            torch.tensor([[2.0]], device=device),
            torch.tensor([[4.0]], device=device),
            one_hot_side=one_hot_side,
        ),
        torch.zeros(1, device=device),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_one_hot_cost_gradcheck(device, one_hot_side):
    """Check gradients through marginal normalization and the cost matrix."""
    source = _make_positive((2, 3), device=device, seed=1613).double().requires_grad_()
    target = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], device=device).double()
    cost_matrix = _make_positive((3, 3), device=device, seed=1619).double().requires_grad_()
    solver = SinkhornSolver()

    def cost(marginal, matrix):
        a, b = _orient(marginal, target, one_hot_side)
        return solver.one_hot_cost(a, b, matrix, one_hot_side=one_hot_side)

    assert torch.autograd.gradcheck(cost, (source, cost_matrix))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_one_hot_cost_does_not_iterate(device, one_hot_side, monkeypatch):
    """Forward and backward bypass iterations regardless of solver settings."""

    def fail(*args, **kwargs):
        raise AssertionError("The one-hot cost must not call an iterative solver")

    for name in ("_scaling_iterations", "_log_iterations", "_run_fused"):
        monkeypatch.setattr(ot_impl, name, fail)
    monkeypatch.setattr(SinkhornSolver, "_iterate", fail)
    source = torch.tensor([[0.25, 0.75, 0.0]], device=device, requires_grad=True)
    target = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    a, b = _orient(source, target, one_hot_side)
    for log_space, epsilon, max_iter in [(False, 1.0, 1), (True, 1e-9, 10000)]:
        solver = SinkhornSolver(
            epsilon=epsilon, max_iter=max_iter, log_space=log_space, fixed_side=one_hot_side
        )
        for distance in (solver.one_hot_cost(a, b, one_hot_side=one_hot_side), solver(a, b)):
            torch.testing.assert_close(distance, torch.tensor([1.25], device=device))
            source.grad = None
            distance.sum().backward()
            assert source.grad is not None and torch.isfinite(source.grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_forward_routes_mixed_batch_by_row(device, monkeypatch):
    solver = SinkhornSolver(max_iter=20, log_space=True, fixed_side="both")
    source = torch.tensor([[0, 0, 2], [1, 1, 2], [2, 1, 1], [0, 3, 0]], device=device).double()
    target = torch.tensor([[2, 1, 1], [1, 1e-8, 1e-8], [0, -2, 7], [2, 0, 0]], device=device)
    target = target.double()
    matrix = torch.tensor([[0, 1, 2], [3, 0, 4], [5, 6, 0]], device=device).double()
    dense_cost = solver(source[1:2], target[1:2], matrix)
    iterate = ot_impl._log_iterations
    batch_sizes = []

    def record_iterations(a, *args):
        batch_sizes.append(a.shape[0])
        return iterate(a, *args)

    monkeypatch.setattr(ot_impl, "_log_iterations", record_iterations)
    costs = solver(source, target, matrix)
    expected = torch.tensor([4, 0, 2, 3], device=device, dtype=matrix.dtype)
    expected[1] = dense_cost[0]
    torch.testing.assert_close(costs, expected)
    assert batch_sizes == [1]

    matrix.requires_grad_()
    with pytest.raises(ValueError, match="trainable cost_matrix"):
        solver(source, target, matrix)
    assert batch_sizes == [1]
    with torch.no_grad():
        torch.testing.assert_close(solver(source, target, matrix), expected)

    exact_rows = [0, 2, 3]
    solver(source[exact_rows], target[exact_rows], matrix).sum().backward()
    expected_gradient = matrix.new_tensor([[0, 0, 0.5], [1, 0, 0.25], [0.5, 0.25, 0.5]])
    torch.testing.assert_close(matrix.grad, expected_gradient)


@pytest.mark.parametrize("values", [[0.0, 1.0, 0.0], [0.0, 0.4, 0.6]])
@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize("declare_fixed_side", [False, True])
def test_forward_preserves_sinkhorn_path_for_trainable_sparse_marginal(
    values, side, declare_fixed_side, monkeypatch
):
    sparse = torch.tensor([values], requires_grad=True)
    dense = torch.tensor([[0.5, 0.25, 0.25]])
    source, target = _orient(dense, sparse, side)
    other_side = "target" if side == "source" else "source"
    solver = SinkhornSolver(fixed_side=other_side if declare_fixed_side else None)
    sentinel = torch.tensor([2.0])
    monkeypatch.setattr(solver, "_sinkhorn_distance", lambda *args: sentinel)
    assert solver(source, target) is sentinel
    with torch.no_grad():
        prediction = sparse * 1
        assert not prediction.requires_grad
        assert solver(*_orient(dense, prediction, side)) is sentinel


def test_forward_rejects_gradients_on_declared_fixed_side():
    source = torch.tensor([[0.25, 0.5, 0.25]])
    target = torch.tensor([[0.0, 0.4, 0.6]], requires_grad=True)
    solver = SinkhornSolver(fixed_side="target")
    with torch.no_grad(), pytest.raises(ValueError, match="declared fixed"):
        solver(source, target)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixed_side", ["source", "target"])
def test_forward_two_point_cost_splits_mass(device, fixed_side, monkeypatch):
    marginal = torch.tensor([[0.6, 0.25, 0.15]], device=device, dtype=torch.float64)
    label = marginal.new_tensor([[0.5, 0.0, 0.5]])
    matrix = marginal.new_tensor([[1, 9, 4], [2, 8, 2], [6, 7, 3]])
    solver = SinkhornSolver(fixed_side=fixed_side)

    def fail(*args):
        pytest.fail("A fixed two-point marginal should bypass Sinkhorn")

    monkeypatch.setattr(solver, "_sinkhorn_distance", fail)

    def cost(marginal, matrix):
        if fixed_side == "source":
            return solver(label, marginal, matrix.mT)
        return solver(marginal, label, matrix)

    # The first bin sends 0.5 to the first point and 0.1 to the second point.
    torch.testing.assert_close(cost(marginal, matrix), marginal.new_tensor([1.85]))
    assert torch.autograd.gradcheck(cost, (marginal.requires_grad_(), matrix.requires_grad_()))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("log_space", LOG_SPACE)
@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 2, 3), (2, 2, 2, 2)])
def test_forward_grid_routes_match_pot(shape, log_space, dtype, device, monkeypatch):
    """Flatten spatial batches and compare the three routes to independent references."""
    _require_pot()
    source = _make_positive((6, *shape), device=device, seed=1681).to(dtype)
    target = _make_positive((6, *shape), device=device, seed=1687).to(dtype)
    first = (0,) * len(shape)
    last = tuple(size - 1 for size in shape)
    for batch, row, first_mass, last_mass in (
        (source, 0, 1, 0),
        (target, 2, 0, 1),
        (source, 3, 1, 3),
        (target, 4, 3, 2),
        (source, 5, 1, 4),
        (target, 5, 3, 1),
    ):
        batch[row].zero_()
        batch[(row, *first)] = first_mass
        batch[(row, *last)] = last_mass
    matrix = build_cost_matrix(shape, device=device).to(dtype)
    matrix[0, -1] += 0.5  # Catch reversed transport on asymmetric costs.
    source, target = source.flatten(start_dim=1), target.flatten(start_dim=1)
    solver = SinkhornSolver(epsilon=1.5, max_iter=250, log_space=log_space, fixed_side="both")
    a, b, c = solver.data_preprocess(source, target, matrix)
    iterate = solver._sinkhorn_distance

    def check_dense_row(source_rows, target_rows, costs):
        torch.testing.assert_close(source_rows, a[1:2])
        torch.testing.assert_close(target_rows, b[1:2])
        return iterate(source_rows, target_rows, costs)

    monkeypatch.setattr(solver, "_sinkhorn_distance", check_dense_row)
    actual = solver(source, target, matrix)
    iterative = iterate(a, b, c)
    exact = []
    regularized = []
    for p, q in zip(a.double(), b.double()):
        p, q = p / p.sum(), q / q.sum()
        i, j = p > 0, q > 0
        active_costs = c[i][:, j]
        exact.append(
            ot.emd2(p[i].cpu().numpy(), q[j].cpu().numpy(), active_costs.double().cpu().numpy())
        )
        plan = _pot_plan(p[i], q[j], active_costs, solver)
        regularized.append(float(np.sum(plan * active_costs.cpu().numpy())))

    exact = actual.new_tensor(exact)
    regularized = actual.new_tensor(regularized)
    tol = 5e-5 if dtype == torch.float32 else 1e-7
    torch.testing.assert_close(iterative, regularized, atol=tol, rtol=tol)
    torch.testing.assert_close(actual[1], regularized[1], atol=tol, rtol=tol)
    sparse = [0, 2, 3, 4, 5]
    torch.testing.assert_close(actual[sparse], exact[sparse], atol=1e-6, rtol=0)
    torch.testing.assert_close(actual[[0, 2]], iterative[[0, 2]], atol=tol, rtol=tol)
    assert (actual[[3, 4, 5]] <= iterative[[3, 4, 5]] + tol).all()

    plan = solver.plan(source, target, matrix.requires_grad_())
    assert not plan.requires_grad
    torch.testing.assert_close(plan.sum(dim=-1), a, atol=tol, rtol=tol)
    torch.testing.assert_close(plan.sum(dim=-2), b, atol=tol, rtol=tol)
    torch.testing.assert_close((plan * c).sum(dim=(-2, -1)), actual, atol=tol, rtol=tol)


@pytest.mark.parametrize("fixed_side", ["source", "target"])
@pytest.mark.parametrize("value", [0.0, -1.0, 1e-14, float("inf"), float("nan")])
def test_sparse_routing_requires_valid_mass_on_both_sides(fixed_side, value, monkeypatch):
    solver = SinkhornSolver(fixed_side=fixed_side)
    invalid = torch.tensor([[value, 0.0, 0.0], [0.0, value, 0.0]], dtype=torch.float64)
    labels = invalid.new_tensor([[0.0, 1.0, 0.0], [0.0, 0.4, 0.6]])
    source, target = _orient(invalid, labels, fixed_side)
    fallback = invalid.new_tensor([17.0, 23.0])

    def check_fallback(a, b, _):
        assert a.shape == b.shape == (2, 3)
        return fallback

    monkeypatch.setattr(solver, "_sinkhorn_distance", check_fallback)
    assert solver(source, target) is fallback
    with pytest.raises(ValueError, match="finite positive mass"):
        solver.one_hot_cost(source[:1], target[:1], one_hot_side=fixed_side)


@pytest.mark.parametrize("one_hot_side", ["source", "target"])
@pytest.mark.parametrize(
    "values",
    [
        [0.0, 0.0, 0.0],
        [1e-14, 0.0, 0.0],
        [0.2, 0.8, 0.0],
        [1.0, 1e-8, 0.0],
    ],
)
def test_one_hot_cost_rejects_invalid_labels(one_hot_side, values):
    """Reject a batch if any label has invalid mass or multiple nonzero entries."""
    marginal = torch.tensor([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]])
    # In float32, [1, 1e-8, 0] keeps max == 1 and exercises count_nonzero.
    label = torch.tensor([[0.0, 1.0, 0.0], values])
    source, target = _orient(marginal, label, one_hot_side)
    with pytest.raises(ValueError, match="must be one-hot"):
        SinkhornSolver().one_hot_cost(source, target, one_hot_side=one_hot_side)


@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_one_hot_cost_rejects_trainable_label(one_hot_side):
    """Reject gradients on the fixed one-hot label for either side."""
    source = torch.tensor([[0.0, 1.0, 0.0]])
    target = source.clone()
    (source if one_hot_side == "source" else target).requires_grad_()
    with pytest.raises(ValueError, match="must not require gradients"):
        SinkhornSolver().one_hot_cost(source, target, one_hot_side=one_hot_side)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
@pytest.mark.parametrize("invalid_mass", [0.0, 1e-14, float("inf"), float("nan")])
def test_one_hot_cost_rejects_invalid_other_marginal(device, dtype, one_hot_side, invalid_mass):
    marginal = torch.tensor([[0.0, invalid_mass, 0.0]], dtype=dtype, device=device)
    label = marginal.new_tensor([[1.0, 0.0, 0.0]])
    a, b = _orient(marginal, label, one_hot_side)

    with pytest.raises(ValueError, match="finite positive mass"):
        SinkhornSolver().one_hot_cost(a, b, one_hot_side=one_hot_side)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_forward_routes_invalid_mass_to_sinkhorn(device, one_hot_side, monkeypatch):
    solver = SinkhornSolver(fixed_side=one_hot_side)
    marginal = torch.tensor(
        [
            [0.0, 5e-13, 5e-13],
            [0.0, 0.0, 0.0],
            [0.0, 1e-14, 0.0],
            [0.0, float("inf"), 0.0],
            [0.0, float("nan"), 0.0],
            [0.0, 0.0, 4.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    label = marginal.new_tensor([[7.0, 0.0, 0.0]]).expand_as(marginal)
    a, b = _orient(marginal, label, one_hot_side)
    expected_iterative = solver.data_preprocess(a[1:5], b[1:5])
    batches = []

    def record_iterations(source, target, cost_matrix):
        batches.append((source, target, cost_matrix))
        return marginal.new_tensor([11.0, 12.0, 13.0, 14.0])

    monkeypatch.setattr(solver, "_sinkhorn_distance", record_iterations)
    torch.testing.assert_close(
        solver(a, b), marginal.new_tensor([1.5, 11.0, 12.0, 13.0, 14.0, 2.0])
    )
    assert len(batches) == 1
    for actual, expected in zip(batches[0], expected_iterative):
        torch.testing.assert_close(actual, expected, equal_nan=True)

    valid = [0, 5]
    costs = solver.one_hot_cost(a[valid], b[valid], one_hot_side=one_hot_side)
    torch.testing.assert_close(costs, marginal.new_tensor([1.5, 2.0]))


def test_one_hot_cost_rejects_invalid_side():
    source = torch.tensor([[0.0, 1.0]])
    with pytest.raises(ValueError, match="one_hot_side"):
        SinkhornSolver().one_hot_cost(source, source, one_hot_side="both")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("log_space", LOG_SPACE)
@pytest.mark.parametrize("one_hot_side", ["source", "target"])
def test_one_hot_cost_matches_iterative_cost(device, log_space, one_hot_side):
    """Match iterative costs within tolerance in a numerically stable regime."""
    source, target = _orient(
        _make_positive((3, 5), device=device, seed=1631),
        torch.eye(5, device=device)[[0, 4, 2]],
        one_hot_side,
    )
    cost_matrix = _make_positive((5, 5), device=device, seed=1637).mT
    solver = SinkhornSolver(epsilon=1.5, max_iter=10, log_space=log_space)
    torch.testing.assert_close(
        solver.one_hot_cost(source, target, cost_matrix, one_hot_side=one_hot_side),
        solver._sinkhorn_distance(*solver.data_preprocess(source, target, cost_matrix)),
        rtol=1e-5,
        atol=1e-6,
    )
