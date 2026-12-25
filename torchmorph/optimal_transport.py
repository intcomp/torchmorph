from typing import Optional

import torch
from torch import Tensor, nn

_MIN_NORMALIZATION_MASS = 1e-12


def build_cost_matrix(shape, p=2, device=None) -> Tensor:
    """Build pairwise distances between points on a spatial grid

    The grid contains ``d = prod(shape)`` points in row-major order. Flatten
    grid-shaped distributions to ``(n, d)`` before passing this matrix to
    :class:`SinkhornSolver`.

    Args:
        shape (sequence[int]): Spatial grid shape.
        p (float): Norm degree passed to :func:`torch.cdist`.
        device (torch.device or str, optional): Device for the returned matrix.

    Returns:
        torch.Tensor: Symmetric ``float32`` cost matrix with shape ``(d, d)``.

    Example:
        ```pycon
        >>> import torchmorph as tm
        >>> cost = tm.build_cost_matrix((2, 3))
        >>> cost.shape
        torch.Size([6, 6])
        >>> cost[0, 1].item()
        1.0
        ```
    """
    coords = torch.stack(
        torch.meshgrid([torch.arange(s, device=device) for s in shape], indexing="ij"), dim=-1
    )
    coords = coords.reshape(-1, len(shape)).float()
    return torch.cdist(coords, coords, p=p)


def _use_fused_kernels(t: Tensor) -> bool:
    return t.is_cuda and t.dtype == torch.float32


def _has_normalizable_mass(marginal: Tensor) -> Tensor:
    mass = marginal.detach().clamp(min=0).sum(dim=-1)
    return torch.isfinite(mass) & (mass > 0) & (mass >= _MIN_NORMALIZATION_MASS)


def _valid_mass_rows(source: Tensor, target: Tensor) -> Tensor:
    """Rows whose raw source and target both normalize without clamping."""
    return _has_normalizable_mass(source) & _has_normalizable_mass(target)


def _one_hot_rows(marginal: Tensor) -> Tensor:
    return (marginal.amax(dim=-1) == 1) & (marginal.count_nonzero(dim=-1) == 1)


def _sparse_plan(masses, points, fixed_side):
    """Place the assigned masses at the fixed points in source-to-target order."""
    batch_size, bins, support = masses.shape
    indices = points.unsqueeze(1).expand(batch_size, bins, support)
    plan = masses.new_zeros((batch_size, bins, bins)).scatter_(-1, indices, masses)
    return plan.mT if fixed_side == "source" else plan


def _one_hot_transport(marginal, label, cost_matrix, fixed_side, *, return_plan=False):
    """Assign all mass to or from the fixed point.
    label is the fixed one-hot distribution. marginal holds the masses on the other side.
    cost_matrix[i, j] is the unit cost from i to j. fixed_side names the fixed side.
    """
    indices = label.argmax(dim=-1)
    if return_plan:
        return _sparse_plan(marginal.unsqueeze(-1), indices.unsqueeze(-1), fixed_side)
    costs = (cost_matrix.mT if fixed_side == "target" else cost_matrix)[indices]
    return (marginal * costs).sum(dim=-1)


def _two_point_transport(marginal, label, cost_matrix, fixed_side, *, return_plan=False):
    """Fill the first point in order of increasing extra cost, then use the second.
    label gives the two points and their quotas. marginal holds the masses on the other side.
    cost_matrix[i, j] is the unit cost from i to j. fixed_side names the two-point side.
    """
    quotas, points = label.topk(2, dim=-1)
    costs_by_point = cost_matrix.mT if fixed_side == "target" else cost_matrix
    cost_first, cost_second = costs_by_point[points].unbind(dim=1)

    # Sort by the extra cost of choosing the first point over the second.
    order = (cost_first - cost_second).argsort(dim=-1, stable=True)
    mass_sorted = marginal.gather(-1, order)
    mass_before = torch.cat(
        (torch.zeros_like(mass_sorted[:, :1]), mass_sorted.cumsum(dim=-1)[:, :-1]), dim=-1
    )

    # Fill the first point's remaining quota and send the rest to the second.
    mass_first = torch.minimum(mass_sorted, (quotas[:, :1] - mass_before).clamp_min(0))
    mass_second = mass_sorted - mass_first
    if return_plan:
        masses_sorted = torch.stack((mass_first, mass_second), dim=-1)
        original_bins = order.unsqueeze(-1).expand_as(masses_sorted)
        masses = torch.empty_like(masses_sorted).scatter_(1, original_bins, masses_sorted)
        return _sparse_plan(masses, points, fixed_side)

    cost = mass_first * cost_first.gather(-1, order) + mass_second * cost_second.gather(-1, order)
    return cost.sum(dim=-1)


def _transpose_or_self(matrix: Tensor) -> Tensor:
    """Return the contiguous transpose, reusing the input when it is symmetric.

    Cost matrices from build_cost_matrix are always symmetric, so this
    usually saves a (d, d) copy.
    """
    return matrix if torch.equal(matrix, matrix.mT) else matrix.mT.contiguous()


_GRAPH_MIN_ITER = 100  # below this, plain launches beat the graph-capture setup cost
_GRAPH_CHUNK = 25


def _run_fused(launch, max_iter, device):
    """Run `launch(k)`, which enqueues k in-place Sinkhorn iterations, max_iter times in total.

    Long runs are launch-latency-bound (two tiny kernels per iteration), so a
    chunk of iterations is captured into a CUDA graph once and replayed. The
    iterations are fixed-point steps on ping-pong buffers, so a fallback that
    runs extra iterations is always safe.
    """
    if max_iter < _GRAPH_MIN_ITER or torch.cuda.is_current_stream_capturing():
        launch(max_iter)
        return
    try:
        with torch.cuda.device(device):
            # Warm up on a side stream (required before capture), doing the
            # first chunk of real iterations in the process.
            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                launch(_GRAPH_CHUNK)
            torch.cuda.current_stream().wait_stream(side_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(_GRAPH_CHUNK)
            for _ in range(max_iter // _GRAPH_CHUNK - 1):
                graph.replay()
            remainder = max_iter % _GRAPH_CHUNK
            if remainder:
                launch(remainder)
    except RuntimeError:
        launch(max_iter)  # graphs unavailable; extra iterations are harmless


def _scaling_iterations(a, b, cost_matrix, epsilon, max_iter, threshold):
    """Plain scaling-form Sinkhorn on (n, d) marginals; returns (log_u, log_v)."""
    K = torch.exp(-cost_matrix / epsilon)
    if _use_fused_kernels(a):
        from torchmorph import _C

        a, b = a.contiguous(), b.contiguous()
        K_T = _transpose_or_self(K)
        u = torch.ones_like(a)
        v = torch.ones_like(b)
        _run_fused(lambda k: _C.sinkhorn_fastiter(a, b, K, K_T, u, v, k), max_iter, a.device)
        return u.log(), v.log()

    u = torch.ones_like(a)
    v = torch.ones_like(b)
    for i in range(max_iter):
        u_prev = u
        u = a / (v @ K.mT + 1e-12)
        v = b / (u @ K + 1e-12)
        if threshold > 0 and i % 10 == 0:
            if (u - u_prev).abs().sum(dim=-1).max() <= threshold:
                break
    return u.log(), v.log()


def _log_iterations(a, b, cost_matrix, epsilon, max_iter, threshold):
    """Log-domain Sinkhorn on (n, d) marginals; returns (log_u, log_v)."""
    log_a, log_b = a.log(), b.log()
    if _use_fused_kernels(a):
        from torchmorph import _C

        log_a, log_b = log_a.contiguous(), log_b.contiguous()
        cost_T = _transpose_or_self(cost_matrix)
        log_u = torch.zeros_like(a)
        log_v = torch.zeros_like(b)
        _run_fused(
            lambda k: _C.sinkhorn_logiter(
                log_a, log_b, cost_matrix, cost_T, log_u, log_v, k, epsilon
            ),
            max_iter,
            a.device,
        )
        return log_u, log_v

    log_K = -cost_matrix / epsilon
    log_u = torch.zeros_like(a)
    log_v = torch.zeros_like(b)
    for i in range(max_iter):
        log_u_prev = log_u
        log_u = log_a - torch.logsumexp(log_K + log_v.unsqueeze(-2), dim=-1)
        log_v = log_b - torch.logsumexp(log_K.mT + log_u.unsqueeze(-2), dim=-1)
        if threshold > 0 and i % 10 == 0:
            if (log_u - log_u_prev).abs().sum(dim=-1).max() <= threshold:
                break
    return log_u, log_v


class _SinkhornDistance(torch.autograd.Function):
    """Transport distance <P, C> with envelope-theorem gradients.

    The backward pass returns the centered dual potentials, i.e. the exact
    gradients of the entropic OT cost w.r.t. the (normalized) marginals.
    """

    @staticmethod
    def forward(ctx, a, b, cost_matrix, epsilon, max_iter, threshold, log_space):
        iterate = _log_iterations if log_space else _scaling_iterations
        log_u, log_v = iterate(a, b, cost_matrix, epsilon, max_iter, threshold)
        plan = torch.exp(log_u.unsqueeze(-1) - cost_matrix / epsilon + log_v.unsqueeze(-2))
        distance = (plan * cost_matrix).sum(dim=(-2, -1))
        f = epsilon * log_u
        g = epsilon * log_v
        ctx.save_for_backward(f - f.mean(dim=-1, keepdim=True), g - g.mean(dim=-1, keepdim=True))
        return distance

    @staticmethod
    def backward(ctx, grad_output):
        f, g = ctx.saved_tensors
        grad = grad_output.unsqueeze(-1)
        return grad * f, grad * g, None, None, None, None, None


class SinkhornSolver(nn.Module):
    """Solve entropy-regularized balanced optimal transport

    The module accepts batches of flattened histograms and returns transport
    costs that are differentiable with respect to both marginals. CUDA
    ``float32`` inputs use fused kernels; other device and dtype combinations
    use PyTorch operations. Set ``log_space=True`` for better stability at small
    regularization values.

    By default every row uses Sinkhorn. Set ``fixed_side`` to enable exact
    transport for rows with one or two nonzero bins on the declared side.
    ``one_hot_cost`` computes the one-hot solution directly.

    Args:
        epsilon (float): Positive entropy-regularization strength.
        max_iter (int): Positive maximum number of Sinkhorn iterations.
        threshold (float): Nonnegative early-stopping tolerance checked by the
            PyTorch implementation. Fused CUDA kernels always run ``max_iter``.
        p (float): Norm used by the default one-dimensional cost matrix.
        log_space (bool): Run Sinkhorn iterations in the log domain.
        fixed_side (str, optional): Declare ``"source"``, ``"target"``, or ``"both"``
            as fixed for exact sparse routing. Declared inputs must not require
            gradients. ``None`` uses Sinkhorn for every row.

    Example:
        ```pycon
        >>> import torch
        >>> import torchmorph as tm
        >>> source = torch.tensor([[1.0, 0.0, 0.0]])
        >>> target = torch.tensor([[0.0, 0.0, 1.0]])
        >>> solver = tm.SinkhornSolver(epsilon=1.0, max_iter=200)
        >>> solver(source, target).shape
        torch.Size([1])
        ```
    """

    def __init__(
        self, epsilon=1.0, max_iter=100, threshold=0.0, p=2, log_space=False, *, fixed_side=None
    ):
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive.")
        if threshold < 0:
            raise ValueError("threshold must be non-negative.")
        if fixed_side not in (None, "source", "target", "both"):
            raise ValueError('fixed_side must be None, "source", "target", or "both".')
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.threshold = threshold
        self.p = p
        self.log_space = log_space
        self.fixed_side = fixed_side

    def extra_repr(self):
        return (
            f"epsilon={self.epsilon}, max_iter={self.max_iter}, "
            f"threshold={self.threshold}, log_space={self.log_space}, "
            f"fixed_side={self.fixed_side!r}"
        )

    def data_preprocess(
        self,
        source,
        target,
        cost_matrix: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Validate and normalize batched transport marginals

        Negative values are clamped to zero and every row is normalized to unit
        mass. These operations remain in the autograd graph. If no cost matrix
        is supplied, the ``d`` bins are treated as points on a line.

        Args:
            source (torch.Tensor): Floating-point source marginals with shape
                ``(n, d)``.
            target (torch.Tensor): Floating-point target marginals with the same
                shape as ``source``.
            cost_matrix (torch.Tensor, optional): Shared pairwise cost matrix
                with shape ``(d, d)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Normalized source,
            normalized target, and contiguous cost matrix on the source device
            and with the source dtype.

        Example:
            ```pycon
            >>> import torch
            >>> import torchmorph as tm
            >>> solver = tm.SinkhornSolver()
            >>> a, b, cost = solver.data_preprocess(
            ...     torch.tensor([[1.0, 1.0]]), torch.tensor([[3.0, 1.0]])
            ... )
            >>> a.sum().item(), b.sum().item(), cost.shape
            (1.0, 1.0, torch.Size([2, 2]))
            ```
        """
        if source.ndim != 2 or source.shape != target.shape:
            raise ValueError("source and target must be (n, d) tensors of the same shape.")
        if not source.is_floating_point():
            raise ValueError("source and target must be floating-point tensors.")
        d = source.shape[1]
        if cost_matrix is None:
            cost_matrix = build_cost_matrix((d,), self.p, source.device)
        elif cost_matrix.shape != (d, d):
            raise ValueError(
                f"cost_matrix must have shape ({d}, {d}), got {tuple(cost_matrix.shape)}."
            )
        cost_matrix = cost_matrix.to(device=source.device, dtype=source.dtype).contiguous()

        source = source.clamp(min=0)
        target = target.clamp(min=0)
        source = source / source.sum(dim=-1, keepdim=True).clamp(min=_MIN_NORMALIZATION_MASS)
        target = target / target.sum(dim=-1, keepdim=True).clamp(min=_MIN_NORMALIZATION_MASS)
        return source, target, cost_matrix

    def forward(
        self,
        source: Tensor,
        target: Tensor,
        cost_matrix: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute transport costs between corresponding marginal rows

        When fixed_side is set, rows with valid mass on both sides and one or
        two nonzero bins on a declared side use exact transport. The remaining
        rows use Sinkhorn. Exact rows support gradients through the other
        marginal and the cost matrix. Sinkhorn does not return a cost-matrix
        gradient. With gradient tracking enabled, a trainable cost matrix is
        rejected if the batch mixes exact and Sinkhorn rows.

        Args:
            source (torch.Tensor): Floating-point source marginals with shape
                ``(n, d)``.
            target (torch.Tensor): Floating-point target marginals with shape
                ``(n, d)``.
            cost_matrix (torch.Tensor, optional): Shared cost matrix with shape
                ``(d, d)``. If ``None``, uses a one-dimensional grid cost.

        Returns:
            torch.Tensor: Differentiable transport costs with shape ``(n,)``.

        Example:
            ```pycon
            >>> import torch
            >>> import torchmorph as tm
            >>> solver = tm.SinkhornSolver(max_iter=200)
            >>> solver(torch.ones(2, 4), torch.ones(2, 4)).shape
            torch.Size([2])
            ```
        """
        return self._routed_transport(source, target, cost_matrix, return_plan=False)

    def _sparse_routes(self, raw_source, raw_target, source, target):
        if self.fixed_side is None or source.numel() == 0:
            return ()

        source_fixed = self.fixed_side in ("source", "both")
        target_fixed = self.fixed_side in ("target", "both")
        if (source_fixed and raw_source.requires_grad) or (
            target_fixed and raw_target.requires_grad
        ):
            raise ValueError("Inputs declared fixed must not require gradients.")

        # Normalization can leave rows below unit mass when the denominator is clamped.
        valid_mass = _valid_mass_rows(raw_source, raw_target)

        # Only sides explicitly declared fixed can use the exact route.
        excluded = torch.full_like(valid_mass, 3, dtype=torch.long)
        source_support = source.count_nonzero(dim=-1) if source_fixed else excluded
        target_support = target.count_nonzero(dim=-1) if target_fixed else excluded
        # Prefer fewer nonzero bins, then prefer target when the support sizes match.
        # Valid rows with one nonzero bin normalize to exactly one, so they are one-hot.
        use_source = valid_mass & (source_support < target_support)
        use_target = valid_mass & (target_support <= source_support)
        return (
            (use_target & (target_support == 1), "target", _one_hot_transport),
            (use_source & (source_support == 1), "source", _one_hot_transport),
            (use_target & (target_support == 2), "target", _two_point_transport),
            (use_source & (source_support == 2), "source", _two_point_transport),
        )

    def _routed_transport(self, source, target, cost_matrix, *, return_plan):
        solve_sinkhorn = self._sinkhorn_plan if return_plan else self._sinkhorn_distance
        raw_source, raw_target = source, target
        source, target, cost_matrix = self.data_preprocess(source, target, cost_matrix)
        routes = self._sparse_routes(raw_source, raw_target, source, target)
        if not routes:
            return solve_sinkhorn(source, target, cost_matrix)

        # Group index per row (the masks are disjoint); the last group is Sinkhorn.
        # Reading the group sizes is the only host sync.
        group = source.new_full((source.shape[0],), len(routes), dtype=torch.long)
        for index, (mask, _, _) in enumerate(routes):
            group = torch.where(mask, index, group)
        counts = torch.bincount(group, minlength=len(routes) + 1).tolist()
        if counts[-1] == group.numel():
            return solve_sinkhorn(source, target, cost_matrix)
        if counts[-1] and not return_plan and torch.is_grad_enabled() and cost_matrix.requires_grad:
            raise ValueError(
                "A trainable cost_matrix is unsupported in a mixed exact/Sinkhorn batch."
            )

        out = None
        row_groups = group.argsort(stable=True).split(counts)
        for rows, route in zip(row_groups, (*routes, None)):
            if rows.numel() == 0:
                continue
            a, b = source[rows], target[rows]
            if route is None:
                result = solve_sinkhorn(a, b, cost_matrix)
            else:
                _, fixed_side, solve_sparse = route
                marginal, label = (b, a) if fixed_side == "source" else (a, b)
                result = solve_sparse(
                    marginal, label, cost_matrix, fixed_side, return_plan=return_plan
                )
            if out is None:
                out = result.new_empty((group.numel(), *result.shape[1:]))
            # Restore input order while writing each group.
            out[rows] = result
        return out

    def _sinkhorn_distance(self, source, target, cost_matrix):
        return _SinkhornDistance.apply(
            source,
            target,
            cost_matrix,
            self.epsilon,
            self.max_iter,
            self.threshold,
            self.log_space,
        )

    def one_hot_cost(
        self,
        source: Tensor,
        target: Tensor,
        cost_matrix: Optional[Tensor] = None,
        *,
        one_hot_side: str = "target",
    ) -> Tensor:
        """Closed-form balanced optimal transport with a fixed one-hot marginal.

        Takes (n, d) histograms and returns (n,) transport costs after the usual
        preprocessing. one_hot_side selects a fixed "target" or "source" label.
        A one-hot target selects a column of the cost matrix; a one-hot source
        selects a row. Each marginal must have finite positive mass of at
        least 1e-12 after clamping. Gradients flow through the other marginal
        and the costs.
        No iterations, entropy term or self-transport correction are used.
        """
        if one_hot_side not in ("source", "target"):
            raise ValueError('one_hot_side must be "source" or "target".')
        label = source if one_hot_side == "source" else target
        if label.requires_grad:
            raise ValueError("The one-hot marginal must not require gradients.")
        raw_source, raw_target = source, target
        source, target, cost_matrix = self.data_preprocess(source, target, cost_matrix)
        marginal, label = (target, source) if one_hot_side == "source" else (source, target)
        if not _one_hot_rows(label).all():
            raise ValueError("The selected marginal must be one-hot.")
        if not _valid_mass_rows(raw_source, raw_target).all():
            raise ValueError(
                "Each marginal must have finite positive mass of at least 1e-12 after clamping."
            )
        return _one_hot_transport(marginal, label, cost_matrix, one_hot_side)

    @torch.no_grad()
    def plan(
        self,
        source: Tensor,
        target: Tensor,
        cost_matrix: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute transport plans using the same per-row routing as forward

        Entry [b, i, j] is the mass sent from source bin i to target bin j.
        This method runs without gradient tracking.

        Args:
            source (torch.Tensor): Floating-point source marginals with shape
                ``(n, d)``.
            target (torch.Tensor): Floating-point target marginals with shape
                ``(n, d)``.
            cost_matrix (torch.Tensor, optional): Shared cost matrix with shape
                ``(d, d)``.

        Returns:
            torch.Tensor: Transport plans with shape ``(n, d, d)``.

        Example:
            ```pycon
            >>> import torch
            >>> import torchmorph as tm
            >>> solver = tm.SinkhornSolver(max_iter=200)
            >>> solver.plan(torch.ones(1, 3), torch.ones(1, 3)).shape
            torch.Size([1, 3, 3])
            ```
        """
        return self._routed_transport(source, target, cost_matrix, return_plan=True)

    def _sinkhorn_plan(self, source, target, cost_matrix):
        log_u, log_v = self._iterate(source, target, cost_matrix)
        return torch.exp(log_u.unsqueeze(-1) - cost_matrix / self.epsilon + log_v.unsqueeze(-2))

    @torch.no_grad()
    def potentials(
        self,
        source: Tensor,
        target: Tensor,
        cost_matrix: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute centered dual potentials for both marginals

        The potentials are the envelope-theorem gradients of the entropic
        transport cost with respect to normalized marginals. This method raises
        ValueError if any row would use an exact sparse solution in forward.
        It runs without gradient tracking.

        Args:
            source (torch.Tensor): Floating-point source marginals with shape
                ``(n, d)``.
            target (torch.Tensor): Floating-point target marginals with shape
                ``(n, d)``.
            cost_matrix (torch.Tensor, optional): Shared cost matrix with shape
                ``(d, d)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Source and target potentials,
            each with shape ``(n, d)`` and zero mean along the last axis.

        Example:
            ```pycon
            >>> import torch
            >>> import torchmorph as tm
            >>> solver = tm.SinkhornSolver(max_iter=200)
            >>> f, g = solver.potentials(torch.ones(1, 3), torch.ones(1, 3))
            >>> f.shape, g.shape
            (torch.Size([1, 3]), torch.Size([1, 3]))
            ```
        """
        raw_source, raw_target = source, target
        source, target, cost_matrix = self.data_preprocess(source, target, cost_matrix)
        routes = self._sparse_routes(raw_source, raw_target, source, target)
        if routes and torch.stack([mask for mask, _, _ in routes]).any():
            raise ValueError("potentials() is unavailable for exact sparse OT rows.")
        log_u, log_v = self._iterate(source, target, cost_matrix)
        f = self.epsilon * log_u
        g = self.epsilon * log_v
        return f - f.mean(dim=-1, keepdim=True), g - g.mean(dim=-1, keepdim=True)

    def _iterate(self, a, b, cost_matrix):
        iterate = _log_iterations if self.log_space else _scaling_iterations
        return iterate(a, b, cost_matrix, self.epsilon, self.max_iter, self.threshold)
