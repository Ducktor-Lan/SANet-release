"""
SANet
=======================================================================

This module defines a new neural architecture inspired by the
Kolmogorov–Arnold Networks (KAN) and Neural Additive Models (NAM).

The goal of SANet is to learn a separate sub‐network for every input
feature and combine their outputs additively.  Each sub-network is
constructed from fully connected layers where the usual pointwise
activation functions are replaced with trainable B–spline curves.
These spline activations are defined on adaptive grids and are learned
directly from data, giving the network the flexibility of a deep
neural network together with the interpretability of generalized
additive models.  The final model supports both regression and
binary classification tasks and can return feature importances,
shape-function evaluations and symbolic formulas for each sub-network.

Key components
--------------

* **B–spline evaluation** – The functions `B_batch`, `coef2curve` and
  `curve2coef` implement the evaluation of B–spline bases and their
  conversion to spline curves.  These routines are largely adapted
  from the original KAN source code【559974631666502†L97-L166】 but have been
  simplified for clarity.

* **BSplineLayer** – A single hidden layer consisting of a grid of
  knots, a set of spline coefficients and two scaling factors.  Given
  an input tensor `(batch, in_dim)`, this layer computes for each
  output neuron a piecewise polynomial function of the inputs using
  B–splines and adds a small residual term given by a base function
  (by default the SiLU activation).  The layer sums over input
  dimensions, which results in a weightless fully connected layer
  reminiscent of KAN layers【559974631666502†L97-L166】.

* **SANetSubnet** – A stack of `BSplineLayer`s forming a subnet
  responsible for modelling the contribution of a single feature.  A
  subnet takes only one scalar input and produces one scalar output.
  Internally it may have multiple hidden layers (each with its own
  number of units) and the final layer outputs a single scalar.

* **SANet** – The top level model that instantiates one `SANetSubnet`
  per input feature.  Each subnet is weighted by a trainable
  coefficient and the final prediction is the weighted sum of all
  subnets.  A covariance regularisation term can be added to the loss
  to penalise similarity between the outputs of different sub-networks.

* **Interpretability utilities** – Methods are provided to compute
  feature importances, evaluate shape functions (values of each subnet
  as a function of its input) and derive symbolic expressions for
  each subnet using SymPy.  The symbolic expressions approximate
  the learned functions as sums of B–spline basis functions.

Usage example
-------------

```
import torch
from sanet import SANet

# create a SANet for 3 input features with 2 hidden layers per subnet
model = SANet(num_features=3,
              hidden_units=[5, 5],  # two hidden layers with 5 units each
              num_intervals=8,       # number of B–spline intervals
              k=3,                   # cubic B–splines
              task='regression')

# training loop (regression)
optim = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = model.loss_fn  # returns appropriate loss function

for epoch in range(1000):
    optim.zero_grad()
    outputs, subnet_outputs = model(x_train)
    loss = model.compute_loss(outputs, y_train, subnet_outputs,
                              cov_lambda=0.01)
    loss.backward()
    optim.step()

# after training, examine feature importance
importance = model.feature_importances()

# get shape function data for plotting
grid, shapes = model.shape_functions(num_points=100)

# derive symbolic formulas (approximate)
formulas = model.symbolic_formulas()
```

Implementation details
----------------------

This implementation stays faithful to the KAN philosophy by
initialising each BSplineLayer with a random set of spline
coefficients and an adaptive grid over a specified range.  The number
of intervals (`num_intervals`) and the spline order (`k`) determine
the resolution and smoothness of the learned activation curves.  The
layer parameters are all learnable by default.  When `task='classification'`
the final activation uses a logistic sigmoid so that outputs are
interpreted as probabilities.  For regression tasks no additional
activation is applied.

The covariance penalty encourages different sub-networks to learn
distinct functions by penalising pairwise covariance of their outputs.
This penalty is computed on the raw sub-network outputs (before
weights and final activation) and added to the loss scaled by
`cov_lambda`.

Symbolic formulas are obtained by first sampling a dense grid of
inputs for each sub-network, evaluating the network on this grid and
then computing B–spline coefficients that best fit the sampled curve
using least squares.  The resulting coefficients are turned into a
SymPy expression via `sympy.bspline_basis`.  For deep sub-networks
this procedure yields an approximation of the overall learned function
rather than an exact formula.  Nonetheless, the resulting symbolic
expression provides insight into the shape and complexity of each
sub-network.

"""

import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sympy as sp


def B_batch(x: torch.Tensor,
            grid: torch.Tensor,
            k: int = 0,
            extend: bool = True,
            device: Optional[str] = None) -> torch.Tensor:
    """Evaluate B–spline basis functions for a batch of inputs.

    This function computes the values of B–spline basis functions of
    order ``k`` for each input in ``x`` against a given grid of knots
    ``grid``.  It returns a tensor of shape ``(batch, in_dim, G+k)`` where
    ``G = grid.shape[1] - 1 - 2*k`` is the number of spline intervals.

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of shape ``(batch, in_dim)`` containing the input
        samples.
    grid : torch.Tensor
        2D tensor of shape ``(in_dim, n_knots)`` containing the knot
        locations.  ``n_knots`` is ``num_intervals + 1 + 2*k``.
    k : int, optional
        Order of the B–splines.  ``k=0`` yields piecewise constant
        splines; ``k=1`` yields linear splines; ``k=3`` yields cubic
        splines.  Defaults to ``0``.
    extend : bool, optional
        Whether to extend the knots by repeating them ``k`` times at
        both ends.  When ``False`` no extension is performed.
    device : str, optional
        Device on which the result should reside.  If ``None`` the
        device of ``x`` is used.

    Returns
    -------
    torch.Tensor
        A 3D tensor of shape ``(batch, in_dim, G+k)`` containing the
        values of the basis functions evaluated at each input.

    Notes
    -----
    This implementation uses a recursive definition of B–splines.  It
    closely follows the implementation from the original KAN code
    【559974631666502†L97-L166】 and operates directly on PyTorch tensors.  When
    ``k>0`` the function calls itself with ``k-1`` and combines the
    results using the Cox–de Boor recursion formula.
    """
    if device is None:
        device = x.device
    # ensure proper dimensions
    # x: (batch, in_dim) -> (batch, in_dim, 1) so we can broadcast over knots
    x_exp = x.unsqueeze(dim=2)
    grid_exp = grid.unsqueeze(dim=0)  # (1, in_dim, n_knots)

    if k == 0:
        # zero order: indicator functions over intervals
        # result shape: (batch, in_dim, G+k)
        value = (x_exp >= grid_exp[:, :, :-1]) * (x_exp < grid_exp[:, :, 1:])
    else:
        # evaluate basis of order k-1
        b_km1 = B_batch(x, grid, k=k - 1, extend=extend, device=device)
        # numerator and denominator for left and right terms
        denom1 = grid_exp[:, :, k:-1] - grid_exp[:, :, :-(k + 1)]
        denom2 = grid_exp[:, :, k + 1:] - grid_exp[:, :, 1:(-k)]
        # avoid division by zero: denominators will be zero when knots coincide
        denom1 = torch.where(denom1 == 0, torch.ones_like(denom1), denom1)
        denom2 = torch.where(denom2 == 0, torch.ones_like(denom2), denom2)
        # compute weights
        left = (x_exp - grid_exp[:, :, :-(k + 1)]) / denom1
        right = (grid_exp[:, :, k + 1:] - x_exp) / denom2
        # combine
        value = left * b_km1[:, :, :-1] + right * b_km1[:, :, 1:]
    # replace NaNs arising from degenerate grids with zeros
    value = torch.nan_to_num(value)
    return value


def coef2curve(x_eval: torch.Tensor,
               grid: torch.Tensor,
               coef: torch.Tensor,
               k: int) -> torch.Tensor:
    """Convert B–spline coefficients into function values on a grid.

    Given a batch of evaluation points ``x_eval`` of shape
    ``(batch, in_dim)``, a knot grid ``grid`` of shape
    ``(in_dim, n_knots)`` and a coefficient tensor ``coef`` of shape
    ``(in_dim, out_dim, n_coef)``, this function computes the spline
    function values by multiplying the basis values with the
    coefficients.  The result has shape ``(batch, in_dim, out_dim)``.

    This routine is a thin wrapper around `B_batch` and is inspired
    by the KAN implementation【559974631666502†L97-L166】.
    """
    b_splines = B_batch(x_eval, grid, k=k)
    # Einstein summation:
    # b_splines: (batch, in_dim, n_coef)
    # coef: (in_dim, out_dim, n_coef)
    # result: (batch, in_dim, out_dim)
    # Use the original index convention: b_splines has shape (batch, in_dim, n_coef)
    # coef has shape (in_dim, out_dim, n_coef).  The einsum 'ijk,jlk->ijl'
    # performs: y[i,j,l] = sum_k b_splines[i,j,k] * coef[j,l,k].  The result
    # y_eval thus has shape (batch, in_dim, out_dim).
    y_eval = torch.einsum('ijk,jlk->ijl', b_splines, coef.to(b_splines.device))
    return y_eval


def curve2coef(x_eval: torch.Tensor,
               y_eval: torch.Tensor,
               grid: torch.Tensor,
               k: int,
               lamb: float = 1e-8) -> torch.Tensor:
    """Fit B–spline coefficients to a set of sampled function values.

    This function solves a regularised least squares problem to find
    coefficients ``c`` such that the spline function ``f(s) = \\sum_i
    c[i] B_i(s)`` approximates ``y_eval`` at the points ``x_eval``.
    It supports multi-dimensional inputs and outputs.

    Parameters
    ----------
    x_eval : torch.Tensor
        Sample input points of shape ``(batch, in_dim)``.
    y_eval : torch.Tensor
        Sample output values of shape ``(batch, in_dim, out_dim)``.
    grid : torch.Tensor
        Knot grid of shape ``(in_dim, n_knots)``.
    k : int
        B–spline order.
    lamb : float, optional
        Tikhonov regularisation parameter added to the normal
        equations.  Small positive values help stabilise the least
        squares when the basis is nearly singular.  Defaults to
        ``1e-8``.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(in_dim, out_dim, n_coef)`` containing the
        fitted coefficients.

    Notes
    -----
    When fitting the coefficients we build a block-diagonal design
    matrix using the B–spline basis and solve for the coefficients
    using the pseudo-inverse.  The result matches the shape and
    semantics of the coefficient tensor used by `coef2curve`.
    """
    batch, in_dim = x_eval.shape
    _, _, out_dim = y_eval.shape
    n_coef = grid.shape[1] - k - 1
    # build design matrix for each dimension and output
    mat = B_batch(x_eval, grid, k).permute(1, 0, 2)  # (in_dim, batch, n_coef)
    mat = mat[:, None, :, :].expand(in_dim, out_dim, batch, n_coef)
    y_eval_perm = y_eval.permute(1, 2, 0).unsqueeze(dim=3)  # (in_dim, out_dim, batch, 1)
    # solve least squares for each (in_dim, out_dim) pair
    # We use the Moore–Penrose pseudo-inverse via torch.linalg.lstsq
    # and add a small regularisation term to the normal equations.
    # mat shape: (in_dim, out_dim, batch, n_coef)
    # reshape to (in_dim*out_dim, batch, n_coef) to use lstsq
    mat_2d = mat.reshape(in_dim * out_dim, batch, n_coef)
    y_2d = y_eval_perm.reshape(in_dim * out_dim, batch, 1)
    try:
        # We use lstsq which returns a minimal norm solution.  If
        # torch.linalg.lstsq is not available in your PyTorch version
        # consider using torch.linalg.pinv instead.
        coef_flat = torch.linalg.lstsq(mat_2d, y_2d).solution[:, :, 0]
    except RuntimeError:
        # fallback to pseudo-inverse
        XtX = torch.matmul(mat_2d.transpose(1, 2), mat_2d)
        Xty = torch.matmul(mat_2d.transpose(1, 2), y_2d)
        # add regularisation
        I = torch.eye(n_coef, device=XtX.device).unsqueeze(0).expand(XtX.shape[0], -1, -1)
        coef_flat = torch.matmul(torch.linalg.pinv(XtX + lamb * I), Xty)[:, :, 0]
    coef = coef_flat.reshape(in_dim, out_dim, n_coef)
    return coef


def extend_grid(grid: torch.Tensor, k_extend: int = 0) -> torch.Tensor:
    """Extend a knot grid by repeating the first and last knots.

    In order to evaluate B–splines of order ``k`` near the boundaries
    one typically extends the grid by repeating the end points ``k``
    times【559974631666502†L97-L166】.  This function takes a grid of shape
    ``(in_dim, n_knots)`` and returns a new grid with ``2*k`` extra
    knots, ``k`` on each side.

    Parameters
    ----------
    grid : torch.Tensor
        The base grid of shape ``(in_dim, n_knots)``.
    k_extend : int, optional
        Number of knots to add on each side.  Defaults to ``0``.

    Returns
    -------
    torch.Tensor
        The extended grid of shape ``(in_dim, n_knots + 2*k_extend)``.
    """
    if k_extend <= 0:
        return grid
    # compute spacing between first two knots along last axis
    h = (grid[:, [-1]] - grid[:, [0]]) / (grid.shape[1] - 1)
    for _ in range(k_extend):
        grid = torch.cat([grid[:, [0]] - h, grid], dim=1)
        grid = torch.cat([grid, grid[:, [-1]] + h], dim=1)
    return grid


class BSplineLayer(nn.Module):
    """A weightless fully connected layer with B–spline activation functions.

    Each input dimension is connected to each output dimension via a
    trainable univariate B–spline.  The layer computes for each
    output neuron a sum of B–spline evaluations over all input
    dimensions plus a residual base function scaled by learnable
    parameters.  The result has shape ``(batch, out_dim)``.

    Parameters
    ----------
    in_dim : int
        Number of input features entering the layer.
    out_dim : int
        Number of neurons (outputs) produced by the layer.
    num : int, optional
        Number of intervals in the spline grid.  The number of knots
        will be ``num+1``.  Defaults to ``5``.
    k : int, optional
        Order of the B–splines.  ``k=3`` yields cubic splines.
        Defaults to ``3``.
    noise_scale : float, optional
        Scale of the random noise used to initialise the spline
        coefficients.  Defaults to ``0.5``.
    scale_base_mu : float, optional
        Mean of the normal distribution used to initialise the
        scaling factors for the base function.  Defaults to ``0.0``.
    scale_base_sigma : float, optional
        Standard deviation of the normal distribution used to
        initialise the scaling factors for the base function.
        Defaults to ``1.0``.
    scale_sp : float, optional
        Initial scale of the spline function.  Defaults to ``1.0``.
    base_fun : nn.Module, optional
        Residual base function ``b(x)``.  By default the SiLU
        activation is used.  Any PyTorch module that operates
        elementwise can be supplied.
    grid_range : list or tuple of length 2, optional
        Minimum and maximum values of the input domain.  The initial
        grid is uniformly spaced between these values.  Defaults to
        ``[-1, 1]``.
    sp_trainable : bool, optional
        Whether the spline scaling factors are trainable.  Defaults
        to ``True``.
    sb_trainable : bool, optional
        Whether the base scaling factors are trainable.  Defaults
        to ``True``.
    device : str, optional
        Device on which to allocate the parameters.  If ``None`` the
        default PyTorch device is used.
    """
    def __init__(self,
                 in_dim: int,
                 out_dim: int,
                 num: int = 5,
                 k: int = 3,
                 noise_scale: float = 0.5,
                 scale_base_mu: float = 0.0,
                 scale_base_sigma: float = 1.0,
                 scale_sp: float = 1.0,
                 base_fun: Optional[nn.Module] = None,
                 grid_range: Tuple[float, float] = (-1.0, 1.0),
                 sp_trainable: bool = True,
                 sb_trainable: bool = True,
                 device: Optional[str] = None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num = num
        self.k = k
        self.device = device if device is not None else torch.device('cpu')
        # initial grid: uniformly spaced in grid_range, one knot per interval
        base_grid = torch.linspace(grid_range[0], grid_range[1], steps=num + 1)[None, :].expand(in_dim, num + 1)
        # extend grid at boundaries for B–spline evaluation
        extended = extend_grid(base_grid, k_extend=k)
        self.grid = nn.Parameter(extended, requires_grad=False)
        # initialise spline coefficients with small random values
        # shape: (in_dim, out_dim, num+k)
        # random initial noise for spline coefficients, shape (num+1, in_dim, out_dim)
        noises = (torch.rand(num + 1, in_dim, out_dim) - 0.5) * noise_scale / num
        # Convert random curves into coefficients using least squares.  The
        # input ``x_train`` has shape (num+1, in_dim), and ``y_train`` has
        # shape (num+1, in_dim, out_dim).  Note that we do NOT permute
        # y_train here – it should match the signature expected by
        # curve2coef: (batch, in_dim, out_dim).
        x_train = self.grid[:, k:-k].permute(1, 0)  # (num+1, in_dim)
        y_train = noises  # (num+1, in_dim, out_dim)
        coef_init = curve2coef(x_train, y_train, self.grid, k)
        self.coef = nn.Parameter(coef_init)
        # scaling factors for base and spline functions
        self.scale_base = nn.Parameter(
            scale_base_mu / math.sqrt(in_dim) +
            scale_base_sigma * (torch.rand(in_dim, out_dim) * 2 - 1) / math.sqrt(in_dim),
            requires_grad=sb_trainable)
        self.scale_sp = nn.Parameter(
            torch.ones(in_dim, out_dim) * scale_sp / math.sqrt(in_dim),
            requires_grad=sp_trainable)
        # residual activation function
        self.base_fun = base_fun if base_fun is not None else nn.SiLU()
        # register parameters on correct device
        self.to(self.device)

        # mapping from (input_idx, output_idx) to a symbolic approximation
        # Each entry is a dict with keys ``func_name`` and ``params``.
        # If present, the B–spline and base contributions for that edge will
        # be replaced by the specified analytic function during symbolic
        # formula construction.  The analytic function is assumed to have
        # the form ``a * f(z) + b`` where ``f`` is drawn from a candidate
        # library.  Parameters ``(a, b)`` are stored under ``params``.
        self.symbolic_edges: dict[tuple[int, int], dict[str, object]] = {}

    def _clamp_to_spline_domain(self, x: torch.Tensor) -> torch.Tensor:
        """Clamp spline inputs to the layer support to avoid zeroed bases."""
        lower = self.grid[:, 0].unsqueeze(0).to(device=x.device, dtype=x.dtype)
        upper = self.grid[:, -1].unsqueeze(0).to(device=x.device, dtype=x.dtype)
        eps = torch.finfo(x.dtype).eps if x.is_floating_point() else 1e-6
        upper = torch.where(upper - lower > eps, upper - eps, upper)
        return torch.maximum(torch.minimum(x, upper), lower)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the BSplineLayer to its inputs.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, in_dim)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(batch, out_dim)``.
        """
        # evaluate residual base function b(x)
        base = self.base_fun(x)  # (batch, in_dim)
        # evaluate spline functions for each input dimension
        x_spline = self._clamp_to_spline_domain(x)
        spline_eval = coef2curve(x_spline, self.grid, self.coef, self.k)  # (batch, in_dim, out_dim)
        # combine base and spline with scaling factors
        # scale_base: (in_dim, out_dim) -> (1, in_dim, out_dim)
        # base.unsqueeze: (batch, in_dim, 1)
        term_base = self.scale_base[None, :, :] * base[:, :, None]
        term_spline = self.scale_sp[None, :, :] * spline_eval
        y = term_base + term_spline
        # sum over input dimensions (weightless fully connected)
        y = y.sum(dim=1)  # (batch, out_dim)
        return y

    # ------------------------------------------------------------------
    # Symbolic optimisation utilities
    # ------------------------------------------------------------------
    def set_symbolic_edge(self, i: int, j: int, func_name: str, params: Tuple[float, float]) -> None:
        """Manually set a symbolic approximation for the connection (i,j).

        Parameters
        ----------
        i : int
            Index of the input dimension.
        j : int
            Index of the output neuron.
        func_name : str
            Name of the analytic function in the candidate library.  This
            must correspond to a key in the library used by
            ``auto_symbolic``.
        params : tuple of float
            Parameters ``(a, b)`` such that the analytic function is
            interpreted as ``a * f(z) + b``.
        """
        self.symbolic_edges[(i, j)] = {"func_name": func_name, "params": params}

    def clear_symbolic_edges(self) -> None:
        """Remove all symbolic approximations for this layer."""
        self.symbolic_edges.clear()

    def auto_symbolic(self,
                      candidate_library: Optional[dict[str, callable]] = None,
                      x_range: Optional[Tuple[float, float]] = None,
                      num_samples: int = 200,
                      weight_simple: float = 0.1,
                      r2_threshold: float = 0.99,
                      verbose: bool = False) -> None:
        """Automatically search for analytic approximations to each edge.

        This method samples the learned function on a grid, fits a simple
        analytic function from a candidate library to the sampled values and
        decides whether to replace the B–spline representation with the
        analytic form.  The replacement is performed when the fit
        achieves an ``R^2`` above ``r2_threshold`` and the weighted
        objective (lack of fit plus complexity) is minimal.

        Parameters
        ----------
        candidate_library : dict, optional
            A mapping from function names to callables.  Each callable
            should accept a PyTorch tensor ``x`` and return a tensor of
            the same shape.  Default library includes polynomial,
            exponential, square root, hyperbolic tangent, sine and
            absolute value functions.
        x_range : tuple of float, optional
            The domain over which to sample the learned function.  If
            ``None`` the grid_range from the layer initialisation is used.
        num_samples : int, optional
            Number of sample points for least squares fitting.
        weight_simple : float, optional
            Weight applied to the complexity term when choosing between
            candidate functions.  Larger values favour simpler functions.
        r2_threshold : float, optional
            Minimum coefficient of determination required to accept a
            candidate function.  Defaults to ``0.99``.

        Notes
        -----
        The analytic approximation is assumed to have the form

        .. math::

            g(z) \\approx a \\, f(z) + b\\,,

        where ``f`` is drawn from the candidate library.  Parameters
        ``a`` and ``b`` are estimated by linear least squares on the
        sampled values.
        """
        # default candidate functions
        if candidate_library is None:
            candidate_library = {
                "x": lambda t: t,
                "x2": lambda t: t ** 2,
                "x3": lambda t: t ** 3,
                "x4": lambda t: t ** 4,
                "exp": lambda t: torch.exp(t),
                "sqrt": lambda t: torch.sqrt(torch.clamp(t - t.min() + 1e-8, min=1e-8)),
                "tanh": lambda t: torch.tanh(t),
                "sin": lambda t: torch.sin(t),
                "abs": lambda t: torch.abs(t)
            }
        # assign complexities (lower is simpler)
        complexity = {
            "x": 1,
            "x2": 2,
            "x3": 3,
            "x4": 4,
            "exp": 3,
            "sqrt": 3,
            "tanh": 3,
            "sin": 3,
            "abs": 2,
        }
        # domain for sampling
        if x_range is None:
            # determine from the grid used for this layer: assume all dims share same range
            knot_vals = self.grid[:, self.k : -self.k].detach().cpu().numpy()
            x_min = float(knot_vals.min())
            x_max = float(knot_vals.max())
            x_range = (x_min, x_max)
        # determine device from layer parameters to ensure consistency
        device = self.scale_base.device if hasattr(self, 'scale_base') else next(self.parameters()).device
        # sample points on the correct device
        xs = torch.linspace(x_range[0], x_range[1], steps=num_samples, device=device)
        # compute residual activation once
        with torch.no_grad():
            base_vals = self.base_fun(xs)  # shape (num_samples,)
        # iterate over edges
        for j in range(self.out_dim):
            if verbose:
                print(f"  Optimising layer edge: out={j}")
            for i in range(self.in_dim):
                if verbose:
                    print(f"    connection (in={i}, out={j})...")
                # evaluate learned function g(z) for this edge on xs
                sb = float(self.scale_base[i, j].detach().cpu().numpy())
                sp_scale = float(self.scale_sp[i, j].detach().cpu().numpy())
                # base contribution
                g_base = sb * base_vals
                # spline contribution: evaluate basis functions for dimension i
                # B_batch expects x shape (num_samples, 1) and grid shape (1, n_knots)
                b_vals = B_batch(xs.unsqueeze(1), self.grid[i:i+1], self.k)  # (num_samples,1,n_basis)
                coef_vec = self.coef[i, j].detach()  # (n_basis)
                # compute weighted sum of basis
                g_spline = sp_scale * torch.matmul(b_vals.squeeze(1), coef_vec)
                # learned function values
                g_true = (g_base + g_spline).detach().cpu().numpy()  # (num_samples,)
                y = g_true.reshape(-1, 1)
                # build design matrices and evaluate candidate functions
                best_candidate: Optional[str] = None
                best_params: Tuple[float, float] = (0.0, 0.0)
                best_score: float = float("inf")
                # compute total variance for R^2
                y_mean = y.mean()
                total_var = np.sum((y - y_mean) ** 2) + 1e-12
                for name, func in candidate_library.items():
                    # evaluate candidate function
                    try:
                        fx = func(xs).detach().cpu().numpy().reshape(-1, 1)
                    except Exception:
                        # skip functions that fail
                        continue
                    # build design matrix: [f(x), 1]
                    X = np.concatenate([fx, np.ones_like(fx)], axis=1)  # (num_samples, 2)
                    # solve least squares: minimize |X*[a,b] - y|
                    try:
                        coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
                    except np.linalg.LinAlgError:
                        continue
                    a, b = coeffs.flatten().tolist()
                    # predicted values
                    y_pred = X @ coeffs  # (num_samples,1)
                    # compute R^2
                    residual_var = np.sum((y - y_pred) ** 2)
                    r2 = 1.0 - residual_var / total_var
                    # compute score: combine lack of fit and complexity
                    # lower score is better
                    score = (1.0 - r2) + weight_simple * complexity.get(name, 5)
                    # check if qualifies
                    if r2 >= r2_threshold and score < best_score:
                        best_score = score
                        best_candidate = name
                        best_params = (a, b)
                # if a candidate was found, set symbolic edge
                if best_candidate is not None:
                    if verbose:
                        print(f"      replaced by {best_candidate}(x), a={best_params[0]:.3g}, b={best_params[1]:.3g}")
                    self.set_symbolic_edge(i, j, best_candidate, best_params)

    def spline_values(self, x: torch.Tensor) -> torch.Tensor:
        """Return only the spline contribution of this layer.

        This helper is used when computing symbolic formulas or shape
        functions.  It returns a tensor of shape ``(batch, out_dim)``
        containing the pure spline part (without the base function) summed
        over input dimensions.
        """
        x_spline = self._clamp_to_spline_domain(x)
        spline_eval = coef2curve(x_spline, self.grid, self.coef, self.k)  # (batch, in_dim, out_dim)
        term_spline = self.scale_sp[None, :, :] * spline_eval
        return term_spline.sum(dim=1)

    def _sympy_base_fun(self, z: sp.Symbol) -> sp.Expr:
        """Convert the PyTorch base activation to a sympy expression.

        The layer uses a residual function ``base_fun`` which acts
        elementwise on its inputs.  To symbolically represent the
        contribution from this function we map common PyTorch
        activations to their SymPy equivalents.  If the activation is
        not recognised, it defaults to the identity function.

        Parameters
        ----------
        z : sympy.Symbol
            Input symbol to the activation function.

        Returns
        -------
        sympy.Expr
            A SymPy expression representing the base activation applied
            to ``z``.
        """
        # map known PyTorch activations to SymPy
        fun = self.base_fun
        # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        if isinstance(fun, nn.SiLU):
            return z / (1 + sp.exp(-z))
        # ReLU: max(0, x)
        if isinstance(fun, nn.ReLU):
            return sp.Piecewise((0, z <= 0), (z, True))
        # Tanh
        if isinstance(fun, nn.Tanh):
            return sp.tanh(z)
        # Identity or no activation
        if isinstance(fun, nn.Identity) or fun is None:
            return z
        # Default: identity
        return z

    def symbolic_per_node(self, input_symbols: List[sp.Expr]) -> List[sp.Expr]:
        """Construct symbolic expressions for each output neuron.

        Given a list of symbolic expressions representing each input
        dimension, this method builds SymPy expressions for each
        output neuron in the current layer.  Each output is the sum
        over input dimensions of scaled base activations and scaled
        B–spline functions evaluated at the corresponding input symbol.

        Parameters
        ----------
        input_symbols : list of sympy.Expr
            Symbolic expressions representing the inputs to this layer.
            The length of the list must equal ``self.in_dim``.

        Returns
        -------
        list of sympy.Expr
            A list of expressions, one for each output neuron.
        """
        assert len(input_symbols) == self.in_dim, "Number of input symbols must match in_dim"
        # precompute knots for each input dimension
        knots_list = []
        for i in range(self.in_dim):
            # grid shape: (in_dim, n_knots)
            knots = [float(val) for val in self.grid[i].detach().cpu().numpy()]
            knots_list.append(knots)
        outputs: List[sp.Expr] = []
        # build expression for each output neuron j
        for j in range(self.out_dim):
            expr_sum = 0
            # sum over input dimensions i
            for i in range(self.in_dim):
                z = input_symbols[i]
                # Check if a symbolic approximation has been assigned for this edge.
                if (i, j) in self.symbolic_edges:
                    info = self.symbolic_edges[(i, j)]
                    func_name = info["func_name"]
                    a, b = info["params"]
                    # map function name to SymPy expression
                    if func_name == "x":
                        f_expr = z
                    elif func_name == "x2":
                        f_expr = z ** 2
                    elif func_name == "x3":
                        f_expr = z ** 3
                    elif func_name == "x4":
                        f_expr = z ** 4
                    elif func_name == "exp":
                        f_expr = sp.exp(z)
                    elif func_name == "sqrt":
                        f_expr = sp.sqrt(z - z)  # placeholder, replaced below
                    elif func_name == "tanh":
                        f_expr = sp.tanh(z)
                    elif func_name == "sin":
                        f_expr = sp.sin(z)
                    elif func_name == "abs":
                        f_expr = sp.Abs(z)
                    else:
                        # unknown function, fall back to spline
                        f_expr = None
                    # handle sqrt separately to avoid negative domain issues
                    if func_name == "sqrt":
                        # shift input by a constant such that argument is non-negative
                        # Use the minimum of knots as the origin shift
                        shift = knots_list[i][0]
                        f_expr = sp.sqrt(z - shift)
                    if f_expr is not None:
                        expr_sum += a * f_expr + b
                        continue
                    # if no symbolic match, fall back to default behaviour
                # base function contribution
                sb = float(self.scale_base[i, j].detach().cpu().numpy())
                sp_scale = float(self.scale_sp[i, j].detach().cpu().numpy())
                base_expr = sb * self._sympy_base_fun(z)
                # spline contribution: sum over coefficients
                coef_vec = self.coef[i, j].detach().cpu().numpy()
                spline_expr = 0
                for k_idx, c in enumerate(coef_vec):
                    if abs(c) < 1e-12:
                        continue
                    # convert knots list to tuple to avoid SymPy hashing issues
                    # SymPy signature: bspline_basis(degree, knots, index, x)
                    spline_expr += c * sp.bspline_basis(self.k, tuple(knots_list[i]), k_idx, z)
                spline_expr = sp_scale * spline_expr
                expr_sum += base_expr + spline_expr
            outputs.append(sp.simplify(expr_sum))
        return outputs


class SANetSubnet(nn.Module):
    """A sub-network modelling a single feature using B–spline layers.

    A subnet is a stack of ``BSplineLayer`` instances.  The first layer
    accepts a single scalar input and the final layer produces a
    single scalar output.  Hidden layers may have any number of units
    (outputs).  Between layers the outputs of the previous layer are
    used as the inputs for the next layer.  All layers operate
    independently of the other features.
    """

    def __init__(self,
                 hidden_units: List[int],
                 num_intervals: int = 5,
                 k: int = 3,
                 base_fun: Optional[nn.Module] = None,
                 grid_range: Tuple[float, float] = (-1.0, 1.0),
                 device: Optional[str] = None):
        """Initialise a SANet subnet.

        Parameters
        ----------
        hidden_units : list of int
            List specifying the number of units in each hidden layer.
            The final element must be ``1`` to produce a scalar output.
        num_intervals : int, optional
            Number of grid intervals per BSplineLayer.  Defaults to ``5``.
        k : int, optional
            Order of the B–splines.  Defaults to ``3`` (cubic).
        base_fun : nn.Module, optional
            Base activation function for all layers.  Defaults to
            ``nn.SiLU()``.
        grid_range : tuple of float, optional
            Domain of each sub-network.  Defaults to ``(-1, 1)``.
        device : str, optional
            Device for parameters and tensors.  Defaults to
            ``None``, in which case the default PyTorch device is used.
        """
        super().__init__()
        assert len(hidden_units) >= 1, "hidden_units must be a non-empty list"
        assert hidden_units[-1] == 1, "The last element of hidden_units must be 1 for scalar output"
        self.hidden_units = hidden_units
        self.num_layers = len(hidden_units)
        self.num_intervals = num_intervals
        self.k = k
        self.base_fun = base_fun if base_fun is not None else nn.SiLU()
        self.grid_range = grid_range
        self.device = device if device is not None else torch.device('cpu')
        # build layers: first layer takes 1 input
        layers: List[nn.Module] = []
        in_dim = 1
        for i, out_dim in enumerate(hidden_units):
            layer = BSplineLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                num=num_intervals,
                k=k,
                base_fun=self.base_fun,
                grid_range=grid_range,
                device=self.device
            )
            layers.append(layer)
            in_dim = out_dim  # next layer's input dim equals current out_dim
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the subnet.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, 1)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(batch, 1)``.
        """
        h = x
        for layer in self.layers:
            h = layer(h)
        return h

    def outputs_along_grid(self,
                           num_points: int = 100,
                           grid_range: Optional[Tuple[float, float]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the sub-network on a dense grid of inputs.

        This method is useful for visualising the learned shape
        functions.  It generates ``num_points`` evenly spaced inputs
        within ``grid_range`` (or the subnet's default range) and
        returns both the inputs and the corresponding outputs.

        Parameters
        ----------
        num_points : int, optional
            Number of evaluation points.  Defaults to ``100``.
        grid_range : tuple, optional
            Overrides the subnet's default ``grid_range``.  If
            ``None``, the default range is used.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            A pair ``(x_grid, y_eval)`` where ``x_grid`` is a tensor of
            shape ``(num_points, 1)`` containing the input grid and
            ``y_eval`` is a tensor of shape ``(num_points, 1)`` containing
            the subnet outputs.
        """
        if grid_range is None:
            grid_range = self.grid_range
        # determine correct device from model parameters to avoid device mismatches
        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
        # build input grid on same device as the subnet
        x_lin = torch.linspace(grid_range[0], grid_range[1], steps=num_points, device=device).unsqueeze(1)
        with torch.no_grad():
            y_vals = self.forward(x_lin)
        # return both tensors on CPU for downstream processing
        return x_lin.cpu(), y_vals.cpu()

    def symbolic_formula(self,
                         num_points: int = 200,
                         basis_intervals: int = 8) -> sp.Expr:
        """Derive a symbolic expression approximating the subnet.

        The learned sub-network may consist of several spline layers
        composed nonlinearly.  To obtain a symbolic approximation we
        sample the function densely, fit a single B–spline of order
        ``k`` with ``basis_intervals`` intervals to the samples and
        express the result in SymPy using `sympy.bspline_basis`.

        Parameters
        ----------
        num_points : int, optional
            Number of samples used to fit the approximate spline.
            Defaults to ``200``.
        basis_intervals : int, optional
            Number of intervals for the approximating spline.  Defaults
            to ``8``.

        Returns
        -------
        sympy.Expr
            A SymPy expression representing the approximated function.
        """
        # sample the learned function densely over its domain
        x_lin, y_vals = self.outputs_along_grid(num_points=num_points)
        # prepare a new grid for the approximating spline
        x_grid = torch.linspace(self.grid_range[0], self.grid_range[1], steps=basis_intervals + 1)
        # extend the grid for B–spline evaluation
        x_grid_ext = extend_grid(x_grid[None, :], k_extend=self.k)[0]  # shape: (n_knots,)
        # compute coefficients using least squares
        # x_eval: (num_points, 1), y_eval: (num_points, 1, 1) to fit 1D->1D function
        coefs = curve2coef(x_lin, y_vals.unsqueeze(1), x_grid_ext.unsqueeze(0), self.k)
        # flatten coefficient vector
        coef_vec = coefs[0, 0].detach().cpu().numpy()
        # build SymPy expression
        s = sp.symbols('s')
        knots = [float(val) for val in x_grid_ext.detach().cpu().numpy()]
        expr = 0
        for i, c in enumerate(coef_vec):
            if abs(c) < 1e-12:
                continue
            # convert knots list to tuple to avoid SymPy hashing issues; SymPy
            # signature: bspline_basis(degree, knots, index, x)
            expr += c * sp.bspline_basis(self.k, tuple(knots), i, s)
        return sp.simplify(expr)

    def symbolic_formula_nodewise(self) -> sp.Expr:
        """Derive a symbolic expression by composing per-neuron formulas.

        This method follows a layer‑by‑layer approach inspired by
        KAN's ``Symbolic_KANLayer``.  It builds symbolic expressions for
        each neuron in each layer and then composes them through the
        network.  The base activation is converted to a SymPy
        expression whenever possible.  The result is an exact (up to
        numerical parameters) formula for the entire sub-network.

        Returns
        -------
        sympy.Expr
            A SymPy expression representing the output of the subnet as
            a function of the input symbol ``s``.
        """
        # initialise input symbols: one symbol per input dimension (only 1)
        s = sp.symbols('s')
        current_symbols = [s]
        # iterate over layers
        for layer in self.layers:
            # compute symbolic expressions for each output neuron
            next_symbols = layer.symbolic_per_node(current_symbols)
            current_symbols = next_symbols
        # after final layer we expect a single output expression
        assert len(current_symbols) == 1, "Final layer should output one neuron"
        return current_symbols[0]

    # ------------------------------------------------------------------
    # Symbolic optimisation API
    # ------------------------------------------------------------------
    def auto_symbolic(self,
                      candidate_library: Optional[dict[str, callable]] = None,
                      num_samples: int = 200,
                      weight_simple: float = 0.1,
                      r2_threshold: float = 0.99,
                      verbose: bool = False) -> None:
        """Automatically search for analytic functions for all edges in this subnet.

        This method iterates over each BSplineLayer and calls its
        ``auto_symbolic`` function with the provided parameters.  It should
        be called after training when the spline parameters have
        converged.

        Parameters
        ----------
        candidate_library : dict, optional
            A dictionary mapping function names to callables.  If
            ``None``, a default library of simple functions is used.
        num_samples : int, optional
            Number of sample points for least squares fitting per edge.
        weight_simple : float, optional
            Weight applied to the complexity when ranking candidate
            functions.  Larger values favour simpler functions.
        r2_threshold : float, optional
            Minimum coefficient of determination required to accept a
            candidate function.  Defaults to ``0.99``.
        """
        for idx, layer in enumerate(self.layers):
            if verbose:
                print(f"Subnet auto_symbolic: layer {idx}")
            layer.auto_symbolic(candidate_library=candidate_library,
                                x_range=self.grid_range,
                                num_samples=num_samples,
                                weight_simple=weight_simple,
                                r2_threshold=r2_threshold,
                                verbose=verbose)

    def fix_symbolic(self,
                     layer_index: int,
                     in_index: int,
                     out_index: int,
                     func_name: str,
                     candidate_library: Optional[dict[str, callable]] = None,
                     num_samples: int = 200) -> None:
        """Manually fix a specific connection to a given analytic function.

        This method fits the specified function to the learned B–spline
        connection and stores the resulting parameters for symbolic use.
        If the function cannot be fitted, an error is raised.

        Parameters
        ----------
        layer_index : int
            Index of the layer within this subnet (0-based).
        in_index : int
            Index of the input dimension in the selected layer.
        out_index : int
            Index of the output neuron in the selected layer.
        func_name : str
            Name of the function to fit from the candidate library.
        candidate_library : dict, optional
            Mapping from names to callables.  If ``None``, uses the
            default library defined in ``BSplineLayer.auto_symbolic``.
        num_samples : int, optional
            Number of sample points used for fitting.
        """
        assert 0 <= layer_index < len(self.layers), "Invalid layer index"
        layer = self.layers[layer_index]
        # build a candidate library containing only the desired function
        if candidate_library is None:
            candidate_library = None
        else:
            # filter to the requested function
            if func_name not in candidate_library:
                raise ValueError(f"Function '{func_name}' not found in candidate library")
            candidate_library = {func_name: candidate_library[func_name]}
        # call auto_symbolic on this layer with the restricted library and no complexity penalty
        layer.auto_symbolic(candidate_library=candidate_library,
                            x_range=self.grid_range,
                            num_samples=num_samples,
                            weight_simple=0.0,
                            r2_threshold=-1.0)
        # ensure the function has been set
        info = layer.symbolic_edges.get((in_index, out_index))
        if info is None or info["func_name"] != func_name:
            raise RuntimeError(f"Could not fit function '{func_name}' for edge ({in_index},{out_index})")


class SANet(nn.Module):
    """Structured Additive Neural Network combining multiple sub-networks.

    This model holds one `SANetSubnet` per input feature.  During
    forward propagation each feature is fed to its corresponding
    subnet and the outputs are summed using feature-specific
    coefficients.  The model can be configured for regression or
    binary classification tasks.  A covariance penalty encourages the
    sub-networks to learn diverse functions.
    """

    def __init__(self,
                 num_features: int,
                 hidden_units: List[int],
                 num_intervals: int = 5,
                 k: int = 3,
                 task: str = 'regression',
                 base_fun: Optional[nn.Module] = None,
                 grid_range: Tuple[float, float] = (-1.0, 1.0),
                 device: Optional[str] = None):
        """Initialise a SANet model.

        Parameters
        ----------
        num_features : int
            Number of input features.  One subnet will be created for
            each feature.
        hidden_units : list of int
            Hidden unit configuration for each subnet.  The last
            element must be ``1`` so that each subnet outputs a
            scalar.
        num_intervals : int, optional
            Number of intervals per layer's spline grid.  Defaults to
            ``5``.
        k : int, optional
            Order of B–splines for all layers.  Defaults to ``3``.
        task : str, optional
            Either ``'regression'`` or ``'classification'``.  In
            classification mode the model applies a sigmoid to the
            summed outputs.  Defaults to ``'regression'``.
        base_fun : nn.Module, optional
            Base activation function for all layers.  Defaults to
            ``nn.SiLU()``.
        grid_range : tuple, optional
            Domain for all subnets.  Defaults to ``(-1, 1)``.
        device : str, optional
            Device for parameters.  Defaults to ``None`` (current
            default device).
        """
        super().__init__()
        assert task in ('regression', 'classification'), "task must be 'regression' or 'classification'"
        self.num_features = num_features
        self.task = task
        self.device = device if device is not None else torch.device('cpu')
        # create one subnet per feature
        self.subnets = nn.ModuleList([
            SANetSubnet(
                hidden_units=hidden_units,
                num_intervals=num_intervals,
                k=k,
                base_fun=base_fun,
                grid_range=grid_range,
                device=self.device
            ) for _ in range(num_features)
        ])
        # feature weights: scale the contribution of each subnet
        self.feature_weights = nn.Parameter(torch.ones(num_features), requires_grad=True)
        # logistic sigmoid for classification
        self.sigmoid = nn.Sigmoid()
        self.to(self.device)

    def _logits_from_subnet_outputs(self, subnet_outputs: torch.Tensor) -> torch.Tensor:
        """Combine per-feature subnet outputs into raw logits or scores."""
        weighted = subnet_outputs * self.feature_weights
        return weighted.sum(dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through all sub-networks and sum their outputs.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, num_features)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            A tuple ``(y_pred, raw_subnet_outputs)`` where ``y_pred`` is
            the final model output of shape ``(batch, 1)`` and
            ``raw_subnet_outputs`` is a tensor of shape
            ``(batch, num_features)`` containing the output of each
            subnet before weighting and final activation.
        """
        batch, in_dim = x.shape
        assert in_dim == self.num_features, f"Expected input with {self.num_features} features, got {in_dim}"
        # compute each subnet output
        sub_outputs = []
        for j in range(self.num_features):
            # pick j-th feature and reshape to (batch, 1)
            feat = x[:, j].unsqueeze(1)
            out = self.subnets[j](feat)  # (batch, 1)
            sub_outputs.append(out.squeeze(1))
        # stack: (batch, num_features)
        sub_out = torch.stack(sub_outputs, dim=1)
        y_sum = self._logits_from_subnet_outputs(sub_out)
        # apply final activation if classification
        if self.task == 'classification':
            y_pred = self.sigmoid(y_sum)
        else:
            y_pred = y_sum
        return y_pred, sub_out

    @property
    def loss_fn(self):
        """Return the appropriate loss function given the task."""
        if self.task == 'classification':
            return nn.BCELoss()
        else:
            return nn.MSELoss()

    def compute_loss(self,
                     y_pred: torch.Tensor,
                     y_true: torch.Tensor,
                     subnet_outputs: torch.Tensor,
                     cov_lambda: float = 0.0) -> torch.Tensor:
        """Compute the loss including optional covariance penalty.

        Parameters
        ----------
        y_pred : torch.Tensor
            Predictions from the model of shape ``(batch, 1)``.
        y_true : torch.Tensor
            Ground truth targets of shape ``(batch, 1)``.
        subnet_outputs : torch.Tensor
            Raw outputs of all sub-networks of shape
            ``(batch, num_features)``.
        cov_lambda : float, optional
            Weight of the covariance penalty.  If zero no penalty is
            applied.  Defaults to ``0.0``.

        Returns
        -------
        torch.Tensor
            The computed loss.
        """
        # main loss
        if self.task == 'classification':
            logits = self._logits_from_subnet_outputs(subnet_outputs)
            loss = F.binary_cross_entropy_with_logits(logits, y_true)
        else:
            loss = self.loss_fn(y_pred, y_true)
        # covariance penalty
        if cov_lambda > 0.0:
            # compute covariance matrix across features
            # centre each column
            centred = subnet_outputs - subnet_outputs.mean(dim=0, keepdim=True)
            cov = (centred.t() @ centred) / (subnet_outputs.shape[0] - 1 + 1e-9)
            # sum squared off-diagonal elements
            off_diag_mask = ~torch.eye(self.num_features, dtype=torch.bool, device=cov.device)
            cov_pen = cov[off_diag_mask].pow(2).sum()
            loss = loss + cov_lambda * cov_pen
        return loss

    def feature_importances(self) -> np.ndarray:
        """Return a normalised measure of feature importance.

        For additive models, the magnitude of the learned weights
        attached to each sub-network is a natural measure of
        importance.  This method returns the absolute value of the
        weights normalised to sum to one.  Larger values indicate
        greater influence on the final prediction.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(num_features,)`` containing the
            normalised feature importances.
        """
        with torch.no_grad():
            weights = self.feature_weights.abs().cpu().numpy()
            total = weights.sum() + 1e-12
            return (weights / total)

    def shape_functions(self,
                        num_points: int = 100) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Evaluate each sub-network over a common input grid.

        Parameters
        ----------
        num_points : int, optional
            Number of points in the evaluation grid.  Defaults to
            ``100``.

        Returns
        -------
        Tuple[np.ndarray, List[np.ndarray]]
            A tuple ``(x_grid, y_vals)`` where ``x_grid`` is a
            one-dimensional numpy array of shape ``(num_points,)`` and
            ``y_vals`` is a list of ``num_features`` numpy arrays.  Each
            element of ``y_vals`` has shape ``(num_points,)`` and
            contains the output of the corresponding subnet at the
            points in ``x_grid``.
        """
        # use the same grid for all features for comparison
        # we assume that all subnets have the same grid_range
        grid_range = self.subnets[0].grid_range
        # determine current device from model parameters
        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
        x_grid = torch.linspace(grid_range[0], grid_range[1], steps=num_points, device=device).unsqueeze(1)
        outputs = []
        for subnet in self.subnets:
            with torch.no_grad():
                y_vals = subnet(x_grid)
            outputs.append(y_vals.squeeze(1).cpu().numpy())
        return x_grid.squeeze(1).cpu().numpy(), outputs

    def symbolic_formulas(self,
                          num_points: int = 200,
                          basis_intervals: int = 8) -> List[sp.Expr]:
        """Derive symbolic expressions for each sub-network.

        Parameters
        ----------
        num_points : int, optional
            Number of samples used when fitting the approximating
            B–splines.  Defaults to ``200``.
        basis_intervals : int, optional
            Number of intervals of the approximating B–splines.
            Defaults to ``8``.

        Returns
        -------
        list of sympy.Expr
            A list of symbolic expressions, one for each subnet.  The
            expressions depend on a symbol ``s`` representing the
            input.  They approximate the functions learned by the
            subnets.
        """
        formulas = []
        for subnet in self.subnets:
            expr = subnet.symbolic_formula(num_points=num_points,
                                           basis_intervals=basis_intervals)
            formulas.append(expr)
        return formulas

    def symbolic_formulas_nodewise(self) -> List[sp.Expr]:
        """Compute layer‑wise symbolic formulas for each subnet.

        This method composes the symbolic expressions of all layers
        and neurons in each subnet, returning exact formulas (up to
        numerical parameters).  It follows the same approach as
        KAN's ``Symbolic_KANLayer`` but applied to the additive SANet
        architecture.

        Returns
        -------
        list of sympy.Expr
            A list of symbolic expressions, one per feature subnet.
        """
        return [subnet.symbolic_formula_nodewise() for subnet in self.subnets]

    # ------------------------------------------------------------------
    # Symbolic optimisation convenience methods
    # ------------------------------------------------------------------
    def auto_symbolic(self,
                      candidate_library: Optional[dict[str, callable]] = None,
                      num_samples: int = 200,
                      weight_simple: float = 0.1,
                      r2_threshold: float = 0.99,
                      verbose: bool = False) -> None:
        """Perform automatic symbolic approximation on all subnets.

        Parameters are forwarded to ``SANetSubnet.auto_symbolic``.
        """
        for idx, subnet in enumerate(self.subnets):
            if verbose:
                print(f"SANet auto_symbolic: subnet {idx}")
            subnet.auto_symbolic(candidate_library=candidate_library,
                                 num_samples=num_samples,
                                 weight_simple=weight_simple,
                                 r2_threshold=r2_threshold,
                                 verbose=verbose)

    def fix_symbolic(self,
                     feature_index: int,
                     layer_index: int,
                     in_index: int,
                     out_index: int,
                     func_name: str,
                     candidate_library: Optional[dict[str, callable]] = None,
                     num_samples: int = 200) -> None:
        """Manually fix a given connection in one subnet to an analytic function.

        This method forwards the request to the appropriate ``SANetSubnet``.

        Parameters
        ----------
        feature_index : int
            Index of the subnet corresponding to the feature.
        layer_index : int
            Index of the layer within the subnet.
        in_index : int
            Index of the input dimension within the layer.
        out_index : int
            Index of the output neuron within the layer.
        func_name : str
            Name of the desired analytic function.  Must exist in
            ``candidate_library``.
        candidate_library : dict, optional
            Mapping from function names to callables.  If ``None``, uses
            the default library.
        num_samples : int, optional
            Number of sample points used for fitting.
        """
        assert 0 <= feature_index < self.num_features, "Invalid feature index"
        subnet = self.subnets[feature_index]
        subnet.fix_symbolic(layer_index=layer_index,
                            in_index=in_index,
                            out_index=out_index,
                            func_name=func_name,
                            candidate_library=candidate_library,
                            num_samples=num_samples)

    # ------------------------------------------------------------------
    # Training, saving and loading
    # ------------------------------------------------------------------
    @staticmethod
    def set_seed(seed: int) -> None:
        """Set global random seeds for reproducibility.

        This static method seeds the Python ``random`` module, NumPy and
        PyTorch (both CPU and CUDA) to ensure that experiments are
        reproducible across runs.  It also configures PyTorch's
        deterministic mode when available.

        Parameters
        ----------
        seed : int
            The seed to use for all random number generators.
        """
        # Import locally to avoid polluting global namespace
        import random
        # Some environments may import an older version of SANet without this
        # method.  Keeping this method lightweight ensures it remains defined
        # even if imported via stale bytecode.  If you encounter
        # AttributeError when calling ``SANet.set_seed``, verify that you are
        # importing the correct ``sanet.py`` file and that your ``sys.path``
        # includes its directory.  Alternatively, manually set the seeds
        # using the same calls as below.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behaviour in PyTorch (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def save(self, filepath: str) -> None:
        """Serialize the model's parameters to disk.

        Parameters
        ----------
        filepath : str
            The path to the file where the state dictionary should be
            saved (e.g., ``'model.pth'``).
        """
        # For DataParallel models, ``state_dict()`` returns keys
        # prefixed with ``module.``.  Save the unwrapped state.
        state = self.module.state_dict() if isinstance(self, torch.nn.DataParallel) else self.state_dict()
        torch.save(state, filepath)

    @classmethod
    def load(cls, filepath: str, *args, **kwargs) -> 'SANet':
        """Load model parameters from disk and return a new instance.

        This class method constructs a new SANet instance using the
        provided arguments and keyword arguments (which must match the
        original hyperparameters), then loads the saved state
        dictionary into it.

        Parameters
        ----------
        filepath : str
            Path to the saved state dictionary.
        *args, **kwargs :
            Arguments required to initialise the model.  These must
            match the original model's constructor arguments (except
            ``device`` which can be overridden).

        Returns
        -------
        SANet
            A new SANet instance with loaded parameters.
        """
        model = cls(*args, **kwargs)
        state_dict = torch.load(filepath, map_location=kwargs.get('device', 'cpu'))
        model.load_state_dict(state_dict)
        return model

    def fit(self,
            X_train: torch.Tensor,
            y_train: torch.Tensor,
            X_val: Optional[torch.Tensor] = None,
            y_val: Optional[torch.Tensor] = None,
            lr: float = 1e-3,
            num_epochs: int = 50,
            cov_lambda: float = 0.0,
            verbose: bool = True,
            print_every: int = 5,
            device: Optional[torch.device] = None,
            batch_size: Optional[int] = None,
            patience: int = 1000,
            weight_decay: float = 0.0,
            grad_clip_norm: float = 0.0) -> List[float]:
        """Train the SANet model with optional mini-batches and early stopping."""
        import copy
        from sklearn.metrics import roc_auc_score

        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if isinstance(self, torch.nn.DataParallel):
            model = self
        elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(self)
        else:
            model = self

        model.to(device)
        X_train = X_train.to(device)
        y_train = y_train.to(device)
        if X_val is not None:
            X_val = X_val.to(device)
        if y_val is not None:
            y_val = y_val.to(device)

        train_size = X_train.shape[0]
        if train_size == 0:
            raise ValueError("X_train must contain at least one sample")
        if batch_size is None:
            batch_size = train_size
        batch_size = max(1, min(int(batch_size), train_size))
        train_loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        val_aucs: List[float] = []
        best_score = -float('inf') if self.task == 'classification' else float('inf')
        patience_counter = 0
        best_model_state = None

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            sample_count = 0

            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                y_pred, sub_out = model(X_batch)
                loss = self.compute_loss(y_pred, y_batch, sub_out, cov_lambda=cov_lambda)
                loss.backward()
                if grad_clip_norm and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
                optimizer.step()

                batch_count = X_batch.shape[0]
                epoch_loss += loss.item() * batch_count
                sample_count += batch_count

            epoch_loss = epoch_loss / max(sample_count, 1)
            current_val_metric = None
            val_auc_display = 0.0
            val_loss_display = None

            if X_val is not None and y_val is not None:
                model.eval()
                with torch.no_grad():
                    y_val_pred, _ = model(X_val)

                    if self.task == 'classification':
                        try:
                            score = roc_auc_score(
                                y_val.detach().cpu().numpy().ravel(),
                                y_val_pred.detach().cpu().numpy().ravel(),
                            )
                        except ValueError:
                            score = 0.5
                        current_val_metric = score
                        val_auc_display = score
                        val_aucs.append(score)
                    else:
                        val_loss_display = self.loss_fn(y_val_pred, y_val).item()
                        current_val_metric = val_loss_display

                improved = False
                if self.task == 'classification':
                    if current_val_metric > best_score:
                        improved = True
                else:
                    if current_val_metric < best_score:
                        improved = True

                if improved:
                    best_score = current_val_metric
                    patience_counter = 0
                    state_source = model.module if isinstance(model, torch.nn.DataParallel) else model
                    best_model_state = copy.deepcopy(state_source.state_dict())
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping triggered at epoch {epoch+1}. Best validation score: {best_score:.4f}")
                    break

            if verbose and (epoch + 1) % print_every == 0:
                msg = f"Epoch {epoch+1}/{num_epochs}, loss={epoch_loss:.4f}"
                if X_val is not None and y_val is not None:
                    if self.task == 'classification':
                        msg += f", val AUC={val_auc_display:.4f}"
                    else:
                        msg += f", val Loss={val_loss_display:.4f}"
                print(msg)

        if best_model_state is not None:
            if verbose:
                print("Restoring model weights to the best validation epoch.")
            self.load_state_dict(best_model_state)

        return val_aucs
