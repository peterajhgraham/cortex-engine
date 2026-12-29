"""Kalman-filter baseline: against a known linear-Gaussian model, and causality.

The reference decoders are written here from the textbook equations and from
the joint Gaussian of all states and counts, without the class's shortcuts.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cortex.training.baselines import KalmanFilter

D, N = 4, 9


def _truth(lag: int = 0) -> KalmanFilter:
    """A filter holding known parameters: a stable 4-state system seen by 9 neurons."""
    rng = np.random.default_rng(0)
    m = KalmanFilter(D, N, lag=lag)
    rot = np.linalg.qr(rng.normal(size=(D, D)))[0]
    A = 0.9 * rot
    W = np.diag([0.2, 0.1, 0.3, 0.15])
    mix = rng.normal(size=(N, N)) * 0.3
    values = {
        "A": A,
        "a": rng.normal(size=D) * 0.1,
        "W": W,
        "H": rng.normal(size=(N, D)),
        "h": rng.normal(size=N) + 3,
        "Q": np.eye(N) + mix @ mix.T,
    }
    cov = np.eye(D)
    for _ in range(500):  # the stationary distribution, which is what a fit estimates
        cov = A @ cov @ A.T + W
    values |= {"cov": cov, "mean": np.linalg.solve(np.eye(D) - A, values["a"])}
    for name, v in values.items():
        getattr(m, name).copy_(torch.from_numpy(v))
    return m


def _simulate(m: KalmanFilter, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(steps, D) states and (steps, N) observations; z_k is driven by x_{k + lag}."""
    p = {k: v.numpy() for k, v in m.named_buffers()}
    rng = np.random.default_rng(seed)
    x = np.empty((steps + m.lag, D))
    x[0] = rng.multivariate_normal(p["mean"], p["cov"])
    w = rng.multivariate_normal(np.zeros(D), p["W"], size=len(x))
    for k in range(1, len(x)):
        x[k] = p["A"] @ x[k - 1] + p["a"] + w[k]
    q = rng.multivariate_normal(np.zeros(N), p["Q"], size=steps)
    return x[:steps], x[m.lag :] @ p["H"].T + p["h"] + q


def _textbook(m: KalmanFilter, z: np.ndarray) -> np.ndarray:
    """Predict / update with the gain P H' (H P H' + Q)^-1 (Wu et al. 2006), lag 0."""
    p = {k: v.numpy() for k, v in m.named_buffers()}
    x, P, out = p["mean"], p["cov"], []
    for k, z_k in enumerate(z):
        if k:
            x, P = p["A"] @ x + p["a"], p["A"] @ P @ p["A"].T + p["W"]
        gain = P @ p["H"].T @ np.linalg.inv(p["H"] @ P @ p["H"].T + p["Q"])
        x = x + gain @ (z_k - p["H"] @ x - p["h"])
        P = (np.eye(D) - gain @ p["H"]) @ P
        out.append(x)
    return np.array(out)


def _joint_gaussian(m: KalmanFilter, z: np.ndarray) -> np.ndarray:
    """E[x_k | z_1..z_k] by conditioning the joint Gaussian of every state and observation."""
    p = {k: v.numpy() for k, v in m.named_buffers()}
    K = len(z) + m.lag
    mean, cov = np.zeros((K, D)), np.zeros((K, D, K, D))
    mean[0], cov[0, :, 0, :] = p["mean"], p["cov"]
    for k in range(1, K):
        mean[k] = p["A"] @ mean[k - 1] + p["a"]
        for j in range(k):
            cov[k, :, j, :] = p["A"] @ cov[k - 1, :, j, :]
            cov[j, :, k, :] = cov[k, :, j, :].T
        cov[k, :, k, :] = p["A"] @ cov[k - 1, :, k - 1, :] @ p["A"].T + p["W"]
    out = []
    for k in range(len(z)):
        seen = range(m.lag, m.lag + k + 1)  # states that drive z_1..z_k
        Czz = np.block(
            [[p["H"] @ cov[i, :, j, :] @ p["H"].T + (i == j) * p["Q"] for j in seen] for i in seen]
        )
        Cxz = np.hstack([cov[k, :, j, :] @ p["H"].T for j in seen])
        resid = np.concatenate([z[j - m.lag] - p["H"] @ mean[j] - p["h"] for j in seen])
        out.append(mean[k] + Cxz @ np.linalg.solve(Czz, resid))
    return np.array(out)


def test_filter_matches_the_textbook_recursion() -> None:
    m = _truth()
    x, z = _simulate(m, 200, seed=1)
    ours = m.filter(torch.from_numpy(z)[None])[0].numpy()
    np.testing.assert_allclose(ours, _textbook(m, z)[:, :2], atol=1e-10)
    # and it recovers the hidden states far better than the prior does
    assert np.mean((ours - x[:, :2]) ** 2) < 0.2 * np.var(x[:, :2])


@pytest.mark.parametrize("lag", [0, 1, 3])
def test_filter_is_the_conditional_mean_given_the_counts_so_far(lag: int) -> None:
    m = _truth(lag)
    _, z = _simulate(m, 10, seed=2)
    ours = m.filter(torch.from_numpy(z)[None])[0].numpy()
    np.testing.assert_allclose(ours, _joint_gaussian(m, z)[:, :2], atol=1e-9)


@pytest.mark.parametrize("lag", [0, 2])
def test_fit_recovers_the_model_from_its_own_data(lag: int) -> None:
    truth = _truth(lag)
    data = [_simulate(truth, 4000, seed=s) for s in range(20)]
    fitted = KalmanFilter(D, N, lag=lag)
    fitted.fit_closed_form((torch.from_numpy(x), torch.from_numpy(z)) for x, z in data)
    for (name, got), (_, want) in zip(fitted.named_buffers(), truth.named_buffers(), strict=True):
        assert torch.allclose(got, want, atol=0.06), name
    _, z = _simulate(truth, 100, seed=99)
    ours, ref = (m.filter(torch.from_numpy(z)[None]) for m in (fitted, truth))
    assert (ours - ref).abs().max() < 0.05


def test_no_future_count_changes_an_output() -> None:
    m = _truth(lag=2)
    _, z = _simulate(m, 30, seed=3)
    base = torch.from_numpy(z)[None]
    changed = base.clone()
    changed[:, 18:] += 5.0
    a, b = m.filter(base), m.filter(changed)
    assert torch.equal(a[:, :18], b[:, :18])
    assert not torch.allclose(a[:, 18:], b[:, 18:])


def test_shrinkage_and_square_root_counts() -> None:
    rng = np.random.default_rng(4)
    x = torch.from_numpy(rng.normal(size=(500, D)))
    z = torch.from_numpy(rng.poisson(2.0, size=(500, N)).astype(np.float32))
    full, diag, root, by_hand = (
        KalmanFilter(D, N),
        KalmanFilter(D, N, shrinkage=1.0),
        KalmanFilter(D, N, sqrt_counts=True),
        KalmanFilter(D, N),
    )
    for m in (full, diag, root):
        m.fit_closed_form([(x, z)])
    by_hand.fit_closed_form([(x, z.double().sqrt())])
    assert torch.equal(diag.Q, full.Q.diag().diag())
    assert torch.allclose(root(z[None]), by_hand(z.double().sqrt()[None]))
    with pytest.raises(ValueError):
        KalmanFilter(D, N, shrinkage=1.5)
