"""Simulacion prospectiva por block-bootstrap multivariado de cinco ruedas."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def run_forward_block_bootstrap(
    fit_returns: np.ndarray,
    weights: np.ndarray,
    *,
    initial_capital_um: float = 1000.0,
    block_size: int = 5,
    horizon_ruedas: int = 252,
    n_paths: int = 1000,
    seed: int = 98765,
    apply_opening_cost: bool = True,
    cost_bps: float = 5.0,
    return_paths: bool = False,
) -> dict[str, Any]:
    """Remuestrea bloques contiguos tomando juntas todas las columnas de retornos."""
    ret = np.asarray(fit_returns, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    t_fit, n_assets = ret.shape

    if block_size < 1 or t_fit < block_size:
        raise ValueError(
            f"Tramo de ajuste insuficiente ({t_fit} ruedas) para bloques contiguos de {block_size} ruedas."
        )
    if w.shape != (n_assets,):
        raise ValueError("Dimension de pesos incompatible con fit_returns.")
    if n_paths < 1 or horizon_ruedas < 1:
        raise ValueError("n_paths y horizon_ruedas deben ser >= 1.")

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(horizon_ruedas / block_size)
    max_start = t_fit - block_size

    invested_capital = (
        float(initial_capital_um) * (1.0 - float(cost_bps) / 10000.0)
        if apply_opening_cost
        else float(initial_capital_um)
    )

    paths = np.empty((n_paths, horizon_ruedas + 1), dtype=np.float64) if return_paths else None
    if paths is not None:
        paths[:, 0] = float(initial_capital_um)

    terminal_wealths = np.empty(n_paths, dtype=np.float64)
    for p in range(n_paths):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sampled_blocks = [ret[s : s + block_size, :] for s in starts]
        path_ret = np.vstack(sampled_blocks)[:horizon_ruedas, :]
        if paths is not None:
            cum_asset = np.cumprod(1.0 + path_ret, axis=0)
            paths[p, 1:] = invested_capital * (cum_asset @ w)
            terminal_wealths[p] = paths[p, -1]
        else:
            asset_growth = np.prod(1.0 + path_ret, axis=0)
            terminal_wealths[p] = invested_capital * float(np.dot(w, asset_growth))

    p5, p50, p95 = np.percentile(terminal_wealths, [5.0, 50.0, 95.0])
    prob_loss = float(np.mean(terminal_wealths < initial_capital_um))

    result: dict[str, Any] = {
        "seed": int(seed),
        "block_size": int(block_size),
        "horizon_ruedas": int(horizon_ruedas),
        "n_paths": int(n_paths),
        "fit_sample_returns": int(t_fit),
        "capital_inicial_um": float(initial_capital_um),
        "capital_invertido_tras_apertura_um": invested_capital,
        "apply_opening_cost": bool(apply_opening_cost),
        "cost_bps": float(cost_bps),
        "riqueza_terminal_percentil_5_um": float(p5),
        "riqueza_terminal_percentil_50_um": float(p50),
        "riqueza_terminal_percentil_95_um": float(p95),
        "riqueza_terminal_media_um": float(np.mean(terminal_wealths)),
        "probabilidad_bajo_capital_inicial": prob_loss,
    }
    if paths is not None:
        result["paths"] = paths
        result["terminal_wealths"] = terminal_wealths
    return result
