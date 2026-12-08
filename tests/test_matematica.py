"""Pruebas matematicas de retornos, HHI, serie plana y VaR/CVaR historicos."""

from __future__ import annotations

import math

import numpy as np

from roboadvisor.evaluador import (
    BlockBacktestResult,
    compute_historical_var_cvar,
    compute_strategy_metrics,
)
from roboadvisor.optimizador import (
    PortfolioConstraints,
    compute_moments,
    optimize_portfolio,
    verify_weights,
)
from roboadvisor.simulacion import run_forward_block_bootstrap


def test_equal_weights_hhi_1_over_15() -> None:
    w = np.full(15, 1.0 / 15.0)
    ok, reasons, metrics = verify_weights(w, PortfolioConstraints())
    assert ok, reasons
    assert math.isclose(metrics["hhi"], 1.0 / 15.0, rel_tol=0.0, abs_tol=1e-12)


def test_flat_series_zero_vol_and_undefined_sharpe() -> None:
    # Serie plana: retornos diarios iguales a cero
    flat_returns = np.zeros((30, 15), dtype=np.float64)
    mu, cov = compute_moments(flat_returns, trading_days=252)
    assert np.allclose(mu, 0.0)
    assert np.allclose(cov, 0.0)

    opt_res = optimize_portfolio(mu, cov, objective="sharpe", risk_free_rate=0.02)
    assert not opt_res.valid
    assert opt_res.sharpe_annual is None
    assert opt_res.solver_status == "undefined_objective"
    assert any("Sharpe indefinido" in r for r in opt_res.rejection_reasons)

    bt = BlockBacktestResult(
        initial_capital_um=1000.0,
        final_wealth_um=1000.0,
        daily_net_returns=np.zeros(30, dtype=np.float64),
        wealth_series=np.full(30, 1000.0, dtype=np.float64),
        total_turnover=0.0,
        total_cost_um=0.0,
        rebalance_events=(),
    )
    metrics = compute_strategy_metrics(bt)
    assert metrics["volatilidad_anualizada"] == 0.0
    assert metrics["sharpe_neto"] is None
    assert "indefinido" in metrics["sharpe_indefinido_motivo"].lower()


def test_historical_var_cvar_hand_calculated_case() -> None:
    # 25 retornos diarios: perdidas maximas son 0.10 y 0.06; ceil(0.05 * 25) = 2
    losses = np.array([0.10, 0.06, 0.03, 0.02, 0.01] + [0.0] * 20, dtype=np.float64)
    returns = -losses
    res = compute_historical_var_cvar(returns, confidence=0.95)
    assert res["sample_size"] == 25
    assert res["tail_count_k"] == 2
    assert math.isclose(res["var"], 0.06, abs_tol=1e-12)
    assert math.isclose(res["cvar"], 0.08, abs_tol=1e-12)


def test_small_hand_calculated_portfolio_metrics() -> None:
    # 4 dias, capital 1000 -> 1100 (+10%), 990 (-10%), 990 (0%), 1089 (+10%)
    daily_rets = np.array([0.10, -0.10, 0.0, 0.10], dtype=np.float64)
    wealth = np.array([1100.0, 990.0, 990.0, 1089.0], dtype=np.float64)
    bt = BlockBacktestResult(
        initial_capital_um=1000.0,
        final_wealth_um=1089.0,
        daily_net_returns=daily_rets,
        wealth_series=wealth,
        total_turnover=1.0,
        total_cost_um=0.50,
        rebalance_events=(),
    )
    metrics = compute_strategy_metrics(bt, trading_days=252, risk_free_rate=0.02, var_confidence=0.95)
    assert math.isclose(metrics["retorno_acumulado_neto"], 0.089, abs_tol=1e-12)
    # Peak 1100 -> 990 => drawdown = -0.10
    assert math.isclose(metrics["drawdown_maximo"], -0.10, abs_tol=1e-12)
    expected_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(252))
    assert math.isclose(metrics["volatilidad_anualizada"], expected_vol, abs_tol=1e-12)
    expected_sharpe = (float(np.mean(daily_rets) * 252) - 0.02) / expected_vol
    assert math.isclose(metrics["sharpe_neto"], expected_sharpe, abs_tol=1e-12)


def test_forward_bootstrap_return_paths_matches_summary() -> None:
    rng = np.random.default_rng(7)
    fit_ret = rng.normal(0.0005, 0.01, size=(100, 5))
    w = np.full(5, 0.2)
    res_summary = run_forward_block_bootstrap(fit_ret, w, block_size=5, horizon_ruedas=30, n_paths=50, seed=11)
    res_paths = run_forward_block_bootstrap(
        fit_ret, w, block_size=5, horizon_ruedas=30, n_paths=50, seed=11, return_paths=True
    )
    assert res_paths["paths"].shape == (50, 31)
    assert math.isclose(res_summary["riqueza_terminal_percentil_50_um"], res_paths["riqueza_terminal_percentil_50_um"], abs_tol=1e-12)
    assert math.isclose(res_summary["riqueza_terminal_media_um"], res_paths["riqueza_terminal_media_um"], abs_tol=1e-12)
