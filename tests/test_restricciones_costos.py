"""Pruebas de restricciones de cartera, fallos de solver y costos de transaccion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

import roboadvisor.optimizador as opt_mod
from roboadvisor.evaluador import compute_rebalance_cost, simulate_buy_and_hold_blocks
from roboadvisor.optimizador import (
    PortfolioConstraints,
    VaRConstraint,
    optimize_portfolio,
    sample_feasible_portfolios,
    verify_weights,
)


def test_verify_weights_rejects_invalid_allocations() -> None:
    constraints = PortfolioConstraints(w_min=0.0, w_max=0.20, hhi_max=0.10, sum_target=1.0, tolerance=1e-8)

    # Suma != 1
    w_bad_sum = np.full(15, 1.0 / 15.0)
    w_bad_sum[0] += 0.01
    ok, reasons, _ = verify_weights(w_bad_sum, constraints)
    assert not ok
    assert any("Suma" in r for r in reasons)

    # Peso > 0.20
    w_bad_max = np.array([0.25] + [0.75 / 14.0] * 14)
    ok, reasons, _ = verify_weights(w_bad_max, constraints)
    assert not ok
    assert any("Peso maximo" in r for r in reasons)

    # HHI > 0.10 (6 activos en 1/6 = 0.1667, cada uno <= 0.20)
    w_bad_hhi = np.array([1.0 / 6.0] * 6 + [0.0] * 9)
    ok, reasons, _ = verify_weights(w_bad_hhi, constraints)
    assert not ok
    assert any("HHI" in r for r in reasons)


def test_optional_var_constraint_enforcement() -> None:
    n = 15
    mu = np.full(n, 0.10)
    cov = np.eye(n) * (0.30 ** 2)
    w_eq = np.full(n, 1.0 / n)

    # VaR gaussiano 1d 95% de 1/N es ~ 1.645 * (0.30 / sqrt(15 * 252)) - 0.10/252 ~ 0.0076
    strict_c = PortfolioConstraints(
        var_constraint=VaRConstraint(enabled=True, horizon_days=1, confidence=0.95, max_var=0.001)
    )
    ok, reasons, _ = verify_weights(w_eq, strict_c, mu_annual=mu, cov_annual=cov)
    assert not ok
    assert any("VaR" in r for r in reasons)


def test_infeasible_universe_rejected_before_simulating() -> None:
    mu = np.zeros(5)
    cov = np.eye(5) * 0.04
    res = optimize_portfolio(mu, cov, objective="sharpe", constraints=PortfolioConstraints())
    assert not res.valid
    assert res.solver_status == "infeasible_universe"
    assert res.n_candidates_feasible == 0
    assert any("HHI minimo" in r for r in res.rejection_reasons)


def test_solver_convergence_failure_blocks_invalid_proposal(monkeypatch: pytest.MonkeyPatch) -> None:
    def _always_fail(*_args, **_kwargs) -> OptimizeResult:
        return OptimizeResult(x=np.full(15, 1.0 / 15.0), success=False, status=9, message="Injected failure")

    monkeypatch.setattr(opt_mod, "minimize", _always_fail)

    mu = np.linspace(0.05, 0.15, 15)
    cov = np.eye(15) * 0.04
    res = optimize_portfolio(mu, cov, objective="sharpe", n_candidates=200, n_refine_top=2)
    assert not res.valid
    assert res.weights is None
    assert res.solver_status == "failed"
    assert res.n_slsqp_converged == 0
    assert any("Injected failure" in r for r in res.rejection_reasons)


def test_costs_zero_when_unchanged_and_5bps_on_buy_sell_100() -> None:
    w_target = np.full(15, 1.0 / 15.0)
    cost_zero, turnover_zero, _ = compute_rebalance_cost(1000.0, w_target, w_target, cost_bps=5.0)
    assert cost_zero == 0.0
    assert turnover_zero == 0.0

    # Compra de 100 UM en activo 0 (+0.10 sobre 1000 UM) y venta de 100 UM en activo 1 (-0.10)
    w_prev = np.zeros(15)
    w_prev[1] = 0.50
    w_prev[2] = 0.50
    w_new = np.zeros(15)
    w_new[0] = 0.10
    w_new[1] = 0.40
    w_new[2] = 0.50
    cost_um, turnover_l1, notional = compute_rebalance_cost(1000.0, w_prev, w_new, cost_bps=5.0)
    assert math.isclose(turnover_l1, 0.20, abs_tol=1e-12)
    assert math.isclose(notional, 200.0, abs_tol=1e-12)
    assert math.isclose(cost_um, 0.10, abs_tol=1e-12)


def test_buy_and_hold_continuity_across_validation_blocks() -> None:
    # 4 retornos, 2 bloques [1,2] y [3,4], mismos pesos 1/2 cada uno en 2 activos, retorno 0 en todo
    rets = np.zeros((4, 2))
    w = np.array([0.5, 0.5])
    bt = simulate_buy_and_hold_blocks(
        rets,
        [(1, 2), (3, 4)],
        [w, w],
        initial_capital_um=1000.0,
        cost_bps=5.0,
        continuous_wealth=True,
    )
    # Apertura paga 0.50 UM; en bloque 2 los pesos ya coinciden con w, costo adicional = 0
    assert math.isclose(bt.total_cost_um, 0.50, abs_tol=1e-12)
    assert math.isclose(bt.final_wealth_um, 999.50, abs_tol=1e-12)


def test_sample_feasible_and_min_vol_objective() -> None:
    n = 15
    mu = np.linspace(0.05, 0.20, n)
    cov = np.diag(np.linspace(0.01, 0.09, n))
    constraints = PortfolioConstraints()

    cloud = sample_feasible_portfolios(mu, cov, constraints=constraints, seed=123, n_candidates=500)
    assert cloud["n_feasible"] > 0
    assert cloud["weights"].shape == (cloud["n_feasible"], n)
    assert np.all(cloud["hhis"] <= constraints.hhi_max + constraints.tolerance)

    res_min_vol = optimize_portfolio(mu, cov, objective="min_vol", constraints=constraints, n_candidates=300)
    assert res_min_vol.valid and res_min_vol.weights is not None
    w_eq = np.full(n, 1.0 / n)
    vol_eq = math.sqrt(float(w_eq @ cov @ w_eq))
    assert res_min_vol.volatility_annual <= vol_eq + 1e-9

