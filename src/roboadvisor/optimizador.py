"""Optimizacion de portafolio con simulacion Monte Carlo, 1/N inicial y SLSQP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


class OptimizationError(ValueError):
    """Error de factibilidad, convergencia o verificacion de restricciones."""


@dataclass(frozen=True)
class VaRConstraint:
    """Restriccion parametrica opcional de Valor en Riesgo (VaR)."""

    enabled: bool = False
    horizon_days: int = 1
    confidence: float = 0.95
    max_var: float = 0.05


@dataclass(frozen=True)
class PortfolioConstraints:
    """Restricciones duras de asignacion."""

    w_min: float = 0.0
    w_max: float = 0.20
    hhi_max: float = 0.10
    sum_target: float = 1.0
    tolerance: float = 1e-8
    var_constraint: VaRConstraint = VaRConstraint()

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> PortfolioConstraints:
        var_raw = cfg.get("var_constraint") or {}
        var_c = VaRConstraint(
            enabled=bool(var_raw.get("enabled", False)),
            horizon_days=int(var_raw.get("horizon_days", 1)),
            confidence=float(var_raw.get("confidence", 0.95)),
            max_var=float(var_raw.get("max_var", 0.05)),
        )
        return cls(
            w_min=float(cfg.get("w_min", 0.0)),
            w_max=float(cfg.get("w_max", 0.20)),
            hhi_max=float(cfg.get("hhi_max", 0.10)),
            sum_target=float(cfg.get("sum_target", 1.0)),
            tolerance=float(cfg.get("tolerance", 1e-8)),
            var_constraint=var_c,
        )


@dataclass(frozen=True)
class OptimizationResult:
    """Resultado completo y auditado del optimizador."""

    valid: bool
    objective_name: str
    risk_aversion_lambda: float | None
    weights: np.ndarray | None
    objective_value: float | None
    expected_return_annual: float | None
    volatility_annual: float | None
    sharpe_annual: float | None
    hhi: float | None
    n_candidates_requested: int
    n_candidates_feasible: int
    n_slsqp_runs: int
    n_slsqp_converged: int
    solver_status: str
    rejection_reasons: tuple[str, ...]
    active_constraints: tuple[str, ...]


def compute_moments(returns: np.ndarray, trading_days: int = 252) -> tuple[np.ndarray, np.ndarray]:
    """Calcula medias y covarianzas anualizadas de retornos simples (ec. 1.1)."""
    ret = np.asarray(returns, dtype=np.float64)
    if ret.ndim != 2 or ret.shape[0] < 2 or ret.shape[1] < 1:
        raise OptimizationError("Se requieren al menos 2 retornos y 1 activo para estimar momentos.")
    if not np.all(np.isfinite(ret)):
        raise OptimizationError("La matriz de retornos contiene valores no finitos.")
    mu_annual = float(trading_days) * np.mean(ret, axis=0)
    cov_annual = float(trading_days) * np.cov(ret, rowvar=False, ddof=1)
    if cov_annual.ndim == 0:
        cov_annual = np.array([[float(cov_annual)]], dtype=np.float64)
    # Simetrizar por estabilidad numerica
    cov_annual = 0.5 * (cov_annual + cov_annual.T)
    return mu_annual, cov_annual


def check_universe_feasibility(n_assets: int, constraints: PortfolioConstraints) -> tuple[bool, list[str]]:
    """Verifica factibilidad matematica del universo antes de simular."""
    reasons: list[str] = []
    if n_assets < 1:
        reasons.append(f"n_assets={n_assets} debe ser >= 1.")
        return False, reasons
    if constraints.w_min < 0.0:
        reasons.append(f"w_min={constraints.w_min} no puede ser negativo en cartera long-only.")
    if constraints.w_min > constraints.w_max:
        reasons.append(f"w_min={constraints.w_min} supera a w_max={constraints.w_max}.")
    if n_assets * constraints.w_min > constraints.sum_target + constraints.tolerance:
        reasons.append(
            f"Suma minima factible ({n_assets * constraints.w_min:.6f}) supera sum_target={constraints.sum_target}."
        )
    if n_assets * constraints.w_max < constraints.sum_target - constraints.tolerance:
        reasons.append(
            f"Suma maxima factible ({n_assets * constraints.w_max:.6f}) es inferior a sum_target={constraints.sum_target}."
        )
    min_hhi = (constraints.sum_target ** 2) / float(n_assets)
    if min_hhi > constraints.hhi_max + constraints.tolerance:
        reasons.append(
            f"HHI minimo alcanzable ({min_hhi:.6f} = 1/{n_assets}) supera hhi_max={constraints.hhi_max}."
        )
    return len(reasons) == 0, reasons


def compute_parametric_var(
    weights: np.ndarray,
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    *,
    horizon_days: int = 1,
    confidence: float = 0.95,
    trading_days: int = 252,
) -> float:
    """VaR gaussiano positivo sobre perdida al horizonte y confianza configurados."""
    scale = float(horizon_days) / float(trading_days)
    mu_h = float(np.dot(weights, mu_annual)) * scale
    var_h = float(weights @ cov_annual @ weights) * scale
    sigma_h = math.sqrt(max(0.0, var_h))
    z = float(norm.ppf(confidence))
    return float(z * sigma_h - mu_h)


def verify_weights(
    weights: np.ndarray,
    constraints: PortfolioConstraints,
    *,
    mu_annual: np.ndarray | None = None,
    cov_annual: np.ndarray | None = None,
    trading_days: int = 252,
) -> tuple[bool, list[str], dict[str, float]]:
    """Verificacion independiente de suma, cotas, HHI y VaR opcional."""
    w = np.asarray(weights, dtype=np.float64)
    tol = constraints.tolerance
    violations: list[str] = []

    if w.ndim != 1 or w.size == 0:
        return False, ["Vector de pesos vacio o dimension invalida."], {}
    if not np.all(np.isfinite(w)):
        return False, ["Vector de pesos contiene valores no finitos (NaN/Inf)."], {}

    w_sum = float(np.sum(w))
    w_min_obs = float(np.min(w))
    w_max_obs = float(np.max(w))
    hhi = float(np.sum(w * w))

    if abs(w_sum - constraints.sum_target) > tol:
        violations.append(
            f"Suma de pesos ({w_sum:.12f}) difiere de {constraints.sum_target} por mas de {tol}."
        )
    if w_min_obs < constraints.w_min - tol:
        violations.append(f"Peso minimo ({w_min_obs:.12f}) por debajo de w_min={constraints.w_min} (tol={tol}).")
    if w_max_obs > constraints.w_max + tol:
        violations.append(f"Peso maximo ({w_max_obs:.12f}) supera w_max={constraints.w_max} (tol={tol}).")
    if hhi > constraints.hhi_max + tol:
        violations.append(f"HHI ({hhi:.12f}) supera hhi_max={constraints.hhi_max} (tol={tol}).")

    metrics: dict[str, float] = {
        "sum": w_sum,
        "w_min": w_min_obs,
        "w_max": w_max_obs,
        "hhi": hhi,
    }

    if constraints.var_constraint.enabled:
        if mu_annual is None or cov_annual is None:
            violations.append("Restriccion de VaR activa pero faltan mu_annual o cov_annual.")
        else:
            var_val = compute_parametric_var(
                w,
                mu_annual,
                cov_annual,
                horizon_days=constraints.var_constraint.horizon_days,
                confidence=constraints.var_constraint.confidence,
                trading_days=trading_days,
            )
            metrics["var_parametric"] = var_val
            if var_val > constraints.var_constraint.max_var + tol:
                violations.append(
                    f"VaR ({var_val:.8f}) supera max_var={constraints.var_constraint.max_var} (tol={tol})."
                )

    return len(violations) == 0, violations, metrics


def _evaluate_objective(
    w: np.ndarray,
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    objective: str,
    risk_free_rate: float,
    risk_aversion_lambda: float | None,
) -> tuple[bool, float, float, float, float | None, str | None]:
    r_p = float(np.dot(w, mu_annual))
    var_p = float(w @ cov_annual @ w)
    sigma_p = math.sqrt(max(0.0, var_p))

    if sigma_p <= 1e-15:
        if objective == "sharpe":
            return False, float("nan"), r_p, sigma_p, None, "Volatilidad cero: ratio de Sharpe indefinido."
        sharpe_val = None
    else:
        sharpe_val = (r_p - risk_free_rate) / sigma_p

    if objective == "sharpe":
        return True, float(sharpe_val), r_p, sigma_p, sharpe_val, None
    if objective == "utilidad":
        if risk_aversion_lambda is None:
            raise OptimizationError("El objetivo 'utilidad' requiere un valor numerico de lambda.")
        util = r_p - 0.5 * float(risk_aversion_lambda) * var_p
        return True, util, r_p, sigma_p, sharpe_val, None
    if objective == "min_vol":
        return True, -var_p, r_p, sigma_p, sharpe_val, None
    raise OptimizationError(f"Objetivo de optimizacion desconocido: {objective!r}.")


def sample_feasible_portfolios(
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    *,
    constraints: PortfolioConstraints | None = None,
    risk_free_rate: float = 0.02,
    seed: int = 12345,
    n_candidates: int = 10000,
) -> dict[str, Any]:
    """Genera carteras candidatas Monte Carlo y filtra las factibles con sus metricas riesgo-retorno."""
    if constraints is None:
        constraints = PortfolioConstraints()
    mu = np.asarray(mu_annual, dtype=np.float64)
    cov = np.asarray(cov_annual, dtype=np.float64)
    n_assets = mu.shape[0]

    rng = np.random.default_rng(seed)
    candidates = rng.dirichlet(np.ones(n_assets, dtype=np.float64), size=n_candidates) * constraints.sum_target

    tol = constraints.tolerance
    mask = (
        (np.min(candidates, axis=1) >= constraints.w_min - tol)
        & (np.max(candidates, axis=1) <= constraints.w_max + tol)
        & (np.sum(candidates * candidates, axis=1) <= constraints.hhi_max + tol)
    )
    feasible = candidates[mask]
    returns_ann = feasible @ mu
    variances_ann = np.einsum("ij,jk,ik->i", feasible, cov, feasible)
    vols_ann = np.sqrt(np.maximum(0.0, variances_ann))
    sharpes_ann = np.where(vols_ann > 1e-15, (returns_ann - risk_free_rate) / vols_ann, np.nan)
    hhis = np.sum(feasible * feasible, axis=1)

    return {
        "n_requested": int(n_candidates),
        "n_feasible": int(feasible.shape[0]),
        "weights": feasible,
        "returns_annual": returns_ann,
        "volatilities_annual": vols_ann,
        "sharpes_annual": sharpes_ann,
        "hhis": hhis,
    }


def optimize_portfolio(
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    *,
    objective: str,
    risk_free_rate: float = 0.02,
    risk_aversion_lambda: float | None = None,
    constraints: PortfolioConstraints | None = None,
    seed: int = 12345,
    n_candidates: int = 10000,
    n_refine_top: int = 8,
    slsqp_maxiter: int = 500,
    slsqp_ftol: float = 1e-10,
    trading_days: int = 252,
) -> OptimizationResult:
    """Ejecuta exploracion Monte Carlo + punto inicial 1/N + refinamiento SLSQP."""
    if constraints is None:
        constraints = PortfolioConstraints()
    mu = np.asarray(mu_annual, dtype=np.float64)
    cov = np.asarray(cov_annual, dtype=np.float64)
    n_assets = mu.shape[0]

    feasible_univ, univ_reasons = check_universe_feasibility(n_assets, constraints)
    if not feasible_univ:
        return OptimizationResult(
            valid=False,
            objective_name=objective,
            risk_aversion_lambda=risk_aversion_lambda,
            weights=None,
            objective_value=None,
            expected_return_annual=None,
            volatility_annual=None,
            sharpe_annual=None,
            hhi=None,
            n_candidates_requested=n_candidates,
            n_candidates_feasible=0,
            n_slsqp_runs=0,
            n_slsqp_converged=0,
            solver_status="infeasible_universe",
            rejection_reasons=tuple(univ_reasons),
            active_constraints=(),
        )

    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
        return OptimizationResult(
            valid=False,
            objective_name=objective,
            risk_aversion_lambda=risk_aversion_lambda,
            weights=None,
            objective_value=None,
            expected_return_annual=None,
            volatility_annual=None,
            sharpe_annual=None,
            hhi=None,
            n_candidates_requested=n_candidates,
            n_candidates_feasible=0,
            n_slsqp_runs=0,
            n_slsqp_converged=0,
            solver_status="invalid_moments",
            rejection_reasons=("Momentos anuales no finitos.",),
            active_constraints=(),
        )

    # Chequeo rapido de serie plana (varianza nula en 1/N)
    w_eq = np.full(n_assets, constraints.sum_target / float(n_assets), dtype=np.float64)
    eq_ok, _, _, eq_sigma, _, eq_reason = _evaluate_objective(
        w_eq, mu, cov, objective, risk_free_rate, risk_aversion_lambda
    )
    if objective == "sharpe" and not eq_ok:
        return OptimizationResult(
            valid=False,
            objective_name=objective,
            risk_aversion_lambda=risk_aversion_lambda,
            weights=None,
            objective_value=None,
            expected_return_annual=float(np.dot(w_eq, mu)),
            volatility_annual=eq_sigma,
            sharpe_annual=None,
            hhi=float(np.sum(w_eq * w_eq)),
            n_candidates_requested=n_candidates,
            n_candidates_feasible=0,
            n_slsqp_runs=0,
            n_slsqp_converged=0,
            solver_status="undefined_objective",
            rejection_reasons=(eq_reason or "Objetivo Sharpe indefinido por volatilidad cero.",),
            active_constraints=(),
        )

    # 1. Generacion de candidatos aleatorios en el simplex + filtro de restricciones
    mc_sample = sample_feasible_portfolios(
        mu,
        cov,
        constraints=constraints,
        risk_free_rate=risk_free_rate,
        seed=seed,
        n_candidates=n_candidates,
    )
    feasible_candidates = mc_sample["weights"]
    n_feasible = mc_sample["n_feasible"]

    # Evaluar factibles + 1/N para seleccionar puntos iniciales de SLSQP
    scored_starts: list[tuple[float, np.ndarray]] = []
    for row in feasible_candidates:
        ok, obj_val, *_ = _evaluate_objective(row, mu, cov, objective, risk_free_rate, risk_aversion_lambda)
        if ok:
            scored_starts.append((obj_val, row))
    scored_starts.sort(key=lambda item: item[0], reverse=True)

    starts: list[np.ndarray] = [w_eq]
    eq_valid, _, _ = verify_weights(w_eq, constraints, mu_annual=mu, cov_annual=cov, trading_days=trading_days)
    if not eq_valid:
        starts = []
    for _, cand in scored_starts[:n_refine_top]:
        starts.append(cand)
    if not starts:
        starts.append(w_eq)

    # 2. Refinamiento SLSQP
    bounds = [(constraints.w_min, constraints.w_max) for _ in range(n_assets)]
    slsqp_constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - constraints.sum_target)},
        {"type": "ineq", "fun": lambda w: float(constraints.hhi_max - np.sum(w * w))},
    ]
    if constraints.var_constraint.enabled:
        slsqp_constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: float(
                    constraints.var_constraint.max_var
                    - compute_parametric_var(
                        w,
                        mu,
                        cov,
                        horizon_days=constraints.var_constraint.horizon_days,
                        confidence=constraints.var_constraint.confidence,
                        trading_days=trading_days,
                    )
                ),
            }
        )

    def _neg_obj(w: np.ndarray) -> float:
        r_p = float(np.dot(w, mu))
        var_p = float(w @ cov @ w)
        if objective == "sharpe":
            sigma_p = math.sqrt(max(0.0, var_p))
            if sigma_p <= 1e-15:
                return 1e12
            return -((r_p - risk_free_rate) / sigma_p)
        if objective == "min_vol":
            return var_p
        return -(r_p - 0.5 * float(risk_aversion_lambda) * var_p)

    best_weights: np.ndarray | None = None
    best_obj = -float("inf")
    best_stats: tuple[float, float, float | None] | None = None
    n_runs = 0
    n_converged = 0
    rejection_reasons: list[str] = []

    for x0 in starts:
        n_runs += 1
        res = minimize(
            _neg_obj,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=slsqp_constraints,
            options={"maxiter": slsqp_maxiter, "ftol": slsqp_ftol},
        )
        if not res.success:
            rejection_reasons.append(f"SLSQP no convergio (status={res.status}): {res.message}")
            continue
        n_converged += 1
        w_cand = np.asarray(res.x, dtype=np.float64)
        valid_w, v_reasons, _ = verify_weights(
            w_cand, constraints, mu_annual=mu, cov_annual=cov, trading_days=trading_days
        )
        if not valid_w:
            rejection_reasons.extend(v_reasons)
            continue
        ok, obj_val, r_p, sigma_p, sharpe_val, err_msg = _evaluate_objective(
            w_cand, mu, cov, objective, risk_free_rate, risk_aversion_lambda
        )
        if not ok:
            if err_msg:
                rejection_reasons.append(err_msg)
            continue
        if obj_val > best_obj:
            best_obj = obj_val
            best_weights = w_cand
            best_stats = (r_p, sigma_p, sharpe_val)

    if best_weights is None or best_stats is None:
        return OptimizationResult(
            valid=False,
            objective_name=objective,
            risk_aversion_lambda=risk_aversion_lambda,
            weights=None,
            objective_value=None,
            expected_return_annual=None,
            volatility_annual=None,
            sharpe_annual=None,
            hhi=None,
            n_candidates_requested=n_candidates,
            n_candidates_feasible=n_feasible,
            n_slsqp_runs=n_runs,
            n_slsqp_converged=n_converged,
            solver_status="failed",
            rejection_reasons=tuple(dict.fromkeys(rejection_reasons)) or ("Ninguna corrida produjo pesos validos.",),
            active_constraints=(),
        )

    r_p, sigma_p, sharpe_val = best_stats
    hhi_val = float(np.sum(best_weights * best_weights))
    active: list[str] = []
    if abs(hhi_val - constraints.hhi_max) <= 1e-5:
        active.append("hhi_max")
    if np.any(best_weights <= constraints.w_min + 1e-6):
        active.append("w_min")
    if np.any(best_weights >= constraints.w_max - 1e-6):
        active.append("w_max")
    if constraints.var_constraint.enabled:
        var_val = compute_parametric_var(
            best_weights,
            mu,
            cov,
            horizon_days=constraints.var_constraint.horizon_days,
            confidence=constraints.var_constraint.confidence,
            trading_days=trading_days,
        )
        if abs(var_val - constraints.var_constraint.max_var) <= 1e-5:
            active.append("var_max")

    return OptimizationResult(
        valid=True,
        objective_name=objective,
        risk_aversion_lambda=risk_aversion_lambda,
        weights=best_weights,
        objective_value=best_obj,
        expected_return_annual=r_p,
        volatility_annual=sigma_p,
        sharpe_annual=sharpe_val,
        hhi=hhi_val,
        n_candidates_requested=n_candidates,
        n_candidates_feasible=n_feasible,
        n_slsqp_runs=n_runs,
        n_slsqp_converged=n_converged,
        solver_status="converged",
        rejection_reasons=tuple(dict.fromkeys(rejection_reasons)),
        active_constraints=tuple(active),
    )

