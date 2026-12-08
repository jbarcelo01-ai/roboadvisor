"""Evaluacion comparable de estrategias, costos de friccion y metricas de riesgo."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BlockBacktestResult:
    """Resultado de simulacion historica sobre uno o varios bloques contiguos."""

    initial_capital_um: float
    final_wealth_um: float
    daily_net_returns: np.ndarray
    wealth_series: np.ndarray
    total_turnover: float
    total_cost_um: float
    rebalance_events: tuple[dict[str, Any], ...]


def compute_trade_cost_um(traded_notional_um: float, cost_bps: float = 5.0) -> float:
    """Calcula el costo en UM sobre el importe absoluto negociado a tasa en puntos basicos."""
    if traded_notional_um < 0.0:
        raise ValueError("traded_notional_um no puede ser negativo.")
    if cost_bps < 0.0:
        raise ValueError("cost_bps no puede ser negativo.")
    return float(traded_notional_um * (cost_bps / 10000.0))


def compute_rebalance_cost(
    wealth_pre_um: float,
    prev_weights: np.ndarray | None,
    target_weights: np.ndarray,
    cost_bps: float = 5.0,
) -> tuple[float, float, float]:
    """Calcula costo en UM, rotacion L1 y monto negociado al abrir o rebalancear."""
    target = np.asarray(target_weights, dtype=np.float64)
    if prev_weights is None:
        turnover_l1 = float(np.sum(np.abs(target)))
    else:
        prev = np.asarray(prev_weights, dtype=np.float64)
        turnover_l1 = float(np.sum(np.abs(target - prev)))
    traded_notional = float(wealth_pre_um * turnover_l1)
    cost_um = compute_trade_cost_um(traded_notional, cost_bps=cost_bps)
    return cost_um, turnover_l1, traded_notional


def simulate_buy_and_hold_blocks(
    returns: np.ndarray,
    blocks: list[tuple[int, int]],
    block_weights: list[np.ndarray],
    *,
    initial_capital_um: float = 1000.0,
    cost_bps: float = 5.0,
    continuous_wealth: bool = True,
) -> BlockBacktestResult:
    """Evalua una politica con rebalanceo al inicio de cada bloque y hold dentro del bloque.

    Los indices de bloque son 1-based inclusivos sobre el arreglo de retornos.
    """
    if len(blocks) != len(block_weights):
        raise ValueError("La cantidad de bloques debe coincidir con la cantidad de vectores de pesos.")
    ret_arr = np.asarray(returns, dtype=np.float64)

    current_wealth = float(initial_capital_um)
    prev_weights: np.ndarray | None = None
    all_daily_net_returns: list[float] = []
    all_wealth_points: list[float] = []
    total_turnover = 0.0
    total_cost = 0.0
    rebalance_events: list[dict[str, Any]] = []

    for b_idx, ((start_1b, end_1b), w_target_raw) in enumerate(zip(blocks, block_weights, strict=True)):
        if start_1b < 1 or end_1b < start_1b or end_1b > ret_arr.shape[0]:
            raise ValueError(f"Bloque invalido [{start_1b}, {end_1b}] para {ret_arr.shape[0]} retornos.")
        w_target = np.asarray(w_target_raw, dtype=np.float64)

        if not continuous_wealth and b_idx > 0:
            current_wealth = float(initial_capital_um)
            prev_weights = None

        wealth_pre = current_wealth
        cost_um, turnover_l1, traded_notional = compute_rebalance_cost(
            wealth_pre, prev_weights, w_target, cost_bps=cost_bps
        )
        wealth_post = wealth_pre - cost_um
        total_turnover += turnover_l1
        total_cost += cost_um

        rebalance_events.append(
            {
                "block_index": b_idx + 1,
                "block_returns_range": [start_1b, end_1b],
                "rebalance_at_close": start_1b - 1,
                "wealth_pre_um": wealth_pre,
                "turnover_l1": turnover_l1,
                "traded_notional_um": traded_notional,
                "cost_um": cost_um,
                "wealth_post_um": wealth_post,
            }
        )

        # Posiciones iniciales tras rebalanceo al cierre (start_1b - 1)
        positions = wealth_post * w_target
        prev_day_wealth = wealth_pre

        block_slice = ret_arr[start_1b - 1 : end_1b]
        for day_ret in block_slice:
            positions = positions * (1.0 + day_ret)
            day_wealth = float(np.sum(positions))
            daily_net_ret = (day_wealth / prev_day_wealth) - 1.0
            all_daily_net_returns.append(daily_net_ret)
            all_wealth_points.append(day_wealth)
            prev_day_wealth = day_wealth

        current_wealth = prev_day_wealth
        if current_wealth > 0.0:
            prev_weights = positions / current_wealth
        else:
            prev_weights = np.zeros_like(w_target)

    return BlockBacktestResult(
        initial_capital_um=float(initial_capital_um),
        final_wealth_um=current_wealth,
        daily_net_returns=np.asarray(all_daily_net_returns, dtype=np.float64),
        wealth_series=np.asarray(all_wealth_points, dtype=np.float64),
        total_turnover=total_turnover,
        total_cost_um=total_cost,
        rebalance_events=tuple(rebalance_events),
    )


def compute_historical_var_cvar(
    daily_net_returns: np.ndarray,
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """VaR y CVaR historicos diarios sobre perdidas segun la convencion de la seccion 7.

    Ordena perdidas L_t = -R_t de mayor a menor, toma las primeras k = ceil((1 - c) * n),
    usa L_(k) como VaR y la media de las primeras k como CVaR.
    """
    ret = np.asarray(daily_net_returns, dtype=np.float64)
    n = int(ret.shape[0])
    if n < 1:
        raise ValueError("Se requiere al menos 1 observacion para VaR/CVaR historico.")
    losses_desc = np.sort(-ret)[::-1]
    alpha = 1.0 - float(confidence)
    k = max(1, min(n, int(math.ceil(alpha * n))))
    top_losses = losses_desc[:k]
    var_val = float(top_losses[-1])
    cvar_val = float(np.mean(top_losses))
    return {
        "var": var_val,
        "cvar": cvar_val,
        "confidence": float(confidence),
        "sample_size": n,
        "tail_count_k": k,
        "convention": "historical_daily_loss_descending_top_ceil_alpha_n",
    }


def compute_strategy_metrics(
    backtest: BlockBacktestResult,
    *,
    trading_days: int = 252,
    risk_free_rate: float = 0.02,
    var_confidence: float = 0.95,
) -> dict[str, Any]:
    """Calcula todas las metricas exigidas para evaluacion comparable."""
    ret = backtest.daily_net_returns
    n = int(ret.shape[0])
    w0 = backtest.initial_capital_um
    w_end = backtest.final_wealth_um
    cum_ret_net = (w_end / w0) - 1.0

    # Drawdown maximo incluyendo capital inicial antes de la primera rueda
    wealth_path = np.concatenate(([w0], backtest.wealth_series))
    running_peak = np.maximum.accumulate(wealth_path)
    drawdowns = (wealth_path / running_peak) - 1.0
    max_drawdown = float(np.min(drawdowns))

    if n < 2:
        vol_ann: float | None = None
        sharpe_net: float | None = None
        sharpe_reason: str | None = "Muestra insuficiente (n < 2) para volatilidad y Sharpe."
    else:
        vol_ann = float(np.std(ret, ddof=1) * math.sqrt(trading_days))
        mean_ann = float(np.mean(ret) * trading_days)
        if vol_ann <= 1e-15:
            sharpe_net = None
            sharpe_reason = "Volatilidad nula en la serie evaluada: ratio de Sharpe indefinido."
        else:
            sharpe_net = (mean_ann - risk_free_rate) / vol_ann
            sharpe_reason = None

    var_cvar = compute_historical_var_cvar(ret, confidence=var_confidence)

    return {
        "capital_inicial_um": w0,
        "riqueza_final_um": w_end,
        "retorno_acumulado_neto": float(cum_ret_net),
        "volatilidad_anualizada": vol_ann,
        "sharpe_neto": sharpe_net,
        "sharpe_indefinido_motivo": sharpe_reason,
        "drawdown_maximo": max_drawdown,
        "rotacion_total": float(backtest.total_turnover),
        "costos_um": float(backtest.total_cost_um),
        "costos_pct_capital_inicial": float((backtest.total_cost_um / w0) * 100.0),
        "var_95_diario": var_cvar["var"],
        "cvar_95_diario": var_cvar["cvar"],
        "var_cvar_convencion": var_cvar["convention"],
        "var_cvar_muestra_n": var_cvar["sample_size"],
        "var_cvar_cola_k": var_cvar["tail_count_k"],
        "n_ruedas_evaluadas": n,
    }

