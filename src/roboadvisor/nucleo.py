"""Nucleo del robo-advisor: entrenamiento, validacion temporal y evaluacion fuera de muestra.

Este modulo recibe el archivo LAS como unica entrada de observaciones y no importa el generador.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from roboadvisor import __version__
from roboadvisor.evaluador import compute_strategy_metrics, simulate_buy_and_hold_blocks
from roboadvisor.las import derive_simple_returns, read_las
from roboadvisor.optimizador import (
    OptimizationError,
    OptimizationResult,
    PortfolioConstraints,
    compute_moments,
    optimize_portfolio,
    verify_weights,
)
from roboadvisor.simulacion import run_forward_block_bootstrap


class CoreConfigError(ValueError):
    """Error de configuracion o protocolo temporal en el nucleo."""


class InsufficientDataError(ValueError):
    """Muestra insuficiente en el archivo LAS para los cortes configurados."""


class ModelSelectionError(RuntimeError):
    """Fallo explicito cuando ninguna configuracion candidata es evaluable."""


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_out_", suffix=path.suffix or ".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _write_text_atomic(path, serialized)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_temporal_protocol(proto: dict[str, Any], available_returns: int) -> dict[str, Any]:
    initial_fit_end = int(proto["initial_fit_end"])
    val_blocks = [(int(b[0]), int(b[1])) for b in proto["validation_blocks"]]
    final_fit_end = int(proto["final_fit_end"])
    test_block = (int(proto["test_block"][0]), int(proto["test_block"][1]))

    if initial_fit_end < 2:
        raise CoreConfigError(f"initial_fit_end={initial_fit_end} debe ser >= 2.")
    if not val_blocks:
        raise CoreConfigError("Debe configurarse al menos un bloque de validacion.")

    prev_end = initial_fit_end
    for idx, (b_start, b_end) in enumerate(val_blocks):
        if b_start <= prev_end:
            raise CoreConfigError(
                f"Bloque de validacion {idx + 1} ([{b_start}, {b_end}]) debe iniciar despues del corte previo ({prev_end})."
            )
        if b_end < b_start:
            raise CoreConfigError(f"Bloque de validacion {idx + 1} invalido: fin ({b_end}) < inicio ({b_start}).")
        prev_end = b_end

    if final_fit_end < prev_end:
        raise CoreConfigError(
            f"final_fit_end ({final_fit_end}) no puede ser menor al fin de validacion ({prev_end})."
        )
    if test_block[0] <= final_fit_end or test_block[1] < test_block[0]:
        raise CoreConfigError(
            f"test_block {list(test_block)} debe ser posterior a final_fit_end ({final_fit_end}) y creciente."
        )

    required_returns = test_block[1]
    required_closes = required_returns + 1
    if available_returns < required_returns:
        raise InsufficientDataError(
            f"Muestra insuficiente en archivo LAS: se requieren {required_returns} retornos "
            f"({required_closes} ruedas de cierre) para completar hasta test_block={list(test_block)}, "
            f"pero el archivo contiene {available_returns} retornos ({available_returns + 1} cierres)."
        )

    return {
        "initial_fit_end": initial_fit_end,
        "validation_blocks": val_blocks,
        "final_fit_end": final_fit_end,
        "test_block": test_block,
        "required_returns": required_returns,
        "required_closes": required_closes,
    }


def _opt_result_to_dict(res: OptimizationResult, asset_names: tuple[str, ...]) -> dict[str, Any]:
    weights_map = (
        {name: float(val) for name, val in zip(asset_names, res.weights, strict=True)}
        if res.weights is not None
        else None
    )
    return {
        "valid": res.valid,
        "objective_name": res.objective_name,
        "risk_aversion_lambda": res.risk_aversion_lambda,
        "objective_value": res.objective_value,
        "expected_return_annual": res.expected_return_annual,
        "volatility_annual": res.volatility_annual,
        "sharpe_annual": res.sharpe_annual,
        "hhi": res.hhi,
        "n_candidates_requested": res.n_candidates_requested,
        "n_candidates_feasible": res.n_candidates_feasible,
        "n_slsqp_runs": res.n_slsqp_runs,
        "n_slsqp_converged": res.n_slsqp_converged,
        "solver_status": res.solver_status,
        "rejection_reasons": list(res.rejection_reasons),
        "active_constraints": list(res.active_constraints),
        "weights": weights_map,
    }


def load_model_state(state_path: str | Path) -> dict[str, Any]:
    """Carga un estado de modelo guardado desde JSON."""
    return json.loads(Path(state_path).read_text(encoding="utf-8"))


def reproduce_allocation_from_state(state: dict[str, Any]) -> np.ndarray:
    """Reproduce y verifica los pesos a partir de los estimadores y restricciones guardados."""
    asset_order = tuple(state["asset_order"])
    mu_annual = np.array([state["estimators"]["mu_annual"][a] for a in asset_order], dtype=np.float64)
    cov_annual = np.asarray(state["estimators"]["cov_annual"], dtype=np.float64)
    constraints = PortfolioConstraints.from_dict(state["constraints"])
    opt_cfg = state["optimizer"]

    recomputed = optimize_portfolio(
        mu_annual,
        cov_annual,
        objective=state["objective"],
        risk_free_rate=float(state["risk_free_rate_annual"]),
        risk_aversion_lambda=state.get("lambda"),
        constraints=constraints,
        seed=int(opt_cfg["seed"]),
        n_candidates=int(opt_cfg["n_candidates"]),
        n_refine_top=int(opt_cfg["n_refine_top"]),
        slsqp_maxiter=int(opt_cfg["slsqp_maxiter"]),
        slsqp_ftol=float(opt_cfg["slsqp_ftol"]),
        trading_days=int(state["trading_days_per_year"]),
    )
    if not recomputed.valid or recomputed.weights is None:
        raise OptimizationError(
            f"No fue posible reproducir una asignacion valida desde estado guardado: {recomputed.rejection_reasons}"
        )
    ok, reasons, _ = verify_weights(
        recomputed.weights,
        constraints,
        mu_annual=mu_annual,
        cov_annual=cov_annual,
        trading_days=int(state["trading_days_per_year"]),
    )
    if not ok:
        raise OptimizationError(f"Pesos reproducidos violan restricciones: {reasons}")
    return recomputed.weights


def _build_report_markdown(
    *,
    las_path: Path,
    las_sha256: str,
    n_closes: int,
    n_returns: int,
    n_assets: int,
    protocol: dict[str, Any],
    selected_candidate: dict[str, Any],
    validation_summary: list[dict[str, Any]],
    validation_equal_metrics: dict[str, Any],
    test_model_metrics: dict[str, Any],
    test_equal_metrics: dict[str, Any],
    forward_sim: dict[str, Any],
    final_weights: dict[str, float],
) -> str:
    def _fmt_pct(v: float | None) -> str:
        return "N/D" if v is None else f"{v * 100.0:.2f}%"

    def _fmt_num(v: float | None, dec: int = 4) -> str:
        return "N/D" if v is None else f"{v:.{dec}f}"

    val_rows = []
    for item in validation_summary:
        m = item["metrics"]
        val_rows.append(
            f"| {item['name']} | {item['status']} | {_fmt_num(m.get('sharpe_neto'))} | "
            f"{_fmt_pct(m.get('retorno_acumulado_neto'))} | {_fmt_pct(m.get('volatilidad_anualizada'))} | "
            f"{_fmt_num(m.get('rotacion_total'))} | {_fmt_num(m.get('costos_um'), 2)} |"
        )
    val_rows.append(
        f"| equiponderada_1_N (referencia) | ok | {_fmt_num(validation_equal_metrics.get('sharpe_neto'))} | "
        f"{_fmt_pct(validation_equal_metrics.get('retorno_acumulado_neto'))} | "
        f"{_fmt_pct(validation_equal_metrics.get('volatilidad_anualizada'))} | "
        f"{_fmt_num(validation_equal_metrics.get('rotacion_total'))} | "
        f"{_fmt_num(validation_equal_metrics.get('costos_um'), 2)} |"
    )

    weight_rows = "\n".join(f"| {k} | {v * 100.0:.2f}% |" for k, v in final_weights.items())
    val_blocks_str = ", ".join(f"{b[0]}-{b[1]}" for b in protocol["validation_blocks"])
    test_range = f"{protocol['test_block'][0]}-{protocol['test_block'][1]}"

    return (
        "# Informe de Evaluacion Fuera de Muestra — Robo-Advisor Monte Carlo\n\n"
        "> **Advertencia de origen sintetico y alcance:** Los datos evaluados provienen de una "
        "trayectoria sintetica generada segun el contrato LAS 2.0 financiero v1. No corresponden "
        "a precios ni operaciones reales de mercado; todas las conclusiones estan estrictamente "
        "limitadas a este experimento reproducible.\n\n"
        "## 1. Identificacion de Entrada y Protocolo Temporal\n\n"
        f"- **Archivo LAS de entrada:** `{las_path.name}` (`SHA-256`: `{las_sha256}`)\n"
        f"- **Dimensiones observadas:** {n_closes} ruedas de cierre ({n_returns} retornos simples), {n_assets} activos.\n"
        f"- **Primer ajuste:** retornos `1-{protocol['initial_fit_end']}`\n"
        f"- **Validacion expansiva:** bloques `{val_blocks_str}` (riqueza continua entre bloques, costos 5 pb)\n"
        f"- **Reajuste final congelado:** retornos `1-{protocol['final_fit_end']}`\n"
        f"- **Bloque de prueba final reservado:** retornos `{test_range}` (evaluado una sola vez, reinicio a 1.000 UM)\n\n"
        "## 2. Seleccion de Configuracion en Validacion\n\n"
        "| Candidato | Estado | Sharpe neto | Retorno acum. neto | Volatilidad anual | Rotacion total | Costos (UM) |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(val_rows)
        + "\n\n"
        f"**Modelo seleccionado:** `{selected_candidate['name']}` "
        f"(objetivo=`{selected_candidate['objective']}`, lambda=`{selected_candidate['lambda']}`).\n\n"
        "## 3. Evaluacion Fuera de Muestra (Bloque Reservado vs Cartera Equiponderada 1/N)\n\n"
        f"Periodo evaluado: retornos `{test_range}` (`n = {test_model_metrics['n_ruedas_evaluadas']}` ruedas). "
        "Ambas estrategias inician con 1.000,00 UM al cierre inmediatamente anterior a la primera rueda "
        "evaluada y aplican 5 pb sobre el importe absoluto negociado.\n\n"
        "| Metrica | Modelo Seleccionado | Cartera Equiponderada (1/N) |\n"
        "| :--- | ---: | ---: |\n"
        f"| Riqueza final (UM) | {_fmt_num(test_model_metrics['riqueza_final_um'], 2)} | {_fmt_num(test_equal_metrics['riqueza_final_um'], 2)} |\n"
        f"| Retorno acumulado neto | {_fmt_pct(test_model_metrics['retorno_acumulado_neto'])} | {_fmt_pct(test_equal_metrics['retorno_acumulado_neto'])} |\n"
        f"| Volatilidad anualizada | {_fmt_pct(test_model_metrics['volatilidad_anualizada'])} | {_fmt_pct(test_equal_metrics['volatilidad_anualizada'])} |\n"
        f"| Ratio de Sharpe neto | {_fmt_num(test_model_metrics['sharpe_neto'])} | {_fmt_num(test_equal_metrics['sharpe_neto'])} |\n"
        f"| Drawdown maximo | {_fmt_pct(test_model_metrics['drawdown_maximo'])} | {_fmt_pct(test_equal_metrics['drawdown_maximo'])} |\n"
        f"| Rotacion total | {_fmt_num(test_model_metrics['rotacion_total'])} | {_fmt_num(test_equal_metrics['rotacion_total'])} |\n"
        f"| Costos totales (UM) | {_fmt_num(test_model_metrics['costos_um'], 4)} | {_fmt_num(test_equal_metrics['costos_um'], 4)} |\n"
        f"| VaR historico diario 95% (perdida) | {_fmt_pct(test_model_metrics['var_95_diario'])} | {_fmt_pct(test_equal_metrics['var_95_diario'])} |\n"
        f"| CVaR historico diario 95% (perdida) | {_fmt_pct(test_model_metrics['cvar_95_diario'])} | {_fmt_pct(test_equal_metrics['cvar_95_diario'])} |\n\n"
        f"**Convencion VaR/CVaR declarada:** `{test_model_metrics['var_cvar_convencion']}` "
        f"(perdidas diarias ordenadas de mayor a menor, `n = {test_model_metrics['var_cvar_muestra_n']}`, "
        f"`k = ceil(0.05 * n) = {test_model_metrics['var_cvar_cola_k']}`).\n\n"
        "### Pesos Finales Congelados\n\n"
        "| Activo | Peso |\n| :--- | ---: |\n"
        + weight_rows
        + "\n\n"
        "## 4. Simulacion Prospectiva (Separada de los Resultados Realizados)\n\n"
        "Proyeccion por *block-bootstrap* multivariado sobre el tramo de ajuste final "
        f"(`1-{protocol['final_fit_end']}`): bloques contiguos de `{forward_sim['block_size']}` ruedas, "
        f"`{forward_sim['n_paths']}` trayectorias a `{forward_sim['horizon_ruedas']}` ruedas "
        f"(semilla `{forward_sim['seed']}`, capital inicial `{forward_sim['capital_inicial_um']:.2f}` UM):\n\n"
        f"- **Percentil 5 de riqueza terminal:** {forward_sim['riqueza_terminal_percentil_5_um']:.2f} UM\n"
        f"- **Mediana (percentil 50) de riqueza terminal:** {forward_sim['riqueza_terminal_percentil_50_um']:.2f} UM\n"
        f"- **Percentil 95 de riqueza terminal:** {forward_sim['riqueza_terminal_percentil_95_um']:.2f} UM\n"
        f"- **Probabilidad de terminar por debajo del capital inicial:** {forward_sim['probabilidad_bajo_capital_inicial'] * 100.0:.2f}%\n"
    )


def run_train_validate_pipeline(
    *,
    las_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Ejecuta el paso 2 completo tomando el archivo LAS como unica fuente de observaciones."""
    las_file = Path(las_path)
    cfg_file = Path(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if "nucleo" not in full_cfg:
        raise CoreConfigError("La configuracion debe contener la clave 'nucleo'.")
    core_cfg = full_cfg["nucleo"]

    # 1. Leer LAS y derivar retornos simples (unica entrada observacional)
    doc = read_las(las_file)
    dataset = derive_simple_returns(doc)
    n_closes = int(dataset.closes.shape[0])
    n_returns = int(dataset.returns.shape[0])
    n_assets = len(dataset.asset_names)

    # 2. Validar protocolo temporal
    protocol = _validate_temporal_protocol(core_cfg["protocolo_temporal"], n_returns)
    trading_days = int(core_cfg.get("trading_days_per_year", 252))
    rf = float(core_cfg.get("risk_free_rate_annual", 0.02))
    initial_capital = float(core_cfg.get("initial_capital_um", 1000.0))
    cost_bps = float(core_cfg.get("transaction_cost_bps", 5.0))
    var_conf = float(core_cfg.get("evaluacion", {}).get("var_confidence", 0.95))

    constraints = PortfolioConstraints.from_dict(core_cfg["constraints"])
    opt_cfg = core_cfg["optimizer"]
    candidates_cfg = list(core_cfg["candidates"])
    if not candidates_cfg:
        raise CoreConfigError("Debe configurarse al menos un candidato en nucleo.candidates.")

    # 3. Validacion expansiva para cada candidato
    val_blocks: list[tuple[int, int]] = protocol["validation_blocks"]
    fit_ends_for_val = [protocol["initial_fit_end"], *(b_end for _, b_end in val_blocks[:-1])]

    pesos_por_corte: dict[str, Any] = {"validation": {}, "final_fit": {}}
    validation_results: list[dict[str, Any]] = []
    evaluable_candidates: list[dict[str, Any]] = []

    for order_idx, cand in enumerate(candidates_cfg):
        cand_name = str(cand["name"])
        objective = str(cand["objective"])
        lam = None if cand.get("lambda") is None else float(cand["lambda"])

        block_weights: list[np.ndarray] = []
        block_diagnostics: list[dict[str, Any]] = []
        failed_reason: str | None = None

        for b_idx, (fit_end, block_range) in enumerate(zip(fit_ends_for_val, val_blocks, strict=True)):
            # Seguridad temporal estricta: usar unicamente retornos [0 : fit_end] (1..fit_end)
            assert fit_end < block_range[0], "Violacion temporal: el ajuste no puede incluir el bloque evaluado."
            fit_slice = dataset.returns[:fit_end, :]
            mu_ann, cov_ann = compute_moments(fit_slice, trading_days=trading_days)
            opt_res = optimize_portfolio(
                mu_ann,
                cov_ann,
                objective=objective,
                risk_free_rate=rf,
                risk_aversion_lambda=lam,
                constraints=constraints,
                seed=int(opt_cfg["seed"]),
                n_candidates=int(opt_cfg["n_candidates"]),
                n_refine_top=int(opt_cfg["n_refine_top"]),
                slsqp_maxiter=int(opt_cfg["slsqp_maxiter"]),
                slsqp_ftol=float(opt_cfg["slsqp_ftol"]),
                trading_days=trading_days,
            )
            diag = _opt_result_to_dict(opt_res, dataset.asset_names)
            diag["fit_returns_range"] = [1, fit_end]
            diag["eval_returns_range"] = [block_range[0], block_range[1]]
            block_diagnostics.append(diag)

            if not opt_res.valid or opt_res.weights is None:
                failed_reason = f"Bloque {b_idx + 1} fallo optimizacion/restricciones: {opt_res.rejection_reasons}"
                break
            block_weights.append(opt_res.weights)

        pesos_por_corte["validation"][cand_name] = block_diagnostics

        if failed_reason is not None:
            validation_results.append(
                {
                    "name": cand_name,
                    "objective": objective,
                    "lambda": lam,
                    "order_idx": order_idx,
                    "status": "discarded",
                    "discard_reason": failed_reason,
                    "metrics": {},
                }
            )
            continue

        bt = simulate_buy_and_hold_blocks(
            dataset.returns,
            val_blocks,
            block_weights,
            initial_capital_um=initial_capital,
            cost_bps=cost_bps,
            continuous_wealth=True,
        )
        metrics = compute_strategy_metrics(
            bt,
            trading_days=trading_days,
            risk_free_rate=rf,
            var_confidence=var_conf,
        )
        if metrics["sharpe_neto"] is None:
            validation_results.append(
                {
                    "name": cand_name,
                    "objective": objective,
                    "lambda": lam,
                    "order_idx": order_idx,
                    "status": "discarded",
                    "discard_reason": metrics["sharpe_indefinido_motivo"] or "Sharpe neto indefinido.",
                    "metrics": metrics,
                }
            )
            continue

        entry = {
            "name": cand_name,
            "objective": objective,
            "lambda": lam,
            "order_idx": order_idx,
            "status": "evaluable",
            "discard_reason": None,
            "metrics": metrics,
            "rebalance_events": list(bt.rebalance_events),
        }
        validation_results.append(entry)
        evaluable_candidates.append(entry)

    # Benchmark 1/N en validacion bajo exactamente mismo calendario y costos
    eq_weights = np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)
    val_eq_bt = simulate_buy_and_hold_blocks(
        dataset.returns,
        val_blocks,
        [eq_weights for _ in val_blocks],
        initial_capital_um=initial_capital,
        cost_bps=cost_bps,
        continuous_wealth=True,
    )
    val_eq_metrics = compute_strategy_metrics(
        val_eq_bt,
        trading_days=trading_days,
        risk_free_rate=rf,
        var_confidence=var_conf,
    )

    if not evaluable_candidates:
        raise ModelSelectionError(
            "Ninguna configuracion candidata fue evaluable en validacion; detalles: "
            + json.dumps(validation_results, ensure_ascii=False)
        )

    # Regla de seleccion: mayor Sharpe neto, desempate menor rotacion, luego orden de configuracion
    selected = min(
        evaluable_candidates,
        key=lambda item: (
            -float(item["metrics"]["sharpe_neto"]),
            float(item["metrics"]["rotacion_total"]),
            int(item["order_idx"]),
        ),
    )

    # 4. Reajuste final congelado sobre 1..final_fit_end
    final_fit_end = protocol["final_fit_end"]
    test_block: tuple[int, int] = protocol["test_block"]
    assert final_fit_end < test_block[0], "Violacion temporal: el reajuste final incluye ruedas de prueba."

    fit_final_returns = dataset.returns[:final_fit_end, :]
    mu_final, cov_final = compute_moments(fit_final_returns, trading_days=trading_days)
    final_opt = optimize_portfolio(
        mu_final,
        cov_final,
        objective=selected["objective"],
        risk_free_rate=rf,
        risk_aversion_lambda=selected["lambda"],
        constraints=constraints,
        seed=int(opt_cfg["seed"]),
        n_candidates=int(opt_cfg["n_candidates"]),
        n_refine_top=int(opt_cfg["n_refine_top"]),
        slsqp_maxiter=int(opt_cfg["slsqp_maxiter"]),
        slsqp_ftol=float(opt_cfg["slsqp_ftol"]),
        trading_days=trading_days,
    )
    if not final_opt.valid or final_opt.weights is None:
        raise OptimizationError(
            f"El reajuste final para '{selected['name']}' fallo validacion/convergencia: {final_opt.rejection_reasons}"
        )

    final_diag = _opt_result_to_dict(final_opt, dataset.asset_names)
    final_diag["fit_returns_range"] = [1, final_fit_end]
    final_diag["eval_returns_range"] = [test_block[0], test_block[1]]
    pesos_por_corte["final_fit"][selected["name"]] = final_diag

    # Guardar estado del modelo y comprobar reproduccion independiente
    model_state = {
        "schema_version": 1,
        "model_type": "mean_variance_constrained_slsqp",
        "las_sha256": dataset.las_sha256,
        "asset_order": list(dataset.asset_names),
        "last_rueda_used_return_idx": final_fit_end,
        "last_rueda_used_close_idx": int(dataset.closing_indices[final_fit_end - 1]),
        "selected_candidate_name": selected["name"],
        "objective": selected["objective"],
        "lambda": selected["lambda"],
        "trading_days_per_year": trading_days,
        "risk_free_rate_annual": rf,
        "constraints": core_cfg["constraints"],
        "optimizer": opt_cfg,
        "estimators": {
            "mu_annual": {
                name: float(val) for name, val in zip(dataset.asset_names, mu_final, strict=True)
            },
            "cov_annual": cov_final.tolist(),
        },
        "weights": {
            name: float(val) for name, val in zip(dataset.asset_names, final_opt.weights, strict=True)
        },
        "solver_diagnostics": {
            "n_candidates_requested": final_opt.n_candidates_requested,
            "n_candidates_feasible": final_opt.n_candidates_feasible,
            "n_slsqp_runs": final_opt.n_slsqp_runs,
            "n_slsqp_converged": final_opt.n_slsqp_converged,
            "solver_status": final_opt.solver_status,
            "active_constraints": list(final_opt.active_constraints),
            "hhi": final_opt.hhi,
        },
    }
    state_path = out_dir / "estado_modelo.json"
    model_sha256 = _write_json_atomic(state_path, model_state)

    reloaded_state = load_model_state(state_path)
    reproduced_w = reproduce_allocation_from_state(reloaded_state)
    if not np.allclose(reproduced_w, final_opt.weights, rtol=0.0, atol=1e-10):
        raise OptimizationError("La recarga de estado_modelo.json no reprodujo exactamente los pesos guardados.")

    # 5. Evaluacion unica fuera de muestra (reinicio a 1000 UM para todas las estrategias)
    test_model_bt = simulate_buy_and_hold_blocks(
        dataset.returns,
        [test_block],
        [final_opt.weights],
        initial_capital_um=initial_capital,
        cost_bps=cost_bps,
        continuous_wealth=False,
    )
    test_model_metrics = compute_strategy_metrics(
        test_model_bt,
        trading_days=trading_days,
        risk_free_rate=rf,
        var_confidence=var_conf,
    )

    test_equal_bt = simulate_buy_and_hold_blocks(
        dataset.returns,
        [test_block],
        [eq_weights],
        initial_capital_um=initial_capital,
        cost_bps=cost_bps,
        continuous_wealth=False,
    )
    test_equal_metrics = compute_strategy_metrics(
        test_equal_bt,
        trading_days=trading_days,
        risk_free_rate=rf,
        var_confidence=var_conf,
    )

    # 6. Simulacion prospectiva por block-bootstrap (separada del bloque reservado)
    sim_cfg = core_cfg["simulacion_prospectiva"]
    forward_sim = run_forward_block_bootstrap(
        fit_final_returns,
        final_opt.weights,
        initial_capital_um=initial_capital,
        block_size=int(sim_cfg["block_size"]),
        horizon_ruedas=int(sim_cfg["horizon_ruedas"]),
        n_paths=int(sim_cfg["n_paths"]),
        seed=int(sim_cfg["seed"]),
        apply_opening_cost=bool(sim_cfg.get("apply_opening_cost", True)),
        cost_bps=cost_bps,
    )

    # 7. Guardar artefactos de corrida y manifiesto
    pesos_path = out_dir / "pesos_por_corte.json"
    _write_json_atomic(pesos_path, pesos_por_corte)

    metricas_payload = {
        "schema_version": 1,
        "las_sha256": dataset.las_sha256,
        "temporal_protocol": {
            "initial_fit_end": protocol["initial_fit_end"],
            "validation_blocks": [list(b) for b in val_blocks],
            "final_fit_end": final_fit_end,
            "test_block": list(test_block),
        },
        "validation": {
            "candidates": validation_results,
            "equiponderada_1_N": val_eq_metrics,
            "selected_candidate": selected["name"],
        },
        "test_final": {
            "modelo_seleccionado": test_model_metrics,
            "equiponderada_1_N": test_equal_metrics,
            "rebalance_modelo": list(test_model_bt.rebalance_events),
            "rebalance_equiponderada": list(test_equal_bt.rebalance_events),
        },
        "simulacion_prospectiva": forward_sim,
    }
    metricas_path = out_dir / "metricas_estrategias.json"
    _write_json_atomic(metricas_path, metricas_payload)

    report_md = _build_report_markdown(
        las_path=las_file,
        las_sha256=dataset.las_sha256,
        n_closes=n_closes,
        n_returns=n_returns,
        n_assets=n_assets,
        protocol=protocol,
        selected_candidate=selected,
        validation_summary=validation_results,
        validation_equal_metrics=val_eq_metrics,
        test_model_metrics=test_model_metrics,
        test_equal_metrics=test_equal_metrics,
        forward_sim=forward_sim,
        final_weights=model_state["weights"],
    )
    report_path = out_dir / "informe_final.md"
    _write_text_atomic(report_path, report_md)

    run_id = f"run-{dataset.las_sha256[:12]}-{model_sha256[:12]}"
    manifest_payload = {
        "schema_version": 1,
        "run_id": run_id,
        "code_version": __version__,
        "dependencies": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "seeds": {
            "optimizer": int(opt_cfg["seed"]),
            "simulacion_prospectiva": int(sim_cfg["seed"]),
        },
        "las_input_path": str(las_file),
        "las_sha256": dataset.las_sha256,
        "model_state_sha256": model_sha256,
        "effective_config_nucleo": core_cfg,
        "temporal_cuts": metricas_payload["temporal_protocol"],
        "tolerances": {
            "constraints_tolerance": constraints.tolerance,
            "slsqp_ftol": float(opt_cfg["slsqp_ftol"]),
        },
        "solver_summary": {
            "final_fit": final_diag,
            "validation_candidates": {
                item["name"]: {"status": item["status"], "discard_reason": item["discard_reason"]}
                for item in validation_results
            },
        },
        "stage_status": {
            "las_read_and_validation": "passed",
            "expanding_validation": "passed",
            "final_fit_and_reload_check": "passed",
            "out_of_sample_test": "passed",
            "forward_bootstrap": "passed",
        },
        "generator_imported": "roboadvisor.generador" in sys.modules,
        "artifacts": {
            "estado_modelo": str(state_path),
            "pesos_por_corte": str(pesos_path),
            "metricas_estrategias": str(metricas_path),
            "informe_final": str(report_path),
        },
    }
    manifest_path = out_dir / "manifiesto.json"
    _write_json_atomic(manifest_path, manifest_payload)

    return {
        "cli_summary": {
            "status": "ok",
            "run_id": run_id,
            "las_sha256": dataset.las_sha256,
            "model_state_sha256": model_sha256,
            "selected_candidate": selected["name"],
            "test_sharpe_modelo": test_model_metrics["sharpe_neto"],
            "test_sharpe_1_N": test_equal_metrics["sharpe_neto"],
            "output_dir": str(out_dir),
        },
        "model_state": model_state,
        "metrics": metricas_payload,
        "manifest": manifest_payload,
    }

