"""Generador sintetico de trayectorias multiactivo y emision de manifiesto LAS."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roboadvisor import __version__
from roboadvisor.las import (
    LAS_CALENDAR_EXPECTED,
    LASDocument,
    format_las_bytes,
    write_las_atomic,
)


class GeneratorConfigError(ValueError):
    """Error de configuracion del generador sintetico."""


@dataclass(frozen=True)
class GenerationResult:
    """Resultado de generacion atomica y verificacion de un archivo LAS."""

    las_path: Path
    manifest_path: Path
    document: LASDocument
    manifest: dict[str, Any]


def _validate_generator_config(gen_cfg: dict[str, Any]) -> None:
    n_assets = int(gen_cfg["n_assets"])
    n_closes = int(gen_cfg["n_closes"])
    initial_price = float(gen_cfg["initial_price"])
    if n_assets < 1:
        raise GeneratorConfigError(f"n_assets debe ser >= 1, recibido {n_assets}.")
    if n_closes < 2:
        raise GeneratorConfigError(f"n_closes debe ser >= 2, recibido {n_closes}.")
    if not math.isfinite(initial_price) or initial_price <= 0.0:
        raise GeneratorConfigError(f"initial_price debe ser positivo finito, recibido {initial_price}.")

    loadings = gen_cfg["factor_loadings"]
    spec_vols = gen_cfg["specific_vol_per_session"]
    if len(loadings) != n_assets:
        raise GeneratorConfigError(f"factor_loadings ({len(loadings)}) debe tener longitud n_assets ({n_assets}).")
    if len(spec_vols) != n_assets:
        raise GeneratorConfigError(
            f"specific_vol_per_session ({len(spec_vols)}) debe tener longitud n_assets ({n_assets})."
        )
    if any(float(v) <= 0.0 for v in spec_vols):
        raise GeneratorConfigError("Todas las volatilidades especificas por rueda deben ser > 0.")

    reg = gen_cfg["regimes"]
    states = list(reg["states"])
    if len(states) != 2:
        raise GeneratorConfigError("Se esperan exactamente 2 regimenes (expansion y recesion).")
    if reg["initial_state"] not in states:
        raise GeneratorConfigError("initial_state debe pertenecer a states.")
    trans = np.asarray(reg["transition_matrix"], dtype=np.float64)
    if trans.shape != (2, 2):
        raise GeneratorConfigError("transition_matrix debe ser 2x2.")
    if np.any(trans < 0.0) or not np.allclose(trans.sum(axis=1), 1.0, atol=1e-12):
        raise GeneratorConfigError("Las filas de transition_matrix deben ser probabilidades que sumen 1.")
    if len(reg["drift_per_session"]) != 2:
        raise GeneratorConfigError("drift_per_session debe tener longitud 2.")

    garch = gen_cfg["factor_garch"]
    a0 = float(garch["a0"])
    a1 = float(garch["a1"])
    a2 = float(garch["a2"])
    init_var = float(garch["initial_variance"])
    if not (math.isfinite(init_var) and init_var > 0.0):
        raise GeneratorConfigError(f"Varianza inicial GARCH debe ser > 0, recibido {init_var}.")
    if not (math.isfinite(a0) and a0 > 0.0):
        raise GeneratorConfigError(f"Intercepto GARCH a0 debe ser > 0, recibido {a0}.")
    if a1 < 0.0 or a2 < 0.0:
        raise GeneratorConfigError(f"Coeficientes GARCH a1={a1}, a2={a2} deben ser >= 0.")
    if a1 + a2 >= 1.0:
        raise GeneratorConfigError(f"Suma GARCH a1 + a2 = {a1 + a2} debe ser < 1 para estacionariedad.")


def simulate_market_paths(gen_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Simula precios sinteticos y conserva estados latentes separados de las curvas de precios."""
    _validate_generator_config(gen_cfg)

    seed = int(gen_cfg["seed"])
    n_assets = int(gen_cfg["n_assets"])
    n_closes = int(gen_cfg["n_closes"])
    n_returns = n_closes - 1
    initial_price = float(gen_cfg["initial_price"])

    reg_cfg = gen_cfg["regimes"]
    states = [int(s) for s in reg_cfg["states"]]
    state_to_idx = {s: i for i, s in enumerate(states)}
    current_idx = state_to_idx[int(reg_cfg["initial_state"])]
    trans = np.asarray(reg_cfg["transition_matrix"], dtype=np.float64)
    drifts = np.asarray(reg_cfg["drift_per_session"], dtype=np.float64)

    garch_cfg = gen_cfg["factor_garch"]
    a0 = float(garch_cfg["a0"])
    a1 = float(garch_cfg["a1"])
    a2 = float(garch_cfg["a2"])
    prev_var = float(garch_cfg["initial_variance"])
    prev_factor_shock = float(garch_cfg.get("initial_innovation", 0.0))

    loadings = np.asarray(gen_cfg["factor_loadings"], dtype=np.float64)
    spec_vols = np.asarray(gen_cfg["specific_vol_per_session"], dtype=np.float64)

    rng = np.random.default_rng(seed)

    regimes = np.empty(n_returns, dtype=np.int64)
    factor_vars = np.empty(n_returns, dtype=np.float64)
    factor_shocks = np.empty(n_returns, dtype=np.float64)
    log_returns = np.empty((n_returns, n_assets), dtype=np.float64)

    for t in range(n_returns):
        # 1. Transicion de regimen de Markov (expansion / recesion)
        u_reg = float(rng.random())
        current_idx = 0 if u_reg < trans[current_idx, 0] else 1
        regimes[t] = states[current_idx]
        drift_t = drifts[current_idx]

        # 2. Recurrencia GARCH(1,1) para el factor comun con innovacion N(0,1)
        sigma2_t = a0 + a1 * (prev_factor_shock ** 2) + a2 * prev_var
        sigma_t = math.sqrt(sigma2_t)
        eps_t = float(rng.standard_normal())
        f_t = sigma_t * eps_t

        factor_vars[t] = sigma2_t
        factor_shocks[t] = f_t
        prev_var = sigma2_t
        prev_factor_shock = f_t

        # 3. Shocks especificos por activo y combinacion en log-retorno
        eta_t = rng.standard_normal(n_assets)
        log_returns[t] = loadings * (drift_t + f_t) + spec_vols * eta_t

    prices = np.empty((n_closes, n_assets), dtype=np.float64)
    prices[0, :] = initial_price
    prices[1:, :] = initial_price * np.exp(np.cumsum(log_returns, axis=0))

    indices = np.arange(n_closes, dtype=np.int64)
    latent_summary = {
        "n_returns": n_returns,
        "regime_counts": {str(s): int(np.sum(regimes == s)) for s in states},
        "factor_vol_mean_session": float(np.mean(np.sqrt(factor_vars))),
        "factor_vol_max_session": float(np.max(np.sqrt(factor_vars))),
    }
    return indices, prices, latent_summary


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_manifest_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def generate_las_file(config_path: str | Path, output_path: str | Path) -> GenerationResult:
    """Genera un archivo LAS sintetico, lo valida por relectura y escribe su manifiesto."""
    cfg_path = Path(config_path)
    full_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "generador" not in full_cfg:
        raise GeneratorConfigError("La configuracion debe contener la clave 'generador'.")
    gen_cfg = full_cfg["generador"]

    indices, prices, latent_summary = simulate_market_paths(gen_cfg)
    precision = int(gen_cfg.get("precision_decimals", 6))
    seed = int(gen_cfg["seed"])
    calendar = str(gen_cfg.get("calendar", LAS_CALENDAR_EXPECTED))

    las_bytes = format_las_bytes(
        indices=indices,
        prices=prices,
        seed=seed,
        genver=__version__,
        well_meta=dict(gen_cfg["well"]),
        other_meta=dict(gen_cfg["other"]),
        precision_decimals=precision,
        calendar=calendar,
    )

    out_path = Path(output_path)
    doc = write_las_atomic(
        out_path,
        las_bytes,
        expected_indices=indices,
        expected_prices=prices,
        precision_decimals=precision,
    )

    manifest_path = Path(f"{out_path}.manifest.json")
    manifest = {
        "schema_version": 1,
        "artifact_type": "las_provenance_manifest",
        "las_filename": out_path.name,
        "las_sha256": doc.sha256,
        "las_bytes": len(las_bytes),
        "generator_version": __version__,
        "python_version": os.sys.version.split()[0],
        "numpy_version": np.__version__,
        "seed": seed,
        "n_rows": int(doc.prices.shape[0]),
        "n_assets": int(doc.prices.shape[1]),
        "calendar": calendar,
        "precision_decimals": precision,
        "latent_summary_excluded_from_las": latent_summary,
        "generator_config": gen_cfg,
    }
    _write_json_atomic(manifest_path, manifest)

    return GenerationResult(
        las_path=out_path,
        manifest_path=manifest_path,
        document=doc,
        manifest=manifest,
    )

