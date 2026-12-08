"""Pruebas de temporalidad sin fuga de futuro y flujo extremo a extremo en proceso aislado."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from roboadvisor.generador import generate_las_file
from roboadvisor.las import format_las_bytes, read_las, write_las_atomic
from roboadvisor.nucleo import (
    InsufficientDataError,
    load_model_state,
    reproduce_allocation_from_state,
    run_train_validate_pipeline,
)


def _scaled_config(base_cfg: dict) -> dict:
    """Configuracion compacta y rapida para pruebas unitarias de temporalidad."""
    cfg = json.loads(json.dumps(base_cfg))
    cfg["nucleo"]["optimizer"]["n_candidates"] = 400
    cfg["nucleo"]["optimizer"]["n_refine_top"] = 3
    cfg["nucleo"]["simulacion_prospectiva"]["n_paths"] = 100
    return cfg


def test_no_future_leakage_before_cut(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base_cfg = json.loads((repo_root / "configs" / "base.json").read_text(encoding="utf-8"))
    cfg = _scaled_config(base_cfg)

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    las_orig = tmp_path / "orig.las"
    gen = generate_las_file(cfg_path, las_orig)
    doc = gen.document

    # Modificar SOLO precios posteriores al corte de validacion 1 (retorno 757 -> cierre >= 757, dejamos intactos 0..756)
    # Mas estricto: modificar cierres >= 1009 (solo bloque de prueba final), dejando intactos 0..1008.
    perturbed_prices = doc.prices.copy()
    perturbed_prices[1009:, :] *= 1.80
    las_pert = tmp_path / "pert.las"
    pert_bytes = format_las_bytes(
        indices=doc.indices,
        prices=perturbed_prices,
        seed=int(cfg["generador"]["seed"]),
        genver="0.1.0",
        well_meta=cfg["generador"]["well"],
        other_meta=cfg["generador"]["other"],
        precision_decimals=int(cfg["generador"]["precision_decimals"]),
    )
    write_las_atomic(las_pert, pert_bytes)

    res_orig = run_train_validate_pipeline(las_path=las_orig, config_path=cfg_path, output_dir=tmp_path / "out_orig")
    res_pert = run_train_validate_pipeline(las_path=las_pert, config_path=cfg_path, output_dir=tmp_path / "out_pert")

    # Estado final (entrenado en 1..1008), pesos en validacion y seleccion deben ser identicos (< 1e-8)
    assert res_orig["model_state"]["selected_candidate_name"] == res_pert["model_state"]["selected_candidate_name"]
    w_orig = np.array(list(res_orig["model_state"]["weights"].values()))
    w_pert = np.array(list(res_pert["model_state"]["weights"].values()))
    assert np.allclose(w_orig, w_pert, rtol=0.0, atol=1e-8)

    val_orig = res_orig["metrics"]["validation"]["candidates"]
    val_pert = res_pert["metrics"]["validation"]["candidates"]
    for c_a, c_b in zip(val_orig, val_pert, strict=True):
        assert c_a["metrics"]["sharpe_neto"] == pytest.approx(c_b["metrics"]["sharpe_neto"], abs=1e-8)


def test_insufficient_sample_fails_with_required_count(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base_cfg = json.loads((repo_root / "configs" / "base.json").read_text(encoding="utf-8"))
    base_cfg["generador"]["n_closes"] = 500
    cfg_path = tmp_path / "short_cfg.json"
    cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")

    short_las = tmp_path / "short.las"
    generate_las_file(cfg_path, short_las)

    with pytest.raises(InsufficientDataError, match="1260 retornos \\(1261 ruedas de cierre\\)"):
        run_train_validate_pipeline(las_path=short_las, config_path=cfg_path, output_dir=tmp_path / "out_short")


def test_e2e_separate_process_isolated_directory_and_reload(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base_cfg = json.loads((repo_root / "configs" / "base.json").read_text(encoding="utf-8"))
    cfg = _scaled_config(base_cfg)

    gen_dir = tmp_path / "paso1_generador"
    gen_dir.mkdir()
    cfg_gen_path = gen_dir / "config.json"
    cfg_gen_path.write_text(json.dumps(cfg), encoding="utf-8")
    las_src = gen_dir / "mercado.las"

    # Proceso 1: generar LAS
    proc1 = subprocess.run(
        [sys.executable, "-m", "roboadvisor", "generar", "--config", str(cfg_gen_path), "--salida", str(las_src)],
        cwd=str(gen_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, proc1.stderr

    # Copiar SOLO el .las (sin manifiesto ni estado del generador) a otro directorio aislado
    core_dir = tmp_path / "paso2_nucleo_aislado"
    core_dir.mkdir()
    las_copied = core_dir / "solo_mercado.las"
    shutil.copy2(las_src, las_copied)
    cfg_core_path = core_dir / "config_nucleo.json"
    cfg_core_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_dir = core_dir / "corrida"

    # Proceso 2 independiente en otro directorio
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "roboadvisor",
            "entrenar-validar",
            "--entrada",
            str(las_copied),
            "--config",
            str(cfg_core_path),
            "--salida",
            str(out_dir),
        ],
        cwd=str(core_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr

    # Verificar manifiesto, huellas, no importacion del generador y recarga exacta del modelo
    manifest = json.loads((out_dir / "manifiesto.json").read_text(encoding="utf-8"))
    assert manifest["generator_imported"] is False
    assert manifest["las_sha256"] == read_las(las_copied).sha256
    assert manifest["stage_status"]["out_of_sample_test"] == "passed"

    state = load_model_state(out_dir / "estado_modelo.json")
    reproduced_w = reproduce_allocation_from_state(state)
    saved_w = np.array([state["weights"][a] for a in state["asset_order"]], dtype=np.float64)
    assert np.allclose(reproduced_w, saved_w, rtol=0.0, atol=1e-10)

    report = (out_dir / "informe_final.md").read_text(encoding="utf-8")
    assert "sintetica" in report.lower()
    assert "1/N" in report
    assert "Simulacion Prospectiva" in report

