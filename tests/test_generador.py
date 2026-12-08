"""Pruebas del generador sintetico de mercado y reproducibilidad."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from roboadvisor.generador import GeneratorConfigError, generate_las_file, simulate_market_paths
from roboadvisor.las import read_las


def _load_base_config() -> dict:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "base.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def test_generator_determinism_and_seed_sensitivity(tmp_path: Path) -> None:
    cfg = _load_base_config()
    cfg_path_a = tmp_path / "cfg_a.json"
    cfg_path_a.write_text(json.dumps(cfg), encoding="utf-8")

    res_a1 = generate_las_file(cfg_path_a, tmp_path / "dir1" / "mercado.las")
    res_a2 = generate_las_file(cfg_path_a, tmp_path / "dir2" / "mercado.las")

    assert res_a1.document.sha256 == res_a2.document.sha256
    assert res_a1.las_path.read_bytes() == res_a2.las_path.read_bytes()

    cfg_other_seed = _load_base_config()
    cfg_other_seed["generador"]["seed"] = 99
    cfg_path_b = tmp_path / "cfg_b.json"
    cfg_path_b.write_text(json.dumps(cfg_other_seed), encoding="utf-8")

    res_b = generate_las_file(cfg_path_b, tmp_path / "dir3" / "mercado.las")
    assert res_b.document.sha256 != res_a1.document.sha256
    assert not np.allclose(res_b.document.prices, res_a1.document.prices)


def test_generated_las_passes_independent_reread_and_crlf(tmp_path: Path) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "base.json"
    out_las = tmp_path / "mercado.las"
    res = generate_las_file(cfg_path, out_las)

    raw_bytes = out_las.read_bytes()
    # Solo ASCII y finales CRLF
    raw_bytes.decode("ascii")
    assert b"\r\n" in raw_bytes
    assert raw_bytes.replace(b"\r\n", b"").find(b"\n") == -1

    # Relectura independiente desde cero
    reread = read_las(out_las)
    assert reread.sha256 == res.document.sha256
    assert reread.prices.shape == (1261, 15)
    assert reread.indices[0] == 0
    assert reread.indices[-1] == 1260
    assert np.allclose(reread.prices[0, :], 100.0, atol=1e-6)
    assert reread.asset_names == tuple(f"P{i:03d}" for i in range(1, 16))
    # Los estados latentes no estan en las curvas LAS
    assert all(name.startswith("P") for name in reread.asset_names)

    # Manifiesto de procedencia presente sin contaminar el LAS
    assert res.manifest_path.is_file()
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["las_sha256"] == reread.sha256
    assert manifest["seed"] == 42


def test_garch_parameter_validation() -> None:
    cfg = _load_base_config()["generador"]

    bad_var = json.loads(json.dumps(cfg))
    bad_var["factor_garch"]["initial_variance"] = 0.0
    with pytest.raises(GeneratorConfigError, match="Varianza inicial"):
        simulate_market_paths(bad_var)

    bad_a0 = json.loads(json.dumps(cfg))
    bad_a0["factor_garch"]["a0"] = -1e-6
    with pytest.raises(GeneratorConfigError, match="a0"):
        simulate_market_paths(bad_a0)

    bad_sum = json.loads(json.dumps(cfg))
    bad_sum["factor_garch"]["a1"] = 0.5
    bad_sum["factor_garch"]["a2"] = 0.5
    with pytest.raises(GeneratorConfigError, match="a1 \\+ a2"):
        simulate_market_paths(bad_sum)

