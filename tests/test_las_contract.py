"""Pruebas del contrato LAS 2.0 financiero v1 (casos positivos y negativos)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboadvisor.las import (
    LASContractError,
    derive_simple_returns,
    parse_las_bytes,
    read_las,
    write_las_atomic,
)

MINIMAL_VALID_LAS = (
    "~Version\r\n"
    "VERS.   2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0\r\n"
    "WRAP.    NO : ONE LINE PER DEPTH STEP\r\n"
    "~Well\r\n"
    "STRT.NA   0 : Inicio\r\n"
    "STOP.NA   2 : Fin\r\n"
    "STEP.NA   1 : Paso\r\n"
    "NULL. -999.25 : Nulo\r\n"
    "COMP. SYNTHETIC : Compania sintetica\r\n"
    "WELL. TEST-WELL : Pozo sintetico\r\n"
    "FLD . TEST-FLD : Campo sintetico\r\n"
    "LOC . TEST-LOC : Localizacion sintetica\r\n"
    "SRVC. TEST-SRVC : Servicio sintetico\r\n"
    "DATE. SYNTHETIC-FIXED : Fecha fija\r\n"
    "~Curve\r\n"
    "INDEX.NA : Indice de rueda\r\n"
    "P001.UM  : Activo sintetico 001\r\n"
    "P002.UM  : Activo sintetico 002\r\n"
    "~Parameter\r\n"
    "SCHEMA.   1 : Perfil financiero v1\r\n"
    "SEED.    42 : Semilla\r\n"
    "NROWS.    3 : Filas\r\n"
    "NASSETS.  2 : Activos\r\n"
    "GENVER. 0.1.0 : Version generador\r\n"
    "CALENDAR. SESSION252 : Calendario\r\n"
    "~Other\r\n"
    "Descripcion: Serie minima valida escrita a mano para contrato LAS.\r\n"
    "Finalidad: Verificar lectura y derivacion de retornos simples.\r\n"
    "~ASCII\r\n"
    "0 100.000000 50.000000\r\n"
    "1 110.000000 55.000000\r\n"
    "2 99.000000 49.500000\r\n"
)


def test_minimal_valid_las_and_returns(tmp_path: Path) -> None:
    las_file = tmp_path / "minimo.las"
    las_file.write_bytes(MINIMAL_VALID_LAS.encode("ascii"))

    doc = read_las(las_file)
    assert doc.asset_names == ("P001", "P002")
    assert np.array_equal(doc.indices, np.array([0, 1, 2]))
    assert np.allclose(doc.prices[:, 0], [100.0, 110.0, 99.0])

    ds = derive_simple_returns(doc)
    assert np.array_equal(ds.closing_indices, np.array([1, 2]))
    assert np.allclose(ds.returns[:, 0], [0.10, -0.10], atol=1e-12)
    assert np.allclose(ds.returns[:, 1], [0.10, -0.10], atol=1e-12)


def test_reject_unknown_version() -> None:
    bad = MINIMAL_VALID_LAS.replace("VERS.   2.0", "VERS.   3.0")
    with pytest.raises(LASContractError, match="VERS"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_duplicate_curve() -> None:
    bad = MINIMAL_VALID_LAS.replace(
        "P002.UM  : Activo sintetico 002",
        "P001.UM  : Activo duplicado",
    )
    with pytest.raises(LASContractError, match="Curva duplicada"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_short_row() -> None:
    bad = MINIMAL_VALID_LAS.replace("2 99.000000 49.500000", "2 99.000000")
    with pytest.raises(LASContractError, match="columnas"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_sentinel_null() -> None:
    bad = MINIMAL_VALID_LAS.replace("1 110.000000 55.000000", "1 -999.25 55.000000")
    with pytest.raises(LASContractError, match="centinela"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_missing_purpose() -> None:
    bad = MINIMAL_VALID_LAS.replace(
        "Finalidad: Verificar lectura y derivacion de retornos simples.\r\n",
        "",
    )
    with pytest.raises(LASContractError, match="finalidad"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_non_positive_price() -> None:
    bad = MINIMAL_VALID_LAS.replace("2 99.000000 49.500000", "2 0.000000 49.500000")
    with pytest.raises(LASContractError, match="no positivo"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_truncated_file() -> None:
    bad = MINIMAL_VALID_LAS.replace("2 99.000000 49.500000\r\n", "")
    with pytest.raises(LASContractError, match="NROWS"):
        parse_las_bytes(bad.encode("ascii"))


def test_reject_scientific_notation() -> None:
    bad = MINIMAL_VALID_LAS.replace("100.000000", "1.0e+02")
    with pytest.raises(LASContractError, match="Notacion cientifica"):
        parse_las_bytes(bad.encode("ascii"))


def test_atomic_write_leaves_no_file_on_validation_failure(tmp_path: Path) -> None:
    target = tmp_path / "fallido.las"
    bad_bytes = MINIMAL_VALID_LAS.replace("1 110.000000 55.000000", "1 -999.25 55.000000").encode("ascii")
    with pytest.raises(LASContractError, match="centinela"):
        write_las_atomic(target, bad_bytes)
    assert not target.exists()
    assert list(tmp_path.glob(".tmp_las_*")) == []

