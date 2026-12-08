"""Lector y escritor del contrato financiero v1 sobre Log ASCII Standard (LAS 2.0)."""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAS_SCHEMA_VERSION = 1
LAS_VERSION_EXPECTED = "2.0"
LAS_WRAP_EXPECTED = "NO"
LAS_CALENDAR_EXPECTED = "SESSION252"
LAS_NULL_EXPECTED = -999.25
REQUIRED_WELL_FIELDS = ("STRT", "STOP", "STEP", "NULL", "COMP", "WELL", "FLD", "LOC", "SRVC", "DATE")
REQUIRED_PARAM_FIELDS = ("SCHEMA", "SEED", "NROWS", "NASSETS", "GENVER", "CALENDAR")
SCI_NOTATION_RE = re.compile(r"[eE]")


class LASContractError(ValueError):
    """Error de validacion del contrato LAS financiero v1."""


@dataclass(frozen=True)
class LASField:
    """Campo individual con sintaxis MNEM.UNIDAD valor : descripcion."""

    mnem: str
    unit: str
    value: str
    description: str


@dataclass(frozen=True)
class LASDocument:
    """Documento LAS 2.0 financiero validado e inmutable."""

    version_info: dict[str, LASField]
    well_info: dict[str, LASField]
    curves: tuple[LASField, ...]
    parameters: dict[str, LASField]
    other_lines: tuple[str, ...]
    indices: np.ndarray
    prices: np.ndarray
    asset_names: tuple[str, ...]
    sha256: str


@dataclass(frozen=True)
class ReturnsDataset:
    """Retornos simples derivados a partir de la segunda rueda del LAS."""

    asset_names: tuple[str, ...]
    closing_indices: np.ndarray
    returns: np.ndarray
    closes: np.ndarray
    las_sha256: str


def _ensure_ascii(text: str, context: str) -> str:
    try:
        text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise LASContractError(f"Texto no ASCII en {context}: {text!r}") from exc
    return text


def _format_field(mnem: str, unit: str, value: str, description: str) -> str:
    mnem_part = f"{mnem}.{unit}" if unit else f"{mnem}."
    line = f"{mnem_part:<10s} {value:>18s} : {description}"
    return _ensure_ascii(line, f"campo {mnem}")


def format_las_bytes(
    *,
    indices: np.ndarray,
    prices: np.ndarray,
    seed: int,
    genver: str,
    well_meta: dict[str, str],
    other_meta: dict[str, str],
    precision_decimals: int = 6,
    calendar: str = LAS_CALENDAR_EXPECTED,
) -> bytes:
    """Serializa una trayectoria multiactivo al formato LAS 2.0 financiero v1 (ASCII + CRLF)."""
    indices_arr = np.asarray(indices)
    prices_arr = np.asarray(prices, dtype=np.float64)

    if prices_arr.ndim != 2:
        raise LASContractError("La matriz de precios debe ser bidimensional (T, N).")
    n_rows, n_assets = prices_arr.shape
    if n_rows < 2 or n_assets < 1:
        raise LASContractError(f"Dimensiones invalidas para LAS: filas={n_rows}, activos={n_assets}.")
    if indices_arr.shape != (n_rows,):
        raise LASContractError("La longitud del indice no coincide con la cantidad de filas.")
    expected_indices = np.arange(n_rows, dtype=np.int64)
    if not np.array_equal(indices_arr, expected_indices):
        raise LASContractError("El indice debe ir desde 0 hasta T-1 con paso 1.")
    if not np.all(np.isfinite(prices_arr)):
        raise LASContractError("Los precios contienen valores no finitos (NaN/Inf).")
    if np.any(prices_arr <= 0.0):
        raise LASContractError("Todos los precios deben ser estrictamente positivos.")
    if calendar.upper() != LAS_CALENDAR_EXPECTED:
        raise LASContractError(f"Calendario incompatible: {calendar!r}, esperado {LAS_CALENDAR_EXPECTED!r}.")
    if precision_decimals < 1 or precision_decimals > 12:
        raise LASContractError(f"precision_decimals fuera de rango [1, 12]: {precision_decimals}.")

    descripcion = str(other_meta.get("descripcion", "")).strip()
    finalidad = str(other_meta.get("finalidad", "")).strip()
    if not descripcion or not finalidad:
        raise LASContractError("La seccion ~Other requiere 'descripcion' y 'finalidad' no vacias.")

    lines: list[str] = []

    # ~Version
    lines.append("~Version")
    lines.append(_format_field("VERS", "", LAS_VERSION_EXPECTED, "CWLS LOG ASCII STANDARD - VERSION 2.0"))
    lines.append(_format_field("WRAP", "", LAS_WRAP_EXPECTED, "ONE LINE PER DEPTH STEP"))

    # ~Well
    lines.append("~Well")
    lines.append(_format_field("STRT", "NA", "0", "Inicio de trayectoria sintetica (rueda 0)"))
    lines.append(_format_field("STOP", "NA", str(n_rows - 1), f"Fin de trayectoria sintetica (rueda {n_rows - 1})"))
    lines.append(_format_field("STEP", "NA", "1", "Paso de una rueda por fila"))
    lines.append(_format_field("NULL", "", f"{LAS_NULL_EXPECTED:.2f}", "Valor nulo estandar CWLS"))
    well_descriptions = {
        "COMP": "Origen sintetico del experimento",
        "WELL": "Identificador de trayectoria sintetica",
        "FLD": "Metodo generador sintetico",
        "LOC": "Entorno simulado sin datos reales",
        "SRVC": "Generador responsable",
        "DATE": "Marca fija sin reloj de ejecucion",
        "UWI": "Identificador unico sintetico de corrida",
    }
    for key in ("COMP", "WELL", "FLD", "LOC", "SRVC", "DATE", "UWI"):
        val = str(well_meta.get(key.lower(), well_meta.get(key, "SYNTHETIC"))).strip()
        if not val:
            raise LASContractError(f"Campo ~Well {key} no puede estar vacio.")
        lines.append(_format_field(key, "", val, well_descriptions[key]))

    # ~Curve
    lines.append("~Curve")
    lines.append(_format_field("INDEX", "NA", "", "Indice entero de rueda de cierre sintetica"))
    for i in range(1, n_assets + 1):
        lines.append(_format_field(f"P{i:03d}", "UM", "", f"Activo sintetico {i:03d} (precio de cierre en UM)"))

    # ~Parameter
    lines.append("~Parameter")
    lines.append(_format_field("SCHEMA", "", str(LAS_SCHEMA_VERSION), "Perfil financiero v1 sobre LAS 2.0"))
    lines.append(_format_field("SEED", "", str(int(seed)), "Semilla determinista del generador"))
    lines.append(_format_field("NROWS", "", str(n_rows), "Cantidad total de filas de cierres"))
    lines.append(_format_field("NASSETS", "", str(n_assets), "Cantidad de activos sinteticos"))
    lines.append(_format_field("GENVER", "", str(genver), "Version del generador sintetico"))
    lines.append(_format_field("CALENDAR", "", LAS_CALENDAR_EXPECTED, "Calendario de 252 ruedas por anio"))

    # ~Other
    lines.append("~Other")
    other_order = ("descripcion", "finalidad", "metodo", "origen", "frecuencia", "universo", "limitaciones")
    for key in other_order:
        val = str(other_meta.get(key, "")).strip()
        if val:
            label = key.capitalize()
            lines.append(_ensure_ascii(f"{label}: {val}", f"~Other {label}"))
    for key, val in other_meta.items():
        if key not in other_order and str(val).strip():
            lines.append(_ensure_ascii(f"{key.capitalize()}: {str(val).strip()}", f"~Other {key}"))

    # ~ASCII
    lines.append("~ASCII")
    fmt = f"{{:.{precision_decimals}f}}"
    for row_idx in range(n_rows):
        idx_str = f"{int(indices_arr[row_idx]):d}"
        price_strs = [fmt.format(float(v)) for v in prices_arr[row_idx]]
        row_line = " ".join([idx_str, *price_strs])
        lines.append(_ensure_ascii(row_line, f"~ASCII fila {row_idx}"))

    content = "\r\n".join(lines) + "\r\n"
    return content.encode("ascii")


def _parse_las_field_line(line: str, section_name: str, line_no: int) -> LASField:
    if ":" not in line:
        raise LASContractError(
            f"Linea {line_no} en seccion {section_name} no cumple sintaxis 'MNEM.UNIDAD valor : descripcion'."
        )
    left, description = line.split(":", 1)
    if "." not in left:
        raise LASContractError(
            f"Linea {line_no} en seccion {section_name} carece de separador '.' entre mnemonico y unidad."
        )
    mnem_raw, after_dot = left.split(".", 1)
    mnem = mnem_raw.strip().upper()
    if not mnem:
        raise LASContractError(f"Mnemonico vacio en linea {line_no} de {section_name}.")

    if not after_dot or after_dot[0].isspace():
        unit = ""
        value = after_dot.strip()
    else:
        parts = after_dot.split(None, 1)
        unit = parts[0].strip().upper()
        value = parts[1].strip() if len(parts) > 1 else ""

    return LASField(mnem=mnem, unit=unit, value=value, description=description.strip())


def _canonical_section(raw_header: str) -> str:
    token = raw_header[1:].strip().lower()
    if token.startswith("v"):
        return "version"
    if token.startswith("w"):
        return "well"
    if token.startswith("c"):
        return "curve"
    if token.startswith("p"):
        return "parameter"
    if token.startswith("o"):
        return "other"
    if token.startswith("a"):
        return "ascii"
    raise LASContractError(f"Seccion LAS desconocida: {raw_header!r}.")


def _parse_int_strict(raw: str, field_name: str) -> int:
    try:
        val_f = float(raw)
    except ValueError as exc:
        raise LASContractError(f"Campo {field_name} debe ser entero, recibido {raw!r}.") from exc
    if not math.isfinite(val_f) or not val_f.is_integer():
        raise LASContractError(f"Campo {field_name} debe ser entero exacto, recibido {raw!r}.")
    return int(val_f)


def _parse_float_strict(raw: str, context: str) -> float:
    if SCI_NOTATION_RE.search(raw):
        raise LASContractError(f"Notacion cientifica no permitida en {context}: {raw!r}; usar notacion decimal fija.")
    try:
        val = float(raw)
    except ValueError as exc:
        raise LASContractError(f"Valor numerico invalido en {context}: {raw!r}.") from exc
    if not math.isfinite(val):
        raise LASContractError(f"Valor no finito en {context}: {raw!r}.")
    return val


def parse_las_bytes(raw_bytes: bytes) -> LASDocument:
    """Parsea y valida estrictamente un archivo LAS 2.0 financiero v1."""
    if not raw_bytes:
        raise LASContractError("Archivo LAS vacio.")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        text = raw_bytes.decode("ascii")
    except UnicodeDecodeError as exc:
        raise LASContractError(f"Archivo LAS contiene bytes no ASCII en posicion {exc.start}.") from exc

    lines = text.splitlines()
    sections_seen: set[str] = set()
    current_section: str | None = None

    version_info: dict[str, LASField] = {}
    well_info: dict[str, LASField] = {}
    curves: list[LASField] = []
    curve_names_seen: set[str] = set()
    parameters: dict[str, LASField] = {}
    other_lines: list[str] = []
    ascii_rows: list[tuple[int, str]] = []

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if current_section != "other" and (not stripped or stripped.startswith("#")):
            continue
        if stripped.startswith("~"):
            sec = _canonical_section(stripped)
            if current_section == "ascii":
                raise LASContractError(f"Seccion {stripped!r} inesperada despues de ~ASCII en linea {line_no}.")
            if sec in sections_seen:
                raise LASContractError(f"Seccion duplicada ~{sec} en linea {line_no}.")
            sections_seen.add(sec)
            current_section = sec
            continue
        if current_section is None:
            raise LASContractError(f"Contenido fuera de seccion en linea {line_no}: {raw_line!r}.")

        if current_section == "version":
            field = _parse_las_field_line(raw_line, "~Version", line_no)
            if field.mnem in version_info:
                raise LASContractError(f"Campo duplicado en ~Version: {field.mnem} (linea {line_no}).")
            version_info[field.mnem] = field
        elif current_section == "well":
            field = _parse_las_field_line(raw_line, "~Well", line_no)
            if field.mnem in well_info:
                raise LASContractError(f"Campo duplicado en ~Well: {field.mnem} (linea {line_no}).")
            well_info[field.mnem] = field
        elif current_section == "curve":
            field = _parse_las_field_line(raw_line, "~Curve", line_no)
            if field.mnem in curve_names_seen:
                raise LASContractError(f"Curva duplicada en ~Curve: {field.mnem} (linea {line_no}).")
            curve_names_seen.add(field.mnem)
            curves.append(field)
        elif current_section == "parameter":
            field = _parse_las_field_line(raw_line, "~Parameter", line_no)
            if field.mnem in parameters:
                raise LASContractError(f"Parametro duplicado en ~Parameter: {field.mnem} (linea {line_no}).")
            parameters[field.mnem] = field
        elif current_section == "other":
            if stripped:
                other_lines.append(stripped)
        elif current_section == "ascii":
            ascii_rows.append((line_no, stripped))

    for req_sec in ("version", "well", "curve", "parameter", "other", "ascii"):
        if req_sec not in sections_seen:
            raise LASContractError(f"Falta seccion obligatoria ~{req_sec.capitalize()}.")

    # Validate ~Version
    if "VERS" not in version_info:
        raise LASContractError("Falta campo obligatorio VERS en ~Version.")
    if version_info["VERS"].value != LAS_VERSION_EXPECTED:
        raise LASContractError(
            f"Version LAS desconocida o incompatible en VERS: {version_info['VERS'].value!r}; "
            f"se requiere {LAS_VERSION_EXPECTED!r}."
        )
    if "WRAP" not in version_info:
        raise LASContractError("Falta campo obligatorio WRAP en ~Version.")
    if version_info["WRAP"].value.upper() != LAS_WRAP_EXPECTED:
        raise LASContractError(f"WRAP incompatible: {version_info['WRAP'].value!r}; se requiere 'NO'.")

    # Validate ~Parameter
    for p_field in REQUIRED_PARAM_FIELDS:
        if p_field not in parameters:
            raise LASContractError(f"Falta parametro obligatorio {p_field} en ~Parameter.")
    schema_val = _parse_int_strict(parameters["SCHEMA"].value, "SCHEMA")
    if schema_val != LAS_SCHEMA_VERSION:
        raise LASContractError(f"Perfil SCHEMA incompatible: {schema_val}; se requiere {LAS_SCHEMA_VERSION}.")
    _ = _parse_int_strict(parameters["SEED"].value, "SEED")
    nrows = _parse_int_strict(parameters["NROWS"].value, "NROWS")
    nassets = _parse_int_strict(parameters["NASSETS"].value, "NASSETS")
    if nrows < 2:
        raise LASContractError(f"NROWS debe ser >= 2, recibido {nrows}.")
    if nassets < 1:
        raise LASContractError(f"NASSETS debe ser >= 1, recibido {nassets}.")
    if not parameters["GENVER"].value.strip():
        raise LASContractError("GENVER en ~Parameter no puede estar vacio.")
    if parameters["CALENDAR"].value.strip().upper() != LAS_CALENDAR_EXPECTED:
        raise LASContractError(
            f"CALENDAR incompatible: {parameters['CALENDAR'].value!r}; se requiere {LAS_CALENDAR_EXPECTED!r}."
        )

    # Validate ~Well
    for w_field in REQUIRED_WELL_FIELDS:
        if w_field not in well_info:
            raise LASContractError(f"Falta campo obligatorio {w_field} en ~Well.")
    if well_info["STRT"].unit != "NA" or well_info["STOP"].unit != "NA" or well_info["STEP"].unit != "NA":
        raise LASContractError("STRT, STOP y STEP en ~Well deben tener unidad NA.")
    strt = _parse_int_strict(well_info["STRT"].value, "STRT")
    stop = _parse_int_strict(well_info["STOP"].value, "STOP")
    step = _parse_int_strict(well_info["STEP"].value, "STEP")
    null_val = _parse_float_strict(well_info["NULL"].value, "~Well NULL")
    if strt != 0:
        raise LASContractError(f"STRT debe ser 0, recibido {strt}.")
    if step != 1:
        raise LASContractError(f"STEP debe ser 1, recibido {step}.")
    if stop != nrows - 1:
        raise LASContractError(f"STOP ({stop}) debe coincidir con NROWS - 1 ({nrows - 1}).")
    if not math.isclose(null_val, LAS_NULL_EXPECTED, rel_tol=0.0, abs_tol=1e-9):
        raise LASContractError(f"NULL debe ser {LAS_NULL_EXPECTED}, recibido {null_val}.")
    for text_field in ("COMP", "WELL", "FLD", "LOC", "SRVC", "DATE"):
        if not well_info[text_field].value.strip():
            raise LASContractError(f"Campo {text_field} en ~Well no puede estar vacio.")

    # Validate ~Curve
    expected_curves = 1 + nassets
    if len(curves) != expected_curves:
        raise LASContractError(
            f"Cantidad de curvas en ~Curve ({len(curves)}) no coincide con 1 + NASSETS ({expected_curves})."
        )
    if curves[0].mnem != "INDEX" or curves[0].unit != "NA":
        raise LASContractError(
            f"La primera curva debe ser INDEX.NA, encontrado {curves[0].mnem}.{curves[0].unit}."
        )
    if not curves[0].description:
        raise LASContractError("La curva INDEX debe incluir descripcion no vacia.")
    asset_names: list[str] = []
    for i in range(1, nassets + 1):
        curve = curves[i]
        expected_mnem = f"P{i:03d}"
        if curve.mnem != expected_mnem:
            raise LASContractError(
                f"Orden o nombre de curva invalido en posicion {i}: encontrado {curve.mnem}, esperado {expected_mnem}."
            )
        if curve.unit != "UM":
            raise LASContractError(f"Unidad invalida para curva {curve.mnem}: {curve.unit!r}, esperada 'UM'.")
        if not curve.description:
            raise LASContractError(f"La curva {curve.mnem} debe incluir descripcion no vacia.")
        asset_names.append(curve.mnem)

    # Validate ~Other (descripcion y finalidad no vacias)
    if not other_lines:
        raise LASContractError("Seccion ~Other vacia: faltan descripcion y finalidad.")
    has_desc = False
    has_purpose = False
    for line in other_lines:
        lower = line.lower()
        if lower.startswith("descripcion:") and line.split(":", 1)[1].strip():
            has_desc = True
        if (lower.startswith("finalidad:") or lower.startswith("proposito:")) and line.split(":", 1)[1].strip():
            has_purpose = True
    if not has_desc:
        raise LASContractError("Seccion ~Other sin descripcion no vacia ('Descripcion: ...').")
    if not has_purpose:
        raise LASContractError("Seccion ~Other sin finalidad/proposito no vacio ('Finalidad: ...').")

    # Validate ~ASCII
    if len(ascii_rows) != nrows:
        raise LASContractError(
            f"Cantidad de filas en ~ASCII ({len(ascii_rows)}) no coincide con NROWS ({nrows}): archivo truncado o extendido."
        )

    indices = np.empty(nrows, dtype=np.int64)
    prices = np.empty((nrows, nassets), dtype=np.float64)
    expected_cols = 1 + nassets

    for row_pos, (line_no, row_text) in enumerate(ascii_rows):
        tokens = row_text.split()
        if len(tokens) != expected_cols:
            raise LASContractError(
                f"Fila de datos {row_pos} (linea {line_no}) tiene {len(tokens)} columnas; se esperaban {expected_cols}."
            )
        idx_val = _parse_int_strict(tokens[0], f"INDEX en fila {row_pos} (linea {line_no})")
        expected_idx = strt + row_pos * step
        if idx_val != expected_idx:
            raise LASContractError(
                f"Indice fuera de secuencia en fila {row_pos} (linea {line_no}): encontrado {idx_val}, esperado {expected_idx}."
            )
        indices[row_pos] = idx_val

        for col_idx in range(nassets):
            col_name = asset_names[col_idx]
            val = _parse_float_strict(tokens[col_idx + 1], f"{col_name} en fila {row_pos} (linea {line_no})")
            if math.isclose(val, null_val, rel_tol=0.0, abs_tol=1e-9):
                raise LASContractError(
                    f"Valor nulo centinela ({LAS_NULL_EXPECTED}) en {col_name}, fila {row_pos} (linea {line_no})."
                )
            if val <= 0.0:
                raise LASContractError(
                    f"Precio no positivo ({val}) en {col_name}, fila {row_pos} (linea {line_no})."
                )
            prices[row_pos, col_idx] = val

    if int(indices[0]) != strt or int(indices[-1]) != stop:
        raise LASContractError("Extremos del indice en ~ASCII no coinciden con STRT/STOP.")

    return LASDocument(
        version_info=version_info,
        well_info=well_info,
        curves=tuple(curves),
        parameters=parameters,
        other_lines=tuple(other_lines),
        indices=indices,
        prices=prices,
        asset_names=tuple(asset_names),
        sha256=sha256,
    )


def read_las(path: str | Path) -> LASDocument:
    """Lee un archivo LAS desde disco y lo valida segun el contrato."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe el archivo LAS: {file_path}")
    raw_bytes = file_path.read_bytes()
    return parse_las_bytes(raw_bytes)


def derive_simple_returns(doc: LASDocument) -> ReturnsDataset:
    """Deriva retornos simples desde la segunda rueda manteniendo el indice de cierre."""
    if doc.prices.shape[0] < 2:
        raise LASContractError("Se requieren al menos 2 ruedas de cierre para derivar retornos.")
    closes = doc.prices
    returns = (closes[1:] - closes[:-1]) / closes[:-1]
    closing_indices = doc.indices[1:].copy()
    return ReturnsDataset(
        asset_names=doc.asset_names,
        closing_indices=closing_indices,
        returns=returns,
        closes=closes,
        las_sha256=doc.sha256,
    )


def write_las_atomic(
    output_path: str | Path,
    las_bytes: bytes,
    *,
    expected_indices: np.ndarray | None = None,
    expected_prices: np.ndarray | None = None,
    precision_decimals: int = 6,
) -> LASDocument:
    """Escribe el archivo LAS de forma atomica tras validar por relectura independiente."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_sha = hashlib.sha256(las_bytes).hexdigest()

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_las_", suffix=".las", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(las_bytes)
            handle.flush()
            os.fsync(handle.fileno())

        reread = read_las(tmp_path)
        if reread.sha256 != expected_sha:
            raise LASContractError("Huella SHA-256 tras relectura no coincide con los bytes escritos.")
        if expected_indices is not None and not np.array_equal(reread.indices, expected_indices):
            raise LASContractError("El indice releido no coincide con el generado.")
        if expected_prices is not None:
            tol = 0.51 * (10.0 ** (-precision_decimals))
            if not np.allclose(reread.prices, expected_prices, rtol=0.0, atol=tol):
                raise LASContractError("Los precios releidos difieren de los generados mas alla de la precision escrita.")

        os.replace(tmp_path, target)
        return reread
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

