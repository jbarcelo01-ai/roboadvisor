"""Interfaz de linea de comandos de dos pasos para roboadvisor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m roboadvisor",
        description="Robo-advisor Monte Carlo: generador LAS sintetico y nucleo de asignacion.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generar", help="Genera el archivo LAS sintetico y su manifiesto.")
    gen_parser.add_argument("--config", required=True, help="Ruta a configuracion JSON.")
    gen_parser.add_argument("--salida", required=True, help="Ruta de salida para el archivo .las.")

    core_parser = subparsers.add_parser(
        "entrenar-validar",
        help="Lee un archivo LAS externo, entrena, valida y evalua fuera de muestra.",
    )
    core_parser.add_argument("--entrada", required=True, help="Ruta al archivo .las de entrada.")
    core_parser.add_argument("--config", required=True, help="Ruta a configuracion JSON.")
    core_parser.add_argument("--salida", required=True, help="Directorio de salida para artefactos e informe.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "generar":
        from roboadvisor.generador import generate_las_file

        result = generate_las_file(Path(args.config), Path(args.salida))
        summary = {
            "status": "ok",
            "las_path": str(result.las_path),
            "manifest_path": str(result.manifest_path),
            "sha256": result.document.sha256,
            "n_rows": int(result.document.prices.shape[0]),
            "n_assets": int(result.document.prices.shape[1]),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "entrenar-validar":
        from roboadvisor.nucleo import run_train_validate_pipeline

        result = run_train_validate_pipeline(
            las_path=Path(args.entrada),
            config_path=Path(args.config),
            output_dir=Path(args.salida),
        )
        print(json.dumps(result["cli_summary"], indent=2, ensure_ascii=False))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

