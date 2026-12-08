"""Script de verificacion unificado (analisis estatico, pruebas rapidas y corrida de referencia)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _run(cmd: list[str], cwd: Path) -> None:
    print(f">>> {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Harness de verificacion roboadvisor.")
    parser.add_argument(
        "--modo",
        choices=("rapidas", "referencia", "todo"),
        default="todo",
        help="Separa pruebas rapidas de la corrida de referencia.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    if args.modo in ("rapidas", "todo"):
        ruff_exe = Path(python_exe).parent / "Scripts" / "ruff.exe"
        if ruff_exe.exists():
            _run([str(ruff_exe), "check", "src", "tests", "scripts"], repo_root)
        else:
            _run([python_exe, "-m", "ruff", "check", "src", "tests", "scripts"], repo_root)
        _run([python_exe, "-m", "pytest"], repo_root)

    if args.modo in ("referencia", "todo"):
        with tempfile.TemporaryDirectory(prefix="roboadvisor_ref_") as tmp_str:
            tmp_dir = Path(tmp_str)
            las_file = tmp_dir / "paso1" / "mercado.las"
            _run(
                [
                    python_exe,
                    "-m",
                    "roboadvisor",
                    "generar",
                    "--config",
                    str(repo_root / "configs" / "base.json"),
                    "--salida",
                    str(las_file),
                ],
                repo_root,
            )
            isolated_dir = tmp_dir / "paso2_aislado"
            isolated_dir.mkdir(parents=True, exist_ok=True)
            copied_las = isolated_dir / "mercado.las"
            shutil.copy2(las_file, copied_las)
            out_dir = isolated_dir / "corrida"
            _run(
                [
                    python_exe,
                    "-m",
                    "roboadvisor",
                    "entrenar-validar",
                    "--entrada",
                    str(copied_las),
                    "--config",
                    str(repo_root / "configs" / "base.json"),
                    "--salida",
                    str(out_dir),
                ],
                isolated_dir,
            )

    print("VERIFICACION COMPLETADA CON EXITO.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

