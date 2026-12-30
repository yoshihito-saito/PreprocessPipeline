"""Set up .venv, or refresh only the application in an activated environment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--torch-backend", choices=("cu130", "cu128", "cu126", "cpu"),
                      help="PyTorch backend for .venv (default: cu130).")
    mode.add_argument("--active", action="store_true",
                      help="Update the editable project and LFP dependencies in this Python environment.")
    args = parser.parse_args()
    system = platform.system()
    if system not in {"Linux", "Windows"}:
        raise SystemExit("uv setup supports Linux and Windows.")
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv was not found. Install uv and put it on PATH, then rerun setup.")
    if shutil.which("git") is None:
        raise SystemExit("Git was not found on PATH. The pinned detector sources require Git.")
    sorter_root = REPO_ROOT / "sorter" / "Kilosort4"
    if not (sorter_root / "kilosort" / "__init__.py").is_file():
        raise SystemExit(f"Vendored Kilosort4 source is missing: {sorter_root}")
    venv = REPO_ROOT / ".venv"
    if args.active:
        prefix = Path(sys.prefix)
        conda = os.environ.get("CONDA_PREFIX")
        if sys.prefix == sys.base_prefix and not (
            conda and Path(conda).resolve() == prefix.resolve()
            and (prefix / "conda-meta").is_dir() and os.environ.get("CONDA_DEFAULT_ENV") != "base"
        ):
            raise SystemExit("Activate the target Conda environment or virtualenv before using --active.")
        python = Path(sys.executable)
        install = ["-e", ".[lfp]"]
    else:
        python = venv / ("Scripts/python.exe" if system == "Windows" else "bin/python")
        if not venv.exists():
            _run([uv, "venv", "--python", "3.11", str(venv)])
        elif not python.is_file() or not (venv / "pyvenv.cfg").is_file():
            raise SystemExit(f"Existing {venv} is not a usable virtual environment; inspect it before retrying.")
        install = ["--torch-backend", args.torch_backend or "cu130", "--reinstall-package", "torch",
                   "--reinstall-package", "torchvision", "-r", str(REPO_ROOT / "requirements.uv.txt")]
    # Never silently reuse an environment with different Python semantics.
    _run([str(python), "-c",
          "import sys; assert sys.version_info[:2] == (3, 11), 'This setup requires Python 3.11'"])
    # Replace same-version local archives too. The version alone cannot identify a Git source.
    _run([uv, "pip", "install", "--python", str(python),
          "--overrides", str(REPO_ROOT / "requirements.lfp-overrides.txt"),
          "--reinstall-package", "preprocess-pipeline", "--reinstall-package", "neuro-analysis-py",
          "--reinstall-package", "nelpy", *install])
    # Some Conda Qt builds ship METADATA without a wheel's WHEEL file.
    if args.active and (Path(sys.prefix) / "conda-meta").is_dir():
        _run([str(python), "-I", "-m", "pip", "check"])
    else:
        _run([uv, "pip", "check", "--python", str(python)])
    _run([str(python), "-I", "scripts/check_install.py"])
    if args.active:
        return
    code = (
        "import sys; from pathlib import Path; "
        "import torch, numpy, scipy, spikeinterface, phy; "
        f"root = Path({str(sorter_root.resolve())!r}); "
        "sys.path.insert(0, str(root)); import kilosort; "
        "assert Path(kilosort.__file__).resolve() == root / 'kilosort' / '__init__.py'; "
        "print('stack_ok', torch.__version__, 'cuda_available', torch.cuda.is_available()); "
        "print('vendored_kilosort_ok', kilosort.__file__)"
    )
    _run([str(python), "-c", code])
    print(f"Setup complete. Activate {venv} and run preprocess-gui.")


if __name__ == "__main__":
    main()
