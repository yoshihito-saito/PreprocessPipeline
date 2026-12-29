"""Verify an editable full installation without starting the GUI or reading recordings."""
from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
import sys
import sysconfig

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]


def verify_git_source(requirement: str) -> str:
    req = Requirement(requirement)
    url, _, revision = (req.url or "").rpartition("@")
    dist = metadata.distribution(req.name)
    receipt = json.loads(dist.read_text("direct_url.json") or "{}")
    vcs = receipt.get("vcs_info", {})
    expected = url.removeprefix("git+").removesuffix(".git")
    if (len(revision) != 40 or vcs.get("vcs") != "git" or vcs.get("commit_id") != revision
            or receipt.get("url", "").removesuffix(".git") != expected):
        raise SystemExit(
            f"{req.name} {dist.version} does not have the required Git provenance ({req.url}). "
            "Run python scripts/setup_uv.py --active in the intended environment."
        )
    print(req.name, dist.version, revision)
    return revision


def main() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    dist = metadata.distribution(project["name"])
    source = json.loads(dist.read_text("direct_url.json") or "{}")
    import src

    print(sys.executable, dist.version, src.__file__)
    if (not source.get("dir_info", {}).get("editable")
            or Path(src.__file__).resolve() != ROOT / "src" / "__init__.py"
            or dist.version != project["version"] or src.__version__ != dist.version):
        raise SystemExit(f"Expected an editable installation of {ROOT} at version {project['version']}.")
    pins = list(project["optional-dependencies"]["lfp"])
    overrides = (ROOT / "requirements.lfp-overrides.txt").read_text(encoding="utf-8").splitlines()
    pins.extend(line.strip() for line in overrides if line.strip() and not line.startswith("#"))
    revisions = {Requirement(pin).name: verify_git_source(pin) for pin in pins}

    scripts = Path(sysconfig.get_path("scripts"))
    entries = {ep.name: ep for ep in dist.entry_points if ep.group == "console_scripts"}
    for name, target in project["scripts"].items():
        launcher = scripts / (name + ".exe" if sys.platform == "win32" else name)
        entry = entries.get(name)
        if not launcher.is_file() or not entry or entry.value != target or not callable(entry.load()):
            raise SystemExit(f"Missing or incorrect launcher: {launcher} -> {target}")

    # Exercise lazy imports used by Behavior, the LFP writer and all four detectors.
    import imageio.v3
    import imageio_ffmpeg
    import tables
    from spikeinterface.core.job_tools import ChunkRecordingExecutor, fix_job_kwargs
    from spikeinterface.core.recording_tools import _init_binary_worker, _write_binary_chunk
    from src.preprocess.gui import app
    from src.preprocess.gui.lfp_detection import NEURO_PY_REVISION
    from neuro_py.detectors.delta_wave import detect_delta_waves
    from neuro_py.detectors.dentate_spike import DetectDS, nel
    from neuro_py.detectors.sharp_wave_ripple import detect_sharp_wave_ripples
    from neuro_py.io.matlab import load_mat
    from neuro_py.lfp.theta_cycles import _detect_bycycle_features, filter_signal
    from neuro_py.raw.spike_sorting import phy_log_to_epocharray

    if NEURO_PY_REVISION != revisions["neuro-analysis-py"]:
        raise SystemExit("The detector output revision disagrees with the installed neuro_py source.")
    print("OK: editable checkout, launchers, GUI, Behavior, LFP writer and detector imports")


if __name__ == "__main__":
    main()
