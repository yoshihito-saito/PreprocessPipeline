import ast
import configparser
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from packaging.requirements import Requirement
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
spec = importlib.util.spec_from_file_location("setup_env", ROOT / "scripts/setup_env.py")
setup_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup_env)

uv_spec = importlib.util.spec_from_file_location("setup_uv", ROOT / "scripts/setup_uv.py")
setup_uv = importlib.util.module_from_spec(uv_spec)
uv_spec.loader.exec_module(setup_uv)


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_environment_supplies_vendored_dependencies_without_kilosort_distribution(platform):
    env = yaml.safe_load((ROOT / f"environment.{platform}.yml").read_text())
    requirements = []
    for entry in env["dependencies"]:
        requirements.extend(entry["pip"] if isinstance(entry, dict) else [entry])
    names = {re.split(r"[<>=\s]", entry, maxsplit=1)[0].lower() for entry in requirements}
    if "pytables" in names:
        names.add("tables")
    core = {req.name.lower() for req in map(Requirement, PROJECT["dependencies"])
            if not req.marker or req.marker.evaluate({"python_version": "3.11"})}
    assert core | {"git", "uv"} <= names
    assert not {"nelpy", "neuro-analysis-py"} & names
    tree = ast.parse((ROOT / "sorter/Kilosort4/setup.py").read_text())
    deps = next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "install_deps" for t in node.targets))
    needed = {dep.split(">=")[0] for dep in deps} | {"packaging"}
    if platform == "windows":
        needed.remove("torch")  # Installed by install_torch.py after Conda.
        assert {"faiss-cpu==1.13.0", "neo==0.14.4", "quantities==0.16.4",
                "spikeinterface==0.103.2"} <= set(requirements)
    assert needed <= names
    assert not any(entry.lower().startswith("kilosort") for entry in requirements)
    assert "klustakwik2" not in names  # Optional legacy sorter, not a pipeline dependency.
    if platform == "linux":
        assert "phy @ git+https://github.com/cortex-lab/phy.git@1ddcd015e0382c3fc0ba20cd99dd5b8771bb8702" in requirements
        assert not any(entry.startswith("phy==") for entry in requirements)
        assert "--extra-index-url https://download.pytorch.org/whl/cu130" in requirements
        assert "torch==2.9.1+cu130" in requirements


def test_missing_source_fails_early(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_env, "REPO_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="Vendored Kilosort4 source is missing"):
        setup_env._vendored_kilosort_root()


def test_verification_prefers_checkout_over_installed_package(tmp_path, monkeypatch):
    root = tmp_path / "checkout with spaces"
    package = root / "sorter/Kilosort4/kilosort"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("__version__ = '4.1.2'\n")
    shadow = tmp_path / "site-packages/kilosort"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("raise RuntimeError('wrong Kilosort')\n")
    monkeypatch.setenv("PYTHONPATH", str(shadow.parent))
    monkeypatch.setattr(setup_env, "REPO_ROOT", root)
    def run(conda, env_name, cmd):
        result = subprocess.run([sys.executable, *cmd[1:]], check=True, capture_output=True, text=True)
        assert "vendored_kilosort_ok" in result.stdout
        assert str(package) in result.stdout
    monkeypatch.setattr(setup_env, "_conda_run", run)
    setup_env._verify_vendored_kilosort("conda", "preprocess")


def test_partial_environment_is_updated(monkeypatch):
    calls = []
    monkeypatch.setattr(setup_env, "_conda_env_exists", lambda *args: True)
    monkeypatch.setattr(setup_env, "_run", lambda cmd, **kwargs: calls.append(cmd))
    setup_env._create_or_update_env("conda", setup_env.LINUX_ENV_FILE, "preprocess")
    assert calls == [["conda", "env", "update", "--name", "preprocess", "--file",
                      str(setup_env.LINUX_ENV_FILE)]]


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_setup_checks_vendored_source_after_stack(platform, monkeypatch):
    from argparse import Namespace
    events = []
    monkeypatch.setattr(setup_env, "parse_args", lambda: Namespace(
        platform=platform, env_name="preprocess", force_recreate=False, torch_channel="cpu"))
    monkeypatch.setattr(setup_env, "_create_or_update_env", lambda *a: events.append("create"))
    monkeypatch.setattr(setup_env, "_conda_run", lambda *a: events.append(a[-1]))
    monkeypatch.setattr(setup_env, f"_verify_{platform}_stack", lambda *a: events.append("stack"))
    monkeypatch.setattr(setup_env, "_verify_vendored_kilosort", lambda *a: events.append("kilosort"))
    setup_env.main()
    assert events[0] == "create"
    assert events[-3:] == [["python", "scripts/setup_uv.py", "--active"], "stack", "kilosort"]


@pytest.mark.parametrize("system,relative_python", [("Linux", "bin/python"), ("Windows", "Scripts/python.exe")])
@pytest.mark.parametrize("existing", [False, True])
def test_uv_targets_venv_and_preserves_existing_environment(tmp_path, monkeypatch, system, relative_python, existing):
    monkeypatch.setattr(setup_uv, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(setup_uv.platform, "system", lambda: system)
    monkeypatch.setattr(setup_uv.shutil, "which", lambda name: name)
    monkeypatch.setattr(sys, "argv", ["setup_uv.py", "--torch-backend", "cpu"])
    monkeypatch.setenv("CONDA_PREFIX", "/unrelated/conda")
    package = tmp_path / "sorter/Kilosort4/kilosort"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    python = tmp_path / ".venv" / relative_python
    if existing:
        python.parent.mkdir(parents=True)
        python.touch()
        (tmp_path / ".venv/pyvenv.cfg").touch()
    calls = []
    monkeypatch.setattr(setup_uv, "_run", lambda cmd: calls.append(cmd))
    setup_uv.main()
    assert any(cmd[:2] == ["uv", "venv"] for cmd in calls) is not existing
    install = next(cmd for cmd in calls if cmd[:3] == ["uv", "pip", "install"])
    assert install[install.index("--python") + 1] == str(python)
    assert install[install.index("--torch-backend") + 1] == "cpu"
    assert install[install.index("--overrides") + 1] == str(tmp_path / "requirements.lfp-overrides.txt")
    assert ["uv", "pip", "check", "--python", str(python)] in calls
    assert [str(python), "-I", "scripts/check_install.py"] in calls
    assert calls[-1][0] == str(python)
    assert "import kilosort" in calls[-1][-1]


def test_active_conda_only_refreshes_project_and_detectors(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(setup_uv.shutil, "which", lambda name: name)
    monkeypatch.setattr(sys, "argv", ["setup_uv.py", "--active"])
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(setup_uv, "_run", calls.append)
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path))
    (tmp_path / "conda-meta").mkdir()
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "base")
    with pytest.raises(SystemExit, match="Activate"):
        setup_uv.main()
    assert not calls
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "preprocess")
    setup_uv.main()
    install = next(cmd for cmd in calls if cmd[:3] == ["uv", "pip", "install"])
    assert install[install.index("--python") + 1] == sys.executable
    assert install[-2:] == ["-e", ".[lfp]"]
    assert {"--overrides", "neuro-analysis-py", "nelpy"} <= set(install)
    assert not {"torch", "--no-deps", "-r"} & set(install)
    assert not any("venv" in cmd for cmd in calls)
    assert calls[-2] == [sys.executable, "-I", "-m", "pip", "check"]
    assert calls[-1] == [sys.executable, "-I", "scripts/check_install.py"]


def test_uv_missing_tool_fails_before_mutation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["setup_uv.py"])
    monkeypatch.setattr(setup_uv.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup_uv.shutil, "which", lambda name: None)
    monkeypatch.setattr(setup_uv, "_run", lambda cmd: pytest.fail("unexpected mutation"))
    with pytest.raises(SystemExit, match="uv was not found"):
        setup_uv.main()


def test_uv_refuses_to_replace_non_environment_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["setup_uv.py"])
    monkeypatch.setattr(setup_uv, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(setup_uv.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup_uv.shutil, "which", lambda name: name)
    package = tmp_path / "sorter/Kilosort4/kilosort"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (tmp_path / ".venv").mkdir()
    marker = tmp_path / ".venv/keep.txt"
    marker.write_text("user data")
    monkeypatch.setattr(setup_uv, "_run", lambda cmd: pytest.fail("unexpected mutation"))
    with pytest.raises(SystemExit, match="not a usable virtual environment"):
        setup_uv.main()
    assert marker.read_text() == "user data"


def test_uv_requirements_cover_sorter_and_preserve_git_sources():
    entries = [line.strip() for line in (ROOT / "requirements.uv.txt").read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    assert "-e .[dev,notebook,lfp]" in entries
    reqs = {req.name.lower(): req for req in map(Requirement, (x for x in entries if not x.startswith("-e ")))}
    tree = ast.parse((ROOT / "sorter/Kilosort4/setup.py").read_text())
    deps = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "install_deps" for t in n.targets))
    assert {Requirement(d).name.lower() for d in deps} <= reqs.keys()
    assert str(reqs["torch"].specifier) == "==2.9.1"
    assert reqs["phy"].url.endswith("@1ddcd015e0382c3fc0ba20cd99dd5b8771bb8702")
    assert not {"kilosort", "klustakwik2", "nelpy", "neuro-analysis-py"} & reqs.keys()


def test_detector_git_receipts_reject_same_version_archives(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_install", ROOT / "scripts/check_install.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    pins = PROJECT["optional-dependencies"]["lfp"] + [
        line for line in (ROOT / "requirements.lfp-overrides.txt").read_text().splitlines()
        if line and not line.startswith("#")]
    assert {Requirement(pin).name for pin in pins} == {"neuro-analysis-py", "nelpy"}
    for pin in pins:
        url, revision = Requirement(pin).url.removeprefix("git+").rsplit("@", 1)
        assert re.fullmatch("[0-9a-f]{40}", revision)
        receipt = {"url": "file:///local.zip", "archive_info": {}}
        dist = SimpleNamespace(version="0.2.0", read_text=lambda name: json.dumps(receipt))
        monkeypatch.setattr(check.metadata, "distribution", lambda name: dist)
        with pytest.raises(SystemExit, match="Git provenance"):
            check.verify_git_source(pin)
        receipt = {"url": url, "vcs_info": {"vcs": "git", "commit_id": revision}}
        assert check.verify_git_source(pin) == revision


def test_wheel_from_tracked_sources_contains_gui_and_launchers(tmp_path):
    # Build without resolving packages or writing build products into the checkout.
    pytest.importorskip("setuptools", minversion="68")
    pytest.importorskip("wheel")
    files = subprocess.check_output(
        ["git", "ls-files", "--", "src", "README.md", "pyproject.toml"], cwd=ROOT, text=True
    ).splitlines()
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
                   cwd=tmp_path, check=True)
    wheel, = (tmp_path / "dist").glob("*.whl")
    with ZipFile(wheel) as archive:
        contents = set(archive.namelist())
        assert {name for name in files if name.startswith("src/")} <= contents
        assert {"src/preprocess/gui/task_progress.py", "src/preprocess/gui/lfp_detection.py",
                "src/preprocess/gui/assets/check-light.svg", "src/preprocess/gui/assets/check-orange.svg",
                "src/preprocess/gui/assets/chevron-down.svg", "src/preprocess/wildx_clock_bridge.cs"} <= contents
        entry_file, = (name for name in contents if name.endswith(".dist-info/entry_points.txt"))
        entries = configparser.ConfigParser()
        entries.read_string(archive.read(entry_file).decode())
        assert dict(entries["console_scripts"]) == PROJECT["scripts"]
