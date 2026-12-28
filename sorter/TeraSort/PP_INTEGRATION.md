# Bundled TeraSort source

This runtime/package source was copied from [ayalab1/TeraSort](https://github.com/ayalab1/TeraSort), branch `feature/3d-geometry-pp` (PR #2, stacked on PR #1 `codex/preprocess-bounded-nt`), commit `67514020da7ed82567be2d8406cb61134c5005ce`. The tracked `src/terasort` package, `pyproject.toml`, `README.md`, the installer/bridge scripts, `scripts/phy_plugins/physical_neighbors.py` and `docs/three_d_geometry.md` are copied byte-for-byte. Re-copy from the merged upstream commit once PR #1 and PR #2 land. The upstream GPL-3.0-only license is retained in `LICENSE`.

PreprocessPipeline defaults **Sorter path** to this directory. The source does not contain a ready Python environment. On Linux, from the PreprocessPipeline checkout:

```bash
bash sorter/TeraSort/scripts/install-linux.sh
sorter/TeraSort/.venv/bin/python sorter/TeraSort/scripts/build_cublas_bridge_linux.py
```

The second command is needed only when selecting the `cublas` backend. The installer checks the NVIDIA driver, installs dependencies into this directory's `.venv`, and performs its own CUDA checks. PreprocessPipeline never runs that installer automatically. For a preexisting separate environment, set `PREPROCESS_TERASORT_PYTHON` before starting PreprocessPipeline.
