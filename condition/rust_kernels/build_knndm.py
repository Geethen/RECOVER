"""Build pyKNNDM's Rust kernels (knndm_rs.dll) at the commit pinned in the root pixi.toml.

Without them, knndm falls back to its pure-Python k-means: the spatial cross-validation folds of stage 4 are
bit-identical, but a large bioregion takes hours instead of seconds. The root environment loads the DLL from
python/knndm_rs.dll through KNNDM_RS_LIB (root pixi.toml, win-64 activation).

Needs git and network access to GitHub. Uses the rust-lld set-up of this folder (see .cargo/config.toml): the link
flags are passed with absolute paths because rustc runs in the pyKNNDM checkout, not in this folder.
Run: cd condition/rust_kernels && pixi run build-knndm
"""
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "_knndm"
URL = "https://github.com/Geethen/pyKNNDM.git"
TARGET = "x86_64-pc-windows-gnu"


def pinned_rev() -> str:
    """The pyKNNDM commit of the root pixi.toml, so that the kernels match the installed Python package."""
    cfg = tomllib.loads((HERE.parent.parent / "pixi.toml").read_text(encoding="utf-8"))
    return cfg["pypi-dependencies"]["knndm"]["rev"]


def git(*args):
    subprocess.run(["git", *args], check=True)


def main():
    rev = pinned_rev()
    if not (SRC / ".git").is_dir():
        if SRC.exists():                                  # a clone that was interrupted
            shutil.rmtree(SRC)
        git("clone", "-q", URL, str(SRC))
    if subprocess.run(["git", "-C", str(SRC), "cat-file", "-e", f"{rev}^{{commit}}"],
                      capture_output=True).returncode != 0:
        git("-C", str(SRC), "fetch", "-q", "origin")
    git("-C", str(SRC), "checkout", "-q", rev)

    env_root = Path(os.environ.get("CONDA_PREFIX", HERE / ".pixi" / "envs" / "default"))
    lib = env_root / "Library"
    gcc = sorted((lib / "lib" / "gcc" / "x86_64-w64-mingw32").iterdir(),
                 key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)])[-1]
    flags = ["-C", "linker-flavor=ld", "-C", "link-self-contained=yes", "-C", "link-arg=-mi386pep",
             "-L", f"native={lib / 'x86_64-w64-mingw32' / 'sysroot' / 'usr' / 'lib'}", "-L", f"native={gcc}"]
    env = {**os.environ, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}
    subprocess.run(["cargo", "build", "--release", "--manifest-path", str(SRC / "Cargo.toml"),
                    "--target-dir", str(HERE / "target" / "knndm")], check=True, env=env, cwd=HERE)
    dll = HERE / "target" / "knndm" / TARGET / "release" / "knndm_rs.dll"
    shutil.copy2(dll, HERE / "python" / "knndm_rs.dll")
    print(f"built pyKNNDM {rev[:12]} kernels: {HERE / 'python' / 'knndm_rs.dll'}")


if __name__ == "__main__":
    sys.exit(main())
