"""Build the CUDA top-K module.

Usage: python native/topk/build.py [--cuda DIR]

--cuda is the prefix that holds nvcc: a CUDA toolkit folder, or a conda environment with cuda-nvcc installed.
Works with MSVC on Windows (needs VS 2019 or 2022 build tools) and with GCC on Linux.
"""
import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11

HERE = Path(__file__).parent
OUT = HERE / "build"


def msvc_env() -> dict:
    """The environment that vcvars64.bat sets up."""
    where = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    root = subprocess.run([where, "-latest", "-products", "*", "-property", "installationPath"], capture_output=True,
                          text=True, check=True).stdout.strip().splitlines()[0]
    out = subprocess.run(f'"{root}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul && set', shell=True, capture_output=True,
                         text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", default=os.environ.get("CUDA_PATH", ""))
    p.add_argument("--arch", default="native", help="compute capability, for example 75; native = the local GPU")
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    win = sys.platform == "win32"
    base = Path(a.cuda) if a.cuda else None
    names = [base / "Library/bin/nvcc.exe", base / "bin/nvcc.exe", base / "bin/nvcc"] if base else []
    nvcc = next((str(n) for n in names if n.exists()), None) or shutil.which("nvcc")
    if not nvcc:
        sys.exit("nvcc not found: pass --cuda")
    env = msvc_env() if win else dict(os.environ)
    env["PATH"] = str(Path(nvcc).parent) + os.pathsep + env.get("PATH", env.get("Path", ""))
    arch = a.arch
    if arch == "native":
        arch = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                              text=True, check=True).stdout.split()[0].replace(".", "")
    inc = [f"-I{HERE}", f"-I{pybind11.get_include()}", f"-I{sysconfig.get_paths()['include']}"]
    mod = OUT / ("mfr_topk" + sysconfig.get_config_var("EXT_SUFFIX"))
    cmd = [nvcc, "-O3", "-std=c++17", "-gencode", f"arch=compute_{arch},code=sm_{arch}", *inc, str(HERE / "topk.cu"),
           str(HERE / "bind.cpp"), "-shared", "-o", str(mod)]
    if win:
        cmd += ["-Xcompiler", "/EHsc /MD /wd4819", f"-L{Path(sys.base_prefix) / 'libs'}"]
    else:
        cmd += ["-Xcompiler", "-fPIC -fvisibility=hidden"]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=OUT)
    print("built", mod)


if __name__ == "__main__":
    main()
