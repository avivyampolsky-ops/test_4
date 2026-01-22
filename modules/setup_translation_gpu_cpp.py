from __future__ import annotations

# Build in-place from this directory:
#   python setup_translation_gpu_cpp.py build_ext --inplace
# Requires: pybind11 and OpenCV (with CUDA headers/libs) available in the active env.

import subprocess
import sys
from pathlib import Path

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext


def _pkg_config_flags(package: str) -> dict:
    try:
        output = subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", package],
            text=True,
        ).strip()
    except Exception:
        return {
            "include_dirs": [],
            "library_dirs": [],
            "libraries": [],
            "extra_compile_args": [],
            "extra_link_args": [],
        }

    include_dirs = []
    library_dirs = []
    libraries = []
    extra_compile_args = []
    extra_link_args = []

    for flag in output.split():
        if flag.startswith("-I"):
            include_dirs.append(flag[2:])
        elif flag.startswith("-L"):
            library_dirs.append(flag[2:])
        elif flag.startswith("-l"):
            libraries.append(flag[2:])
        else:
            extra_compile_args.append(flag)
            extra_link_args.append(flag)

    return {
        "include_dirs": include_dirs,
        "library_dirs": library_dirs,
        "libraries": libraries,
        "extra_compile_args": extra_compile_args,
        "extra_link_args": extra_link_args,
    }

# --- OpenCV Configuration ---
opencv_flags = _pkg_config_flags("opencv4")
if not opencv_flags["include_dirs"]:
    opencv_flags = _pkg_config_flags("opencv")
env_include = Path(sys.prefix) / "include" / "opencv4"
if env_include.exists():
    opencv_flags["include_dirs"].insert(0, str(env_include))
if "/usr/include/opencv4" not in opencv_flags["include_dirs"]:
    if Path("/usr/include/opencv4/opencv2/core.hpp").exists():
        opencv_flags["include_dirs"].append("/usr/include/opencv4")
env_lib = Path(sys.prefix) / "lib"
if env_lib.exists():
    opencv_flags["library_dirs"].insert(0, str(env_lib))
    opencv_flags["extra_link_args"].append(f"-Wl,-rpath,{env_lib}")

if env_include.exists():
    opencv_flags["include_dirs"] = [
        d for d in opencv_flags["include_dirs"]
        if d not in ("/usr/include/opencv4", "/usr/local/include/opencv4")
    ]

required_opencv_libs = [
    "opencv_core",
    "opencv_imgproc",
    "opencv_video",
    "opencv_calib3d",
    "opencv_features2d",
    "opencv_flann",
    "opencv_cudaarithm",
    "opencv_cudabgsegm",
    "opencv_cudafilters",
    "opencv_cudaimgproc",
    "opencv_cudawarping",
    "opencv_xfeatures2d",
]
existing_libs = set(opencv_flags["libraries"])
for lib in required_opencv_libs:
    if lib not in existing_libs:
        opencv_flags["libraries"].append(lib)

# --- NVIDIA VPI Configuration ---
vpi_flags = {
    "include_dirs": [],
    "library_dirs": [],
    "libraries": [],
    "extra_compile_args": [],
    "extra_link_args": [],
}
found_vpi = False
for vpi_pkg in ["vpi3", "vpi2", "vpi"]:
    flags = _pkg_config_flags(vpi_pkg)
    if flags["include_dirs"] or flags["libraries"]:
        print(f"Found NVIDIA VPI via pkg-config: {vpi_pkg}")
        vpi_flags = flags
        found_vpi = True
        # Add define to enable VPI code paths
        vpi_flags["extra_compile_args"].append("-DENABLE_VPI")
        break

if not found_vpi:
    # Fallback check: look for /opt/nvidia/vpiX
    # This is a heuristic if pkg-config is missing but libraries exist
    vpi_candidates = sorted(Path("/opt/nvidia").glob("vpi*"), reverse=True)
    for vpi_path in vpi_candidates:
        inc = vpi_path / "include"
        lib = vpi_path / "lib64"
        if inc.exists() and lib.exists():
            print(f"Found NVIDIA VPI at: {vpi_path}")
            vpi_flags["include_dirs"].append(str(inc))
            vpi_flags["library_dirs"].append(str(lib))
            vpi_flags["libraries"].append("nvvpi")
            vpi_flags["extra_link_args"].append(f"-Wl,-rpath,{lib}")
            vpi_flags["extra_compile_args"].append("-DENABLE_VPI")
            found_vpi = True
            break

if not found_vpi:
    print("NVIDIA VPI not found. Building without VPI support.")

# Combine flags for translation module (needs VPI)
translation_flags = {
    "include_dirs": opencv_flags["include_dirs"] + vpi_flags["include_dirs"],
    "library_dirs": opencv_flags["library_dirs"] + vpi_flags["library_dirs"],
    "libraries": opencv_flags["libraries"] + vpi_flags["libraries"],
    "extra_compile_args": opencv_flags["extra_compile_args"] + vpi_flags["extra_compile_args"],
    "extra_link_args": opencv_flags["extra_link_args"] + vpi_flags["extra_link_args"],
}

# Remove duplicates while preserving order
def _dedupe(seq):
    seen = set()
    return [x for x in seq if not (x in seen or seen.add(x))]

for k in translation_flags:
    translation_flags[k] = _dedupe(translation_flags[k])


ext_modules = [
    Pybind11Extension(
        "_translation_gpu_cpp",
        [str(Path(__file__).parent / "translation_gpu_cpp.cpp")],
        include_dirs=translation_flags["include_dirs"],
        library_dirs=translation_flags["library_dirs"],
        libraries=translation_flags["libraries"],
        extra_compile_args=translation_flags["extra_compile_args"],
        extra_link_args=translation_flags["extra_link_args"],
        cxx_std=17,
    ),
    Pybind11Extension(
        "_detector_cpp",
        [str(Path(__file__).parent / "detector_cpp.cpp")],
        include_dirs=opencv_flags["include_dirs"],
        library_dirs=opencv_flags["library_dirs"],
        libraries=opencv_flags["libraries"],
        extra_compile_args=opencv_flags["extra_compile_args"],
        extra_link_args=opencv_flags["extra_link_args"],
        cxx_std=17,
    ),
    Pybind11Extension(
        "_register_detect_cpp",
        [str(Path(__file__).parent / "register_detect_cpp.cpp")],
        include_dirs=opencv_flags["include_dirs"],
        library_dirs=opencv_flags["library_dirs"],
        libraries=opencv_flags["libraries"],
        extra_compile_args=opencv_flags["extra_compile_args"],
        extra_link_args=opencv_flags["extra_link_args"],
        cxx_std=17,
    ),
]

setup(
    name="translation_gpu_cpp",
    version="0.0.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
