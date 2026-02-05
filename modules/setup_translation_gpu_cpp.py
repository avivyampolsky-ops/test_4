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

# --- CudaSift Configuration ---
cudasift_flags = {
    "include_dirs": [],
    "library_dirs": [],
    "libraries": [],
    "extra_compile_args": [],
    "extra_link_args": [],
}

# Robust source file detection:
# If running as 'setup.py' from root (Docker), sources are in 'modules/'.
# If running in-place from 'modules/', sources are in current dir.
base_path = Path(__file__).parent
source_prefix = base_path
if not (base_path / "translation_gpu_cpp.cpp").exists():
    # Maybe we are at root and sources are in modules/
    if (base_path / "modules" / "translation_gpu_cpp.cpp").exists():
        source_prefix = base_path / "modules"

# Look for CudaSift in extern/CudaSift (relative to project root)
# If setup.py is in modules/, root is parent. If setup.py is in root, root is current.
project_root = Path(__file__).parent
if (project_root / "modules").exists(): # We are likely at root
    pass
elif (project_root.parent / "modules").exists(): # We are likely in modules/
    project_root = project_root.parent

cudasift_root = project_root / "extern" / "CudaSift"
if (cudasift_root / "cudaSift.h").exists():
    print(f"Found CudaSift at: {cudasift_root}")
    cudasift_flags["include_dirs"].append(str(cudasift_root))
    cudasift_flags["library_dirs"].append(str(cudasift_root))
    cudasift_flags["libraries"].append("cudaSift")
    # Need cudart for CudaSift
    cudasift_flags["libraries"].append("cudart")
    # Enable CudaSift path
    cudasift_flags["extra_compile_args"].append("-DENABLE_CUDASIFT")

    # Add CUDA includes (standard L4T/Jetson location)
    cuda_inc = Path("/usr/local/cuda/include")
    if cuda_inc.exists():
        cudasift_flags["include_dirs"].append(str(cuda_inc))

    cuda_lib = Path("/usr/local/cuda/lib64")
    if cuda_lib.exists():
        cudasift_flags["library_dirs"].append(str(cuda_lib))
        cudasift_flags["extra_link_args"].append(f"-Wl,-rpath,{cuda_lib}")
else:
    print("CudaSift not found in extern/CudaSift. Building without GPU SIFT support.")

# Combine flags for translation module
translation_flags = {
    "include_dirs": opencv_flags["include_dirs"] + cudasift_flags["include_dirs"],
    "library_dirs": opencv_flags["library_dirs"] + cudasift_flags["library_dirs"],
    "libraries": opencv_flags["libraries"] + cudasift_flags["libraries"],
    "extra_compile_args": opencv_flags["extra_compile_args"] + cudasift_flags["extra_compile_args"],
    "extra_link_args": opencv_flags["extra_link_args"] + cudasift_flags["extra_link_args"],
}

# Remove duplicates
def _dedupe(seq):
    seen = set()
    return [x for x in seq if not (x in seen or seen.add(x))]

for k in translation_flags:
    translation_flags[k] = _dedupe(translation_flags[k])


# IMPORTANT: When running 'pip install .' from root (using this as setup.py via copy in Docker),
# or running 'python setup_translation_gpu_cpp.py build_ext --inplace',
# we want the modules to be Importable as 'modules._translation_gpu_cpp' OR just '_translation_gpu_cpp'
# depending on how the python code imports it.
# The python code uses: 'from ._translation_gpu_cpp import ...' inside 'modules/' package.
# If built inplace, the .so file sits next to the python file, so 'import _translation_gpu_cpp' works relative.
# If installed via pip, it needs to be part of the 'modules' package to be importable as 'modules._translation_gpu_cpp'.
# To fix the package structure for global install, we define the package name.

ext_modules = [
    Pybind11Extension(
        "modules._translation_gpu_cpp",
        [str(source_prefix / "translation_gpu_cpp.cpp")],
        include_dirs=translation_flags["include_dirs"],
        library_dirs=translation_flags["library_dirs"],
        libraries=translation_flags["libraries"],
        extra_compile_args=translation_flags["extra_compile_args"],
        extra_link_args=translation_flags["extra_link_args"],
        cxx_std=17,
    ),
    Pybind11Extension(
        "modules._detector_cpp",
        [str(source_prefix / "detector_cpp.cpp")],
        include_dirs=opencv_flags["include_dirs"],
        library_dirs=opencv_flags["library_dirs"],
        libraries=opencv_flags["libraries"],
        extra_compile_args=opencv_flags["extra_compile_args"],
        extra_link_args=opencv_flags["extra_link_args"],
        cxx_std=17,
    ),
    Pybind11Extension(
        "modules._register_detect_cpp",
        [str(source_prefix / "register_detect_cpp.cpp")],
        include_dirs=opencv_flags["include_dirs"],
        library_dirs=opencv_flags["library_dirs"],
        libraries=opencv_flags["libraries"],
        extra_compile_args=opencv_flags["extra_compile_args"],
        extra_link_args=opencv_flags["extra_link_args"],
        cxx_std=17,
    ),
]

setup(
    name="atr_vmd_modules",
    version="0.0.0",
    packages=["modules"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
