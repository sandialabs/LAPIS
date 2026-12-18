# LAPIS

Linear Algebra Performance through Intermediate Subprograms (LAPIS) is a compiler infrastructure based on MLIR for linear algebra that targets both high productivity and performance portability.

## Configuring and Building

### Set up workspace directory
```
# Can have any name, but Workspace is used here
mkdir Workspace
cd Workspace
export WORKSPACE=`pwd`
```

### Get source code and dependencies

* LAPIS: this repository, main branch
* [llvm-project](https://github.com/llvm/llvm-project.git): required, version bcd8819aee05.
* [kokkos](https://github.com/kokkos/kokkos): required for building and running the generated C++ code. Any recent release or develop branch will work.
* [torch-mlir](https://github.com/llvm/torch-mlir.git): optional, version 17ae730d. 
  This also requires torch 2.12.1 and torchvision 0.27.1.
* Python: optional for dialect development, lowering and C++ emitter. 3.10+ required for running end-to-end examples from PyTorch.

The remaining instructions assume that environment variables ``LAPIS_SRC``, ``LLVM_SRC``, ``TORCH_MLIR_SRC``, and ``MPACT_SRC``
are set to the paths of these repositories.

The following commands will clone the correct versions of all the repositories and set these environment variables.
```
git clone https://github.com/llvm/llvm-project.git
cd llvm-project
git checkout bcd8819aee05
export LLVM_SRC=`pwd`
cd ..
git clone https://github.com/llvm/torch-mlir.git
cd torch-mlir
export TORCH_MLIR_SRC=`pwd`
cd ..
git clone https://github.com/sandialabs/LAPIS
export LAPIS_SRC=`pwd`/LAPIS
git clone -b master https://github.com/kokkos/kokkos
```

Building with ninja is not required but useful as it automatically uses all cores for parallel compilation. Pass ``-Gninja`` to
cmake and then run ``ninja`` instead of ``make``.

### Configure and build
#### Recipe A: build LAPIS against an installation of LLVM/MLIR
This recipe can be used if torch-mlir and mpact are not required.
Since LAPIS is configured separately, you can re-run cmake for LAPIS without triggering an entire
rebuild of LLVM. This is why it's recommended for LAPIS development work on dialects, passes, and the Kokkos emitter.
```
cd $WORKSPACE
# Build and install MLIR
mkdir llvmBuild
mkdir llvmInstall
cd llvmBuild
# Note: here, python3 must be in PATH. If "python" points to a modern
# python 3.x, then Python3_EXECUTABLE can point to `which python` instead.
# Python bindings are optional and can be turned off.
cmake \
   -DCMAKE_INSTALL_PREFIX="$WORKSPACE/llvmInstall" \
   -DLLVM_ENABLE_PROJECTS=mlir \
   -DLLVM_BUILD_EXAMPLES=OFF \
   -DLLVM_TARGETS_TO_BUILD="Native" \
   -DCMAKE_BUILD_TYPE=MinSizeRel \
   -DLLVM_ENABLE_ASSERTIONS=ON \
   -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
   -DPython3_EXECUTABLE:FILEPATH=`which python3` \
   $LLVM_SRC/llvm
make install

cd ..
mkdir lapisBuild
cd lapisBuild
# Python3_EXECUTABLE should match the one used to configure LLVM
cmake \
   -DLLVM_TARGETS_TO_BUILD="Native" \
   -DCMAKE_BUILD_TYPE=Release \
   -DCMAKE_PREFIX_PATH="$WORKSPACE/llvmInstall" \
   -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
   -DPython3_EXECUTABLE=`which python3` \
   -DLAPIS_ENABLE_PART_TENSOR=OFF \
   $LAPIS_SRC
make
cd ..
```
#### Recipe B: build LAPIS in-tree with LLVM/MLIR, and optionally torch-mlir/mpact
This recipe builds LAPIS as an external project with LLVM.
torch-mlir and mpact require this recipe, but torch-mlir and mpact are still optional
(though some of LAPIS's examples require one or both).

mpact requires torch-mlir, however.
**ninja is required due to an issue in torch-mlir. make will not work.**

First, install Python dependencies. ``LAPIS/requirements.txt`` includes everything
needed by torch-mlir, mpact and LAPIS's tests and examples. It is recommended to install
these inside a python virtual environment, since specific versions of torch and torchvision
are needed and they might conflict with the requirements of other projects.
```
cd $LAPIS_SRC
pip install -r requirements.txt
```

Then configure all desired LLVM-based packages (including LAPIS) in one build, and build using Ninja:
```
cd $WORKSPACE
mkdir build
cd build

# Base configuration: just LAPIS and LLVM/MLIR
cmake \
  -GNinja \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DPython3_FIND_VIRTUALENV=ONLY \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_EXTERNAL_PROJECTS="lapis" \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
  -DLLVM_EXTERNAL_LAPIS_SOURCE_DIR="$LAPIS_SRC" \
  -DLAPIS_ENABLE_PART_TENSOR=OFF \
  $LLVM_SRC/llvm

# To also enable torch-mlir, set:
  -DLLVM_EXTERNAL_PROJECTS="torch-mlir;lapis" \
  -DLLVM_EXTERNAL_TORCH_MLIR_SOURCE_DIR="$TORCH_MLIR_SRC" \
  -DTORCH_MLIR_ENABLE_PYTORCH_EXTENSIONS=ON \
# Then run ninja.
```

### For both recipes: build and install Kokkos
It is recommended to build Kokkos as shared libraries. This is
required for more advanced use cases where multiple compiled LAPIS
programs are loaded at the same time.
```
cd $WORKSPACE
mkdir kokkosBuild
mkdir kokkosInstall
cd kokkosBuild
# This example enables only the Serial backend, but any backend can be used
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ENABLE_SERIAL=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_CXX_FLAGS="-fPIC" \
  -DCMAKE_INSTALL_PREFIX=$WORKSPACE/kokkosInstall \
  ../kokkos
make install
cd ..
# Set KOKKOS_ROOT to the install directory
export KOKKOS_ROOT=$WORKSPACE/kokkosInstall
```

### Finish setting up environment

> [!NOTE]
This README previously instructed users to set the environment variable
``$SUPPORTLIB``. This has been changed to ``$SUPPORT_LIB`` for consistency
with upstream LLVM. In the Kokkos backend for python, ``$SUPPORTLIB`` is deprecated
but will still be used if ``$SUPPORT_LIB`` is not set.

#### Recipe A
```
# WORKSPACE is already be set after the above instructions,
# but must be set again for each new terminal session
export WORKSPACE=`pwd`

# Set path to the Kokkos installation created above
export KOKKOS_ROOT=$WORKSPACE/kokkosInstall

export LLVM_INS=$WORKSPACE/llvmInstall
# Uncomment this line for Linux:
# export SUPPORT_LIB=${LLVM_INS}/lib/libmlir_c_runner_utils.so
# Uncomment this line for MacOS:
# export SUPPORT_LIB=${LLVM_INS}/lib/libmlir_c_runner_utils.dylib

# Put lapis-opt, lapis-translate in PATH
export PATH=$PATH:$WORKSPACE/lapisBuild/bin

# Only if python bindings were enabled:
export PYTHONPATH=${LLVM_INS}/python_packages/mlir_core:$PYTHONPATH
export PYTHONPATH=${WORKSPACE}/lapisBuild/python_packages/lapis:$PYTHONPATH
```

#### Recipe B
```
# WORKSPACE is already be set after the above instructions,
# but must be set again for each new terminal session
export WORKSPACE=`pwd`

export KOKKOS_ROOT=$WORKSPACE/kokkosInstall

# Uncomment this line for Linux:
# export SUPPORT_LIB=$WORKSPACE/build/lib/libmlir_c_runner_utils.so
# Uncomment this line for MacOS:
# export SUPPORT_LIB=$WORKSPACE/build/lib/libmlir_c_runner_utils.dylib

export PATH=$PATH:$WORKSPACE/build/bin

# MLIR, LAPIS, torch-mlir and MPACT each build their own python packages
export PYTHONPATH=$PYTHONPATH:$WORKSPACE/build/tools/mlir/python_packages/mlir_core
export PYTHONPATH=$PYTHONPATH:$WORKSPACE/build/tools/lapis/python_packages/lapis
export PYTHONPATH=$PYTHONPATH:$WORKSPACE/build/tools/torch-mlir/python_packages/torch_mlir
export PYTHONPATH=$PYTHONPATH:$WORKSPACE/build/tools/mpact/python_packages/mpact
```

**Note**: the above instructions use the Python packages in the build directories, not the install directories.
To use an installation, remove the last subdirectory from each path in ``PYTHONPATH``. For example,
use ``$install/python_packages`` instead of ``$build/python_packages/lapis``.

### Run Kokkos dialect tests
Prerequisite: install ``lit`` testing utility
```
pip install --user lit
```
#### Run tests: recipe A
```
cd $WORKSPACE/lapisBuild
ctest
```
#### Run tests: recipe B
```
cd $WORKSPACE/lapisBuild/tools/lapis
ctest
```
## SIMD support via MLIR vector dialect
The Kokkos emitter supports 1-D MLIR vector types (e.g. ``vector<4xf64>``, and masks such as
``vector<4xi1>``) and the arith, math and vector dialect operations on them.

Vector types and operations are emitted directly as the types, operators and functions of the selected SIMD library
(operations that the library doesn't provide are computed lane by lane):
* ``lapis-translate --simd-backend=kokkos`` (the default): Kokkos SIMD. ``vector<N x T>`` becomes ``Kokkos::Experimental::simd<T, N>``
  and ``vector<N x i1>`` becomes ``Kokkos::Experimental::simd_mask<T, N>``.
  The vector widths used must be supported by the SIMD architecture enabled in Kokkos (for example,
  ``vector<4xf64>`` requires AVX2, i.e. ``-DKokkos_ARCH_HSW=ON`` or newer); the generated code checks this with a ``static_assert``.
  Width 1 is always supported.
* ``lapis-translate --simd-backend=ekat``: EKAT pack. ``vector<N x T>`` becomes ``ekat::Pack<T, N>`` and ``vector<N x i1>`` becomes ``ekat::Mask<N>``.
  Any width is supported.

In Python, pass ``simd_backend="kokkos"`` or ``simd_backend="ekat"`` to the ``KokkosBackend`` constructor.
The EKAT backend requires ``$EKAT_ROOT`` to point to an EKAT installation or source tree (EKAT packs are header-only).
A memref of vectors such as ``memref<?xvector<4xf64>>`` is passed to and from Python as a NumPy array with an
extra trailing dimension, with extent equal to the vector width (here, shape ``(n, 4)``).

## Developer Guide
### Adding dialect tests
see [AddingNewTests.txt](tests/Dialect/AddingNewTests.txt).
