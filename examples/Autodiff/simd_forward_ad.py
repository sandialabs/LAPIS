# End-to-end forward mode AD of a kernel using Kokkos SIMD:
# C++ (simd_kernels.cpp) -> MLIR (cgeist) -> derivative (Enzyme) -> Kokkos C++ (LAPIS).
#
# Usage: python simd_forward_ad.py [kokkos|ekat]
# The optional argument selects the SIMD backend used by the LAPIS-generated code.
from lapis import KokkosBackend
import numpy as np
import os
import re
import sys

src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simd_kernels.cpp")

def simd_kernel_ref(x, y, alpha):
    t = alpha * x * np.exp(y) + np.sqrt(x * x + 1.0)
    return np.where(x < 0.0, -t, t)

def main():
    simd_backend = sys.argv[1] if len(sys.argv) > 1 else "kokkos"
    backend = KokkosBackend.KokkosBackend(dump_mlir=False, simd_backend=simd_backend)
    moduleText = backend.load_cpp(src, "simd_kernel")
    # Vector width that cgeist used for Kokkos::Experimental::simd<double>
    width = int(re.search(r"vector<(\d+)xf64>", moduleText).group(1))
    print("SIMD width:", width)
    module_kokkos = backend.forward_diff_compile(moduleText, "simd_kernel", "d_simd_kernel", [], ["dup", "dup", "const"])

    # A View of n SIMD values is an (n, width) array in Python
    n = 7
    rng = np.random.default_rng(1234)
    x = rng.uniform(-2.0, 2.0, (n, width))
    y = rng.uniform(-1.0, 1.0, (n, width))
    dx = rng.uniform(-1.0, 1.0, (n, width))
    dy = rng.uniform(-1.0, 1.0, (n, width))
    alpha = 0.7

    y_primal = y.copy()
    module_kokkos.simd_kernel(x, y_primal, alpha)
    y_expected = simd_kernel_ref(x, y, alpha)

    # The tangent of the output y (which overwrites input y) is written to dy
    y_out = y.copy()
    dy_out = dy.copy()
    module_kokkos.d_simd_kernel(x, dx, y_out, dy_out, alpha)
    eps = 1e-6
    dy_expected = (simd_kernel_ref(x + eps * dx, y + eps * dy, alpha) - simd_kernel_ref(x - eps * dx, y - eps * dy, alpha)) / (2 * eps)

    print("primal max error:", np.max(np.abs(y_primal - y_expected)))
    print("tangent max error:", np.max(np.abs(dy_out - dy_expected)))
    if np.allclose(y_primal, y_expected) and np.allclose(y_out, y_expected) and np.allclose(dy_out, dy_expected, atol=1e-6):
        print("Success")
        sys.exit(0)
    else:
        print("Failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
