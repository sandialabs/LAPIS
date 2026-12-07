# End-to-end reverse mode AD of a kernel using Kokkos SIMD:
# C++ (simd_kernels.cpp) -> MLIR (cgeist) -> gradient (Enzyme) -> Kokkos C++ (LAPIS).
#
# Usage: python simd_reverse_ad.py [kokkos|ekat]
# The optional argument selects the SIMD backend used by the LAPIS-generated code.
from lapis import KokkosBackend
import numpy as np
import os
import re
import sys

src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simd_kernels.cpp")

def simd_loss_ref(x, alpha):
    return np.sum(alpha * np.exp(x) * x + np.abs(x) * x)

def main():
    simd_backend = sys.argv[1] if len(sys.argv) > 1 else "kokkos"
    backend = KokkosBackend.KokkosBackend(dump_mlir=False, simd_backend=simd_backend)
    moduleText = backend.load_cpp(src, "simd_loss")
    width = int(re.search(r"vector<(\d+)xf64>", moduleText).group(1))
    print("SIMD width:", width)
    module_kokkos = backend.reverse_diff_compile(moduleText, "simd_loss", "grad_simd_loss", ["active"], ["dup", "active"])

    n = 6
    rng = np.random.default_rng(4321)
    x = rng.uniform(-2.0, 2.0, (n, width))
    alpha = 1.3

    loss = module_kokkos.simd_loss(x, alpha)
    loss_expected = simd_loss_ref(x, alpha)

    # Gradient w.r.t. x is accumulated into dx; gradient w.r.t. alpha is returned
    dx = np.zeros((n, width))
    dalpha = module_kokkos.grad_simd_loss(x, dx, alpha, 1.0)
    dx_expected = alpha * np.exp(x) * (1.0 + x) + 2.0 * np.abs(x)
    dalpha_expected = np.sum(np.exp(x) * x)

    print("loss:", loss, "expected:", loss_expected)
    print("d/dalpha:", dalpha, "expected:", dalpha_expected)
    print("d/dx max error:", np.max(np.abs(dx - dx_expected)))
    if np.isclose(loss, loss_expected) and np.isclose(dalpha, dalpha_expected) and np.allclose(dx, dx_expected):
        print("Success")
        sys.exit(0)
    else:
        print("Failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
