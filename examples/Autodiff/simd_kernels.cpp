// Kernels using Kokkos SIMD, for the simd_forward_ad.py and simd_reverse_ad.py tests.
// These are raised to MLIR with cgeist, differentiated with Enzyme, and then emitted
// as Kokkos C++ again by LAPIS.
//
// The SIMD width is that of Kokkos::Experimental::simd<double> for the Kokkos installation
// in $KOKKOS_ROOT (for example 4 with AVX2, or 1 if no SIMD architecture is enabled).
#include <Kokkos_Core.hpp>
#include <Kokkos_SIMD.hpp>

namespace KE = Kokkos::Experimental;
using simd_d = KE::simd<double>;
using simd_view = Kokkos::View<simd_d*>;

// y(i) = condition(x < 0, -t, t), t = alpha * x * exp(y) + sqrt(x * x + 1)
extern "C" void simd_kernel(simd_view x, simd_view y, double alpha) {
  Kokkos::parallel_for(x.extent(0), KOKKOS_LAMBDA(int i) {
    simd_d xi = x(i);
    simd_d t = alpha * xi * Kokkos::exp(y(i)) + Kokkos::sqrt(xi * xi + 1.0);
    y(i) = KE::condition(xi < 0.0, -t, t);
  });
}

// sum over all lanes of alpha * x * exp(x) + |x| * x
extern "C" double simd_loss(simd_view x, double alpha) {
  int n = x.extent(0);
  double s;
  Kokkos::parallel_reduce(n, KOKKOS_LAMBDA(int i, double& lsum) {
    simd_d xi = x(i);
    simd_d t = alpha * Kokkos::exp(xi) * xi + KE::condition(xi < 0.0, -xi, xi) * xi;
    lsum += KE::reduce(t, std::plus<>());
  }, s);
  return s;
}
