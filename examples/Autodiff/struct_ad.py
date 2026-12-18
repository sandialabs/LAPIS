from lapis import KokkosBackend
import numpy as np
import sys

# Differentiate a function taking a (nested) struct by value:
#   s = (x, (y, z)),  f(s) = x * y + y * z
# The derivative code builds struct-typed shadows with llvm.mlir.zero,
# llvm.insertvalue and llvm.extractvalue.

moduleText = """
module {
  func.func @myfunc(%s: !llvm.struct<(f64, struct<(f64, f64)>)>) -> f64 {
    %x = llvm.extractvalue %s[0] : !llvm.struct<(f64, struct<(f64, f64)>)>
    %y = llvm.extractvalue %s[1, 0] : !llvm.struct<(f64, struct<(f64, f64)>)>
    %z = llvm.extractvalue %s[1, 1] : !llvm.struct<(f64, struct<(f64, f64)>)>
    %xy = arith.mulf %x, %y : f64
    %yz = arith.mulf %y, %z : f64
    %f = arith.addf %xy, %yz : f64
    return %f : f64
  }
}"""

def main():
    x, y, z = 2.4, -1.56, 4.1234
    s = (x, (y, z))
    expected_f = x * y + y * z
    expected_grad = [y, x + z, y]

    rev_backend = KokkosBackend.KokkosBackend(dump_mlir=True, package_name="struct_ad_rev")
    rev = rev_backend.reverse_diff_compile(moduleText, 'myfunc', 'grad_myfunc', ['active'], ['active'])
    f = rev.myfunc(s)
    # Reverse mode: gradient is returned as a struct (nested tuple) of the same shape as s
    (dx, (dy, dz)) = rev.grad_myfunc(s, 1.0)
    print("myfunc(s) =", f)
    print(f"reverse mode grad myfunc(s) = ({dx}, ({dy}, {dz})), expected {expected_grad}")
    ok = np.isclose(f, expected_f) and np.allclose([dx, dy, dz], expected_grad)

    fwd_backend = KokkosBackend.KokkosBackend(dump_mlir=True, package_name="struct_ad_fwd")
    fwd = fwd_backend.forward_diff_compile(moduleText, 'myfunc', 'grad_myfunc', ['dupnoneed'], ['dup'])
    # Forward mode: one directional derivative per unit tangent struct
    tangents = [(1.0, (0.0, 0.0)), (0.0, (1.0, 0.0)), (0.0, (0.0, 1.0))]
    fwd_grad = [fwd.grad_myfunc(s, t) for t in tangents]
    print(f"forward mode grad myfunc(s) = {fwd_grad}, expected {expected_grad}")
    ok = ok and np.allclose(fwd_grad, expected_grad)

    if ok:
        print("Success")
        sys.exit(0)
    else:
        print("Failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
