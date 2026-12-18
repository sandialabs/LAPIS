#ifndef LAPIS_DIALECT_KOKKOS_LLVMMEMREFELEMENTTYPES_H
#define LAPIS_DIALECT_KOKKOS_LLVMMEMREFELEMENTTYPES_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/DialectRegistry.h"

namespace mlir {
namespace kokkos {

namespace detail {
// Allows a type to be used as a memref element type.
struct LLVMMemRefElementModel
    : public MemRefElementTypeInterface::FallbackModel<LLVMMemRefElementModel> {
};
} // namespace detail

/// Allow memrefs of LLVM aggregates and pointers (e.g.
/// memref<?x!llvm.struct<(f64, f64, i32)>>). Polygeist (cgeist) represents
/// C/C++ structs this way and registers the same fallback model, but upstream
/// MLIR does not, so modules from cgeist could not be parsed otherwise.
inline void registerLLVMMemRefElementTypes(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, LLVM::LLVMDialect *) {
    LLVM::LLVMStructType::attachInterface<detail::LLVMMemRefElementModel>(
        *ctx);
    LLVM::LLVMArrayType::attachInterface<detail::LLVMMemRefElementModel>(*ctx);
    LLVM::LLVMPointerType::attachInterface<detail::LLVMMemRefElementModel>(
        *ctx);
  });
}

} // namespace kokkos
} // namespace mlir

#endif // LAPIS_DIALECT_KOKKOS_LLVMMEMREFELEMENTTYPES_H
