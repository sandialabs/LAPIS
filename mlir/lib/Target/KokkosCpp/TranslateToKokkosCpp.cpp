//===- TranslateToKokkosCpp.cpp - Translate MLIR to Kokkos -----------------===//
//
// **** This file has been modified from its original in llvm-project ****
// This file was based on mlir/lib/Target/Cpp/TranslateToCpp.cpp
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lapis/Target/KokkosCpp/KokkosCppEmitter.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "lapis/Dialect/Kokkos/IR/KokkosDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Support/IndentedOstream.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include <iostream>
#include <utility>
// TODO: use an LLVM map instead
#include <unordered_map>

#ifdef __unix__
#include <unistd.h>
#endif

using namespace mlir;
using llvm::formatv;

/// Convenience functions to produce interleaved output with functions returning
/// a LogicalResult. This is different than those in STLExtras as functions used
/// on each element doesn't return a string.
template <typename ForwardIterator, typename UnaryFunctor,
          typename NullaryFunctor>
inline LogicalResult
interleaveWithError(ForwardIterator begin, ForwardIterator end,
                    UnaryFunctor eachFn, NullaryFunctor betweenFn) {
  if (begin == end)
    return success();
  if (failed(eachFn(*begin)))
    return failure();
  ++begin;
  for (; begin != end; ++begin) {
    betweenFn();
    if (failed(eachFn(*begin)))
      return failure();
  }
  return success();
}

template <typename Container, typename UnaryFunctor, typename NullaryFunctor>
inline LogicalResult interleaveWithError(const Container &c,
                                         UnaryFunctor eachFn,
                                         NullaryFunctor betweenFn) {
  return interleaveWithError(c.begin(), c.end(), eachFn, betweenFn);
}

template <typename Container, typename UnaryFunctor>
inline LogicalResult interleaveCommaWithError(const Container &c,
                                              raw_ostream &os,
                                              UnaryFunctor eachFn) {
  return interleaveWithError(c.begin(), c.end(), eachFn, [&]() { os << ", "; });
}

namespace {
struct KokkosCppEmitter {
  explicit KokkosCppEmitter(raw_ostream &decl_os, raw_ostream &os, bool teamLevel);
  explicit KokkosCppEmitter(raw_ostream &decl_os, raw_ostream &os, raw_ostream& py_os);

  /// Emits attribute or returns failure.
  LogicalResult emitAttribute(Location loc, Attribute attr);

  /// Emits operation 'op' with/without training semicolon or returns failure.
  LogicalResult emitOperation(Operation &op, bool trailingSemicolon);

  /// Emits the functions lapis_initialize() and lapis_finalize()
  /// These are responsible for init/finalize of Kokkos, and allocation/initialization/deallocation
  /// of global Kokkos::Views.
  LogicalResult emitInitAndFinalize(bool finalizeKokkos);

  void emitCppBoilerplate();
  void emitPythonBoilerplate();

  /// Emits type 'type' or returns failure.
  /// If forSparseRuntime, the emitted type is compatible with PyTACO runtime and the sparse support library.
  /// In particular, memrefs use StridedMemRefType instead of Kokkos::View.
  //
  /// If !forSparseRuntime, then memrefs are represented as host Kokkos::Views.
  LogicalResult emitType(Location loc, Type type, bool forSparseRuntime = false);

  // Emit a memref type as a Kokkos::View, with the given memory space (host, device, or DualView)
  LogicalResult emitMemrefType(Location loc, MemRefType type, kokkos::MemorySpace space);
  LogicalResult emitMemrefType(Location loc, UnrankedMemRefType type, kokkos::MemorySpace space);

  // Emit a Kokkos::View type for a scratch view. This will be in AnonymousSpace, be unmanaged,
  // be LayoutRight, and always have static shape. A View of this type can be constructed with just
  // a pointer to the first element.
  LogicalResult emitScratchMemrefType(Location loc, MemRefType type);

  LogicalResult emitStridedMemrefType(Location loc, MemRefType type, kokkos::MemorySpace space);

  /// Emits array of types as a std::tuple of the emitted types.
  /// - emits void for an empty array;
  /// - emits the type of the only element for arrays of size one;
  /// - emits a std::tuple otherwise;
  /// See emitType(...) for behavior of supportFunction.
  LogicalResult emitTypes(Location loc, ArrayRef<Type> types, bool forSparseRuntime = false);

  // Emit array of types, specifically for normal (non-extern) function results
  LogicalResult emitFuncResultTypes(Location loc, ArrayRef<Type> types);

  /// Emits array of types as a std::tuple of the emitted types independently of
  /// the array size.
  LogicalResult emitTupleType(Location loc, ArrayRef<Type> types);

  /// Emits a variable declaration for a result of an operation.
  LogicalResult emitVariableDeclaration(Location loc, Value result, bool trailingSemicolon);

  /// Emits the variable declaration and assignment prefix for 'op'.
  /// - emits separate variable followed by std::tie for multi-valued operation;
  /// - emits single type followed by variable for single result;
  /// - emits nothing if no value produced by op;
  /// Emits final '=' operator where a type is produced.
  /// Returns failure if any result type could not be converted.
  LogicalResult emitAssignPrefix(Operation &op);

  /// Emits a label for the block.
  LogicalResult emitLabel(Block &block);

  /// Emits the operands and atttributes of the operation. All operands are
  /// emitted first and then all attributes in alphabetical order.
  LogicalResult emitOperandsAndAttributes(Operation &op,
                                          ArrayRef<StringRef> exclude = {});

  /// Emits the operands of the operation. All operands are emitted in order.
  LogicalResult emitOperands(Operation &op);

  /// Return the name of a previously declared Value, or a literal constant.
  LogicalResult emitValue(Value val);

  /// Get a new unique identifier that won't conflict with any other variable names.
  std::string getUniqueIdentifier();

  /// Return the existing or a new name for a Value.
  StringRef getOrCreateName(Value val);

  /// Directly assign a name for a Value.
  void assignName(StringRef name, Value val);

  /// Return the existing or a new label of a Block.
  StringRef getOrCreateName(Block &block);

  /// Declare the device and host views for a DualView
  /// This should be added after most operations that produce a DualView result,
  /// since it places the device and host views in the same scope as the DualView.
  void declareDeviceHostViews(Value val) {
    auto name = getOrCreateName(val);
    *this << "auto " << name << "_d = " << name << ".device_view();\n";
    *this << "auto " << name << "_h = " << name << ".host_view();\n";
  }

  /// Given one or more reduction results, join them with their initial
  /// value (passed to scf.parallel originally) if not equal to the Kokkos reduction identity.
  LogicalResult joinReductionInits(ValueRange result, kokkos::UpdateReductionOp);

  /// RAII helper function to manage entering/exiting C++ scopes.
  struct Scope {
    Scope(KokkosCppEmitter &emitter)
        : valueMapperScope(emitter.valueMapper),
          blockMapperScope(emitter.blockMapper), emitter(emitter) {
      emitter.valueInScopeCount.push(emitter.valueInScopeCount.top());
      emitter.labelInScopeCount.push(emitter.labelInScopeCount.top());
    }
    ~Scope() {
      emitter.valueInScopeCount.pop();
      emitter.labelInScopeCount.pop();
    }

  private:
    llvm::ScopedHashTableScope<Value, std::string> valueMapperScope;
    llvm::ScopedHashTableScope<Block *, std::string> blockMapperScope;

    KokkosCppEmitter &emitter;
  };

  /// Returns wether the Value is assigned to a C++ variable in the scope.
  bool hasValueInScope(Value val);

  // Returns whether a label is assigned to the block.
  bool hasBlockLabel(Block &block);

  /// Returns the currently selected C++ output stream.
  raw_indented_ostream &ostream() { return *current_os; };

  void indent() {current_os->indent();}
  void unindent() {current_os->unindent();}

  bool emittingPython() {return py_os.get() != nullptr;}

  /// Returns the Python output stream.
  raw_indented_ostream &py_ostream() { return *py_os.get(); };

  //This lets the emitter act like a stream (writes to the C++ file)
  template<typename T>
  raw_indented_ostream& operator<<(const T& t)
  {
    *current_os << t;
    return *current_os;
  }

  void selectMainCppStream() {
    current_os = &os;
  }

  void selectDeclCppStream() {
    current_os = &decl_os;
  }

  void pushStream() {
    if(current_os == &os)
      streamStack.push(0);
    else
      streamStack.push(1);
  }

  void popStream() {
    int select = streamStack.top();
    streamStack.pop();
    if(select == 0)
      selectMainCppStream();
    else
      selectDeclCppStream();
  }

  void registerGlobalView(memref::GlobalOp op)
  {
    globalViews.push_back(op);
  }

  //Is v a scalar constant?
  bool isScalarConstant(Value v) const
  {
    return scalarConstants.find(v) != scalarConstants.end();
  }

  //val is how other ops reference the value.
  //attr actually describes the type and data of the literal.
  //The original arith::ConstantOp is not needed.
  void registerScalarConstant(Value val, arith::ConstantOp op)
  {
    scalarConstants[val] = op;
  }

  arith::ConstantOp getScalarConstantOp(Value v) const
  {
    return scalarConstants[v];
  }

  //Get the total number of elements (aka span, since it's contiguous) of a
  //statically sized MemRefType.
  static int64_t getMemrefSpan(MemRefType memrefType)
  {
    int64_t span = 1;
    for(auto extent : memrefType.getShape())
    {
      span *= extent;
    }
    return span;
  }

  bool emittingTeamLevel() const {
    return teamLevel;
  }

private:
  using ValueMapper = llvm::ScopedHashTable<Value, std::string>;
  using BlockMapper = llvm::ScopedHashTable<Block *, std::string>;

  /// Output stream for declarations that must go before ops, in global namespace.
  raw_indented_ostream decl_os;

  /// C++ output stream to emit to.
  raw_indented_ostream os;

  raw_indented_ostream* current_os;

  /// Python output stream to emit to.
  std::shared_ptr<raw_indented_ostream> py_os;

  /// Are functions being emitted as team-level (true) or device-level (false)?
  bool teamLevel;

  /// Map from value to name of C++ variable that contain the name.
  ValueMapper valueMapper;

  /// Map from block to name of C++ label.
  BlockMapper blockMapper;

  /// The number of values in the current scope. This is used to declare the
  /// names of values in a scope.
  std::stack<int64_t> valueInScopeCount;
  std::stack<int64_t> labelInScopeCount;

  /// Remember a history of stream selections (header file vs. main C++ file)
  /// so that individual ops can emit code in both and then restore the emitter's state.
  std::stack<int> streamStack;

  int structCount = 0;

  //Bookeeping for scalar constants (individual integer and floating-point values)
  mutable llvm::DenseMap<Value, arith::ConstantOp> scalarConstants;

  // Mapping from unique LLVMStructTypes appearing in program to C++ struct name.
  mutable llvm::DenseMap<LLVM::LLVMStructType, std::string> structTypes;

  //Bookeeping for Kokkos::Views in global scope.
  //Each element has a name, element type, total size and whether it is intialized.
  //If initialized, ${name}_initial is assumed to be a global 1D host array with the data.
  SmallVector<memref::GlobalOp> globalViews;

  // This is a string-string map
  // Keys are the names of sparse runtime support functions as they appear in the IR
  //   (e.g. "newSparseTensor")
  // Values are pairs.
  //  First:  whether the result(s) is obtained via pointer arg instead of return value
  //  Second: the actual names of the functions in $SUPPORT_LIB
  //   (e.g. "_mlir_ciface_newSparseTensor")
  std::unordered_map<std::string, std::pair<bool, std::string>> sparseSupportFunctions;
  //This helper function (to be called during constructor) populates sparseSupportFunctions
  void registerRuntimeSupportFunctions();
public:
  bool isSparseSupportFunction(StringRef s) {return sparseSupportFunctions.find(s.str()) != sparseSupportFunctions.end();}
  bool sparseSupportFunctionPointerResults(StringRef mlirName) {return sparseSupportFunctions[mlirName.str()].first;}
  // Get the real C function name for the given MLIR function name
  std::string getSparseSupportFunctionName(StringRef mlirName) {return sparseSupportFunctions[mlirName.str()].second;}

  void ensureTypeDeclared(Location loc, Type t);

  // ---- SIMD (MLIR vector type) support ----
  void setSimdBackend(kokkos::SimdBackend backend) { simdBackend = backend; }
  kokkos::SimdBackend getSimdBackend() const { return simdBackend; }

  /// Scan op (normally the module) for vector types.
  /// Returns true if any are used, in which case the SIMD support code must be emitted.
  /// Also decides the element type used for the mask type of each vector width.
  bool analyzeVectorTypes(Operation *op);

  /// Emit the SIMD library includes (and for Kokkos SIMD, checks that the vector widths are supported).
  void emitSimdBoilerplate();

  /// Get the C++ name of a 1-D vector type (Kokkos SIMD or EKAT type, depending on the backend).
  /// Returns an empty string if the type is not supported.
  std::string getVectorTypeName(VectorType type);

  /// Get the C++ name of the SIMD vector (or mask, if mask is true) type with element type elem and width n.
  std::string getSimdTypeName(StringRef elem, int64_t n, bool mask);

  /// The element type of the Kokkos SIMD mask type that represents vector<N x i1>.
  std::string getMaskElemName(int64_t n);

  /// Emit a vector type, or fail with an error if not supported.
  LogicalResult emitVectorType(Location loc, VectorType type);

  /// Emit a constant of vector type (from an arith.constant).
  LogicalResult emitVectorConstant(Location loc, VectorType type, Attribute value);

  /// Emit the name of memref used by op to access its elements. For a DualView,
  /// this is the host or device view depending on where op executes.
  LogicalResult emitMemrefAccessName(Operation *op, Value memref);

private:
  kokkos::SimdBackend simdBackend = kokkos::SimdBackend::Kokkos;
  // For each vector width N, the element type T of the Kokkos SIMD mask type (simd_mask<T, N>)
  // used for vector<N x i1>. This is the element type of the (non-mask) vectors with width N,
  // if there is only one such type in the module. Otherwise a default is chosen
  // (see getMaskElemName), and masks are converted to the correct type where they are used.
  llvm::DenseMap<int64_t, Type> maskElemTypes;
  // All vector types used in the module
  llvm::SetVector<Type> usedVectorTypes;
};
} // namespace

/// Whether to map an mlir integer to a unsigned integer in C++.
static bool shouldMapToUnsigned(IntegerType::SignednessSemantics val) {
  switch (val) {
  case IntegerType::Signless:
    return false;
  case IntegerType::Signed:
    return false;
  case IntegerType::Unsigned:
    return true;
  }
  llvm_unreachable("Unexpected IntegerType::SignednessSemantics");
}

static LogicalResult printConstantOp(KokkosCppEmitter &emitter, Operation *operation,
                                     Attribute value) {
  OpResult result = operation->getResult(0);

  // Emit a variable declaration for an emitc.constant op without value.
  if (auto oAttr = dyn_cast<emitc::OpaqueAttr>(value)) {
    if (oAttr.getValue().empty())
      // The semicolon gets printed by the emitOperation function.
      return emitter.emitVariableDeclaration(operation->getLoc(), result,
                                             /*trailingSemicolon=*/false);
  }

  // Emit a variable declaration.
  if (failed(emitter.emitAssignPrefix(*operation)))
    return failure();
  return emitter.emitAttribute(operation->getLoc(), value);
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::GlobalOp op) {
  // Don't emit op at all if never used.
  if(!kokkos::isGlobalUsed(op))
    return success();
  emitter.pushStream();
  //Emit the View declaration first, into the decl file.
  emitter.selectDeclCppStream();
  //NOTE: using the GlobalOp's symbol name instead of a name generated for the current scope,
  //because GlobalOp does not produce a Result.
  kokkos::MemorySpace space = kokkos::getMemSpace(op, emitter.emittingTeamLevel());
  // Forward-declare the global view in decls
  emitter << "extern ";
  if(failed(emitter.emitMemrefType(op.getLoc(), op.getType(), space)))
    return failure();
  emitter << ' ' << op.getSymName() << ";\n";
  // Create real declaration in main file
  emitter.selectMainCppStream();
  if(failed(emitter.emitMemrefType(op.getLoc(), op.getType(), space)))
    return failure();
  emitter << ' ' << op.getSymName() << ";\n";
  //Note: module-wide initialization will be responsible for allocating and copying the initializing data (if any).
  //Then module-wide finalization will deallocate (to avoid Kokkos warning about dealloc after finalize).
  auto maybeValue = op.getInitialValue();
  if(maybeValue)
  {
    auto memrefType = op.getType();
    //For constants (initialized views), keep the actual data in a 1D array (with a related name).
    if(failed(emitter.emitType(op.getLoc(), memrefType.getElementType())))
      return failure();
    if(!memrefType.hasStaticShape())
      return op.emitError("GlobalOp must have static shape");
    int64_t span = KokkosCppEmitter::getMemrefSpan(memrefType);
    emitter << ' ' << op.getSymName() << "_initial" << "[" << span << "] = ";
    //Emit the 1D array literal
    if (failed(emitter.emitAttribute(op.getLoc(), maybeValue.value())))
      return failure();
    emitter << ";\n";
  }
  //Register this in list of global views
  emitter.registerGlobalView(op);
  emitter.popStream();
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::GetGlobalOp op) {
  // Shallow copy in local scope. Can't reference host global in device code
  if(emitter.emittingTeamLevel()) {
    emitter << "const auto& " << emitter.getOrCreateName(op.getResult()) << " = globals.m" << op.getName() << ";\n";
  }
  else {
    // Make a shallow copy that is local,
    // so that the generated KOKKOS_LAMBDAs can capture it
    emitter << "auto " << emitter.getOrCreateName(op.getResult()) << " = " << op.getName() << ";\n";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::AllocOp op) {
  OpResult result = op->getResult(0);
  kokkos::MemorySpace space = kokkos::getMemSpace(result, emitter.emittingTeamLevel());
  MemRefType type = op.getType();
  if (failed(emitter.emitMemrefType(op.getLoc(), type, space)))
    return failure();
  StringRef name = emitter.getOrCreateName(result);
  emitter << " " << name;
  if(space == kokkos::MemorySpace::DualView)
    emitter << "(std::string(\"" << emitter.getOrCreateName(result) << "\")";
  else
    emitter << "(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(\"" << name << "\"))";
  // If ANY dim is dynamic, we use ALL dynamic dimensions for the Kokkos::View.
  // This is because Kokkos/C++ limit the orders that static and dynamic dimensions can go in the type,
  // but MLIR allows all orderings.
  if(!type.hasStaticShape()) {
    int dynSizeIndex = 0;
    for(int64_t staticSize : type.getShape()) {
      emitter << ", ";
      if(staticSize < 0) {
        // Output the next dynamic size
        if(failed(emitter.emitValue(op.getDynamicSizes()[dynSizeIndex++])))
          return failure();
      }
      else {
        // Output the static size
        emitter << staticSize;
      }
    }
  }
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::AllocaOp op) {
  OpResult result = op->getResult(0);
  kokkos::MemorySpace space = kokkos::getMemSpace(result, emitter.emittingTeamLevel());
  MemRefType type = op.getType();
  if (failed(emitter.emitMemrefType(op.getLoc(), type, space)))
    return failure();
  emitter << " " << emitter.getOrCreateName(result);
  if(space == kokkos::MemorySpace::DualView)
    emitter << "(std::string(\"" << emitter.getOrCreateName(result) << "\"))";
  else
    emitter << "(Kokkos::view_alloc(Kokkos::WithoutInitializing, \"" << emitter.getOrCreateName(result) << "\"))";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::DeallocOp op) {
  Value toDealloc = op.getOperand();
  kokkos::MemorySpace space = kokkos::getMemSpace(toDealloc, emitter.emittingTeamLevel());
  if(failed(emitter.emitValue(toDealloc)))
    return failure();
  if(space == kokkos::MemorySpace::DualView) {
    // For DualView, call method to free both host and device views
    emitter << ".deallocate()";
  }
  else {
    // For Kokkos::View, free by assigning a default-constructed instance
    emitter << " = ";
    if(failed(emitter.emitMemrefType(op.getLoc(), dyn_cast<MemRefType>(toDealloc.getType()), space)))
      return failure();
    emitter << "()";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::DimOp op) {
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << emitter.getOrCreateName(op.getSource());
  emitter << ".extent(";
  if(op.getConstantIndex())
    emitter << *op.getConstantIndex();
  else
    emitter << emitter.getOrCreateName(op.getIndex());
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::ReinterpretCastOp op) {
  Value result = op.getResult();
  Value source = op.getSource();
  auto resultName = emitter.getOrCreateName(result);
  MemRefType resultType = dyn_cast<MemRefType>(result.getType());
  int sourceRank = resultType.getRank();
  auto space = kokkos::getMemSpace(result, emitter.emittingTeamLevel());
  // An OpFoldResult is just a variant<Value, Attribute>
  // (either a runtime value or a static constant).
  // Need this because op's offset, sizes and strides
  // can have mixed runtime and static values.
  auto emitOpFoldResult = [&](OpFoldResult ofr) -> LogicalResult {
    if(isa<Attribute>(ofr)) {
      Attribute attr = cast<Attribute>(ofr);
      if(failed(emitter.emitAttribute(op.getLoc(), attr)))
        return failure();
    }
    else {
      Value value = cast<Value>(ofr);
      if(failed(emitter.emitValue(value)))
        return failure();
    }
    return success();
  };
  auto sizes = op.getConstifiedMixedSizes();
  auto strides = op.getConstifiedMixedStrides();
  OpFoldResult offset = op.getConstifiedMixedOffset();
  auto emitOffset = [&]() -> LogicalResult {
    return emitOpFoldResult(offset);
  };
  auto emitSize = [&](int dim) -> LogicalResult {
    return emitOpFoldResult(sizes[dim]);
  };
  auto emitStride = [&](int dim) -> LogicalResult {
    return emitOpFoldResult(strides[dim]);
  };
  // In general, the result of this op is a strided view.
  // create the correct LayoutStride object and construct unmanaged views from it.
  emitter << "Kokkos::LayoutStride " << resultName << "_layout(";
  // LayoutStride constructor takes alternating extent, stride for each dimension.
  for(int i = 0; i < sourceRank; i++) {
    if(i)
      emitter << ", ";
    if(failed(emitSize(i)))
      return failure();
    emitter << ", ";
    if(failed(emitStride(i)))
      return failure();
  }
  emitter << ");\n";
  if(space == kokkos::MemorySpace::DualView) {
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::Host))) {
      return failure();
    }
    emitter << " " << resultName << "_host(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << "_h.data() + ";
    if (failed(emitOffset()))
      return failure();
    emitter << ", " << resultName << "_layout);\n";
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::Device))) {
      return failure();
    }
    emitter << " " << resultName << "_device(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << "_d.data() + ";
    if (failed(emitOffset()))
      return failure();
    emitter << ", " << resultName << "_layout);\n";
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::DualView))) {
      return failure();
    }
    emitter << " " << resultName << "(" << resultName << "_device, " << resultName << "_host, ";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << ");\n";
  }
  else {
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, space))) {
      return failure();
    }
    emitter << " " << resultName << "(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << ".data() + ";
    if (failed(emitOffset()))
      return failure();
    emitter << ", " << resultName << "_layout);\n";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::ExtractStridedMetadataOp op) {
  auto base = op.getBaseBuffer();
  auto sizes = op.getSizes();
  auto strides = op.getStrides();
  MemRefType sourceType = cast<MemRefType>(op.getSource().getType());
  MemRefType destType = cast<MemRefType>(base.getType());
  int rank = sourceType.getRank();
  auto sourceSpace = kokkos::getMemSpace(op.getSource(), emitter.emittingTeamLevel());
  auto destSpace = kokkos::getMemSpace(base, emitter.emittingTeamLevel());
  auto loc = op.getLoc();
  if(sourceSpace != destSpace) {
    return op.emitError("Source and base buffer (result) memrefs should have the same Kokkos memory space");
  }
  // op produces 2 + 2*rank results:
  // - base buffer (rank-0 memref)
  // - offset into base buffer
  // - sizes (one per rank)
  // - strides (one per rank)
  // In the kokkos implementation of memrefs, the offset is always 0.
  if(!op.getOffset().use_empty()) {
    // Only declare the value if it actually has at least one use
    emitter << "size_t " << emitter.getOrCreateName(op.getOffset()) << " = 0;\n";
  }
  for(int i = 0; i < rank; i++) {
    if(!sizes[i].use_empty())
      emitter << "size_t " << emitter.getOrCreateName(sizes[i]) << " = " << emitter.getOrCreateName(op.getSource()) << ".extent(" << i << ");\n";
  }
  for(int i = 0; i < rank; i++) {
    if(!strides[i].use_empty())
      emitter << "size_t " << emitter.getOrCreateName(strides[i]) << " = " << emitter.getOrCreateName(op.getSource()) << ".stride(" << i << ");\n";
  }
  // Base: get a rank 0 view or DualView with the same pointer(s) as source.
  if(destSpace == kokkos::MemorySpace::DualView) {
    // Declare the device and host views first
    if(failed(emitter.emitMemrefType(loc, destType, kokkos::MemorySpace::Device)))
      return failure();
    emitter << " " << emitter.getOrCreateName(base) << "_d_temp(" << emitter.getOrCreateName(op.getSource()) << ".device_view().data());\n";
    if(failed(emitter.emitMemrefType(loc, destType, kokkos::MemorySpace::Host)))
      return failure();
    emitter << " " << emitter.getOrCreateName(base) << "_h_temp(" << emitter.getOrCreateName(op.getSource()) << ".host_view().data());\n";
    if(failed(emitter.emitMemrefType(loc, destType, destSpace)))
      return failure();
    emitter << " " << emitter.getOrCreateName(base);
    emitter << "(" << emitter.getOrCreateName(base) << "_d_temp, ";
    emitter << emitter.getOrCreateName(base) << "_h_temp, " << emitter.getOrCreateName(op.getSource()) << ")";
  }
  else {
    if(failed(emitter.emitMemrefType(loc, destType, destSpace)))
      return failure();
    emitter << " " << emitter.getOrCreateName(base) << "(" << emitter.getOrCreateName(op.getSource()) << ".";
    if(destSpace == kokkos::MemorySpace::Device)
      emitter << "device_view";
    else
      emitter << "host_view";
    emitter << "().data())";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    emitc::CallOp op) {
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << op.getCallee();
  emitter << "(";
  if (failed(emitter.emitOperands(*op)))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    emitc::CallOpaqueOp callOpaqueOp) {
  Operation &op = *callOpaqueOp.getOperation();
  auto& os = emitter.ostream();

  if (failed(emitter.emitAssignPrefix(op)))
    return failure();
  emitter << callOpaqueOp.getCallee();

  auto emitArgs = [&](Attribute attr) -> LogicalResult {
    if (auto t = dyn_cast<IntegerAttr>(attr)) {
      // Index attributes are treated specially as operand index.
      if (t.getType().isIndex()) {
        int64_t idx = t.getInt();
        Value operand = op.getOperand(idx);
        if (!emitter.hasValueInScope(operand))
          return op.emitOpError("operand ")
                 << idx << "'s value not defined in scope";
        emitter << emitter.getOrCreateName(operand);
        return success();
      }
    }
    if (failed(emitter.emitAttribute(op.getLoc(), attr)))
      return failure();

    return success();
  };

  if (callOpaqueOp.getTemplateArgs()) {
    emitter << "<";
    if (failed(interleaveCommaWithError(*callOpaqueOp.getTemplateArgs(), os,
                                        emitArgs)))
      return failure();
    emitter << ">";
  }

  emitter << "(";

  LogicalResult emittedArgs =
      callOpaqueOp.getArgs()
          ? interleaveCommaWithError(*callOpaqueOp.getArgs(), os, emitArgs)
          : emitter.emitOperands(op);
  if (failed(emittedArgs))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::StoreOp op) {
  emitter << emitter.getOrCreateName(op.getMemref());
  if(kokkos::getMemSpace(op.getMemref(), emitter.emittingTeamLevel()) == kokkos::MemorySpace::DualView) {
    // Which view to access depends if we are in host or device context
    if(kokkos::getOpExecutionSpace(op) == kokkos::ExecutionSpace::Device)
      emitter << "_d";
    else
      emitter << "_h";
  }
  emitter << "(";
  for(auto iter = op.getIndices().begin(); iter != op.getIndices().end(); iter++)
  {
    if(iter != op.getIndices().begin())
      emitter << ", ";
    if(failed(emitter.emitValue(*iter)))
      return failure();
  }
  emitter << ") = ";
  if(failed(emitter.emitValue(op.getValue())))
    return failure();
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::LoadOp op) {
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return op.emitError("Failed to emit LoadOp result type");
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  if(failed(emitter.emitValue(op.getMemRef())))
    return op.emitError("Failed to emit the LoadOp's memref value");
  if(kokkos::getMemSpace(op.getMemref(), emitter.emittingTeamLevel()) == kokkos::MemorySpace::DualView) {
    // Which view to access depends if we are in host or device context
    if(kokkos::getOpExecutionSpace(op) == kokkos::ExecutionSpace::Device)
      emitter << "_d";
    else
      emitter << "_h";
  }
  emitter << "(";
  for(auto iter = op.getIndices().begin(); iter != op.getIndices().end(); iter++)
  {
    if(iter != op.getIndices().begin())
      emitter << ", ";
    if(failed(emitter.emitValue(*iter)))
      return op.emitError("Failed to emit a LoadOp index");
  }
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::AtomicRMWOp op) {
  using arith::AtomicRMWKind;
  // If op's result has no uses, use Kokkos::atomic_[op].
  // Otherwise use Kokkos::atomic_fetch_[op].
  bool keepResult = !op.getResult().use_empty();
  if(keepResult) {
    if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
      return op.emitError("Failed to emit LoadOp result type");
    emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  }
  if(op.getKind() == AtomicRMWKind::maxnumf) {
    emitter << "LAPIS::atomic_maxnum";
  }
  else if(op.getKind() == AtomicRMWKind::minnumf) {
    emitter << "LAPIS::atomic_minnum";
  }
  else {
    emitter << "Kokkos::atomic_";
    if(keepResult && op.getKind() != AtomicRMWKind::assign)
      emitter << "fetch_";
    switch(op.getKind()) {
      case AtomicRMWKind::addf:
      case AtomicRMWKind::addi:
      {
        emitter << "add";
        break;
      }
      case AtomicRMWKind::minimumf:
      case AtomicRMWKind::mins:
      case AtomicRMWKind::minu:
      {
        emitter << "min";
        break;
      }
      case AtomicRMWKind::maximumf:
      case AtomicRMWKind::maxs:
      case AtomicRMWKind::maxu:
      {
        emitter << "max";
        break;
      }
      case AtomicRMWKind::assign:
      {
        if(keepResult)
          emitter << "exchange";
        else
          emitter << "store";
        break;
      }
      case AtomicRMWKind::mulf:
      case AtomicRMWKind::muli:
      {
        emitter << "mul";
        break;
      }
      case AtomicRMWKind::ori:
      {
        emitter << "or";
        break;
      }
      case AtomicRMWKind::andi:
      {
        emitter << "and";
        break;
      }
      default:
      return op.emitError("Unhandled memref.atomic_rmw kind");
    }
  }
  emitter << "(&";
  if(failed(emitter.emitValue(op.getMemref())))
    return op.emitError("Failed to emit the atomic_rmw's memref value");
  if(kokkos::getMemSpace(op.getMemref(), emitter.emittingTeamLevel()) == kokkos::MemorySpace::DualView) {
    // Which view to access depends if we are in host or device context
    if(kokkos::getOpExecutionSpace(op) == kokkos::ExecutionSpace::Device)
      emitter << "_d";
    else
      emitter << "_h";
  }
  emitter << "(";
  for(auto iter = op.getIndices().begin(); iter != op.getIndices().end(); iter++)
  {
    if(iter != op.getIndices().begin())
      emitter << ", ";
    if(failed(emitter.emitValue(*iter)))
      return op.emitError("Failed to emit an atomic_rmw index");
  }
  emitter << "), ";
  if(failed(emitter.emitValue(op.getValue())))
    return op.emitError("Failed to emit the atomic_rmw's memref value");
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::CopyOp op) {
  // TODO: deal with case where source and target have different layouts and different spaces.
  auto srcSpace = kokkos::getMemSpace(op.getSource(), emitter.emittingTeamLevel());
  auto dstSpace = kokkos::getMemSpace(op.getTarget(), emitter.emittingTeamLevel());
  if(srcSpace != kokkos::MemorySpace::DualView && dstSpace != kokkos::MemorySpace::DualView) {
    // Neither src nor dst are DualView, so just do a standard deep_copy
    // TODO: could use async deep copies unless it's host->host?
    emitter << "Kokkos::deep_copy(";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ", ";
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << ")";
  }
  else if(srcSpace == kokkos::MemorySpace::DualView && dstSpace == kokkos::MemorySpace::DualView) {
    // Both src and dst are DualView.
    // At runtime figure out where src is up-to-date (preferring device if both spaces are up-to-date). Then:
    // - sync dst to that space, since dst cannot be modified in both spaces at once
    // - copy the data to that space of dst
    // - mark dst modified in that space
    emitter << "if(";
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << ".modifiedHost())\n";
    emitter << "{\n";
    emitter.indent();
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ".syncHost();\n";
    emitter << "Kokkos::deep_copy(";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << "_h, ";
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << "_h);";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ".modifyHost();\n";
    emitter.unindent();
    emitter <<" } else {\n";
    emitter.indent();
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ".syncDevice();\n";
    emitter << "Kokkos::deep_copy(";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << "_d, ";
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << "_d);";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ".modifyDevice();\n";
    emitter.unindent();
    emitter <<" }\n";
  }
  else if(srcSpace == kokkos::MemorySpace::DualView) {
    // src is DualView but dst isn't.
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << ".sync";
    if(dstSpace == kokkos::MemorySpace::Device)
      emitter << "Device();\n";
    else
      emitter << "Host();\n";
    emitter << "Kokkos::deep_copy(";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ", ";
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    if(dstSpace == kokkos::MemorySpace::Device)
      emitter << "_d);\n";
    else
      emitter << "_h);\n";
  }
  else {
    // dst is DualView but src isn't.
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    bool isDevice = srcSpace == kokkos::MemorySpace::Device;
    emitter << ".sync" << (isDevice ? "Device" : "Host") << "();\n";
    emitter << "Kokkos::deep_copy(";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << "." << (isDevice ? "device" : "host") << "_view(), ";
    if(failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << ");";
    if(failed(emitter.emitValue(op.getTarget())))
      return failure();
    emitter << ".modify" << (isDevice ? "Device" : "Host") << "();\n";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::SubViewOp op) {
  Value result = op.getResult();
  Value source = op.getSource();
  auto resultName = emitter.getOrCreateName(result);
  MemRefType resultType = dyn_cast<MemRefType>(result.getType());
  int sourceRank = resultType.getRank();
  auto space = kokkos::getMemSpace(result, emitter.emittingTeamLevel());
  const bool useDynamicOffset = !op.getOffsets().empty();
  const bool useDynamicSizes = !op.getSizes().empty();
  const bool useDynamicStrides = !op.getStrides().empty();
  auto emitOffset = [&](int dim) -> LogicalResult {
    if (useDynamicOffset) {
      if (failed(emitter.emitValue(op.getOffsets()[dim])))
        return failure();
    } else
      emitter << op.getStaticOffsets()[dim];
    return success();
  };
  auto emitSize = [&](int dim) -> LogicalResult {
    if (useDynamicSizes) {
      if (failed(emitter.emitValue(op.getSizes()[dim])))
        return failure();
    } else
      emitter << op.getStaticSizes()[dim];
    return success();
  };
  auto emitStride = [&](int dim) -> LogicalResult {
    if (useDynamicStrides) {
      if (failed(emitter.emitValue(op.getStrides()[dim])))
        return failure();
    } else
      emitter << op.getStaticStrides()[dim];
    return success();
  };
  // In general, the result of this op is a strided view.
  // create the correct LayoutStride object and construct unmanaged views from it.
  emitter << "Kokkos::LayoutStride " << resultName << "_layout(";
  // LayoutStride constructor takes alternating extent, stride for each dimension.
  for(int i = 0; i < sourceRank; i++) {
    if(i)
      emitter << ", ";
    if(failed(emitSize(i)))
      return failure();
    emitter << ", ";
    if(failed(emitStride(i)))
      return failure();
  }
  emitter << ");\n";
  if(space == kokkos::MemorySpace::DualView) {
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::Host))) {
      return failure();
    }
    emitter << " " << resultName << "_host(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << "_h.data() + ";
    for(int i = 0; i < sourceRank; i++) {
      if(i)
        emitter << " + ";
      if(failed(emitOffset(i)))
        return failure();
      emitter << " * ";
      if (failed(emitter.emitValue(source)))
        return failure();
      emitter << "_h.stride_" << i << "()";
    }
    emitter << ", " << resultName << "_layout);\n";
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::Device))) {
      return failure();
    }
    emitter << " " << resultName << "_device(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << "_d.data() + ";
    for(int i = 0; i < sourceRank; i++) {
      if(i)
        emitter << " + ";
      if(failed(emitOffset(i)))
        return failure();
      emitter << " * ";
      if (failed(emitter.emitValue(source)))
        return failure();
      emitter << "_d.stride_" << i << "()";
    }
    emitter << ", " << resultName << "_layout);\n";
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::DualView))) {
      return failure();
    }
    emitter << " " << resultName << "(" << resultName << "_device, " << resultName << "_host, ";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << ");\n";
  }
  else {
    if(failed(emitter.emitStridedMemrefType(op.getLoc(), resultType, space))) {
      return failure();
    }
    emitter << " " << resultName << "(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << ".data() + ";
    for(int i = 0; i < sourceRank; i++) {
      if(i)
        emitter << " + ";
      if(failed(emitOffset(i)))
        return failure();
      emitter << " * ";
      if (failed(emitter.emitValue(source)))
        return failure();
      emitter << ".stride_" << i << "()";
    }
    emitter << ", " << resultName << "_layout);\n";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::ReshapeOp op) {
  Value result = op.getResult();
  Value source = op.getSource();
  // Shape is a statically sized, 1D memref of integers defining result shape
  Value shape = op.getShape();
  if(kokkos::getMemSpace(shape, emitter.emittingTeamLevel()) != kokkos::MemorySpace::Host) {
    return op.emitError("shape memref is used in device code, this case must be added to Kokkos emitter");
  }
  // Using that simplifying assumption, can easily read shape values on host
  auto resultName = emitter.getOrCreateName(result);
  MemRefType resultType = dyn_cast<MemRefType>(result.getType());
  if(!resultType) {
    return op.emitError("not supporting unranked result yet, this case must be added to Kokkos emitter");
  }
  int resultRank = resultType.getRank();
  auto space = kokkos::getMemSpace(result, emitter.emittingTeamLevel());
  if(space == kokkos::MemorySpace::DualView) {
    if(failed(emitter.emitMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::Host))) {
      return failure();
    }
    emitter << " " << resultName << "_host(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << "_h.data()";
    for(int i = 0; i < resultRank; i++) {
      emitter << ", ";
      if(failed(emitter.emitValue(shape)))
        return failure();
      emitter << "(" << i << ")";
    }
    emitter << ");\n";
    if(failed(emitter.emitMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::Device))) {
      return failure();
    }
    emitter << " " << resultName << "_device(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << "_d.data()";
    for(int i = 0; i < resultRank; i++) {
      emitter << ", ";
      if(failed(emitter.emitValue(shape)))
        return failure();
      emitter << "(" << i << ")";
    }
    emitter << ");\n";
    if(failed(emitter.emitMemrefType(op.getLoc(), resultType, kokkos::MemorySpace::DualView))) {
      return failure();
    }
    emitter << " " << resultName << "(" << resultName << "_device, " << resultName << "_host, ";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << ")";
  }
  else {
    if(failed(emitter.emitMemrefType(op.getLoc(), resultType, space))) {
      return failure();
    }
    emitter << " " << resultName << "(";
    if (failed(emitter.emitValue(source)))
      return failure();
    emitter << ".data()";
    for(int i = 0; i < resultRank; i++) {
      emitter << ", ";
      if(failed(emitter.emitValue(shape)))
        return failure();
      emitter << "(" << i << ")";
    }
    emitter << ")";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::CastOp op) {
  // TODO: IR from pipeline usually seems to use this only for converting
  // from static to dynamic dimensions.
  // However, it can also go the other direction and this needs additional logic
  // for that case.
  emitter.assignName(emitter.getOrCreateName(op.getOperand()), op.getResult());
  return success();
}

static bool isNonSplatVectorConstant(arith::ConstantOp op);
static LogicalResult printVectorConstantDecl(KokkosCppEmitter &emitter, arith::ConstantOp op);

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::ConstantOp constantOp) {
  //Register the constant with the emitter so that it can replace usage of this variable with 
  //an equivalent literal. Don't need to declare the actual SSA variable.
  //Non-splat vector constants are declared as variables instead.
  if (isNonSplatVectorConstant(constantOp))
    return printVectorConstantDecl(emitter, constantOp);
  emitter.registerScalarConstant(constantOp.getResult(), constantOp);
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::IndexCastOp indexCastOp) {
  if(failed(emitter.emitType(indexCastOp.getLoc(), indexCastOp.getOut().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(indexCastOp.getOut()) << " = ";
  if(failed(emitter.emitValue(indexCastOp.getIn())))
    return failure();
  emitter << ";\n";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::SIToFPOp sIToFPOp) {
  if(failed(emitter.emitType(sIToFPOp.getLoc(), sIToFPOp.getOut().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(sIToFPOp.getOut()) << " = ";
  if(failed(emitter.emitValue(sIToFPOp.getIn())))
    return failure();
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::MinNumFOp op) {
  if(failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "Kokkos::isnan(";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ") ? ";
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << " : Kokkos::min(";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ", ";
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::MaxNumFOp op) {
  if(failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "Kokkos::isnan(";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ") ? ";
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << " : Kokkos::max(";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ", ";
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::RemFOp op) {
  if(failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "Kokkos::fmod(";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ", ";
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::FPToUIOp op) {
  //In C, float->unsigned conversion when input is negative is implementation defined, but MLIR says it should convert to the nearest value (0)
  if(failed(emitter.emitType(op.getLoc(), op.getOut().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getOut()) << " = (";
  if(failed(emitter.emitValue(op.getIn())))
    return failure();
  emitter << " <= 0.f) ?";
  emitter << "0U : (";
  if(failed(emitter.emitType(op.getLoc(), op.getOut().getType())))
    return failure();
  emitter << ") ";
  if(failed(emitter.emitValue(op.getIn())))
    return failure();
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    func::ConstantOp constantOp) {
  Operation *operation = constantOp.getOperation();
  Attribute value = constantOp.getValueAttr();
  return printConstantOp(emitter, operation, value);
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    cf::AssertOp op) {
  emitter << "if(!" << emitter.getOrCreateName(op.getArg()) << ") Kokkos::abort(";
  if(failed(emitter.emitAttribute(op.getLoc(), op.getMsgAttr())))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printSupportCall(KokkosCppEmitter &emitter, func::CallOp callOp)
{
  // NOTE: do not currently support multiple return values (a tuple) from support functions,
  // but this is OK as none of them return more than 1 value.
  if(callOp.getResults().size() > 1)
    return callOp.emitError("Can't handle support function with multiple results");
  bool pointerResults = emitter.sparseSupportFunctionPointerResults(callOp.getCallee());
  raw_indented_ostream &os = emitter.ostream();
  // Declare the result (if any) in current scope
  bool hasResult = callOp.getResults().size() == 1;
  bool resultIsMemref = hasResult && isa<MemRefType>(callOp.getResult(0).getType());
  kokkos::MemorySpace resultSpace = kokkos::MemorySpace::Host;
  if (hasResult) {
    // Register the space of the result as being HostSpace now
    if (resultIsMemref) {
      resultSpace = kokkos::getMemSpace(callOp.getResult(0), emitter.emittingTeamLevel());
      if(failed(emitter.emitMemrefType(callOp.getLoc(), dyn_cast<MemRefType>(callOp.getResult(0).getType()), resultSpace)))
        return failure();
    } else {
      if(failed(emitter.emitType(callOp.getLoc(), callOp.getResult(0).getType(), false)))
        return failure();
    }
    os << ' ' << emitter.getOrCreateName(callOp.getResult(0)) << ";\n";
  }
  os << "{\n";
  os.indent();
  // If the result is a memref, it is returned via pointer.
  // Declare the StridedMemRefType version here in a local scope.
  if(resultIsMemref)
  {
    if(failed(emitter.emitType(callOp.getLoc(), callOp.getResult(0).getType(), true)))
      return failure();
    os << " " << emitter.getOrCreateName(callOp.getResult(0)) << "_smr;\n";
  }
  // Now go through all the input arguments and convert memrefs to StridedMemRefTypes as well.
  // Because the same Value can be used for multiple arguments, do not create more than one
  // StridedMemRef version per Value.
  llvm::DenseSet<Value> convertedStridedMemrefs;
  for(Value arg : callOp.getOperands())
  {
    if(isa<MemRefType>(arg.getType()))
    {
      if(convertedStridedMemrefs.contains(arg))
        continue;
      if(failed(emitter.emitType(callOp.getLoc(), arg.getType(), true)))
        return failure();
      os << " " << emitter.getOrCreateName(arg) << "_smr = LAPIS::viewToStridedMemref(";
      os << emitter.getOrCreateName(arg);
      // arg's memory space should be either Host or DualView
      auto argMemSpace = kokkos::getMemSpace(arg, emitter.emittingTeamLevel());
      if(argMemSpace == kokkos::MemorySpace::DualView) {
        os << "_h";
      }
      else if(argMemSpace != kokkos::MemorySpace::Host) {
        return callOp.emitError("Passing memref to support function, whose space is neither host nor DualView");
      }
      os << ");\n";
      convertedStridedMemrefs.insert(arg);
    }
  }
  // Finally, emit the call.
  if(hasResult && !pointerResults)
  {
    os << emitter.getOrCreateName(callOp.getResult(0)) << " = ";
  }
  os << emitter.getSparseSupportFunctionName(callOp.getCallee()) << "(";
  // Pointer to the result is first argument, if pointerResult and there is a result
  if(hasResult && pointerResults) {
    if(resultIsMemref)
      os << "&" << emitter.getOrCreateName(callOp.getResult(0)) << "_smr";
    else
      os << "&" << emitter.getOrCreateName(callOp.getResult(0));
    if(callOp.getOperands().size())
      os << ", ";
  }
  // Emit the input arguments, passing in _smr suffixed values for memrefs
  bool firstArg = true;
  for(Value arg : callOp.getOperands()) {
    if(!firstArg)
      os << ", ";
    if(isa<MemRefType>(arg.getType()))
      os << "&" << emitter.getOrCreateName(arg) << "_smr";
    else {
      if(failed(emitter.emitValue(arg)))
        return failure();
    }
    firstArg = false;
  }
  os << ");\n";
  // Lastly, if result is a memref, convert it back to View
  if(hasResult && resultIsMemref) {
    // stridedMemrefToView produces an unmanaged host view.
    // If result is a DualView, wrap it in a DualView here.
    os << emitter.getOrCreateName(callOp.getResult(0)) << " = ";
    os << "LAPIS::stridedMemrefToView<";
    if(failed(emitter.emitMemrefType(callOp.getLoc(), dyn_cast<MemRefType>(callOp.getResult(0).getType()), kokkos::MemorySpace::Host)))
      return failure();
    os << ">(" << emitter.getOrCreateName(callOp.getResult(0)) << "_smr)";
    os << ";\n";
    if(resultSpace == kokkos::MemorySpace::DualView) {
      os << emitter.getOrCreateName(callOp.getResult(0)) << ".syncHostOnDestroy();\n";
    }
  }
  os.unindent();
  os << "}";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, func::CallOp callOp) {
  if(emitter.isSparseSupportFunction(callOp.getCallee()))
    return printSupportCall(emitter, callOp);

  if (failed(emitter.emitAssignPrefix(*callOp.getOperation())))
    return failure();

  raw_ostream &os = emitter.ostream();
  os << callOp.getCallee();
  os << "(";
  if (failed(emitter.emitOperands(*callOp.getOperation())))
    return failure();
  os << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, scf::ForOp forOp) {

  raw_indented_ostream &os = emitter.ostream();

  OperandRange operands = forOp.getInitArgs();
  Block::BlockArgListType iterArgs = forOp.getRegionIterArgs();
  Operation::result_range results = forOp.getResults();

  for (OpResult result : results) {
    if (failed(emitter.emitVariableDeclaration(forOp.getLoc(), result,
                                               /*trailingSemicolon=*/true)))
      return forOp.emitError("Failed to declare scf.for results");
  }

  for (auto pair : llvm::zip(iterArgs, operands)) {
    if (failed(emitter.emitType(forOp.getLoc(), std::get<0>(pair).getType())))
      return failure();
    os << " " << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
    if(failed(emitter.emitValue(std::get<1>(pair))))
      return failure();
    os << ";";
    os << "\n";
  }

  os << "for (";
  if (failed(
          emitter.emitType(forOp.getLoc(), forOp.getInductionVar().getType())))
    return failure();
  os << " ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " = ";
  if(failed(emitter.emitValue(forOp.getLowerBound())))
    return failure();
  os << "; ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " < ";
  if(failed(emitter.emitValue(forOp.getUpperBound())))
    return failure();
  os << "; ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " += ";
  if(failed(emitter.emitValue(forOp.getStep())))
    return failure();
  os << ") {\n";
  os.indent();

  Region &forRegion = forOp.getRegion();
  auto regionOps = forRegion.getOps();

  // We skip the trailing yield op because this updates the result variables
  // of the for op in the generated code. Instead we update the iterArgs at
  // the end of a loop iteration and set the result variables after the for
  // loop.
  for (auto it = regionOps.begin(); std::next(it) != regionOps.end(); ++it) {
    if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
      return it->emitError("Failed to emit scf.for body op");
  }

  Operation *yieldOp = forRegion.getBlocks().front().getTerminator();
  // Copy yield operands into iterArgs at the end of a loop iteration.
  for (auto pair : llvm::zip(iterArgs, yieldOp->getOperands())) {
    BlockArgument iterArg = std::get<0>(pair);
    Value operand = std::get<1>(pair);
    os << emitter.getOrCreateName(iterArg) << " = ";
    if(failed(emitter.emitValue(operand)))
      return failure();
    emitter << ";\n";
  }

  os.unindent() << "}";

  // Copy iterArgs into results after the for loop.
  for (auto pair : llvm::zip(results, iterArgs)) {
    OpResult result = std::get<0>(pair);
    BlockArgument iterArg = std::get<1>(pair);
    os << "\n"
       << emitter.getOrCreateName(result) << " = ";
    if(failed(emitter.emitValue(iterArg)))
      return failure();
    emitter << ";";
  }

  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, scf::WhileOp whileOp) {
  auto condOp = whileOp.getConditionOp();
  auto yieldOp = whileOp.getYieldOp();

  //Declare the before args, after args, and results.
  for (auto pair : llvm::zip(whileOp.getBeforeArguments(), whileOp.getInits())) {
  //for (OpResult beforeArg : whileOp.getBeforeArguments()) {
    // Before args are initialized to the whileOp's "inits"
    if(failed(emitter.emitType(whileOp.getLoc(), std::get<0>(pair).getType())))
      return failure();
    emitter << ' ' << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
    if(failed(emitter.emitValue(std::get<1>(pair))))
      return failure();
    emitter << ";\n";
  }
  for (auto afterArg : whileOp.getAfterArguments()) {
    if (failed(emitter.emitVariableDeclaration(whileOp.getLoc(), afterArg, /*trailingSemicolon=*/true)))
      return failure();
  }
  for (OpResult result : whileOp.getResults()) {
    if (failed(emitter.emitVariableDeclaration(whileOp.getLoc(), result, /*trailingSemicolon=*/true)))
      return failure();
  }

  emitter << "while(true) {\n";
  emitter.indent();
  //Emit the "before" block ops, except the scf.condition terminator
  for (auto& beforeOp : *whileOp.getBeforeBody()) {
    if (!isa<scf::ConditionOp>(beforeOp)) {
      if (failed(emitter.emitOperation(beforeOp, /*trailingSemicolon=*/true)))
        return failure();
    }
  }

  // condition op has a bool condition operand.
  // If true, forward remaining arguments to after block and continue.
  // If false, forward to results and break.
  emitter << "if(";
  if(failed(emitter.emitValue(condOp.getCondition())))
    return failure();
  emitter << ") {\n";
  emitter.indent();
  for (auto pair : llvm::zip(whileOp.getAfterArguments(), whileOp.getConditionOp().getArgs())) {
    // After args are initialized to the args passed by ConditionOp 
    emitter << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
    if(failed(emitter.emitValue(std::get<1>(pair))))
      return failure();
    emitter << ";\n";
  }
  emitter.unindent();
  emitter << "}\n";
  emitter << "else {\n";
  emitter.indent();
  for (auto pair : llvm::zip(whileOp.getResults(), whileOp.getConditionOp().getArgs())) {
    emitter << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
    if(failed(emitter.emitValue(std::get<1>(pair))))
      return failure();
    emitter << ";\n";
  }
  emitter << "break;\n";
  emitter.unindent();
  emitter << "}";
  //Emit the "after" block ops, except the scf.yield terminator
  for (auto& afterOp : *whileOp.getAfterBody()) {
    if (!isa<scf::YieldOp>(afterOp)) {
      if (failed(emitter.emitOperation(afterOp, /*trailingSemicolon=*/true)))
        return failure();
    }
  }
  // Copy yield operands into before block args at the end of a loop iteration.
  for (auto pair : llvm::zip(whileOp.getBeforeArguments(), yieldOp.getOperands())) {
    BlockArgument iterArg = std::get<0>(pair);
    Value operand = std::get<1>(pair);
    emitter << emitter.getOrCreateName(iterArg) << " = ";
    if(failed(emitter.emitValue(operand)))
      return failure();
    emitter << ";\n";
  }
  emitter.unindent();
  emitter << "}\n";
  return success();
}

static bool isKokkosReductionIdentity(std::string reduction, Value val) {
  auto op = val.getDefiningOp();
  if(auto cst = dyn_cast<arith::ConstantOp>(op)) {
    Attribute attr = cst.getValueAttr();
    if (auto fattr = dyn_cast<FloatAttr>(attr)) {
      APFloat floatval = fattr.getValue();
      if(reduction == "") {
        // sum
        return floatval.isZero();
      }
      else if(reduction == "Prod") {
        return floatval.isExactlyValue(1.0);
        // Change to this when LLVM is updated!
        // return floatval.isOne();
      }
      else if(reduction == "Max") {
        return floatval.isNegInfinity();
      }
      else if(reduction == "Min") {
        return floatval.isPosInfinity();
      }
      return false;
    }
    else if (auto iattr = dyn_cast<IntegerAttr>(attr)) {
      bool isUnsigned = false;
      if(auto itype = dyn_cast<IntegerType>(iattr.getType())) {
        isUnsigned = shouldMapToUnsigned(itype.getSignedness());
      }
      APInt intval = iattr.getValue();
      if(reduction == "") {
        // sum
        return intval.isZero();
      }
      else if(reduction == "Prod") {
        return intval.isOne();
      }
      else if(reduction == "Max") {
        if(isUnsigned)
          return intval.isMinValue(); // equivalent to isZero()
        else
          return intval.isMinSignedValue();
      }
      else if(reduction == "Min") {
        if(isUnsigned)
          return intval.isMaxValue();
        else
          return intval.isMaxSignedValue();
      }
      else if(reduction == "BAnd") {
        return intval.isAllOnes();
      }
      else if(reduction == "BOr") {
        return intval.isZero();
      }
      return false;
    }
  }
  // val isn't a constant, or isn't an int/float type, so can't make any determination
  return false;
}

// If the join represented by op is a built-in reducer in Kokkos, return true and set reduction to its
// type name in C++ (Kokkos::Prod, Kokkos::Min, etc) or "" in the case of Sum.
// Otherwise return false.
static bool isBuiltinReduction(std::string& reduction, Block& join) {
  // Built-in joins will have exactly two ops in the body: a binary arithmetic op on the two arguments, and a yield of that result.
  // Note: all Kokkos built-in reductions have commutative joins, so here we test for both permutations of the arguments as operands.
  //
  // TODO! Check that op.getIdentity() matches the corresponding Kokkos reduction identity before returning true.
  // However, this should already match in all cases.
  auto joinArgs = join.getArguments();
  if(joinArgs.size() != 2)
    return false;
  Value arg1 = joinArgs[0];
  Value arg2 = joinArgs[1];
  SmallVector<Operation*> joinOps;
  for(Operation& op : join.getOperations()) {
    joinOps.push_back(&op);
    if(joinOps.size() > 2)
      return false;
  }
  Operation* op1 = joinOps[0];
  Operation* op2 = joinOps[1];
  if(op1->getNumOperands() != 2 || op1->getNumResults() != 1)
    return false;
  // Is the second op a yield of the first op's result?
  if(!isa<kokkos::YieldOp>(op2) || op1->getResults()[0] != op2->getOperands()[0])
    return false;
  // Does op1 take joinArgs as its two operands?
  if(!((op1->getOperands()[0] == arg1 && op1->getOperands()[1] == arg2)
      || (op1->getOperands()[0] == arg2 && op1->getOperands()[1] == arg1))) {
    return false;
  }
  Type type = op2->getOperands()[0].getType();
  // Finally, if op1 has one of the supported types, return true.
  if(isa<arith::AddFOp, arith::AddIOp>(op1)) {
    reduction = "";
    return true;
  }
  else if(isa<arith::MulFOp, arith::MulIOp>(op1)) {
    reduction = "Kokkos::Prod";
    return true;
  }
  else if(isa<arith::AndIOp>(op1)) {
    // Note: MLIR makes no distinction between logical and bitwise AND.
    // AndIOp always behaves like a bitwise AND.
    reduction = "Kokkos::BAnd";
    return true;
  }
  else if(isa<arith::OrIOp>(op1)) {
    // Note: MLIR makes no distinction between logical and bitwise OR.
    // OrIOp always behaves like a bitwise OR.
    reduction = "Kokkos::BOr";
    return true;
  }
  else if(isa<arith::MaximumFOp>(op1)) {
    reduction = "Kokkos::Max";
    return true;
  }
  else if(isa<arith::MinimumFOp>(op1)) {
    reduction = "Kokkos::Min";
    return true;
  }
  // We can only use the Kokkos built-in for integer min/max if the signedness of the op matches the type.
  // Otherwise, we have to emit a custom reducer that casts to the correct signedness before applying min/maxc.
  else if((isa<arith::MaxSIOp>(op1) && type.isSignedInteger()) || (isa<arith::MaxUIOp>(op1) && type.isUnsignedInteger())) {
    reduction = "Kokkos::Max";
    return true;
  }
  else if((isa<arith::MinSIOp>(op1) && type.isSignedInteger()) || (isa<arith::MinUIOp>(op1) && type.isUnsignedInteger())) {
    reduction = "Kokkos::Min";
    return true;
  }
  // The reduction is some binary operation, but not one that Kokkos has as a built-in reducer.
  return false;
}

LogicalResult KokkosCppEmitter::joinReductionInits(ValueRange results, kokkos::UpdateReductionOp op)
{
  int numReductions = op.getNumReductions();
  for(int i = 0; i < numReductions; i++) {
    Block& join = op.getBody(i);
    Value init = op.getInit(i);
    Type type = op.getReductionType(i);

    std::string kokkosReducer;
    bool isKokkosReduction = isBuiltinReduction(kokkosReducer, join);
    if(!isKokkosReduction)
      return op.emitError("LAPIS C++ emitter currently only supports built-in Kokkos reducers, not custom reducers");
    if(!isKokkosReductionIdentity(kokkosReducer, init)) {
      // init element is not the same as the reduction identity, so we have to join it with the final result.
      // Name Sum explicitly here, since we have to declare a reducer instance.
      if(kokkosReducer == "")
        kokkosReducer = "Kokkos::Sum";
      Value result = results[i];
      auto resultName = getOrCreateName(result);
      *this << kokkosReducer << "<";
      if(failed(emitType(op.getLoc(), type)))
        return failure();
      *this << "> " << resultName << "_joiner(" << resultName << ");\n";
      *this << resultName << "_joiner.join(" << resultName << ", ";
      if(failed(emitValue(init)))
        return failure();
      *this << ");\n";
    }
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::RangeParallelOp op) {
  // Declare any results (which can only be produced by reductions).
  // These don't need to be initialized.
  int numReductions = op.getNumReductions();
  for(Value result : op->getResults())
  {
    if(failed(emitter.emitType(op.getLoc(), result.getType())))
      return failure();
    emitter << ' ' << emitter.getOrCreateName(result) << ";\n";
  }
  if(numReductions)
    emitter << "Kokkos::parallel_reduce";
  else
    emitter << "Kokkos::parallel_for";
  emitter << "(";
  bool isMDPolicy = op.getNumLoops() > 1;
  // Does the Kokkos policy only support a single reducer and/or Sum as the reducer?
  bool singleSumOnly = false;
  // Construct the policy, based on the level and iteration rank of op
  switch(op.getParallelLevel()) {
    case kokkos::ParallelLevel::RangePolicy:
      if(isMDPolicy)
        emitter << "Kokkos::MDRangePolicy";
      else
        emitter << "Kokkos::RangePolicy";
      break;
    case kokkos::ParallelLevel::TeamVector:
      if(isMDPolicy) {
        emitter << "Kokkos::TeamVectorMDRange";
        singleSumOnly = true;
      }
      else
        emitter << "Kokkos::TeamVectorRange";
      break;
    case kokkos::ParallelLevel::TeamThread:
      if(isMDPolicy) {
        emitter << "Kokkos::TeamThreadMDRange";
        singleSumOnly = true;
      }
      else
        emitter << "Kokkos::TeamThreadRange";
      break;
    case kokkos::ParallelLevel::ThreadVector:
      if(isMDPolicy) {
        emitter << "Kokkos::ThreadVectorMDRange";
        singleSumOnly = true;
      }
      else
        emitter << "Kokkos::ThreadVectorRange";
      break;
  }
  if(op.getParallelLevel() == kokkos::ParallelLevel::RangePolicy) {
    emitter << "<";
    if(op.getExecutionSpace() == kokkos::ExecutionSpace::Host)
      emitter << "Kokkos::DefaultHostExecutionSpace";
    else
      emitter << "Kokkos::DefaultExecutionSpace";
    // For multidimensional policies, use Iterate::Right to maximize locality in common cases (since all views are LayoutRight).
    if(isMDPolicy) {
      emitter << ", Kokkos::Rank<" << op.getNumLoops() << ", Kokkos::Iterate::Right, Kokkos::Iterate::Right>";
    }
    emitter << ">";
  }
  emitter << "(";
  if(op.getParallelLevel() != kokkos::ParallelLevel::RangePolicy)
    emitter << "team, ";
  if(isMDPolicy) {
    if(op.getParallelLevel() == kokkos::ParallelLevel::RangePolicy) {
      // (Device-level) MDRangePolicy takes two N-element tuples (begins, ends)
      emitter << "{";
      for(size_t i = 0; i < op.getNumLoops(); i++) {
        if(i > 0)
          emitter << ", ";
        emitter << "int64_t(0)";
      }
      emitter << "}, ";
      emitter << "{";
      int count = 0;
      for(Value bound : op.getUpperBound()) {
        if(count++)
          emitter << ", ";
        emitter << "int64_t(";
        if(failed(emitter.emitValue(bound)))
          return failure();
        emitter << ")";
      }
      emitter << "}";
    }
    else {
      // But nested MD policies just take the upper bounds as arguments directly
      int count = 0;
      for(Value bound : op.getUpperBound()) {
        if(count++)
          emitter << ", ";
        if(failed(emitter.emitValue(bound)))
          return failure();
      }
    }
  }
  else {
    // 1D RangePolicy. Requires both lower and upper bounds.
    emitter << "0, ";
    if(failed(emitter.emitValue(op.getUpperBound().front())))
      return failure();
  }
  emitter << "),\n";
  if(op.getExecutionSpace() == kokkos::ExecutionSpace::Device)
    emitter << "KOKKOS_LAMBDA(";
  else
    emitter << "[=](";
  // Declare induction variables
  int count = 0;
  for(auto iv : op.getInductionVars()) {
    if(count++)
      emitter << ", ";
    if(failed(emitter.emitType(op.getLoc(), iv.getType())))
      return failure();
    emitter << ' ' << emitter.getOrCreateName(iv);
  }
  int depth = kokkos::getOpParallelDepth(op) - 1;
  if(numReductions) {
    int count = 0;
    for(Value result : op->getResults()) {
      emitter << ", ";
      if(failed(emitter.emitType(op.getLoc(), result.getType())))
        return failure();
      emitter << "& lreduce" << depth << "_" << count++;
    }
  }
  emitter << ") {\n";
  // Emit body ops.
  emitter.ostream().indent();
  for(Operation& bodyOp : op.getRegion().getOps()) {
    if(failed(emitter.emitOperation(bodyOp, true)))
      return failure();
  }
  emitter.ostream().unindent();
  emitter << "}";
  if(singleSumOnly && numReductions > 1) {
    return op.emitError("Kokkos does not support multiple reducers for nested MDRange policies");
  }
  if(numReductions) {
    kokkos::UpdateReductionOp reduction = op.getReduction();
    if(!reduction)
      return op.emitError("Could not find UpdateReductionOp inside parallel op with result(s)");
    for(int i = 0; i < numReductions; i++) {
      std::string kokkosReducer;
      if(!isBuiltinReduction(kokkosReducer, reduction.getBody(i)))
        return op.emitError("LAPIS currently does not support custom reducers");
      if(singleSumOnly && kokkosReducer != "")
        return op.emitError("Kokkos does not support non-Sum reducers for nested MDRange policies");
      Value result = op.getResults()[i];
      // Pass in reducer arguments to parallel_reduce
      emitter << ", ";
      if(kokkosReducer != "") {
        emitter << kokkosReducer << "<";
        if(failed(emitter.emitType(op.getLoc(), result.getType())))
          return failure();
        emitter << ">(";
      }
      emitter << emitter.getOrCreateName(result);
      if(kokkosReducer != "") {
        emitter << ")";
      }
    }
    emitter << ");\n";
    if(failed(emitter.joinReductionInits(op.getResults(), op.getReduction())))
      return failure();
  }
  else
    emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::TeamParallelOp op) {
  // Declare any results (which can only be produced by reductions).
  // These don't need to be initialized.
  bool numReductions = op.getNumReductions();
  for(Value result : op->getResults())
  {
    if(failed(emitter.emitType(op.getLoc(), result.getType())))
      return failure();
    emitter << ' ' << emitter.getOrCreateName(result) << ";\n";
  }
  std::string lambda = "lambda_" + emitter.getUniqueIdentifier();
  // First, declare the lambda.
  emitter << "auto " << lambda << " = \n";
  emitter << "KOKKOS_LAMBDA(const LAPIS::TeamMember& team";
  if(numReductions) {
    if(op->getNumResults() > 1)
      return op.emitError("Currently, can only handle 1 reducer per parallel");
    int count = 0;
    for(Value result : op->getResults()) {
      emitter << ", ";
      if(failed(emitter.emitType(op.getLoc(), result.getType())))
        return failure();
      emitter << "& lreduce0_" << count++;
    }
  }
  emitter << ") {\n";
  // Within the body of this loop, replace uses of the 5 block operands with
  // the correct values from the Kokkos team handle.
  emitter.assignName("team.league_size()", op.getLeagueSize());
  emitter.assignName("team.team_size()", op.getTeamSize());
  emitter.assignName("team.league_rank()", op.getLeagueRank());
  emitter.assignName("team.team_rank()", op.getTeamRank());
  // Emit body ops.
  emitter.ostream().indent();
  for(Operation& bodyOp : op.getRegion().getOps()) {
    if(failed(emitter.emitOperation(bodyOp, true)))
      return failure();
  }
  emitter.ostream().unindent();
  emitter << "};\n";
  // Find the policy's vector length based on two runtime values: the hint operand to ThreadParallel,
  // and the maximum vector length determined by Kokkos.
  // If the hint value is 0, it means no hint was provided so arbitrarily use 8 as the target.
  // TODO: is there a better choice for this?
  std::string vectorLengthTarget = "targetVectorLength_" + emitter.getUniqueIdentifier();
  emitter << "size_t " << vectorLengthTarget << " = ";
  if(failed(emitter.emitValue(op.getVectorLengthHint())))
    return failure();
  emitter << " ? ";
  if(failed(emitter.emitValue(op.getVectorLengthHint())))
    return failure();
  emitter << " : 8;\n";
  std::string vectorLength = "vectorLength_" + emitter.getUniqueIdentifier();
  emitter << "size_t " << vectorLength << " = Kokkos::min<size_t>(";
  emitter << vectorLengthTarget << ", LAPIS::TeamPolicy::vector_length_max());\n";
  // Since we have a lambda and a vector length, we can now query a temporary TeamPolicy for the
  // best team size (if op was not given a team size hint)
  std::string teamSize = "teamSize_" + emitter.getUniqueIdentifier();
  emitter << "size_t " << teamSize << " = ";
  if(failed(emitter.emitValue(op.getTeamSizeHint())))
    return failure();
  emitter << ";\n";
  emitter << "if(" << teamSize << ") {\n";
  emitter.ostream().indent();
  // Team size hint was given, so just cap it at team_size_max
  emitter << teamSize << " = Kokkos::min<size_t>(" << teamSize << ", ";
  emitter << "LAPIS::TeamPolicy(1, 1, " << vectorLength << ").team_size_max(" << lambda << ", ";
  if(numReductions)
    emitter << "Kokkos::ParallelReduceTag{}";
  else
    emitter << "Kokkos::ParallelForTag{}";
  emitter << "));\n";
  emitter.ostream().unindent();
  emitter << "}\n";
  emitter << "else {\n";
  emitter.ostream().indent();
  emitter << teamSize << " = ";
  emitter << "LAPIS::TeamPolicy(1, 1, " << vectorLength << ").team_size_recommended(" << lambda << ", ";
  if(numReductions)
    emitter << "Kokkos::ParallelReduceTag{}";
  else
    emitter << "Kokkos::ParallelForTag{}";
  emitter << ");\n";
  emitter.ostream().unindent();
  emitter << "}\n";
  // Finally, launch the lambda with the correct policy.
  if(numReductions)
    emitter << "Kokkos::parallel_reduce";
  else
    emitter << "Kokkos::parallel_for";
  emitter << "(LAPIS::TeamPolicy(";
  if(failed(emitter.emitValue(op.getLeagueSize())))
    return failure();
  emitter << ", " << teamSize << ", " << vectorLength << "), " << lambda;
  if(numReductions) {
    kokkos::UpdateReductionOp reduction = op.getReduction();
    if(!reduction)
      return op.emitError("Could not find UpdateReductionOp inside parallel op with result(s)");
    for(int i = 0; i < numReductions; i++) {
      std::string kokkosReducer;
      if(!isBuiltinReduction(kokkosReducer, reduction.getBody(i)))
        return op.emitError("Do not yet support non-builtin reducers");
      Value result = op.getResults()[i];
      // Pass in reducer arguments to parallel_reduce
      emitter << ", ";
      if(kokkosReducer != "") {
        emitter << kokkosReducer << "<";
        if(failed(emitter.emitType(op.getLoc(), result.getType())))
          return failure();
        emitter << ">(";
      }
      emitter << emitter.getOrCreateName(result);
      if(kokkosReducer != "")
        emitter << ")";
    }
    emitter << ");\n";
    if(failed(emitter.joinReductionInits(op.getResults(), op.getReduction())))
      return failure();
  }
  else
    emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::ThreadParallelOp op) {
  // Declare any results (which can only be produced by reductions).
  // These don't need to be initialized.
  int numReductions = op.getNumReductions();
  for(Value result : op->getResults())
  {
    if(failed(emitter.emitType(op.getLoc(), result.getType())))
      return failure();
    emitter << ' ' << emitter.getOrCreateName(result) << ";\n";
  }
  std::string lambda = "lambda_" + emitter.getUniqueIdentifier();
  // First, declare the lambda.
  emitter << "auto " << lambda << " = \n";
  emitter << "KOKKOS_LAMBDA(const LAPIS::TeamMember& team";
  if(numReductions) {
    if(op->getNumResults() > 1)
      return op.emitError("Currently, can only handle 1 reducer per parallel");
    int count = 0;
    for(Value result : op->getResults()) {
      emitter << ", ";
      if(failed(emitter.emitType(op.getLoc(), result.getType())))
        return failure();
      emitter << "& lreduce0_" << count++;
    }
  }
  emitter << ") {\n";
  // Compute the outer induction variable in terms of league rank, team rank and team size.
  emitter << "  size_t induction = team.league_rank() * team.team_size() + team.team_rank();\n";
  // And exit immediately if this thread has nothing to do.
  // This is OK because ThreadParallel can't contain any team-wide synchronization.
  emitter << "  if(induction >= ";
  if(failed(emitter.emitValue(op.getNumIters())))
    return failure();
  emitter << ") return;\n";
  emitter.assignName("induction", op.getInductionVar());
  // Emit body ops.
  emitter.ostream().indent();
  for(Operation& bodyOp : op.getRegion().getOps()) {
    if(failed(emitter.emitOperation(bodyOp, true)))
      return failure();
  }
  emitter.ostream().unindent();
  emitter << "};\n";
  // Find the policy's vector length based on two runtime values: the hint operand to ThreadParallel,
  // and the maximum vector length determined by Kokkos.
  // If the hint value is 0, it means no hint was provided so arbitrarily use 8 as the target.
  // TODO: is there a better choice for this?
  std::string vectorLength = "vectorLength_" + emitter.getUniqueIdentifier();
  emitter << "int " << vectorLength << " = ";
  if(failed(emitter.emitValue(op.getVectorLengthHint())))
    return failure();
  emitter << " ? LAPIS::threadParallelVectorLength(";
  if(failed(emitter.emitValue(op.getVectorLengthHint())))
    return failure();
  emitter << ") : 8;\n";
  // Since we have a lambda and a vector length, we can now query a temporary TeamPolicy for the best team size
  std::string teamSize = "teamSize_" + emitter.getUniqueIdentifier();
  emitter << "size_t " << teamSize << " = LAPIS::TeamPolicy(1, 1, " << vectorLength << ").team_size_recommended(" << lambda << ", ";
  if(numReductions)
    emitter << "Kokkos::ParallelReduceTag{}";
  else
    emitter << "Kokkos::ParallelForTag{}";
  emitter << ");\n";
  // Get league size from team size and number of outer iters op performs
  std::string leagueSize = "leagueSize_" + emitter.getUniqueIdentifier();
  emitter << "size_t " << leagueSize << " = (";
  if(failed(emitter.emitValue(op.getNumIters())))
    return failure();
  emitter << " + " << teamSize << " - 1) / " << teamSize << ";\n";
  // Finally, launch the lambda with the correct policy.
  if(numReductions)
    emitter << "Kokkos::parallel_reduce";
  else
    emitter << "Kokkos::parallel_for";
  emitter << "(LAPIS::TeamPolicy(" << leagueSize << ", " << teamSize << ", " << vectorLength << "), " << lambda;
  if(numReductions) {
    // Determine what kind of reduction is being done, if any
    kokkos::UpdateReductionOp reduction = op.getReduction();
    if(!reduction)
      return op.emitError("Could not find UpdateReductionOp inside parallel op with result(s)");
    for(int i = 0; i < numReductions; i++) {
      std::string kokkosReducer;
      if(!isBuiltinReduction(kokkosReducer, reduction.getBody(i)))
        return op.emitError("Do not yet support non-builtin reducers");
      Value result = op.getResults()[i];
      // Pass in reducer arguments to parallel_reduce
      emitter << ", ";
      if(kokkosReducer != "") {
        emitter << kokkosReducer << "<";
        if(failed(emitter.emitType(op.getLoc(), result.getType())))
          return failure();
        emitter << ">(";
      }
      emitter << emitter.getOrCreateName(result);
      if(kokkosReducer != "")
        emitter << ")";
    }
    emitter << ");\n";
    if(failed(emitter.joinReductionInits(op.getResults(), op.getReduction())))
      return failure();
  }
  else
    emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::TeamBarrierOp op) {
  // note: the name "team" is hardcoded in the emitter for TeamParallelOp.
  // The team handle is not represented as a Value anywhere in the IR.
  emitter << "team.team_barrier()";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::SingleOp op) {
  // If op has results (broadcasted values) declare them now.
  // This assumes that any types being broadcast are plain-old-data.
  for(Value result : op->getResults())
  {
    if(failed(emitter.emitType(op.getLoc(), result.getType())))
      return failure();
    emitter << ' ' << emitter.getOrCreateName(result) << ";\n";
  }
  emitter << "Kokkos::single(";
  switch(op.getLevel())
  {
    case kokkos::SingleLevel::PerTeam:
      emitter << "Kokkos::PerTeam"; break;
    case kokkos::SingleLevel::PerThread:
      emitter << "Kokkos::PerThread"; break;
  }
  emitter << "(team), [&](";
  // prefix output arguments with "l" to follow common Kokkos convention
  int count = 0;
  for(Value result : op->getResults()) {
    if(count++) emitter << ", ";
    if(failed(emitter.emitType(op.getLoc(), result.getType())))
      return failure();
    emitter << "& l" << emitter.getOrCreateName(result);
  }
  emitter << ") {\n";
  emitter.ostream().indent();
  // Now emit the statements inside the single body.
  // kokkos.yield has special behavior: assigns to the local broadcast value(s)
  for(Operation& bodyOp : op.getRegion().getOps()) {
    if(auto yield = dyn_cast<kokkos::YieldOp>(bodyOp)) {
      // Assign yield operands to the output arguments one-to-one
      for(auto p : llvm::zip(op->getResults(), yield.getOperands())) {
        Value result = std::get<0>(p);
        Value operand = std::get<1>(p);
        emitter << "l" << emitter.getOrCreateName(result) << " = " << emitter.getOrCreateName(operand) << ";\n";
      }
    }
    else {
      if(failed(emitter.emitOperation(bodyOp, true)))
        return failure();
    }
  }
  emitter.ostream().unindent();
  emitter << "}";
  // Finally, pass a reference to each output for receiving broadcasted values.
  for(Value result : op->getResults()) {
    emitter << ", " << emitter.getOrCreateName(result);
  }
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::UpdateReductionOp op) {
  for(size_t i = 0; i < op.getNumReductions(); i++) {
    std::string kokkosReducer;
    bool isBuiltin = isBuiltinReduction(kokkosReducer, op.getBody(i));
    // TODO: for non-builtin reductions, declare a reducer type into declOS (with operator+ overloaded)
    // and wrap result and partial reduction in that.
    if(!isBuiltin)
      return op.emitError("Currently, emitter can only handle reductions that are built-in to Kokkos");
    // Get the depth of the enclosing parallel, which determines the name of the local reduction value
    int depth = kokkos::getOpParallelDepth(op) - 1;
    std::string partialReduction = std::string("lreduce") + std::to_string(depth) + "_" + std::to_string(i);
    Value contribute = op.getUpdate(i);
    Block& body = op.getBody(i);
    // Body has 2 arguments
    Value arg1 = body.getArguments()[0];
    Value arg2 = body.getArguments()[1];
    // Within the body of op, replace arg1 with the name partialReduction
    emitter.assignName(partialReduction, arg1);
    // and arg2 with the name of the value to contribute
    emitter.assignName(emitter.getOrCreateName(contribute), arg2);
    // Now emit the ops of the body. When yield is encountered, just assign the operand to partialReduction.
    for(Operation& bodyOp : body.getOperations()) {
      if(auto yield = dyn_cast<kokkos::YieldOp>(bodyOp)) {
        emitter << partialReduction << " = " << emitter.getOrCreateName(bodyOp.getOperands()[0]) << ";\n";
      }
      else {
        if(failed(emitter.emitOperation(bodyOp, true)))
          return failure();
      }
    }
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::SyncOp op) {
  emitter << emitter.getOrCreateName(op.getView()) << ".sync";
  if(op.getMemorySpace() == kokkos::MemorySpace::Host)
    emitter << "Host()";
  else
    emitter << "Device()";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::ModifyOp op) {
  emitter << emitter.getOrCreateName(op.getView()) << ".modify";
  if(op.getMemorySpace() == kokkos::MemorySpace::Host)
    emitter << "Host()";
  else
    emitter << "Device()";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::YieldOp op) {
  // YieldOp in general doesn't do anything.
  // In contexts where it does (e.g. UpdateReductionOp), it will be handled there.
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, kokkos::AllocScratchOp op) {
  // Get the constant address range of this scratch view
  size_t addrBegin = op.getScratchBegin();
  size_t addrEnd = op.getScratchEnd();
  // 2 constexpr values are defined in every team-level function:
  // - L0_scratch_max
  // - l1_cutoff
  // and two pointers are scratch0 and scratch1.
  // Use L0 scratch max to decide which level to allocate this view, and
  // l1_cutoff to shift the address for views in L1.
  MemRefType mrt = op.getType();
  Type elem = mrt.getElementType();
  auto name = emitter.getOrCreateName(op.getResult());
  emitter << "constexpr bool " << name << "_spill = " << addrEnd << " > L0_scratch_max;\n";
  // All scratch allocations are contiguous and have a layout we control
  // (for now, always LayoutRight). Also AnonymousSpace and Unmanaged.
  if(failed(emitter.emitScratchMemrefType(op.getLoc(), mrt)))
    return failure();
  emitter << " ";
  emitter << name << "((";
  if(failed(emitter.emitType(op.getLoc(), elem)))
    return failure();
  emitter << "*) (" << name << "_spill ? (scratch1 + " << addrBegin << " - l1_cutoff) : (scratch0 + " << addrBegin << ")));\n";
  return success();
}

/// Matches a block containing a "simple" reduction. The expected shape of the
/// block is as follows.
///
///   ^bb(%arg0, %arg1):
///     %0 = OpTy(%arg0, %arg1)
///     scf.reduce.return %0
template <typename... OpTy>
static bool matchSimpleReduction(Block &block) {
  if (block.empty() || llvm::hasSingleElement(block) ||
      std::next(block.begin(), 2) != block.end())
    return false;

  if (block.getNumArguments() != 2)
    return false;

  SmallVector<Operation *, 4> combinerOps;
  Value reducedVal = matchReduction({block.getArguments()[1]},
                                    /*redPos=*/0, combinerOps);

  if (!reducedVal || !isa<BlockArgument>(reducedVal) ||
      combinerOps.size() != 1)
    return false;

  return isa<OpTy...>(combinerOps[0]) &&
         isa<scf::ReduceReturnOp>(block.back()) &&
         block.front().getOperands() == block.getArguments();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, scf::IfOp ifOp) {
  raw_indented_ostream &os = emitter.ostream();

  for (OpResult result : ifOp.getResults()) {
    if (failed(emitter.emitVariableDeclaration(ifOp.getLoc(), result,
                                               /*trailingSemicolon=*/true)))
      return failure();
  }

  os << "if (";
  if (failed(emitter.emitOperands(*ifOp.getOperation())))
    return failure();
  os << ") {\n";
  os.indent();

  Region &thenRegion = ifOp.getThenRegion();
  for (Operation &op : thenRegion.getOps()) {
    // Note: This prints a superfluous semicolon if the terminating yield op has
    // zero results.
    if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/true)))
      return failure();
  }

  os.unindent() << "}";

  Region &elseRegion = ifOp.getElseRegion();
  if (!elseRegion.empty()) {
    os << " else {\n";
    os.indent();

    for (Operation &op : elseRegion.getOps()) {
      // Note: This prints a superfluous semicolon if the terminating yield op
      // has zero results.
      if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/true)))
        return failure();
    }

    os.unindent() << "}";
  }

  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, scf::YieldOp yieldOp) {
  raw_ostream &os = emitter.ostream();
  Operation &parentOp = *yieldOp.getOperation()->getParentOp();

/*
  if (yieldOp.getNumOperands() != parentOp.getNumResults()) {
    return yieldOp.emitError("number of operands does not to match the number "
                             "of the parent op's results");
  }
*/

  if (failed(interleaveWithError(
          llvm::zip(parentOp.getResults(), yieldOp.getOperands()),
          [&](auto pair) -> LogicalResult {
            auto result = std::get<0>(pair);
            auto operand = std::get<1>(pair);
            os << emitter.getOrCreateName(result) << " = ";

            if (!emitter.hasValueInScope(operand))
              return yieldOp.emitError("operand value not in scope");
            if(failed(emitter.emitValue(operand)))
              return failure();
            return success();
          },
          [&]() { os << ";\n"; })))
    return failure();

  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    func::ReturnOp returnOp) {
  // First, sync all tensor-owned DualViews with
  // lifetimes inside this function to host.
  raw_ostream &os = emitter.ostream();
  os << "return";
  switch (returnOp.getNumOperands()) {
  case 0:
    return success();
  case 1:
    os << " " << emitter.getOrCreateName(returnOp.getOperand(0));
    return success(emitter.hasValueInScope(returnOp.getOperand(0)));
  default:
    os << " std::make_tuple(";
    if (failed(emitter.emitOperandsAndAttributes(*returnOp.getOperation())))
      return failure();
    os << ")";
    return success();
  }
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, ModuleOp moduleOp) {
  KokkosCppEmitter::Scope scope(emitter);

  for (Operation &op : moduleOp) {
    if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/false)))
      return failure();
  }
  return success();
}

static bool isMaskType(Type t);
static std::string getScalarTypeName(Type t);
// Kokkos SIMD load/store flag: elements need only be aligned as scalars
static const char *kSimdFlag = "Kokkos::Experimental::simd_flag_default";

// Alignment in bytes that the Python wrapper should ensure for arrays of the given vector type.
// Kokkos SIMD types may be aligned to their full size (e.g. 32 bytes for AVX2 simd<double>),
// but EKAT packs only need the alignment of their elements.
static int getSimdAlignment(KokkosCppEmitter &emitter, VectorType vType) {
  int elemBytes = std::max<int>(1, vType.getElementTypeBitWidth() / 8);
  if (emitter.getSimdBackend() == kokkos::SimdBackend::EKAT)
    return elemBytes;
  int bytes = elemBytes * vType.getNumElements();
  int align = 1;
  while (align < bytes && align < 64)
    align *= 2;
  return align;
}

static LogicalResult printFunctionDeviceLevel(KokkosCppEmitter &emitter, func::FuncOp func) {
  // Need to replace function names in 2 cases:
  //  1. func is a forward declaration for a sparse support function
  //  2. func's name is "main"
  bool isSupportFunc = emitter.isSparseSupportFunction(func.getName());
  auto loc = func.getLoc();
  std::string funcName;
  if(isSupportFunc) {
    funcName = emitter.getSparseSupportFunctionName(func.getName());
  }
  else if (func.getName().str() == "main") {
    // TorchFX exporter names the entry point "main",
    // but this name can't be used in C++
    funcName = "lapis_main";
  }
  else {
    funcName = func.getName().str();
  }
  // Does the function provide its results via pointer arguments, preceding the input arguments?
  bool pointerResults = isSupportFunc && emitter.sparseSupportFunctionPointerResults(func.getName());
  // We need to declare variables at top if the function has multiple blocks.
  // This should not happen in practice
  if (func.getBlocks().size() > 1) {
    return func.emitOpError(
        "with multiple blocks needs variables declared at top");
  }
  // Handle function declarations (no body). Don't need to give parameters names either.
  if(func.isDeclaration()) {
    //Prevent support lib function names from being mangled
    if(isSupportFunc) {
      emitter << "#ifndef LAPIS_CPP_DRIVER\n";
      emitter << "extern \"C\" ";
    }
    if(pointerResults) {
      emitter << "void ";
    }
    else {
      if(isSupportFunc) {
        if (failed(emitter.emitTypes(loc, func.getFunctionType().getResults(), isSupportFunc)))
          return failure();
      }
      else {
        if (failed(emitter.emitFuncResultTypes(loc, func.getFunctionType().getResults())))
          return failure();
      }
      emitter << ' ';
    }
    emitter << funcName << '(';
    if (pointerResults) {
      if (failed(interleaveCommaWithError(func.getFunctionType().getResults(), emitter.ostream(),
        [&](Type resultType) -> LogicalResult {
          if (failed(emitter.emitType(loc, resultType, isSupportFunc)))
            return failure();
          // Memrefs are returned by pointer
          if (isSupportFunc && isa<MemRefType>(resultType))
            emitter << "*";
          return success();
        }))) {
        return failure();
      }
      //If there will be any arg types, add an extra comma
      if (!(func.getFunctionType().getResults().empty() ||
            func.getArgumentTypes().empty())) {
        emitter << ", ";
      }
    }
    if (failed(interleaveCommaWithError(func.getArgumentTypes(), emitter.ostream(),
      [&](Type argType) -> LogicalResult
      {
        if (failed(emitter.emitType(loc, argType, isSupportFunc)))
          return failure();
        // Memrefs are passed by pointer
        if (isSupportFunc && isa<MemRefType>(argType))
          emitter << "*";
        return success();
      }))) {
      return failure();
    }
    emitter << ");\n";
    if(isSupportFunc)
      emitter << "#endif\n";
    return success();
  }
  if(!isSupportFunc) {
    // Function definition with body.
    // Create a declaration in the decl file.
    // First, make sure all result and parameter types are declared (e.g. structs)
    for(Type t : func.getFunctionType().getResults())
      emitter.ensureTypeDeclared(func.getLoc(), t);
    for(auto arg : func.getArguments()) {
      emitter.ensureTypeDeclared(func.getLoc(), arg.getType());
    }
    emitter.selectDeclCppStream();
    if (failed(emitter.emitFuncResultTypes(loc, func.getFunctionType().getResults())))
      return failure();
    emitter << ' ' << funcName;
    emitter << "(";
    //Make a list of the memref parameters (these will all be DualViews)
    SmallVector<BlockArgument> memrefParams;
    if (failed(interleaveCommaWithError(
            func.getArguments(), emitter.ostream() ,
            [&](BlockArgument arg) -> LogicalResult {
              // Emit normal types (e.g. Kokkos::View<..> or LAPIS::DualView for MemRefType)
              if (MemRefType mrt = dyn_cast<MemRefType>(arg.getType())) {
                // Get the space based on how this argument gets used
                kokkos::MemorySpace space = kokkos::getMemSpace(arg, emitter.emittingTeamLevel());
                if (failed(emitter.emitMemrefType(loc, mrt, space)))
                  return failure();
                memrefParams.push_back(arg);
              }
              else {
                if (failed(emitter.emitType(loc, arg.getType())))
                  return failure();
              }
              emitter << " " << emitter.getOrCreateName(arg);
              return success();
            })))
      return failure();
    emitter << ");\n";
  }
  emitter.selectMainCppStream();
  KokkosCppEmitter::Scope scope(emitter);
  if (failed(emitter.emitFuncResultTypes(loc, func.getFunctionType().getResults())))
    return failure();
  emitter << ' ' << funcName;
  emitter << "(";
  //Make a list of the memref parameters (these will all be DualViews)
  SmallVector<BlockArgument> memrefParams;
  if (failed(interleaveCommaWithError(
          func.getArguments(), emitter.ostream(),
          [&](BlockArgument arg) -> LogicalResult {
            // Emit normal types (e.g. Kokkos::View<..> or LAPIS::DualView for MemRefType)
            if (MemRefType mrt = dyn_cast<MemRefType>(arg.getType())) {
              // Get the space based on how this argument gets used
              kokkos::MemorySpace space = kokkos::getMemSpace(arg, emitter.emittingTeamLevel());
              if (failed(emitter.emitMemrefType(loc, mrt, space)))
                return failure();
              memrefParams.push_back(arg);
            }
            else {
              if (failed(emitter.emitType(loc, arg.getType())))
                return failure();
            }
            emitter << " " << emitter.getOrCreateName(arg);
            return success();
          })))
    return failure();
  emitter << ") {\n";
  emitter.indent();

  for(BlockArgument arg : memrefParams) {
    emitter << "auto " << emitter.getOrCreateName(arg) << "_d = " << emitter.getOrCreateName(arg) << ".device_view();\n";
    emitter << "auto " << emitter.getOrCreateName(arg) << "_h = " << emitter.getOrCreateName(arg) << ".host_view();\n";
  }

  Region::BlockListType &blocks = func.getBlocks();
  // Create label names for basic blocks.
  for (Block &block : blocks) {
    emitter.getOrCreateName(block);
  }

  // Declare variables for basic block arguments.
  for (auto it = std::next(blocks.begin()); it != blocks.end(); ++it) {
    Block &block = *it;
    for (BlockArgument &arg : block.getArguments()) {
      if (emitter.hasValueInScope(arg))
        return func.emitOpError(" block argument #")
               << arg.getArgNumber() << " is out of scope";
      if (failed(
              emitter.emitType(block.getParentOp()->getLoc(), arg.getType()))) {
        return failure();
      }
      emitter << " " << emitter.getOrCreateName(arg) << ";\n";
    }
  }

  for (Block &block : blocks) {
    // Only print a label if the block has predecessors.
    if (!block.hasNoPredecessors()) {
      if (failed(emitter.emitLabel(block)))
        return failure();
    }
    for (Operation &op : block.getOperations()) {
      bool trailingSemicolon =
          !isa<scf::IfOp, scf::ForOp, cf::CondBranchOp>(op);

      if (failed(emitter.emitOperation(op, trailingSemicolon)))
        return op.emitError("Failed to emit operation in block body");
    }
  }
  emitter.unindent();
  emitter << "}\n\n";
  if(!emitter.emittingPython())
    return success();
  // Finally, create the corresponding wrapper function that is callable from Python (if one is needed)
  // This version of the function:
  //  - has non-mangled name, so easier to call through ctypes
  //  - returns all results through pointers (preceding the input parameters)
  //  - uses StridedMemRefType<T,N> to represent memrefs, instead of Kokkos::View

  emitter << "extern \"C\" void " << "py_" << funcName << '(';
  // Put the results first: primitives and memrefs are both passed by pointer.
  // Python interface will enforce LayoutRight on all input memrefs.
  FunctionType ftype = func.getFunctionType();
  size_t numResults = ftype.getNumResults();
  size_t numParams = ftype.getNumInputs();
  for(size_t i = 0; i < numResults; i++)
  {
    if(i != 0)
      emitter << ", ";
    auto retType = ftype.getResult(i);
    if(auto memrefType = dyn_cast<MemRefType>(retType))
    {
      emitter << "LAPIS::PythonParameter<";
      if (failed(emitter.emitMemrefType(loc, memrefType, kokkos::MemorySpace::DualView)))
        return func.emitError("Failed to emit result type as DualView");
      emitter << ">** ret" << i;
    }else if(auto vType = dyn_cast<VectorType>(retType)){
      // Vector results are copied to an array of the element type
      std::string elem = getScalarTypeName(vType.getElementType());
      if(isMaskType(vType) || elem.empty() || vType.getRank() != 1)
        return func.emitError("Returning this vector type to Python is not supported");
      emitter << elem << "* ret" << i;
    }else{
      //Assuming it is a scalar primitive
      if(failed(emitter.emitType(loc, retType)))
        return func.emitError("Failed to emit non-memref result type");
      emitter << "* ret" << i;
    }
  }
  // Now emit the parameters - primitives passed by value
  for(size_t i = 0; i < numParams; i++)
  {
    if(i != 0 || numResults)
      emitter << ", ";
    auto paramType = ftype.getInput(i);
    if(auto memrefType = dyn_cast<MemRefType>(paramType))
    {
      emitter << "LAPIS::PythonParameter<";
      if (failed(emitter.emitMemrefType(loc, memrefType, kokkos::MemorySpace::DualView)))
        return func.emitError("Failed to emit param type as DualView");
      emitter << ">* param" << i << "_wrapper";
    }
    else if(auto vType = dyn_cast<VectorType>(paramType))
    {
      // Vector parameters are passed from Python as arrays of the element type
      std::string elem = getScalarTypeName(vType.getElementType());
      if(isMaskType(vType) || elem.empty() || vType.getRank() != 1)
        return func.emitError("Passing this vector type from Python is not supported");
      emitter << "const " << elem << "* param" << i << "_ptr";
    }
    else
    {
      //TODO: Handle structs appropriately
      bool isStruct = isa<LLVM::LLVMStructType>(paramType);
      // Structs are passed by const reference
      if(isStruct) {
        emitter << "const ";
      }
      if(failed(emitter.emitType(loc, paramType)))
        return func.emitError("Failed to emit non-memref param type");
      if(isStruct) {
        emitter << "&";
      }
      emitter << " param" << i;
    }
  }
  emitter << ")\n";
  emitter << "{\n";
  emitter.indent();
  //FOR DEBUGGING THE EMITTED CODE:
  //If uncommented, the following 3 lines make the generated function pause to let user attach a debugger
  //os << "std::cout << \"Starting MLIR function on process \" << getpid() << '\\n';\n";
  //os << "std::cout << \"Optionally attach debugger now, then press <Enter> to continue: \";\n";
  //os << "std::cin.get();\n";
  //Wrap each parameter in a PythonParameter wrapper.  If the parameter is a
  //numpy array, the functions that use the parameters will create an unmanaged
  //Kokkos::view.  If the parameter was already a PythonParameter wrapper, it
  //will be passed through. 
  //
  //Note: stridedMemrefToView with LayoutRight will check the strides at runtime,
  //and the python wrapper will use numpy.require to deep-copy the data to the correct
  //layout if it's not already.
  for(size_t i = 0; i < numParams; i++)
  {
    auto paramType = ftype.getInput(i);
    auto memrefType = dyn_cast<MemRefType>(paramType);
    if(memrefType)
    {
      emitter << "auto param" << i << " = param" << i << "_wrapper->toView();\n";
      emitter << "param" << i << ".syncHostOnDestroy();\n";
    }
    else if(auto vType = dyn_cast<VectorType>(paramType))
    {
      std::string typeName = emitter.getVectorTypeName(vType);
      if(emitter.getSimdBackend() == kokkos::SimdBackend::Kokkos)
        emitter << typeName << " param" << i << "(param" << i << "_ptr, " << kSimdFlag << ");\n";
      else {
        emitter << typeName << " param" << i << ";\n";
        emitter << "for (int lane = 0; lane < " << vType.getNumElements() << "; lane++) param" << i << "[lane] = param" << i << "_ptr[lane];\n";
      }
    }
  }
  // Emit the call
  if(numResults)
    emitter << "auto results = ";
  emitter << funcName << "(";
  for(size_t i = 0; i < numParams; i++)
  {
    if(i != 0)
      emitter << ", ";
    auto paramType = ftype.getInput(i);
    auto memrefType = dyn_cast<MemRefType>(paramType);
    if(memrefType)
    {
      emitter << "param" << i;
    }
    else
    {
      emitter << "param" << i;
    }
  }
  emitter << ");\n";
  //Now, unpack the results (if any) to the return values.
  //If there are multiple results, 'results' will be a std::tuple.
  //Need to deep_copy memref returns back to the NumPy buffers.
  for(size_t i = 0; i < numResults; i++)
  {
    auto retType = ftype.getResult(i);
    auto memrefType = dyn_cast<MemRefType>(retType);
    if(memrefType)
    {
      emitter << "new (*ret" << i << ") LAPIS::PythonParameter(";
      if(numResults == size_t(1))
        emitter << "results";
      else
        emitter << "std::get<" << i << ">(results)";
      emitter << ");\n";
    }
    else if(auto vType = dyn_cast<VectorType>(retType))
    {
      std::string result = numResults == size_t(1) ? std::string("results") : "std::get<" + std::to_string(i) + ">(results)";
      if(emitter.getSimdBackend() == kokkos::SimdBackend::Kokkos)
        emitter << result << ".copy_to(ret" << i << ", " << kSimdFlag << ");\n";
      else
        emitter << "for (int lane = 0; lane < " << vType.getNumElements() << "; lane++) ret" << i << "[lane] = " << result << "[lane];\n";
    }
    else
    {
      emitter << "*ret" << i << " = ";
      if(numResults == size_t(1))
        emitter << "results;\n";
      else
        emitter << "std::get<" << i << ">(results);\n";
    }
  }
  // All kernels and deep copies so far have been asynchronous on default instance.
  // Fence to make sure results are ready for Python to access.
  emitter << "Kokkos::DefaultExecutionSpace().fence();\n";
  emitter.unindent();
  emitter << "}\n";
  // Now that the native function (name: "py_" + funcName)
  // exists, generate the Python function to call it.
  //
  // Get the NumPy type corresponding to MLIR primitive.
  auto getNumpyType = [](Type t) -> std::string
  {
    if(t.isIndex())
      return "numpy.uint64";
    //Note: treating MLIR "signless" integer types as equivalent to unsigned NumPy integers.
    if(t.isSignlessInteger(1) || t.isSignedInteger(1) || t.isUnsignedInteger(1))
      return "numpy.bool";
    if(t.isUnsignedInteger(8))
      return "numpy.uint8";
    if(t.isUnsignedInteger(16))
      return "numpy.uint16";
    if(t.isUnsignedInteger(32))
      return "numpy.uint32";
    if(t.isUnsignedInteger(64))
      return "numpy.uint64";
    if(t.isSignlessInteger(8) || t.isSignedInteger(8))
      return "numpy.int8";
    if(t.isSignlessInteger(16) || t.isSignedInteger(16))
      return "numpy.int16";
    if(t.isSignlessInteger(32) || t.isSignedInteger(32))
      return "numpy.int32";
    if(t.isSignlessInteger(64) || t.isSignedInteger(64))
      return "numpy.int64";
    if(t.isF16())
      return "numpy.float16";
    if(t.isF32())
      return "numpy.float32";
    if(t.isF64())
      return "numpy.float64";
    return "";
  };
  auto getCtypesType = [](Type t) -> std::string
  {
    if(t.isIndex())
      return "ctypes.c_ulong";
    //Note: treating MLIR "signless" integer types as equivalent to unsigned NumPy integers.
    if(t.isSignlessInteger(1) || t.isSignedInteger(1) || t.isUnsignedInteger(1))
      return "ctypes.c_bool";
    if(t.isUnsignedInteger(8))
      return "ctypes.c_ubyte";
    if(t.isUnsignedInteger(16))
      return "ctypes.c_ushort";
    if(t.isUnsignedInteger(32))
      return "ctypes.c_uint";
    if(t.isUnsignedInteger(64))
      return "ctypes.c_ulong";
    if(t.isSignlessInteger(8) || t.isSignedInteger(8))
      return "ctypes.c_byte";
    if(t.isSignlessInteger(16) || t.isSignedInteger(16))
      return "ctypes.c_short";
    if(t.isSignlessInteger(32) || t.isSignedInteger(32))
      return "ctypes.c_int";
    if(t.isSignlessInteger(64) || t.isSignedInteger(64))
      return "ctypes.c_long";
    if(t.isF16())
      // ctypes doesn't have an fp16/half type
      return "ctypes.c_short";
    if(t.isF32())
      return "ctypes.c_float";
    if(t.isF64())
      return "ctypes.c_double";
    return "";
  };

  // Use this to enforce LayoutRight for input memrefs (zero cost if it already is):
  // arr = numpy.require(arr, dtype=TYPE, requirements=['C'])
  // NOTE: numpy.zeros(shape, dtype=...) already defaults to LayoutRight (and probably most other functions)
  // so in practice this shouldn't usually trigger a deep-copy.
  auto& py_os = emitter.py_ostream();
  py_os << "def " << funcName << "(";
  for(size_t i = 0; i < numParams; i++)
  {
    if(i != 0)
      py_os << ", ";
    py_os << "param" << i;
  }
  py_os << "):\n";
  py_os.indent();
  // Enforce types on all dense inputs, including scalars
  //
  // Pointer-typed params are only used for sparse tensors, so there is no equivalent to "require" for them.
  // They need to have the correct data type on input.
  std::function<void(std::string, std::string, int&, Type)> genStructFlatten =
    [&](std::string orig, std::string flat, int& index, Type t)
    {
      if(auto structType = dyn_cast<LLVM::LLVMStructType>(t)) {
        int memIdx = 0;
        for(auto mem : structType.getBody()) {
          std::string memExpr = orig + "[" + std::to_string(memIdx) + "]";
          genStructFlatten(memExpr, flat, index, mem);
          memIdx++;
        }
      }
      else if(auto arrayType = dyn_cast<LLVM::LLVMArrayType>(t)) {
        int n = arrayType.getNumElements();
        py_os << "for i in range(" << n << "):\n";
        py_os.indent();
        py_os << flat << "[" << index << " + i] = " << orig << "[i]\n";
        py_os.unindent();
        index += n;
      }
      else {
        //must be a scalar of the correct type
        py_os << flat << "[" << index++ << "] = " << orig << "\n";
      }
    };
  // Generate an un-flattened nested tuple expression for the given type.
  // This can be constructed directly in the Python return statement.
  std::function<void(std::string, int&, Type)> genStructUnflatten =
    [&](std::string flat, int& index, Type t) -> void
    {
      if(auto structType = dyn_cast<LLVM::LLVMStructType>(t)) {
        py_os << "(";
        int memIdx = 0;
        for(auto mem : structType.getBody()) {
          if(memIdx)
            py_os << ", ";
          genStructUnflatten(flat, index, mem);
          memIdx++;
        }
        py_os << ")";
      }
      else if(auto arrayType = dyn_cast<LLVM::LLVMArrayType>(t)) {
        int n = arrayType.getNumElements();
        py_os << "(";
        for(int i = 0; i < n; i++) {
          if(i)
            py_os << ", ";
          py_os << flat << "[" << index++ << "]";
        }
        py_os << ")";
      }
      else {
        //must be a scalar of the correct type
        py_os << flat << "[" << index++ << "]";
      }
    };
  for(size_t i = 0; i < numParams; i++)
  {
    auto paramType = ftype.getInput(i);
    if(!isa<LLVM::LLVMPointerType>(paramType))
    {
      if(auto memrefType = dyn_cast<MemRefType>(paramType))
      {
        if(auto vType = dyn_cast<VectorType>(memrefType.getElementType())) {
          // Memref of vectors: a numpy array with an extra trailing dimension (the vector width).
          std::string numpyDType = getNumpyType(vType.getElementType());
          if(!numpyDType.size() || isMaskType(vType) || vType.getRank() != 1)
            return func.emitError("Could not determine corresponding numpy type for memref element type");
          py_os << "param" << i << " = wrap_simd_array_parameter(param" << i << ", dtype=" << numpyDType
                << ", width=" << vType.getNumElements() << ", align=" << getSimdAlignment(emitter, vType) << ")\n";
        }
        else {
          std::string numpyDType = getNumpyType(memrefType.getElementType());
          if(!numpyDType.size())
            return func.emitError("Could not determine corresponding numpy type for memref element type");
          py_os << "param" << i << " = wrap_array_parameter(param" << i << ", dtype=" << numpyDType << ")\n";
        }
      }
      else if(auto vType = dyn_cast<VectorType>(paramType)) {
        // Vector: 1-D numpy array (or list, etc.) with one element per lane
        std::string numpyDType = getNumpyType(vType.getElementType());
        py_os << "param" << i << " = wrap_simd_parameter(param" << i << ", dtype=" << numpyDType
              << ", width=" << vType.getNumElements() << ")\n";
      }
      else if(auto structType = dyn_cast<LLVM::LLVMStructType>(paramType)) {
        // Expect this parameter to be a tuple with the correct structure. Flatten it to a numpy array.
        Type elem = kokkos::getStructElementType(structType);
        if(!elem)
          return func.emitError("Cannot yet pass structs with multiple element types to/from Python");
        int size = kokkos::getStructElementCount(structType);
        std::string numpyDType = getNumpyType(elem);
        if(!numpyDType.size())
          return func.emitError("Could not determine corresponding numpy type for result scalar type");
        py_os << "param_flat" << i << " = numpy.zeros(" << size << ", dtype=" << numpyDType << ")\n";
        int flatIdx = 0;
        genStructFlatten("param" + std::to_string(i), "param_flat" + std::to_string(i), flatIdx, structType);
        // Replace original param with flattened version, as we don't need original anymore
        py_os << "param" << i << " = wrap_array_parameter(param_flat" << i << ", dtype=" << numpyDType << ")\n";
      }
      else {
        // Ensure scalars have the correct type.
        std::string ctypesType = getCtypesType(paramType);
        if(!ctypesType.size())
          return func.emitError("Could not determine corresponding ctypes type for scalar");
        py_os << "param" << i << " = " << ctypesType << "(param" << i << ")\n";
      }
    }
  }
  // Construct outputs
  // Note: by default, numpy.zeros uses LayoutRight
  for(size_t i = 0; i < numResults; i++)
  {
    auto retType = ftype.getResult(i);
    if(auto memrefType = dyn_cast<MemRefType>(retType))
    {
      if(isa<VectorType>(memrefType.getElementType()))
        return func.emitError("Returning memrefs of vectors to Python is not supported yet");
      int rank = memrefType.hasRank() ? memrefType.getShape().size() : 1;
      py_os << "ret" << i << " = ParameterWrapper.empty(" << getCtypesType(memrefType.getElementType()) << ")\n";
    }
    else if(isa<LLVM::LLVMPointerType>(retType))
    {
      //For pointer results, declare a void* (initially null) and pass its address (void**)
      py_os << "ret" << i << " = ctypes.pointer(ctypes.pointer(ctypes.c_char(0)))\n";
    }
    else if(auto structType = dyn_cast<LLVM::LLVMStructType>(retType)) {
      Type elem = kokkos::getStructElementType(structType);
      if(!elem)
        return func.emitError("Cannot yet pass structs with multiple element types to/from Python");
      int size = kokkos::getStructElementCount(structType);
      std::string numpyDType = getNumpyType(elem);
      if(!numpyDType.size())
        return func.emitError("Could not determine corresponding numpy type for result scalar type");
      // The native function writes the struct into a flat array of its elements
      py_os << "ret" << i << " = numpy.zeros(" << size << ", dtype=" << numpyDType << ")\n";
    }
    else if(auto vType = dyn_cast<VectorType>(retType)) {
      // Vector result: 1-D numpy array with one element per lane
      py_os << "ret" << i << " = numpy.zeros(" << vType.getNumElements() << ", dtype=" << getNumpyType(vType.getElementType()) << ")\n";
    }
    else
    {
      //For scalars, construct a single-element numpy ndarray so that we can use its CTypes API
      std::string numpyDType = getNumpyType(retType);
      if(!numpyDType.size())
        return func.emitError("Could not determine corresponding numpy type for result scalar type");
      py_os << "ret" << i << " = numpy.zeros(1, dtype=" << numpyDType << ")\n";
    }
  }
  // Generate the native call. It always returns void.
  py_os << "libHandle.py_" << funcName << "(";
  // Outputs go first
  for(size_t i = 0; i < numResults; i++)
  {
    auto retType = ftype.getResult(i);
    if(i != 0)
      py_os << ", ";
    if(isa<LLVM::LLVMPointerType>(retType))
    {
      // Pointer
      py_os << "ctypes.pointer(ret" << i << ")";
    }
    else if(isa<MemRefType>(retType))
    {
      py_os << "ctypes.pointer(ctypes.pointer(ret" << i << "))";
    }
    else if(isa<LLVM::LLVMStructType>(retType))
    {
      py_os << "ret" << i << ".ctypes.data_as(ctypes.c_void_p)";
    }
    else
    {
      // scalar
      py_os << "ret" << i << ".ctypes.data_as(ctypes.c_void_p)";
    }
  }
  for(size_t i = 0; i < numParams; i++)
  {
    auto paramType = ftype.getInput(i);
    if(i != 0 || numResults != size_t(0))
    {
      py_os << ", ";
    }
    if(isa<LLVM::LLVMPointerType>(paramType))
    {
      py_os << "param" << i;
    }
    else if(isa<MemRefType>(paramType))
    {
      //Numpy array (or a scalar from a numpy array)
      py_os << "ctypes.pointer(param" << i << ")";
    }
    else if(isa<LLVM::LLVMStructType>(paramType))
    {
      //Structs are flattened to 1D Numpy arrays
      py_os << "param" << i << ".asnumpy().ctypes.data_as(ctypes.c_void_p)";
    }
    else if(isa<VectorType>(paramType))
    {
      //Vectors are 1D Numpy arrays
      py_os << "param" << i << ".ctypes.data_as(ctypes.c_void_p)";
    }
    else {
      //Scalar
      py_os << "param" << i;
    }
  }
  py_os << ")\n";
  // Memrefs of vectors may have been copied to satisfy alignment requirements; copy results back.
  for(size_t i = 0; i < numParams; i++)
  {
    auto memrefType = dyn_cast<MemRefType>(ftype.getInput(i));
    if(memrefType && isa<VectorType>(memrefType.getElementType()))
      py_os << "finish_simd_array_parameter(param" << i << ")\n";
  }
  // Finally, generate the return statement.
  // Note that we return a scalar if a single result is returned.
  if(numResults)
  {
    py_os << "return (";
    for(size_t i = 0; i < numResults; i++)
    {
      if(i != 0)
        py_os << ", ";
      auto retType = ftype.getResult(i);
      if(isa<LLVM::LLVMPointerType>(retType))
      {
        py_os << "ret" << i;
      }
      else if(isa<MemRefType>(retType))
      {
        py_os << "ret" << i;
      }
      else if(auto structType = dyn_cast<LLVM::LLVMStructType>(retType)) {
        int idx = 0;
        genStructUnflatten("ret" + std::to_string(i), idx, structType);
      }
      else if(isa<VectorType>(retType))
      {
        //Return the whole array of lanes
        py_os << "ret" << i;
      }
      else
      {
        //Return just the single element
        py_os << "ret" << i << "[0]";
      }
    }
    py_os << ")\n\n";
  }
  py_os.unindent();
  return success();
}

// Check if the given function uses global memrefs, and set "created" if yes.
// Then define struct "GlobalViews_${funcName}" which contains the global memrefs
// required by the function. Its default constructor assigns these from the global variables.
static LogicalResult createGlobalMemrefStruct(KokkosCppEmitter &emitter, StringRef funcName, func::FuncOp func, bool& created) {
  // A function may reference only a subset of global memrefs in the module,
  // so only list the ones actually used by this function.
  DenseSet<StringRef> globalsReferenced;
  func->walk([&](memref::GetGlobalOp ggo) {
      globalsReferenced.insert(ggo.getName());
  });
  if(!globalsReferenced.size()) {
    created = false;
    return success();
  }
  created = true;
  // then get the corresponding GlobalOps
  ModuleOp m = func->getParentOfType<ModuleOp>();
  SmallVector<memref::GlobalOp> globals;
  m->walk([&](memref::GlobalOp g) {
      if(globalsReferenced.find(g.getSymName()) != globalsReferenced.end())
        globals.push_back(g);
  });
  emitter.pushStream();
  emitter.selectDeclCppStream();
  emitter << "struct GlobalViews_" << funcName << " {\n";
  emitter.indent();
  // Add constructor which populates all members from the globals
  emitter << "GlobalViews_" << funcName << "() {\n";
  emitter.indent();
  for(memref::GlobalOp g : globals) {
    emitter << "m" << g.getSymName() << " = " << g.getSymName() << ";\n";
  }
  emitter.unindent();
  emitter << "}\n";
  // Declare members
  for(memref::GlobalOp g : globals) {
    if(failed(emitter.emitMemrefType(g.getLoc(), g.getType(), kokkos::MemorySpace::Device)))
      return failure();
    emitter << " m" << g.getSymName() << ";\n";
  }
  emitter.unindent();
  emitter << "};\n";
  emitter.popStream();
  return success();
}

static LogicalResult createScratchHelpers(KokkosCppEmitter &emitter, StringRef funcName, func::FuncOp func) {
  int totalScratchUsed = 0;
  // Make a list of all the scratch allocations in the function
  SmallVector<kokkos::AllocScratchOp> allocs;
  func->walk([&](kokkos::AllocScratchOp alloc) {
    allocs.push_back(alloc);
    int addrEnd = alloc.getScratchEnd();
    if(addrEnd > totalScratchUsed)
      totalScratchUsed = addrEnd;
  });
  emitter << "// Return the total amount of scratch that the function uses\n";
  emitter << "// This is the upper bound to what " << funcName << "_L0_scratch_required can return\n";
  emitter << "KOKKOS_INLINE_FUNCTION constexpr int " << funcName << "_total_scratch_required() {\n";
  emitter.indent();
  emitter << "return " << totalScratchUsed << ";\n";
  emitter.unindent();
  emitter << "}\n\n";
  emitter << "// Find L1 address shift: for allocations spilling into level 1 scratch,\n";
  emitter << "// this is subtracted from the allocation address to find its relative address within L1.\n";
  emitter << "KOKKOS_INLINE_FUNCTION constexpr int " << funcName << "_L1_shift(int L0_scratch_max) {\n";
  emitter.indent();
  // Any allocation with end address > L0_scratch_max must spill.
  // Among these, find the one with the _lowest_ starting address.
  emitter << "int tmp = " << totalScratchUsed << ";\n";
  for(auto a : allocs) {
    int addrBegin = a.getScratchBegin();
    int addrEnd = a.getScratchEnd();
    emitter << "if(" << addrEnd << " > L0_scratch_max && " << addrBegin << " < tmp)\n";
    emitter << "  tmp = " << addrBegin << ";\n";
  }
  emitter << "return tmp;\n";
  emitter.unindent();
  emitter << "}\n\n";
  emitter << "// Find the actual level 0 scratch required by the function, assuming this limit.\n";
  emitter << "// The answer will be at most L0_scratch_max but never larger.\n";
  emitter << "KOKKOS_INLINE_FUNCTION constexpr int " << funcName << "_L0_scratch_required(int L0_scratch_max) {\n";
  emitter.indent();
  // level 0 scratch required: max end address among allocs which fit under L0_scratch_max.
  emitter << "int tmp = 0;\n";
  for(auto a : allocs) {
    int addrEnd = a.getScratchEnd();
    emitter << "if(" << addrEnd << " <= L0_scratch_max && " << addrEnd << " > tmp)\n";
    emitter << "  tmp = " << addrEnd << ";\n";
  }
  emitter << "return tmp;\n";
  emitter.unindent();
  emitter << "}\n\n";
  emitter << "// Find the actual level 1 scratch required by the function, assuming this limit for L0 scratch.\n";
  emitter << "// This has no strict upper bound.\n";
  emitter << "KOKKOS_INLINE_FUNCTION constexpr int " << funcName << "_L1_scratch_required(int L0_scratch_max) {\n";
  emitter.indent();
  // level 1 scratch required: simply the high-water mark of all scratch, minus the L1 cutoff.
  // If no allocations have to spill to L1, then this equals 0.
  emitter << "return " << totalScratchUsed << " - " << funcName << "_L1_shift(L0_scratch_max);\n";
  emitter.unindent();
  emitter << "}\n\n";
  return success();
}

static LogicalResult printFunctionTeamLevel(KokkosCppEmitter &emitter, func::FuncOp func) {
  auto loc = func.getLoc();
  std::string funcName;
  if (func.getName().str() == "main") {
    // TorchFX exporter names the entry point "main",
    // but this name can't be used in C++
    funcName = "lapis_main";
  }
  else {
    funcName = func.getName().str();
  }
  // We need to declare variables at top if the function has multiple blocks.
  // This should not happen in practice
  if (func.getBlocks().size() > 1) {
    return func.emitOpError(
        "with multiple blocks needs variables declared at top");
  }
  // Make sure function is a definition, not just a declaration
  if (func.isDeclaration()) {
    return func.emitOpError("must be a full definition (with body) to emit as team-level function");
  }
  // Since team-level functions are templates, they have to go in decl.
  emitter.selectDeclCppStream();
  // Make a list of the memref-typed parameters.
  SmallVector<BlockArgument> memrefParams;
  for(auto arg : func.getArguments()) {
    if (MemRefType mrt = dyn_cast<MemRefType>(arg.getType())) {
      memrefParams.push_back(arg);
    }
  }
  // Declare a structure to pass in all required global memrefs, since the device code can't reference host globals
  bool referencesGlobals = false;
  if(failed(createGlobalMemrefStruct(emitter, funcName, func, referencesGlobals))) {
    return func.emitError(
        "Failed to declare struct with global memrefs referenced by this function");
  }
  if(failed(createScratchHelpers(emitter, funcName, func))) {
    return func.emitError(
        "Failed to generate kokkos scratch helper functions");
  }
  KokkosCppEmitter::Scope scope(emitter);
  emitter << "template<typename ExecSpace, int L0_scratch_max";
  for(size_t i = 0; i < memrefParams.size(); i++) {
    emitter << ", typename ViewArg" << i;
  }
  emitter << ">\n";
  emitter << "KOKKOS_INLINE_FUNCTION ";
  if (failed(emitter.emitFuncResultTypes(loc, func.getFunctionType().getResults())))
    return failure();
  emitter << ' ' << funcName;
  emitter << "(const typename Kokkos::TeamPolicy<ExecSpace>::member_type& team, ";
  if(referencesGlobals) {
    emitter << "const GlobalViews_" << funcName << "& globals, ";
  }
  // Make a list of the memref parameters.
  // Their types will be template parameters since we don't want to enforce a certain layout on them.
  {
    int counter = 0;
    if (failed(interleaveCommaWithError(
            func.getArguments(), emitter.ostream(),
            [&](BlockArgument arg) -> LogicalResult {
              if (MemRefType mrt = dyn_cast<MemRefType>(arg.getType())) {
                emitter << "const ViewArg" << counter++ << "&";
              }
              else {
                if (failed(emitter.emitType(loc, arg.getType())))
                  return failure();
              }
              emitter << " " << emitter.getOrCreateName(arg);
              return success();
            })))
      return failure();
  }
  if(func.getArguments().size())
    emitter << ", ";
  emitter << "char* scratch0, char* scratch1";
  emitter << ") {\n";
  emitter.indent();
  emitter << "constexpr int l1_cutoff = " << funcName << "_L1_shift(L0_scratch_max);\n";

  Region::BlockListType &blocks = func.getBlocks();
  // Create label names for basic blocks.
  for (Block &block : blocks) {
    emitter.getOrCreateName(block);
  }

  // Declare variables for basic block arguments.
  for (auto it = std::next(blocks.begin()); it != blocks.end(); ++it) {
    Block &block = *it;
    for (BlockArgument &arg : block.getArguments()) {
      if (emitter.hasValueInScope(arg))
        return func.emitOpError(" block argument #")
               << arg.getArgNumber() << " is out of scope";
      if (failed(
              emitter.emitType(block.getParentOp()->getLoc(), arg.getType()))) {
        return failure();
      }
      emitter << " " << emitter.getOrCreateName(arg) << ";\n";
    }
  }

  for (Block &block : blocks) {
    // Only print a label if the block has predecessors.
    if (!block.hasNoPredecessors()) {
      if (failed(emitter.emitLabel(block)))
        return failure();
    }
    for (Operation &op : block.getOperations()) {
      // When generating code for an scf.if or cf.cond_br op no semicolon needs
      // to be printed after the closing brace.
      // When generating code for an scf.for op, printing a trailing semicolon
      // is handled within the printOperation function.
      bool trailingSemicolon =
          !isa<scf::IfOp, scf::ForOp, cf::CondBranchOp>(op);

      if (failed(emitter.emitOperation(
              op, /*trailingSemicolon=*/trailingSemicolon)))
        return failure();
    }
  }
  emitter.unindent();
  emitter << "}\n\n";
  return success();
}

KokkosCppEmitter::KokkosCppEmitter(raw_ostream& decl_os_, raw_ostream& os_, bool teamLevel_)
    : decl_os(decl_os_), os(os_), current_os(&os), py_os(nullptr), teamLevel(teamLevel_) {
  valueInScopeCount.push(0);
  labelInScopeCount.push(0);
  registerRuntimeSupportFunctions();
}

KokkosCppEmitter::KokkosCppEmitter(raw_ostream& decl_os_, raw_ostream& os_, raw_ostream& py_os_)
    : decl_os(decl_os_), os(os_), current_os(&os), teamLevel(false) {
  this->py_os = std::make_shared<raw_indented_ostream>(py_os_); 
  valueInScopeCount.push(0);
  labelInScopeCount.push(0);
  registerRuntimeSupportFunctions();
}

void KokkosCppEmitter::registerRuntimeSupportFunctions()
{
  // pointerResult is true for a function if it returns void,
  // but produces a memref result through an output pointer argument.
  //
  // Most sparse support functions are prefixed with _mlir_ciface_ in the library,
  // but a few do not have the prefix.
  auto registerCIface =
    [&](bool pointerResult, std::string name)
    {
      sparseSupportFunctions.insert({name, {pointerResult, std::string("_mlir_ciface_") + name}});
    };
  auto registerNonPrefixed =
    [&](bool pointerResult, std::string name)
    {
      sparseSupportFunctions.insert({name, {pointerResult, name}});
    };
  // SparseTensor functions
  for (std::string funcName :
       {"getPartitions",       "mpi_getPartitions",   "updateSlice",
        "mpi_updateSliceWithActiveMask",
        "mpi_setSlice",        "sparseCoordinates0",  "sparseCoordinates8",
        "sparseCoordinates0",  "sparseCoordinates8",
        "sparseCoordinates16", "sparseCoordinates32", "sparseCoordinates64",
        "sparsePositions0",    "sparsePositions8",    "sparsePositions16",
        "sparsePositions32",   "sparsePositions64",   "sparseValuesBF16",
        "sparseValuesC32",     "sparseValuesC64",     "sparseValuesF16",
        "sparseValuesF32",     "sparseValuesF64",     "sparseValuesI8",
        "sparseValuesI16",     "sparseValuesI32",     "sparseValuesI64"}) {
    registerCIface(true, funcName);
  }
  for (std::string funcName :
      {"newSparseTensor", "lexInsertI8", "lexInsertI16", "lexInsertI32",
      "lexInsertI64", "lexInsertF32", "lexInsertF64",
      "expInsertF32", "expInsertF64", "expInsertI8",
      "expInsertI16", "expInsertI32", "expInsertI64"
      }) {
    registerCIface(false, funcName);
  }
  // SparseTensor functions not prefixed with "_mlir_ciface_"
  for (std::string funcName :
       {"delSparseTensor",     "endInsert",     "endLexInsert",
        "overwrite_csrv_csrv", "sparseDimSize", "sparseLvlSize"}) {
    registerNonPrefixed(false, funcName);
  }
  // PartTensor functions
  for (std::string funcName :
       {"mpi_getActiveMask", "getSlice", "mpi_getSlice",
        "mpi_getSliceForActiveMask", "krs_getRank", "mpi_getRank"}) {
    registerCIface(false, funcName);
  }
  for (std::string funcName :
       {"getPartitions",       "mpi_getPartitions",   "updateSlice", "mpi_setSlice"}) {
    registerCIface(true, funcName);
  }
}

std::string KokkosCppEmitter::getUniqueIdentifier()
{
  return std::string("v") + std::to_string(++valueInScopeCount.top());
}

/// Return the existing or a new name for a Value.
StringRef KokkosCppEmitter::getOrCreateName(Value val) {
  if (!valueMapper.count(val))
    valueMapper.insert(val, formatv("v{0}", ++valueInScopeCount.top()));
  return *valueMapper.begin(val);
}

void KokkosCppEmitter::assignName(StringRef name, Value val) {
  if (!valueMapper.count(val))
    valueMapper.insert(val, std::string(name));
}

/// Return the existing or a new label for a Block.
StringRef KokkosCppEmitter::getOrCreateName(Block &block) {
  if (!blockMapper.count(&block))
    blockMapper.insert(&block, formatv("label{0}", ++labelInScopeCount.top()));
  return *blockMapper.begin(&block);
}

bool KokkosCppEmitter::hasValueInScope(Value val) { return valueMapper.count(val) || isScalarConstant(val); }

bool KokkosCppEmitter::hasBlockLabel(Block &block) {
  return blockMapper.count(&block);
}

template<typename T>
LogicalResult printDenseResource(KokkosCppEmitter& emitter, Location loc, T attr) {
  ShapedType type = attr.getType();
  auto data = attr.tryGetAsArrayRef();
  if(!data)
    return emitError(loc, "Could not get data from DenseResourceElementsAttr.");
  // Dense resources appear to use LayoutLeft, so we have to transpose the data
  emitter << "{";
  char str[64];
  for(int64_t i = 0; i < type.getNumElements(); i++) {
    if(i)
      emitter << ", ";
    auto val = (*data)[i];
    if constexpr (std::is_same_v<decltype(val), float>) {
      snprintf(str, 64, "%.9e", (*data)[i]);
      emitter << str;
    }
    else if constexpr(std::is_same_v<decltype(val), double>) {
      snprintf(str, 64, "%.16e", (*data)[i]);
      emitter << str;
    }
    else
      emitter << (*data)[i];
  }
  emitter << "}";
  return success();
}

LogicalResult KokkosCppEmitter::emitAttribute(Location loc, Attribute attr) {
  auto printInt = [&](const APInt &val, bool isUnsigned) {
    if (val.getBitWidth() == 1) {
      if (val.getBoolValue())
        *this << "true";
      else
        *this << "false";
    } else {
      SmallString<128> strValue;
      val.toString(strValue, 10, !isUnsigned, false);
      *this << strValue;
    }
  };

  auto printFloat = [&](const APFloat &val) {
    if (val.isFinite()) {
      SmallString<128> strValue;
      // Use default values of toString except don't truncate zeros.
      val.toString(strValue, 0, 0, false);
      *this << strValue;
      switch (llvm::APFloatBase::SemanticsToEnum(val.getSemantics())) {
      case llvm::APFloatBase::S_IEEEsingle:
        *this << "f";
        break;
      case llvm::APFloatBase::S_IEEEdouble:
        //no suffix for double literal
        break;
      default:
        puts("WARNING: literal printing only supports float and double now!");
        break;
      };
    } else if (val.isNaN()) {
      *this << "NAN";
    } else if (val.isInfinity()) {
      if (val.isNegative())
        *this << "-";
      *this << "INFINITY";
    }
  };

  // Print floating point attributes.
  if (auto fAttr = dyn_cast<FloatAttr>(attr)) {
    printFloat(fAttr.getValue());
    return success();
  }
  if (auto dense = dyn_cast<DenseFPElementsAttr>(attr)) {
    *this << '{';
    interleaveComma(dense, ostream(), [&](const APFloat &val) { printFloat(val); });
    *this << '}';
    return success();
  }
  // Print integer attributes.
  if (auto iAttr = dyn_cast<IntegerAttr>(attr)) {
    if (auto iType = dyn_cast<IntegerType>(iAttr.getType())) {
      printInt(iAttr.getValue(), shouldMapToUnsigned(iType.getSignedness()));
      return success();
    }
    if (auto iType = dyn_cast<IndexType>(iAttr.getType())) {
      printInt(iAttr.getValue(), false);
      return success();
    }
  }
  if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (auto iType = dyn_cast<IntegerType>(cast<TensorType>(dense.getType()).getElementType())) {
      *this << '{';
      interleaveComma(dense, ostream(), [&](const APInt &val) {
        printInt(val, shouldMapToUnsigned(iType.getSignedness()));
      });
      *this << '}';
      return success();
    }
    if (auto iType = dyn_cast<IndexType>(cast<TensorType>(dense.getType()).getElementType())) {
      *this << '{';
      interleaveComma(dense, ostream(),
                      [&](const APInt &val) { printInt(val, false); });
      *this << '}';
      return success();
    }
  }
  // TorchFX-style resource blobs (for constant model parameters etc.)
  #define DENSEATTR_CASE(T) \
    if(auto dense = dyn_cast<T>(attr)) { \
      return printDenseResource(*this, loc, dense); \
    }
  DENSEATTR_CASE(DenseBoolResourceElementsAttr)
  DENSEATTR_CASE(DenseI8ResourceElementsAttr)
  DENSEATTR_CASE(DenseI16ResourceElementsAttr)
  DENSEATTR_CASE(DenseI32ResourceElementsAttr)
  DENSEATTR_CASE(DenseI64ResourceElementsAttr)
  DENSEATTR_CASE(DenseUI8ResourceElementsAttr)
  DENSEATTR_CASE(DenseUI16ResourceElementsAttr)
  DENSEATTR_CASE(DenseUI32ResourceElementsAttr)
  DENSEATTR_CASE(DenseUI64ResourceElementsAttr)
  DENSEATTR_CASE(DenseF32ResourceElementsAttr)
  DENSEATTR_CASE(DenseF64ResourceElementsAttr)
  #undef DENSEATTR_CASE

  // Print symbolic reference attributes.
  if (auto sAttr = dyn_cast<SymbolRefAttr>(attr)) {
    if (sAttr.getNestedReferences().size() > 1)
      return emitError(loc, "attribute has more than 1 nested reference");
    *this << sAttr.getRootReference().getValue();
    return success();
  }

  // Print string attribute (including quotes). Using hex of each character so that special characters don't need escaping.
  if (auto strAttr = dyn_cast<StringAttr>(attr))
  {
    *this << '"';
    auto val = strAttr.strref();
    for(char c : val)
    {
      char buf[4];
      snprintf(buf, 4, "%02x", (unsigned) c);
      *this << "\\x" << buf;
    }
    *this << '"';
    return success();
  }

  // Print type attributes.
  if (auto type = dyn_cast<TypeAttr>(attr))
    return emitType(loc, type.getValue());

  return emitError(loc, "cannot emit attribute of unsupported type");
}

LogicalResult KokkosCppEmitter::emitOperands(Operation &op) {
  auto emitOperandName = [&](Value result) -> LogicalResult {
    if (!hasValueInScope(result))
      return op.emitOpError() << "operand value not in scope";
    if(failed(emitValue(result)))
      return failure();
    return success();
  };
  return interleaveCommaWithError(op.getOperands(), os, emitOperandName);
}

LogicalResult
KokkosCppEmitter::emitOperandsAndAttributes(Operation &op,
                                      ArrayRef<StringRef> exclude) {
  if (failed(emitOperands(op)))
    return failure();
  // Insert comma in between operands and non-filtered attributes if needed.
  if (op.getNumOperands() > 0) {
    for (NamedAttribute attr : op.getAttrs()) {
      if (!llvm::is_contained(exclude, attr.getName().strref())) {
        os << ", ";
        break;
      }
    }
  }
  // Emit attributes.
  auto emitNamedAttribute = [&](NamedAttribute attr) -> LogicalResult {
    if (llvm::is_contained(exclude, attr.getName().strref()))
      return success();
    os << "/* " << attr.getName().getValue() << " */";
    if (failed(emitAttribute(op.getLoc(), attr.getValue())))
      return failure();
    return success();
  };
  return interleaveCommaWithError(op.getAttrs(), os, emitNamedAttribute);
}

LogicalResult
KokkosCppEmitter::emitValue(Value val)
{
  if(isScalarConstant(val))
  {
    arith::ConstantOp op = getScalarConstantOp(val);
    Attribute value = op.getValue();
    if(auto vType = dyn_cast<VectorType>(val.getType()))
      return emitVectorConstant(op.getLoc(), vType, value);
    return emitAttribute(op.getLoc(), value);
  }
  else
  {
    //If calling this, the value should have already been declared
    if (!valueMapper.count(val))
      return failure();
    *this << *valueMapper.begin(val);
    return success();
  }
}

LogicalResult KokkosCppEmitter::emitVariableDeclaration(
    Location loc, Value result, bool trailingSemicolon) {
  auto op = result.getDefiningOp();
  auto type = result.getType();
  if (hasValueInScope(result)) {
    if(op) {
      return op->emitError(
          "result variable for the operation already declared");
    }
    else {
      return failure();
    }
  }
  if (auto mrType = dyn_cast<MemRefType>(type)) {
    auto space = kokkos::getMemSpace(result, emittingTeamLevel());
    if(failed(emitMemrefType(loc, mrType, space)))
      return failure();
  }
  else if (auto umrType = dyn_cast<UnrankedMemRefType>(type)) {
    auto space = kokkos::getMemSpace(result, emittingTeamLevel());
    if (failed(emitMemrefType(loc, umrType, space)))
      return failure();
  }
  else {
    if (failed(emitType(loc, result.getType())))
      return failure();
  }
  *this << " " << getOrCreateName(result);
  if (trailingSemicolon)
    *this << ";\n";
  return success();
}

LogicalResult KokkosCppEmitter::emitAssignPrefix(Operation &op) {
  switch (op.getNumResults()) {
  case 0:
    break;
  case 1: {
    OpResult result = op.getResult(0);
    if (failed(emitVariableDeclaration(op.getLoc(), result, /*trailingSemicolon=*/false)))
      return failure();
    *this << " = ";
    break;
  }
  default:
    for (OpResult result : op.getResults()) {
      if (failed(emitVariableDeclaration(op.getLoc(), result, /*trailingSemicolon=*/true)))
        return failure();
    }
    *this << "std::tie(";
    interleaveComma(op.getResults(), this->ostream(),
                    [&](Value result) { *this << getOrCreateName(result); });
    *this << ") = ";
  }
  return success();
}

LogicalResult KokkosCppEmitter::emitLabel(Block &block) {
  if (!hasBlockLabel(block))
    return block.getParentOp()->emitError("label for block not found");
  // FIXME: Add feature in `raw_indented_ostream` to ignore indent for block
  // label instead of using `getOStream`.
  *this << getOrCreateName(block) << ":\n";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::NegFOp op) {
  if (failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = -" << emitter.getOrCreateName(op.getOperand());
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::CmpFOp op) {
  //Note: see ArithmeticOpsEnums.h.inc for values of arith::CmpFPredicate
  //2 types of float comparisons in MLIR: ordered and unordered. Ordered is like C.
  //Unordered is true if the ordered version would be true, OR if neither a<=b nor a>=b is true.
  //The second case applies for example when a and/or b is NaN.
  emitter << "bool " << emitter.getOrCreateName(op.getResult()) << " = ";
  //Handle two easy cases first - always true or always false.
  if(op.getPredicate() == arith::CmpFPredicate::AlwaysFalse)
  {
    emitter << "false";
    return success();
  }
  if(op.getPredicate() == arith::CmpFPredicate::AlwaysTrue)
  {
    emitter << "true";
    return success();
  }
  if(op.getPredicate() == arith::CmpFPredicate::ORD)
  {
    emitter << "!(Kokkos::isnan(";
    if(failed(emitter.emitValue(op.getLhs())))
      return failure();
    emitter << ") || Kokkos::isnan(";
    if(failed(emitter.emitValue(op.getRhs())))
      return failure();
    emitter << "))";
    return success();
  }
  if(op.getPredicate() == arith::CmpFPredicate::UNO)
  {
    emitter << "(Kokkos::isnan(";
    if(failed(emitter.emitValue(op.getLhs())))
      return failure();
    emitter << ") || Kokkos::isnan(";
    if(failed(emitter.emitValue(op.getRhs())))
      return failure();
    emitter << "))";
    return success();
  }
  //CmpFOp predicate is an enum, 0..15 inclusive. 1..6 are ordered comparisons (== > >= < <= !=), and 8..13 are corresponding unordered comparisons.
  int rawPred = (int) op.getPredicate();
  bool isUnordered = rawPred >= 8 && rawPred < 15;
  //Now, can convert unordered predicates to equivalent ordered.
  if(isUnordered)
    rawPred -= 7;
  if(isUnordered)
  {
    emitter << "(Kokkos::isnan(";
    if(failed(emitter.emitValue(op.getLhs())))
      return failure();
    emitter << ") || Kokkos::isnan(";
    if(failed(emitter.emitValue(op.getRhs())))
      return failure();
    emitter << ")) || ";
  }
  emitter << "(";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ' ';
  switch(rawPred)
  {
    case 1:
      emitter << "=="; break;
    case 2:
      emitter << ">"; break;
    case 3:
      emitter << ">="; break;
    case 4:
      emitter << "<"; break;
    case 5:
      emitter << "<="; break;
    case 6:
      emitter << "!="; break;
    default:
      return op.emitError("CmpFOp: should never get here");
  }
  emitter << ' ';
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::CmpIOp op) {
  //Note: see ArithmeticOpsEnums.h.inc for values of arith::CmpIPredicate
  int rawPred = (int) op.getPredicate();
  bool needsCast = rawPred > 1;
  bool castToUnsigned = rawPred >= 6;
  emitter << "bool " << emitter.getOrCreateName(op.getResult()) << " = ";
  //Emit a value, but cast to signed/unsigned depending on needsCast and castToUnsigned.
  auto emitValueWithSignednessCast = [&](Value v)
  {
    if(needsCast)
    {
      if(castToUnsigned)
      {
        emitter << "static_cast<std::make_unsigned_t<";
        if(failed(emitter.emitType(op.getLoc(), v.getType())))
          return failure();
        emitter << ">>(";
      }
      else
      {
        emitter << "static_cast<std::make_signed_t<";
        if(failed(emitter.emitType(op.getLoc(), v.getType())))
          return failure();
        emitter << ">>(";
      }
    }
    if(failed(emitter.emitValue(v)))
      return failure();
    if(needsCast)
      emitter << ')';
    return success();
  };
  if(failed(emitValueWithSignednessCast(op.getLhs())))
    return failure();
  emitter << ' ';
  switch(op.getPredicate())
  {
    case arith::CmpIPredicate::eq:
      emitter << "=="; break;
    case arith::CmpIPredicate::ne:
      emitter << "!="; break;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      emitter << "<"; break;
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      emitter << "<="; break;
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::ugt:
      emitter << ">"; break;
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::uge:
      emitter << ">="; break;
  }
  emitter << ' ';
  if(failed(emitValueWithSignednessCast(op.getRhs())))
    return failure();
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    arith::SelectOp op) {
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  if(failed(emitter.emitValue(op.getCondition())))
    return failure();
  emitter << "? ";
  if(failed(emitter.emitValue(op.getTrueValue())))
    return failure();
  emitter << " : ";
  if(failed(emitter.emitValue(op.getFalseValue())))
    return failure();
  return success();
}

template<typename T>
static LogicalResult printFloatMinMax(KokkosCppEmitter &emitter, T op, const char* selectOperator) {
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  emitter << '(';
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ' ' << selectOperator << ' ';
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  emitter << ')';
  emitter << " ? ";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << " : ";
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  return success();
}

template<typename T>
static LogicalResult printIntMinMax(KokkosCppEmitter &emitter, T op, const char* selectOperator, bool castToUnsigned) {
  auto emitValueWithSignednessCast = [&](Value v)
  {
    if(castToUnsigned)
    {
      emitter << "static_cast<std::make_unsigned_t<";
      if(failed(emitter.emitType(op.getLoc(), v.getType())))
        return failure();
      emitter << ">>(";
    }
    else
    {
      emitter << "static_cast<std::make_signed_t<";
      if(failed(emitter.emitType(op.getLoc(), v.getType())))
        return failure();
      emitter << ">>(";
    }
    if(failed(emitter.emitValue(v)))
      return failure();
    emitter << ')';
    return success();
  };
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  emitter << '(';
  if(failed(emitValueWithSignednessCast(op.getLhs())))
    return failure();
  emitter << ' ' << selectOperator << ' ';
  if(failed(emitValueWithSignednessCast(op.getRhs())))
    return failure();
  emitter << ')';
  emitter << " ? ";
  if(failed(emitValueWithSignednessCast(op.getLhs())))
    return failure();
  emitter << " : ";
  if(failed(emitValueWithSignednessCast(op.getRhs())))
    return failure();
  return success();
}

template<typename T>
struct ArithBinaryInfixOperator
{
  static std::string get() {return std::string("/* ERROR: binary infix operator for ") + T::getOperationName() + " is not registered */";}
};

template<>
struct ArithBinaryInfixOperator<arith::AddFOp>
{
  static std::string get() {return "+";}
};

template<>
struct ArithBinaryInfixOperator<arith::AddIOp>
{
  static std::string get() {return "+";}
};

template<>
struct ArithBinaryInfixOperator<arith::SubFOp>
{
  static std::string get() {return "-";}
};

template<>
struct ArithBinaryInfixOperator<arith::SubIOp>
{
  static std::string get() {return "-";}
};

template<>
struct ArithBinaryInfixOperator<arith::MulFOp>
{
  static std::string get() {return "*";}
};

template<>
struct ArithBinaryInfixOperator<arith::MulIOp>
{
  static std::string get() {return "*";}
};

template<>
struct ArithBinaryInfixOperator<arith::DivFOp>
{
  static std::string get() {return "/";}
};

template<>
struct ArithBinaryInfixOperator<arith::DivSIOp>
{
  static std::string get() {return "/";}
};

template<>
struct ArithBinaryInfixOperator<arith::DivUIOp>
{
  static std::string get() {return "/";}
};

template<>
struct ArithBinaryInfixOperator<arith::RemSIOp>
{
  static std::string get() {return "%";}
};

template<>
struct ArithBinaryInfixOperator<arith::RemUIOp>
{
  static std::string get() {return "%";}
};

template<>
struct ArithBinaryInfixOperator<arith::AndIOp>
{
  static std::string get() {return "&";}
};

template<>
struct ArithBinaryInfixOperator<arith::OrIOp>
{
  static std::string get() {return "|";}
};

template<>
struct ArithBinaryInfixOperator<arith::XOrIOp>
{
  static std::string get() {return "^";}
};

template<typename T>
static LogicalResult printBinaryInfixOperation(KokkosCppEmitter &emitter, T op) {
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  if(failed(emitter.emitValue(op.getLhs())))
    return failure();
  emitter << ' ' << ArithBinaryInfixOperator<T>::get() << ' ';
  if(failed(emitter.emitValue(op.getRhs())))
    return failure();
  return success();
}

template<typename T>
static LogicalResult printScalarCastOp(KokkosCppEmitter &emitter, T op) {
  if(failed(emitter.emitType(op.getLoc(), op.getOut().getType())))
    return failure();
  emitter << " " << emitter.getOrCreateName(op.getOut()) << " = ";
  emitter << "(";
  if(failed(emitter.emitType(op.getLoc(), op.getOut().getType())))
    return failure();
  emitter << ") ";
  if(failed(emitter.emitValue(op.getIn())))
    return failure();
  return success();
}

template<typename T>
struct MathFunction
{
  static std::string get() {return std::string("/* ERROR: math function for operator ") + T::getOperationName() + " is not registered */";}
};

template<>
struct MathFunction<math::SqrtOp>
{
  static std::string get() {return "Kokkos::sqrt";}
};

template<>
struct MathFunction<math::AbsIOp>
{
  static std::string get() {return "Kokkos::abs";}
};

template<>
struct MathFunction<math::AbsFOp>
{
  static std::string get() {return "Kokkos::abs";}
};

template<>
struct MathFunction<math::ExpOp>
{
  static std::string get() {return "Kokkos::exp";}
};

template<>
struct MathFunction<math::Exp2Op>
{
  static std::string get() {return "Kokkos::exp2";}
};

template<>
struct MathFunction<math::SinOp>
{
  static std::string get() {return "Kokkos::sin";}
};

template<>
struct MathFunction<math::CosOp>
{
  static std::string get() {return "Kokkos::cos";}
};

template<>
struct MathFunction<math::AtanOp>
{
  static std::string get() {return "Kokkos::atan";}
};

template<>
struct MathFunction<math::TanhOp>
{
  static std::string get() {return "Kokkos::tanh";}
};

template<>
struct MathFunction<math::ErfOp>
{
  static std::string get() {return "Kokkos::erf";}
};

template<>
struct MathFunction<math::LogOp>
{
  static std::string get() {return "Kokkos::log";}
};

template<>
struct MathFunction<math::Log2Op>
{
  static std::string get() {return "Kokkos::log2";}
};

template<typename T>
static LogicalResult printMathOperation(KokkosCppEmitter &emitter, T op) {
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  emitter << MathFunction<T>::get() << "(";
  if(failed(emitter.emitValue(op.getOperand())))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, math::RsqrtOp op) {
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult()) << " = ";
  if(failed(emitter.emitType(op.getLoc(), op.getResult().getType())))
    return failure();
  emitter << "(1.0f) / Kokkos::sqrt(";
  if(failed(emitter.emitValue(op.getOperand())))
    return failure();
  emitter << ")";
  return success();
}

// LLVM aggregates (structs and arrays) are emitted as C++ structs (Struct<N>)
// and std::arrays respectively.
static bool isLLVMAggregate(Type t) {
  return isa<LLVM::LLVMStructType, LLVM::LLVMArrayType>(t);
}

// Emit the member access path (".m<i>" for a struct member, "[i]" for an
// array element) selecting `position` within an aggregate of type `container`.
static LogicalResult emitAggregatePosition(KokkosCppEmitter &emitter,
                                           Operation *op, Type container,
                                           ArrayRef<int64_t> position) {
  for (int64_t pos : position) {
    if (auto structType = dyn_cast<LLVM::LLVMStructType>(container)) {
      emitter << ".m" << pos;
      container = structType.getBody()[pos];
    }
    else if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(container)) {
      emitter << "[" << pos << "]";
      container = arrayType.getElementType();
    }
    else {
      return op->emitError("position indexes into a type that is neither LLVMStructType nor LLVMArrayType");
    }
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    LLVM::ZeroOp op) {
  Type type = op.getResult().getType();
  if(failed(emitter.emitAssignPrefix(*op)))
    return failure();
  if(isLLVMAggregate(type)) {
    // Value-initialization zeroes all members
    if(failed(emitter.emitType(op.getLoc(), type)))
      return failure();
    emitter << "{}";
  }
  else
    emitter << "0";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    LLVM::ExtractValueOp op) {
  if(failed(emitter.emitAssignPrefix(*op)))
    return failure();
  if(failed(emitter.emitValue(op.getContainer())))
    return failure();
  return emitAggregatePosition(emitter, op, op.getContainer().getType(), op.getPosition());
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    LLVM::InsertValueOp op) {
  // The result is a new value: copy the container, then overwrite the member.
  // The container may still be used after this op, so it must not be modified.
  if(failed(emitter.emitAssignPrefix(*op)))
    return failure();
  if(failed(emitter.emitValue(op.getContainer())))
    return failure();
  emitter << ";\n" << emitter.getOrCreateName(op.getResult());
  if(failed(emitAggregatePosition(emitter, op, op.getContainer().getType(), op.getPosition())))
    return failure();
  emitter << " = ";
  return emitter.emitValue(op.getValue());
}

template <typename T>
static LogicalResult printUndefOrPoison(KokkosCppEmitter &emitter, T op) {
  // Declare (but do not initialize) a value of the given type.
  Type type = op.getResult().getType();
  if(failed(emitter.emitType(op.getLoc(), type)))
    return failure();
  emitter << ' ' << emitter.getOrCreateName(op.getResult());
  // Aggregates are typically filled member-by-member with insertvalue, which
  // copies the container. Value-initialize them so that this copy does not
  // read uninitialized memory.
  if(isLLVMAggregate(type))
    emitter << "{}";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    LLVM::UndefOp op) {
  return printUndefOrPoison(emitter, op);
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    LLVM::PoisonOp op) {
  return printUndefOrPoison(emitter, op);
}

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    vector::PrintOp op) {
  // It's possible that op doesn't print anything
  if(!op.getSource()
      && op.getPunctuation() == vector::PrintPunctuation::NoPunctuation
      && !op.getStringLiteral()) {
    return success();
  }
  emitter << "std::cout ";
  // Print the operand (if there is one)
  if(Value val = op.getSource()) {
    emitter << "<< ";
    if(failed(emitter.emitValue(val)))
      return failure();
  }
  // Then the string literal (if there is one)
  if(auto stringLiteral = op.getStringLiteral()) {
    emitter << "<< \"";
    auto& os = emitter.ostream();
    os.write_escaped(stringLiteral.value().getValue(), true);
    emitter << "\"";
  }
  // and finally punctuation
  emitter << "<< \"";
  switch(op.getPunctuation()) {
    case vector::PrintPunctuation::NoPunctuation:
      break;
    case vector::PrintPunctuation::NewLine:
      // It appears that the upstream vector->LLVM lowering
      // skips newlines for PrintOps with a string literal,
      // so match that behavior here for consistent output
      if(!op.getStringLiteral())
        emitter << "\\n";
      break;
    case vector::PrintPunctuation::Comma:
      emitter << ",";
      break;
    case vector::PrintPunctuation::Open:
      emitter << "[";
      break;
    case vector::PrintPunctuation::Close:
      emitter << "]";
      break;
  }
  emitter << '"';
  return success();
}

//===----------------------------------------------------------------------===//
// SIMD support: MLIR vector types and the vector dialect
//
// 1-D vectors are emitted directly as the types of the selected SIMD library:
//  - Kokkos SIMD (the default):
//      vector<N x T>  -> Kokkos::Experimental::simd<T, N>
//      vector<N x i1> -> Kokkos::Experimental::simd_mask<T, N>
//    (basic_simd/basic_simd_mask<T, simd_abi::scalar> if N == 1). Kokkos masks
//    are typed by the element type of the values they are used with; T is the
//    module's only element type for width N if there is one (see analyzeVectorTypes),
//    and masks are converted where they're used with other types.
//  - EKAT:
//      vector<N x T>  -> ekat::Pack<T, N>
//      vector<N x i1> -> ekat::Mask<N>
// Operations are emitted as the library's own operators and functions wherever it
// provides them. Operations that the library doesn't provide are computed lane by
// lane: for Kokkos SIMD using the generator constructor
//   V v = V([&](std::size_t lane) { return <lane expression>; });
// and for EKAT using a loop over the lanes
//   V v;
//   for (int lane = 0; lane < N; lane++) v[lane] = <lane expression>;
//===----------------------------------------------------------------------===//

std::optional<kokkos::SimdBackend> kokkos::parseSimdBackend(llvm::StringRef name) {
  std::string lower = name.lower();
  if (lower == "kokkos" || lower == "kokkos::simd" || lower == "kokkos_simd")
    return kokkos::SimdBackend::Kokkos;
  if (lower == "ekat" || lower == "ekat::pack" || lower == "ekat_pack")
    return kokkos::SimdBackend::EKAT;
  return std::nullopt;
}

// C++ name of a scalar type (as emitted by emitType), or empty if not a supported scalar.
static std::string getScalarTypeName(Type t) {
  if (auto iType = dyn_cast<IntegerType>(t)) {
    switch (iType.getWidth()) {
    case 1:
      return "bool";
    case 8:
    case 16:
    case 32:
    case 64:
      return std::string(shouldMapToUnsigned(iType.getSignedness()) ? "uint" : "int") +
             std::to_string(iType.getWidth()) + "_t";
    default:
      return "";
    }
  }
  if (auto fType = dyn_cast<FloatType>(t)) {
    if (fType.getWidth() == 32)
      return "float";
    if (fType.getWidth() == 64)
      return "double";
    return "";
  }
  if (isa<IndexType>(t))
    return "size_t";
  return "";
}

// C++ name of the unsigned version of integer type t (bool for i1).
static std::string getUnsignedTypeName(Type t) {
  if (auto iType = dyn_cast<IntegerType>(t)) {
    if (iType.getWidth() == 1)
      return "bool";
    return "uint" + std::to_string(iType.getWidth()) + "_t";
  }
  if (isa<IndexType>(t))
    return "size_t";
  return getScalarTypeName(t);
}

static bool isMaskType(Type t) {
  auto vType = dyn_cast<VectorType>(t);
  return vType && vType.getElementType().isInteger(1);
}

bool KokkosCppEmitter::analyzeVectorTypes(Operation *root) {
  usedVectorTypes.clear();
  // Element types (other than i1) seen for each vector width
  llvm::DenseMap<int64_t, llvm::SmallSetVector<Type, 2>> elemTypes;
  auto visitType = [&](Type t, auto &self) -> void {
    if (auto vType = dyn_cast<VectorType>(t)) {
      usedVectorTypes.insert(vType);
      if (!vType.getElementType().isInteger(1))
        elemTypes[vType.getNumElements()].insert(vType.getElementType());
    } else if (auto mrType = dyn_cast<MemRefType>(t)) {
      self(mrType.getElementType(), self);
    } else if (auto fType = dyn_cast<FunctionType>(t)) {
      for (Type sub : fType.getInputs())
        self(sub, self);
      for (Type sub : fType.getResults())
        self(sub, self);
    }
  };
  root->walk([&](Operation *op) {
    for (Type t : op->getResultTypes())
      visitType(t, visitType);
    for (Type t : op->getOperandTypes())
      visitType(t, visitType);
    for (Region &r : op->getRegions())
      for (Block &b : r)
        for (BlockArgument arg : b.getArguments())
          visitType(arg.getType(), visitType);
    if (auto global = dyn_cast<memref::GlobalOp>(op))
      visitType(global.getType(), visitType);
    if (auto func = dyn_cast<func::FuncOp>(op))
      visitType(func.getFunctionType(), visitType);
  });
  maskElemTypes.clear();
  for (auto &entry : elemTypes) {
    if (entry.second.size() == 1)
      maskElemTypes[entry.first] = entry.second.front();
  }
  return !usedVectorTypes.empty();
}

void KokkosCppEmitter::emitSimdBoilerplate() {
  if (simdBackend == kokkos::SimdBackend::EKAT) {
    *this << "#include <ekat_pack.hpp>\n";
    *this << "#include <ekat_pack_math.hpp>\n";
    return;
  }
  *this << "#include <Kokkos_SIMD.hpp>\n";
  // Kokkos::Experimental::simd<T, N> only has N lanes if the enabled SIMD architecture
  // supports that. Check this for each type used, for a clear error message.
  llvm::StringSet<> checked;
  for (Type t : usedVectorTypes) {
    auto vType = cast<VectorType>(t);
    int64_t n = vType.getNumElements();
    if (vType.getRank() != 1 || vType.isScalable() || n == 1)
      continue;
    std::string elem =
        isMaskType(vType) ? getMaskElemName(n) : getScalarTypeName(vType.getElementType());
    if (elem.empty())
      continue;
    std::string simdType = getSimdTypeName(elem, n, false);
    if (!checked.insert(simdType).second)
      continue;
    *this << "static_assert(" << simdType << "::size() == " << n
          << ", \"The enabled Kokkos SIMD architecture does not provide " << n << " lanes of "
          << elem << ". Enable one that does (e.g. Kokkos_ARCH_HSW for AVX2), or use the EKAT SIMD backend.\");\n";
  }
}

std::string KokkosCppEmitter::getMaskElemName(int64_t n) {
  auto it = maskElemTypes.find(n);
  if (it != maskElemTypes.end() && it->second) {
    std::string name = getScalarTypeName(it->second);
    if (!name.empty())
      return name;
  }
  // Pick an element type that has a native ABI with N lanes on common architectures
  return n > 4 ? "float" : "double";
}

std::string KokkosCppEmitter::getSimdTypeName(StringRef elem, int64_t n, bool mask) {
  std::string width = std::to_string(n);
  if (simdBackend == kokkos::SimdBackend::EKAT) {
    if (mask)
      return "ekat::Mask<" + width + ">";
    return "ekat::Pack<" + elem.str() + ", " + width + ">";
  }
  // Kokkos::Experimental::simd<T, 1> doesn't select the single-lane (scalar) ABI on
  // every architecture, so name it explicitly.
  if (n == 1)
    return std::string("Kokkos::Experimental::basic_simd") + (mask ? "_mask" : "") + "<" +
           elem.str() + ", Kokkos::Experimental::simd_abi::scalar>";
  return std::string("Kokkos::Experimental::simd") + (mask ? "_mask" : "") + "<" + elem.str() +
         ", " + width + ">";
}

std::string KokkosCppEmitter::getVectorTypeName(VectorType type) {
  if (type.getRank() != 1 || type.isScalable())
    return "";
  int64_t n = type.getNumElements();
  Type elem = type.getElementType();
  if (elem.isInteger(1))
    return getSimdTypeName(getMaskElemName(n), n, true);
  if (!isa<IntegerType, FloatType>(elem))
    return "";
  std::string elemName = getScalarTypeName(elem);
  if (elemName.empty())
    return "";
  return getSimdTypeName(elemName, n, false);
}

LogicalResult KokkosCppEmitter::emitVectorType(Location loc, VectorType type) {
  std::string name = getVectorTypeName(type);
  if (name.empty())
    return emitError(loc, "cannot emit vector type ")
           << type << " (only 1-D, fixed-length vectors of integers or floats are supported)";
  *this << name;
  return success();
}

// Is this the value of an arith.constant with a non-splat vector value?
// These are declared as variables (see printVectorConstantDecl), while splat
// constants are emitted inline (V(x)) where they're used.
static bool isNonSplatVectorConstant(arith::ConstantOp op) {
  if (!isa<VectorType>(op.getType()))
    return false;
  auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
  return dense && !dense.isSplat();
}

LogicalResult KokkosCppEmitter::emitVectorConstant(Location loc, VectorType type, Attribute value) {
  auto dense = dyn_cast<DenseElementsAttr>(value);
  if (!dense || !dense.isSplat())
    return emitError(loc, "expected a splat vector constant");
  if (failed(emitVectorType(loc, type)))
    return failure();
  *this << "(";
  if (failed(emitAttribute(loc, dense.getSplatValue<Attribute>())))
    return failure();
  *this << ")";
  return success();
}

LogicalResult KokkosCppEmitter::emitMemrefAccessName(Operation *op, Value memref) {
  if (failed(emitValue(memref)))
    return op->emitError("memref operand not in scope");
  if (kokkos::getMemSpace(memref, emittingTeamLevel()) == kokkos::MemorySpace::DualView) {
    // Which view to access depends if we are in host or device context
    if (kokkos::getOpExecutionSpace(op) == kokkos::ExecutionSpace::Device)
      *this << "_d";
    else
      *this << "_h";
  }
  return success();
}

// Is any operand or result of op a vector?
static bool hasVectorOperandOrResult(Operation &op) {
  for (Type t : op.getOperandTypes())
    if (isa<VectorType>(t))
      return true;
  for (Type t : op.getResultTypes())
    if (isa<VectorType>(t))
      return true;
  return false;
}

static bool isEkat(KokkosCppEmitter &emitter) {
  return emitter.getSimdBackend() == kokkos::SimdBackend::EKAT;
}

static LogicalResult emitValueList(KokkosCppEmitter &emitter, ValueRange values) {
  return interleaveCommaWithError(values, emitter.ostream(),
                                  [&](Value v) { return emitter.emitValue(v); });
}

// If v is a constant vector where every element is the same, return that element.
static Attribute getSplatConstant(Value v) {
  DenseElementsAttr attr;
  if (!isa<VectorType>(v.getType()) || !matchPattern(v, m_Constant(&attr)) || !attr.isSplat())
    return {};
  return attr.getSplatValue<Attribute>();
}

// If v is a constant where every element is true (i1 vector) return true.
static bool isAllTrueConstant(Value v) {
  Attribute splat = getSplatConstant(v);
  auto intAttr = dyn_cast_or_null<IntegerAttr>(splat);
  return intAttr && intAttr.getType().isInteger(1) && intAttr.getValue().getBoolValue();
}

// Emit lane `lane` of v. If lane is empty, emit the whole value instead.
// A scalar v is used as-is for each lane, and a splat constant is emitted as its element.
static LogicalResult emitLane(KokkosCppEmitter &emitter, Value v, StringRef lane) {
  if (lane.empty() || !isa<VectorType>(v.getType()))
    return emitter.emitValue(v);
  if (Attribute splat = getSplatConstant(v))
    return emitter.emitAttribute(v.getLoc(), splat);
  if (failed(emitter.emitValue(v)))
    return failure();
  emitter << "[" << lane << "]";
  return success();
}

// Emit an expression given by a format string, where:
//  $0-$9: lane `lane` of the operand with that index (or whole operand, if lane is empty)
//  $T: the C++ element type of the result ("bool" for masks)
//  $U: the unsigned C++ type corresponding to the element type of operand 0
//  $L: the lane index
static LogicalResult emitFormat(KokkosCppEmitter &emitter, Operation *op, StringRef fmt,
                                StringRef lane) {
  for (size_t i = 0; i < fmt.size(); i++) {
    char c = fmt[i];
    if (c == '$' && i + 1 < fmt.size()) {
      char d = fmt[++i];
      if (d >= '0' && d <= '9') {
        if (failed(emitLane(emitter, op->getOperand(d - '0'), lane)))
          return failure();
      } else if (d == 'T') {
        emitter << getScalarTypeName(getElementTypeOrSelf(op->getResult(0).getType()));
      } else if (d == 'U') {
        emitter << getUnsignedTypeName(getElementTypeOrSelf(op->getOperand(0).getType()));
      } else if (d == 'L') {
        emitter << lane;
      } else {
        emitter << c << d;
      }
      continue;
    }
    emitter << c;
  }
  return success();
}

using LaneExprFn = llvm::function_ref<LogicalResult(StringRef lane)>;

// Declare result (a vector or mask), computing each lane with laneExpr.
// prologue (optional) emits statements before the lane expression; only for Kokkos SIMD.
static LogicalResult printLanewise(KokkosCppEmitter &emitter, Location loc, Value result,
                                   LaneExprFn laneExpr,
                                   llvm::function_ref<LogicalResult()> prologue = nullptr) {
  auto vType = cast<VectorType>(result.getType());
  std::string typeName = emitter.getVectorTypeName(vType);
  if (typeName.empty())
    return emitter.emitVectorType(loc, vType);
  if (!isEkat(emitter)) {
    // Kokkos SIMD: generator constructor
    if (failed(emitter.emitVariableDeclaration(loc, result, false)))
      return failure();
    emitter << " = " << typeName << "([&](std::size_t lane) { ";
    if (prologue && failed(prologue()))
      return failure();
    emitter << "return ";
    if (failed(laneExpr("lane")))
      return failure();
    emitter << "; })";
    return success();
  }
  // EKAT: loop over lanes
  if (failed(emitter.emitVariableDeclaration(loc, result, true)))
    return failure();
  StringRef name = emitter.getOrCreateName(result);
  emitter << "for (int lane = 0; lane < " << vType.getNumElements() << "; lane++) ";
  if (isMaskType(vType)) {
    emitter << name << ".set(lane, ";
    if (failed(laneExpr("lane")))
      return failure();
    emitter << ")";
  } else {
    emitter << name << "[lane] = ";
    if (failed(laneExpr("lane")))
      return failure();
  }
  return success();
}

// Result of op (a vector) computed lane by lane using a format string (see emitFormat).
static LogicalResult printLanewiseFormat(KokkosCppEmitter &emitter, Operation *op,
                                         StringRef fmt) {
  return printLanewise(emitter, op->getLoc(), op->getResult(0),
                       [&](StringRef lane) { return emitFormat(emitter, op, fmt, lane); });
}

// Result of op computed from whole operands using a format string (see emitFormat).
static LogicalResult printWholeFormat(KokkosCppEmitter &emitter, Operation *op, StringRef fmt) {
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  return emitFormat(emitter, op, fmt, "");
}

static LogicalResult printLanewiseOrWhole(KokkosCppEmitter &emitter, Operation &op, bool whole,
                                          StringRef fmt) {
  return whole ? printWholeFormat(emitter, &op, fmt) : printLanewiseFormat(emitter, &op, fmt);
}

// Emit fmt, where "$<c>" is emitted by placeholder(c).
static LogicalResult emitWithPlaceholders(KokkosCppEmitter &emitter, StringRef fmt,
                                          llvm::function_ref<LogicalResult(char)> placeholder) {
  for (size_t i = 0; i < fmt.size(); i++) {
    if (fmt[i] == '$' && i + 1 < fmt.size()) {
      if (failed(placeholder(fmt[++i])))
        return failure();
      continue;
    }
    emitter << fmt[i];
  }
  return success();
}

// Emit "<result decl> = fn(operands...)"
static LogicalResult printCall(KokkosCppEmitter &emitter, Operation *op, StringRef fn) {
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << fn << "(";
  if (failed(emitValueList(emitter, op->getOperands())))
    return failure();
  emitter << ")";
  return success();
}

// Emit a lane-by-lane fold of a vector into the scalar result of op:
//   T r = <init>;
//   for (int lane = 0; lane < N; lane++) r = <combine(r, vec[lane])>;
static LogicalResult printFold(KokkosCppEmitter &emitter, Operation *op, Value vec,
                               llvm::function_ref<LogicalResult()> init, StringRef combineFmt) {
  Value result = op->getResult(0);
  if (failed(emitter.emitVariableDeclaration(op->getLoc(), result, false)))
    return failure();
  emitter << " = ";
  if (failed(init()))
    return failure();
  emitter << ";\n";
  std::string name = emitter.getOrCreateName(result).str();
  emitter << "for (int lane = 0; lane < " << cast<VectorType>(vec.getType()).getNumElements()
          << "; lane++) " << name << " = ";
  // combineFmt: $a is the accumulator, $v is the lane of vec
  return emitWithPlaceholders(emitter, combineFmt, [&](char c) -> LogicalResult {
    if (c == 'a') {
      emitter << name;
      return success();
    }
    return emitLane(emitter, vec, "lane");
  });
}

// Emit mask m, converted if needed to the Kokkos mask type that goes with
// element type elem (Kokkos masks are typed by element type; EKAT masks aren't).
static LogicalResult emitMaskFor(KokkosCppEmitter &emitter, Value m, StringRef elem) {
  int64_t n = cast<VectorType>(m.getType()).getNumElements();
  if (isEkat(emitter) || emitter.getMaskElemName(n) == elem)
    return emitter.emitValue(m);
  emitter << emitter.getSimdTypeName(elem, n, true) << "([&](std::size_t lane) { return bool(";
  if (failed(emitLane(emitter, m, "lane")))
    return failure();
  emitter << "); })";
  return success();
}

// Map a math dialect op to the name of the corresponding Kokkos (scalar) math function.
// Returns empty if not supported.
static StringRef getMathFunctionName(Operation &op) {
  StringRef name = op.getName().getStringRef();
  if (!name.consume_front("math."))
    return "";
  if (name == "absf" || name == "absi")
    return "abs";
  if (name == "powf")
    return "pow";
  // Round to nearest, ties to even (the default rounding mode)
  if (name == "roundeven")
    return "nearbyint";
  static const llvm::StringSet<> supported = {
      "sqrt", "rsqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
      "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
      "tanh", "asinh", "acosh", "atanh", "erf", "erfc", "cbrt", "fma",
      "copysign", "floor", "ceil", "round", "trunc"};
  if (supported.contains(name))
    return name;
  return "";
}

// Scalar math functions that don't have a dedicated printer: Kokkos::name(args...)
static LogicalResult printScalarMathFunction(KokkosCppEmitter &emitter, Operation &op) {
  StringRef fn = getMathFunctionName(op);
  if (fn.empty() || op.getNumResults() != 1)
    return op.emitOpError("Kokkos emitter doesn't know how to output op of this type");
  if (failed(emitter.emitAssignPrefix(op)))
    return failure();
  if (fn == "rsqrt") {
    if (failed(emitter.emitType(op.getLoc(), op.getResult(0).getType())))
      return failure();
    emitter << "(1) / Kokkos::sqrt(";
  } else {
    emitter << "Kokkos::" << fn << "(";
  }
  if (failed(emitValueList(emitter, op.getOperands())))
    return failure();
  emitter << ")";
  return success();
}

// Math functions on vectors.
static LogicalResult printVectorMath(KokkosCppEmitter &emitter, Operation &op) {
  StringRef name = op.getName().getStringRef();
  StringRef fn = getMathFunctionName(op);
  if (fn.empty())
    return op.emitOpError("Kokkos emitter doesn't know how to output this op with vector operands/results");
  // Functions that the SIMD library overloads for its types
  static const llvm::StringSet<> kokkosSimdMath = {
      "abs", "exp", "exp2", "log", "log10", "log2", "sqrt", "cbrt", "sin", "cos", "tan",
      "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf",
      "erfc", "pow", "atan2", "copysign", "fma", "floor", "ceil", "trunc"};
  static const llvm::StringSet<> ekatPackMath = {
      "abs", "exp", "expm1", "log", "log10", "sqrt", "cbrt", "tanh", "erf", "pow"};
  bool ekat = isEkat(emitter);
  StringRef ns = ekat ? "ekat::" : "Kokkos::";
  if (fn == "rsqrt") {
    std::string typeName = emitter.getVectorTypeName(cast<VectorType>(op.getResult(0).getType()));
    return printWholeFormat(emitter, &op, typeName + "(1) / " + ns.str() + "sqrt($0)");
  }
  // Kokkos SIMD's round() rounds to nearest, ties to even
  if (!ekat && name == "math.roundeven")
    return printCall(emitter, &op, "Kokkos::round");
  if (ekat ? ekatPackMath.contains(fn) : kokkosSimdMath.contains(fn))
    return printCall(emitter, &op, (ns + fn).str());
  // Others are computed lane by lane with the scalar Kokkos math functions
  std::string fmt = ("Kokkos::" + fn + "(").str();
  for (unsigned i = 0; i < op.getNumOperands(); i++)
    fmt += (i ? ", $" : "$") + std::to_string(i);
  fmt += ")";
  return printLanewiseFormat(emitter, &op, fmt);
}

// Format strings (see emitFormat) for arith.cmpf predicates.
// These are valid both for whole vectors (with the SIMD library's operators) and lanes.
static StringRef getCmpFFormat(arith::CmpFPredicate pred) {
  using P = arith::CmpFPredicate;
  switch (pred) {
  case P::AlwaysFalse:
    return "";
  case P::AlwaysTrue:
    return "";
  case P::OEQ:
    return "$0 == $1";
  case P::OGT:
    return "$0 > $1";
  case P::OGE:
    return "$0 >= $1";
  case P::OLT:
    return "$0 < $1";
  case P::OLE:
    return "$0 <= $1";
  // Ordered and not equal
  case P::ONE:
    return "($0 < $1) || ($0 > $1)";
  // Neither operand is NaN
  case P::ORD:
    return "($0 == $0) && ($1 == $1)";
  // Unordered predicates: true if either operand is NaN, or the comparison is true.
  // These are the negations of the opposite ordered comparisons.
  case P::UEQ:
    return "!(($0 < $1) || ($0 > $1))";
  case P::UGT:
    return "!($0 <= $1)";
  case P::UGE:
    return "!($0 < $1)";
  case P::ULT:
    return "!($0 >= $1)";
  case P::ULE:
    return "!($0 > $1)";
  case P::UNE:
    return "$0 != $1";
  case P::UNO:
    return "($0 != $0) || ($1 != $1)";
  }
  return "";
}

// Comparison of vectors, giving a mask.
static LogicalResult printVectorCmp(KokkosCppEmitter &emitter, Operation *op, StringRef fmt,
                                    bool forceLanewise) {
  auto maskType = cast<VectorType>(op->getResult(0).getType());
  auto operandType = cast<VectorType>(op->getOperand(0).getType());
  // The library's comparison operators give the right mask type for EKAT (only one mask
  // type per width), and for Kokkos if the mask element type matches the operands.
  bool whole = !forceLanewise &&
               (isEkat(emitter) || emitter.getMaskElemName(maskType.getNumElements()) ==
                                        getScalarTypeName(operandType.getElementType()));
  if (whole)
    return printWholeFormat(emitter, op, fmt);
  return printLanewiseFormat(emitter, op, fmt);
}

static LogicalResult printVectorCmpF(KokkosCppEmitter &emitter, arith::CmpFOp op) {
  using P = arith::CmpFPredicate;
  if (op.getPredicate() == P::AlwaysFalse || op.getPredicate() == P::AlwaysTrue) {
    if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
    if (failed(emitter.emitType(op.getLoc(), op.getType())))
      return failure();
    emitter << "(" << (op.getPredicate() == P::AlwaysTrue ? "true" : "false") << ")";
    return success();
  }
  return printVectorCmp(emitter, op, getCmpFFormat(op.getPredicate()), false);
}

static LogicalResult printVectorCmpI(KokkosCppEmitter &emitter, arith::CmpIOp op) {
  using P = arith::CmpIPredicate;
  switch (op.getPredicate()) {
  case P::eq:
    return printVectorCmp(emitter, op, "$0 == $1", false);
  case P::ne:
    return printVectorCmp(emitter, op, "$0 != $1", false);
  case P::slt:
    return printVectorCmp(emitter, op, "$0 < $1", false);
  case P::sle:
    return printVectorCmp(emitter, op, "$0 <= $1", false);
  case P::sgt:
    return printVectorCmp(emitter, op, "$0 > $1", false);
  case P::sge:
    return printVectorCmp(emitter, op, "$0 >= $1", false);
  // Unsigned comparisons of signed lanes
  case P::ult:
    return printVectorCmp(emitter, op, "$U($0) < $U($1)", true);
  case P::ule:
    return printVectorCmp(emitter, op, "$U($0) <= $U($1)", true);
  case P::ugt:
    return printVectorCmp(emitter, op, "$U($0) > $U($1)", true);
  case P::uge:
    return printVectorCmp(emitter, op, "$U($0) >= $U($1)", true);
  }
  return op.emitError("unhandled arith.cmpi predicate");
}

static LogicalResult printVectorSelect(KokkosCppEmitter &emitter, arith::SelectOp op) {
  Value cond = op.getCondition();
  if (!isa<VectorType>(cond.getType())) {
    // Scalar condition chooses between two vectors
    return printWholeFormat(emitter, op, "$0 ? $1 : $2");
  }
  auto vType = cast<VectorType>(op.getType());
  if (isMaskType(vType))
    return printLanewiseFormat(emitter, op, "$0 ? $1 : $2");
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  if (isEkat(emitter)) {
    // Pack(mask, a, b): lane i is a[i] if mask[i], otherwise b[i]
    if (failed(emitter.emitVectorType(op.getLoc(), vType)))
      return failure();
    emitter << "(";
  } else {
    emitter << "Kokkos::Experimental::condition(";
  }
  if (failed(emitMaskFor(emitter, cond, getScalarTypeName(vType.getElementType()))))
    return failure();
  emitter << ", ";
  if (failed(emitValueList(emitter, {op.getTrueValue(), op.getFalseValue()})))
    return failure();
  emitter << ")";
  return success();
}

// Element type conversions (arith.sitofp, arith.extf, ...)
static LogicalResult printVectorConversion(KokkosCppEmitter &emitter, Operation &op) {
  Type src = op.getOperand(0).getType();
  Type dst = op.getResult(0).getType();
  bool fromMask = isMaskType(src);
  if (isMaskType(dst)) {
    // Integer to i1: keep the lowest bit
    return printLanewiseFormat(emitter, &op, "($0 & 1) != 0");
  }
  if (isa<arith::UIToFPOp, arith::ExtUIOp, arith::IndexCastUIOp>(op))
    return printLanewiseFormat(emitter, &op, "$T($U($0))");
  if (isa<arith::FPToUIOp>(op))
    return printLanewiseFormat(emitter, &op, "$0 <= 0 ? $T(0) : $T($0)");
  if (fromMask) {
    // Signed i1 values are 0 and -1
    return printLanewiseFormat(emitter, &op, "-$T($0)");
  }
  // EKAT packs convert between element types with an explicit constructor
  if (isEkat(emitter)) {
    std::string typeName = emitter.getVectorTypeName(cast<VectorType>(dst));
    return printWholeFormat(emitter, &op, typeName + "($0)");
  }
  return printLanewiseFormat(emitter, &op, "$T($0)");
}

// Arith and math dialect ops where at least one operand or result is a vector.
static LogicalResult printVectorArithOrMath(KokkosCppEmitter &emitter, Operation &op) {
  bool ekat = isEkat(emitter);
  auto resultType = [&]() { return op.getResult(0).getType(); };
  StringRef minMaxNS = ekat ? "ekat::" : "Kokkos::";
  return llvm::TypeSwitch<Operation *, LogicalResult>(&op)
      // Operators overloaded by both libraries
      .Case<arith::AddFOp, arith::AddIOp>([&](auto) { return printWholeFormat(emitter, &op, "$0 + $1"); })
      .Case<arith::SubFOp, arith::SubIOp>([&](auto) { return printWholeFormat(emitter, &op, "$0 - $1"); })
      .Case<arith::MulFOp, arith::MulIOp>([&](auto) { return printWholeFormat(emitter, &op, "$0 * $1"); })
      .Case<arith::DivFOp, arith::DivSIOp>([&](auto) { return printWholeFormat(emitter, &op, "$0 / $1"); })
      .Case<arith::NegFOp>([&](auto) { return printWholeFormat(emitter, &op, "-$0"); })
      // Shifts: Kokkos SIMD overloads these for integer types
      .Case<arith::ShLIOp>([&](auto) {
        return printLanewiseOrWhole(emitter, op, !ekat, "$0 << $1");
      })
      .Case<arith::ShRSIOp>([&](auto) {
        return printLanewiseOrWhole(emitter, op, !ekat, "$0 >> $1");
      })
      .Case<arith::ShRUIOp>([&](auto) { return printLanewiseFormat(emitter, &op, "$T($U($0) >> $1)"); })
      .Case<arith::DivUIOp>([&](auto) { return printLanewiseFormat(emitter, &op, "$T($U($0) / $U($1))"); })
      .Case<arith::RemSIOp>([&](auto) { return printLanewiseFormat(emitter, &op, "$0 % $1"); })
      .Case<arith::RemUIOp>([&](auto) { return printLanewiseFormat(emitter, &op, "$T($U($0) % $U($1))"); })
      .Case<arith::RemFOp>([&](auto) { return printLanewiseFormat(emitter, &op, "Kokkos::fmod($0, $1)"); })
      // min/max: both libraries provide these
      .Case<arith::MinSIOp, arith::MinNumFOp>([&](auto) { return printCall(emitter, &op, (minMaxNS + "min").str()); })
      .Case<arith::MaxSIOp, arith::MaxNumFOp>([&](auto) { return printCall(emitter, &op, (minMaxNS + "max").str()); })
      .Case<arith::MinUIOp>([&](auto) { return printLanewiseFormat(emitter, &op, "$U($0) < $U($1) ? $0 : $1"); })
      .Case<arith::MaxUIOp>([&](auto) { return printLanewiseFormat(emitter, &op, "$U($0) > $U($1) ? $0 : $1"); })
      // minimumf/maximumf propagate NaN
      .Case<arith::MinimumFOp>([&](auto) { return printLanewiseFormat(emitter, &op, "(Kokkos::isnan($0) || $0 < $1) ? $0 : $1"); })
      .Case<arith::MaximumFOp>([&](auto) { return printLanewiseFormat(emitter, &op, "(Kokkos::isnan($0) || $0 > $1) ? $0 : $1"); })
      // Bitwise operations, and logical operations on masks
      .Case<arith::AndIOp>([&](auto) {
        if (isMaskType(resultType()))
          return printWholeFormat(emitter, &op, "$0 && $1");
        return printLanewiseFormat(emitter, &op, "$0 & $1");
      })
      .Case<arith::OrIOp>([&](auto) {
        if (isMaskType(resultType()))
          return printWholeFormat(emitter, &op, "$0 || $1");
        return printLanewiseFormat(emitter, &op, "$0 | $1");
      })
      .Case<arith::XOrIOp>([&](arith::XOrIOp xorOp) {
        if (!isMaskType(resultType()))
          return printLanewiseFormat(emitter, &op, "$0 ^ $1");
        // xor with all true is logical not
        if (isAllTrueConstant(xorOp.getRhs()))
          return printWholeFormat(emitter, &op, "!$0");
        if (isAllTrueConstant(xorOp.getLhs()))
          return printWholeFormat(emitter, &op, "!$1");
        return printLanewiseFormat(emitter, &op, "$0 != $1");
      })
      .Case<arith::CmpFOp>([&](arith::CmpFOp cmp) { return printVectorCmpF(emitter, cmp); })
      .Case<arith::CmpIOp>([&](arith::CmpIOp cmp) { return printVectorCmpI(emitter, cmp); })
      .Case<arith::SelectOp>([&](arith::SelectOp select) { return printVectorSelect(emitter, select); })
      // Conversions
      .Case<arith::SIToFPOp, arith::FPToSIOp, arith::ExtFOp, arith::TruncFOp, arith::ExtSIOp,
            arith::TruncIOp, arith::IndexCastOp, arith::UIToFPOp, arith::ExtUIOp,
            arith::IndexCastUIOp, arith::FPToUIOp>(
          [&](auto) { return printVectorConversion(emitter, op); })
      .Default([&](Operation *) -> LogicalResult {
        if (isa_and_nonnull<math::MathDialect>(op.getDialect()))
          return printVectorMath(emitter, op);
        return op.emitOpError("Kokkos emitter doesn't know how to output this op with vector operands/results");
      });
}

// Get the 1-D vector type of v, or emit an error.
static FailureOr<VectorType> get1DVectorType(Operation *op, Value v) {
  auto vType = dyn_cast<VectorType>(v.getType());
  if (!vType || vType.getRank() != 1 || vType.isScalable()) {
    op->emitOpError("only 1-D fixed-length vectors are supported by the Kokkos emitter");
    return failure();
  }
  return vType;
}

// Emit a lane index given as an OpFoldResult (vector.extract/insert position)
static LogicalResult emitLaneIndex(KokkosCppEmitter &emitter, OpFoldResult ofr) {
  if (auto attr = dyn_cast<Attribute>(ofr)) {
    emitter << cast<IntegerAttr>(attr).getInt();
    return success();
  }
  return emitter.emitValue(cast<Value>(ofr));
}

// Declare result as a vector built from N given elements, emitted by emitElem(i).
// Used for vector.from_elements and non-splat vector constants.
static LogicalResult printFromElements(KokkosCppEmitter &emitter, Location loc, Value result,
                                       llvm::function_ref<LogicalResult(int64_t)> emitElem) {
  auto vType = cast<VectorType>(result.getType());
  int64_t n = vType.getNumElements();
  std::string typeName = emitter.getVectorTypeName(vType);
  if (typeName.empty())
    return emitter.emitVectorType(loc, vType);
  bool mask = isMaskType(vType);
  auto emitElems = [&]() -> LogicalResult {
    for (int64_t i = 0; i < n; i++) {
      if (i)
        emitter << ", ";
      if (failed(emitElem(i)))
        return failure();
    }
    return success();
  };
  if (!isEkat(emitter)) {
    if (!mask) {
      // Load from an array
      std::string name = emitter.getOrCreateName(result).str();
      std::string elems = name + "_elems";
      emitter << "const " << getScalarTypeName(vType.getElementType()) << " " << elems << "[] = {";
      if (failed(emitElems()))
        return failure();
      emitter << "};\n";
      emitter << typeName << " " << name << "(" << elems << ", " << kSimdFlag << ")";
      return success();
    }
    return printLanewise(
        emitter, loc, result,
        [&](StringRef lane) -> LogicalResult {
          emitter << "elems[" << lane << "]";
          return success();
        },
        [&]() -> LogicalResult {
          emitter << "const bool elems[] = {";
          if (failed(emitElems()))
            return failure();
          emitter << "}; ";
          return success();
        });
  }
  // EKAT: set each lane
  if (failed(emitter.emitVariableDeclaration(loc, result, true)))
    return failure();
  StringRef name = emitter.getOrCreateName(result);
  for (int64_t i = 0; i < n; i++) {
    if (i)
      emitter << ";\n";
    if (mask)
      emitter << name << ".set(" << i << ", ";
    else
      emitter << name << "[" << i << "] = ";
    if (failed(emitElem(i)))
      return failure();
    if (mask)
      emitter << ")";
  }
  return success();
}

// Declare a variable for a non-splat vector constant.
static LogicalResult printVectorConstantDecl(KokkosCppEmitter &emitter, arith::ConstantOp op) {
  auto dense = cast<DenseElementsAttr>(op.getValue());
  SmallVector<Attribute> elems(dense.getValues<Attribute>());
  return printFromElements(emitter, op.getLoc(), op.getResult(), [&](int64_t i) {
    return emitter.emitAttribute(op.getLoc(), elems[i]);
  });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::BroadcastOp op) {
  Type srcType = op.getSourceType();
  if (failed(get1DVectorType(op, op.getResult())))
    return failure();
  if (auto srcVec = dyn_cast<VectorType>(srcType)) {
    if (srcVec == op.getResultVectorType()) {
      // Same type: just a copy
      if (failed(emitter.emitAssignPrefix(*op)))
        return failure();
      return emitter.emitValue(op.getSource());
    }
    if (srcVec.getNumElements() != 1)
      return op.emitOpError("unsupported vector broadcast");
  }
  // Broadcast a scalar (or the single element of a vector) to every lane
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  if (failed(emitter.emitType(op.getLoc(), op.getResultVectorType())))
    return failure();
  emitter << "(";
  if (failed(emitLane(emitter, op.getSource(), "0")))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::ExtractOp op) {
  if (failed(get1DVectorType(op, op.getSource())))
    return failure();
  auto position = op.getMixedPosition();
  if (position.size() != 1 || isa<VectorType>(op.getResult().getType()))
    return op.emitOpError("only extraction of a single element from a 1-D vector is supported");
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  if (failed(emitter.emitValue(op.getSource())))
    return failure();
  emitter << "[";
  if (failed(emitLaneIndex(emitter, position[0])))
    return failure();
  emitter << "]";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::InsertOp op) {
  auto vType = get1DVectorType(op, op.getDest());
  if (failed(vType))
    return failure();
  auto position = op.getMixedPosition();
  if (position.size() != 1 || isa<VectorType>(op.getValueToStore().getType()))
    return op.emitOpError("only insertion of a single element into a 1-D vector is supported");
  if (isEkat(emitter)) {
    // Copy, then set the lane
    if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
    if (failed(emitter.emitValue(op.getDest())))
      return failure();
    emitter << ";\n";
    StringRef name = emitter.getOrCreateName(op.getResult());
    bool mask = isMaskType(*vType);
    emitter << name << (mask ? ".set(" : "[");
    if (failed(emitLaneIndex(emitter, position[0])))
      return failure();
    emitter << (mask ? ", " : "] = ");
    if (failed(emitter.emitValue(op.getValueToStore())))
      return failure();
    if (mask)
      emitter << ")";
    return success();
  }
  // Kokkos SIMD lanes are read-only, so construct a new value
  return printLanewise(emitter, op.getLoc(), op.getResult(), [&](StringRef lane) -> LogicalResult {
    emitter << lane << " == std::size_t(";
    if (failed(emitLaneIndex(emitter, position[0])))
      return failure();
    emitter << ") ? ";
    if (failed(emitter.emitValue(op.getValueToStore())))
      return failure();
    emitter << " : ";
    return emitLane(emitter, op.getDest(), lane);
  });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::FromElementsOp op) {
  if (failed(get1DVectorType(op, op.getResult())))
    return failure();
  return printFromElements(emitter, op.getLoc(), op.getResult(), [&](int64_t i) {
    return emitter.emitValue(op.getElements()[i]);
  });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::ToElementsOp op) {
  if (failed(get1DVectorType(op, op.getSource())))
    return failure();
  bool first = true;
  for (auto [i, result] : llvm::enumerate(op.getResults())) {
    if (result.use_empty())
      continue;
    if (!first)
      emitter << ";\n";
    first = false;
    if (failed(emitter.emitVariableDeclaration(op.getLoc(), result, false)))
      return failure();
    emitter << " = ";
    if (failed(emitter.emitValue(op.getSource())))
      return failure();
    emitter << "[" << i << "]";
  }
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::ReductionOp op) {
  auto vType = get1DVectorType(op, op.getVector());
  if (failed(vType))
    return failure();
  bool ekat = isEkat(emitter);
  bool mask = isMaskType(*vType);
  Value vec = op.getVector();
  Value acc = op.getAcc();
  std::string elem = getScalarTypeName(vType->getElementType());
  using K = vector::CombiningKind;
  K kind = op.getKind();

  // Reductions that the SIMD library provides. fmt computes the reduction of $v,
  // and accFmt combines that ($r) with the accumulator $a.
  auto printLibraryReduction = [&](StringRef fmt, StringRef accFmt) -> LogicalResult {
    if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
    auto emitReduce = [&]() {
      return emitWithPlaceholders(emitter, fmt, [&](char) { return emitter.emitValue(vec); });
    };
    if (!acc)
      return emitReduce();
    return emitWithPlaceholders(emitter, accFmt, [&](char c) -> LogicalResult {
      if (c == 'a')
        return emitter.emitValue(acc);
      return emitReduce();
    });
  };
  // Lane-by-lane fold. Init is the accumulator if given, otherwise the given
  // identity (or lane 0, if identity is empty; this is only for idempotent operations).
  auto fold = [&](StringRef identity, StringRef combine) -> LogicalResult {
    return printFold(emitter, op, vec, [&]() -> LogicalResult {
      if (acc)
        return emitter.emitValue(acc);
      if (identity.empty())
        return emitLane(emitter, vec, "0");
      emitter << identity;
      return success();
    }, combine);
  };
  std::string zero = mask ? "false" : elem + "(0)";
  std::string one = elem + "(1)";

  if (mask) {
    switch (kind) {
    case K::AND:
    case K::MINUI:
    case K::MUL:
      if (ekat)
        return printLibraryReduction("$v.all()", "$a && $r");
      return printLibraryReduction("Kokkos::Experimental::all_of($v)", "$a && $r");
    case K::OR:
    case K::MAXUI:
      if (ekat)
        return printLibraryReduction("$v.any()", "$a || $r");
      return printLibraryReduction("Kokkos::Experimental::any_of($v)", "$a || $r");
    case K::XOR:
    case K::ADD:
      return fold("false", "$a != $v");
    default:
      return op.emitOpError("unsupported reduction of a mask");
    }
  }
  switch (kind) {
  case K::ADD:
    if (ekat)
      return printLibraryReduction("ekat::reduce_sum($v)", "$a + $r");
    return printLibraryReduction("Kokkos::Experimental::reduce($v)", "$a + $r");
  case K::MUL:
    if (ekat)
      return fold(one, "$a * $v");
    return printLibraryReduction("Kokkos::Experimental::reduce($v, std::multiplies<>())", "$a * $r");
  case K::AND:
    if (ekat)
      return fold("", "$a & $v");
    return printLibraryReduction("Kokkos::Experimental::reduce($v, std::bit_and<>())", "$a & $r");
  case K::OR:
    if (ekat)
      return fold(zero, "$a | $v");
    return printLibraryReduction("Kokkos::Experimental::reduce($v, std::bit_or<>())", "$a | $r");
  case K::XOR:
    if (ekat)
      return fold(zero, "$a ^ $v");
    return printLibraryReduction("Kokkos::Experimental::reduce($v, std::bit_xor<>())", "$a ^ $r");
  case K::MINSI:
  case K::MINNUMF:
    if (ekat)
      return printLibraryReduction("ekat::min($v)", "Kokkos::min($a, $r)");
    return printLibraryReduction("Kokkos::Experimental::reduce_min($v)", "Kokkos::min($a, $r)");
  case K::MAXSI:
  case K::MAXNUMF:
    if (ekat)
      return printLibraryReduction("ekat::max($v)", "Kokkos::max($a, $r)");
    return printLibraryReduction("Kokkos::Experimental::reduce_max($v)", "Kokkos::max($a, $r)");
  case K::MINUI: {
    std::string u = getUnsignedTypeName(vType->getElementType());
    return fold("", u + "($v) < " + u + "($a) ? $v : $a");
  }
  case K::MAXUI: {
    std::string u = getUnsignedTypeName(vType->getElementType());
    return fold("", u + "($v) > " + u + "($a) ? $v : $a");
  }
  // minimumf/maximumf propagate NaN
  case K::MINIMUMF:
    return fold("", "(Kokkos::isnan($a) || $a < $v) ? $a : $v");
  case K::MAXIMUMF:
    return fold("", "(Kokkos::isnan($a) || $a > $v) ? $a : $v");
  }
  return op.emitOpError("unsupported reduction kind");
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::ShuffleOp op) {
  if (failed(get1DVectorType(op, op.getV1())) || failed(get1DVectorType(op, op.getResult())))
    return failure();
  int64_t n1 = op.getV1VectorType().getNumElements();
  // Poison lanes (index -1) can take any value
  SmallVector<int64_t> indices;
  bool onlyV1 = true;
  for (int64_t idx : op.getMask()) {
    indices.push_back(idx < 0 ? 0 : idx);
    if (idx >= n1)
      onlyV1 = false;
  }
  if (isEkat(emitter)) {
    // Set each lane
    if (failed(emitter.emitVariableDeclaration(op.getLoc(), op.getResult(), true)))
      return failure();
    StringRef name = emitter.getOrCreateName(op.getResult());
    bool mask = isMaskType(op.getResultVectorType());
    for (auto [i, idx] : llvm::enumerate(indices)) {
      if (i)
        emitter << ";\n";
      if (mask)
        emitter << name << ".set(" << i << ", ";
      else
        emitter << name << "[" << i << "] = ";
      Value src = idx < n1 ? op.getV1() : op.getV2();
      if (failed(emitLane(emitter, src, std::to_string(idx < n1 ? idx : idx - n1))))
        return failure();
      if (mask)
        emitter << ")";
    }
    return success();
  }
  // Kokkos SIMD: look up the source lane in a constant array of the indices
  return printLanewise(
      emitter, op.getLoc(), op.getResult(),
      [&](StringRef lane) -> LogicalResult {
        std::string idx = "idx[" + lane.str() + "]";
        if (onlyV1)
          return emitLane(emitter, op.getV1(), idx);
        emitter << idx << " < " << n1 << " ? ";
        if (failed(emitLane(emitter, op.getV1(), idx)))
          return failure();
        emitter << " : ";
        return emitLane(emitter, op.getV2(), idx + " - " + std::to_string(n1));
      },
      [&]() -> LogicalResult {
        emitter << "constexpr int idx[] = {";
        llvm::interleaveComma(indices, emitter.ostream());
        emitter << "}; ";
        return success();
      });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::FMAOp op) {
  if (failed(get1DVectorType(op, op.getResult())))
    return failure();
  if (isEkat(emitter))
    return printLanewiseFormat(emitter, op, "Kokkos::fma($0, $1, $2)");
  return printCall(emitter, op, "Kokkos::fma");
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::StepOp op) {
  if (failed(get1DVectorType(op, op.getResult())))
    return failure();
  if (isEkat(emitter)) {
    // ekat::range<Pack>(start): lane i is start + i
    if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
    emitter << "ekat::range<";
    if (failed(emitter.emitType(op.getLoc(), op.getType())))
      return failure();
    emitter << ">(0)";
    return success();
  }
  return printLanewiseFormat(emitter, op, "$T($L)");
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::CreateMaskOp op) {
  if (failed(get1DVectorType(op, op.getResult())))
    return failure();
  return printLanewiseFormat(emitter, op, "int64_t($L) < int64_t($0)");
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::ConstantMaskOp op) {
  auto vType = get1DVectorType(op, op.getResult());
  if (failed(vType))
    return failure();
  int64_t k = op.getMaskDimSizes()[0];
  if (k == 0 || k == vType->getNumElements()) {
    // All false or all true
    if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
    if (failed(emitter.emitType(op.getLoc(), *vType)))
      return failure();
    emitter << "(" << (k ? "true" : "false") << ")";
    return success();
  }
  return printLanewiseFormat(emitter, op, ("$L < " + std::to_string(k)).c_str());
}

// Emit view(indices...), where the last index is offset by lastOffset (if given).
// Vector memory ops access consecutive elements in the last dimension.
static LogicalResult emitViewElement(KokkosCppEmitter &emitter, Operation *op, Value base,
                                     ValueRange indices,
                                     llvm::function_ref<LogicalResult()> lastOffset = nullptr) {
  if (failed(emitter.emitMemrefAccessName(op, base)))
    return failure();
  emitter << "(";
  for (auto [i, idx] : llvm::enumerate(indices)) {
    if (i)
      emitter << ", ";
    bool offsetLast = lastOffset && i == indices.size() - 1;
    // Index 0 + offset: just the offset
    if (offsetLast && getConstantIntValue(idx) == 0) {
      if (failed(lastOffset()))
        return failure();
      continue;
    }
    if (failed(emitter.emitValue(idx)))
      return failure();
    if (offsetLast) {
      emitter << " + ";
      if (failed(lastOffset()))
        return failure();
    }
  }
  emitter << ")";
  return success();
}

// Check that a memref accessed by a vector op is supported. Sets wholeElement if the memref's
// elements have the same type as the accessed vector.
static LogicalResult checkVectorAccessBase(Operation *op, Value base, VectorType vType,
                                           bool &wholeElement) {
  auto mrType = dyn_cast<MemRefType>(base.getType());
  if (!mrType)
    return op->emitOpError("Kokkos emitter only supports vector memory ops on memrefs");
  if (mrType.getRank() == 0)
    return op->emitOpError("vector memory op on a rank-0 memref is not supported");
  wholeElement = isa<VectorType>(mrType.getElementType());
  if (wholeElement && mrType.getElementType() != vType)
    return op->emitOpError("vector memory op on a memref of a different vector type is not supported");
  return success();
}

// Can a vector of this type be loaded/stored with the Kokkos SIMD copy_from/copy_to?
static bool useKokkosCopy(KokkosCppEmitter &emitter, VectorType vType) {
  return !isEkat(emitter) && !isMaskType(vType);
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::LoadOp op) {
  auto vType = get1DVectorType(op, op.getResult());
  if (failed(vType))
    return failure();
  bool wholeElement;
  if (failed(checkVectorAccessBase(op, op.getBase(), *vType, wholeElement)))
    return failure();
  if (wholeElement || useKokkosCopy(emitter, *vType)) {
    if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
    if (wholeElement)
      return emitViewElement(emitter, op, op.getBase(), op.getIndices());
    // V(pointer, flag) loads consecutive elements
    if (failed(emitter.emitType(op.getLoc(), *vType)))
      return failure();
    emitter << "(&";
    if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices())))
      return failure();
    emitter << ", " << kSimdFlag << ")";
    return success();
  }
  return printLanewise(emitter, op.getLoc(), op.getResult(), [&](StringRef lane) {
    return emitViewElement(emitter, op, op.getBase(), op.getIndices(), [&]() -> LogicalResult {
      emitter << lane;
      return success();
    });
  });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::StoreOp op) {
  auto vType = get1DVectorType(op, op.getValueToStore());
  if (failed(vType))
    return failure();
  bool wholeElement;
  if (failed(checkVectorAccessBase(op, op.getBase(), *vType, wholeElement)))
    return failure();
  Value value = op.getValueToStore();
  if (wholeElement) {
    if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices())))
      return failure();
    emitter << " = ";
    return emitter.emitValue(value);
  }
  if (useKokkosCopy(emitter, *vType)) {
    if (failed(emitter.emitValue(value)))
      return failure();
    emitter << ".copy_to(&";
    if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices())))
      return failure();
    emitter << ", " << kSimdFlag << ")";
    return success();
  }
  emitter << "for (int lane = 0; lane < " << vType->getNumElements() << "; lane++) ";
  if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices(), [&]() -> LogicalResult {
        emitter << "lane";
        return success();
      })))
    return failure();
  emitter << " = ";
  return emitLane(emitter, value, "lane");
}

// "mask[lane] ? " (nothing if the mask is all true)
static LogicalResult emitLaneCondition(KokkosCppEmitter &emitter, Value mask, StringRef lane,
                                       StringRef prefix, StringRef suffix) {
  if (isAllTrueConstant(mask))
    return success();
  emitter << prefix;
  if (failed(emitLane(emitter, mask, lane)))
    return failure();
  emitter << suffix;
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::MaskedLoadOp op) {
  auto vType = get1DVectorType(op, op.getResult());
  if (failed(vType))
    return failure();
  bool wholeElement;
  if (failed(checkVectorAccessBase(op, op.getBase(), *vType, wholeElement)))
    return failure();
  if (wholeElement)
    return op.emitOpError("masked load from a memref of vectors is not supported");
  // Masked-off lanes must not be read, and take their value from passthru.
  // (Kokkos SIMD's where(mask, v).copy_from() isn't used, since with some
  // architectures it sets masked-off lanes to zero.)
  return printLanewise(emitter, op.getLoc(), op.getResult(), [&](StringRef lane) -> LogicalResult {
    bool masked = !isAllTrueConstant(op.getMask());
    if (failed(emitLaneCondition(emitter, op.getMask(), lane, "", " ? ")))
      return failure();
    if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices(), [&]() -> LogicalResult {
          emitter << lane;
          return success();
        })))
      return failure();
    if (masked) {
      emitter << " : ";
      return emitLane(emitter, op.getPassThru(), lane);
    }
    return success();
  });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::MaskedStoreOp op) {
  auto vType = get1DVectorType(op, op.getValueToStore());
  if (failed(vType))
    return failure();
  bool wholeElement;
  if (failed(checkVectorAccessBase(op, op.getBase(), *vType, wholeElement)))
    return failure();
  if (wholeElement)
    return op.emitOpError("masked store to a memref of vectors is not supported");
  Value value = op.getValueToStore();
  if (useKokkosCopy(emitter, *vType)) {
    // where(mask, v).copy_to(pointer, flag) stores only the lanes where mask is true
    emitter << "Kokkos::Experimental::where(";
    if (failed(emitMaskFor(emitter, op.getMask(), getScalarTypeName(vType->getElementType()))))
      return failure();
    emitter << ", ";
    if (failed(emitter.emitValue(value)))
      return failure();
    emitter << ").copy_to(&";
    if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices())))
      return failure();
    emitter << ", " << kSimdFlag << ")";
    return success();
  }
  emitter << "for (int lane = 0; lane < " << vType->getNumElements() << "; lane++) ";
  if (failed(emitLaneCondition(emitter, op.getMask(), "lane", "if (", ") ")))
    return failure();
  if (failed(emitViewElement(emitter, op, op.getBase(), op.getIndices(), [&]() -> LogicalResult {
        emitter << "lane";
        return success();
      })))
    return failure();
  emitter << " = ";
  return emitLane(emitter, value, "lane");
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::GatherOp op) {
  auto vType = get1DVectorType(op, op.getResult());
  if (failed(vType))
    return failure();
  bool wholeElement;
  if (failed(checkVectorAccessBase(op, op.getBase(), *vType, wholeElement)))
    return failure();
  if (wholeElement)
    return op.emitOpError("gather from a memref of vectors is not supported");
  return printLanewise(emitter, op.getLoc(), op.getResult(), [&](StringRef lane) -> LogicalResult {
    bool masked = !isAllTrueConstant(op.getMask());
    if (failed(emitLaneCondition(emitter, op.getMask(), lane, "", " ? ")))
      return failure();
    if (failed(emitViewElement(emitter, op, op.getBase(), op.getOffsets(), [&]() {
          return emitLane(emitter, op.getIndices(), lane);
        })))
      return failure();
    if (masked) {
      emitter << " : ";
      return emitLane(emitter, op.getPassThru(), lane);
    }
    return success();
  });
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, vector::ScatterOp op) {
  auto vType = get1DVectorType(op, op.getValueToStore());
  if (failed(vType))
    return failure();
  bool wholeElement;
  if (failed(checkVectorAccessBase(op, op.getBase(), *vType, wholeElement)))
    return failure();
  if (wholeElement)
    return op.emitOpError("scatter to a memref of vectors is not supported");
  emitter << "for (int lane = 0; lane < " << vType->getNumElements() << "; lane++) ";
  if (failed(emitLaneCondition(emitter, op.getMask(), "lane", "if (", ") ")))
    return failure();
  if (failed(emitViewElement(emitter, op, op.getBase(), op.getOffsets(), [&]() {
        return emitLane(emitter, op.getIndices(), "lane");
      })))
    return failure();
  emitter << " = ";
  return emitLane(emitter, op.getValueToStore(), "lane");
}

//===----------------------------------------------------------------------===//
// Raw pointer support
//
// Enzyme accumulates gradients of vector values atomically using llvm.atomicrmw on
// an address computed from a memref's aligned pointer:
//   %i = memref.extract_aligned_pointer_as_index %m
//   %p = llvm.inttoptr (arith.index_cast %i to i64)
//   %q = llvm.getelementptr %p[%offset] : vector<4xf64> (or f64)
//   llvm.atomicrmw fadd %q, %val : vector<4xf64>
// Pointers (!llvm.ptr) are emitted as void*.
//===----------------------------------------------------------------------===//

static LogicalResult printOperation(KokkosCppEmitter &emitter,
                                    memref::ExtractAlignedPointerAsIndexOp op) {
  Value source = op.getSource();
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "reinterpret_cast<size_t>(";
  if (failed(emitter.emitValue(source)))
    return failure();
  if (kokkos::getMemSpace(source, emitter.emittingTeamLevel()) == kokkos::MemorySpace::DualView) {
    // Use the device view's pointer if the pointer is used to access memory on device.
    bool deviceAccess = false;
    for (Operation *access : kokkos::getAlignedPointerAccesses(op)) {
      if (kokkos::getOpExecutionSpace(access) == kokkos::ExecutionSpace::Device)
        deviceAccess = true;
    }
    emitter << (deviceAccess ? "_d" : "_h");
  }
  emitter << ".data())";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, LLVM::IntToPtrOp op) {
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "reinterpret_cast<void*>(static_cast<uintptr_t>(";
  if (failed(emitter.emitValue(op.getArg())))
    return failure();
  emitter << "))";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, LLVM::PtrToIntOp op) {
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "reinterpret_cast<uintptr_t>(";
  if (failed(emitter.emitValue(op.getArg())))
    return failure();
  emitter << ")";
  return success();
}

// Emit "reinterpret_cast<T*>(ptr)" where T is the scalar type of elemType
// (elemType can be a scalar or vector type).
static LogicalResult emitTypedPointer(KokkosCppEmitter &emitter, Location loc, Value ptr,
                                      Type elemType) {
  std::string scalar = getScalarTypeName(getElementTypeOrSelf(elemType));
  if (scalar.empty())
    return emitError(loc, "unsupported pointer element type ") << elemType;
  emitter << "reinterpret_cast<" << scalar << "*>(";
  if (failed(emitter.emitValue(ptr)))
    return failure();
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, LLVM::GEPOp op) {
  // Only the simple form "base + index" (in units of the element type) is supported.
  auto rawIndices = op.getRawConstantIndices();
  if (rawIndices.size() != 1)
    return op.emitOpError("only getelementptr with a single index is supported by the Kokkos emitter");
  Type elemType = op.getElemType();
  int64_t width = 1;
  if (auto vType = dyn_cast<VectorType>(elemType)) {
    if (vType.getRank() != 1 || vType.isScalable())
      return op.emitOpError("unsupported getelementptr element type");
    width = vType.getNumElements();
  } else if (getScalarTypeName(elemType).empty()) {
    return op.emitOpError("unsupported getelementptr element type");
  }
  if (failed(emitter.emitAssignPrefix(*op)))
    return failure();
  emitter << "reinterpret_cast<void*>(";
  if (failed(emitTypedPointer(emitter, op.getLoc(), op.getBase(), elemType)))
    return failure();
  emitter << " + ";
  if (rawIndices[0] == LLVM::GEPOp::kDynamicIndex) {
    emitter << "(";
    if (failed(emitter.emitValue(op.getDynamicIndices()[0])))
      return failure();
    emitter << ")";
  } else {
    emitter << rawIndices[0];
  }
  if (width != 1)
    emitter << " * " << width;
  emitter << ")";
  return success();
}

static LogicalResult printOperation(KokkosCppEmitter &emitter, LLVM::AtomicRMWOp op) {
  Value val = op.getVal();
  bool isVector = isa<VectorType>(val.getType());
  bool keepResult = !op.getResult().use_empty();
  StringRef fn;
  switch (op.getBinOp()) {
  case LLVM::AtomicBinOp::fadd:
  case LLVM::AtomicBinOp::add:
    fn = "add";
    break;
  case LLVM::AtomicBinOp::fsub:
  case LLVM::AtomicBinOp::sub:
    if (!isVector) {
      fn = "sub";
      break;
    }
    [[fallthrough]];
  default:
    return op.emitOpError("unsupported llvm.atomicrmw operation for the Kokkos emitter");
  }
  // Kokkos::atomic_<fn>(&ptr[lane], val[lane])
  auto emitAtomic = [&](StringRef lane) -> LogicalResult {
    emitter << "Kokkos::atomic_" << (keepResult ? "fetch_" : "") << fn << "(";
    if (failed(emitTypedPointer(emitter, op.getLoc(), op.getPtr(), val.getType())))
      return failure();
    if (!lane.empty())
      emitter << " + " << lane;
    emitter << ", ";
    if (failed(emitLane(emitter, val, lane)))
      return failure();
    emitter << ")";
    return success();
  };
  if (!isVector) {
    if (keepResult && failed(emitter.emitAssignPrefix(*op)))
      return failure();
    return emitAtomic("");
  }
  // Vectors: each lane is updated atomically
  if (keepResult)
    return printLanewise(emitter, op.getLoc(), op.getResult(), emitAtomic);
  emitter << "for (int lane = 0; lane < " << cast<VectorType>(val.getType()).getNumElements()
          << "; lane++) ";
  return emitAtomic("lane");
}

LogicalResult KokkosCppEmitter::emitOperation(Operation &op, bool trailingSemicolon) {
  // Some ops need to be processed by the emitter, but don't print anything to the C++ code.
  // Avoid printing the semicolon in this case.
  bool skipPrint = false;
  if(isa<arith::ConstantOp, memref::CastOp, memref::GetGlobalOp, kokkos::YieldOp>(&op)) {
    skipPrint = true;
  }
  // Non-splat vector constants are declared as variables
  if (auto constantOp = dyn_cast<arith::ConstantOp>(&op); constantOp && isNonSplatVectorConstant(constantOp))
    skipPrint = false;
  // Uncomment to print the op type before each line of C++
  //*this << "// " << op.getName() << '\n';
  LogicalResult status = success();
  // Arith and math ops on vectors are handled separately from the scalar versions.
  if (!isa<arith::ConstantOp>(op) && isa_and_nonnull<arith::ArithDialect, math::MathDialect>(op.getDialect()) &&
      hasVectorOperandOrResult(op))
    status = printVectorArithOrMath(*this, op);
  else
    status =
      llvm::TypeSwitch<Operation *, LogicalResult>(&op)
          // Builtin ops.
          .Case<ModuleOp>(
            [&](ModuleOp op) { return printOperation(*this, op); })
          .Case<func::FuncOp>(
            [&](func::FuncOp op)
            {
              if(this->teamLevel)
                return printFunctionTeamLevel(*this, op);
              else
                return printFunctionDeviceLevel(*this, op);
            })
          // Kokkos ops.
          .Case<
            kokkos::RangeParallelOp, kokkos::TeamParallelOp, kokkos::ThreadParallelOp,
            kokkos::TeamBarrierOp, kokkos::SingleOp, kokkos::UpdateReductionOp, kokkos::SyncOp, kokkos::ModifyOp, kokkos::YieldOp,
            kokkos::AllocScratchOp>(
              [&](auto op) { return printOperation(*this, op); })
          // CF ops.
          .Case<cf::AssertOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Func ops.
          .Case<func::CallOp, func::ConstantOp, func::ReturnOp>(
              [&](auto op) { return printOperation(*this, op); })
          // SCF ops.
          .Case<scf::ForOp, scf::WhileOp, scf::IfOp, scf::YieldOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Arithmetic ops: general
          .Case<arith::ConstantOp, arith::FPToUIOp, arith::NegFOp, arith::CmpFOp, arith::CmpIOp, arith::SelectOp, arith::IndexCastOp, arith::SIToFPOp, arith::MinNumFOp, arith::MaxNumFOp, arith::RemFOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Arithmetic ops: standard binary infix operators. All have the same syntax "result = lhs <operator> rhs;".
          // ArithBinaryInfixOperator<Op>::get() will provide the <operator>.
          .Case<arith::AddFOp, arith::AddIOp,
                arith::SubFOp, arith::SubIOp,
                arith::MulFOp, arith::MulIOp,
                arith::DivFOp, arith::DivSIOp, arith::DivUIOp,
                arith::RemSIOp, arith::RemUIOp,
                arith::AndIOp, arith::OrIOp, arith::XOrIOp>(
              [&](auto op) { return printBinaryInfixOperation(*this, op); })
          // Arithmetic ops: scalar type casting that can be done easily with C-style cast
          .Case<arith::UIToFPOp, arith::FPToSIOp, arith::TruncIOp, arith::TruncFOp, arith::ExtFOp, arith::ExtSIOp, arith::ExtUIOp>(
              [&](auto op) { return printScalarCastOp(*this, op); })
          // Arithmetic ops: min/max expressed using ternary operator.
          .Case<arith::MinimumFOp>(
              [&](auto op) { return printFloatMinMax(*this, op, "<"); })
          .Case<arith::MaximumFOp>(
              [&](auto op) { return printFloatMinMax(*this, op, ">"); })
          .Case<arith::MinSIOp>(
              [&](auto op) { return printIntMinMax(*this, op, "<", false); })
          .Case<arith::MaxSIOp>(
              [&](auto op) { return printIntMinMax(*this, op, ">", false); })
          .Case<arith::MinUIOp>(
              [&](auto op) { return printIntMinMax(*this, op, "<", true); })
          .Case<arith::MaxUIOp>(
              [&](auto op) { return printIntMinMax(*this, op, ">", true); })
          // Math ops: general
          .Case<math::RsqrtOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Math ops: unary functions supported by Kokkos
          .Case<math::SqrtOp, math::AbsIOp, math::AbsFOp, math::ExpOp, math::Exp2Op, math::SinOp, math::CosOp, math::AtanOp, math::TanhOp, math::ErfOp, math::LogOp, math::Log2Op>(
              [&](auto op) { return printMathOperation(*this, op); })
          // Memref ops.
          .Case<memref::GlobalOp, memref::GetGlobalOp, memref::AllocOp,
                memref::AllocaOp, memref::StoreOp, memref::LoadOp, memref::AtomicRMWOp,
                memref::CopyOp, memref::SubViewOp, memref::ReshapeOp,
                memref::CastOp, memref::DeallocOp, memref::DimOp,
                memref::ReinterpretCastOp, memref::ExtractStridedMetadataOp,
                memref::ExtractAlignedPointerAsIndexOp>(
              [&](auto op) { return printOperation(*this, op); })
          // EmitC ops.
          .Case<emitc::CallOp, emitc::CallOpaqueOp>(
              [&](auto op) { return printOperation(*this, op); })
          // LLVM ops.
          .Case<LLVM::ZeroOp, LLVM::ExtractValueOp, LLVM::InsertValueOp, LLVM::UndefOp, LLVM::PoisonOp,
                LLVM::IntToPtrOp, LLVM::PtrToIntOp, LLVM::GEPOp, LLVM::AtomicRMWOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Vector ops.
          .Case<vector::PrintOp, vector::BroadcastOp, vector::ExtractOp, vector::InsertOp,
                vector::FromElementsOp, vector::ToElementsOp, vector::ReductionOp,
                vector::ShuffleOp, vector::FMAOp, vector::StepOp, vector::CreateMaskOp,
                vector::ConstantMaskOp, vector::LoadOp, vector::StoreOp, vector::MaskedLoadOp,
                vector::MaskedStoreOp, vector::GatherOp, vector::ScatterOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Other operations are unknown/unsupported.
          .Default([&](Operation *) -> LogicalResult {
            // Scalar math functions without a dedicated printer
            if (isa_and_nonnull<math::MathDialect>(op.getDialect()))
              return printScalarMathFunction(*this, op);
            return op.emitOpError("Kokkos emitter doesn't know how to output op of this type");
          });

  if (failed(status))
    return failure();
  if(!skipPrint) {
    *this << (trailingSemicolon ? ";\n" : "\n");
    // If op produced any DualView typed memrefs,
    // declare variables for its host and device views 
    for(auto result : op.getResults()) {
      if(auto memrefType = dyn_cast<MemRefType>(result.getType())) {
        if(kokkos::getMemSpace(result, emittingTeamLevel()) == kokkos::MemorySpace::DualView) {
          if(skipPrint || !trailingSemicolon) {
            return op.emitOpError("op produced at least one DualView, but op was emitted in a context where we can't declare v_d and v_h views");
          }
          declareDeviceHostViews(result);
        }
      }
    }
  }
  return success();
}

LogicalResult KokkosCppEmitter::emitInitAndFinalize(bool finalizeKokkos = true)
{

  // Declare the init/finalize in decl file
  selectDeclCppStream();
  *this << "extern \"C\" void lapis_initialize();\n";
  *this << "extern \"C\" void lapis_finalize();\n";
  if(!emittingTeamLevel()) {
    *this << "extern \"C\" void getHostData(StridedMemRefTypeBase* out, LAPIS::PythonParameterBase* in);\n";
    *this << "extern \"C\" void freeDualView(LAPIS::DualViewBase* handle);\n";
  }
  selectMainCppStream();
  *this << "extern \"C\" void lapis_initialize()\n";
  *this << "{\n";
  indent();
  if(!emittingTeamLevel()) {
      *this << "if (!Kokkos::is_initialized()) Kokkos::initialize();\n";
  }
  //For each global view, that is not unused:
  // - allocate it
  // - if there is initializing data, copy into it. Otherwise leave uninitialized.
  for(auto& op : globalViews)
  {
    auto maybeValue = op.getInitialValue();
    MemRefType type = op.getType();
    auto space = kokkos::getMemSpace(op, emittingTeamLevel());
    *this << "{\n";
    indent();
    if(maybeValue) {
      // We've already declared a global, mutable buffer with the initial data.
      // The host representation of op can be an unmanaged view of this buffer, since
      // we use LayoutRight for all views and the initial buffers are also LayoutRight.
      //
      // Only the device representation (if any) needs to be allocated now.
      if(space == kokkos::MemorySpace::Host) {
        *this << op.getSymName() << " = ";
        if (failed(emitMemrefType(op.getLoc(), type, kokkos::MemorySpace::Host)))
          return failure();
        *this << "(" << op.getSymName() << "_initial);\n";
      }
      else if(space == kokkos::MemorySpace::DualView) {
        if (failed(emitMemrefType(op.getLoc(), type, kokkos::MemorySpace::Host)))
          return failure();
        *this << op.getSymName() << "_host(" << op.getSymName() << "_initial);\n";
        // Use the DualView constructor that takes a HostView.
        *this << op.getSymName() << " = ";
        if (failed(emitMemrefType(op.getLoc(), type, kokkos::MemorySpace::DualView)))
          return failure();
        *this << "(" << op.getSymName() << "_host);\n";
        // And sync it to device upfront
        *this << op.getSymName() << ".syncDevice();\n";
      }
      else if(space == kokkos::MemorySpace::Device) {
        // Create temporary unmanaged host view, and copy to a new device view.
        if (failed(emitMemrefType(op.getLoc(), type, kokkos::MemorySpace::Host)))
          return failure();
        *this << op.getSymName() << "_host(" << op.getSymName() << "_initial);\n";
        *this << op.getSymName() << " = ";
        if (failed(emitMemrefType(op.getLoc(), type, kokkos::MemorySpace::Device)))
          return failure();
        *this << "(Kokkos::view_alloc(Kokkos::WithoutInitializing, \"" << op.getSymName() << "\"));\n";
        *this << "Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), " << op.getSymName() << ", " << op.getSymName() << "_host);\n";
      }
    }
    else {
      // No initial data provided. Just allocate the view.
      *this << op.getSymName() << " = ";
      if(space == kokkos::MemorySpace::DualView) {
        *this << "(" << op.getSymName() << ")\n";
      }
      else {
        *this << "(Kokkos::view_alloc(Kokkos::WithoutInitializing, \"" << op.getSymName() << "\"));\n";
      }
    }
    unindent();
    *this << "}\n";
  }
  unindent();
  *this << "}\n\n";
  *this << "extern \"C\" void lapis_finalize()\n";
  *this << "{\n";
  indent();
  // Free all global views
  for(auto& op : globalViews)
  {
    auto space = kokkos::getMemSpace(op, emittingTeamLevel());
    if(space == kokkos::MemorySpace::DualView) {
      *this << op.getSymName() << ".deallocate();\n";
    }
    else {
      *this << op.getSymName() << " = ";
      if(failed(emitMemrefType(op.getLoc(), op.getType(), space)))
        return failure();
      *this << "();\n";
    }
  }

  // Free views returned to Python
  if(finalizeKokkos) {
    *this << "Kokkos::finalize();\n";
  }
  this->unindent();
  *this << "}\n\n";

  if(!emittingTeamLevel()) {
    *this << "extern \"C\" void getHostData(StridedMemRefTypeBase* out, LAPIS::PythonParameterBase* in)\n";
    *this << "{\n";
    *this << "  assert(in->wrapper_type == LAPIS::PythonParameterBase::DUALVIEW_TYPE);\n";
    *this << "  in->view->toStridedMemRef(out);\n";
    *this << "}\n";
    *this << "\n";

    *this << "extern \"C\" void freeDualView(LAPIS::DualViewBase* handle)\n";
    *this << "{\n";
    *this << "  delete handle;\n";
    *this << "}\n";
    *this << "\n";
  }

  return success();
}

void KokkosCppEmitter::emitCppBoilerplate()
{
  // To edit the boilerplate to include in LAPIS generated programs:
  // - edit LAPISSupport.hpp (in this directory)
  // - run updateLAPISSupport.sh (turn the header into a C++ string literal)
  //
  // Note that this #include is in the emitter itself, and not in the emitted C++ file,
  // so LAPISSupportFormatted.hpp is not a dependency of emitted code.
  *this <<
    #include "LAPISSupportFormatted.hpp"
    ;
}

void KokkosCppEmitter::emitPythonBoilerplate()
{
  *py_os << "import atexit\n";
  *py_os << "import ctypes\n";
  *py_os << "import enum\n";
  *py_os << "import functools\n";
  *py_os << "import os.path\n";
  *py_os << "import sys\n";
  *py_os << "import types\n";
  *py_os << "import weakref\n";
  *py_os << "\n";
  *py_os << "import numpy\n";
  *py_os << "from mlir import runtime as rt\n";
  *py_os << "import os.path\n";
  *py_os << "\n";
  *py_os << "dirpath = os.path.dirname(os.path.abspath(__file__))\n";
  *py_os << "modname = __name__.rsplit('.', 1)[-1]\n";
  *py_os << "modpath = os.path.join(dirpath, \"build\", f\"lib{modname}_module.so\")\n";
  *py_os << "if not os.path.isfile(modpath):\n";
  *py_os << "  modpath = os.path.join(dirpath, \"build\", f\"lib{modname}_module.dylib\")\n";
  *py_os << "libHandle = ctypes.CDLL(modpath)\n";
  *py_os << "libHandle.lapis_initialize()\n";
  *py_os << "\n";
  *py_os << "class ParameterWrapperType(enum.Enum):\n";
  *py_os << "  EMPTY_TYPE = 0\n";
  *py_os << "  STRIDED_MEMREF_TYPE = 1\n";
  *py_os << "  DUALVIEW_TYPE = 2\n";
  *py_os << "\n";
  *py_os << "class ParameterWrapper(ctypes.Structure):\n";
  *py_os << "  _fields_ = [\n";
  *py_os << "    ('wrapper_type', ctypes.c_int32),\n";
  *py_os << "    ('rank', ctypes.c_int32),\n";
  *py_os << "    ('ptr', ctypes.c_void_p),\n";
  *py_os << "  ]\n";
  *py_os << "\n";
  *py_os << "  _needs_dealloc = weakref.WeakSet()\n";
  *py_os << "\n";
  *py_os << "  @classmethod\n";
  *py_os << "  def build(cls, wrapper_type, ptr, dtype, rank, base=None):\n";
  *py_os << "    ret = cls()\n";
  *py_os << "    ret.wrapper_type = wrapper_type.value\n";
  *py_os << "    ret.ptr = ctypes.cast(ptr, ctypes.c_void_p)\n";
  *py_os << "    ret.rank = rank\n";
  *py_os << "    cls._needs_dealloc.add(ret)\n";
  *py_os << "    ret.base = base #ties lifespan of base to this object\n";
  *py_os << "    ret._ctype = numpy.ctypeslib.as_ctypes_type(dtype)\n";
  *py_os << "    return ret\n";
  *py_os << "\n";
  *py_os << "  @classmethod\n";
  *py_os << "  def empty(cls, dtype, rank=0):\n";
  *py_os << "    ret = cls()\n";
  *py_os << "    ret.wrapper_type = ParameterWrapperType.EMPTY_TYPE.value\n";
  *py_os << "    ret.ptr = ctypes.c_void_p(0)\n";
  *py_os << "    ret.rank = rank\n";
  *py_os << "    cls._needs_dealloc.add(ret)\n";
  *py_os << "    ret._ctype = numpy.ctypeslib.as_ctypes_type(dtype)\n";
  *py_os << "    return ret\n";
  *py_os << "\n";
  *py_os << "  def asmemref(self):\n";
  *py_os << "    ret_type = rt.make_nd_memref_descriptor(self.rank, self._ctype)\n";
  *py_os << "    if self.wrapper_type == ParameterWrapperType.STRIDED_MEMREF_TYPE.value:\n";
  *py_os << "      ret = ctypes.cast(self.ptr, ctypes.POINTER(ret_type)).contents\n";
  *py_os << "    elif self.wrapper_type == ParameterWrapperType.DUALVIEW_TYPE.value:\n";
  *py_os << "      ret = ret_type()\n";
  *py_os << "      libHandle.getHostData(ctypes.pointer(ret), ctypes.pointer(self))\n";
  *py_os << "    ret.base = self # ties lifespan of this object to strided memref ret\n";
  *py_os << "    return ret\n";
  *py_os << "\n";
  *py_os << "  def asctypes(self):\n";
  *py_os << "    smr = self.asmemref()\n";
  *py_os << "    size = sum((size-1) for size in smr.shape) + smr.offset\n";
  *py_os << "    buffer_type = self._ctype * size\n";
  *py_os << "    ret = ctypes.cast(smr.aligned, ctypes.POINTER(buffer_type)).contents\n";
  *py_os << "    ret.base = self # ties lifespan of this object to ctypes array ret\n";
  *py_os << "    return ret\n";
  *py_os << "\n";
  *py_os << "  def asnumpy(self):\n";
  *py_os << "    smr = self.asmemref()\n";
  *py_os << "    carray = self.asctypes()\n";
  *py_os << "    # numpy ties lifespan of carray to numpy arrays created by frombuffer\n";
  *py_os << "    obj = numpy.frombuffer(carray, dtype=self._ctype, offset=smr.offset * ctypes.sizeof(self._ctype))\n";
  *py_os << "    ret = numpy.lib.stride_tricks.as_strided(\n";
  *py_os << "      obj[smr.offset:],\n";
  *py_os << "      shape=numpy.ctypeslib.as_array(smr.shape),\n";
  *py_os << "      strides=numpy.ctypeslib.as_array(smr.strides) * obj.itemsize\n";
  *py_os << "    )\n";
  *py_os << "    return ret\n";
  *py_os << "\n";
  *py_os << "  def __hash__(self):\n";
  *py_os << "    return id(self)\n";
  *py_os << "\n";
  *py_os << "  def _dealloc(self):\n";
  *py_os << "    if self.wrapper_type == ParameterWrapperType.DUALVIEW_TYPE.value:\n";
  *py_os << "      libHandle.freeDualView(ctypes.c_void_p(self.ptr))\n";
  *py_os << "      self.wrapper_type = ParameterWrapperType.EMPTY_TYPE.value\n";
  *py_os << "      self.ptr = ctypes.c_void_p()\n";
  *py_os << "      self.rank = 0\n";
  *py_os << "\n";
  *py_os << "  def __del__(self):\n";
  *py_os << "    self._dealloc()\n";
  *py_os << "\n";
  *py_os << "def finalize():\n";
  *py_os << "  for ref in ParameterWrapper._needs_dealloc:\n";
  *py_os << "    ref._dealloc()\n";
  *py_os << "  libHandle.lapis_finalize()\n";
  *py_os << "atexit.register(finalize)\n";
  *py_os << "\n";
  *py_os << "def wrap_array_parameter(param, dtype):\n";
  *py_os << "  if isinstance(param, numpy.ndarray):\n";
  *py_os << "    param = numpy.require(param, dtype=dtype, requirements=['C'])\n";
  *py_os << "    ptr = ctypes.pointer(rt.get_ranked_memref_descriptor(param))\n";
  *py_os << "    return ParameterWrapper.build(ParameterWrapperType.STRIDED_MEMREF_TYPE, ptr, dtype, param.ndim, base=param)\n";
  *py_os << "  elif str(type(param)) == \"<class 'torch.Tensor'>\": # Compare type string to avoid importing torch unnecessarily\n";
  *py_os << "    if param.device.type == 'cpu':\n";
  *py_os << "      return wrap_array_parameter(param.numpy(), dtype)\n";
  *py_os << "    else:\n";
  *py_os << "      # TODO: Do we want to allow direct references to toch managed GPU memory?\n";
  *py_os << "      return wrap_array_parameter(param.cpu().numpy(), dtype)\n";
  *py_os << "  elif isinstance(param, (list, tuple)):\n";
  *py_os << "    return wrap_array_parameter(numpy.asarray(param, dtype=dtype), dtype)\n";
  *py_os << "  else:\n";
  *py_os << "    return param\n";
  *py_os << "\n";
  // A memref of vectors (e.g. memref<?xvector<4xf64>>) is represented in Python as an array
  // with an extra trailing dimension, whose extent is the vector width.
  *py_os << "def wrap_simd_array_parameter(param, dtype, width, align):\n";
  *py_os << "  if isinstance(param, ParameterWrapper):\n";
  *py_os << "    return param\n";
  *py_os << "  if str(type(param)) == \"<class 'torch.Tensor'>\":\n";
  *py_os << "    param = param.cpu().numpy()\n";
  *py_os << "  if not isinstance(param, numpy.ndarray):\n";
  *py_os << "    param = numpy.asarray(param, dtype=dtype)\n";
  *py_os << "  arr = numpy.require(param, dtype=dtype, requirements=['C'])\n";
  *py_os << "  if arr.ndim < 1 or arr.shape[-1] != width:\n";
  *py_os << "    raise ValueError(f'Expected an array whose last dimension is the SIMD width ({width}), but shape is {arr.shape}')\n";
  *py_os << "  orig = None\n";
  *py_os << "  if arr.ctypes.data % align != 0:\n";
  *py_os << "    # SIMD types can require more alignment than numpy provides.\n";
  *py_os << "    # Use an aligned copy, which is copied back after the call.\n";
  *py_os << "    buf = numpy.empty(arr.nbytes + align, dtype=numpy.uint8)\n";
  *py_os << "    offset = (-buf.ctypes.data) % align\n";
  *py_os << "    aligned = buf[offset:offset + arr.nbytes].view(dtype).reshape(arr.shape)\n";
  *py_os << "    aligned[...] = arr\n";
  *py_os << "    orig = arr\n";
  *py_os << "    arr = aligned\n";
  *py_os << "  rank = arr.ndim - 1\n";
  *py_os << "  ctype = numpy.ctypeslib.as_ctypes_type(dtype)\n";
  *py_os << "  if rank == 0:\n";
  *py_os << "    desc = rt.make_zero_d_memref_descriptor(ctype)()\n";
  *py_os << "  else:\n";
  *py_os << "    desc = rt.make_nd_memref_descriptor(rank, ctype)()\n";
  *py_os << "    for i in range(rank):\n";
  *py_os << "      desc.shape[i] = arr.shape[i]\n";
  *py_os << "      desc.strides[i] = arr.strides[i] // (arr.itemsize * width)\n";
  *py_os << "  desc.allocated = arr.ctypes.data\n";
  *py_os << "  desc.aligned = arr.ctypes.data_as(ctypes.POINTER(ctype))\n";
  *py_os << "  desc.offset = 0\n";
  *py_os << "  ret = ParameterWrapper.build(ParameterWrapperType.STRIDED_MEMREF_TYPE, ctypes.pointer(desc), dtype, rank, base=(arr, desc))\n";
  *py_os << "  ret.simd_copy_back = None if orig is None else (orig, arr)\n";
  *py_os << "  return ret\n";
  *py_os << "\n";
  *py_os << "def finish_simd_array_parameter(param):\n";
  *py_os << "  copy_back = getattr(param, 'simd_copy_back', None)\n";
  *py_os << "  if copy_back is not None:\n";
  *py_os << "    copy_back[0][...] = copy_back[1]\n";
  *py_os << "\n";
  // A vector (e.g. vector<4xf64>) is represented in Python as a 1-D array.
  *py_os << "def wrap_simd_parameter(param, dtype, width):\n";
  *py_os << "  if str(type(param)) == \"<class 'torch.Tensor'>\":\n";
  *py_os << "    param = param.cpu().numpy()\n";
  *py_os << "  arr = numpy.require(numpy.asarray(param, dtype=dtype).reshape(-1), dtype=dtype, requirements=['C'])\n";
  *py_os << "  if arr.size != width:\n";
  *py_os << "    raise ValueError(f'Expected {width} values for a SIMD vector, but got {arr.size}')\n";
  *py_os << "  return arr\n";
  *py_os << "\n";

}

LogicalResult KokkosCppEmitter::emitType(Location loc, Type type, bool forSparseRuntime) {
  if (auto iType = dyn_cast<IntegerType>(type)) {
    switch (iType.getWidth()) {
    case 1:
      return (*this << "bool"), success();
    case 8:
    case 16:
    case 32:
    case 64:
      if (shouldMapToUnsigned(iType.getSignedness()))
        return (*this << "uint" << iType.getWidth() << "_t"), success();
      else
        return (*this << "int" << iType.getWidth() << "_t"), success();
    default:
      return emitError(loc, "cannot emit integer type ") << type;
    }
  }
  if (auto fType = dyn_cast<FloatType>(type)) {
    switch (fType.getWidth()) {
    case 32:
      return (*this << "float"), success();
    case 64:
      return (*this << "double"), success();
    default:
      return emitError(loc, "cannot emit float type ") << type;
    }
  }
  if (auto iType = dyn_cast<IndexType>(type))
    return (*this << "size_t"), success();
  if (auto tType = dyn_cast<TensorType>(type)) {
    return emitError(loc, "cannot directly emit tensor type, should be lowered to memref");
  }
  if (auto tType = dyn_cast<TupleType>(type))
    return emitTupleType(loc, tType.getTypes());
  if (auto mrType = dyn_cast<MemRefType>(type)) {
    if (forSparseRuntime) {
      *this << "StridedMemRefType<";
      if (failed(emitType(loc, mrType.getElementType())))
        return failure();
      *this << ", " << mrType.getShape().size() << ">";
    }
    else {
      // Default to host space for these declarations.
      return emitMemrefType(loc, mrType, kokkos::MemorySpace::Host);
    }
    return success();
  }
  if (auto mrType = dyn_cast<UnrankedMemRefType>(type)) {
    return emitMemrefType(loc, mrType, kokkos::MemorySpace::Host);
  }
  if (auto pType = dyn_cast<LLVM::LLVMPointerType>(type)) {
    // LLVMPointerType is untyped
    *this << "void*";
    return success();
  }
  if (auto structType = dyn_cast<LLVM::LLVMStructType>(type)) {
    ensureTypeDeclared(loc, structType);
    *this << structTypes[structType];
    return success();
  }
  if (auto llvmArrayType = dyn_cast<LLVM::LLVMArrayType>(type)) {
    *this << "std::array<";
    if(failed(emitType(loc, llvmArrayType.getElementType(), false)))
      return failure();
    *this << ", " << llvmArrayType.getNumElements() << ">";
    return success();
  }
  if (auto vType = dyn_cast<VectorType>(type))
    return emitVectorType(loc, vType);
  return emitError(loc, "cannot emit type ") << type << "\n";
}

LogicalResult KokkosCppEmitter::emitTypes(Location loc, ArrayRef<Type> types, bool forSparseRuntime) {
  switch (types.size()) {
  case 0:
    *this << "void";
    return success();
  case 1:
    return emitType(loc, types.front(), forSparseRuntime);
  default:
    return emitTupleType(loc, types);
  }
}

void KokkosCppEmitter::ensureTypeDeclared(Location loc, Type t)
{
  // Recursively make sure t is declared in the C++ file.
  // If t is a:
  // - LLVMStructType -> make sure all members are declared, then declare the struct
  // - LLVMArrayType -> make sure element type declared
  // - MemRefType -> make sure element type declared
  // - Other -> primitive, nothing to do
  if(auto structType = dyn_cast<LLVM::LLVMStructType>(t)) {
    if(structTypes.contains(structType)) return;
    // Type is not registered yet - declare it
    for(auto memberType : structType.getBody())
      ensureTypeDeclared(loc, memberType);
    // Generate a unique name for the struct
    std::string name = "Struct" + std::to_string(structCount++);
    // Struct declarations go in the decl stream, which precedes the rest of the module
    selectDeclCppStream();
    *this << "struct " << name << " {\n";
    indent();
    // Define both default constructor and simple constructor taking all elements
    *this << name << "() = default;\n";
    *this << name << "(";
    int memIdx = 0;
    for(auto mem : structType.getBody()) {
      if(memIdx)
        *this << ", ";
      *this << "const ";
      (void) emitType(loc, mem, false);
      *this << "& m" << memIdx << "_";
      memIdx++;
    }
    *this << ")\n";
    *this << ": ";
    for(size_t i = 0; i < structType.getBody().size(); i++) {
      if(i)
        *this << ", ";
      *this << "m" << i << "(m" << i << "_)";
    }
    *this << " {}\n";
    memIdx = 0;
    for(auto mem : structType.getBody()) {
      (void) emitType(loc, mem, false);
      *this << " m" << memIdx << ";\n";
      memIdx++;
    }
    unindent();
    *this << "};\n";
    // Switch back to the default stream
    selectMainCppStream();
    // Register the type's name for future uses
    structTypes[structType] = name;
  }
  else if(auto arrayType = dyn_cast<LLVM::LLVMArrayType>(t)) {
    ensureTypeDeclared(loc, arrayType.getElementType());
  }
  else if (auto memrefType = dyn_cast<MemRefType>(t)) {
    ensureTypeDeclared(loc, memrefType.getElementType());
  }

  // Switch back to the main stream
  selectMainCppStream();
}

LogicalResult KokkosCppEmitter::emitFuncResultTypes(Location loc, ArrayRef<Type> types) {
  auto emitOneType =
    [&](Type type) {
      if (auto mrType = dyn_cast<MemRefType>(type)) {
        if(failed(emitMemrefType(loc, mrType, kokkos::MemorySpace::DualView)))
          return failure();
      }
      else if (auto umrType = dyn_cast<UnrankedMemRefType>(type)) {
        if(failed(emitMemrefType(loc, umrType, kokkos::MemorySpace::DualView)))
          return failure();
      }
      else {
        if(failed(emitType(loc, type, false)))
          return failure();
      }
      return success();
    };

  if(types.size() == size_t(0)) {
    *this << "void";
    return success();
  }
  if(types.size() > 1)
    *this << "std::tuple<";
  if (failed(interleaveCommaWithError(types, ostream(), emitOneType)))
    return failure();
  if(types.size() > 1)
    *this << ">";
  return success();
}

LogicalResult KokkosCppEmitter::emitMemrefType(Location loc, MemRefType type, kokkos::MemorySpace space)
{
  if(space == kokkos::MemorySpace::DualView) {
    *this << "LAPIS::DualView<";
    if (failed(emitType(loc, type.getElementType())))
      return failure();
    for(auto extent : type.getShape()) {
      if(type.hasStaticShape()) {
          *this << '[' << extent << ']';
      }
      else {
          *this << '*';
      }
    }
    *this << ", Kokkos::LayoutRight>";
  }
  else {
    *this << "Kokkos::View<";
    if (failed(emitType(loc, type.getElementType())))
      return failure();
    for(auto extent : type.getShape()) {
      if(type.hasStaticShape()) {
          *this << '[' << extent << ']';
      }
      else {
          *this << '*';
      }
    }
    *this << ", Kokkos::LayoutRight, ";
    if(space == kokkos::MemorySpace::Device)
      *this << "Kokkos::DefaultExecutionSpace";
    else if(space == kokkos::MemorySpace::Host)
      *this << "Kokkos::DefaultHostExecutionSpace";
    else if(space == kokkos::MemorySpace::Scratch)
      *this << "Kokkos::AnonymousSpace";
    else
      return failure();
    *this << ">";
  }
  return success();
}

LogicalResult KokkosCppEmitter::emitMemrefType(Location loc, UnrankedMemRefType type, kokkos::MemorySpace space)
{
  if(space == kokkos::MemorySpace::DualView) {
    *this << "LAPIS::DualView<";
    if (failed(emitType(loc, type.getElementType())))
      return failure();
    *this << "*, Kokkos::LayoutRight>";
  }
  else {
    *this << "Kokkos::View<";
    if (failed(emitType(loc, type.getElementType())))
      return failure();
    *this << "*, Kokkos::LayoutRight, ";
    if(space == kokkos::MemorySpace::Device)
      *this << "Kokkos::DefaultExecutionSpace";
    else if(space == kokkos::MemorySpace::Host)
      *this << "Kokkos::DefaultHostExecutionSpace";
    else if(space == kokkos::MemorySpace::Scratch)
      *this << "Kokkos::AnonymousSpace";
    else
      return failure();
    *this << ">";
  }
  return success();
}

LogicalResult KokkosCppEmitter::emitScratchMemrefType(Location loc, MemRefType type)
{
  if(!type.hasStaticShape()) {
    // This invariant is already enforced by the memref-to-kokkos-scratch pass,
    // but check here just to be safe
    llvm::errs() << "Cannot emit memref type as scratch space View since it does not have static shape.\n";
    return failure();
  }
  *this << "Kokkos::View<";
  if (failed(emitType(loc, type.getElementType())))
    return failure();
  for(auto extent : type.getShape())
    *this << '[' << extent << ']';
  *this << ", Kokkos::LayoutRight, Kokkos::AnonymousSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>";
  return success();
}

LogicalResult KokkosCppEmitter::emitStridedMemrefType(Location loc, MemRefType type, kokkos::MemorySpace space)
{
  if(space == kokkos::MemorySpace::DualView) {
    *this << "LAPIS::DualView<";
    if (failed(emitType(loc, type.getElementType())))
      return failure();
    for(auto extent : type.getShape()) {
      if(type.hasStaticShape()) {
          *this << '[' << extent << ']';
      }
      else {
          *this << '*';
      }
    }
    *this << ", Kokkos::LayoutStride>";
  }
  else {
    *this << "Kokkos::View<";
    if (failed(emitType(loc, type.getElementType())))
      return failure();
    for(auto extent : type.getShape()) {
      if(type.hasStaticShape()) {
          *this << '[' << extent << ']';
      }
      else {
          *this << '*';
      }
    }
    *this << ", Kokkos::LayoutStride, ";
    if(space == kokkos::MemorySpace::Device)
      *this << "Kokkos::DefaultExecutionSpace";
    else if(space == kokkos::MemorySpace::Host)
      *this << "Kokkos::DefaultHostExecutionSpace";
    else if(space == kokkos::MemorySpace::Scratch)
      *this << "Kokkos::AnonymousSpace";
    else
      return failure();
    *this << ">";
  }
  return success();
}

LogicalResult KokkosCppEmitter::emitTupleType(Location loc, ArrayRef<Type> types) {
  *this << "LAPIS::tuple<";
  if (failed(interleaveCommaWithError(
          types, os, [&](Type type) { return emitType(loc, type); })))
    return failure();
  *this << ">";
  return success();
}

inline void pauseForDebugger()
{
#ifdef __unix__
  std::cout << "Starting Kokkos emitter on process " << getpid() << '\n';
  std::cout << "Optionally attach debugger now, then press <Enter> to continue: ";
  std::cin.get();
#else
  std::cerr << "Can't pause for debugging on non-POSIX system\n";
#endif
}

//Version for when we are just emitting C++
LogicalResult kokkos::translateToKokkosCpp(Operation *op, raw_ostream* os, raw_ostream* header_os, llvm::StringRef header_path, kokkos::SimdBackend simdBackend) {
  //Uncomment to pause so you can attach debugger
  //pauseForDebugger();
  std::string cppDeclBuffer;
  std::string cppBuffer;
  llvm::raw_string_ostream cppDeclStream(cppDeclBuffer);
  llvm::raw_string_ostream cppStream(cppBuffer);
  KokkosCppEmitter emitter(cppDeclStream, cppStream, false);
  emitter.setSimdBackend(simdBackend);
  emitter.selectDeclCppStream();
  emitter.emitCppBoilerplate();
  if (emitter.analyzeVectorTypes(op))
    emitter.emitSimdBoilerplate();
  emitter.selectMainCppStream();
  //Emit the actual module (global variables and functions)
  if(failed(emitter.emitOperation(*op, /*trailingSemicolon=*/false)))
    return failure();
  // Emit the init and finalize function definitions.
  if (failed(emitter.emitInitAndFinalize()))
    return failure();
  // If we were given a C++ header path, put the declarations there.
  // Otherwise, they can go at the top of the main C++ file.
  if(header_os) {
    *header_os << "#ifndef LAPIS_MODULE_H\n";
    *header_os << "#define LAPIS_MODULE_H\n";
    *header_os << cppDeclBuffer;
    *header_os << "#endif\n";
    *os << "#include \"" << header_path << "\"\n";
    *os << cppBuffer;
  }
  else {
    *os << cppDeclBuffer << cppBuffer;
  }
  return success();
}

//Version for when we are emitting both C++ and Python wrappers
LogicalResult kokkos::translateToKokkosCpp(Operation *op, raw_ostream* os, raw_ostream* header_os, llvm::StringRef header_path, raw_ostream* py_os, bool isLastKernel, kokkos::SimdBackend simdBackend) {
  //Uncomment to pause so you can attach debugger
  //pauseForDebugger();
  std::string cppDeclBuffer;
  std::string cppBuffer;
  llvm::raw_string_ostream cppDeclStream(cppDeclBuffer);
  llvm::raw_string_ostream cppStream(cppBuffer);
  KokkosCppEmitter emitter(cppDeclStream, cppStream, *py_os);
  //Emit the C++ boilerplate to decl stream
  emitter.setSimdBackend(simdBackend);
  emitter.selectDeclCppStream();
  emitter.emitCppBoilerplate();
  if (emitter.analyzeVectorTypes(op))
    emitter.emitSimdBoilerplate();
  emitter.selectMainCppStream();
  //Emit the ctypes boilerplate to py_os first - function wrappers need to come after this.
  emitter.emitPythonBoilerplate();
  //Global preamble.
  //Emit the actual module (global variables and functions)
  if(failed(emitter.emitOperation(*op, /*trailingSemicolon=*/false)))
    return failure();
  //Emit the init and finalize function definitions.
  if(failed(emitter.emitInitAndFinalize(isLastKernel)))
    return failure();
  // If we were given a C++ header path, put the declarations there.
  // Otherwise, they can go at the top of the main C++ file.
  if(header_os) {
    *header_os << "#ifndef LAPIS_MODULE_H\n";
    *header_os << "#define LAPIS_MODULE_H\n";
    *header_os << cppDeclBuffer;
    *header_os << "#endif\n";
    *os << "#include \"" << header_path << "\"\n";
    *os << cppBuffer;
  }
  else {
    *os << cppDeclBuffer << cppBuffer;
  }
  return success();
}

LogicalResult kokkos::translateToKokkosCppTeamLevel(Operation *op, raw_ostream* os, raw_ostream* header_os, llvm::StringRef header_path, kokkos::SimdBackend simdBackend) {
  //Uncomment to pause so you can attach debugger
  //pauseForDebugger();
  std::string cppDeclBuffer;
  std::string cppBuffer;
  llvm::raw_string_ostream cppDeclStream(cppDeclBuffer);
  llvm::raw_string_ostream cppStream(cppBuffer);
  KokkosCppEmitter emitter(cppDeclStream, cppStream, true);
  emitter.setSimdBackend(simdBackend);
  emitter.selectDeclCppStream();
  // Do not need any boilerplate except this
  emitter << "#include <Kokkos_Core.hpp>\n";
  if (emitter.analyzeVectorTypes(op))
    emitter.emitSimdBoilerplate();
  emitter.selectMainCppStream();
  //Emit the actual module (global variables and functions)
  if(failed(emitter.emitOperation(*op, /*trailingSemicolon=*/false)))
    return failure();
  // Emit the init and finalize function definitions.
  if (failed(emitter.emitInitAndFinalize(false)))
    return failure();
  if(!header_os) {
    llvm::errs() << "kokkos::translateToKokkosCppTeamLevel: header_os must not be null.\n";
    return failure();
  }
  *header_os << "#ifndef LAPIS_MODULE_H\n";
  *header_os << "#define LAPIS_MODULE_H\n";
  *header_os << cppDeclBuffer;
  *header_os << "#endif\n";
  *os << "#include \"" << header_path << "\"\n";
  *os << cppBuffer;
  return success();
}

