// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2025 The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include "main.h"
#include <Eigen/SparseCore>
#include <type_traits>
#include <utility>

template <typename...>
using void_t = void;

template <typename T>
using remove_cvref_t = std::remove_cv_t<std::remove_reference_t<T>>;

template <typename T>
using coeff_ref_2_assignment_expr =
    decltype(std::declval<T&>().coeffRef(Index(0), Index(0)) = typename remove_cvref_t<T>::Scalar());

template <typename T>
using coeffs_element_assignment_expr = decltype(std::declval<T&>().coeffs()[0] = typename remove_cvref_t<T>::Scalar());

template <typename T>
using sort_inner_indices_0_expr = decltype(std::declval<T&>().sortInnerIndices());

template <typename T>
using sort_inner_indices_2_expr = decltype(std::declval<T&>().sortInnerIndices(Index(0), Index(0)));

template <typename T>
using rank_update_1_expr =
    decltype(std::declval<T&>().rankUpdate(std::declval<const SparseMatrix<typename remove_cvref_t<T>::Scalar>&>()));

template <typename T>
using value_ptr_expr = decltype(std::declval<T&>().valuePtr());

template <typename T>
using inner_index_ptr_expr = decltype(std::declval<T&>().innerIndexPtr());

template <typename T>
using outer_index_ptr_expr = decltype(std::declval<T&>().outerIndexPtr());

template <typename T>
using inner_non_zero_ptr_expr = decltype(std::declval<T&>().innerNonZeroPtr());

template <typename T>
using selfadjoint_product_assignment_expr =
    decltype(std::declval<T&>() =
                 std::declval<const SparseSymmetricPermutationProduct<typename remove_cvref_t<T>::MatrixTypeNested_,
                                                                      remove_cvref_t<T>::Mode>&>());

template <typename T>
using linear_sparse_block_coeff_ref_assignment_expr =
    decltype(std::declval<T&>().coeffRef(Index(0)) = typename remove_cvref_t<T>::Scalar());

template <typename T, template <typename> class Expression, typename = void>
struct has_detected_expression : std::false_type {};

template <typename T, template <typename> class Expression>
struct has_detected_expression<T, Expression, void_t<Expression<T>>> : std::true_type {};

template <typename WritableType, typename ConstType>
void check_lvalue_const_correctness() {
  static_assert((internal::traits<WritableType>::Flags & LvalueBit) == LvalueBit, "Writable type must keep LvalueBit");
  static_assert((internal::traits<ConstType>::Flags & LvalueBit) == 0, "Const type must not propagate LvalueBit");
  static_assert(internal::is_lvalue<WritableType>::value, "Writable type must be lvalue");
  static_assert(!internal::is_lvalue<ConstType>::value, "Const type must not be lvalue");
}

template <template <typename> class Expression, typename WritableType, typename ConstType>
void check_writable_api_const_correctness() {
  static_assert(has_detected_expression<WritableType, Expression>::value, "Writable type must expose the writable API");
  static_assert(!has_detected_expression<ConstType, Expression>::value, "Const type must not expose the writable API");
}

template <typename WritableType, typename ConstType>
void check_coeff_ref_const_correctness() {
  check_writable_api_const_correctness<coeff_ref_2_assignment_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_linear_sparse_block_coeff_ref_const_correctness() {
  check_writable_api_const_correctness<linear_sparse_block_coeff_ref_assignment_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_coeffs_const_correctness() {
  check_writable_api_const_correctness<coeffs_element_assignment_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_sort_inner_indices_const_correctness() {
  check_writable_api_const_correctness<sort_inner_indices_0_expr, WritableType, ConstType>();
  check_writable_api_const_correctness<sort_inner_indices_2_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_rank_update_const_correctness() {
  check_writable_api_const_correctness<rank_update_1_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_selfadjoint_product_assignment_const_correctness() {
  check_writable_api_const_correctness<selfadjoint_product_assignment_expr, WritableType, ConstType>();
}

template <template <typename> class PointerExpression, typename WritableType, typename ConstType,
          typename WritablePointer, typename ConstPointer>
void check_pointer_const_correctness() {
  static_assert(std::is_same<PointerExpression<WritableType>, WritablePointer>::value,
                "Writable pointer API must return mutable pointer");
  static_assert(std::is_same<PointerExpression<ConstType>, ConstPointer>::value,
                "Const pointer API must return const pointer");
}

template <typename WritableType, typename ConstType, typename Scalar, typename StorageIndex>
void check_sparse_compressed_storage_const_correctness() {
  check_pointer_const_correctness<value_ptr_expr, WritableType, ConstType, Scalar*, const Scalar*>();
  check_pointer_const_correctness<inner_index_ptr_expr, WritableType, ConstType, StorageIndex*, const StorageIndex*>();
  check_pointer_const_correctness<outer_index_ptr_expr, WritableType, ConstType, StorageIndex*, const StorageIndex*>();
  check_pointer_const_correctness<inner_non_zero_ptr_expr, WritableType, ConstType, StorageIndex*,
                                  const StorageIndex*>();
}

template <typename ConstructedType, typename... Args>
void check_constructible() {
  static_assert(std::is_constructible<ConstructedType, Args...>::value, "Constructor must stay available");
}

template <typename ConstructedType, typename... Args>
void check_not_constructible() {
  static_assert(!std::is_constructible<ConstructedType, Args...>::value, "Constructor must stay unavailable");
}

template <typename WritableType, typename ConstType>
void check_assignable_const_correctness() {
  using WritableExpressionType = remove_cvref_t<WritableType>;
  using ConstExpressionType = remove_cvref_t<ConstType>;
  static_assert(std::is_assignable<WritableExpressionType&, const WritableExpressionType&>::value,
                "Writable type must stay assignable");
  static_assert(!std::is_assignable<ConstExpressionType&, const WritableExpressionType&>::value,
                "Const type must not be assignable");
  static_assert(!std::is_assignable<ConstExpressionType&, const ConstExpressionType&>::value,
                "Const type must not be copy assignable");
}

template <typename WritableType, typename ConstType>
void check_lvalue_and_assignable_const_correctness() {
  check_lvalue_const_correctness<WritableType, ConstType>();
  check_assignable_const_correctness<WritableType, ConstType>();
}

template <typename WritableType, typename ConstType, typename Scalar, typename StorageIndex>
void check_sparse_compressed_coeff_ref_coeffs_and_sort_const_correctness() {
  check_sparse_compressed_storage_const_correctness<WritableType, ConstType, Scalar, StorageIndex>();
  check_coeff_ref_const_correctness<WritableType, ConstType>();
  check_coeffs_const_correctness<WritableType, ConstType>();
  check_sort_inner_indices_const_correctness<WritableType, ConstType>();
}

template <typename WritableType, typename ConstType, typename Scalar, typename StorageIndex>
void check_lvalue_sparse_compressed_coeffs_and_sort_const_correctness() {
  check_lvalue_const_correctness<WritableType, ConstType>();
  check_sparse_compressed_storage_const_correctness<WritableType, ConstType, Scalar, StorageIndex>();
  check_coeffs_const_correctness<WritableType, ConstType>();
  check_sort_inner_indices_const_correctness<WritableType, ConstType>();
}

template <typename MatrixType>
void check_sparse_symmetric_permutation_product_const_correctness() {
  using ProductType = SparseSymmetricPermutationProduct<MatrixType, Upper>;
  static_assert((internal::traits<ProductType>::Flags & LvalueBit) == 0,
                "Sparse symmetric permutation product must not propagate LvalueBit");
  static_assert(!internal::is_lvalue<ProductType>::value, "Sparse symmetric permutation product must not be lvalue");
}

template <typename PlainObjectType>
void check_ref_family_const_correctness() {
  using RefType = Ref<PlainObjectType>;
  using ConstRefType = Ref<const PlainObjectType>;
  using AlignedRefType = Ref<PlainObjectType, Aligned>;
  using ConstAlignedRefType = Ref<const PlainObjectType, Aligned>;

  check_lvalue_const_correctness<RefType, ConstRefType>();
  check_lvalue_const_correctness<AlignedRefType, ConstAlignedRefType>();
  check_constructible<RefType, PlainObjectType&>();
  check_not_constructible<RefType, const PlainObjectType&>();
  check_constructible<ConstRefType, PlainObjectType&>();
  check_constructible<ConstRefType, const PlainObjectType&>();
}

using SparseMapType = Map<SparseMatrix<float>>;
using ConstSparseMapType = Map<const SparseMatrix<float>>;
using SparseMatrixRefType = Ref<SparseMatrix<float>>;
using ConstSparseMatrixRefType = Ref<const SparseMatrix<float>>;
using SparseVectorRefType = Ref<SparseVector<float>>;
using ConstSparseVectorRefType = Ref<const SparseVector<float>>;
using SparseRowExprType = decltype(std::declval<SparseMatrix<float>&>().row(Index(0)));
using SparseColExprType = decltype(std::declval<SparseMatrix<float>&>().col(Index(0)));
using SparseSumExprType = decltype(std::declval<SparseMatrix<float>&>() + std::declval<SparseMatrix<float>&>());
using SparseMatrixBaseRefType = SparseMatrixBase<SparseMatrix<float>>&;

using SparseBlockMethodReturnType =
    decltype(std::declval<SparseMatrix<double>&>().block(Index(0), Index(0), Index(1), Index(1)));
using ConstSparseBlockMethodReturnType =
    decltype(std::declval<const SparseMatrix<double>&>().block(Index(0), Index(0), Index(1), Index(1)));
using SparseRowMajorBlockMethodReturnType =
    decltype(std::declval<SparseMatrix<double, RowMajor>&>().block(Index(0), Index(0), Index(1), Index(1)));
using ConstSparseRowMajorBlockMethodReturnType =
    decltype(std::declval<const SparseMatrix<double, RowMajor>&>().block(Index(0), Index(0), Index(1), Index(1)));

using SparseColMajorInnerVectorsType = decltype(std::declval<SparseMatrix<double>&>().innerVectors(Index(0), Index(1)));
using ConstSparseColMajorInnerVectorsType =
    decltype(std::declval<const SparseMatrix<double>&>().innerVectors(Index(0), Index(1)));
using SparseRowMajorInnerVectorsType =
    decltype(std::declval<SparseMatrix<double, RowMajor>&>().innerVectors(Index(0), Index(1)));
using ConstSparseRowMajorInnerVectorsType =
    decltype(std::declval<const SparseMatrix<double, RowMajor>&>().innerVectors(Index(0), Index(1)));

using SparseRowBlockType = decltype(std::declval<SparseMatrix<double>&>().row(Index(0)));
using ConstSparseRowBlockType = decltype(std::declval<const SparseMatrix<double>&>().row(Index(0)));
using SparseRowMajorColBlockType = decltype(std::declval<SparseMatrix<double, RowMajor>&>().col(Index(0)));
using ConstSparseRowMajorColBlockType = decltype(std::declval<const SparseMatrix<double, RowMajor>&>().col(Index(0)));

using SparseTransposeMethodReturnType = decltype(std::declval<SparseMatrix<float>&>().transpose());
using ConstSparseTransposeMethodReturnType = decltype(std::declval<const SparseMatrix<float>&>().transpose());

using SparseSelfAdjointMethodReturnType =
    decltype(std::declval<SparseMatrix<float>&>().template selfadjointView<Upper>());
using ConstSparseSelfAdjointMethodReturnType =
    decltype(std::declval<const SparseMatrix<float>&>().template selfadjointView<Upper>());
using SparseSelfAdjointRowMajorMethodReturnType =
    decltype(std::declval<SparseMatrix<double, RowMajor>&>().template selfadjointView<Upper>());
using ConstSparseSelfAdjointRowMajorMethodReturnType =
    decltype(std::declval<const SparseMatrix<double, RowMajor>&>().template selfadjointView<Upper>());

void check_sparse_map_family_examples() {
  using StorageIndex = SparseMatrix<float>::StorageIndex;
  check_lvalue_const_correctness<SparseMapType, ConstSparseMapType>();
  check_sparse_compressed_coeff_ref_coeffs_and_sort_const_correctness<SparseMapType, ConstSparseMapType, float,
                                                                      StorageIndex>();

  check_constructible<SparseMapType, Index, Index, Index, StorageIndex*, StorageIndex*, float*, StorageIndex*>();
  check_not_constructible<SparseMapType, Index, Index, Index, const StorageIndex*, const StorageIndex*, const float*,
                          const StorageIndex*>();
  check_constructible<ConstSparseMapType, Index, Index, Index, const StorageIndex*, const StorageIndex*, const float*,
                      const StorageIndex*>();
}

void check_sparse_ref_family_examples() {
  using MatrixStorageIndex = SparseMatrix<float>::StorageIndex;
  using VectorStorageIndex = SparseVector<float>::StorageIndex;
  check_ref_family_const_correctness<SparseMatrix<float>>();
  check_ref_family_const_correctness<SparseMatrix<double, RowMajor>>();
  check_ref_family_const_correctness<SparseVector<float>>();
  check_ref_family_const_correctness<SparseVector<double, RowMajor>>();

  check_sparse_compressed_coeff_ref_coeffs_and_sort_const_correctness<SparseMatrixRefType, ConstSparseMatrixRefType,
                                                                      float, MatrixStorageIndex>();

  check_sparse_compressed_coeff_ref_coeffs_and_sort_const_correctness<SparseVectorRefType, ConstSparseVectorRefType,
                                                                      float, VectorStorageIndex>();

  check_not_constructible<SparseMatrixRefType, SparseRowExprType>();
  check_constructible<SparseMatrixRefType, SparseColExprType>();
  check_not_constructible<SparseMatrixRefType, SparseSumExprType>();
  check_constructible<ConstSparseMatrixRefType, SparseSumExprType>();
  check_not_constructible<SparseMatrixRefType, SparseTransposeMethodReturnType>();
  check_constructible<SparseMatrixRefType, SparseMatrix<float>&>();
  check_not_constructible<SparseMatrixRefType, SparseMatrixBaseRefType>();
}

void check_sparse_block_family_examples() {
  using StorageIndex = SparseMatrix<double>::StorageIndex;
  check_lvalue_and_assignable_const_correctness<SparseBlockMethodReturnType, ConstSparseBlockMethodReturnType>();
  check_lvalue_and_assignable_const_correctness<SparseRowMajorBlockMethodReturnType,
                                                ConstSparseRowMajorBlockMethodReturnType>();
  check_coeff_ref_const_correctness<SparseBlockMethodReturnType, ConstSparseBlockMethodReturnType>();
  check_coeff_ref_const_correctness<SparseRowMajorBlockMethodReturnType, ConstSparseRowMajorBlockMethodReturnType>();

  check_lvalue_const_correctness<SparseColMajorInnerVectorsType, ConstSparseColMajorInnerVectorsType>();
  check_sparse_compressed_coeff_ref_coeffs_and_sort_const_correctness<
      SparseColMajorInnerVectorsType, ConstSparseColMajorInnerVectorsType, double, StorageIndex>();
  check_lvalue_const_correctness<SparseRowMajorInnerVectorsType, ConstSparseRowMajorInnerVectorsType>();
  check_sparse_compressed_coeff_ref_coeffs_and_sort_const_correctness<
      SparseRowMajorInnerVectorsType, ConstSparseRowMajorInnerVectorsType, double, StorageIndex>();

  check_lvalue_const_correctness<SparseRowBlockType, ConstSparseRowBlockType>();
  check_lvalue_const_correctness<SparseRowMajorColBlockType, ConstSparseRowMajorColBlockType>();
  check_linear_sparse_block_coeff_ref_const_correctness<SparseRowBlockType, ConstSparseRowBlockType>();
  check_linear_sparse_block_coeff_ref_const_correctness<SparseRowMajorColBlockType, ConstSparseRowMajorColBlockType>();
}

void check_sparse_transpose_family_examples() {
  using StorageIndex = SparseMatrix<float>::StorageIndex;
  check_lvalue_sparse_compressed_coeffs_and_sort_const_correctness<
      SparseTransposeMethodReturnType, ConstSparseTransposeMethodReturnType, float, StorageIndex>();
}

void check_sparse_selfadjoint_family_examples() {
  check_lvalue_and_assignable_const_correctness<SparseSelfAdjointMethodReturnType,
                                                ConstSparseSelfAdjointMethodReturnType>();
  check_lvalue_and_assignable_const_correctness<SparseSelfAdjointRowMajorMethodReturnType,
                                                ConstSparseSelfAdjointRowMajorMethodReturnType>();
  check_rank_update_const_correctness<SparseSelfAdjointMethodReturnType, ConstSparseSelfAdjointMethodReturnType>();
  check_rank_update_const_correctness<SparseSelfAdjointRowMajorMethodReturnType,
                                      ConstSparseSelfAdjointRowMajorMethodReturnType>();
  check_selfadjoint_product_assignment_const_correctness<SparseSelfAdjointMethodReturnType,
                                                         ConstSparseSelfAdjointMethodReturnType>();
  check_selfadjoint_product_assignment_const_correctness<SparseSelfAdjointRowMajorMethodReturnType,
                                                         ConstSparseSelfAdjointRowMajorMethodReturnType>();
  check_sparse_symmetric_permutation_product_const_correctness<SparseMatrix<float>>();
  check_sparse_symmetric_permutation_product_const_correctness<SparseMatrix<double, RowMajor>>();
}

EIGEN_DECLARE_TEST(sparse_core_const_correctness) {
  CALL_SUBTEST_1(check_sparse_map_family_examples());
  CALL_SUBTEST_2(check_sparse_ref_family_examples());
  CALL_SUBTEST_3(check_sparse_block_family_examples());
  CALL_SUBTEST_4(check_sparse_transpose_family_examples());
  CALL_SUBTEST_5(check_sparse_selfadjoint_family_examples());
}
