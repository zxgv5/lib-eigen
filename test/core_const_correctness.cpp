// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2025 The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include "main.h"
#include <type_traits>
#include <utility>

template <typename...>
using void_t = void;

template <typename T>
using remove_cvref_t = std::remove_cv_t<std::remove_reference_t<T>>;

template <typename T>
using resize_1_expr = decltype(std::declval<T&>().resize(Index(1)));

template <typename T>
using resize_2_expr = decltype(std::declval<T&>().resize(Index(1), Index(1)));

template <typename T>
using coeff_ref_2_assignment_expr =
    decltype(std::declval<T&>().coeffRef(Index(0), Index(0)) = typename remove_cvref_t<T>::Scalar());

template <typename T>
using coeff_ref_1_assignment_expr =
    decltype(std::declval<T&>().coeffRef(Index(0)) = typename remove_cvref_t<T>::Scalar());

template <typename T>
using call_1_assignment_expr = decltype(std::declval<T&>()(Index(0)) = typename remove_cvref_t<T>::Scalar());

template <typename T>
using call_2_assignment_expr = decltype(std::declval<T&>()(Index(0), Index(0)) = typename remove_cvref_t<T>::Scalar());

template <typename T>
using rank_update_1_expr = decltype(std::declval<T&>().rankUpdate(
    std::declval<const Matrix<typename remove_cvref_t<T>::Scalar, Dynamic, Dynamic>&>()));

template <typename T>
using rank_update_2_expr = decltype(std::declval<T&>().rankUpdate(
    std::declval<const Matrix<typename remove_cvref_t<T>::Scalar, Dynamic, 1>&>(),
    std::declval<const Matrix<typename remove_cvref_t<T>::Scalar, Dynamic, 1>&>()));

template <typename T, template <typename> class Expression, typename = void>
struct has_detected_expression : std::false_type {};

template <typename T, template <typename> class Expression>
struct has_detected_expression<T, Expression, void_t<Expression<T>>> : std::true_type {};

#ifdef EIGEN_MULTIDIMENSIONAL_SUBSCRIPT
template <typename T>
using subscript_2_assignment_expr =
    decltype(std::declval<T&>()[Index(0), Index(0)] = typename remove_cvref_t<T>::Scalar());
#endif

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
void check_linear_coeff_ref_const_correctness() {
  check_writable_api_const_correctness<coeff_ref_1_assignment_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_linear_call_const_correctness() {
  check_writable_api_const_correctness<call_1_assignment_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_matrix_call_const_correctness() {
  check_writable_api_const_correctness<call_2_assignment_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_rank_update_const_correctness() {
  check_writable_api_const_correctness<rank_update_1_expr, WritableType, ConstType>();
  check_writable_api_const_correctness<rank_update_2_expr, WritableType, ConstType>();
}

#ifdef EIGEN_MULTIDIMENSIONAL_SUBSCRIPT
template <typename WritableType, typename ConstType>
void check_subscript_const_correctness() {
  check_writable_api_const_correctness<subscript_2_assignment_expr, WritableType, ConstType>();
}
#endif

template <typename ConstructedType, typename... Args>
void check_constructible() {
  static_assert(std::is_constructible<ConstructedType, Args...>::value, "Constructor must stay available");
}

template <typename ConstructedType, typename... Args>
void check_not_constructible() {
  static_assert(!std::is_constructible<ConstructedType, Args...>::value, "Constructor must stay unavailable");
}

template <typename WritableType, typename MutableSourceType, typename ConstSourceType, typename... Args>
void check_expression_constructor_const_correctness() {
  check_constructible<WritableType, MutableSourceType, Args...>();
  check_not_constructible<WritableType, ConstSourceType, Args...>();
}

template <typename WritableType, typename ConstType>
void check_resize_const_correctness() {
  check_writable_api_const_correctness<resize_1_expr, WritableType, ConstType>();
  check_writable_api_const_correctness<resize_2_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType>
void check_matrix_resize_const_correctness() {
  check_writable_api_const_correctness<resize_2_expr, WritableType, ConstType>();
}

template <typename WritableType, typename ConstType, typename Scalar>
void check_data_const_correctness() {
  static_assert(std::is_same<decltype(std::declval<WritableType&>().data()), Scalar*>::value,
                "Writable data() must return mutable pointer");
  static_assert(std::is_same<decltype(std::declval<ConstType&>().data()), const Scalar*>::value,
                "Const data() must return const pointer");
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

template <typename WritableType, typename ConstType>
void check_lvalue_assignable_coeff_ref_const_correctness() {
  check_lvalue_and_assignable_const_correctness<WritableType, ConstType>();
  check_coeff_ref_const_correctness<WritableType, ConstType>();
}

template <typename WritableType, typename ConstType, typename Scalar>
void check_lvalue_assignable_coeff_ref_data_const_correctness() {
  check_lvalue_assignable_coeff_ref_const_correctness<WritableType, ConstType>();
  check_data_const_correctness<WritableType, ConstType, Scalar>();
}

template <typename MapType, typename ConstMapType, bool IsVectorAtCompileTime>
struct map_linear_coeff_ref_checker {
  static void run() {}
};

template <typename MapType, typename ConstMapType>
struct map_linear_coeff_ref_checker<MapType, ConstMapType, true> {
  static void run() { check_linear_coeff_ref_const_correctness<MapType, ConstMapType>(); }
};

template <typename PlainObjectType>
void check_ref_family_const_correctness() {
  using RefType = Ref<PlainObjectType>;
  using ConstRefType = Ref<const PlainObjectType>;
  using AlignedRefType = Ref<PlainObjectType, Aligned>;
  using ConstAlignedRefType = Ref<const PlainObjectType, Aligned>;

  check_lvalue_and_assignable_const_correctness<RefType, ConstRefType>();
  check_lvalue_and_assignable_const_correctness<AlignedRefType, ConstAlignedRefType>();
  check_constructible<RefType, PlainObjectType&>();
  check_not_constructible<RefType, const PlainObjectType&>();
  check_constructible<ConstRefType, PlainObjectType&>();
  check_constructible<ConstRefType, const PlainObjectType&>();
}

template <typename PlainObjectType>
void check_map_family_const_correctness() {
  using MapType = Map<PlainObjectType>;
  using ConstMapType = Map<const PlainObjectType>;
  using AlignedMapType = Map<PlainObjectType, AlignedMax>;
  using ConstAlignedMapType = Map<const PlainObjectType, AlignedMax>;
  using Scalar = typename PlainObjectType::Scalar;

  check_lvalue_assignable_coeff_ref_data_const_correctness<MapType, ConstMapType, Scalar>();
  check_lvalue_assignable_coeff_ref_data_const_correctness<AlignedMapType, ConstAlignedMapType, Scalar>();
  map_linear_coeff_ref_checker<MapType, ConstMapType, PlainObjectType::IsVectorAtCompileTime>::run();
  map_linear_coeff_ref_checker<AlignedMapType, ConstAlignedMapType, PlainObjectType::IsVectorAtCompileTime>::run();
}

using MatrixArrayWrapperType = decltype(std::declval<Matrix4i&>().array());
using ConstMatrixArrayWrapperType = decltype(std::declval<const Matrix4i&>().array());
using MatrixMatrixWrapperType = decltype(std::declval<Array<int, 4, 4>&>().matrix());
using ConstMatrixMatrixWrapperType = decltype(std::declval<const Array<int, 4, 4>&>().matrix());
using VectorMatrixWrapperType = decltype(std::declval<Array4i&>().matrix());
using ConstVectorMatrixWrapperType = decltype(std::declval<const Array4i&>().matrix());
using FixedMatrixMapType = Map<Matrix3f>;
using DynamicOuterStrideMapType = Map<MatrixXf, Unaligned, OuterStride<>>;
using ConstDynamicOuterStrideMapType = Map<const MatrixXf, Unaligned, OuterStride<>>;
using FixedBlockType = Block<Matrix3f, 3, 3>;
using ConstFixedBlockType = Block<const Matrix3f, 3, 3>;
using DynamicBlockType = Block<MatrixXf>;
using ConstDynamicBlockType = Block<const MatrixXf>;
using ColumnBlockType = Block<Matrix3f, 3, 1>;
using ConstColumnBlockType = Block<const Matrix3f, 3, 1>;
using FixedBlockMethodReturnType = decltype(std::declval<Matrix3d&>().template block<3, 3>(0, 0));
using ConstFixedBlockMethodReturnType = decltype(std::declval<const Matrix3d&>().template block<3, 3>(0, 0));
using DynamicBlockMethodReturnType = decltype(std::declval<Matrix3d&>().block(Index(0), Index(0), Index(3), Index(3)));
using ConstDynamicBlockMethodReturnType =
    decltype(std::declval<const Matrix3d&>().block(Index(0), Index(0), Index(3), Index(3)));
using MatrixTransposeType = Transpose<MatrixXf>;
using ConstMatrixTransposeType = Transpose<const MatrixXf>;
using MatrixReverseType = decltype(std::declval<MatrixXf&>().reverse());
using ConstMatrixReverseType = decltype(std::declval<const MatrixXf&>().reverse());
using ArrayReverseType = decltype(std::declval<ArrayXXd&>().reverse());
using ConstArrayReverseType = decltype(std::declval<const ArrayXXd&>().reverse());
using TransposeMethodReturnType = decltype(std::declval<Matrix3d&>().transpose());
using ConstTransposeMethodReturnType = decltype(std::declval<const Matrix3d&>().transpose());
using MatrixDiagonalType = Diagonal<MatrixXf>;
using ConstMatrixDiagonalType = Diagonal<const MatrixXf>;
using DiagonalMethodReturnType = decltype(std::declval<Matrix3d&>().diagonal());
using ConstDiagonalMethodReturnType = decltype(std::declval<const Matrix3d&>().diagonal());
using RealCwiseUnaryViewType = CwiseUnaryView<internal::scalar_real_ref_op<std::complex<float>>, MatrixXcf>;
using ConstRealCwiseUnaryViewType = CwiseUnaryView<internal::scalar_real_ref_op<std::complex<float>>, const MatrixXcf>;
using ImagCwiseUnaryViewType = CwiseUnaryView<internal::scalar_imag_ref_op<std::complex<float>>, MatrixXcf>;
using ConstImagCwiseUnaryViewType = CwiseUnaryView<internal::scalar_imag_ref_op<std::complex<float>>, const MatrixXcf>;
using RealMethodReturnType = decltype(std::declval<MatrixXcf&>().real());
using ConstRealMethodReturnType = decltype(std::declval<const MatrixXcf&>().real());
using ImagMethodReturnType = decltype(std::declval<MatrixXcf&>().imag());
using ConstImagMethodReturnType = decltype(std::declval<const MatrixXcf&>().imag());
using MatrixTriangularViewType = TriangularView<MatrixXf, Upper>;
using ConstMatrixTriangularViewType = TriangularView<const MatrixXf, Upper>;
using TriangularMethodReturnType = decltype(std::declval<Matrix3d&>().template triangularView<Upper>());
using ConstTriangularMethodReturnType = decltype(std::declval<const Matrix3d&>().template triangularView<Upper>());
using MatrixSelfAdjointViewType = SelfAdjointView<MatrixXf, Upper>;
using ConstMatrixSelfAdjointViewType = SelfAdjointView<const MatrixXf, Upper>;
using SelfAdjointMethodReturnType = decltype(std::declval<Matrix3d&>().template selfadjointView<Upper>());
using ConstSelfAdjointMethodReturnType = decltype(std::declval<const Matrix3d&>().template selfadjointView<Upper>());
using MatrixReshapedType = decltype(std::declval<Matrix4d&>().reshaped(Index(2), Index(8)));
using ConstMatrixReshapedType = decltype(std::declval<const Matrix4d&>().reshaped(Index(2), Index(8)));
using MatrixIndexedViewType = decltype(std::declval<Matrix4d&>()(
    Eigen::placeholders::all, Eigen::seq(Index(0), Eigen::placeholders::last, Index(2))));
using ConstMatrixIndexedViewType = decltype(std::declval<const Matrix4d&>()(
    Eigen::placeholders::all, Eigen::seq(Index(0), Eigen::placeholders::last, Index(2))));
using VectorIndexedViewType =
    decltype(std::declval<Vector4d&>()(Eigen::seq(Index(0), Eigen::placeholders::last, Index(2))));
using ConstVectorIndexedViewType =
    decltype(std::declval<const Vector4d&>()(Eigen::seq(Index(0), Eigen::placeholders::last, Index(2))));
using MatrixXcfRealViewType = RealView<MatrixXcf>;
using ConstMatrixXcfRealViewType = RealView<const MatrixXcf>;

// Additional Ref constructor cases migrated from the old failtests.
using DenseVectorRefType = Ref<VectorXf>;
using DenseConstVectorRefType = Ref<const VectorXf>;
using OuterStrideMatrixRefType = Ref<MatrixXf, 0, OuterStride<>>;
using StridedConstVectorRefType = Ref<const VectorXf, 0, InnerStride<2>>;
using FixedOuterStrideConstMatrixRefType = Ref<const Matrix3f, 0, OuterStride<2>>;
using DenseMatrixRowExprType = decltype(std::declval<MatrixXf&>().row(Index(0)));
using DenseMatrixColExprType = decltype(std::declval<MatrixXf&>().col(Index(0)));
using DenseVectorSumExprType = decltype(std::declval<VectorXf&>() + std::declval<VectorXf&>());
using DenseMatrixTransposeExprType = decltype(std::declval<MatrixXf&>().transpose());
using DenseVectorBaseRefType = DenseBase<VectorXf>&;
using StridedConstVectorMapType = Map<const VectorXf, 0, InnerStride<2>>;
using DynamicOuterStrideConstMatrixMapType = Map<const Matrix3f, 0, OuterStride<Dynamic>>;
using FixedOuterStrideConstMatrixMapType = Map<const Matrix3f, 0, OuterStride<2>>;

void check_ref_family_examples() {
  check_ref_family_const_correctness<Matrix<float, 1, 1>>();
  check_ref_family_const_correctness<Matrix4d>();
  check_ref_family_const_correctness<VectorXi>();

  check_not_constructible<DenseVectorRefType, DenseMatrixRowExprType>();
  check_constructible<DenseVectorRefType, DenseMatrixColExprType>();
  check_not_constructible<DenseVectorRefType, DenseVectorSumExprType>();
  check_constructible<DenseConstVectorRefType, DenseVectorSumExprType>();
  check_constructible<OuterStrideMatrixRefType, MatrixXf&>();
  check_not_constructible<OuterStrideMatrixRefType, DenseMatrixTransposeExprType>();
  check_not_constructible<DenseVectorRefType, DenseVectorBaseRefType>();
  check_not_constructible<StridedConstVectorRefType, VectorXf&>();
  check_constructible<StridedConstVectorRefType, const StridedConstVectorMapType&>();
  check_not_constructible<FixedOuterStrideConstMatrixRefType, const DynamicOuterStrideConstMatrixMapType&>();
  check_constructible<FixedOuterStrideConstMatrixRefType, const FixedOuterStrideConstMatrixMapType&>();
}

void check_map_family_examples() {
  check_map_family_const_correctness<Matrix<float, 1, 1>>();
  check_map_family_const_correctness<Matrix4d>();
  check_map_family_const_correctness<VectorXi>();
  check_map_family_const_correctness<Matrix3f>();
  check_map_family_const_correctness<Vector3f>();
  check_data_const_correctness<DynamicOuterStrideMapType, ConstDynamicOuterStrideMapType, float>();

  check_constructible<FixedMatrixMapType, float*>();
  check_not_constructible<FixedMatrixMapType, const float*>();
  check_constructible<Map<ArrayXf>, float*, Index>();
  check_not_constructible<Map<ArrayXf>, const float*, Index>();
  check_constructible<Map<MatrixXf>, float*, Index, Index>();
  check_not_constructible<Map<MatrixXf>, const float*, Index, Index>();
  check_constructible<Map<MatrixXf, Aligned, InnerStride<2>>, float*, Index, Index, InnerStride<2>>();
  check_not_constructible<Map<MatrixXf, Aligned, InnerStride<2>>, const float*, Index, Index, InnerStride<2>>();
  check_constructible<ConstDynamicOuterStrideMapType, const float*, Index, Index, OuterStride<>>();
  check_not_constructible<DynamicOuterStrideMapType, const float*, Index, Index, OuterStride<>>();
}

void check_wrapper_family_examples() {
  check_lvalue_assignable_coeff_ref_data_const_correctness<MatrixArrayWrapperType, ConstMatrixArrayWrapperType, int>();
  check_resize_const_correctness<MatrixArrayWrapperType, ConstMatrixArrayWrapperType>();

  check_lvalue_assignable_coeff_ref_data_const_correctness<MatrixMatrixWrapperType, ConstMatrixMatrixWrapperType,
                                                           int>();
  check_resize_const_correctness<MatrixMatrixWrapperType, ConstMatrixMatrixWrapperType>();

  check_lvalue_and_assignable_const_correctness<VectorMatrixWrapperType, ConstVectorMatrixWrapperType>();
  check_resize_const_correctness<VectorMatrixWrapperType, ConstVectorMatrixWrapperType>();
  check_linear_call_const_correctness<VectorMatrixWrapperType, ConstVectorMatrixWrapperType>();
  check_data_const_correctness<VectorMatrixWrapperType, ConstVectorMatrixWrapperType, int>();
}

void check_block_family_examples() {
  check_lvalue_assignable_coeff_ref_const_correctness<FixedBlockType, ConstFixedBlockType>();
  check_lvalue_assignable_coeff_ref_const_correctness<DynamicBlockType, ConstDynamicBlockType>();
  check_lvalue_assignable_coeff_ref_const_correctness<ColumnBlockType, ConstColumnBlockType>();
  check_lvalue_assignable_coeff_ref_const_correctness<FixedBlockMethodReturnType, ConstFixedBlockMethodReturnType>();
  check_lvalue_assignable_coeff_ref_const_correctness<DynamicBlockMethodReturnType,
                                                      ConstDynamicBlockMethodReturnType>();

  check_expression_constructor_const_correctness<Block<Matrix3d, 3, 3>, Matrix3d&, const Matrix3d&, Index, Index>();
  check_expression_constructor_const_correctness<Block<Matrix3d>, Matrix3d&, const Matrix3d&, Index, Index, Index,
                                                 Index>();
  check_expression_constructor_const_correctness<Block<Matrix3d, 3, 1>, Matrix3d&, const Matrix3d&, Index>();

  check_constructible<Block<Matrix3d, 3, 3>, FixedBlockMethodReturnType>();
  check_not_constructible<Block<Matrix3d, 3, 3>, ConstFixedBlockMethodReturnType>();
  check_constructible<Block<Matrix3d>, DynamicBlockMethodReturnType>();
  check_not_constructible<Block<Matrix3d>, ConstDynamicBlockMethodReturnType>();
}

void check_transpose_family_examples() {
  check_lvalue_assignable_coeff_ref_data_const_correctness<MatrixTransposeType, ConstMatrixTransposeType, float>();
  check_lvalue_assignable_coeff_ref_data_const_correctness<TransposeMethodReturnType, ConstTransposeMethodReturnType,
                                                           double>();
  check_matrix_resize_const_correctness<MatrixTransposeType, ConstMatrixTransposeType>();
  check_matrix_resize_const_correctness<TransposeMethodReturnType, ConstTransposeMethodReturnType>();
  check_expression_constructor_const_correctness<Transpose<Matrix3d>, Matrix3d&, const Matrix3d&>();
  check_constructible<Transpose<Matrix3d>, TransposeMethodReturnType>();
  check_not_constructible<Transpose<Matrix3d>, ConstTransposeMethodReturnType>();
}

void check_diagonal_family_examples() {
  check_lvalue_assignable_coeff_ref_data_const_correctness<MatrixDiagonalType, ConstMatrixDiagonalType, float>();
  check_lvalue_assignable_coeff_ref_data_const_correctness<DiagonalMethodReturnType, ConstDiagonalMethodReturnType,
                                                           double>();
  check_expression_constructor_const_correctness<Diagonal<Matrix3d>, Matrix3d&, const Matrix3d&>();
  check_constructible<Diagonal<Matrix3d>, DiagonalMethodReturnType>();
  check_not_constructible<Diagonal<Matrix3d>, ConstDiagonalMethodReturnType>();
}

void check_cwise_unary_view_family_examples() {
  check_lvalue_assignable_coeff_ref_data_const_correctness<RealCwiseUnaryViewType, ConstRealCwiseUnaryViewType,
                                                           float>();
  check_lvalue_assignable_coeff_ref_data_const_correctness<ImagCwiseUnaryViewType, ConstImagCwiseUnaryViewType,
                                                           float>();
  check_lvalue_assignable_coeff_ref_const_correctness<RealMethodReturnType, ConstRealMethodReturnType>();
  check_lvalue_assignable_coeff_ref_const_correctness<ImagMethodReturnType, ConstImagMethodReturnType>();
  check_expression_constructor_const_correctness<
      CwiseUnaryView<internal::scalar_real_ref_op<std::complex<double>>, MatrixXcd>, MatrixXcd&, const MatrixXcd&>();
  check_expression_constructor_const_correctness<
      CwiseUnaryView<internal::scalar_imag_ref_op<std::complex<double>>, MatrixXcd>, MatrixXcd&, const MatrixXcd&>();
}

void check_triangular_view_family_examples() {
  check_lvalue_and_assignable_const_correctness<MatrixTriangularViewType, ConstMatrixTriangularViewType>();
  check_lvalue_and_assignable_const_correctness<TriangularMethodReturnType, ConstTriangularMethodReturnType>();
  check_matrix_call_const_correctness<MatrixTriangularViewType, ConstMatrixTriangularViewType>();
  check_matrix_call_const_correctness<TriangularMethodReturnType, ConstTriangularMethodReturnType>();
  check_coeff_ref_const_correctness<MatrixTriangularViewType, ConstMatrixTriangularViewType>();
  check_coeff_ref_const_correctness<TriangularMethodReturnType, ConstTriangularMethodReturnType>();
#ifdef EIGEN_MULTIDIMENSIONAL_SUBSCRIPT
  check_subscript_const_correctness<MatrixTriangularViewType, ConstMatrixTriangularViewType>();
  check_subscript_const_correctness<TriangularMethodReturnType, ConstTriangularMethodReturnType>();
#endif
  check_expression_constructor_const_correctness<TriangularView<Matrix3d, Upper>, Matrix3d&, const Matrix3d&>();
  check_constructible<TriangularView<Matrix3d, Upper>, TriangularMethodReturnType>();
  check_not_constructible<TriangularView<Matrix3d, Upper>, ConstTriangularMethodReturnType>();
}

void check_selfadjoint_view_family_examples() {
  check_lvalue_const_correctness<MatrixSelfAdjointViewType, ConstMatrixSelfAdjointViewType>();
  check_lvalue_const_correctness<SelfAdjointMethodReturnType, ConstSelfAdjointMethodReturnType>();
  check_matrix_call_const_correctness<MatrixSelfAdjointViewType, ConstMatrixSelfAdjointViewType>();
  check_matrix_call_const_correctness<SelfAdjointMethodReturnType, ConstSelfAdjointMethodReturnType>();
  check_coeff_ref_const_correctness<MatrixSelfAdjointViewType, ConstMatrixSelfAdjointViewType>();
  check_coeff_ref_const_correctness<SelfAdjointMethodReturnType, ConstSelfAdjointMethodReturnType>();
  check_rank_update_const_correctness<MatrixSelfAdjointViewType, ConstMatrixSelfAdjointViewType>();
  check_rank_update_const_correctness<SelfAdjointMethodReturnType, ConstSelfAdjointMethodReturnType>();
#ifdef EIGEN_MULTIDIMENSIONAL_SUBSCRIPT
  check_subscript_const_correctness<MatrixSelfAdjointViewType, ConstMatrixSelfAdjointViewType>();
  check_subscript_const_correctness<SelfAdjointMethodReturnType, ConstSelfAdjointMethodReturnType>();
#endif
  check_expression_constructor_const_correctness<SelfAdjointView<Matrix3d, Upper>, Matrix3d&, const Matrix3d&>();
  check_constructible<SelfAdjointView<Matrix3d, Upper>, SelfAdjointMethodReturnType>();
  check_not_constructible<SelfAdjointView<Matrix3d, Upper>, ConstSelfAdjointMethodReturnType>();
}

void check_reshaped_family_examples() {
  check_lvalue_assignable_coeff_ref_data_const_correctness<MatrixReshapedType, ConstMatrixReshapedType, double>();
}

void check_indexed_view_family_examples() {
  check_lvalue_assignable_coeff_ref_data_const_correctness<MatrixIndexedViewType, ConstMatrixIndexedViewType, double>();
  check_lvalue_and_assignable_const_correctness<VectorIndexedViewType, ConstVectorIndexedViewType>();
  check_linear_call_const_correctness<VectorIndexedViewType, ConstVectorIndexedViewType>();
  check_data_const_correctness<VectorIndexedViewType, ConstVectorIndexedViewType, double>();
}

void check_reverse_family_examples() {
  check_lvalue_assignable_coeff_ref_const_correctness<MatrixReverseType, ConstMatrixReverseType>();
  check_lvalue_assignable_coeff_ref_const_correctness<ArrayReverseType, ConstArrayReverseType>();
}

void check_realview_family_examples() {
  check_lvalue_and_assignable_const_correctness<MatrixXcfRealViewType, ConstMatrixXcfRealViewType>();
  check_data_const_correctness<MatrixXcfRealViewType, ConstMatrixXcfRealViewType, float>();
  check_resize_const_correctness<MatrixXcfRealViewType, ConstMatrixXcfRealViewType>();
}

EIGEN_DECLARE_TEST(core_const_correctness) {
  CALL_SUBTEST_1(check_ref_family_examples());
  CALL_SUBTEST_1(check_map_family_examples());
  CALL_SUBTEST_1(check_wrapper_family_examples());

  CALL_SUBTEST_2(check_block_family_examples());
  CALL_SUBTEST_2(check_transpose_family_examples());
  CALL_SUBTEST_2(check_diagonal_family_examples());

  CALL_SUBTEST_3(check_cwise_unary_view_family_examples());
  CALL_SUBTEST_3(check_reverse_family_examples());
  CALL_SUBTEST_3(check_realview_family_examples());

  CALL_SUBTEST_4(check_triangular_view_family_examples());
  CALL_SUBTEST_4(check_selfadjoint_view_family_examples());

  CALL_SUBTEST_5(check_reshaped_family_examples());
  CALL_SUBTEST_5(check_indexed_view_family_examples());
}
