#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "test_utils.hpp"
#include "ytl/core/error.hpp"
#include "ytl/core/storage.hpp"
#include "ytl/tensor.hpp"

TEST(StorageTensor, BaseAllocationAlignedAndNumelHelper) {
  const auto storage = ytl::Storage::allocate(64, ytl::DType::F64);
  ASSERT_NE(storage.data(), nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(storage.data()) %
                ytl::kStorageAlignment,
            0U);
  EXPECT_EQ(storage.nbytes(), 64U);
  EXPECT_EQ(storage.numel(), 8U);

  const auto tensor = ytl::zeros({2, 3}, ytl::DType::F32);
  ASSERT_NE(tensor.data_ptr(), nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(tensor.storage().data()) %
                ytl::kStorageAlignment,
            0U);
  EXPECT_EQ(tensor.storage().numel(), 6U);
}

TEST(StorageTensor, ViewSharesStorageAndOffsetAliasesWrites) {
  auto base = ytl::from_vector(std::vector<float>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto row = base.narrow(0, 1, 1);
  ASSERT_EQ(row.shape(), (ytl::Shape{1, 3}));
  ASSERT_EQ(row.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(row.storage_offset(), 3);
  EXPECT_EQ(row.storage().data(), base.storage().data());
  EXPECT_EQ(row.data_ptr(), static_cast<float *>(base.data_ptr()) + 3);
  EXPECT_EQ(ytl::test::flat_values<float>(row),
            (std::vector<float>{3, 4, 5}));

  // In-place write through the view is visible through the base tensor.
  row.fill_(9.0F);
  EXPECT_EQ(ytl::test::flat_values<float>(base),
            (std::vector<float>{0, 1, 2, 9, 9, 9}));

  // Slice stride and storage_offset accumulate correctly.
  auto slice_base = ytl::from_vector(std::vector<float>{0, 1, 2, 3, 4, 5}, {6});
  auto strided = slice_base.slice(0, 1, 6, 2);
  EXPECT_EQ(strided.shape(), (ytl::Shape{3}));
  EXPECT_EQ(strided.strides(), (ytl::Shape{2}));
  EXPECT_EQ(strided.storage_offset(), 1);
  EXPECT_EQ(ytl::test::flat_values<float>(strided),
            (std::vector<float>{1, 3, 5}));
}

TEST(StorageTensor, CopiesAndViewsKeepStorageAlive) {
  auto base = ytl::zeros({2, 2}, ytl::DType::F64);
  auto handle_copy = base;
  auto view = base.transpose(0, 1);
  const void *data = base.storage().data();
  const void *view_data = view.storage().data();
  EXPECT_EQ(data, view_data);
  {
    auto scoped = base;
    ASSERT_EQ(scoped.storage().data(), data);
  }
  handle_copy.fill_(2.5);
  // handle_copy, view and base still share the original allocation.
  EXPECT_EQ(view_data, handle_copy.storage().data());
  EXPECT_EQ(view.storage().data(), view_data);
  EXPECT_DOUBLE_EQ(view.data_ptr<double>()[0], 2.5);
}

TEST(StorageTensor, FromBlobTensorDeleterRunsOnceAfterLastAlias) {
  alignas(64) std::int32_t buffer[6] = {1, 2, 3, 4, 5, 6};
  int delete_calls = 0;
  void *deleted_pointer = nullptr;
  {
    auto tensor = ytl::from_blob(
        buffer, {2, 3}, ytl::DType::I32,
        [&](void *pointer) {
          ++delete_calls;
          deleted_pointer = pointer;
        });
    auto view_handle = tensor.narrow(1, 1, 2);
    auto copy_handle = view_handle;
    EXPECT_EQ(copy_handle.storage().data(), buffer);
    EXPECT_EQ(ytl::test::flat_values<std::int32_t>(copy_handle),
              (std::vector<std::int32_t>{2, 3, 5, 6}));
    EXPECT_EQ(delete_calls, 0);
    buffer[0] = 99;
    EXPECT_EQ(tensor.data_ptr<std::int32_t>()[0], 99);
  }
  EXPECT_EQ(delete_calls, 1);
  EXPECT_EQ(deleted_pointer, buffer);
}

TEST(StorageTensor, EmptyTensorDoesNotTouchDataPointer) {
  const auto empty = ytl::zeros({2, 0, 3}, ytl::DType::F32);
  EXPECT_EQ(empty.numel(), 0);
  EXPECT_TRUE(empty.storage().empty());
  EXPECT_EQ(empty.storage().nbytes(), 0U);
  EXPECT_EQ(empty.storage().numel(), 0U);
  EXPECT_EQ(empty.data_ptr(), nullptr);
  EXPECT_TRUE(empty.is_contiguous());
  // Operations that do not read elements must be safe on empty tensors.
  auto transposed = empty.transpose(0, 2);
  EXPECT_EQ(transposed.numel(), 0);
  EXPECT_EQ(transposed.data_ptr(), nullptr);
  auto sliced = empty.slice(0, 0, 1);
  EXPECT_EQ(sliced.numel(), 0);
  sliced.fill_(7.0F);
  EXPECT_EQ(sliced.data_ptr(), nullptr);
}

TEST(StorageTensor, AllocatorStatsTrackStorageLifetime) {
  const auto allocator = std::make_shared<ytl::DefaultAllocator>();
  {
    auto storage = ytl::Storage::allocate(128, ytl::DType::F32, allocator);
    auto copy = storage;
    EXPECT_EQ(allocator->stats().allocations, 1U);
    EXPECT_EQ(allocator->stats().live_bytes, 128U);
    EXPECT_EQ(copy.numel(), 32U);
  }
  EXPECT_EQ(allocator->stats().deallocations, 1U);
  EXPECT_EQ(allocator->stats().live_bytes, 0U);
}
