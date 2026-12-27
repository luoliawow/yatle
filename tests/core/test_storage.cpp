#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "ytl/core/error.hpp"
#include "ytl/core/storage.hpp"

TEST(Storage, AllocateAlignedAndShared) {
  const auto allocator = std::make_shared<ytl::DefaultAllocator>();
  {
    auto storage =
        ytl::Storage::allocate(128, ytl::DType::F32, allocator);
    ASSERT_FALSE(storage.empty());
    ASSERT_NE(storage.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(storage.data()) %
                  ytl::kStorageAlignment,
              0U);
    EXPECT_EQ(storage.nbytes(), 128U);
    EXPECT_EQ(storage.dtype(), ytl::DType::F32);
    EXPECT_FALSE(storage.is_external());

    auto copy = storage;
    EXPECT_EQ(copy.data(), storage.data());
    static_cast<float *>(storage.data())[0] = 3.5F;
    EXPECT_FLOAT_EQ(static_cast<float *>(copy.data())[0], 3.5F);

    const auto stats = allocator->stats();
    EXPECT_EQ(stats.allocations, 1U);
    EXPECT_EQ(stats.live_bytes, 128U);
  }

  const auto stats = allocator->stats();
  EXPECT_EQ(stats.deallocations, 1U);
  EXPECT_EQ(stats.live_bytes, 0U);
}

TEST(Storage, ZeroSizeIsEmpty) {
  const auto storage = ytl::Storage::allocate(0, ytl::DType::F64);
  EXPECT_TRUE(storage.empty());
  EXPECT_EQ(storage.nbytes(), 0U);
  EXPECT_EQ(storage.data(), nullptr);
  EXPECT_EQ(storage.dtype(), ytl::DType::F64);
}

TEST(Storage, FromBlobUsesDeleterOnce) {
  auto owned = std::make_unique<std::uint8_t[]>(64);
  void *raw = owned.get();
  int calls = 0;
  void *freed = nullptr;
  {
    auto storage = ytl::Storage::from_blob(
        raw, 64, ytl::DType::Bool,
        [&calls, &freed](void *ptr) {
          ++calls;
          freed = ptr;
        });
    EXPECT_TRUE(storage.is_external());
    EXPECT_EQ(storage.data(), raw);
    EXPECT_EQ(storage.nbytes(), 64U);
    EXPECT_EQ(storage.dtype(), ytl::DType::Bool);
    auto copy = storage;
    EXPECT_EQ(copy.data(), raw);
  }
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(freed, raw);
}

TEST(Storage, InvalidArgumentsThrow) {
  std::uint8_t buffer[16]{};
  EXPECT_THROW((void)ytl::Storage::from_blob(nullptr, 16, ytl::DType::F32),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::Storage::from_blob(buffer, 3, ytl::DType::F32),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::Storage::allocate(16, static_cast<ytl::DType>(99)),
               ytl::DTypeError);
}
