#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>

#include "ytl/core/dtype.hpp"

namespace ytl {

inline constexpr std::size_t kStorageAlignment = 64;

struct AllocatorStats {
  std::size_t allocations = 0;
  std::size_t deallocations = 0;
  std::size_t bytes_allocated = 0;
  std::size_t bytes_deallocated = 0;
  std::size_t live_bytes = 0;
};

class Allocator {
public:
  virtual ~Allocator() = default;

  virtual void *allocate(std::size_t bytes, std::size_t alignment) = 0;
  virtual void deallocate(void *ptr, std::size_t bytes,
                          std::size_t alignment) noexcept = 0;
  [[nodiscard]] virtual AllocatorStats stats() const noexcept = 0;
};

class DefaultAllocator final : public Allocator {
public:
  void *allocate(std::size_t bytes, std::size_t alignment) override;
  void deallocate(void *ptr, std::size_t bytes,
                  std::size_t alignment) noexcept override;
  [[nodiscard]] AllocatorStats stats() const noexcept override;

private:
  mutable std::mutex mutex_;
  AllocatorStats stats_{};
};

// Reference-counted storage with 64-byte aligned allocation by default.
// Copies share the same underlying memory; the last copy releases it.
class Storage {
public:
  Storage() = default;
  ~Storage() = default;
  Storage(const Storage &) = default;
  Storage(Storage &&) noexcept = default;
  Storage &operator=(const Storage &) = default;
  Storage &operator=(Storage &&) noexcept = default;

  [[nodiscard]] static Storage
  allocate(std::size_t nbytes, DType dtype = DType::F32,
           std::shared_ptr<Allocator> allocator = {});

  // Wraps external memory. The deleter, if provided, is invoked once when the
  // last Storage reference is destroyed and must not throw.
  [[nodiscard]] static Storage
  from_blob(void *data, std::size_t nbytes, DType dtype,
            std::function<void(void *)> deleter = {});

  [[nodiscard]] void *data() noexcept;
  [[nodiscard]] const void *data() const noexcept;
  [[nodiscard]] std::size_t nbytes() const noexcept;
  [[nodiscard]] std::size_t numel() const noexcept;
  [[nodiscard]] DType dtype() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  [[nodiscard]] bool is_external() const noexcept;
  [[nodiscard]] std::shared_ptr<Allocator> allocator() const noexcept;

private:
  struct State;
  std::shared_ptr<State> state_;
};

} // namespace ytl
