#include "ytl/core/storage.hpp"

#include <new>
#include <string>
#include <utility>

#include "ytl/core/error.hpp"

namespace ytl {

namespace {

std::string storage_dtype_text(DType dtype) {
  if (is_valid(dtype)) {
    return std::string(name(dtype));
  }
  return "Unknown(" +
         std::to_string(static_cast<unsigned>(
             static_cast<unsigned char>(dtype))) +
         ")";
}

} // namespace

struct Storage::State {
  void *ptr = nullptr;
  std::size_t nbytes = 0;
  DType dtype = DType::F32;
  std::shared_ptr<Allocator> allocator;
  std::function<void(void *)> deleter;
  bool external = false;

  ~State() {
    if (ptr == nullptr) {
      return;
    }
    if (external) {
      if (deleter) {
        deleter(ptr);
      }
      return;
    }
    if (allocator) {
      allocator->deallocate(ptr, nbytes, kStorageAlignment);
    }
  }

  State() = default;
  State(const State &) = delete;
  State &operator=(const State &) = delete;
};

void *DefaultAllocator::allocate(std::size_t bytes, std::size_t alignment) {
  if (bytes == 0) {
    return nullptr;
  }
  void *ptr = ::operator new(bytes, std::align_val_t{alignment});
  const std::scoped_lock lock(mutex_);
  ++stats_.allocations;
  stats_.bytes_allocated += bytes;
  stats_.live_bytes += bytes;
  return ptr;
}

void DefaultAllocator::deallocate(void *ptr, std::size_t bytes,
                                  std::size_t alignment) noexcept {
  if (ptr == nullptr) {
    return;
  }
  ::operator delete(ptr, std::align_val_t{alignment});
  const std::scoped_lock lock(mutex_);
  ++stats_.deallocations;
  stats_.bytes_deallocated += bytes;
  stats_.live_bytes -= bytes;
}

AllocatorStats DefaultAllocator::stats() const noexcept {
  const std::scoped_lock lock(mutex_);
  return stats_;
}

Storage Storage::allocate(std::size_t nbytes, DType dtype,
                          std::shared_ptr<Allocator> allocator) {
  if (!is_valid(dtype)) {
    throw DTypeError("storage::allocate", "invalid dtype", {},
                     storage_dtype_text(dtype));
  }
  if (!allocator) {
    allocator = std::make_shared<DefaultAllocator>();
  }

  auto state = std::make_shared<State>();
  state->nbytes = nbytes;
  state->dtype = dtype;
  state->allocator = std::move(allocator);
  if (nbytes > 0) {
    state->ptr = state->allocator->allocate(nbytes, kStorageAlignment);
    if (state->ptr == nullptr) {
      throw std::bad_alloc();
    }
  }

  Storage storage;
  storage.state_ = std::move(state);
  return storage;
}

Storage Storage::from_blob(void *data, std::size_t nbytes, DType dtype,
                           std::function<void(void *)> deleter) {
  if (!is_valid(dtype)) {
    throw DTypeError("storage::from_blob", "invalid dtype", {},
                     storage_dtype_text(dtype));
  }
  if (nbytes > 0 && data == nullptr) {
    throw ShapeError("storage::from_blob",
                     "null data pointer with non-zero byte size", {},
                     storage_dtype_text(dtype));
  }
  const std::size_t element_size = itemsize(dtype);
  if (element_size == 0 || nbytes % element_size != 0) {
    throw ShapeError("storage::from_blob",
                     "byte size is not a multiple of dtype itemsize", {},
                     storage_dtype_text(dtype));
  }

  auto state = std::make_shared<State>();
  state->ptr = data;
  state->nbytes = nbytes;
  state->dtype = dtype;
  state->deleter = std::move(deleter);
  state->external = true;

  Storage storage;
  storage.state_ = std::move(state);
  return storage;
}

void *Storage::data() noexcept { return state_ ? state_->ptr : nullptr; }

const void *Storage::data() const noexcept {
  return state_ ? state_->ptr : nullptr;
}

std::size_t Storage::nbytes() const noexcept {
  return state_ ? state_->nbytes : 0;
}

std::size_t Storage::numel() const noexcept {
  if (!state_) {
    return 0;
  }
  const std::size_t element_size = itemsize(state_->dtype);
  return element_size == 0 ? 0 : state_->nbytes / element_size;
}

DType Storage::dtype() const noexcept {
  return state_ ? state_->dtype : DType::F32;
}

bool Storage::empty() const noexcept {
  return !state_ || state_->nbytes == 0;
}

bool Storage::is_external() const noexcept {
  return state_ && state_->external;
}

std::shared_ptr<Allocator> Storage::allocator() const noexcept {
  return state_ ? state_->allocator : nullptr;
}

} // namespace ytl
