# YATLE CI container: Arch Linux + GCC 16 toolchain (no PyTorch, no CUDA)
# Pin the base image digest in the CI record when the first remote run is available.
FROM archlinux:base-devel

RUN pacman -Syu --noconfirm \
    && pacman -S --needed --noconfirm \
       cmake ninja git python gtest benchmark \
    && pacman -Scc --noconfirm

WORKDIR /workspace
