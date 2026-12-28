# Rocky Linux 8 with the compilers for the openBokeh plugin. It holds nothing of Foundry's.
# Rocky 8 has the oldest glibc that Nuke 15 and up support, so the plugin also loads on Alma 8, Rocky 9 and Alma 9.
FROM rockylinux/rockylinux:8
RUN dnf -y install gcc-toolset-11-gcc-c++ clang python3.12 binutils && dnf clean all
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:/opt/rh/gcc-toolset-11/root/usr/bin:/usr/bin:/bin
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal -c rust-src -c rustc-dev -c llvm-tools
# The engine needs Clang, with the C++ library of GCC 11. The Nuke side is compiled with GCC 11 itself, as Nuke is.
RUN for c in clang clang++; do printf '#!/bin/sh\nexec /usr/bin/%s --gcc-toolchain=/opt/rh/gcc-toolset-11/root/usr "$@"\n' $c > /usr/local/bin/$c-gcc11; done; chmod +x /usr/local/bin/clang*-gcc11
ENV CC=/usr/local/bin/clang-gcc11 CXX=/usr/local/bin/clang++-gcc11 \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=/opt/rh/gcc-toolset-11/root/usr/bin/g++
WORKDIR /openBokeh
