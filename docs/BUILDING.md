# Building

Requirements: CMake 3.24+, Ninja, a C++23 compiler, and network access, since
[ggml-static](https://github.com/DamRsn/ggml-static) (pinned by commit in
`cpp/CMakeLists.txt`) is fetched at configure time, and fetches ggml.
Catch2 and nlohmann_json are fetched only when tests are built.

```bash
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build cpp/build
```

To build against local checkouts instead, add
`-DFETCHCONTENT_SOURCE_DIR_GGML_STATIC=/path/to/ggml-static` or
`-DFETCHCONTENT_SOURCE_DIR_GGML=/path/to/ggml`.

A parent project that uses several libraries built on ggml-static adds it
before them, and they all share it.

## Options

| Option | Default | Effect |
|---|---|---|
| `MUSCRIPTOR_BUILD_TESTS` | `ON` when top-level | Builds `muscriptor_tests`. `-DBUILD_TESTING=OFF` also turns it off. |
| `MUSCRIPTOR_BUILD_BENCH` | `ON` when top-level | Builds `muscriptor_bench`. |
| `MUSCRIPTOR_TEST_SIZE`, `_DEVICE`, `_WEIGHT_DTYPE` | `medium`, `gpu`, `f16` | Default run options for the tests and benchmark ([`TESTING.md`](TESTING.md#run-options)). |

ggml-static's own options choose the backends and the CPU instruction sets:
`GGS_METAL`, `GGS_VULKAN`, `GGS_CPU_VARIANTS`, `GGS_NATIVE` and others
([list](https://github.com/DamRsn/ggml-static/blob/main/docs/BUILDING.md#options)).

Building a GPU backend does not force its use: at run time the caller picks a
device, or leaves it to Auto, which uses the CPU when no GPU is available
([`API.md`](API.md#devices)).

The CPU test tolerances assume `GGS_GGML_FP32_ACCUM=ON`, its default. The
`fast-cpu` preset turns it off, so the two can be compared with
`--parity-report` ([`TESTING.md`](TESTING.md#diagnosing-a-failure)).

## Presets

| Preset | Build directory | Settings |
|---|---|---|
| `parity` | `cpp/build` | The defaults |
| `fast-cpu` | `cpp/build-fast-cpu` | `GGS_GGML_FP32_ACCUM=OFF` |
| `macos-arm64` | `cpp/build-macos-arm64` | `CMAKE_OSX_ARCHITECTURES=arm64` |
| `macos-x86_64` | `cpp/build-macos-x86_64` | `CMAKE_OSX_ARCHITECTURES=x86_64`, `GGS_CPU_VARIANTS=ON`. Needs `llvm-objcopy`, e.g. Homebrew's `llvm` |
| `windows-x64` | `cpp/build-windows-x64` | `GGS_CPU_VARIANTS=ON`. Needs clang-cl as `CC` and `CXX` |

The platform presets build what ships. `parity` and `fast-cpu` build for
the host, and on x86-64 that takes the compiler's instruction set, which is slow
([x86 instruction sets](https://github.com/DamRsn/ggml-static/blob/main/docs/BUILDING.md#x86-instruction-sets)). All inherit from `parity`.
The presets need CMake 3.25 or later, and are run from `cpp/`:

```bash
cd cpp
cmake --preset parity && cmake --build --preset parity
```

## Metal

[ggml-static](https://github.com/DamRsn/ggml-static/blob/main/docs/BUILDING.md#metal) covers how the shaders are built and
shipped. Every executable, app or plugin target that links the library calls:

```cmake
ggs_add_metal_library(<target>)
```

M1 Pro, `medium`, on the 15 s fixture, one run each. "Cold" is a fresh
application bundle id, so macOS has nothing cached. Devices and Load are from
`muscriptor_bench --load-profile`, Transcribe from `--transcribe`, in separate
runs:

| | Devices, cold | Devices, warm | Load, cold | Load, warm | Transcribe, cold | Transcribe, warm |
|---|---|---|---|---|---|---|
| Precompiled | 88 ms | 31 ms | 239 ms | 242 ms | 9.89 s | 9.67 s |
| Compiled at run time | 19 886 ms | 42 ms | 243 ms | 244 ms | 9.91 s | 9.64 s |

Both runs produced the same number of notes. Either way, the GPU-specific code
is generated on the user's machine, the first time each kernel runs.
