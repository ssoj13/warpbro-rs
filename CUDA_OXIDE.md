# CUDA-Oxide Migration: `ssoj13/cuda-rust_b` -> `NVIDIA/cuda-rust`

> Status: Migrated on `2026-12-02` across `render-rs` (`8cf4fe7`), `fractal-rs` (`a74abbb`), and `warpbro-rs` onto official `https://github.com/NVIDIA/cuda-rust.git` (`v0.5.0`, synced `2026-12-08` to rev `4f3dfdba4514887e426c9bf89567133adbf9452c`, Rust `1.99.1`).
> Previous fork reference: `ssoj13/cuda-rust_b` (`42cc04edaacd59e2e2a11008b9137c1807370cbb`, `FORK.md`).

This note tracks what is already upstream, what we preserved locally, and the remaining fork deltas that still need to be resolved (either upstreamed to `NVIDIA/cuda-rust` or handled in our build/tooling).

## 1. Preserved / Already Upstream (No Regression)

| Area | Resolution |
|---|---|
| Native Windows MSVC support & enum signedness | Upstream (`NVIDIA/cuda-rust#1770`, `#1473`). |
| `scalar_arithmetic` intrinsics on `sm_75` | Upstream (`NVIDIA/cuda-rust#1907`, `928b8b180`). |
| Cross-process lock on concurrent pipeline output writes (Windows `cargo oxide test`) | Upstream (`NVIDIA/cuda-rust#1908`, `f433f134f`). |
| Fixed alloca hoisting into entry block | Upstream (`NVIDIA/cuda-rust#1682`). |
| Local-memory-free `sin_cos` (Cody-Waite, avoids Payne-Hanek 7-word local table) | Preserved in-tree: moved to SSOT `standard_surface_bsdf::sin_cos_device` (`render-rs@8cf4fe7`), used by `pt-integrator` and `fractal-kernels` (`fractal-rs@a74abbb`). Pure Rust (`f32::mul_add` + `f32::round_ties_even`), zero `cuda-device` dependency. |

## Native CUDA packaging

The pinned upstream compiler ignores the old fork's `CUDA_OXIDE_CUBIN_ARCHS`.
WarpBro keeps the embedded PTX and assembles CUBIN files after linking. See
[CUDA startup](README.md#cuda-startup) for build options and a strict verification command.

1. `WarpBro --export-cuda-ptx DIR` creates a **new** directory without opening a GPU.
   [The exporter](src/engine/native.rs) takes the kernel bundles containing `PARAMS`
   from this executable, checks for the world entry `adapt`, and adds `post.ptx`.
   It removes a trailing NUL from a bundle before hashing and writing its PTX.
2. [The assembler](tools/warpbro_aot.py) finds `ptxas` via `CUDA_OXIDE_PTXAS` or
   `PATH` and runs it with `-arch=<sm> -O3 --split-compile=3`. Each cache entry under
   `target/warpbro-aot/` depends on the PTX bytes, assembler executable and flags.
   The cache follows `CARGO_TARGET_DIR` when set. A cached image must match its SHA-256
   digest before reuse.
3. The deliverable contains `WarpBro.cuda/sm_86/<sourceSHA>.cubin` and a sibling
   `<sourceSHA>.sha256` for each module on an `sm_86` target. The file stem is the
   hexadecimal SHA-256 of the exported PTX. The digest file contains the **32 raw bytes**
   of the CUBIN's SHA-256. Preserve both files, the per-architecture directories and
   `WarpBro.cuda/.warpbro-aot`. Bootstrap uses this marker to identify the directory
   it can replace on the next build or remove for a PTX-only build.
   Installation stages the executable and verifies every image before replacing
   the installed files. If replacing the executable fails, the installer restores
   the previous image directory. Windows may retain a running executable under
   a temporary `.old` name until it can be removed.
4. The loader uses the active CUDA context's compute capability and each module's
   embedded source hash. It checks the ELF header and digest before passing the image
   to CUDA. A failed lookup, validation or driver load falls back to embedded PTX
   unless `WARPBRO_REQUIRE_CUBIN=1`. Use `--warmup --all` with that setting to check
   every group. Ordinary warm-up covers only the startup subset.

## 2. Remaining fork differences

### B. OptiX Rust-Device Compiler Support (Affects `nv-rs` / `render-rs` OptiX Device Kernels, Not WarpBro)
- **What was in `cuda-rust_b`** (all marked as upstream PR candidates in `FORK.md`):
  1. `09b082e8d`, `1e2d537fc`: `ptx_asm!` up to 64 outputs / 256 inputs (needed for `optixTrace` and OptiX cooperative vectors `_optix_vector_op3_64xi32`) + preserving user `#[constant(export_name = "...")]` inside `#[cuda_module]`.
  2. `1346a9ff3`: Collector rooting of OptiX callable programs (`__direct_callable__*`, `__continuation_callable__*` `#[device]` fns) in crates that also contain kernels.
  3. `515f75c63`, `2905499f1`: Opt-in 64-bit pointers (`CUDA_OXIDE_NO_SHORT_PTR` / `short-pointers = false`) dropping `llc --nvptx-short-ptr` (OptiX faults with `CUDA_ERROR_ILLEGAL_ADDRESS` on `.local` depots with 32-bit short pointers).
  4. `6580514d0`: Preserving `#[no_mangle]` / `#[export_name]` on device statics and evaluating named-constant array lengths (`[u32; N]`).
- **Current impact**:
  - **WarpBro / `fractal-rs`**: **None** (WarpBro only uses host-side OptiX Denoiser via `optix`, not Rust-compiled OptiX device shaders).
  - **`nv-rs` (`optix-device`) / `render-rs` (`pt-megakernel` OptiX path)**: Will require these patches upstreamed to `NVIDIA/cuda-rust` before building OptiX device code on upstream `cargo-oxide`.
- **To resolve**:
  - [ ] Track / submit upstream PRs to `NVIDIA/cuda-rust` for the 4 OptiX device-codegen items above.

### C. Build-Time `cuda-bindings` Generation (`bindgen`)
- **What was in `cuda-rust_b`**: `fbb7df996` committed pre-generated `cuda-bindings/generated/` for Windows, Linux x86_64, and Linux aarch64.
- **Current impact**: Upstream `cuda-bindings` runs `bindgen` during build, requiring `clang` + CUDA headers (`CUDA_HOME`). Already satisfied by our local toolchain (`bootstrap.py d`), adds a few seconds on clean builds, and means `cargo check` requires CUDA headers + `libclang`.
- **To resolve**:
  - [ ] Accept build-time `bindgen` (keep `clang` + CUDA Toolkit in CI/dev prerequisites), or track upstream pre-generated bindings if NVIDIA adopts them.

### D. Unused Fork Patches (No Action Needed for WarpBro)
- `5377c01df` (bf16 cuTile kernels) and `e78756c57` (`cuda-async` `AccessLease` pre-reserve): not used by `fractal-rs` or `warpbro-rs`.
