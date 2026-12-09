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

## 2. Open Deltas Still To Resolve

### A. AOT Multi-Arch Fatbin (`--cubins` / `CUDA_OXIDE_CUBIN_ARCHS`)
- **What was in `cuda-rust_b`**: `0ff079618`, `0a7c4f6da` — `cuda-artifact-finalizer::fatbin` + `CUDA_OXIDE_CUBIN_ARCHS` (`sm_75,sm_86,sm_89,sm_120`) embedded pre-assembled cubins ahead of the PTX in one fat binary, and `cuda-core` loaded cubin-then-PTX fallback.
- **Current impact on WarpBro**:
  - Regular local builds (`python bootstrap.py b`) are **unaffected** (they embed PTX and run `--warmup` to populate the local driver JIT cache).
  - Distribution builds (`python bootstrap.py b --cubins` / `ci`) **silently ignore** `CUDA_OXIDE_CUBIN_ARCHS` on upstream `NVIDIA/cuda-rust`; end users on RTX 20/30/40/50 GPUs will pay first-launch PTX JIT compilation instead of instant cubin load.
- **To resolve**:
  - [ ] Decide whether to open an upstream PR to `NVIDIA/cuda-rust` for multi-arch AOT fatbin embedding (`CUDA_OXIDE_CUBIN_ARCHS`), or update `bootstrap.py --cubins` to either fail loudly when unsupported or assemble/package cubins externally.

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
