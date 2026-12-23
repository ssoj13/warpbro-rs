# Changelog

## 2026-12-23

- **CUDA startup**. Local builds and installs assemble native CUDA modules for the detected GPU.
  `--cubin-arch` selects explicit targets, `--cubins` builds the distribution set and
  `--ptx-only` skips assembly. The loader checks the adjacent `WarpBro.cuda/` files and
  falls back to embedded PTX. [Strict warm-up](README.md#cuda-startup) checks all family
  groups without JIT fallback.

- **Studio Timeline** (`f9cbe0c`, `egui-widgets-rs@093bf223`) skips node evaluation while the
  document, playhead and panel settings stay unchanged. During playback it matches filtered
  rows by ID in linear time and rebuilds the list if their order or membership changes.
  Timeline channel discovery skips document-wide material and take lists. Both pickers remain
  available in the Attribute Editor.

## 2026-12-13

- **Upstream Lockfile Sync & `sl-*` Documentation Alignment (`0b2f21e`, `Cargo.lock`)**:
  - Synced `Cargo.lock` to `egui-widgets-rs@ca2de74` (unified `UiDensity`/`AttrMetrics` SSOT, built-in top-bar `LayoutManager`, per-node-type inspector presets, `ViewportFeatures`), `NVIDIA/cuda-rust@6450374d9b`, and `nv-rs@008783a7`.
  - Updated live docs (`AGENTS.md`, `DIAGRAMS.md`, `PLAN.md`, `README.md`, `docs/color.md`) from `crates/soluwell/studio` / `soluwell` references to `egui-widgets-rs/crates/sl/studio` / `sl-studio` / `sl-studio-render`.

## 2026-12-12

- **Compact UI Density SSOT, Obsidian Theme, Built-in Layout Switcher, Node-Type Attribute Presets & Viewport Tools (`src/main.rs`, `Cargo.lock`, `egui-widgets-rs`)**:
  - Set `SkinId::Obsidian` (`default_skin: Some(sl_config::theme::SkinId::Obsidian)`) as WarpBro's first-launch default theme, while honoring any persisted user skin choice in `~/.warpbro/settings.json`.
  - Unified compact UI metrics (`UiDensity::COMPACT` + `AttrMetrics`: `19 pt` Outliner rows, `22 pt` Timeline rows with `19 pt` bars, `22 pt` dock tabs, `3 pt` `SlimSlider` rail with solid `4×11 pt` bar handle and `≥ 8 pt` grab radius, compact `280 / 250 / 185 / 370` 3-column default dock layout, and icon-only `egui-phosphor` bottom viewport shelf) with 19 live sliders in `Settings -> Display -> UI Density` synchronized over `appbus`.
  - Enabled the built-in top-bar **Layout Switcher** (`Studio`, `Animation`, `Lookdev`, `Viewport` presets + `Save` / `Save As` / `Reset` / `Delete` / `Rename` user layouts in `~/.warpbro/layouts.json`) and isolated `SlApp` persistence directly under `~/.warpbro`.
  - Enabled **per-node-type Attribute Presets** (`sl_controls::preset::PresetStore`) in `Attribute Editor` (`"Fractal"`, `"Material"`, `"Camera"`, `"DirectionalLight"`, `"Environment"`, `"RenderSettings"`, `"ViewportSettings"`, `"OutputSettings"`), recalling presets in one atomic undoable `WorldCommand::Batch` (applying `/formula` / `/model` discriminators before leaf attributes) and persisting under `~/.warpbro/settings.json`.
  - Mounted `2D Node Editor`, `Project`, `Jobs`, `Profiler`, and `Logs` panels in `preset-warpbro` (closed by default in the 3-column `Studio` layout; openable via `Window` menu or `Lookdev` layout), and wired interactive **A/B Split-Wipe Compare** (`SplitWipeOverlay` with GPU reference pinning), zero-copy WGPU **Video Scopes** (`Histogram`, `RGB Parade`, `Waveform`, `Vectorscope`, `False Color`), **Film Gate**, **Composition Guides**, **Corner HUD**, and `[⊞]` <-> `/viewport/extras` 3D grid sync in the path-traced viewport.

## 2026-12-08

- **Full Git-Ref Sync & `gpu-info-rs 0.1.5` (`Cargo.toml`, `Cargo.lock`, `bootstrap.py`)**:
  - Updated 15 git dependencies: `render-rs@b2f5e3e7` (33 commits, `/sysgo` plan1 P0/P1/P2 remediation & PT fixes), `usd-rs@81274399` (25 commits), `NVIDIA/cuda-rust@4f3dfdba45` (8 commits, `CUDA_OXIDE_REV` synced), `cubecl_b@7ddb8b07`, `burn_b@5a1555fb`, `cubek_b@2a730bcf`, `camera-rs@d875c8d0` (fly start ramp, touchpad scroll thrust, deflection steer radius), `nv-rs@459f3b63`, `egui-widgets-rs@6989fa01`, `gpu-info-rs@a8430a79`, `lcms-rs@fbe48747`, and `appbus-rs`/`bufpool-rs`/`fsio-rs`/`print-rs`.
  - Bumped crates.io `gpu-info-rs` to `0.1.5` in `Cargo.toml` and verified `cargo clippy --all-targets -- -D warnings` (0 warnings).

## 2026-12-05

- **Official `NVIDIA/cuda-rust` v0.5.0 Migration & Full Git-Ref Sync (`8025589`, `7a6817a`)**:
  - Migrated `cuda-device`, `cuda-host`, `cuda-core`, `cuda-bindings`, and `cargo-oxide` across `render-rs@8cf4fe7`, `fractal-rs@a74abbb`, and `warpbro-rs` from `ssoj13/cuda-rust_b` onto official `https://github.com/NVIDIA/cuda-rust.git` (`v0.5.0`, rev `03b79fa04f`, Rust `1.99.1`), removing `[patch."https://github.com/ssoj13/cuda-rust_b.git"]`.
  - Preserved local-memory-free Cody-Waite `sin_cos` (avoiding libdevice's Payne-Hanek local-memory table) in SSOT `standard_surface_bsdf::sin_cos_device` (`render-rs@8cf4fe7`) for `pt-integrator` and `fractal-kernels`. Documented remaining fork deltas (`--cubins` AOT fatbin, OptiX Rust-device compiler patches, build-time `bindgen`) in `CUDA_OXIDE.md`.
  - Synced all git dependencies (`egui-widgets-rs@4b57762d` with `SkinId::Obsidian`, zero-hover `stable_selectable`, `KeyboardCapture` SSOT, and `Print Studio` via `print-rs@aa17e46b`; `nv-rs@ab85cd98`; `appbus-rs@92dce946`; `cubecl_b@29372703`; `burn_b@7bfa3629`; `cubek_b@ab929298`; `usd-rs@cd6d8df4`) and bumped crates.io `gpu-info-rs` to `0.1.4`.
  - Verified `cargo clippy --all-targets -- -D warnings` (0 warnings) and full `bootstrap.py b` release PTX build + CUDA/WGPU warmup (`RTX 3080 Ti` + `Vulkan`).

## 2026-11-30

- **Git Dependency Sync & Docs Refresh (`Cargo.lock`, `README.md`, `AGENTS.md`)**:
  - Updated `ssoj13/*` git refs (`egui-widgets-rs@0075c458`, `exr-rs@14f08e4f`, `render-rs@998cf4c3`, `media-rs@9013992f`, `nv-rs@6bb9bf71`, `appbus-rs@85089794`, `camera-rs@91091081`, `ffmpeg-rs@738123e7`, `video-io-rs@9b110c33`, `playa@5218e1fa`, `usd-rs@ff3171ea`, `openvdb-rs@126fc7ee`; kept compatible `burn_b@70cc2de3` / `cubecl_b@4953c46d` / `cubek_b@378a4cb5` pins) and verified `FRAC_ALLOW_PLAIN_CARGO=1 cargo check --all-targets` and `mdbook build`.
- **Modular `sl-studio` (`preset-warpbro`), Zero-Copy GPU OCIO & `gpu-info-rs 0.1.3` (`d3e5910`, `egui-widgets-rs@f7929e3`)**:
  - Enabled explicit `sl-studio` `features = ["preset-warpbro"]` in `Cargo.toml` following `sl-studio`'s switch to `default = []`, picking up zero-copy GPU texture-to-texture OCIO (`GpuTextureColorPass`) from `sl-studio@f7929e3`.
  - Unified `gpu-info` to crates.io `gpu-info-rs = "0.1.3"` and removed the `[patch.crates-io]` git override for `gpu-info-rs`.

## 2026-11-18

- **Studio UI, Dock Layout, Bottom Toolbar & DLSS Runtime (`egui-widgets-rs@9b14666`, `nv-rs@887b786`)**:
  - **Unified Color-Coded Sections & `SlimSlider`**: Adopted `sl_config::section_color` / `SECTION_TINT` (`0.28`), `CollapsingSection::show_persisted`, compact `SlimSlider` (`CTRL_W = 220.0`), concise tooltips, and shared `render_attr_inactive_reason` SSOT across `Attribute Editor` and `Settings`.
  - **Bottom Zero-Jump Viewport Toolbar**: Anchored the viewport toolbar to the bottom edge, removed the left empty gap and width-feedback jitter, ordered controls logically (`Active Node | Tools | Settings | ... | CamClip` pinned right), and added concise tooltips.
  - **Canonical 3-Column Default Layout (`LAYOUT_FILE_VERSION = 2`)**: `Left (320 px)`: `Tabs[Outliner, Materials, Gallery]` over `Takes (340 px)`; `Center`: `Viewport` over `Timeline (220 px)`; `Right (390 px)`: full-height `Tabs[Attribute Editor, Settings]`.
  - **DLSS Initialization & Progressive Display**: Populated `NVSDK_NGX_PathListInfo` in `ngx` (`SDK_BIN`, exe dir, env roots), staged `nvngx_dlss.dll` next to `WarpBro.exe` on `bootstrap.py b`/`i`, and unblocked `present_shared` from sample 1 when DLSS is enabled.

## 2026-11-08

- **Ecosystem Upgrade (`render-rs@23c01af`, `fractal-rs@21c3f4e`, `egui-widgets-rs@1a621308`)**:
  - Enabled `ThinFilmEnergy::Conserving` by default for non-OFX scenes across both `fractal-kernels` (CUDA) and `sl-studio-render` (WGPU), backed by the 69 curated `standard_surface_bsdf::presets` SSOT and `pt_integrator::studio_abi` / `render_env::studio`.
  - Enabled GPU-native OIDN `GpuDenoiser` directly on `WgpuTarget` tiled accumulation/guide planes via `sl-studio`, retaining `HostDenoiser` fallback for CUDA targets, plus persistent `gpu-info` (`bb476cdc`) pipeline caching (`gpu_info::create_compute_pipeline`).
  - Updated `parity_tests::pixel_beam_start_fixes_recorded_mobius_surface_skip` sample index for the paired 8-D Bayer-shuffled Sobol sequence in `standard_surface_bsdf::sampling::sobol`.

## 2026-10-28

- **Migration onto `sl-studio` (`egui-widgets-rs`)**: extracted shared studio UI, dock panels, Outliner, Timeline, Attribute Editor, Curve Editor, Playa `EventBus` dispatch, loopback REST API (`app-control`), `WorldDocument` graph/undo, `RenderService`, `PreparationCache`, OCIO display pipeline, OIDN denoiser, `PreviewController`, `ThumbnailCache`, and `ExportController` into `egui-widgets-rs/crates/soluwell/studio`. `warpbro-rs` registers `"Fractal"` (`src/fractal_node.rs`, `FractalNodeSpec`), `WarpBroComputeEngine` (`src/engine.rs`, dual CUDA `fractal-kernels` + 28-family WGPU `src/formulas.wgsl`), and built-in templates/gallery (`src/templates.rs`, `src/presets.rs`). Removed 45 duplicated files and `crates/app-control` from `warpbro-rs`.
- **Inline Compute Backend Selector (`Auto / CUDA / WGPU`)**: added inline `Backend` selector on `RenderSettings` binding rows (`Moving`, `Still`, `Manual`, `Output`) in `Settings -> Render & Viewport`, viewport toolbar profile menu, and `Render / Encode`, backed by `/render/backend` on the `RenderSettings` node via `WorldCommand::SetAttribute` with single-step Undo. Added `PtComputeBackend` selector to `render-egui`.
- **OIDN `WorkContext` & Toolchain Sync**: updated `sl-studio-core` OIDN processor to `pt-denoise-oidn` `HostDenoiser::new(ctx, &work)` (`gpu_info::WorkContext`), synced `CUDA_OXIDE_REV` (`9370f8c91eba499a880a5769ecd11f39fa65ffbb`), `render-rs`, `egui-widgets-rs`, and `ffmpeg-rs` OxideAV git dependencies.
- **All 28 families on CUDA & WGPU (`fractal-rs` `5a21813e`)**: 20 extended DE families (`8..27`) ported to CUDA with compile-time family specialization (234 kernel entries) and conservative ray-beam bounding-sphere entry (`cone_start`).

## 2026-10-25

- **Shared UI/REST EventBus:** widgets, hotkeys and HTTP publish the same typed
  `app_control::Event<UiCommand>` to App's Playa EventBus. Central deferred dispatch applies
  App, World, Take and Query actions with captured document/frame/camera/target context;
  widget drafts remain transient. Reliable `try_emit` refuses overflow without evicting an
  accepted action. HTTP parser channels carry sockets; reply channels carry acknowledgements.
- **Deferred completion and context fixes:** Scene/Bookmark results and Take imports return
  through the shared dispatcher; terminal events retain/retry admission under backpressure,
  with imports bound to their original document. Scene-save identity changes wait for I/O
  admission and queue failures propagate to HTTP. Dock drawing keeps authoritative layout
  ownership in App. Picks use the accepted frame/viewport profile and reject stale results.
- **Camera and evaluated-scene cache:** preserve orbit orientation at the poles and at rest,
  reseed after external camera edits, and clear the controller on document changes. No-op colour
  or UI events preserve cached evaluation; scene loads synchronize the accepted key preference.
- **HTTP shutdown:** use the tiny-http fork with joined accept-thread shutdown, loopback wake
  for wildcard listeners and TLS handshakes on the existing connection pool; public API and
  dependencies/version remain unchanged.
- **Local REST control:** separate `app-control` transport crate and UI-thread WarpBro adapter,
  bound to loopback with typed EventBus actions and application acknowledgements. Supports
  document/node/attribute queries and edits, undo/redo, timeline, materials, settings, exports,
  viewport orbit/pan/zoom/fly and camera patches, screenshots and diagnostics. Browser-origin
  requests are refused. See [the REST reference](docs/reference/rest-api.md).
- **WGPU shader preparation:** trace/pick preflight uses deduplicated compile tickets on a
  separate compiler thread while one render worker retains render-target ownership. Pending
  jobs yield until their pipeline is ready; compile failures reach the requester. The status
  bar shows `Preparing shader` elapsed time and entry, and extended-family Auto scenes show
  the WGPU backend label.
- **Persistent thumbnails:** gallery, bookmarks and material previews share a content-addressed
  `ThumbnailCache` disk implementation under `<profile>/cache/thumbnails` (256 MiB budget),
  with binary extent/checksum validation, temporary-file publication and regeneration on invalid
  entries. Keys track packed scene/quality/backend/SPP/seed inputs, the resident environment,
  OCIO processors and renderer source. Thumbnail completion survives event-queue backpressure.
- **Pipeline-cache persistence:** pin gpu-info to
  `f845ac889738e159191eb9f71cfabc8831ce134f`, fixing cache publication after pipeline creation.
  The regression passes upstream, and the rebuilt app reuses trace pipelines across restart.

- **Viewport stalls fixed:** a render step now waits for its own GPU work before recording the
  batch's time (`Gpu::stamp`). Launches are asynchronous, so a step that published no frame used
  to record only its submit time (~0 ms); the 8 ms batch budget then sized the next batch to
  thousands of samples and the next frame waited for all of them (multi-second freezes: the
  selection box moved, the image did not; colour changes waited behind it).
- **Instant colour changes:** a display / view / look change no longer drops the cached OCIO
  transforms. The display key is keyed by the config load (`Ocio::serial`); `ReloadColour` is
  only sent for a real config reload with the selection unchanged.
- **OCIO output transform:** a scene view replaced to fit the file (an HDR / EDR view for an SDR
  file) is reported in the export dialog and the export status (video-io `OutputChoice::note`);
  EDR, scene-linear, display-linear and log views never fit an SDR file (EDR highlights would
  clip). The viewport's quick View picker stores the display it lists from.
- **One selection:** `WorldEditor` keeps one ordered selection whose last node is the active one
  (`active`, `select_only`, `toggle`, `set_selection`, `set_lead`), carried by undo.
- **No swallowed errors:** an invalid recorded take, an unreadable node metadata, an invalid
  catalog role or enum variant, a malformed CLI number and a malformed `FRAC_SNAP_*` value are
  reported instead of dropped or replaced by a default. The material card's Duplicate goes
  through `WorldEditor::duplicate`.
- **Test naming enforced:** device tests start with `cuda_` / `gpu_` and no other test name may
  contain them (`test_gpu::device_prefixes_only_start_test_names`); five GPU-free tests that
  `--skip gpu_` used to drop are renamed and run again.
- **Docs:** PLAN.md keeps rules, open work and findings (the dated state sections and the
  finished historical bug logs, progress notes and plans/ are removed; their
  history is here and in git); render pacing and display path planned in PLAN.md.

Final verification passed: 365 CPU tests (7 ignored, 47 filtered), 4 app-control tests, strict
workspace/all-target Clippy, formatting and the release build. Separate CUDA Play/Scrub tests and
real EventBus REST/navigation/Undo, scene I/O, rendering and installed HDR-profile checks passed.
Detailed receipts, timing limits and the user-confirmed manual window closure are recorded in
the 2026-10-25 verification records.

## 2026-10-23 (bug hunt: waves 1-3)

- **Render robustness:** typed `RenderError` from every step and launch (no panics on device or
  scene failures), typed thumbnail and command failures, one accumulate loop (`Gpu::advance`)
  over one `Film { Cuda, Wgpu }`, OIDN cadence decided once per step, admission resolves the
  backend (explicit CUDA with an extended family is a typed error), export seed = frame number.
- **WGSL parity with CUDA:** mask arrays, Cells, Kleinian, Pseudo-Kleinian, TrapPoint, Hybrid,
  normals, glass exit and absorption, march, light sampling and camera layout ported 1:1;
  two-pass `tally`; dispatch past the 65535-workgroup limit (`linear_id`, 2D grid).
- **WGPU shader modules per family:** every trace entry is generated from one `TraceEntry`
  table; each family gets its own shader module whose `family_distance` is that family's
  estimator alone (generated from `FormulaMeta::wgsl`), the dynamic module serves mixed-family
  worlds only. naga did not fold the constant family argument, so every "specialized" pipeline
  used to carry all 28 families (driver compile: ~15 min for pick, longer for trace). Mixed
  material x one family is specialized too; pick compiles per module on first use.
- **WGPU trace code size:** the driver inlines the estimator at every call site, so each loop
  now has one: `march` (stepping and both bisections share one sample through a phase state),
  `march_sample` and `fractional_march_distance` (nearest object first, then the rest),
  `march_leaving` / `visibility_leaving` (two passes), the six-probe normal stencil and the
  two endpoint normals of a fractional count. Same points, order and results. Inlined estimator
  copies: trace entry 169 -> 22, pick 18 -> 3.
- **Pipeline disk cache and warmup:** every WGPU pipeline goes through
  `gpu_info::create_compute_pipeline` (persistent cache, Vulkan). `WarpBro --warmup` replaces
  `--warmup-cuda` (`bootstrap.py --skip-warmup`): CUDA module plus WGPU device, module and post
  pipelines. `--world-bench --backend auto|cuda|wgpu`.
- **Window on `sl-window`:** `window.rs` is an adapter onto the shared egui-widgets-rs host
  (private present queue, `max_fps` = GUI fps, HDR window shots through `App::presented`, locked
  cursor falls back to confined).
- **Formula registry SSOT:** `FORMULAS` drives presets (`Scene::preset(Formula)`), masks
  (`SIGNED_MASK`, `ITERATING_MASK`) and the WGSL estimator switch.
- **Export and colour:** `OutputSettings` is the video-io `Preset` plus extras, one OCIO config
  load per source (`ocio::shared`), SDR preview view from the config, 16-bit codes from the OCIO
  encoder, file IO joined on drop and written through `.tmp`; EDR displays stay relative to
  SDR white. A stale output choice (a display / view / input / look the config lacks) fails
  the export instead of rendering through the config's first fitting view (video-io
  `ca041bd`: candidates are every view, only an existing non-fitting view is replaced).
- **Document:** strict decode (missing required fields, including `active_camera`,
  `active_environment`, `Take.source`, `Scene.mask` and `RenderSettings.backend`, are errors);
  migrations removed after converting the shipped templates once; Sun/Sky split, reorder,
  rename buffer, transport gesture, 64 MiB undo byte budget, one connection resolver.
- **App shell:** the document owns the colour selection; one `render_service::Wake` for render,
  IO, OCIO and export workers (never woken under a lock); repaint delay honoured; menu
  undo/redo queued.

## 0.1.0 - 2026-10-20

- **20 new fractal & procedural shape families (`8..28`, 28 families total) with declarative metadata (`src/formulas.rs`, `src/formulas.wgsl`):**
  - Added 20 distance-estimated families: `AmazingSurface` (KaliBox), `Bristorbrot`, `BurningShip`, `KaleidoTwist` (Marble Marcher IFS), `PolyhedralKifs` (Icosahedron / Dodecahedron), `HarmonicBulb`, `Mandelbar3D` (Tricorn), `MobiusIfs`, `GyroidTpms` (`Gyroid`, `SchwarzP`, `SchwarzD`, `Neovius` with multi-octave FBM), `LidinoidTpms` (`Lidinoid`, `FischerKochS`, `SplitP`), `AttractorTube` (`Aizawa`, `Halvorsen`, `Thomas`), `TorusKnotBraid`, `HopfFibration`, `DupinCyclide`, `Superformula3D` (Radiolaria), `PhyllotaxisShell` (closed-form $O(1)$ inverse spherical Fibonacci Romanesco), `NautilusShell`, `VoronoiFoam`, `CrystalGeode`, and `AstrolabeGimbal`.
  - Unified all 28 families under `FORMULAS: [FormulaMeta; 28]` with `ParamMeta` tables driving Attribute Editor labels, tooltips, soft slider spans, hard validation ranges, discrete enum dropdowns, inspector ordering, and conditional greying (`formula_param_inactive_reason`).
  - Expanded the built-in Gallery (`Scene::gallery()`) from 18 to 38 curated presets while preserving `Scene::classic_gallery()` for the 18 classic CUDA golden routes.
- **Raymarching, normal stencil, and display pipeline optimizations (`src/render_wgpu.wgsl`, `src/render.rs`, `src/color.rs`):**
  - **4-probe tetrahedral surface normals** (`stencil_normal`, `direct_normal`), reducing DE evaluations per surface normal from 6 to 4 (`33%` fewer DE calls per normal).
  - **Multi-object ray-sphere union span culling (`march_span`)** and **cached per-step local coordinates (`q`, `len_q`, `reach`) with min-reach-first ordering (`march_sample`)**, delivering a `2.44x` raymarching speedup and an additional `1.36x` full-pipeline speedup in `render::tests::fractal_scene_benchmark`.
  - **Zero-allocation progressive viewport display buffers** (`ColorPipeline::apply_into`, `untile_into`, parallelized `hdr_canvas_bytes`), eliminating per-frame `Vec` allocations and redundant untiling passes (`1.74x` display pipeline speedup).
- **Documentation & mdBook (`docs/formulas.md`, `book.toml`, `docs/SUMMARY.md`):**
  - Added comprehensive reference documentation for all 28 fractal and procedural shape families and configured `mdbook` build support.

## 0.1.0 — 2026-10-17

- **Unified `wgpu` / `cuda` compute backend architecture:**
  - Added `Backend { Auto, Cuda, Wgpu }` to `RenderSettings` (`/render/backend`) and `Scene::render`, exposed in the Attribute Editor (`Render` section), Render Settings profile summary, and viewport status bar (`CUDA · <device>` / `WGPU · <device>`).
  - Extracted backend-agnostic scene preparation, parameter packing, LUT/object/light residency tracking, and tiled readback into `src/render_prep.rs`.
  - Implemented `WgpuEngine` and `WgpuTarget` in `src/render_wgpu.rs` and `src/render_wgpu.wgsl` on `gpu_info::shared_device()` with `OutOfMemory` and `Validation` error scopes, matching the 8×4 tile layout (`accum`, `albedo`, `normal`, `stats`, `active`) and full kernel entry point set (`world`, `world_fast`, `world_fast_bulb`, `world_direct`, `fast_<family>`, `full_<family>`, `direct_<family>`, `tally`, `adapt`, `tonemap`, `pick`).
  - Enforced strict no-silent-fallback backend resolution (`Gpu::resolve_backend`): `Backend::Auto` prefers CUDA when available and falls back to WGPU; explicit `Backend::Cuda` or `Backend::Wgpu` returns a diagnostic error if the requested backend fails.

## 0.1.0 — 2026-10-16

- **Direct display (`world_direct`):** `/render/display = Direct` now dispatches fractal-rs `world_direct` (and specialized `direct_<family>` on single-object scenes) instead of path tracing with 0 bounces: every world object is shaded with its own material and all directional lights plus SH sky irradiance and HDRI mips in one deterministic pass over a square stratum grid up to 16×16 (`DirectShading::MAX_GRID`, largest square $\le$ `Samples`), with adaptive sampling off and Direct-only profile controls under `/render/direct/*` (`ao_strength`, `ao_samples`, `shadows`, `shadow_softness`, `specular`, `spec_roughness`, `env_reflections`, `fresnel`).
- **Bounds display on Output refused:** `EffectiveRender::export_quality` refuses `Display::Bounds` on the `Output` profile in both the Render / Encode form and `ExportController::start` (`The Output profile shows Bounds: nothing to render; pick Path traced or Direct`), since Bounds clears traced geometry and draws wire cubes only in the viewport.
- **OutputSettings graph node and Profile / Template catalog:** Render / Encode binds both `Output` (`RenderSettings`) and `Output file` (`OutputSettings`) with Profile / Template catalogs and Undoable `/output/*` edits, backed by `video-io` (`native` / `cli`) and `ffmpeg-rs` (`hvc1` tag preserved).
- **Tab menu memory in `settings.json`:** `WorldUi` persists the Add menu's `History`, `Favorites`, and per-kind `Usage` counts in `Settings::add_menu`, preserving them across restarts and `File > New` / scene loads.
- **Adaptive sampling progress in the status bar:** when adaptive sampling is active on a multi-tile frame, the status bar reports converged tile percentage alongside sample counts (`50% tiles`) and shows active / total tiles plus threshold in the hover tooltip.
- **Queue-send error handling:** bookmark deletion in the browser only removes the entry when `io::Command::Delete` is queued (`Status::Error` on a full queue), and export coordinator / writer channels distinguish expected post-cancel disconnects from unexpected dropped terminal events.

## 0.1.0 — 2026-10-14

- Panels use the egui-dock-layout engine and export runs through video-io. Layouts saved by the previous dock are not read: the app reports it and starts from the default layout.
- One undo step per outliner eye sweep and per timeline work-area drag, instead of one per frame.
- Delete removes the outliner selection from the keyboard, as the trash button does.

- While RMB is held the keyboard flies the camera; once it is released, Q / W / E / R switch viewport tools and + / − resize the gizmo, even while the flight still coasts.
- Step the manipulator size with + and − while Move, Rotate or Scale is on. The value is Settings > Controls and is saved with the app.
- Edit a Hybrid's four steps in the Attribute Editor (Off, Mandelbulb, Mandelbox, Kifs fold, Inversion). Sub-formula rows follow the steps that actually run.
- Hide the Hybrid rows the kernel never reads: the Mandelbox and KIFS rotations, and the bulb bailout.
- Repeat a sphere or box mask as an array (Mask > Array, as Blender's Array): Linear steps copies by an offset in the mask's space, Radial places them on a ring around an axis (full circle, or a sweep in degrees), radial boxes optionally facing outward. The copies are one union in the kernel (fractal-rs world ABI 6, up to 32 copies) and are drawn in the viewport; Cells ignores it.

## 0.1.0 — 2026-10-13 (reissued)

- Animate Julia mix, orbit offset, fractional iterations and spherical inversion.
- Correct fractional Mandelbulb endpoint normals and guarded surface marching.
- Keep homogeneous and mixed-material MIS radiance identical by using explicit FMA contraction; enable the strict regression without changing tolerances.
- Include the verified scalar-arithmetic compiler floor correction and its pinned backend.
- Use the built-in Venice Sunset environment and two time marks for new scenes.
- Convert and validate the existing amethyst, box and mandelwhit operator templates.

The renderer's source suite passes 315 tests, with the strict published-dependency oracle verified separately. Real GPU gallery rendering and Windows/Linux CI passed before this reissue. The guarded marcher uses the existing distance-estimate assumption; no global Lipschitz proof is claimed. Native HDR viewport screenshot acceptance is still separate.

## 0.1.0 — 2026-10-12

### Viewport: selecting, creating and transforming

- **Picking:** a left click selects what is under the cursor: a fractal through one GPU camera
  ray (fractal-rs `pick` kernel: the frame's own estimators, transforms and masks), or the wire
  of a camera, light, mask, group or Bounds cube. Shift adds or removes, a click on nothing
  clears, Ctrl+click sets the camera's focus distance at the hit. Only shown, selectable kinds
  are picked; the outliner, timeline and viewport share one click rule.
- **Tab menu** (new egui-widgets-rs crate `egui-tab-menu`): Houdini's layout with Nuke's search
  ranking. Search under the cursor over cascading nested groups, All, Favorites and History;
  word starts ("e p" is Edit Poly), initials ("dm" is DeepMerge), substrings, the group path and
  keywords; favorites and usage break ties. The outliner's + Add and right-click Add (a child of
  the row) and a timeline layer's Add child show the same list.
- **Tools Q / W / E / R** with the egui-gizmo manipulator; a drag is one undo step; gizmo size
  and stroke in Settings > Controls.
- **Viewport kind filter and extras** (Blender): per-kind visibility and selectability on
  ViewportSettings (`/viewport/show|select/<kind>`), wire extras for masks, groups, the cameras
  other than the active one and the sun. The visibility menu stays open while toggling.
- **Display modes** per render profile (`/render/display`): path traced, direct (first hit
  only) or bounds (nothing traced); `/render/thinning` thins the fractals with a cell mask.
- **Mask nodes:** sphere, box and cell masks section the fractals of their scope (their
  parent's subtree, or the whole scene at the root); invert cuts instead (fractal-rs ABI 4).

### Camera and flight

- **Smooth look:** the mouse queues its turn and the view eases onto exactly that turn
  (Settings > Controls > *Look smoothing, s*), never past it: no coasting nose swinging to and
  fro. One look rate for smoothed and direct look.
- **Ctrl** eases the flight view to the nearest world plane or axis view (Settings: *Flight
  alignment*); Shift is fast, Alt slow. **L** switches horizon lock / free flight; the **wheel**
  moves the flying camera along its view.
- **CamClip** (the toolbar's camera slots) is application state, saved with a scene and
  replaced by a scene that carries one.
- The default layout and control values are the tuned session's (sensitivity 0.5, decays
  0.96 / 1.0 s, look smoothing 0.23 s, flip 48.6 degrees).

### Takes

- Every navigation gesture is recorded as a camera take; manipulator drags record transform
  takes. Any node plays a take through its attributes: `/take/clip`, `/take/offset` and a
  keyable `/take/speed` (a time warp).
- The Takes panel manages them (filter, pin, multi-select, clipboard, duplicate, delete, trim,
  retime, split, bake to keys, clip export / import) and has a record / pause switch; its list
  refreshes on every change.
- The timeline shows a take as a lane with its bar and as a band on its node's bar; both pick
  and slide the take.
- Take effects (Simplify, Smooth, Euler filter) make the rotation continuous first, so a
  recorded wrap at +-180 never becomes a full turn.

### Animation

- **Curve effects** on keys and takes: **Smooth** is a zero-phase Butterworth low-pass (cutoff
  in Hz, order, blend; Blender's / MotionBuilder's smoothing), which keeps the timing and the
  amplitude of the motion below the cutoff; **Simplify** refits within the error and keeps the
  extrema as flat keys and the corners as broken keys; **Euler filter** removes flips.
- Timeline: **Shy** layers (After Effects), F fits like the Fit button, **U** shows the animated
  and **U U** (a keyboard double tap, a hotkey-system feature) the modified properties.

### Scenes and files

- File > New (Ctrl+N), Open (Ctrl+O), Save (Ctrl+S), Save as (Ctrl+Shift+S); menu shortcuts come
  from the binding table. A scene made from a template, preset or bookmark, and every Save As
  copy, is its own document.
- The sun disc's visibility is a light setting (`/lighting/sun_disc`).

### Rendering

- Denoise every 32 samples by default; quality profiles default to 32 samples; denoise quality
  Fast or Balanced; render-rs's shared host denoiser with one albedo guide (a missed camera ray's
  guide is the sky it shows).
- Scrubbing after a completed frame renders the new frame live.
- Kernels from fractal-rs: OFX HDRI, leave restart, pixel-cone start, point sun, the shared
  Owen-Sobol sampler, world-march sphere culling, cheaper cell masks.

### Interface

- **`** (the key left of 1, ё on a Russian layout) hides the panels; Tab is the Add menu.
- Render / Encode and Settings > Render & Viewport lay their rows out on one grid.

### Build

- Release archives embed cubins for sm_75 / 86 / 89 / 120 (cold module load 0.26 s instead of a
  PTX JIT).

## 2026-10-09

### Environment orientation

- **Fix: the lat-long environment was mirrored** (u fell as the view turned right). Lookup and
  importance-sampling inverse now share `path_sampling::env_uv` / `env_dir` with ofx-fractal's
  convention: `u = 0.5 + (atan2(z, x) + rotation) / 2pi`, `v = acos(y) / pi`. Scenes that use an
  environment look mirrored relative to before (no rotation can compensate a mirror); positive
  Environment rotation makes the image content turn left in the view.

### Window screenshots

- **F12** / File → *Window screenshot*: the whole window (viewport, panels, menus) at its physical
  resolution as a linear BT.709 EXR (`whiteLuminance` = reference white) and/or a 16-bit PQ / BT.2020
  PNG with `cICP`, `mDCV`, `cLLI`. Reference white: the monitor's SDR white on HDR, else BT.2408's
  203 nits. Captured by the present pass from the frame after the request, read back and written on
  the file worker through the viewport snapshot's encoders (`exr_io::write_rgb`, `write_png`).
- `FRAC_SNAP` uses the same capture request (no `ViewportCommand::Screenshot`, no blocking readback
  on the window's thread); failures surface in the status line and the log, and a failed
  `FRAC_SNAP` exits non-zero. `Ctrl+Shift+S` is a second binding (F12 is the Windows debugger
  break key under an attached debugger); a request while one is armed is refused.
- Display EXR (viewport snapshot, `--display-exr`): `whiteLuminance` is now the nits of 1.0 in the
  same frame's HDR10 PNG (100 for absolute HDR-view light, the SDR white for relative light), no
  longer always 100; one writer, `render_service::write_display_exr`.

### Render settings as graph nodes

- **RenderSettings / QualitySettings / ViewportSettings / OutputSettings** are document nodes
  with Profile / Template catalogs (Settings → Render & Viewport), edited in the Attribute
  Editor. Moving, Still, Manual and Output bind render profiles; Auto switches Moving / Still
  on motion with a settle delay, Locked uses Manual; Pause and Freeze hold the viewport.
- The viewport toolbar labels the profile menu with the binding it renders (Moving / Still /
  Manual) and lists profile, method, samples and resolution in its tooltip.
- **OutputSettings** holds the export recipe (format, encoder, size, QP / CRF, PNG encoding,
  HDR peak, PNG video, OCIO override, denoise at completion); Render / Encode binds Output render
  and Output file and authors its edits into the node with Undo. Preferences keep only the job
  (file name, frame range, frame rate). An OCIO override of the wrong output kind is refused.
- Details: [docs/render-profiles.md](docs/render-profiles.md).

### Animation and authoring

- Keys live on curves-rs Tracks (per-side tangents, a *New key type* setting); the camera orbit
  integrates its animated speed exactly. Preferences moved onto the attribute grid; Reset to
  default works for host-edited rows. Old-scene loaders and migrations were removed.
- Camera recording (transform, focus, zoom, f-number) and five camera slots on the toolbar.

### Renderer

- Mandelbulb DE boundary narrowed to the world inverse affine: single-bulb scenes about 27%
  faster (needs the cuda-oxide fork's `noinline` support, `be40bf2`); other routes unchanged.

### Build and CI

- `python bootstrap.py ci`: toolchain, `cargo fmt --check`, `clippy --all-targets -D warnings`,
  tests without a GPU, a release build for sm_75 and `dist/warpbro-<version>-<platform>.zip`.
  GitHub Actions runs it on Windows and Linux; a `v*` tag publishes both archives.
- Tests that need a CUDA device are named `cuda_*`, other GPU APIs `gpu_*`.
- A release archive needs one `WarpBro --warmup-cuda` after unpacking (README, *CUDA startup*).

## 2026-10-04

### PNG export video (ffmpeg stopgap)

- The PNG export's **Video** option encodes the finished sequence with the `ffmpeg` on PATH:
  ProRes 4444 XQ `.mov` (10-bit, the most `prores_ks` takes) or HEVC 10-bit `.mp4`, tagged
  like the PNGs. An HDR10 HEVC carries the
  mastering display and the clip's MaxCLL / MaxFALL, aggregated from what the PNGs measured
  (`render_service::HdrLevels`, `egui_display::screenshot::Capture::content_light`). Written
  through `AtomicOut` (temp sibling, published when ffmpeg succeeds).
- Saved settings compare the whole `ExportSettings`: a change of any export field is saved. Until ffmpeg-rs carries HDR (`ffmpeg-rs/BUG3.md`).
- FPS and Quality are one grid row each for the Video format and the PNG's video.
- SDR video (the built-in HEVC and the PNG export's video) is encoded for BT.1886 and tagged
  BT.709 (1/1/1): `color::bt1886_code` (`L^(1/2.4)` of relative display light) replaces the sRGB
  codes the HEVC carried under an sRGB tag (13), which QuickTime and ProRes headers do not know.
  A video display now shows the light the viewport shows; QuickTime shows BT.709 at about
  gamma 1.96 (lighter).
- Test: an HDR10 PNG of the ACES 2.0 500-nit P3 view records the measured peak in `mDCV` and keeps
  colour outside BT.709.

### Snapshots, slot buttons, Render / Encode panel

- Viewport snapshot: a camera button on the toolbar (click: as the monitor shows it; right click and
  File: SDR PNG, HDR10 PQ PNG, display EXR), one `Frame::save` path. The monitor is read from
  `egui_display::DisplayState` when saving (`Monitor`): on an HDR monitor an SDR view's white is
  written at the monitor's SDR white, so the file is as bright as the screen (no HDR monitor:
  BT.2408's 203 nits).
- One display-light model (`color::DisplayLight`): an HDR view's light is absolute with its peak
  measured on the OCIO transform itself (a very bright probe through the view's tone curve), not
  parsed from the view's name; `render_service::hdr_scale` turns it into file nits for every PNG
  writer. An HDR PNG export records the rendered view's peak. The export renders through the
  scene's view when it is an HDR view of the right kind, else through the view whose measured peak
  is nearest the export's HDR peak (no view-name parsing). An OCIO export turns the legacy Reinhard
  curve off, which would bypass the output transform.
- One file-name module (`fs_name`): stems keep any script ("Медная турбина" -> `медная-турбина`),
  Windows device names get `_`, a typed export name is checked like the filesystem would; every
  sequence numbers before the whole suffix (`shot.000042.pq.png`).
- Attribute hover hints: `egui-attr-grid` `AttrField::hint`, filled from one table
  (`world::attribute_hint`) for the Attribute Editor and Render settings; a test fails for any
  attribute without one.
- **Changed default:** CamClip and colour presets now restore on left click and store on right
  click; Settings → Controls → Swap copy/paste mouse buttons restores the old layout for both.
- Render / Encode: one grid, the settings every format shares once, then the Format row and that
  format's options.

### Sphere tracing: an unresolved march has one policy per ray (BUG1)

- `march` reports `Hit`, `Miss` or `Unresolved` (out of steps inside the interval); the integrator
  decides: a camera ray shows the background (as in Mandelbulber and Fragmentarium), a bounce ray
  ends the path (an unknown direction brings no light - its environment would leak into crevices),
  a shadow ray counts as blocked. Every unresolved march is counted for the status bar. A camera
  ray used to take its closest sample within a pixel (Keinert et al. 2014, Enhanced
  Sphere Tracing 3.2, a real-time technique): on BUG1 frame 27, 37% of the primary hits were such
  samples - 52% of them rays passing the surface, 48% lying 0.3 scene units before the real hit,
  normals ~48 degrees off. WarpBro's opt-in `ofx-direct` kernels keep Keinert's rule at his half
  pixel. The OFX plug-in builds from its own copy (`ofx-fractal/kernels/source`), not changed here.
- The longest step is a fixed share of the ray's interval (`STEP_CAP_STEPS = 256`, the former
  default exactly) instead of `2 span / max_steps`, so the step budget no longer shortens steps.
- Every preset's step budget is `DEFAULT_MAX_STEPS = 4096` (was 256, KIFS 128). Only rays that
  need the steps pay for them: on frame 27 primary rays alone take 47.4 ms against 37.1 ms at 256,
  the full render with 6 bounces 958 ms against 978 ms (no phantom paths to shade). The March steps
  slider goes to 16384. The status bar reports the share of samples out of steps (`Target::unresolved`,
  `tally` kernel); the per-pixel `moment` buffer became `stats` [luma², unresolved samples].
- Glass interior probes (`Render::glass_probes`, Render settings, default 256 as before): the
  probe count of an exit through glass whose field is zero inside. It is the resolution of
  interior walls, not a step budget: tied to the 4096-step budget a glass Mandelbulb rendered
  10-30x slower and visibly darker (more walls found), so the trade-off is an explicit setting.
- The out-of-steps share is reduced on the GPU to 4096 f64 partial sums (64 KiB readback per batch
  at any resolution).
- Saved scenes keep their budget and now show misses where they showed phantoms (the status bar
  warns). The local user templates in `~/.warpbro/templates` were raised from 256 to 4096 by hand.

### Rendering in ACEScg

- The tracer works in linear ACEScg (AP1, ACES white) instead of linear Rec.709. Authored colours
  (materials, palettes, sky, sun, lights) stay Rec.709 and are converted once at upload
  (`Scene::pack`, `palette::build_lut`); the Rec.709->AP1 matrix is built by vfx-ocio (Bradford) and
  matches the OCIO studio config. The library's emissive preset (authored in ACEScg) is stored as
  its Rec.709 equivalent, so it reaches the kernel unchanged.
- Environment EXRs are converted from their `chromaticities` (BT.709 when untagged); `.hdr` is Rec.709.
- Luminance (light selection, specular probability, saturation, environment importance sampling)
  uses the AP1 weights (`SS_LUMA`, the same as the Standard Surface lobe selection).
- OCIO input is always `ACEScg`; the Colour panel's Input choice and the persisted `input` field are
  gone (old scenes still load). OCIO-off / Reinhard paths convert AP1->Rec.709 before the sRGB OETF.
- Scene-linear EXR sequences are tagged with AP1 chromaticities; the display-light EXR stays BT.709.
- Expected differences: saturated colours under GI, saturation != 1, and the noise pattern (light /
  lobe probabilities) change; neutral scenes under a white sky render the same within noise.

### OpenEXR through exr-core

- Every EXR read/write goes through `src/exr_io.rs` over our `exr-core` (exr-rs, 1:1 OpenEXR port)
  instead of crates.io `exr`: sequence frames, the display-light "Save view" EXR (now one writer
  shared by `render.rs` and `render_service.rs`), lat-long environment maps and the CUDA glass probe's
  checker environment. Files are float32 R,G,B, ZIP, tagged with `chromaticities`
  (+ `whiteLuminance` = 100 nits on the display export); environment maps are size-checked from the
  header before any pixel is read; an existing file is refused unless overwrite is granted.
- egui-widgets-rs pinned to `6afc5cb` (egui-display writes EXR through exr-core). `cargo tree -i exr` is
  empty.

### Glass and absorption

- Add keyable Material-node transmission, transmission color, extra roughness, and world-space absorption depth.
- Correct glass preset translation, promote transmissive Fast materials to Full dispatch, and connect existing Standard Surface refraction with enter/exit tracking.
- Add bounded interior exit search for signed and exterior-only fractal fields; unresolved exits terminate rather than leaking sky.
- Apply Beer-Lambert absorption to traveled interior segments, including internal reflections, without double-tinting interfaces.
- Add GlassBottleGreen and GlassWaterGreen; the catalog now has 69 presets in 12 categories.
- Invalidate preparation, accumulation, and preview identities for every new material field.
- Add missing controls to older node schemas while preserving existing authored values and keys. Reapply old glass presets explicitly to adopt corrected transmission.
- Document single-medium and probe-resolution limits in [the glass guide](docs/glass.md).

### Render startup

- Exclude the eight unused OFX Direct CUDA entry points from default WarpBro builds with the opt-in `ofx-direct` feature; enable them with `cargo oxide build --features ofx-direct`. Preserve the separate OFX plugin sources and artifacts. See README, *CUDA startup*.
- Verify both Direct feature variants: default PTX has 20 entries and no Direct entries; opt-in PTX has 28 entries with eight Direct entries. Isolated cold-cache loading fell from 215.7338802 s to 76.6563534 s in this run (about 2.8×); concurrent load differed, and cold startup remains above 5–10 seconds.
- Warm the CUDA driver's JIT cache for the exact executable during bootstrap builds, before reporting success; add `--warmup-cuda` and a packaging opt-out.
- Validate the constant-memory parameter block before reporting the CUDA worker ready. Initialization failures now fail the default bootstrap build.
- Keep the tested PTX path: cubin materialization was rejected after a missing-parameter-symbol failure and an excessively slow compiler workaround.
- Return parameter-upload failures as render-target errors instead of panicking the shared worker.

The accepted production build and CUDA warmup passed. The following native launch loaded/validated kernels in 87.5814 ms; viewport, material preview, Gallery, and OIDN rendered. The baseline preset regression failed as expected. The release suite passed 211 tests with 8 ignored probes (62.07 s); the separate glass visual probe passed and its six images were inspected. The targeted CUDA glass regression covers signed/unsigned geometry, legacy/World dispatch, and green absorption.

## 2026-10-03 workspace checkpoint

### Changed

- Keep the Timeline ruler and outline header fixed during vertical scrolling; layer names, bars, and property lanes remain synchronized beneath them.
- Pin every egui-widgets-rs dependency to the same SSH revision, `afad4c31f5066f34eca69994248a33735874fb12`, which combines aligned Attribute Editor APIs and the pinned-ruler extension.
- Add separate CUDA-context and embedded-kernel startup timings. Successful render checks reproduced long module loading under concurrent system load; startup optimization remains pending.
- Add current workspace and startup guides and reconcile README references with the implementation.

### Existing workspace features documented in this update

- Unified final/draft cached preview commands: Ins, Shift+Ins, and Ctrl+Shift+Ins; completed native viewport frames populate the final RAM cache.
- Green final and blue draft cache coverage in Timeline, with bounded memory and distinct quality modes.
- Universal node Attribute Editor and explicit material assignment through object properties, card menus, or **Apply to object**.
- Adaptive workspace/preset galleries, shared compact layout metrics, scoped hotkeys, and one Undo transaction per numeric gesture.
- Shared renderer-independent material catalog with 67 presets across 12 categories, including the expanded metals.
- Graceful partial-movie finalization on cancellation and explicit GPU/software encoder selection, as recorded in the export follow-up.

### Validation

The production release build passed. The release test executable passed **199 tests, 0 failed, 7 ignored** on the final repeat (72.71 s). The first run had 198 passes and one 90-second export-cancellation timeout under load; its isolated repeat passed in 1.39 s. The seven ignored GPU tests were not rerun in this update. The rebuilt and retried 32×32 legacy headless checks completed successfully. Shared Timeline, attribute-grid, and layout/configuration tests passed after combining the toolkit branches. See CUDA startup (README, *CUDA startup*) for exact timings and load caveats. Earlier full-suite counts and native-check limits remain in the dated plans.

Disk preview caching, Curve Editor integration, and CUDA compiled-module caching remain open. The subsequent glass update is described above.
