# WarpBro: agent notebook

> Instructions to myself: keep this file current. Record here every significant fact about the
> crate (what it is, how it works, where things live, traps, open TODOs). Update it in place,
> compress outdated parts into a short changelog, delete what no longer applies. Synced `2026-12-13`
> against `sl-studio` `preset-warpbro` (`egui-widgets-rs@ca2de74`), `NVIDIA/cuda-rust` v0.5.0 (`6450374d9b`),
> `render-rs@b2f5e3e7`, `fractal-rs@a74abbb`, `nv-rs@008783a7`, `camera-rs@d875c8d0`, and crates.io `gpu-info-rs 0.1.5`;
> re-check line anchors with grep before trusting a number.
> Backlog & active roadmap: [PLAN.md](PLAN.md). CUDA-oxide migration notes: [CUDA_OXIDE.md](CUDA_OXIDE.md).
> Mermaid versions of the diagrams: [DIAGRAMS.md](DIAGRAMS.md).

## What it is

WarpBro is an egui desktop browser / animator for path-traced 3D fractals (28 DE families) built on
top of the shared `sl-studio` widget (`egui-widgets-rs/crates/sl/studio`, `features = ["preset-warpbro"]`) and the
shared `animation-rs` animation/attribute substrate (`animation` crate: `time`, `anim`, `attrs`
(`AttrValue`, `Attrs`), `transform`, `keys`, `curves`, re-exported via `sl_studio::world`).

`sl-studio` knows nothing about fractals or fractal formulas (`sl-studio` has zero
`fractal-*` dependencies; shared studio ABI, environment, and Standard Surface material presets live
in `render-rs`: `pt_integrator::studio_abi`, `render_env::studio`, and
`standard_surface_bsdf::presets`). WarpBro plugs in as a hot-pluggable
`sl_studio::StudioModule` (`WarpBroFractalModule` in `src/engine.rs`, passed via
`StudioConfig { modules: vec![Arc::new(engine::WarpBroFractalModule)], .. }`) and registers:
- **`"Fractal"` scene node (`src/fractal_node.rs`, `FractalNodeSpec`)**: implements
  `NodeTypeSpec` v2 (`payload_kind() -> NodePayloadKind::SdfField`), registered via
  `WarpBroFractalModule::node_specs` and `sl_studio::node_spec::register_node_type`. When a
  `"Fractal"` node is present and visible in the graph, it evaluates into `scene.objects` and
  renders; when absent or hidden, `scene.objects` is empty (`P_OBJECT_COUNT == 0`) and
  `sl-studio` renders only the 3D studio environment (sky/HDRI + 3D grid + gizmos).
- **Two compute backends (`src/engine.rs`, `WarpBroComputeEngine`)** rendering the same packed scene
  ABI (`fractal_core::params`, `P_COUNT`, all 28 DE families `0..27`):
  - **CUDA**: Rust kernels from the `fractal-rs` git dependency (`fractal-kernels`), compiled to PTX
    by the `cuda-oxide` rustc backend and linked in with `#[cuda_module]`. All 28 families.
  - **WGPU**: WGSL port (`src/formulas.wgsl` injected into `sl-studio-render` via
    `render_wgpu::set_custom_shader_hook`) on the shared `gpu_info::shared_device()`. All 28
    families. One shader module per family plus a dynamic 28-way module for mixed-family worlds.
- **Built-in templates (`src/templates.rs`, `src/presets.rs`) and 38 gallery presets
  (`Scene::fractal_gallery`)**: injected into `sl_studio::StudioConfig` and
  `sl_studio::templates::register_builtins`.

Build only through cuda-oxide (`cargo oxide build`, `python bootstrap.py b`); type-check with
`FRAC_ALLOW_PLAIN_CARGO=1 cargo check --all-targets` or `python bootstrap.py c` (build.rs skips the
backend check for clippy / rust-analyzer). Tests need `--release` (debug device codegen of
`fractal-kernels` fails): `cargo oxide test -- --release --locked -- <filters>`. GPU-free suite:
`--skip cuda_ --skip gpu_` (libtest `--skip` is a substring match; device tests start with
`cuda_` / `gpu_` and no other test name may contain them, enforced by
`test_gpu::device_prefixes_only_start_test_names`).

## Module map

All shared studio UI, dock panels, Outliner/Timeline/Attribute Editor/Curve Editor, `appbus`
two-layer nervous system (`EventBus` + `StateSlot<T>`), loopback HTTP control, `WorldDocument`
graph/undo, `RenderService`, `PreparationCache`, OCIO display pipeline, OIDN denoiser,
`PreviewController`, `ThumbnailCache`, and `ExportController` live in
`egui-widgets-rs/crates/sl/studio` (`sl-studio`, `sl-studio-core`,
`sl-studio-scene`, `sl-studio-render`), backed by `render-rs` (`pt-integrator`,
`render-env`, `standard-surface-bsdf`) and `animation-rs` (`animation` crate: `time`, `anim`,
`attrs`, `transform`, `keys`, `curves`). `warpbro-rs` keeps a clean direct dependency graph
(`sl-studio`, `animation`, `fractal-core`, `fractal-kernels`,
`cuda-core`/`cuda-host`/`cuda-device`, `curves`, `egui`, `sl-config`, `glam`, `log`,
`anyhow`, `env_logger`, `serde`, `serde_json`, `sha2`) after dropping unused direct `playa-*`,
`video-io`, `vfx-ocio`, `exr-core`, `wgpu`, `bytemuck`, `gpu-info`, etc. dependencies.
`warpbro-rs/src/` contains only the 10 fractal domain files:

| Area | Files | Role |
|---|---|---|
| Entry & CLI | `main.rs` | `engine::init_warpbro()`, CLI modes (`--gallery`, `--bench`, `--world-bench`, `--animated-fixtures`, `--warmup`), else `sl_studio::run_with(StudioConfig { modules: vec![Arc::new(engine::WarpBroFractalModule)], ... })` |
| Compute engine & module | `engine.rs` | `WarpBroFractalModule` (`StudioModule`), `init_warpbro()`, `WarpBroComputeEngine` (dual CUDA `fractal-kernels` + 28-family WGPU `WgpuEngine` implementing `sl_studio::render::ComputeEngine`), `warpbro_shader_hook` |
| `"Fractal"` node & ABI | `fractal_node.rs` | `FractalNodeSpec` (`NodeTypeSpec` v2, `NodePayloadKind::SdfField`), 28-variant `Formula`, `FractalSceneExt` over `Scene::custom`, 38-preset `fractal_gallery()`, and `pack_object` (`P_COUNT` kernel ABI) |
| Formula registry & WGSL | `formulas.rs`, `formulas.wgsl` | Declarative 28-family metadata table (`FORMULAS`), extended parameter structs/packing (`EXT_SLOTS`), and 28-family WGSL distance estimators |
| Templates & presets | `templates.rs`, `presets.rs` | 14 built-in templates (`BUILTINS`, `ANIMATED = 0..5`) and procedural 250-frame animated `WorldDocument` builders |
| Benchmarks & parity tests | `render_bench.rs`, `parity_tests.rs`, `test_gpu.rs` | Evaluated world/family A/B benchmarks, CUDA vs WGPU per-pixel/ray-beam parity suite, and `cuda_`/`gpu_` test-prefix guard |

## Ownership and per-frame loop (app shell)

```
main.rs:main --> app::run --> window::run
  sl_window::run: ctx.run_ui -> Window::ui -> App::ui -> paint -> present -> Window::presented (window shots)

App owns:
  world: WorldEditor (world.rs:356)   document + undo/redo     <- the ONLY authored state
  scene: Scene = document.snapshot(playhead)                  <- evaluated per-frame scratch copy
  renderer: RenderService (render_service.rs:393, worker thread owns Gpu)
  io: IoService (io_service.rs:102, file worker)   preview: PreviewController   export: ExportController
  colour: ocio::State (UI; the document owns the selection, refresh_scene mirrors it with set_sel)
  event_bus: playa_events::EventBus; UI and REST publish app_control::Event<UiCommand>

App::ui per frame:
  sync_preview -> world_ui.advance (playhead) -> refresh_scene (snapshot if (graph id, revision, frame) changed)
  poll_control starts HTTP transport -> handle_events drains the App-owned Playa EventBus
  hotkeys::consume (GLOBAL table first, then panel scope) -> emit_app -> handle_events
  poll_events <- renderer (Frame | Picked | Thumbnail | Error) ; io polls
  panels read evaluated state and edit transient widget drafts -> typed UiCommand intents
  handle_events at explicit frame boundaries -> dispatch_command:
    Action::App -> handle_app_action; Action::World -> world_events::apply;
    Action::Take -> handle_take_action; Action::Query -> control_query
  accepted actions -> WorldEditor / navigate_camera / worker requests -> refresh_scene
  record_take / preview intents -> bus; WorldAction::FinishEdit {held} -> bus -> handle_events
  save_settings -> io
```

Rule: `self.scene` is evaluated scratch; widget drafts are transient. Widgets, hotkeys and REST
publish the same `app_control::Event<UiCommand>` to App's Playa EventBus. `UiCommand` carries
`Action::{App, World, Take, Query}` plus captured document/frame and, for camera intents, active-camera
identity. Deferred dispatch validates that context before applying state; delayed actions for a closed
document or replaced camera fail instead of editing a different target. Concrete node/take/material
targets are captured with the intent. HTTP commands default to current dispatch-time context.

`app_control` supplies HTTP parsing, typed decoding and one-shot acknowledgements, not another
application-command queue. Its parser `mpsc` carries HTTP sockets only; reply `mpsc` carries results
only. Both UI and HTTP use Playa `try_emit`: a full EventBus rejects admission without evicting an
older accepted action. Apply mutations in the central handlers, never in a widget or an immediate
EventBus subscriber. Draft deltas merge onto current accepted state rather than replacing unrelated
intervening edits.

`emit_retained` holds a rejected terminal event, drains this same EventBus and retries admission;
it does not apply the action directly or create a second command queue. Scene/Bookmark completion
DTOs use this path; Take imports also retain the request's original document. Scene-save identity
and document changes are staged until the I/O worker accepts the request, and admission errors
propagate to HTTP. The dock renders an immutable layout clone while App keeps authoritative layout
ownership, so dispatch cannot save a temporary empty tree or overwrite a newly restored layout.
Picks evaluate the accepted frame and effective viewport profile after cancelling playback/preview;
late results are guarded by document, active camera, frame and revision.

## World document and edits

```
FILE --io_service::decode_scene--> WorldDocument::decode_json (strict: node_shape, check_format, validate)
NEW  --WorldDocument::from_scene--> seed settings nodes + Fractal, Camera, Sun, Environment, Material

WorldDocument: graph (playa_graph::SubnetFile: nodes{uuid -> type, parent, host: Attrs, gpu: JSON template,
               discrete, material, take}), bus_slots{world, layer_order, output_render, viewport/output settings},
               active_camera / active_environment, first/last/fps, marks; takes + camera_slots outside undo.
               Animation & attribute primitives (`time`, `anim`, `attrs` (`AttrValue`, `Attrs`), `transform`,
               `keys`, `curves`) come from `animation-rs` (`animation` crate) and are re-exported via
               `sl_studio::world`.

EDIT: WorldCommand (world.rs:188) -> WorldEditor::execute_edit(cmd, gesture) (415) -> apply_edit (471)
      -> apply (812) -> set_attribute (4550) -> validate_render_profiles (3361, Err = rollback)
      -> record_edit (453): gesture = one pending step, else undo.push(before)
EVAL: snapshot(frame) (5393) = snapshot_with_render_profile(output_render, frame, View::Output) (5426)
      attribute_value (4390) / world_matrix (5122) <- take_trs <- take_frame (time warp)
      effective_render (3104) = RenderSettings profile + ViewportSettings look
```

## Render dataflow

```
WorldDocument --snapshot_with_render_profile--> Scene --Scene::pack--> [f32; P_COUNT]
  viewport: app.rs step_viewport -> ViewportRequest -> RenderService::request_viewport (single-slot mailbox)
  export:   export.rs coordinate_export -> Command::RenderExport{reply}     thumbnails: Command::Thumbnail
  preview:  preview.rs -> BeginPreview / CacheViewport / Seek
run_worker (render_service.rs; line anchors above predate the compiler/cache additions) owns Gpu:
  pipeline_ready -> WgpuShared::ready -> CompileTicket -> warpbro-shader-compiler
    pending: keep the render job; compile once, retain errors, wake app when finished
    ready: continue on the sole render worker (no second render worker)
  Gpu::step_with_display (render.rs:779)
    resolve_backend_for_scene (295): Auto -> CUDA, WGPU for extended families / no CUDA
    PreparationCache::get (render_prep.rs:374) -> PreparedScene (WorldUpload: params, objects, masks, lights)
    trace: CUDA kernels (world / world_fast / world_direct / per family) | WgpuEngine launch_* (render_wgpu.rs:
           trace_entry -> TraceEntry {world, shade, family} -> the family's module, compiled on first use)
    adapt (active tiles) / tally (unresolved) / process_denoise (OIDN: GpuDenoiser on WGPU, HostDenoiser on CUDA, denoise::State::due cadence)
    display: tonemap -> ColorPipeline::apply_into (OCIO) -> Target.light / Target.pixels
             (skipped while Target.display_key matches: exposure, saturation, reinhard, Sel and
             the config load Ocio::serial; transforms cached per selection + load)
    end of step: Gpu::stamp waits for the backend's work, then records last_ms / last_spp:
             Batch::Budget sizes the next batch from that GPU time (launches are async; stamping
             the submit time made thousands-of-samples batches and multi-second stalls)
  Frame::snapshot (render_service.rs:144) -> publish_frame -> UI texture | ExportFrame -> writer
```

The status bar shows `Preparing shader · <seconds>s · <entry>` during WGPU pipeline preparation;
Auto scenes using extended families are labelled WGPU. This separates compilation waits from sample
progress; it does not promise a navigation frame rate. `render_diagnostics` exposes active/recent
compiles and thumbnail-cache counters through the [local REST API](docs/reference/rest-api.md).

All gallery, bookmark and material thumbnails use `thumbnail_cache::ThumbnailCache` with `DiskCache`
at `<profile>/cache/thumbnails` (`~/.warpbro` or `WARPBRO_HOME`), bounded to 256 MiB by oldest-write
eviction. Entries contain CPU display pixels, with a versioned binary header, extent and SHA-256
validation; writes publish through a temporary file and rename. Invalid entries regenerate.
Content-addressed keys include the exact packed scene ABI, transforms/masks/lights, palettes, quality,
backend, SPP/seed, the actual resident environment-map fingerprint, OCIO processor cache IDs and the
renderer/source fingerprint (including Cargo.lock). Labels, document UUIDs and GPU handles are not
pixel identities. These are thumbnail entries, separate from the RAM-only timeline preview cache.
Completed thumbnail jobs retain completion under event-queue backpressure; cached-hit and failure
terminal events have a pending slot rather than disappearing when the event queue is full.

## Colour and export

```
Scene.colour (ocio::Sel) -> color::ColorPipeline (render worker) -> light (linear 709 display) + sdr codes
ExportController::start (export.rs:849) -> coordinate_export thread -> RenderExport per frame
  -> ExportWriter thread: EXR (exr_io::write_exr, ACEScg radiance) | PNG/JPEG/TIFF (video_io::still)
     | video (HevcSink -> video_io::native encoders) | PNG sequence + ffmpeg (video_io::video::encode)
IoService thread: settings / scenes / bookmarks (tmp + rename), frame and window shots, templates, takes
```

## Invariants and traps

- No legacy data compatibility (operator rule): no migrations, serde aliases or compat defaults
  (the migrations were removed after converting the shipped templates once).
- WGSL is a hand port of the CUDA kernels; `parity_tests::cuda_wgpu_primary_guides_agree_per_pixel`
  compares them but has not run on a GPU yet (tolerances unmeasured). Any kernel change must land
  in both.
- `denoise::State::due` mutates the cadence: call it exactly once per step.
- Render errors on the worker must reach the requester as a typed event; never leave a job waiting.
- Diagnostic wake clones the shared wake handle before calling it; never wake the UI while holding
  the diagnostics wake mutex.
- A pending shader ticket must not consume the render worker with an inline driver compile; failures
  remain terminal for that ticket. The compiler is separate from the sole owner of render targets.
- Pipeline-cache persistence is driver-specific. `gpu-info` is unified on crates.io `gpu-info-rs = "0.1.5"`
  (no `[patch.crates-io]` git override), retaining the cache-persistence guard fix and providing
  `gpu_info::create_compute_pipeline` / `create_render_pipeline` used across `sl-studio-render` and
  `examples/pipeline_cache_probe.rs`.
  Verify accepted cache contents and reuse across restart; a large old disk file alone proves neither.
- UI/REST admission must use reliable Playa EventBus `try_emit` (upstream `72ed08b`); do not add a
  parallel application queue or fall back to an emitter that evicts accepted actions on overflow.
- Undo granularity is one open edit per gesture id; text fields and drag values need a gesture.
- egui: nested `ui.input` inside `hotkeys::active` deadlocks; read `active` first.
- Many sources are CRLF; scripted replacements must match `\r\n`.
- Tests: `cuda_*` need a CUDA device, `gpu_*` another GPU API, and no other test name contains
  them (`test_gpu::device_prefixes_only_start_test_names`); hosted CI skips both.
- Fractal custom branches are parsed, never defaulted: `FractalNodeSpec::prepare`
  (`FractalParams::parse`) runs whenever a `Scene` is built from them (decode, every edit with
  rollback, every snapshot per shown node, `edit_fractal`), and `sl-studio`'s `CustomBranches`
  keeps the parsed `FractalParams` next to the JSON. Radii, family, label and packing read that
  model; nothing re-reads the JSON, and a scene with broken branches cannot exist. Read a
  fractal through `FractalSceneExt::fractal()`, change it through `edit_fractal` (fallible).
  A new custom key goes into `FractalParams` (field, `new`, `parse`, `branches`).
- The renderer label comes from the frame (`Frame::renderer` = resolved backend + device,
  `ComputeEngine::device_name(backend)`), never from the requested backend or a name fixed at
  engine construction. Benches report it per case (`render_bench::renderer`).
- Integer formula leaves (`u32` fields: `octaves`, `fibers`, ...) are found from the presets'
  JSON (`integer_formula_leaf`), validated as whole numbers and keyed discretely: a float there
  (even `3.0`) fails `Formula::deserialize`.
- Enum choices come from the enums' `ALL` arrays (`formulas::enum_choices!`): a new variant goes
  into `ALL`, never into a string table.
- The WGPU backend is `sl-studio-render`'s `WgpuComputeEngine` (delegated); WarpBro adds only the shader
  hook. Unknown family codes are a miss in WGSL and CUDA alike.
- Keep [native CUDA packaging](CUDA_OXIDE.md#native-cuda-packaging) tied to the linked executable.
  Export kernel PTX and the post module with `--export-cuda-ptx DIR`. Preserve the matching
  `WarpBro.cuda/` directory, including `.warpbro-aot` and raw digest files, on install
  and in native archives.
  Upstream ignores the old fork's `CUDA_OXIDE_CUBIN_ARCHS`.
- Bootstrap requires native startup modules when it detects local targets. Direct
  `--warmup` can still succeed on WGPU when CUDA fails. For a native release check,
  set `WARPBRO_REQUIRE_CUBIN=1` and run `WarpBro --warmup --all` on each target GPU.
  Unknown CLI options remain errors.
- Clip radii are derived, not fixed: `mandelbox_reach` / `kifs_reach` (`fractal_node.rs`) give
  a ball that holds the set from the instance parameters, and the clip is the max of that and
  the framing-based one. A new parameter that moves a set outward needs the same treatment,
  and a check like `tests::mandelbox_and_kifs_clips_hold_the_set` (CPU escape-time probe).
- Slider/hard ranges must not exceed the clamps the estimators apply (WGSL and
  fractal-kernels), or part of the range does nothing (plan1 L4).
- The machine is shared: before a cargo run, message the build coordinator session and wait
  for its go-ahead; JOBS=4, INCREMENTAL=0 (see the project memory).
- `cargo` shares `target/` with other agent sessions on this repo; a build may block on the
  directory lock for minutes. Check for a running `cargo` before assuming a hang.

## TODO

- [x] Migrate `warpbro-rs` onto `sl-studio` with extensible `WorldKind::Custom("Fractal")` (`FractalNodeSpec`) and pluggable `ComputeEngine` (`WarpBroComputeEngine`).
- [ ] CUDA / WGPU parity verification & zero-spill launch bounds tuning across all 28 families (see [PLAN.md](PLAN.md) Section A).
- [ ] Render pacing and the GPU display path stages 0..4 (two-batch ring, async readbacks, GPU tonemap/OCIO, zero-copy present; see [PLAN.md](PLAN.md) Section B).
- [ ] oiio-rs CUDA OCIO on the film (`plan-cuda-oxide.md` in `oiio-rs`, feeds into Stage 3).
- [ ] Complete `.ok()` sweep part 2 (`nodes() -> Result`) & resolve operator decisions Q2 `conn` and Q4 `path_convergence.rs` (see [PLAN.md](PLAN.md) Section C).

## Changelog

- **2026-12-23** Local CUDA assembly uses the linked PTX, a per-module cache and adjacent
  architecture directories. Strict warm-up checks all native modules with `--all`.

- **2026-12-13 (`0b2f21e`)**: Synced `Cargo.lock` to `egui-widgets-rs@ca2de74` (unified `UiDensity`/`AttrMetrics` SSOT, built-in top-bar `LayoutManager`, per-node-type inspector presets, `ViewportFeatures`), `NVIDIA/cuda-rust@6450374d9b`, and `nv-rs@008783a7`, and updated studio crate/path documentation (`sl-studio`, `sl-studio-render`).
- **2026-12-12**: Synced `sl-studio` `preset-warpbro` (`egui-widgets-rs@80e2152`) and defaulted WarpBro to the `SkinId::Obsidian` dark-chrome theme (`src/main.rs`): unified `UiDensity` (`UiDensity::COMPACT`) + `AttrMetrics` SSOT with 19 live `appbus` settings sliders (`Settings -> Workspace`), solid `4x11 pt` `SlimSlider` handle, built-in top-bar `LayoutManager` layout switcher (`Studio` preset + user-saved layouts isolated in `~/.warpbro`), per-node-type Attribute Editor `PresetStore` (`+ / -`, 2-click armed overwrite, atomic `WorldCommand::Batch` undo), 16-panel `preset-warpbro` (`NodeEditor`, `Project`, `Jobs`, `Profiler`, `LogBuffer` via `Window`), and icon-only Phosphor viewport shelf with A/B `SplitWipeOverlay` reference pinning, 5 GPU video `scopes`, `Film Gate`, `Guides`, and `Corner HUD`.
- **2026-12-08**: Synced 15 updated git refs (`render-rs@b2f5e3e7`, `usd-rs@81274399`, `NVIDIA/cuda-rust@4f3dfdba45`, `cubecl_b@7ddb8b07`, `burn_b@5a1555fb`, `cubek_b@2a730bcf`, `camera-rs@d875c8d0`, `nv-rs@459f3b63`, `egui-widgets-rs@6989fa01`, `gpu-info-rs@a8430a79`, `lcms-rs@fbe48747`, `appbus-rs`/`bufpool-rs`/`fsio-rs`/`print-rs`), bumped crates.io `gpu-info-rs` to `0.1.5` and `CUDA_OXIDE_REV` in `bootstrap.py`, verified `cargo clippy --all-targets -- -D warnings`.
- **2026-12-05**: Bumped all git refs (`egui-widgets-rs@4b57762d`, `NVIDIA/cuda-rust@03b79fa04f`, `nv-rs@ab85cd98`, `appbus-rs@92dce946`, `cubecl_b@29372703`, `print-rs@aa17e46b`), synced `CUDA_OXIDE_REV`, rebuilt/installed `WarpBro.exe` (CUDA RTX 3080 Ti + WGPU Vulkan warmed), and refreshed docs.
- **2026-12-03**: Migrated `render-rs` (`8cf4fe7`), `fractal-rs` (`a74abbb`), and `warpbro-rs` (`8025589`) off `ssoj13/cuda-rust_b` onto official `NVIDIA/cuda-rust` v0.5.0 (moving Cody-Waite `sin_cos` into SSOT `standard_surface_bsdf::sin_cos_device`, bumping `gpu-info-rs` to `0.1.4`, and tracking remaining fork deltas in [CUDA_OXIDE.md](CUDA_OXIDE.md)).
- **2026-11-30**: Adopted explicit `sl-studio` `features = ["preset-warpbro"]` (`d3e5910`, `egui-widgets-rs@f7929e3`) with zero-copy GPU OCIO (`GpuTextureColorPass`) and unified `gpu-info` onto crates.io `gpu-info-rs = "0.1.3"` (removed `[patch.crates-io]` `gpu-info-rs` override).
- **2026-11-18**: Synced `sl-studio` (`9b14666`) & `nv-rs` (`887b786`), added `nvngx_dlss.dll` staging in `bootstrap.py` (`build` / `install`), and updated `docs/` (`workspace.md`, `render-profiles.md`) + `CHANGELOG.md` for the unified color-coded `SlimSlider` settings, zero-jump bottom viewport toolbar, canonical 3-column dock layout (`LAYOUT_FILE_VERSION = 2`), and DLSS progressive display + DLL discovery.
- **2026-11-11 (late)**: plan1 P1 + B5 on branch `fix/node-prepare-device`, with egui-widgets-rs branch `warpbro/node-prepare` (on `rename/ac-sl`): `NodeTypeSpec::prepare` + `CustomBranches` (formula parsed once per scene build), `FractalParams`, fallible `fractal_preset`/`edit_fractal`; `ComputeEngine::device_name(backend)`, device per film, `Frame::renderer` label; migrated to `sl-*` crate names. Lands after the egui rename merge.
- **2026-11-11 (later)**: plan1 wave D, pushed before its test run on the operator's word: Mandelbox/KIFS clips from parameters (the Mandelbox clip cut even the scale-2 preset's corners), ranges aligned with the estimator clamps, Astrolabe teeth rounding, Mandelbox inner-radius floor. Then verified: `fractal_node::tests` 8 passed.
- **2026-11-11**: `/bughunt` audit at `a5ee386` ([plan1.md](plan1.md)), then waves A-C: node validation hook upstream (egui-widgets-rs `13d6f8d`: `validate_node`, `WgpuComputeEngine::wgpu_mut`, `tile_count`), strict custom-branch readers, integer leaves, enum-derived choices, classic labels/hints from `FORMULAS`, WGPU delegated to soluwell, WGSL unknown-family miss, honest `--warmup`, strict CLI, build.rs rerun keys, xtask VS-fallback warning.
- **2026-11-08**: Upgraded ecosystem lock to `render-rs@23c01af`, `fractal-rs@21c3f4e`, and `egui-widgets-rs@1a621308` (`gpu-info-rs@bb476cdc`): adopted `ThinFilmEnergy::Conserving` default for non-OFX renders across CUDA (`fractal-kernels`) and WGPU (`sl-studio-render`), GPU-native OIDN `GpuDenoiser` on `WgpuTarget` tiled planes (with `HostDenoiser` fallback for CUDA), shared `gpu_info::create_compute_pipeline` shader caching, 69 curated `standard_surface_bsdf::presets` SSOT, and aligned `parity_tests::pixel_beam_start_fixes_recorded_mobius_surface_skip` with the paired 8-D Bayer-shuffled Sobol sampler.
- **2026-10-30**: Synchronized `warpbro-rs` with `sl-studio` (`NodeTypeSpec v2`, `StudioModule`, `appbus` two-layer nervous system) and `render-rs` shared studio SSOT (`pt_integrator::studio_abi`, `render_env::studio`, `standard_surface_bsdf::presets`): added `WarpBroFractalModule` (`StudioModule`) in `src/engine.rs`, wired `StudioConfig::modules` in `src/main.rs`, and implemented `FractalNodeSpec::payload_kind() -> NodePayloadKind::SdfField` in `src/fractal_node.rs`.
- **2026-10-29**: Documented `animation-rs` (`animation` crate: `time`, `anim`, `attrs` (`AttrValue`, `Attrs`), `transform`, `keys`, `curves` re-exported via `sl_studio::world`) across `sl-studio` and cleaned up the `warpbro-rs` dependency graph by dropping unused direct `playa-*`, `video-io`, `vfx-ocio`, `exr-core`, `wgpu`, etc. dependencies.
- **2026-10-28**: Consolidated all root plan/handoff/bug documents into `PLAN.md`. Added inline `Backend` (`Auto / CUDA / WGPU`) selector across RenderSettings bindings, synced OIDN `WorkContext`, updated `CUDA_OXIDE_REV`, and locked OxideAV git dependencies in `Cargo.lock`. All 28 families ported to CUDA with 234 specialized kernel entries (`fractal-rs` `5a21813e`).
- **2026-10-27**: Migrated `warpbro-rs` onto `sl-studio` (`egui-widgets-rs` `a8b4e935`). Removed all fractal/formula knowledge from `sl-studio`, extracted `"Fractal"` into `src/fractal_node.rs` (`FractalNodeSpec`) and the dual CUDA+WGPU backend into `src/engine.rs` (`WarpBroComputeEngine`), and deleted 45 duplicated UI/scene/render files and `crates/app-control`.

<!-- gitnexus-rs:start -->
# GitNexus-rs — Code Intelligence

This project is indexed by gitnexus-rs as **warpbro-rs** (3512 symbols, 9699 relationships, 300 execution flows). Use the gitnexus-rs MCP tools to understand code, assess impact, and navigate safely.

> Call `graph_status` when freshness matters. Use `reanalyze` (incremental) or `gitnexus-rs analyze` (full). `detect_changes` does **not** re-index.

## Always Do

- **MUST run impact analysis before editing any symbol.** Before modifying a function, class, or method, run `impact({target: "symbolName", direction: "upstream"})` and report the blast radius (direct callers, affected processes, risk level) to the user.
- **MUST run `detect_changes({scope: "all"})` before committing** to verify your changes only affect expected symbols and execution flows.
- **MUST warn the user** if impact analysis returns HIGH or CRITICAL risk before proceeding with edits.
- When exploring unfamiliar code, use `query({query: "concept"})` to find execution flows instead of grepping. It returns process-grouped results ranked by relevance.
- When you need full context on a specific symbol — callers, callees, which execution flows it participates in — use `context({name: "symbolName"})`.
- **Check graph freshness** with `graph_status` before trusting query/impact results on a repo you have been editing.
- **Update the graph** with `reanalyze` (incremental) or `gitnexus-rs analyze` (full). `detect_changes` does **not** re-index.
- **Uncommitted edits** while commit is fresh: `reanalyze` with `scope: "unstaged"`, or run `gitnexus-rs watch` in a terminal.

## Never Do

- NEVER edit a function, class, or method without first running `impact` on it.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis.
- NEVER rename symbols with find-and-replace — use `rename`, which understands the call graph (it previews by default).
- NEVER commit changes without running `detect_changes` to check affected scope.

## Resources

| Resource | Use for |
|----------|---------|
| `gitnexus://repo/warpbro-rs/context` | Codebase overview |
| `gitnexus://repo/warpbro-rs/clusters` | All functional areas |
| `gitnexus://repo/warpbro-rs/processes` | All execution flows |
| `gitnexus://repo/warpbro-rs/process/{name}` | Step-by-step execution trace |

## Skills

| Task | Read this skill file |
|------|---------------------|
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-rs-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-rs-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-rs-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-rs-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-rs-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-rs-cli/SKILL.md` |

<!-- gitnexus-rs:end -->
