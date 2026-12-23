# WarpBro

A browser for path-traced 3D fractals. The tracing kernels are **Rust compiled straight to PTX** by
NVIDIA's [cuda-oxide](https://github.com/NVlabs/cuda-oxide) rustc backend. The tracer uses no CUDA C++
or shader DSL: host code and tracing kernels live in the same crate and are built in a single
`cargo oxide build`. The UI is [egui](https://github.com/emilk/egui).
The project repository is [WarpBro](https://github.com/ssoj13/WarpBro), with SSH remote
`ssh://git@github.com/ssoj13/WarpBro.git`.

![WarpBro browsing the Menger sponge](docs/ui-menger.jpg)

Documentation: [fractals and procedural shapes](docs/formulas.md), [render and quality profiles](docs/render-profiles.md), [workspace, materials and cached playback](docs/workspace.md), [colour](docs/color.md), [transparent and absorbing glass](docs/glass.md), [local REST API](docs/reference/rest-api.md), [changelog](CHANGELOG.md). Open work: [PLAN.md](PLAN.md).

## Recent Updates

1. **Official `NVIDIA/cuda-rust` v0.5.0 migration & full git-ref sync (`2026-12-05`)**:
   - Migrated host + device CUDA crates (`cuda-core`, `cuda-bindings`, `cuda-device`, `cuda-host`) and `cargo-oxide` across `render-rs@8cf4fe7`, `fractal-rs@a74abbb`, and `warpbro-rs` onto official `https://github.com/NVIDIA/cuda-rust.git` (`v0.5.0`, `03b79fa04f`, Rust `1.99.1`), preserving local-memory-free Cody-Waite `sin_cos` in SSOT `standard_surface_bsdf::sin_cos_device`. Remaining fork deltas tracked in [CUDA_OXIDE.md](CUDA_OXIDE.md).
   - Synced all git refs (`egui-widgets-rs@4b57762d` with `SkinId::Obsidian`, zero-jitter `stable_selectable`, `KeyboardCapture` SSOT, and `Print Studio`; `nv-rs@ab85cd98`; `appbus-rs@92dce946`; `cubecl_b@29372703`) and bumped `gpu-info-rs` to `0.1.4`.
2. **Modular `sl-studio` (`preset-warpbro`), zero-copy GPU OCIO & unified `gpu-info-rs` (`2026-11-30`)**:
   - Adopted `sl-studio` `features = ["preset-warpbro"]` with zero-copy GPU texture-to-texture OCIO (`GpuTextureColorPass`), live per-frame `Profiler` sparklines, `pt-nv-interop` unified `wgpu::Queue::submit` barriers, and crates.io `gpu-info-rs`.
3. **Moved host rendering to the official NVIDIA stack (`cuda-rust` + `nv-rs`) and sped up display**:
   - Removed the blocking GPU wait after every step — batches now pipeline through a 2-slot ring buffer, and lightweight flags are read back asynchronously.
   - Added **zero-copy presentation** via `pt-nv-interop` / `nv-wgpu`: CUDA runs tonemapping itself and hands the texture straight to `wgpu`/`egui`, with no pixel round-trips through system RAM.
4. **Added a second denoiser on CUDA — OptiX**:
   - You can now pick `Auto` / `OIDN` / `OptiX` in settings.
   - `OptiX` runs entirely in GPU VRAM without copying buffers back to the CPU.
5. **Fixed camera navigation, marking menu, and the A/B handle** (in `egui-widgets-rs`):
   - **Mouse**: left button orbits properly, middle button pans, right button dollies instead of spinning wildly in `Fly` mode (`Alt + clicks` work too).
   - **Radial marking menu**: no longer pops up on every right-click — bound to **`Q + right-click`**.
   - **Sensitivity settings**: fixed the dead wiring — previously `Orbit/Zoom Sensitivity`, `Turntable`, and `Invert Zoom` were written to config but never read by the camera (which is why setting `0.1` changed nothing).
   - **A/B compare**: the split divider and handle now actually draw over the viewport and can be dragged/rotated.

## What it does

- **28 distance-estimated fractal & procedural shape families ([full catalog](docs/formulas.md)):**
  - *8 classic families (`0..8`):* Mandelbulb (keyable Mandelbrot-to-Julia mix and orbit offset, angle scales, phases and per-iteration rotation), Mandelbox, quaternion Julia (rotated 4D slice), KIFS (tetrahedron, octahedron, Menger), Kleinian, pseudo-Kleinian, Apollonian, and Hybrid (up to four bulb / box / KIFS-fold / inversion steps, repeated).
  - *20 extended fractal & procedural families (`8..28`, driven by declarative metadata in `src/formulas.rs` & `src/formulas.wgsl`):* Amazing Surface (KaliBox), Bristorbrot, Burning Ship 3D, Kaleido Twist IFS (Marble Marcher), Polyhedral KIFS (Icosahedron / Dodecahedron), Harmonic Bulb, Mandelbar 3D (Tricorn), Möbius Sphere IFS, Gyroid / Schwarz TPMS (Gyroid, Schwarz P, Schwarz D, Neovius with multi-octave FBM), Lidinoid / Fischer–Koch TPMS, Strange Attractor Flow (Aizawa, Halvorsen, Thomas), Torus Knot Braid, Hopf Fibration Tori, Dupin Cyclide, 3D Gielis Superformula (Radiolaria), Fibonacci Phyllotaxis (Romanesco), Nautilus / Ammonite Shell, Voronoi Trabecular Foam, Quartz Crystal Cluster (Geode), and Mechanical Astrolabe (Gimbal).
  - Every iterative family supports fractional iteration counts (smooth growth when keyed), and every family supports spherical inversion with strength, radius, and center.
- **World objects:** Playa UUID nodes for fractals, cameras, directional lights, HDR environments,
  groups, masks and materials, with parent transforms, visibility, layer spans, lock and solo.
  A **Mask** node (sphere, box or cells, optionally inverted) sections the fractals of its
  parent's subtree, or of the whole scene at the root: a movable bounding sphere or box. Sphere
  and box masks can repeat as a linear or radial **Array** (up to 32 copies in one kernel union).
  Multiple fractals take part in primary rays, shadows and reflections; multiple directional
  lights and one active HDR/EXR environment illuminate the same world.
- **Object animation:** an Outliner, Attribute Editor and AE-style Timeline share selection and
  transactional undo/redo. Numeric components and discrete properties use Playa animation.
  Curve effects on selected keys and on takes: **Smooth** (a zero-phase Butterworth low-pass:
  cutoff in Hz, order, blend), **Simplify** (refit within an error, extrema and corners kept)
  and **Euler filter** (no rotation flips).
- **Viewport:** click to select a fractal (one GPU ray) or a camera / light / mask / group wire
  (Shift adds or removes, Ctrl+click focuses the camera there); Q / W / E / R select, move,
  rotate and scale with the transform manipulator. Per render profile the viewport shows path
  tracing, direct shading (`world_direct`) or the bounds alone (viewport-only; refused on Output);
  ViewportSettings choose which kinds are shown and which can be picked (Blender's filter), and
  whether their wires (extras) are drawn.
- **Creating nodes:** Tab opens a Houdini-style Tab menu at the cursor (type to search: "e p"
  finds Edit Poly-like names, "dm" DeepMerge-like ones; nested groups, All, Favorites, History,
  with History, Favorites and usage counts saved in `settings.json`);
  the Outliner's + Add and right-click menus and the Timeline's layer menu show the same list
  (`egui-tab-menu`).
- **Unidirectional path tracing:** sun-cone, sky and HDR next-event estimation, MIS with the
  power heuristic, and Russian roulette. A thin-lens camera gives depth of field.
- **GPU OIDN:** periodic scene-linear HDR denoising with primary-hit albedo/normal guides,
  followed by exposure and the display transform. Raw samples remain available.
- **Two material models**, supported by both the world tracer and legacy specialized kernels:
  - _Fast_: Lambert plus GGX.
  - _Standard Surface_: the full Autodesk Standard Surface (MaterialX port) with coat, sheen,
    thin film, anisotropy, and dielectric transmission. The [`standard-surface-bsdf`](https://github.com/ssoj13/render-rs/tree/cd72eb3ac4ad28b7b31c78826f192f383f4b6989) crate
    is called directly from the kernel.
- **14 palettes** and orbit-trap colouring (origin, plane, point).
- **Material Gallery:** actual World material nodes appear as asynchronous GPU-rendered sphere cards.
  The separate **Material Library** window shows the 69 curated presets from `fractal-materials` (derived from usd-rs `usd-mat-lib`) in adaptive grids across 12 categories (metals,
  brushed metals, plastics, car paint, ceramic, stone, wood, leather, velvet and fabric, rubber,
  paper, glass, emissive).
  - Presets are translated the way usd-rs `usd-hd-pt` maps UsdPreviewSurface to Standard
    Surface. Sheen (velvet) and anisotropy (brushed metal) select the Standard Surface kernels.
  - The `pt-material-ext` facing mix (pearlescent, oil slick) works in both models.
  - The fractal colour comes from either the palette or the material.
  - Path-traced glass uses Fresnel reflection, refraction, and depth-dependent absorption.
    Bottle-green glass and green water are available as presets. See [glass controls and geometry limits](docs/glass.md).
- **Unreal-style flight:** hold the right mouse button in the viewport to fly.
  - The mouse looks around; WASD moves; R or Space moves up, C down; Q/E rolls; Shift flies x4, Alt x0.1;
    the wheel moves forward / back; Ctrl eases to the nearest world plane. Translation and roll ease
    out, the look eases onto the mouse's turn without overshooting it (Settings > Controls: speed,
    translate / rotate decay, look smoothing, flip angle, multipliers).
  - The toolbar airplane switches free 6-DoF flight and horizon lock. Locked, the horizon stays
    level to a world plane: a short Q/E press tilts and springs back, holding past the flip angle
    turns the camera onto the next world plane, where it levels again.
  - The flight rig, its horizon lock and the key bindings come from the shared gitnexus-rs
    `cam-controls` / `cam-controls-egui` crates, like the Houdini orbit (left drag tumbles,
    middle drag pans, the wheel zooms; released drags coast and ease out with the rotate decay).
  - When you release the button, the orbit pivot sits in front of the camera, so orbiting
    continues from where you flew.
  - L switches between horizon lock and free flight; switching to the lock
    levels a resting camera smoothly too. Roll and mode are saved with the camera and survive
    releasing RMB; the orbit keeps the roll.
  - H restores the loaded preset/bookmark's camera; F frames the fractal's declared bounds
    (or a 10×10×10 box), including object scale/offset/rotation.
  - Settings → Controls adjusts mouse sensitivity and flight speed, saved between runs.
- **Camera takes:** every navigation gesture (flight, orbit, pan, zoom, including the coast
  after release) is recorded as a take at the speed it was flown, while the Takes panel's
  record switch is on (on by default).
  - The Takes panel (next to the Outliner) keeps the 20 newest takes plus every pinned one; takes
    are saved with the scene, outside undo/redo.
  - Any camera or movable node plays a take through its own attributes (Attribute Editor, an
    undoable edit saved with the node): **Take** picks one of the takes of its kind (camera takes
    for cameras, transform takes recorded from manipulator drags for objects); **Take offset**
    (frames) and **Take speed** (keyable: a ramp time-warps the motion smoothly, 0 holds,
    negative plays backwards) retime it. The take replaces the node's keys in the viewport,
    playback and export; navigating or dragging again detaches it and continues from its pose.
    Bind / Play in the Takes panel attach it to the active camera or the selected objects (Play
    also plays from the frame the gesture began on); "Fit work area" stretches it over the work
    area instead. A take some node plays cannot be deleted until it is detached.
  - "Bake to keys" keys the take onto the node (chosen channels, reduction error) and detaches it,
    as one undo step; keys outside its span remain. Takes export and import as clip files.
  - Managing: filter by name or pinned, Ctrl / Shift multi-select, pin, copy / paste (Ctrl+C / V,
    through the system clipboard, so takes move between scenes), duplicate (Ctrl+D), delete
    (Delete). New takes come from the camera's timeline animation or the current pose.
  - Trim, speed and split at the playhead each make a new take next to the original: takes
    have no undo, so an edit never loses one. The curve effects (Smooth against hand shake,
    Simplify, Euler filter) apply to a take the same way.
  - The Timeline shows a take as a lane under its node with the take's bar, and as a band on
    the node's bar; both pick and slide it.
- **The browser:**
  - a 38-preset gallery (18 classic + 20 extended fractal & procedural presets) with GPU-rendered thumbnails;
  - bookmarks (scenes saved as JSON);
  - an Attribute Editor for object parameters;
  - a progressive viewport that switches to a half-resolution, 2-bounce preview while you drag;
  - screenshots;
  - final PNG renders up to 4K.

![gallery](docs/gallery.jpg)

![material library](docs/ui-materials.jpg)

## Origin and Architecture

WarpBro originated as a CUDA port of `ofx-fractal`, the fractal engine of the ofx-rs OpenFX plug-ins (WGPU/WGSL). It is built as a specialized fractal application on top of the shared `sl-studio` framework (`egui-widgets-rs/crates/sl/studio`).

The shared `sl-studio` framework knows nothing about fractals or fractal formulas. The studio shell, dock panels, Outliner, Timeline, Attribute Editor, Curve Editor, `WorldDocument` graph/undo, `RenderService`, OCIO display pipeline, OIDN denoiser, `ThumbnailCache`, `ExportController`, and loopback REST API all live in `egui-widgets-rs/crates/sl/studio`.

`warpbro-rs/src/` contains only the 10 fractal domain files:
- `main.rs`: CLI entry, `engine::init_warpbro()`, and `sl_studio::run_with`
- `engine.rs`: `WarpBroComputeEngine` (dual CUDA `fractal-kernels` + 28-family WGPU `WgpuEngine`), `init_warpbro()`, shader hook
- `fractal_node.rs`: `"Fractal"` scene node (`FractalNodeSpec`), 28-variant `Formula`, `FractalSceneExt`, and `pack_object` (`P_COUNT` kernel ABI)
- `formulas.rs`: Declarative 28-family metadata table (`FORMULAS`), extended parameter structs and packing
- `formulas.wgsl`: WGSL distance estimators for all 28 families injected into `sl-studio-render`
- `templates.rs`: Built-in templates (`BUILTINS`) registered into `sl_studio::templates::register_builtins`
- `presets.rs`: Five authored 250-frame animated `WorldDocument` builders (`ANIMATED = 0..5`)
- `render_bench.rs`: Evaluated world/family A/B benchmarks
- `parity_tests.rs`: CUDA vs WGPU per-pixel and ray-beam parity suite
- `test_gpu.rs`: `cuda_` / `gpu_` test-prefix guards

External dependencies provide tracing kernels, BSDF evaluation, and camera controls:

| Dependency | Implementation | Role |
| --- | --- | --- |
| `fractal-kernels` (`fractal-rs`) | Rust kernels compiled to PTX via `cuda-oxide` | All 28 DE families, NEE + MIS path tracing, BSDF |
| `fractal-core` (`fractal-rs`) | Rust parameter ABI & sampler | `P_COUNT` packed layout, Sobol / blue noise sampler |
| `sl-studio-render` | WGPU compute pipeline with WGSL hook | WGSL fallback & parity renderer for all 28 families |
| `standard-surface-bsdf` | SSH crate with opt-in `cuda-math` | Autodesk Standard Surface (MaterialX port) |
| `fractal-materials` | Renderer-independent material library | 69 curated presets from `usd-mat-lib` |
| `cam-controls` / `cam-controls-egui` | Gitnexus-rs camera controls | Flight rig, horizon lock, Houdini orbit, fly bindings |

## Requirements

- An NVIDIA GPU (developed on an RTX 3080 Ti, `sm_86`) on Windows, Linux or WSL2.
  - On WSL2, install only the CUDA **toolkit**; the driver comes from Windows. Never install
    `cuda-drivers` or `nvidia-driver-*` inside WSL.
- CUDA Toolkit 13.x, LLVM/`llc` 21 or newer, and clang (for bindgen).
- Rust **1.99.1** (pinned in `rust-toolchain.toml`, the toolchain cuda-oxide pins for device code), with compiler-internal APIs enabled through `.cargo/config.toml` (see `rust-toolchain.toml`).
- Cargo resolves the official [NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust)
  crates and code generation backend from `Cargo.lock`. Run
  `cargo tree --locked -p cuda-device --depth 0` to check the revision.
  Switching between workspaces with different revisions can rebuild the shared
  compiler backend. This happens during development. The installed application
  loads [native CUDA modules](#cuda-startup) independently of that compiler cache.
- `bootstrap.py` pins the `cargo-oxide` command-line tool separately. Install it with

  ```sh
  cargo +1.99.1 install --force --locked --git https://github.com/NVIDIA/cuda-rust.git --rev 4f3dfdba4514887e426c9bf89567133adbf9452c cargo-oxide
  cargo oxide doctor
  ```

  `python bootstrap.py d --fix` also installs or migrates the CLI to this revision; regular builds
  check its source without reinstalling it.

- Git dependencies resolve through GitHub SSH and track the latest `main` of every repository;
  Cargo.lock records the exact commits (`cargo update` moves them forward). OIDN is render-rs
  `pt-denoise-oidn` (ACEScg input), `standard-surface-bsdf` comes from the same render-rs with
  `cuda-math`. Our own repositories are SSH Git dependencies; third-party Git sources
  (burn, cubecl, ...) stay on the HTTPS URLs their crates declare.
  The kernels, their parameter ABI and the material catalog live in the shared private repository `ssoj13/fractal-rs` (`fractal-kernels`, `fractal-core`, `fractal-materials`), also used by ofx-rs.

## Build and run

On Windows, `python bootstrap.py d --fix` sets up the Rust tools, then `python bootstrap.py b`
builds the release binary `target/release/WarpBro.exe` by default. If you set `CARGO_TARGET_DIR`,
replace `target` in the paths below with that directory. Bootstrap discovers the MSVC, Windows SDK
and CUDA environment through `vcv-rs`, so a Developer Command Prompt is unnecessary. It detects the GPU
with `nvidia-smi`, assembles [native CUDA modules](#cuda-startup) and runs `--warmup`.
Use `--skip-warmup` to skip this last step. Use `--no-gpu` to skip device discovery and
warm-up when packaging on a host without a GPU. WGPU trace pipelines compile per family
on first use.

On Linux / WSL2:

```sh
export CUDA_HOME=/usr/local/cuda CUDA_OXIDE_LLC=/usr/bin/llc-22
python bootstrap.py r                                  # build, warm up, then open
./target/release/WarpBro --gallery out 1920 1080 256    # every preset to out/*.png
./target/release/WarpBro --bench 960 540 32             # timing table (needs SPP >= 2)
```

The command line is strict: an unknown `--option`, a stray extra argument or a flag in the place
of the output directory is an error, not a silent GUI launch or a directory named `--hdr`.
`--gallery` creates its output directory before rendering the first preset.

**Controls:**

| input             | action                                                                                                     |
| ----------------- | ---------------------------------------------------------------------------------------------------------- |
| left click        | select what is under the cursor: a fractal, or a camera / light / mask / group wire; Shift adds or removes, a click on nothing clears; Ctrl+click focuses the camera there |
| left drag         | orbit (coasts on release); Shift: snap to the views along the world axes                                  |
| middle drag       | pan (coasts on release)                                                                                    |
| wheel             | zoom                                                                                                       |
| hold right button | fly: mouse looks, WASD moves, R/Space up, C down, Q/E rolls (tilts under the lock), Shift x4, Alt x0.1, wheel forward / back, Ctrl aligns |
| double-click      | recentre                                                                                                   |
| `` ` ``           | hide the panels: the viewport alone (the key left of 1 on any layout)                                       |
| `Tab`             | the Add menu at the cursor: type to filter, Enter or a click creates the node (also in the Outliner's and Timeline's right-click menus) |
| `F12` | window screenshot: the whole window as EXR + PQ PNG (see *Window screenshots*); under an attached debugger Windows takes `F12` as its break key, use File → *Window screenshot* |
| `Ctrl+N`, `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S` | new scene (the one WarpBro opens with, nothing kept), open, save, save as |
| `Space`           | play / pause                                                                                               |
| `L`               | switch horizon lock / free flight                                                                          |
| `Q` `W` `E` `R`   | select, move, rotate, scale tool (the transform manipulator)                                               |

The interface uses `egui-dock`: drag tabs to rearrange, split or float panels, including Settings.
The top bar uses **File**, **Edit**, **View**, **Render** and **Window** menus, following Playa.
Open Settings through **Edit → Settings…**; use **Window** to reopen panels or **Reset layout**
to restore their arrangement. The floating toolbar sits against the viewport's top edge, with
direct exposure (EV, with a reset to 0), colour view (the gear opens Settings → Color), proxy
resolution, target samples, pause, the denoise switch (off shows the raw samples at once) and
free-flight controls.
The top-right layout manager uses Playa's shared `egui-layout-manager`: save, select, rename
or delete named workspaces; **Layout → Update selected** replaces the selected preset and
**Layout → Reset to default** restores the default arrangement. Panel layout, named workspaces
and toolbar position are saved between runs. **Settings → Fonts** (also **Window →
Fonts…**) selects the built-in font family, body/control, small, heading and monospace text sizes,
and UI scale.

One universal **Attribute Editor** edits the selected node of any supported type, including materials.
Every number has a slider over its useful span (type past it; hard limits hold in the document),
colours use the HDR picker, vectors expand into per-channel sliders, parameters the current
formula or colouring does not use are greyed with the reason, sections are tinted by kind, and
right-click > **Show in timeline** expands and scrolls the timeline to the property.
It follows Playa's original composition: `egui-attr-grid` inside
`egui-titlebar::CollapsingSection`, with typed property controls from `egui-widgets-rs`.
Short labels keep rows compact; tooltips retain full property paths. Shared attribute metrics
set label/value columns, numeric component widths, square icon buttons and vertical alignment
across the editor and Timeline. **Settings → Controls** adjusts these compact layout metrics.
Numeric gestures defer their undo transaction until completion. Drag the vertical divider between Timeline names and time bars to resize the outline; its width is saved in settings, and double-click restores the default.

One status bar provides resizable sections. The current Materials revision makes the gallery
show actual World material nodes. Clicking a card selects its UUID and opens the existing
Attribute Editor. Assignment uses the object's Material attribute or **Assign to selected objects**
in the card context menu. The sibling toolbar buttons **+ New material** and **Create from preset**
create a default node or a preset-based node respectively, without assigning it. The card's **Apply preset to this material** action updates the existing UUID
and every consumer. **Library…** opens the separate preset library; clicking a preset creates and selects a workspace node without assigning it. Gallery and Bookmarks also adapt their columns to panel width. **Refresh preview** retries terminal rendering/colour failures; stale
thumbnail results are rejected. Ordinary clicks only select the material for the shared editor.
**Apply to object** in the material Attribute Editor assigns to the remembered eligible object
selection through one validated Undo command. Material preview identity follows evaluated
parameters; renames and unchanged values retain previews, while parameter changes reject
stale pending results.

The shared toolkit combines aligned Attribute Editor APIs and the pinned Timeline ruler; see
[workspace behavior](docs/workspace.md).

The **Outliner** uses `egui-outliner` for the parent tree. The **Timeline** shows the same
objects as layers with spans, property groups and component lanes; stopwatch and diamond
controls enable animation and add/remove keys. Rename, reparent and layer order preserve
UUID-based property addresses. During vertical scrolling the ruler and outline header stay
fixed while layer names, property lanes and bars scroll together. Green/blue coverage marks
resident final/draft RAM frames. Ins plays the selection; Shift+Ins caches at target samples
then plays; Ctrl+Shift+Ins caches at 1 SPP then plays. Only completed native viewport frames
enter the automatic final cache (RAM only). Selection chooses the editing target; visibility and solo
filter the rendered world. Solo is saved and applies equally to preview and export.
Visibility and the half-open span `[start, end)` inherit through parents; a locked ancestor
prevents edits. The active camera remains active when its layer is hidden.

Bookmarks save a Playa `SubnetFile` with node attributes, material UUID assignments and
arbitrary JSON metadata. Each node separates its GPU baseline (`gpu`) from Playa attributes
and animation (`host`), discrete-value dictionaries and metadata. Evaluated `Scene` objects
and device buffers are temporary. Render/quality profiles use canonical settings nodes in
this graph; documents missing the current settings schema are rejected rather than repaired.
Layer order is separate from hierarchy and physical occlusion.

**Settings → Display / Color** uses the same `egui-prefs2` layout as exr-view. Display uses
`egui-display::settings_ui` directly: output, SDR reference white and HLG display peak, with
OS values used automatically unless overridden. Color is the copied exr-view OCIO panel:
config (built-in, `$OCIO`, `.ocio`/`.ocioz` file), Display, View, Look, Reload and monitor
presets. The tracer renders in **linear ACEScg** (AP1, ACES white), which is always the OCIO
input (a config without an `ACEScg` colour space is reported, not substituted). Material,
palette, sky and light colours are authored in linear Rec.709 / sRGB primaries and converted to
ACEScg once at GPU upload; environment EXRs are converted from their `chromaticities` (BT.709
when untagged), `.hdr` maps are read as Rec.709. With OCIO off or Reinhard, the image is
converted to Rec.709 before the sRGB encoding.

For HDR on screen, enable HDR in the OS, choose an available HDR output in Display, then
select **HDR · 1000 nits** in Color. The ACES rendering peak and UI reference white are
independent. A saved HDR scene on an SDR output gets a separate SDR ACES preview.
PQ/HDR render targets remain selectable in Color on SDR screens, including for HDR export;
only the actual window-output modes in Display depend on the connected display.

**Settings → Display → GUI FPS** sets the interface refresh rate independently of rendering
(15–240 FPS, default 60). A dedicated render worker (CUDA or WGPU) owns all progressive
targets, thumbnails and final renders. Commands and completion events use bounded queues;
viewport requests and frames use replaceable slots, so the GUI takes the newest ready frame
without waiting for the GPU. Scene changes invalidate older generations. Settings writes, screenshot output and
OCIO config loading also run in background workers. Window presentation uses a separate wgpu
device from offscreen OCIO processing, so surface reconfiguration does not wait for that
worker's queue. The GUI still performs drawing and GPU presentation; the configured FPS is a
target, not a guarantee under GPU or system load.

### Render profiles

**Settings → Render & Viewport** contains named render profile and template buttons. Each profile slot row (**Moving**, **Still**, **Manual**, and **Output**) features an inline **Backend** (`Auto / CUDA / WGPU`) selector ComboBox next to the profile dropdown, backed by `/render/backend` on the bound `RenderSettings` node. Selecting a backend updates that node in one Undo step. The same inline **Backend** selector is also available in the viewport toolbar **Profiles** popup and in **Render / Encode**. Choose **Recall to** (Moving, Still, Manual or Output), then left-click a render profile to assign its live UUID. Right-click a named button to edit it in the existing Attribute Editor, rename it, or **Save as profile… / Save as template…**.

Profiles and templates are the same `RenderSettings` nodes with different catalog metadata. Each `RenderSettings` node owns both quality parameters (**Sampling**, **Denoise**, **Limits** in its first **Quality** section) and shading/display controls (**Render** including `/render/backend`, **Direct** in its second **Render** section). Fresh documents seed two render profiles — **Moving** and **Still** (with **Still**, **Manual** and **Output** initially sharing the **Still** node). Applying a render template creates an independent `RenderSettings` node with a new UUID and one Undo step; changing the template later does not change that node. Strict schema validation (`WorldDocument::decode_json`) rejects legacy `QualitySettings` scenes without migration shims. The catalog is saved in the World document. **File → Templates** remains the separate whole-scene catalog.

The viewport toolbar selects **Auto / Locked** and exposes **Profiles** (with inline **Backend** selectors for Moving, Still, and Manual), pause and freeze.
Auto uses Moving during scene/camera activity and playback, then Still after the node's settle
delay; Locked always uses Manual. Both toolbar and Settings edit the same
`ViewportSettings` references. `ViewportSettings` also serves as the single source of truth for look parameters (**Color**: exposure, saturation, Reinhard) above its **Viewport** policy controls (target FPS, settle delay, batch budget, object filters). Every viewport-policy field is static;
commands and loading reject animation/connections on them, while numeric render, quality and look values
remain animatable and evaluate at frame time. Output has its own render profile slot (initially bound to **Still**).
The progressive viewport shares accumulation across profiles with identical effective tracing inputs and image extent.
Freeze keeps the displayed image and ignores late frames. Cache preview fixes Still in Auto
or Manual in Locked; Moving does not change the cached job's profile.

**Fast** uses the existing World path tracer with approximate opaque-material shading,
preserving transmitting material models. **Full** keeps authored material models.
Each profile's **Display** picks what it shows of the fractals: **PathTraced**, **Direct** (the
first hit's direct light only, no bounces) or **Bounds** (each fractal's cube drawn over the
image, nothing traced), and **Thinning** (0..1) leaves that share of every fractal out through
a random 3D grid of removed cells. Set them on the Moving / Still profiles; Output renders the
scene as authored.
Each `RenderSettings` profile directly owns samples, resolution scale, OIDN denoise, tracing limits and adaptive sampling.
Fresh Moving settings start at Fast, 8 samples, full resolution (1.0), two bounces and adaptive
sampling off; these are editable profile values. No real-time WorldDirect or guaranteed navigation FPS is claimed.

See [the node contract and remaining work](docs/render-profiles.md) for cloning, shared
references, validation, pause/freeze and export semantics.

### OIDN denoising

In the render controls, **OIDN denoise** is enabled by default. **Denoise every N samples**
defaults to 128; 0 disables periodic passes while retaining the final pass. **Denoise guides**
selects Color, Color + Albedo, or Color + Albedo + Normal (default). **Denoise quality** offers
Fast, Balanced (default), and High. Turning denoising off shows raw radiance without discarding
samples. Changing mode or quality refilters current samples; changing the interval preserves
accumulation and the last usable result.

CUDA accumulates primary-hit albedo and world-normal sums with their counts. The worker
passes normalized scene-linear ACEScg HDR to render-rs `pt-denoise-oidn` (OIDN autoexposure on
ACEScg luminance) before exposure, saturation
or OCIO. No firefly clamp changes the HDR input range; NaN protection acts on the denoiser's
input only. Raw radiance and guide accumulators remain untouched. Until the next pass,
the viewport can show the last denoised result; its status reports that result's sample count
and elapsed milliseconds. An OIDN error shows **OIDN failed** with diagnostic details and
falls back to raw output, separately from colour-processing errors.

A persistent worker processor reuses the existing offscreen wgpu device and embedded model
weights. CUDA readback, wgpu uploads, inference and result readback run on workers; the GUI
receives ready frames. New render generations and dimensions invalidate target results.
Screenshots save the already computed frame; final renders and each export frame request
a final denoise pass when enabled, even below the periodic threshold.
The final release test logs are [the regular suite](target/verification/ssh-final-tests.out)
and [the explicitly enabled GPU suite](target/verification/ssh-final-gpu-tests.out).

All output goes to `~/.warpbro/out/<local date_time>/`, one new folder per export or screenshot.
**Snapshots** (the camera button of the viewport toolbar, or File): a click saves the viewport as
the monitor shows it - 8-bit sRGB PNG on an SDR monitor, HDR10 BT.2020/PQ 16-bit PNG with `cICP`,
`mDCV` and measured `cLLI` on an HDR one. An HDR view's light keeps its absolute nits and its
measured peak; an SDR view's white lands at the monitor's SDR white (BT.2408's 203 nits without an
HDR monitor), so the file is as bright as the screen. Right click (or File) also offers the SDR PNG
and the HDR10 PNG explicitly, and **Display EXR**: unquantized linear Rec.709 display light with
chromaticities and `whiteLuminance` = the nits of its 1.0 in the HDR10 PNG of the same frame (100
for an HDR view's absolute light, the SDR white above for an SDR view), so EXR and PNG agree
(display-referred, not a scene-linear master). HDR PNGs are
named `*.pq.png` / `*.hlg.png`: in a viewer that ignores `cICP` they look washed out.

**Window screenshots** (`F12`, or File → *Window screenshot: EXR + PQ PNG / EXR / PQ PNG*) save
the whole window - viewport, panels, menus, status line - at its physical resolution, from the
frame presented right after the request (so the menu that asked is already closed). The present
pass re-encodes that frame's float canvas offscreen; the file worker reads it back and writes
`<scene>.window.exr` and/or `<scene>.window.pq.png` into a new `~/.warpbro/out/<date_time>/`
folder. Both hold the canvas decoded to linear light, unclipped (an HDR viewport keeps its
highlights; egui itself is display-referred). Reference white: the monitor's SDR white when it
shows HDR (the file is as bright as the screen), else ITU-R BT.2408's **203 nits**.

- **EXR:** float RGB, linear BT.709 / D65 (`chromaticities`), 1.0 = that reference white,
  `whiteLuminance` = its nits, so value x whiteLuminance = nits.
- **PQ PNG (HDR10):** 16-bit SMPTE ST 2084 of BT.2020 nits, `cICP` 9/16/0/1, `mDCV`, measured
  `cLLI` - the same writer as the viewport's HDR10 snapshot.

`F12` is Windows' debugger break key while a debugger is attached to WarpBro (the OS takes it
before the app); use the File menu then. A second request while one waits for its frame is
refused in the status line. Errors (readback, folder, encoder; a PNG failing after the EXR names
the EXR it wrote) show in the status line and the log; a failed `FRAC_SNAP` exits non-zero. `FRAC_SNAP` (README
images) captures through the same path as the window's own signal (sRGB PNG on SDR).

```sh
./target/release/WarpBro --gallery out 1920 1080 256 --hdr --display-exr
CUDA_HOME=/usr/local/cuda CUDA_OXIDE_LLC=/usr/bin/llc-22 cargo oxide test -- --release
```

### Render / Encode

Open **Render → Render / Encode…** or **Window → Render / Encode**. This dockable panel
uses Playa's shared encoder schema. Pick the format tab, a file **Name**, resolution
and the inclusive frame range (**Current frame** renders the frame under the playhead).
The panel shows the sample count from the **Output** render profile; edit that node in the Attribute Editor.
A one-frame range writes `name.<suffix>`; a longer range writes
`name.000001.<suffix>`, ... (the number before the whole suffix: `name.000001.pq.png`).

- **PNG:** the monitor rendering baked in, as **SDR · 8-bit sRGB / BT.709**, **HDR10 · 16-bit PQ /
  BT.2020** (`cICP`, `mDCV`, `cLLI`) or **HLG · 16-bit BT.2020** (`cICP`, `mDCV`). An HDR output
  renders through the scene's view when it is an HDR view of that kind, else through the HDR view
  whose measured peak is nearest the HDR peak setting; `mDCV` records that view's measured peak.
  **Video** also encodes the finished sequence with the `ffmpeg` on PATH: **ProRes 4444 XQ**
  (10-bit 4:4:4 `.mov`, a grading master) or **HEVC 10-bit** (libx265 `.mp4`, Quality = CRF), as
  `name.pq.mov` / `name.pq.mp4`, tagged like the PNGs (PQ: BT.2020 / SMPTE 2084 / BT.2020 NCL); an
  SDR video is BT.709, re-encoded from the PNGs' sRGB codes for a BT.1886 display (see Video). An
  HDR10 HEVC also carries the mastering display (the view's measured peak) and the clip's
  MaxCLL / MaxFALL. The video is written to a temporary sibling and renamed when complete; Cancel
  or a failure keeps the PNGs and publishes no video. This stopgap goes once the built-in encoder
  carries HDR (`ffmpeg-rs/BUG3.md`).

Every output renders through its **own output transform** from ACEScg, independent of the viewport:
EXR stays scene-linear; SDR PNG and video use the scene's SDR view (or the config's first SDR
display); HDR10 PNG uses a PQ display and the HDR view nearest the chosen peak; HLG PNG an HLG
display. The panel shows the choice under **Output transform** and lets you override display / view.
- **EXR sequence:** float RGB scene-linear ACEScg tagged with AP1 chromaticities; exposure and the
  display transform are excluded.
- **HEVC / ffmpeg-rs:** hardware **GPU · Vulkan Video** encoding to MP4 or MOV by default, with rational FPS and QP 0–51. **CPU · Kvazaar (I-frames)** is an explicit software alternative using independent frames to avoid reproduced corruption in the pinned inter-prediction path; hardware initialization failures are reported instead of silently switching encoders. Output is SDR 8-bit YUV 4:2:0, BT.709 primaries / transfer / matrix,
  encoded for a BT.1886 (gamma 2.4) video display (`color::bt1886_code`): a video display shows the
  light the viewport shows on an sRGB monitor. QuickTime / ColorSync show BT.709 video at about
  gamma 1.96, so there it looks lighter and flatter; judge SDR video in Resolve, mpv or on a TV.
  The display transform is baked in. Width and height must be even. HDR video is unavailable.

The World document is frozen at export start. The Output render profile supplies the job's sample
target and resolution scale, evaluated at its first frame; these two values remain fixed for
the job. Other scene, render/quality and look attributes evaluate from the frozen document at each
frame's time, including transforms, lights, visibility and discrete keys. Edit the Output render profile
in the Attribute Editor; viewport activity and profile routing do not change the export.
When OIDN is enabled, the scene-linear EXR output contains the final denoised radiance;
exposure and OCIO remain excluded.
An autonomous coordinator advances rendering and a bounded writer queue handles encoding
and file output even when the GUI stops updating. **Cancel** stops sampling new frames, drains completed frames and flushes delayed codec packets to publish a playable partial movie. Completed frames remain; cancellation before the first complete video frame creates no movie. Every export
writes into its own new folder, and finished outputs are published atomically.

**Templates** (File → Templates) are built into the binary; a `*.frac.json` in
`~/.warpbro/templates` with the same name overrides a built-in, any other file is added. The
binary needs no external files.

**Camera slots:** the five buttons at the right of the viewport toolbar restore a camera on
left click and store the viewport camera on right click (paste / copy); the colour presets work the
same way, and Settings → Controls → *Swap copy/paste mouse buttons* exchanges the buttons for both.
The slots are kept with the application settings, and a restore is authored like any viewport
navigation (Auto Key, undo).

Everything WarpBro keeps lives in its profile, `~/.warpbro` (or `$WARPBRO_HOME`):
`settings.json`, `bookmarks/`, `templates/`, and every render, export and screenshot under
`out/`. The colour selection also travels with scene bookmarks.

The root `frac_rs.ll`, `frac_rs.linked.ll`, `frac_rs.linked.opt.ll` and `frac_rs.ptx` are
cuda-oxide build intermediates: LLVM IR, linked IR, optimized IR and NVIDIA PTX. The
backend defaults to the current directory; `.cargo/config.toml` now redirects these files
to `target/oxide-ptx` through `CUDA_OXIDE_PTX_DIR`. They are ignored by Git and can be
regenerated by a build; the runtime loads the embedded device bundle from the executable.

File Open/Save/Save As and five 250-frame presets (frames 0–249 at 24 FPS) are implemented.
Camera orbit speed (degrees/second) and phase are animatable World attributes. Timeline
evaluation supports independent seeking and animated speed.

For reproducible preset fixtures, use `--animated-fixtures DIR [W H SPP]`: it writes first,
middle and last PNGs plus `scene.frac.json`. Add `--all-frames` for all 250 frames using seed 0
and a reused render target. At QP 18/medium the MP4 encoder keeps more detail (RGB PSNR) than
QP 27/veryfast, with correct frame counts and zero-origin timing.
The Vulkan Video backend, the safe CPU mode (Kvazaar, independent I-frames) and partial-video cancellation are described in CHANGELOG.md.

The [MP4 quality harness](tools/mp4-quality/README.md) reproduces the measured
QP/preset tradeoff and verified zero-origin rational video timing on deterministic CPU patterns.

## CUDA startup

Local builds and installs target each distinct compute capability reported by `nvidia-smi`.
For example, an RTX 3080 Ti selects `sm_86`. Bootstrap assembles embedded PTX with `ptxas` and puts
the native modules in `WarpBro.cuda/` beside the executable. Keep that directory with
the binary when copying a build. A matching module avoids driver PTX compilation.

| Command | CUDA images |
|---|---|
| `python bootstrap.py b` or `python bootstrap.py i` | Build or install for the local GPU |
| `python bootstrap.py b --cubin-arch sm_86,sm_89` | Select specific architectures |
| `python bootstrap.py b --no-gpu --cubins` | Build for `sm_75,sm_86,sm_89,sm_120` without opening a GPU |
| `python bootstrap.py b --ptx-only` | Skip native assembly |
| `python bootstrap.py ci` | Skip GPU detection and warm-up. Tag builds add `--cubins` explicitly. |

The loader checks each module against the current GPU and embedded PTX. A missing, damaged
or rejected image triggers a warning and a driver JIT compile from PTX if needed. Set
`RUST_LOG=info` to see native loads. See [CUDA packaging](CUDA_OXIDE.md#native-cuda-packaging)
for cache keys and file layout.

`WarpBro --warmup` loads the post-processing, world and startup modules, then initializes WGPU.
When bootstrap detects local targets, it requires native images for this startup check.
Running the executable directly without strict mode allows WGPU warm-up to continue after
`CUDA unavailable, not warmed`. To require native images for **all** CUDA family groups,
run this PowerShell command in the project root. It sets the variable only for the child process.

```powershell
cmd.exe /d /c "set WARPBRO_REQUIRE_CUBIN=1&& target\release\WarpBro.exe --warmup --all"
```

On Linux or WSL2 use `WARPBRO_REQUIRE_CUBIN=1 ./target/release/WarpBro --warmup --all`.
Check the exit status and the CUDA and WGPU messages. Run this on each target GPU.

On December 23, 2026, the first `WarpBro --warmup` run with the PTX-only release
`f9cbe0c` on Windows took 925.17 s for CUDA, including 615.42 s for `fractal-kernels-g0`.
The WGPU stage then took 2.35 s on Vulkan. These timings describe one run on an RTX 3080 Ti
with CUDA 13.3. Cache state, driver and build options affect startup time.

With the same RTX 3080 Ti and driver 621.24 the installed native build took **1.614 s**
to warm CUDA (including **68 ms** for g0), then 1.994 s for Vulkan. A separate
`--warmup --all` took 1.807 s for CUDA. Both used `WARPBRO_REQUIRE_CUBIN=1` and
`CUDA_DISABLE_PTX_JIT=1`. The CUDA benchmark completed 38 presets at 128×72 and
2 spp under those same restrictions. These are startup checks, not a rendering throughput
comparison. The nine sm_86 images occupy 200,963,496 bytes before checksums.
Initial assembly still takes minutes per large family. Subsequent installs can reuse unchanged
images even after a host-only rebuild.

For the PTX fallback, keep `CUDA_CACHE_PATH` and `CUDA_CACHE_MAXSIZE` consistent between
warm-up and use. Leave `CUDA_CACHE_DISABLE` unset to allow driver caching.

WarpBro enables the `fractal-kernels` feature `direct` in [Cargo.toml](Cargo.toml).
Set `RUST_LOG=info` to see separate timings for CUDA context creation (`context ready in`)
and the initial module load (`kernels ready in`). The `CUDA ready` line in `--warmup` includes
both stages and the additional modules selected for warm-up.

## Performance

Open convergence work is tracked in [PLAN.md](PLAN.md). The new `--world-bench DIR W H SPP --case fast-metal --seed 0 --batch 4` route retains raw linear RGB f32, PNG and frozen-scene JSON. Other cases are `fast-dielectric`, `chrome-mid`, `diffuse-mid` and `opal-mid`. `tools/convergence.py` compares multiple independent seeds against a common high-SPP reference and reports error and elapsed time. The validated base passed 193 CPU/CUDA tests. On five-seed 256×256/32-SPP paired runs, Fast metal/dielectric throughput improved about 1.61×; Full cases were 1–6% slower after the corrected final environment ray. At 128×128, metal error fell about 11.6% at fixed SPP; MSE×time estimates improved 1.63× for metal and 1.52× for dielectric. These are workload-specific measurements, not a universal convergence guarantee. A Full shading helper experiment was rejected because its paired speed changes were inconclusive.

These numbers are from an RTX 3080 Ti, 1280×720, 6 bounces, at the preset views (`--bench`):

| preset                                      | ms / spp | Msamples/s |
| ------------------------------------------- | -------: | ---------: |
| KIFS (tetrahedron)                          |      5.2 |        177 |
| Octahedron KIFS                             |      8.6 |        107 |
| Quaternion Julia                            |     12.6 |         73 |
| Apollonian                                  |     12.2 |         76 |
| Kleinian                                    |     13.3 |         69 |
| Mandelbulb                                  |     35.4 |         26 |
| Menger sponge, Standard Surface             |     20.0 |         46 |
| Mandelbulb power 12, gold, Standard Surface |     69.2 |         13 |

**What makes it fast:**

- **World and specialized kernels.** The world tracer dispatches each hit object's formula
  and material at runtime and checks all objects for primary, shadow and reflection rays.
  The legacy single-object path retains one specialized kernel per (family, material model).
  GPU inlining is tuned per path, including outlined world-estimate functions.
- **Parameters in `#[constant]` memory.** Every lane reads the same slot, so the value is
  broadcast to the whole warp.
- **Bounding-sphere ray clipping.** Rays march only inside the escape radius or ball bound. This
  is exact: outside it the estimate is "outside" anyway. Without it, every camera and escaping
  bounce ray spent about 40 capped steps crossing empty space.
- **A trig-free power-8 Mandelbulb.** Three angle doublings replace `acos`/`atan2`/`pow`.
- **Step factor 0.85** (ofx-fractal uses 0.5). On the presets it measured unbiased (mean
  luminance unchanged) and is 1.5× faster. A slider brings back 0.5.
- **8×4 pixel tiles per warp,** so neighbouring rays share their march paths.
- **Float colour pipeline.** Normalized scene-linear ACEScg RGBA32F passes through optional
  OIDN, then exposure and saturation. The shared `vfx-ocio` GPU runtime applies the complete
  ACES 2.0 output transform from oiio-rs; no Narkowicz approximation. Display and denoise
  setting changes preserve accumulated samples.
- **Shared SDR/HDR presentation.** `egui-display` renders an extended-sRGB float canvas to a
  supported SDR 8/10-bit, HDR10/PQ, HLG or scRGB surface. HDR output negotiates both the pixel
  format and colour space; unavailable modes are disabled in Settings.

Under WSL2 CUDA↔graphics interop is unavailable (WSLg is Mesa d3d12). The current bridge
reads back CUDA float data, uploads it to the shared offscreen wgpu device for OIDN/OCIO,
reads back the result and display light/codes, then uploads the viewport. Pipelines and the
OIDN processor are reused, but these transfers cost more than the former RGBA8-only path.
The timings above predate this bridge, the World tracer and OIDN integration.

## Layout

The architecture cleanly separates the generic studio shell in `sl-studio` from the 10 domain-specific fractal files in `warpbro-rs/src/`:

```text
egui-widgets-rs/crates/sl/studio:
  Shared studio shell, dock panels, Outliner, Timeline, Attribute Editor, Curve Editor,
  Playa EventBus dispatch, WorldDocument graph/undo, RenderService, OCIO display pipeline,
  OIDN denoiser, PreparationCache, ThumbnailCache, ExportController, and loopback REST API.

warpbro-rs/src/ (10 fractal domain files):
  src/main.rs           CLI entry & flags, engine::init_warpbro(), and sl_studio::run_with
  src/engine.rs         WarpBroComputeEngine (dual CUDA fractal-kernels + 28-family WGPU WgpuEngine)
  src/fractal_node.rs   "Fractal" scene node (FractalNodeSpec), 28-variant Formula, FractalSceneExt, pack_object
  src/formulas.rs       Declarative 28-family metadata table (FORMULAS) and extended parameter packing
  src/formulas.wgsl     WGSL distance estimators for all 28 families injected into sl-studio-render
  src/templates.rs      14 built-in templates (BUILTINS) registered into sl_studio
  src/presets.rs        Procedural 250-frame animated WorldDocument builders (ANIMATED = 0..5)
  src/render_bench.rs   Evaluated world/family A/B benchmarks
  src/parity_tests.rs   CUDA vs WGPU per-pixel and ray-beam parity suite
  src/test_gpu.rs      cuda_ / gpu_ test-prefix guards

External dependencies:
  fractal-rs            fractal-kernels: #[cuda_module] PTX kernels; fractal-core: parameter ABI & sampler
  fractal-materials     Curated material library presets (derived from usd-mat-lib)
  standard-surface-bsdf Autodesk Standard Surface (MaterialX port with opt-in cuda-math)
  cam-controls          gitnexus-rs camera rigs, horizon lock, and flight controls
```

## Licences

`standard-surface-bsdf` is a derivative of MaterialX (Apache-2.0); its source checkout
contains `LICENSE` and `NOTICE`. `cam-controls` and `cam-viewport` come from gitnexus-rs
and are under PolyForm-Noncommercial-1.0.0. The retained vendor copies are historical;
Cargo uses the pinned SSH dependencies above. The fractal formulas credit their sources in the ofx-rs code they were ported from
(Knighty's KIFS, Leys' Kleinian, Mandelbulber's pseudo-Kleinian, and others).

The OCIO panel in sl-studio is adapted from exr-view. The ACES 2.0 presets follow the [Academy output transform parameters](https://docs.acescentral.com/system-components/output-transforms/parameters/).
