//! `DARNER_GPU_SKIP` (off): classes of the card's work left out of the host lists, to see how the
//! card's time per frame builds up class by class. For timing only: while a class is left out the
//! picture is wrong; nothing the CPU or the title waits for is left out, so the run goes on.
//!
//! - `=<class>[+<class>...]`: those classes left out for the rest of the run (a line every 10 s).
//! - `=ladder[:<secs>]` (10 s): every class of [`LADDER`] left out, then every `<secs>` one more
//!   comes back, in that order, until all run; then again from none (28 steps a pass). Two lines a
//!   step: what runs from here, and, once the card meter has read the step's lists, the card's time
//!   per frame in the title's lists (the frame CSV's `card_lists_ms`, `crate::cardmeter`), the
//!   first second after the change left out, with the calls left out and the stages' calls a frame.
//!
//! - `=drop[:<secs>]` (10 s): everything runs, then one class of [`DROP`] is left out for a step,
//!   then everything runs again, then the next class is left out (40 steps a pass). A class whose
//!   output others read leaves them its last frame's output (stale, of a real frame), so its own
//!   cost shows without the others running on nothing (the ladder's producers come back last).
//!   The clamps are not dropped alone: their indirect commands would go with them.
//!
//! Both start at the world's first frame (`crate::world_since`): the loading screens run whole.
//!
//! The classes are checked where the layer calls the host method ([`skip`]): our copies (preludes,
//! twins, uploads, detiles, read-backs, refreshes), the title's copies, the clamp passes before
//! indirect commands, UAV and aliasing barriers (never transitions), and the title's draws and
//! dispatches by the render stage of their pipeline, from its programs' names ([`STAGES`], read once
//! when the pipeline is made). An indirect command whose clamp was left out is left out with it
//! ([`skip_guarded`]). Our passes that stand in for the title's light (`crate::ambient`) count to
//! `lighting`, our mirror light (`crate::mirror`) to `other-draws`, the title's clears of render
//! targets, depth and unordered views to `clears`.
//!
//! The card meter's pipeline table (`DARNER_CARD_METER_PIPELINES=1`) sums its card time by the same
//! render stages ([`stage_name`]), with or without this switch.
//!
//! Never left out: fence signals and waits, the title's memory writes and waits, transitions,
//! timestamps and their resolves, the present and the copy into the swap chain, binds, query resolves,
//! the clamps' budget reset, and what the CPU reads back to act on: buffer ranges copied back into
//! title memory (`Host::card_back`), compacted structure sizes, the defragmentation's counters, the
//! synchronous runs the CPU waits on (`crate::inplace`, `crate::rebar_pool::read_via_card`). Ray
//! tracing (structure builds, which a skipped build would leave for rays to walk unbuilt) and the
//! upscaler's evaluation are not classes: they always run (and are empty in plain native rendering).
//! The mode changes only at the title's present ([`presented`]); a list recorded across a change
//! may be left out in part. The ladder only adds classes until it starts again, so a clamp left out
//! is never followed by its command running (the stages come back after the clamps).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A class of the card's work.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Class {
    /// Our own copies and the compute passes we copy or detile with.
    OursCopies,
    /// The title's copies and resolves.
    TitleCopies,
    /// The clamp passes before indirect commands.
    Clamps,
    /// UAV and aliasing barriers (ours and the title's waits).
    Barriers,
    Depth,
    Shadows,
    Gbuffer,
    /// Every draw of no other stage, mesh dispatches.
    OtherDraws,
    Lighting,
    Post,
    /// Every dispatch of no other stage.
    OtherCompute,
    /// Light drawn as geometry: tiled light materials, light volumes, mirror and studio light.
    DrawLight,
    /// Forward-shaded draws: eight-light materials, transmission, glass, hair, mirror resolves.
    Forward,
    /// Octahedral impostors.
    Impostors,
    /// Decals, decorations and weathering (draws and dispatches).
    Decals,
    /// Top-down maps: trail maps, virtual texture writes, map fires, interiors.
    TopDown,
    Ui,
    /// Full-screen copies, down- and upsamples, depth resolves.
    Blits,
    /// The title's clears of render targets, depth and unordered views.
    Clears,
    /// Particles and effects, coronas, distant lights, fire (draws and dispatches).
    Particles,
    /// Water, ocean, wind and fluid simulation (draws and dispatches).
    Sim,
    /// Global illumination: probes, irradiance cache, ray binning and gathers.
    Gi,
    /// Culling, visibility, depth pyramids, batch building.
    Culling,
    /// Skinning, blend shapes, strand and cloth simulation, the small network operations.
    Skinning,
    /// Tile and material classification.
    Classify,
    /// Sky, clouds, atmosphere, fog and volumetric scattering (draws and dispatches).
    Sky,
    /// Clears, resets, indirect arguments, mips, compression and other small dispatches.
    Args,
}

const CLASSES: usize = 27;
// Bit 31 of [`STATE`] is [`ON`].
const _: () = assert!(CLASSES < 31);
const ALL: [Class; CLASSES] = [
    Class::OursCopies,
    Class::TitleCopies,
    Class::Clamps,
    Class::Barriers,
    Class::Depth,
    Class::Shadows,
    Class::Gbuffer,
    Class::OtherDraws,
    Class::Lighting,
    Class::Post,
    Class::OtherCompute,
    Class::DrawLight,
    Class::Forward,
    Class::Impostors,
    Class::Decals,
    Class::TopDown,
    Class::Ui,
    Class::Blits,
    Class::Clears,
    Class::Particles,
    Class::Sim,
    Class::Gi,
    Class::Culling,
    Class::Skinning,
    Class::Classify,
    Class::Sky,
    Class::Args,
];
const NAMES: [&str; CLASSES] = [
    "ours-copies",
    "title-copies",
    "clamps",
    "barriers",
    "depth",
    "shadows",
    "gbuffer",
    "other-draws",
    "lighting",
    "post",
    "other-compute",
    "draw-light",
    "forward",
    "impostors",
    "decals",
    "top-down",
    "ui",
    "blits",
    "clears",
    "particles",
    "sim",
    "gi",
    "culling",
    "skinning",
    "classify",
    "sky",
    "args",
];

/// The ladder's order: step 0 leaves all of them out, step n runs the first n.
const LADDER: [Class; CLASSES] = [
    Class::OursCopies,
    Class::TitleCopies,
    Class::Clamps,
    Class::Barriers,
    Class::Clears,
    Class::Depth,
    Class::Shadows,
    Class::Gbuffer,
    Class::DrawLight,
    Class::Forward,
    Class::Impostors,
    Class::Decals,
    Class::TopDown,
    Class::Ui,
    Class::Blits,
    Class::Particles,
    Class::Sim,
    Class::Sky,
    Class::OtherDraws,
    Class::Culling,
    Class::Skinning,
    Class::Classify,
    Class::Gi,
    Class::Args,
    Class::Lighting,
    Class::Post,
    Class::OtherCompute,
];

/// `=drop`'s classes, each left out alone for a step between two steps with everything on. Of the
/// finer classes only the draw ones, the clears, particles and simulation: a compute producer left
/// out alone breaks its readers (culling, classification, arguments, ...); those are measured by the
/// card meter's sums by stage (`crate::cardmeter`, `DARNER_CARD_METER_PIPELINES=1`) instead.
const DROP: [Class; 20] = [
    Class::Depth,
    Class::Shadows,
    Class::Gbuffer,
    Class::DrawLight,
    Class::Forward,
    Class::Impostors,
    Class::Decals,
    Class::TopDown,
    Class::Ui,
    Class::Blits,
    Class::Particles,
    Class::Sim,
    Class::OtherDraws,
    Class::Lighting,
    Class::Post,
    Class::OtherCompute,
    Class::Clears,
    Class::TitleCopies,
    Class::OursCopies,
    Class::Barriers,
];

/// The render stages, whose calls a frame the step lines give.
const STAGE_CLASSES: [Class; 23] = [
    Class::Depth,
    Class::Shadows,
    Class::Gbuffer,
    Class::DrawLight,
    Class::Forward,
    Class::Impostors,
    Class::Decals,
    Class::TopDown,
    Class::Ui,
    Class::Blits,
    Class::Clears,
    Class::Particles,
    Class::Sim,
    Class::Sky,
    Class::OtherDraws,
    Class::Culling,
    Class::Skinning,
    Class::Classify,
    Class::Gi,
    Class::Args,
    Class::Lighting,
    Class::Post,
    Class::OtherCompute,
];

/// For [`STAGES`]: a rule holds for draws, dispatches or both.
const DRAWS: u8 = 1;
const COMPUTE: u8 = 2;

/// A pipeline's render stage by its lead program's name (the compute or pixel program; the mesh or
/// vertex one without a pixel program), as `crate::cardmeter::program_name` reads it: the first rule
/// with a part the name holds (case counts) wins; none: `other-draws` or `other-compute`. Shadows
/// come before depth so that a shadow map's depth-only programs count to shadows; simulation and
/// skinning before post (`...SecMotion...` skinning, `CompositeSimData...`); forward before the
/// G-buffer (`PS_Textured_Eight`, `PS_MirrorReflectionDeferred...`); the G-buffer before the decals
/// (`PS_DeferredDecal`); the finer dispatch classes before the broad `lighting` and `args` rules.
const STAGES: &[(Class, u8, &[&str])] = &[
    (
        Class::Shadows,
        DRAWS,
        &["CascadeShadows", "ShadowRender", "ShadowMap", "LocalShadow", "SmhCascadeShadow", "CableShadow", "ptfx_PS_shadow"],
    ),
    (Class::Shadows, COMPUTE, &["VS_CascadeShadows", "DS_CascadeShadows"]),
    (
        Class::Depth,
        DRAWS | COMPUTE,
        &["PositionOnly", "LinearDepth", "AlphaPrepass", "ReZ", "DepthOnly", "Prepass_StencilCulling"],
    ),
    (
        Class::Sim,
        DRAWS | COMPUTE,
        &[
            "Water", "Ocean", "FFT", "PowerSpectrum", "SurfaceWave", "Disturb", "Foam", "Ripple", "FlowDirection", "FlowMap",
            "TurbulentDisplace", "CompositeSimData", "Displacement",
        ],
    ),
    (
        Class::Sim,
        COMPUTE,
        &[
            "Wind", "Advect", "Timestep", "Projection", "Sweep", "Boundar", "PrecisionVolume", "ExtractHeight", "Divergence",
            "RainMap", "Wake",
        ],
    ),
    (
        Class::Skinning,
        COMPUTE,
        &[
            "Skinning", "PosOnlyLod", "PreSkin", "Blendshape", "CachePrev", "PosePosition", "HitDetection", "InstanceRotation",
            "Strand", "SimGuides", "SimNodes", "Constraint", "PreSim", "StickyLips", "Operation", "Technique", "Accessories",
            "DeformControl", "VisHair", "GenerateHair", "CrossCardTree",
        ],
    ),
    (
        Class::Post,
        DRAWS | COMPUTE,
        &[
            "TAA", "Composite", "Bloom", "DOF", "Tonemap", "Exposure", "Motion", "Lens", "PostFX", "HeatHaze", "BrightPass",
            "CalculateGhosts", "FlareMask", "Glare", "Gaussian", "VelocityFill", "simple_tonemap", "LUT", "Histogram", "Lux",
            "LuminanceMinMax", "BilateralGrid", "Autofocus",
        ],
    ),
    (
        Class::DrawLight,
        DRAWS,
        &[
            "TL_PS_", "PS_MIRROR_PBR_", "PS_STUDIOSHOT_", "PSPointLight", "PSSpotLight", "PSCapsuleLight", "PSQuadLight",
            "PS_AreaLight", "light_proxy", "PS_SSSResolve", "ps_mirror_volumetric",
        ],
    ),
    (
        Class::Forward,
        DRAWS,
        &[
            "Textured_Eight", "AlphaTransmission", "BreakableGlass", "HairStrand", "HairCopy", "MirrorReflection",
            "ResolveMirror", "ResolvePortal",
        ],
    ),
    (Class::Impostors, DRAWS, &["PS_Octa"]),
    (
        Class::Gbuffer,
        DRAWS,
        &["Deferred", "GBuffer", "PS_Textured", "PS_PuddleDetect", "PS_Vehicle", "PS_Ped", "PS_PropFoliage"],
    ),
    (
        Class::Particles,
        DRAWS | COMPUTE,
        &[
            "ptfx_", "Particle", "Emit_", "EmitCounts", "Vfx", "GpuSorting", "AttachMesh", "Fire", "PS_corona",
            "PS_DistantLights", "PS_DistantQuadLodLights", "PS_DistantWindowEmissives", "HorizonVehicleLight",
        ],
    ),
    (Class::Decals, DRAWS | COMPUTE, &["Decal", "Decoration", "Weathering", "WindshieldWiper"]),
    (
        Class::TopDown,
        DRAWS | COMPUTE,
        &["TrailMap", "Trailmap", "Trail_", "TopDown", "top_down", "PS_draw", "VirtualTextureWrite", "MapFires", "InteriorDraw"],
    ),
    (
        Class::Ui,
        DRAWS | COMPUTE,
        &[
            "FTex", "FVertex", "FText", "FSolid", "FSwatch", "Bink", "Minimap", "GPSDraw", "FOW", "DrawRounded",
            "PS_DrawMask", "OutlinesRender", "MapBG", "default_ps_tex", "sga_dr_ps", "UIOverlay",
        ],
    ),
    (
        Class::Blits,
        DRAWS,
        &[
            "Blit", "Copy", "Downsample", "Upsample", "srgb_write", "PS_Clear", "ResolveDepth", "RemapDepth", "Luminance",
            "PS_Passthrough", "DilateMask", "FogBlur", "FogColor", "FogVolumeProxy",
        ],
    ),
    (
        Class::Sky,
        DRAWS | COMPUTE,
        &[
            "Sky", "Cloud", "Atmosphere", "AerialPerspective", "Fog", "Scattering", "Transmittance", "Volumetric", "Raymarch",
            "ps_moon", "ps_stars", "ps_sun",
        ],
    ),
    (
        Class::Gi,
        COMPUTE,
        &[
            "Primary_", "IrradianceCache", "ScreenProbe", "FinalGather", "Gather_Classified", "GatherVBuffer", "GatherAlpha",
            "RayBudgeting", "RayBin", "ShaderBin", "RayMiss", "RaytraceVBuffer", "RayPrePass", "ResolveScreenSpace",
            "GenerateRayCoords", "RayTile", "ClearRay", "Disocclusion", "ShadingChange", "ApplyCombinedDeferred", "Diffusion",
            "TemporalResolve1_", "TemporalResolve2_", "BentCones", "SpatialFilter", "LightMix", "AmbientMap", "InsideGeometry",
        ],
    ),
    (
        Class::Classify,
        COMPUTE,
        &[
            "Classif", "MaterialTiles", "MaterialMasks", "material_tiles", "Tiling_", "TileArg", "ResetTiles", "ShadowTile",
            "ShadowUnifiedClear", "ResolveToGBufferTiled", "HairTile",
        ],
    ),
    (
        Class::Culling,
        COMPUTE,
        &[
            "BatchCull", "Cull", "InitCounts", "CulledMeshlet", "BatchCSCull", "PackInstances", "DrawBatch", "DepthPyramid",
            "CollectTriangles", "SurfacePrimitives", "ComputeList", "Visibility",
        ],
    ),
    (
        Class::Lighting,
        COMPUTE,
        &["Gather", "ScreenProbes", "Lighting", "Light", "Shadow", "Classif", "Raymarch", "Volumetric"],
    ),
    (
        Class::Args,
        COMPUTE,
        &[
            "Clear", "Reset", "InitFrame", "Args", "Mip", "Compress", "Copy", "Blit", "Downsample", "Upscale",
            "AlphTransmission", "AlphaTransmission", "DepthProcessing", "MinMax", "Scan", "Reduc",
        ],
    ),
];

impl Class {
    fn bit(self) -> u32 {
        1 << self as u32
    }

    fn name(self) -> &'static str {
        NAMES[self as usize]
    }

    fn parse(text: &str) -> Option<Class> {
        NAMES.iter().position(|n| *n == text).map(|i| ALL[i])
    }

    /// The class [`stage_class`] stored as a byte.
    pub(crate) fn from_u8(raw: u8) -> Class {
        ALL.get(usize::from(raw)).copied().unwrap_or(Class::OtherDraws)
    }
}

/// The render stage of a pipeline of `stages` (stage name and container each), as a byte to keep
/// with it.
pub(crate) fn stage_class<'a>(stages: impl Iterator<Item = (&'a str, &'a [u8])>) -> u8 {
    let stages: Vec<(&str, &[u8])> = stages.collect();
    let compute = stages.iter().any(|(s, _)| *s == "compute");
    let lead = ["compute", "pixel", "mesh", "vertex"]
        .iter()
        .find_map(|want| stages.iter().find(|(s, _)| s == want))
        .and_then(|(_, bytes)| crate::cardmeter::program_name(bytes));
    stage_by_name(lead.as_deref(), compute) as u8
}

/// The render stage of a lead program's name ([`STAGES`]).
fn stage_by_name(name: Option<&str>, compute: bool) -> Class {
    let kind = if compute { COMPUTE } else { DRAWS };
    name.and_then(|name| {
        STAGES
            .iter()
            .find(|(_, kinds, parts)| kinds & kind != 0 && parts.iter().any(|p| name.contains(p)))
            .map(|(class, ..)| *class)
    })
    .unwrap_or(if compute { Class::OtherCompute } else { Class::OtherDraws })
}

/// The name of the render stage of a pipeline whose lead program is named `lead` (a dispatch with
/// `compute`), for the card meter's sums by stage (`crate::cardmeter`).
pub(crate) fn stage_name(lead: &str, compute: bool) -> &'static str {
    stage_by_name(Some(lead), compute).name()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// These classes left out for the whole run.
    Fixed(u32),
    /// The ladder, a step every so many seconds.
    Ladder(u64),
    /// One class left out at a time, a step every so many seconds.
    Drop(u64),
}

fn parse(text: &str) -> Option<Mode> {
    let text = text.trim();
    if text == "ladder" {
        return Some(Mode::Ladder(10));
    }
    if let Some(secs) = text.strip_prefix("ladder:") {
        return secs.parse().ok().filter(|&s| s > 0).map(Mode::Ladder);
    }
    if text == "drop" {
        return Some(Mode::Drop(10));
    }
    if let Some(secs) = text.strip_prefix("drop:") {
        return secs.parse().ok().filter(|&s| s > 0).map(Mode::Drop);
    }
    let mut mask = 0;
    for part in text.split('+') {
        mask |= Class::parse(part.trim())?.bit();
    }
    (mask != 0).then_some(Mode::Fixed(mask))
}

fn mode() -> Option<Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let text = std::env::var("DARNER_GPU_SKIP").ok()?;
        let mode = parse(&text);
        if mode.is_none() && !text.is_empty() && text != "0" {
            tracing::warn!(value = %text, "DARNER_GPU_SKIP not understood: <class>[+<class>...], ladder[:<secs>] or drop[:<secs>]; off");
        }
        mode
    })
}

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    mode().is_some()
}

/// The classes left out at ladder step `step` (0 to [`LADDER`]'s length).
fn ladder_mask(step: usize) -> u32 {
    LADDER.iter().skip(step).fold(0, |m, c| m | c.bit())
}

/// `=drop`'s step of `number`: even steps run everything, step 2k+1 leaves out [`DROP`]`[k]`.
fn drop_step(number: u64) -> usize {
    (number % (2 * DROP.len() as u64)) as usize
}

/// The classes left out at `=drop`'s step `step`.
fn drop_mask(step: usize) -> u32 {
    if step % 2 == 0 { 0 } else { DROP[step / 2].bit() }
}

/// What a step of `mode` numbered `number` leaves out, and its name in the lines.
fn step_of(mode: Mode, number: u64) -> (u32, String) {
    match mode {
        Mode::Fixed(mask) => (mask, format!("{} left out", names(mask))),
        Mode::Ladder(_) => {
            let i = ladder_step(number);
            (ladder_mask(i), format!("ladder: step {i}/{} running {}", LADDER.len(), running(i)))
        }
        Mode::Drop(_) => {
            let i = drop_step(number);
            let mask = drop_mask(i);
            let what = if mask == 0 { "all on".to_owned() } else { format!("{} left out", names(mask)) };
            (mask, format!("drop: step {i}/{} {what}", 2 * DROP.len() - 1))
        }
    }
}

/// The ladder step of `number`, the steps counted from the start.
fn ladder_step(number: u64) -> usize {
    (number % (LADDER.len() as u64 + 1)) as usize
}

/// Bit 31: the switch is on (calls are counted); the others: the classes left out now. [`UNREAD`]
/// until the switch is read.
static STATE: AtomicU32 = AtomicU32::new(UNREAD);
const ON: u32 = 1 << 31;
const UNREAD: u32 = u32::MAX;

/// Calls checked and calls left out, by class, since the last step line.
static CALLS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static SKIPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

#[cold]
fn start() -> u32 {
    // Everything runs (counted) until the world is first drawn ([`presented`]): the loading
    // screens are left as they are.
    let state = if mode().is_some() { ON } else { 0 };
    // Another thread may have read it first: its value, the same.
    match STATE.compare_exchange(UNREAD, state, Relaxed, Relaxed) {
        Ok(_) => state,
        Err(now) => now,
    }
}

fn state() -> u32 {
    match STATE.load(Relaxed) {
        UNREAD => start(),
        s => s,
    }
}

/// Whether a call of `class` is left out now (counted).
#[inline]
pub(crate) fn skip(class: Class) -> bool {
    let s = STATE.load(Relaxed);
    if s == 0 {
        return false;
    }
    counted(s, class)
}

#[inline(never)]
fn counted(s: u32, class: Class) -> bool {
    let s = if s == UNREAD { start() } else { s };
    if s & ON == 0 {
        return false;
    }
    CALLS[class as usize].fetch_add(1, Relaxed);
    let out = s & class.bit() != 0;
    if out {
        SKIPS[class as usize].fetch_add(1, Relaxed);
    }
    out
}

/// Whether a draw (or with `compute` a dispatch) of the title's pipeline `pipeline` is left out now,
/// by the pipeline's render stage.
#[inline]
pub(crate) fn skip_pipeline(pipeline: crate::object::This, compute: bool) -> bool {
    if STATE.load(Relaxed) == 0 {
        return false;
    }
    skip(crate::pipeline::skip_stage(pipeline, compute))
}

/// An indirect command of the title's pipeline `pipeline` (a dispatch with `compute`): left out
/// with its render stage, or, when `clamped` (it reads what a clamp pass wrote), while the clamps
/// are left out (counted to the clamps).
pub(crate) fn skip_guarded(pipeline: crate::object::This, compute: bool, clamped: bool) -> bool {
    let s = STATE.load(Relaxed);
    if s == 0 {
        return false;
    }
    let stage = crate::pipeline::skip_stage(pipeline, compute);
    let s = if s == UNREAD { state() } else { s };
    if clamped && s & ON != 0 && s & Class::Clamps.bit() != 0 {
        CALLS[stage as usize].fetch_add(1, Relaxed);
        SKIPS[Class::Clamps as usize].fetch_add(1, Relaxed);
        return true;
    }
    counted(s, stage)
}

/// Drops the UAV and aliasing barriers of `barriers` while [`Class::Barriers`] is left out (each
/// counted); transitions stay. What is left.
pub(crate) fn barriers(
    barriers: &[windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER],
) -> std::borrow::Cow<'_, [windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER]> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    let s = STATE.load(Relaxed);
    if s == 0 || barriers.iter().all(|b| b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
        return std::borrow::Cow::Borrowed(barriers);
    }
    let kept: Vec<_> = barriers
        .iter()
        .filter(|b| b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION || !skip(Class::Barriers))
        // SAFETY: a bitwise copy of a barrier the caller holds alive for the call; the copy's
        // resource fields are `ManuallyDrop`, never released through it.
        .map(|b| unsafe { std::ptr::read(b) })
        .collect();
    // (`ManuallyDrop` fields: the copies release nothing when they go.)
    if kept.len() == barriers.len() {
        return std::borrow::Cow::Borrowed(barriers);
    }
    std::borrow::Cow::Owned(kept)
}

fn names(mask: u32) -> String {
    let named: Vec<&str> = ALL.iter().filter(|c| mask & c.bit() != 0).map(|c| c.name()).collect();
    if named.is_empty() { "none".to_owned() } else { named.join("+") }
}

/// The classes of the ladder that run at step `step`.
fn running(step: usize) -> String {
    names(LADDER.iter().take(step).fold(0, |m, c| m | c.bit()))
}

/// A step: the title's Presents it holds, the first counted (a second after its start), and the
/// card's microseconds by frame of the lists recorded in it, title's and ours apart.
struct Step {
    number: u64,
    mask: u32,
    first: u64,
    counted: u64,
    end: u64,
    began: Instant,
    ended: Option<Instant>,
    title: BTreeMap<u64, u64>,
    ours: BTreeMap<u64, u64>,
    calls: [u64; CLASSES],
    skips: [u64; CLASSES],
}

impl Step {
    fn new(number: u64, mask: u32, first: u64, began: Instant) -> Step {
        Step {
            number,
            mask,
            first,
            counted: u64::MAX,
            end: u64::MAX,
            began,
            ended: None,
            title: BTreeMap::new(),
            ours: BTreeMap::new(),
            calls: [0; CLASSES],
            skips: [0; CLASSES],
        }
    }
}

struct Book {
    started: Instant,
    steps: VecDeque<Step>,
}

static BOOK: Mutex<Option<Book>> = Mutex::new(None);

/// Waited for the card meter this long at most after a step ends.
const CARD_WAIT: Duration = Duration::from_secs(5);
/// Left out of a step's figures after its start.
const SETTLE: Duration = Duration::from_secs(1);
/// The fixed mode's lines come this often.
const FIXED_SECS: u64 = 10;

/// The mean and median of a step's frames `from..=to` (a frame with no list read counts 0), in
/// milliseconds, and the frames.
fn step_stats(by_frame: &BTreeMap<u64, u64>, from: u64, to: u64) -> (f64, f64, u64) {
    if to < from || from == u64::MAX {
        return (0.0, 0.0, 0);
    }
    let mut us: Vec<u64> = (from..=to).map(|f| by_frame.get(&f).copied().unwrap_or(0)).collect();
    us.sort_unstable();
    let frames = us.len() as u64;
    let mean = us.iter().sum::<u64>() as f64 / frames as f64 / 1e3;
    let median = us[(us.len() - 1) / 2] as f64 / 1e3;
    (mean, median, frames)
}

/// Pairs the card meter read (`crate::cardmeter::collect`): the title's Present count when each list
/// was recorded, its microseconds, and whether it is one of the title's lists (or ours).
pub(crate) fn card_read(pairs: &[(u64, u64, bool)]) {
    if pairs.is_empty() {
        return;
    }
    let mut book = BOOK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(book) = book.as_mut() else { return };
    for &(recorded, us, title) in pairs {
        // A list recorded at Present count n is made for Present n + 1.
        let frame = recorded + 1;
        if let Some(s) = book.steps.iter_mut().find(|s| s.counted <= frame && frame <= s.end) {
            *(if title { &mut s.title } else { &mut s.ours }).entry(frame).or_default() += us;
        }
    }
}

/// Whether the card meter is to hand over what it reads ([`card_read`]).
pub(crate) fn wants_card() -> bool {
    on()
}

/// The step's line, once its lists were read.
fn report(step: &Step, mode: Mode) {
    let (mean, median, frames) = step_stats(&step.title, step.counted, step.end);
    let (ours, _, _) = step_stats(&step.ours, step.counted, step.end);
    let all_frames = step.end.saturating_sub(step.first) + 1;
    let skipped: Vec<String> =
        ALL.iter().filter(|c| step.skips[**c as usize] > 0).map(|c| format!("{} {}", c.name(), step.skips[*c as usize])).collect();
    let calls: Vec<String> = STAGE_CLASSES
        .iter()
        .map(|c| format!("{} {:.1}", c.name(), step.calls[*c as usize] as f64 / all_frames as f64))
        .collect();
    let card = if crate::cardmeter::on() {
        format!("card {mean:.2} ms a frame (median {median:.2}) over {frames} frames; our sync and compare lists {ours:.2} ms a frame")
    } else {
        "card not measured (DARNER_CARD_METER=0)".to_owned()
    };
    let skipped = if skipped.is_empty() { "none".to_owned() } else { skipped.join(", ") };
    // (The ladder's line keeps its earlier shape: "gpu skip ladder: step N <running>: ...".)
    let label = match mode {
        Mode::Ladder(_) => {
            let index = ladder_step(step.number);
            format!(" ladder: step {index} {}", running(index))
        }
        Mode::Fixed(_) => format!(" {} left out", names(step.mask)),
        Mode::Drop(_) => format!(" {}", step_of(mode, step.number).1),
    };
    tracing::info!("gpu skip{label}: {card}; skipped: {skipped}; calls a frame: {}", calls.join(", "));
}

/// The title's present is over on this thread: the mode moves on here, and the steps the card
/// meter has read are reported.
pub(crate) fn presented() {
    let Some(mode) = mode() else { return };
    // Nothing is left out before the world is first drawn.
    if crate::world_since().is_none() {
        return;
    }
    let secs = match mode {
        Mode::Fixed(_) => FIXED_SECS,
        Mode::Ladder(secs) | Mode::Drop(secs) => secs,
    };
    let stepped = !matches!(mode, Mode::Fixed(_));
    let (first_mask, first_label) = step_of(mode, 0);
    let now = Instant::now();
    let present = crate::queue::presented();
    let mut book = BOOK.lock().unwrap_or_else(|e| e.into_inner());
    let book = book.get_or_insert_with(|| {
        STATE.store(ON | first_mask, Relaxed);
        // What was counted while loading is not a step's.
        for (calls, skips) in CALLS.iter().zip(&SKIPS) {
            calls.store(0, Relaxed);
            skips.store(0, Relaxed);
        }
        if stepped {
            tracing::info!(
                "gpu skip: a step every {secs} s from the world's first frame (DARNER_GPU_SKIP; the picture is wrong)"
            );
            tracing::info!("gpu skip {first_label} from here");
        } else {
            tracing::info!(
                "gpu skip: {} left out from the world's first frame to the run's end (DARNER_GPU_SKIP; the picture is \
                 wrong)",
                names(first_mask)
            );
        }
        Book { started: now, steps: VecDeque::from([Step::new(0, first_mask, present + 1, now)]) }
    });
    let number = now.duration_since(book.started).as_secs() / secs;
    let Some(current) = book.steps.back_mut() else { return };
    if current.counted == u64::MAX && now.duration_since(current.began) >= SETTLE {
        current.counted = present + 1;
    }
    if number != current.number {
        current.end = present;
        current.ended = Some(now);
        current.calls = std::array::from_fn(|i| CALLS[i].swap(0, Relaxed));
        current.skips = std::array::from_fn(|i| SKIPS[i].swap(0, Relaxed));
        let (mask, label) = step_of(mode, number);
        STATE.store(ON | mask, Relaxed);
        if stepped {
            tracing::info!("gpu skip {label} from here");
        }
        book.steps.push_back(Step::new(number, mask, present + 1, now));
    }
    // Ended steps whose lists the card meter has read, in order.
    let read_upto = crate::cardmeter::totals().1;
    while book.steps.len() > 1 {
        let Some(first) = book.steps.front() else { break };
        let read = !crate::cardmeter::on() || read_upto > first.end || first.ended.is_some_and(|e| now - e > CARD_WAIT);
        if !read {
            break;
        }
        if let Some(step) = book.steps.pop_front() {
            report(&step, mode);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_and_the_ladder_are_read() {
        assert_eq!(
            parse("ours-copies+other-draws"),
            Some(Mode::Fixed(Class::OursCopies.bit() | Class::OtherDraws.bit()))
        );
        assert_eq!(parse("ladder"), Some(Mode::Ladder(10)));
        assert_eq!(parse("ladder:5"), Some(Mode::Ladder(5)));
        assert_eq!(parse("ladder:0"), None);
        assert_eq!(parse("draws"), None);
        assert_eq!(parse(""), None);
        assert_eq!(parse("ours-copies+rt"), None);
        assert_eq!(parse(" ladder "), Some(Mode::Ladder(10)));
        assert_eq!(parse("drop"), Some(Mode::Drop(10)));
        assert_eq!(parse("drop:6"), Some(Mode::Drop(6)));
        assert_eq!(parse("drop:0"), None);
    }

    #[test]
    fn drop_leaves_out_one_class_between_steps_with_all_on() {
        assert_eq!(drop_mask(drop_step(0)), 0);
        assert_eq!(drop_mask(drop_step(1)), Class::Depth.bit());
        assert_eq!(drop_mask(drop_step(2)), 0);
        assert_eq!(drop_mask(drop_step(33)), Class::Clears.bit());
        assert_eq!(drop_mask(drop_step(39)), Class::Barriers.bit());
        assert_eq!(drop_step(40), 0);
        // Never the clamps alone: their indirect commands would go with them.
        assert!(!DROP.contains(&Class::Clamps));
        // Nor a compute producer of the finer classes: its readers would break.
        for producer in [Class::Gi, Class::Culling, Class::Skinning, Class::Classify, Class::Sky, Class::Args] {
            assert!(!DROP.contains(&producer));
        }
        // Each once.
        assert!(DROP.iter().all(|c| DROP.iter().filter(|d| *d == c).count() == 1));
    }

    #[test]
    fn the_step_lines_give_every_render_stage() {
        let stages = ALL.iter().filter(|c| STAGE_CLASSES.contains(c)).count();
        // All but our copies, the title's copies, the clamps and the barriers.
        assert_eq!(stages, CLASSES - 4);
        assert_eq!(STAGE_CLASSES.len(), stages);
    }

    #[test]
    fn every_class_has_its_own_bit_and_name() {
        assert!(ALL.iter().enumerate().all(|(i, c)| *c as usize == i));
        assert_eq!(ALL.iter().fold(0, |m, c| m | c.bit()).count_ones() as usize, CLASSES);
        assert_eq!(ALL.iter().fold(0, |m, c| m | c.bit()) & ON, 0);
        assert!(ALL.iter().all(|c| Class::parse(c.name()) == Some(*c)));
        assert_eq!(parse("top-down+clears"), Some(Mode::Fixed(Class::TopDown.bit() | Class::Clears.bit())));
    }

    #[test]
    fn the_ladder_adds_a_class_a_step_and_starts_again() {
        let every = LADDER.iter().fold(0, |m, c| m | c.bit());
        assert_eq!(ladder_mask(ladder_step(0)), every);
        assert_eq!(ladder_mask(ladder_step(1)), every & !Class::OursCopies.bit());
        assert_eq!(ladder_mask(ladder_step(3)) & Class::Clamps.bit(), 0);
        assert_ne!(ladder_mask(ladder_step(3)) & Class::Barriers.bit(), 0);
        // The clears come back right after the barriers, before every stage.
        assert_eq!(ladder_mask(ladder_step(5)) & Class::Clears.bit(), 0);
        assert_ne!(ladder_mask(ladder_step(5)) & Class::Depth.bit(), 0);
        assert_eq!(ladder_mask(ladder_step(27)), 0);
        assert_eq!(ladder_step(28), 0);
        assert_eq!(ladder_mask(ladder_step(29)), every & !Class::OursCopies.bit());
        // Every class is in the ladder, once.
        assert_eq!(every, ALL.iter().fold(0, |m, c| m | c.bit()));
        assert_eq!(LADDER.len(), CLASSES);
        assert_eq!(running(0), "none");
        assert_eq!(running(2), "ours-copies+title-copies");
        // A clamp comes back before every stage its commands are of.
        let clamps = LADDER.iter().position(|c| *c == Class::Clamps);
        assert!(STAGE_CLASSES.iter().all(|s| LADDER.iter().position(|c| c == s) > clamps));
    }

    #[test]
    fn a_steps_figures_leave_out_its_first_frames_and_count_frames_with_nothing_read() {
        let by_frame: BTreeMap<u64, u64> = [(10, 99_000), (11, 2_000), (12, 4_000), (14, 3_000)].into();
        // Frames 11 to 14: 2, 4, 0, 3 ms.
        let (mean, median, frames) = step_stats(&by_frame, 11, 14);
        assert_eq!(frames, 4);
        assert!((mean - 2.25).abs() < 1e-9);
        assert!((median - 2.0).abs() < 1e-9);
        assert_eq!(step_stats(&by_frame, u64::MAX, u64::MAX).2, 0);
        assert_eq!(step_stats(&by_frame, 15, 14).2, 0);
    }

    #[test]
    fn pipelines_are_staged_by_their_lead_programs_name() {
        assert_eq!(stage_by_name(Some("PS_CascadeShadows_PositionOnly"), false), Class::Shadows);
        assert_eq!(stage_by_name(Some("VS_Terrain_PositionOnly"), false), Class::Depth);
        assert_eq!(stage_by_name(Some("PS_Textured_Opaque"), false), Class::Gbuffer);
        assert_eq!(stage_by_name(Some("PS_DeferredDecal"), false), Class::Gbuffer);
        assert_eq!(stage_by_name(Some("CS_ShadowRenderTiledCascades"), true), Class::Lighting);
        assert_eq!(stage_by_name(Some("CS_TAA_Resolve"), true), Class::Post);
        assert_eq!(stage_by_name(Some("PS_Bloom"), false), Class::Post);
        assert_eq!(stage_by_name(Some("CS_Skinning"), true), Class::Skinning);
        assert_eq!(stage_by_name(Some("PS_Sky"), false), Class::Sky);
        assert_eq!(stage_by_name(None, true), Class::OtherCompute);
        assert_eq!(stage_by_name(Some("PS_RenderFaces"), false), Class::OtherDraws);
        assert_eq!(Class::from_u8(Class::Lighting as u8), Class::Lighting);
        assert_eq!(Class::from_u8(Class::Args as u8), Class::Args);
        assert_eq!(stage_by_name(Some("TL_PS_PBR_MATERIAL_STANDARD"), false), Class::DrawLight);
        assert_eq!(stage_by_name(Some("PS_Textured_Eight"), false), Class::Forward);
        assert_eq!(stage_by_name(Some("PS_MirrorReflectionDeferredTextured"), false), Class::Forward);
        assert_eq!(stage_by_name(Some("PS_OctaTint"), false), Class::Impostors);
        assert_eq!(stage_by_name(Some("ptfx_PS_nolocallights"), false), Class::Particles);
        assert_eq!(stage_by_name(Some("ptfx_PS_shadow_alphathreshold"), false), Class::Shadows);
        assert_eq!(stage_by_name(Some("PS_TiledWeathering_WEATHERING_TILETYPE_ID_WET"), false), Class::Decals);
        assert_eq!(stage_by_name(Some("PS_RasterizeWaterVolumeExposedSurface"), false), Class::Sim);
        assert_eq!(stage_by_name(Some("PS_draw_screen_space"), false), Class::TopDown);
        assert_eq!(stage_by_name(Some("PS_TrailMapBlitForReadBackNonFiltered"), false), Class::TopDown);
        assert_eq!(stage_by_name(Some("FTexTGCxformEAlpha"), false), Class::Ui);
        assert_eq!(stage_by_name(Some("PS_UpsampleCopy"), false), Class::Blits);
        assert_eq!(stage_by_name(Some("PS_HeatHaze"), false), Class::Post);
        // The dispatches: the finer classes before the broad light and argument rules, skinning
        // before post's `Motion`, particles before light.
        assert_eq!(stage_by_name(Some("CS_BatchCullMeshlets"), true), Class::Culling);
        assert_eq!(stage_by_name(Some("CS_BatchCullMeshlets_ParaboloidShadows"), true), Class::Culling);
        assert_eq!(stage_by_name(Some("CS_InitDepthPyramid4x4"), true), Class::Culling);
        assert_eq!(stage_by_name(Some("CS_HorizonVehicleLightCulling"), true), Class::Particles);
        assert_eq!(stage_by_name(Some("CS_BatchCullPreSkinnedMeshlets"), true), Class::Skinning);
        assert_eq!(stage_by_name(Some("CSComputeSkinningPedSecMotionVelocity"), true), Class::Skinning);
        assert_eq!(stage_by_name(Some("CS_InterpolateStrands"), true), Class::Skinning);
        assert_eq!(stage_by_name(Some("ptfx_CS_LightingEmissiveAmbientSprite"), true), Class::Particles);
        assert_eq!(stage_by_name(Some("CS_UpdateSkinnedAttachMeshParticles"), true), Class::Particles);
        assert_eq!(stage_by_name(Some("CS_InverseFFT_X"), true), Class::Sim);
        assert_eq!(stage_by_name(Some("CS_CompositeSimDataIntoOutputTexture0101"), true), Class::Sim);
        assert_eq!(stage_by_name(Some("CS_IrradianceCache_Shade"), true), Class::Gi);
        assert_eq!(stage_by_name(Some("CS_ClassifyTilesOptimised_v2"), true), Class::Classify);
        assert_eq!(stage_by_name(Some("CS_SkyView"), true), Class::Sky);
        // (Post's `LUT` comes first.)
        assert_eq!(stage_by_name(Some("CS_SkyAtmosphereLUT"), true), Class::Post);
        assert_eq!(stage_by_name(Some("CS_ClusterLightsWorldSpace"), true), Class::Lighting);
        assert_eq!(stage_by_name(Some("CS_ResetIndirectArgs"), true), Class::Args);
        assert_eq!(stage_by_name(Some("CS_CopyDepth"), true), Class::Args);
        assert_eq!(stage_by_name(Some("MSTS_VS_CascadeShadows_draw_PNTriTexture"), true), Class::Shadows);
        // The draw-only rules hold for no dispatch, the dispatch-only ones for no draw.
        assert_eq!(stage_by_name(Some("CS_Textured_Eight"), true), Class::OtherCompute);
        assert_eq!(stage_by_name(Some("PS_Cull"), false), Class::OtherDraws);
        assert_eq!(stage_name("CS_Tree_BatchCull", true), "culling");
        assert_eq!(stage_name("?", false), "other-draws");
    }
}
