//! The host side of the mesh pre-pass (`DARNER_MESH_PREPASS=1` or `=auto`, off by default): the
//! mesh draws of the heaviest mesh programs run as a compute twin, which writes each group's
//! vertices, primitives and indices to a record, and a thin mesh program, which copies its
//! group's record to its outputs and runs the program's own work for a group without one (the
//! translator's side, `darner_shader::emit::mesh_prepass`).
//!
//! Why: those programs are 128 lanes of 4,000-6,000 console instructions on about 255 host
//! registers, and the mesh stage keeps about one group per SM in flight (its output memory): a
//! group lives 40-73 us with the cores 4-5 % busy. On an RTX 5080 (`mesh-study-20261207`,
//! `bench-1.txt`, 1,000 draws of such a program into 256x256, the same pixels each way): the
//! mesh program alone 0.70-4.67 ms; all the twins, one barrier, then all the thin draws
//! 0.25-1.63 ms (2.5-3.6 times faster); each draw's twin, a barrier and its thin draw in turn
//! 19.6-47 ms (7-40 times slower). So a barrier is never recorded per draw: a list's mesh draws
//! are held back as a run (`crate::draw`'s `prepass`) and recorded together when the run ends.
//! The phase-B study (`phaseb-study-20261207`, `bench-vs-1..6.txt`) adds: the G-buffer's mesh
//! work is mostly INDIRECT executions (5.74 ms of 6.9, about 28,400 groups in 5,470
//! executions); the twin and thin way is 0.24-0.35 times the mesh program's time where a group
//! lives over about 20 us, 0.4-0.7 at 10-20 us, and 1.4-2.1 times SLOWER for light programs
//! (4-5 us). Hence indirect draws are taken ([`slot`]) and, with `=auto`, programs are taken by
//! their measured group lifetime ([`auto`]).
//!
//! Which programs ([`verdict`]): with `DARNER_MESH_PREPASS_ONLY=<hash>[,<hash>...]` those
//! alone; with `=1` the ones the study measured ([`START`]) and every mesh program of at least
//! `DARNER_MESH_PREPASS_MIN` console instructions (decoded from its code; 1,000 when unset);
//! with `=auto` each mesh program is first drawn as it is, a sample of its draws timed on the
//! card ([`probe_read`]), and taken when its groups live `DARNER_MESH_PREPASS_MIN_US` (10 when
//! unset) or longer. Only programs the translator takes (no group memory: all of the game's)
//! and pipelines whose two host pipelines are made.
//!
//! A run ([`Plan`]) puts its taken draws' records one after the other in one buffer: a direct
//! draw's groups, an indirect one's fixed slot of [`slot`] groups (`DARNER_MESH_PREPASS_SLOT`,
//! 16 when unset), at most `DARNER_MESH_PREPASS_MB` megabytes (128 when unset; a run that would
//! pass it ends there and the draw starts the next) and [`RUN_DRAWS`] taken draws. An indirect
//! draw's twin runs as many groups as the batched argument clamp gives it (the draw's groups
//! after the clamp, at most the slot: `crate::indirect::batch::TWIN_AT`); its groups past the
//! slot run the program's own work in the thin program. Runs of fewer than
//! `DARNER_MESH_PREPASS_RUN_MIN` taken draws (8 when unset) record no twins: their draws go as
//! the title gave them.
//!
//! `DARNER_MESH_CENSUS=1`: every `DARNER_MESH_CENSUS_EVERY`-th run with twins (64 when unset)
//! copies its draws' group 0 headers (and an indirect draw's clamped record) to a read-back,
//! read a couple of seconds later: by program, the groups, the console's own vertex and
//! primitive counts (weighted by groups), and the groups past an indirect draw's slot ([`Row`]).
//!
//! The counters ([`line`]) are on the frame-rate line with the switch on.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `DARNER_MESH_PREPASS=1` or `=auto` (off by default).
pub(crate) fn on() -> bool {
    darner_shader::emit::mesh_prepass()
}

/// `DARNER_MESH_PREPASS=auto`: programs are taken by their measured group lifetime.
pub(crate) fn auto() -> bool {
    static AUTO: OnceLock<bool> = OnceLock::new();
    *AUTO.get_or_init(|| on() && std::env::var("DARNER_MESH_PREPASS").is_ok_and(|v| v == "auto"))
}

/// The programs the study measured (`mesh-study-20261207`), taken whatever their size:
/// `MS_VS_TransformTerrainNormalTint` and its twin program, `MSNC_VS_PropFoliageSkinDeferred`
/// and its three twin programs, `MS_VS_CascadeShadows_drawTexture`.
pub(crate) const START: [&str; 7] = [
    "df4b2c7798c14c90",
    "fbe31916e0abe6e7",
    "89a622617919c92a",
    "2261729d62078bd2",
    "0ac2fafd42617ea0",
    "adc5c689b0552cc2",
    "fee9ff4dc2e5a1ff",
];

/// Console instructions from which a mesh program is taken when no list is given (`=1`).
const MIN_INSTRUCTIONS: usize = 1000;

/// Taken draws in a run at most.
pub(crate) const RUN_DRAWS: usize = 512;

/// Draws and state settings a run holds at most: past them it ends ([`End::Cap`]).
pub(crate) const RUN_HELD: usize = 4096;

/// `DARNER_MESH_PREPASS_ONLY`: the hashes given, if any.
fn only() -> Option<&'static [String]> {
    static ONLY: OnceLock<Option<Vec<String>>> = OnceLock::new();
    ONLY.get_or_init(|| hashes(&std::env::var("DARNER_MESH_PREPASS_ONLY").ok()?)).as_deref()
}

/// The 16-digit hashes of a list, lower case; `None` for a list without one.
fn hashes(value: &str) -> Option<Vec<String>> {
    let listed: Vec<String> = value
        .split(',')
        .map(str::trim)
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .collect();
    (!listed.is_empty()).then_some(listed)
}

/// A whole-number switch, else `default`, within `range`.
fn number(name: &str, default: u64, range: std::ops::RangeInclusive<u64>) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
        .clamp(*range.start(), *range.end())
}

/// `DARNER_MESH_PREPASS_MIN`, else [`MIN_INSTRUCTIONS`].
fn min_instructions() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| number("DARNER_MESH_PREPASS_MIN", MIN_INSTRUCTIONS as u64, 0..=1 << 20) as usize)
}

/// `DARNER_MESH_PREPASS_MB` in bytes (1 to 1,024 megabytes; 128 when unset): a run's records
/// at most.
pub(crate) fn run_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| number("DARNER_MESH_PREPASS_MB", 128, 1..=1024) << 20)
}

/// `DARNER_MESH_PREPASS_SLOT` (1 to 1,024; 16 when unset): the groups of an indirect draw that
/// have a record; its groups past them run the program's own work.
pub(crate) fn slot() -> u32 {
    static SLOT: OnceLock<u32> = OnceLock::new();
    *SLOT.get_or_init(|| number("DARNER_MESH_PREPASS_SLOT", 16, 1..=1024) as u32)
}

/// `DARNER_MESH_PREPASS_RUN_MIN` (8 when unset): a run of fewer taken draws records no twins.
pub(crate) fn run_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| number("DARNER_MESH_PREPASS_RUN_MIN", 8, 0..=RUN_DRAWS as u64) as usize)
}

/// Whether the pre-pass takes the mesh program `hash` of `instructions` console instructions
/// (asked only by the rule of `=1`): `None` while `=auto` has not decided yet.
pub(crate) fn verdict(hash: &str, instructions: impl FnOnce() -> usize) -> Option<bool> {
    match only() {
        Some(_) => Some(choose(only(), hash, instructions, 0)),
        None if auto() => decided(hash),
        None => Some(choose(None, hash, instructions, min_instructions())),
    }
}

/// [`verdict`]'s rule with `=1`.
fn choose(only: Option<&[String]>, hash: &str, instructions: impl FnOnce() -> usize, min: usize) -> bool {
    match only {
        Some(listed) => listed.iter().any(|h| h == hash),
        None => START.contains(&hash) || instructions() >= min,
    }
}

/// Where a run puts its draws' records: in one buffer, each draw's after the last's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The records' bytes so far: the next draw's base.
    pub(crate) bytes: u64,
    /// Taken draws.
    pub(crate) draws: usize,
}

/// What a run does with a draw ([`Plan::admit`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admit {
    /// Taken: its group 0's record starts at this byte of the run's buffer.
    At(u32),
    /// The run ends first: a run of its own takes it.
    Ends(End),
    /// No run takes it.
    Never(Not),
}

impl Plan {
    /// A draw of `groups` groups with records (a direct draw's groups, an indirect draw's
    /// [`slot`]) of `record_bytes` bytes, in a run of at most `room` bytes and `cap` taken
    /// draws. Its records follow the run's last draw's, so every base is the sum of the earlier
    /// draws' groups times their record bytes (a multiple of 16, as every record's bytes are).
    pub(crate) fn admit(&mut self, groups: u32, record_bytes: u32, room: u64, cap: usize) -> Admit {
        let need = u64::from(groups) * u64::from(record_bytes);
        if need == 0 || need > room || room > u64::from(u32::MAX) {
            return Admit::Never(Not::TooBig);
        }
        if self.draws >= cap {
            return Admit::Ends(End::Cap);
        }
        if self.bytes + need > room {
            return Admit::Ends(End::Full);
        }
        let base = self.bytes as u32;
        self.bytes += need;
        self.draws += 1;
        Admit::At(base)
    }
}

/// Whether a run of `taken` taken draws records twins ([`run_min`]): fewer go as they are.
pub(crate) fn twins_wanted(taken: usize, min: usize) -> bool {
    taken > 0 && taken >= min
}

/// The bytes of the records' buffer a recording takes for a run of `bytes` of records: a power
/// of two from 1 MiB, so that buffers of a few sizes go round the card's scratch pool.
pub(crate) fn buffer_bytes(bytes: u64) -> u64 {
    bytes.max(1 << 20).next_power_of_two()
}

/// Why a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// A title call that records into the list (a draw that is not a mesh draw, a dispatch, a
    /// barrier, a copy, a clear, a query, the list's close or its reset).
    Recorded,
    /// Render targets set: a run holds no change of targets (their descriptors are read when
    /// they are set).
    Targets,
    /// An indirect execution a run does not hold (not a mesh draw, or not clamped in a batch).
    Indirect,
    /// A mesh draw a run does not hold (`DARNER_TABLEFILL`).
    Mesh,
    /// Its buffer's room: the run is split.
    Full,
    /// Its taken draws ([`RUN_DRAWS`]) or all it holds ([`RUN_HELD`]).
    Cap,
}

/// Why a mesh draw of a pipeline the pre-pass takes ran as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Not {
    /// An indirect execution not clamped in a batch (a count buffer, more than one record,
    /// `DARNER_INDIRECT_BATCH=0`, `DARNER_INDIRECT_DIRECT`): its record has no twin dispatch.
    Indirect,
    /// Its thin pipeline or twin pipeline is not made yet (or was refused).
    Unmade,
    /// Under a sample mask (its masked pixel program is not the thin pipeline's).
    Masked,
    /// Groups in y or z, none, or more in x than a dispatch takes.
    Grid,
    /// More records than a run's buffer holds.
    TooBig,
    /// `DARNER_TABLEFILL`: a table's fill version is the list's latest at the run's end, not
    /// the draw's.
    Tables,
    /// `DARNER_MESH_TEST`.
    Test,
    /// At the run's end: no buffer for its records.
    Buffer,
    /// At the run's end: its twin could not be bound.
    Bind,
}

/// What a run held, counted when it ends ([`ended`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) direct: usize,
    pub(crate) indirect: usize,
    pub(crate) plain: usize,
    pub(crate) sets: usize,
}

/// Since the last [`line`]: runs, draws taken direct and indirect, draws held as they are,
/// state settings held, twins dispatched direct and indirect, record bytes, runs without twins,
/// census samples; runs ended by [`End`], draws not taken by [`Not`]; and pipelines taken since
/// the start.
static RUNS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static ENDS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static NOTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static PIPELINES: AtomicU64 = AtomicU64::new(0);

/// A title pipeline the pre-pass takes was first drawn with.
pub(crate) fn pipeline_taken() {
    PIPELINES.fetch_add(1, Relaxed);
}

/// A run that held `held` ended for `end`, with `bytes` of records; `twins`: whether it
/// recorded twins.
pub(crate) fn ended(end: End, held: Held, bytes: u64, twins: bool) {
    RUNS[0].fetch_add(1, Relaxed);
    RUNS[1].fetch_add(held.direct as u64, Relaxed);
    RUNS[2].fetch_add(held.indirect as u64, Relaxed);
    RUNS[3].fetch_add(held.plain as u64, Relaxed);
    RUNS[4].fetch_add(held.sets as u64, Relaxed);
    if twins {
        RUNS[7].fetch_add(bytes, Relaxed);
    } else if held.direct + held.indirect > 0 {
        RUNS[8].fetch_add(1, Relaxed);
    }
    ENDS[end as usize].fetch_add(1, Relaxed);
}

/// A twin was dispatched, an indirect draw's if `indirect`.
pub(crate) fn twin_dispatched(indirect: bool) {
    RUNS[if indirect { 6 } else { 5 }].fetch_add(1, Relaxed);
}

/// A mesh draw of a pipeline the pre-pass takes ran as it is, for `not`.
pub(crate) fn not_taken(not: Not) {
    NOTS[not as usize].fetch_add(1, Relaxed);
}

/// The counters per frame of the last `frames`, with the switch on; the census and `=auto`'s
/// verdicts after them.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let [runs, direct, indirect, plain, sets, twins_direct, twins_indirect, bytes, small, samples] =
        RUNS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let [recorded, targets, by_indirect, mesh, full, cap] = ENDS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let [not_batched, not_made, masked, grid, too_big, tables, test, buffer, bind] =
        NOTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let per_run = if runs > 0.0 { (direct + indirect + plain) / runs } else { 0.0 };
    let census = census_read();
    tracing::info!(
        "mesh pre-pass per frame (DARNER_MESH_PREPASS={}, slot {}): {} pipelines taken so far, {} programs taken by auto; \
         {runs:.1} runs ({per_run:.1} draws a run), draws held: taken direct {direct:.1}, taken indirect {indirect:.1}, \
         as they are {plain:.1}, state settings {sets:.1}; twins dispatched direct {twins_direct:.1}, indirect \
         {twins_indirect:.1}; runs without twins (fewer than {} taken) {small:.1}; {:.1} MB of records; overflow groups \
         (census samples) {}; census samples {samples:.2}; runs ended by a call that records {recorded:.1}, targets \
         {targets:.1}, an indirect execution {by_indirect:.1}, a mesh draw not held {mesh:.1}, room (split) {full:.1}, \
         the caps {cap:.1}; draws of taken pipelines run as they are: indirect not batched {not_batched:.1}, pipelines \
         not made {not_made:.1}, sample mask {masked:.1}, grid {grid:.1}, too big {too_big:.1}, DARNER_TABLEFILL \
         {tables:.1}, DARNER_MESH_TEST {test:.1}, no record buffer {buffer:.1}, twin not bound {bind:.1}",
        if auto() { "auto" } else { "1" },
        slot(),
        PIPELINES.load(Relaxed),
        AUTO_TAKEN.load(Relaxed),
        run_min(),
        bytes / 1e6,
        census.overflow,
    );
    census.log();
}

// ---- `=auto`: programs by their measured group lifetime ----

/// `DARNER_MESH_PREPASS_MIN_US` (10 when unset): the group lifetime in microseconds from which
/// `=auto` takes a program.
fn min_us() -> f64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| number("DARNER_MESH_PREPASS_MIN_US", 10, 0..=100_000)) as f64
}

/// `DARNER_MESH_PREPASS_WIDTH` (64 when unset): the groups of one program the card runs at
/// once, for a draw's group lifetime from its time ([`life_us`]).
fn width() -> u32 {
    static WIDTH: OnceLock<u32> = OnceLock::new();
    *WIDTH.get_or_init(|| number("DARNER_MESH_PREPASS_WIDTH", 64, 1..=4096) as u32)
}

/// Timed draws of a program `=auto` decides on.
const SAMPLES: usize = 24;
/// One draw in this many of an undecided program is timed.
const PROBE_EVERY: u32 = 8;
/// Programs `=auto` keeps apart at most; later ones are never taken.
const PROGRAMS: usize = 4096;

/// By key: 0 while undecided, 1 taken, 2 not; and the draws asked so far.
static STATE: [AtomicU8; PROGRAMS] = [const { AtomicU8::new(0) }; PROGRAMS];
static ASKED: [AtomicU32; PROGRAMS] = [const { AtomicU32::new(0) }; PROGRAMS];
static AUTO_TAKEN: AtomicU64 = AtomicU64::new(0);

/// The programs `=auto` measures: their hashes by key, and the lifetimes read so far.
#[derive(Default)]
struct Measured {
    keys: std::collections::HashMap<String, u32>,
    programs: Vec<(String, Vec<f64>)>,
}

static MEASURED: Mutex<Option<Measured>> = Mutex::new(None);

/// `=auto`: the key of mesh program `hash` (made at the first ask), `None` past [`PROGRAMS`].
pub(crate) fn auto_key(hash: &str) -> Option<u32> {
    let mut m = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(Measured::default);
    if let Some(&key) = m.keys.get(hash) {
        return Some(key);
    }
    let key = u32::try_from(m.programs.len()).ok().filter(|&k| (k as usize) < PROGRAMS)?;
    m.keys.insert(hash.to_owned(), key);
    m.programs.push((hash.to_owned(), Vec::new()));
    Some(key)
}

/// `=auto`'s verdict on `hash`: `None` while it measures (or before its first draw).
fn decided(hash: &str) -> Option<bool> {
    let key = auto_key(hash)?;
    match STATE[key as usize].load(Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// Whether this draw of the program of `key` is timed (`=auto`, undecided): one in
/// [`PROBE_EVERY`].
pub(crate) fn wants_probe(key: u32) -> bool {
    let k = key as usize;
    k < PROGRAMS && STATE[k].load(Relaxed) == 0 && ASKED[k].fetch_add(1, Relaxed).is_multiple_of(PROBE_EVERY)
}

/// A group's lifetime in microseconds from a draw of `groups` groups (0: not known, an indirect
/// draw's) that took `us` on the card: the card runs [`width`] groups of it at once, so a draw
/// of more lives as long as its waves of them.
pub(crate) fn life_us(us: u64, groups: u32, width: u32) -> f64 {
    let waves = groups.div_ceil(width.max(1)).max(1);
    us as f64 / f64::from(waves)
}

/// The verdict on lifetimes `samples` (sorted here): taken when their median is `min_us` or
/// more.
pub(crate) fn decide(samples: &mut [f64], min_us: f64) -> bool {
    samples.sort_by(f64::total_cmp);
    !samples.is_empty() && samples[samples.len() / 2] >= min_us
}

/// The card's time of a timed draw (`crate::cardmeter`'s `Kind::Probe`, read a second after):
/// to its program's lifetimes; with [`SAMPLES`] of them, the verdict, logged once.
pub(crate) fn probe_read(key: u32, groups: u32, us: u64) {
    let k = key as usize;
    if k >= PROGRAMS || STATE[k].load(Relaxed) != 0 {
        return;
    }
    let mut m = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
    let Some((hash, samples)) = m.as_mut().and_then(|m| m.programs.get_mut(k)) else {
        return;
    };
    samples.push(life_us(us, groups, width()));
    if samples.len() < SAMPLES {
        return;
    }
    let taken = decide(samples, min_us());
    let median = samples[samples.len() / 2];
    STATE[k].store(if taken { 1 } else { 2 }, Relaxed);
    if taken {
        AUTO_TAKEN.fetch_add(1, Relaxed);
    }
    tracing::info!(
        "mesh pre-pass (DARNER_MESH_PREPASS=auto): program {hash} groups live {median:.1} us (median of {} timed draws, \
         lowest {:.1}, highest {:.1}): {} (from {} us)",
        samples.len(),
        samples[0],
        samples[samples.len() - 1],
        if taken { "taken" } else { "not taken" },
        min_us(),
    );
    *samples = Vec::new();
}

// ---- `DARNER_MESH_CENSUS=1` ----

/// `DARNER_MESH_CENSUS=1` (with the pre-pass; off by default).
pub(crate) fn census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var("DARNER_MESH_CENSUS").is_ok_and(|v| v == "1"))
}

/// Whether this run with twins is one the census samples: every `DARNER_MESH_CENSUS_EVERY`-th
/// (64 when unset).
pub(crate) fn census_due() -> bool {
    static EVERY: OnceLock<u64> = OnceLock::new();
    static RUNS: AtomicU64 = AtomicU64::new(0);
    let every = *EVERY.get_or_init(|| number("DARNER_MESH_CENSUS_EVERY", 64, 1..=1 << 20));
    census() && RUNS.fetch_add(1, Relaxed).is_multiple_of(every)
}

/// Bytes of a sampled draw in the census's read-back: its group 0's header, then (an indirect
/// draw's) its clamped record.
pub(crate) const SAMPLE_BYTES: u64 = 32;

/// A taken draw of a sampled run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Sample {
    /// Its mesh program's hash.
    pub(crate) program: String,
    /// Its records' base in the run's buffer.
    pub(crate) base: u32,
    /// The groups that have a record: a direct draw's groups, an indirect draw's slot.
    pub(crate) slots: u32,
    /// An indirect draw: its groups are in its clamped record.
    pub(crate) indirect: bool,
}

/// What the census knows of a program, from its sampled draws.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Row {
    pub(crate) draws: u64,
    pub(crate) groups: u64,
    /// Groups past an indirect draw's slot (the thin program ran their own work).
    pub(crate) overflow: u64,
    /// Draws whose group 0's record carried its mark and the console's request, the groups
    /// they weigh, and their vertices and primitives times those groups.
    pub(crate) requests: u64,
    pub(crate) weight: u64,
    pub(crate) vertices: u64,
    pub(crate) primitives: u64,
}

impl Row {
    /// A sampled draw: `header` its group 0's header as read back, `clamped` an indirect
    /// draw's clamped record (x, y, z).
    pub(crate) fn add(&mut self, s: &Sample, header: [u32; 4], clamped: [u32; 3]) {
        let groups = if s.indirect {
            if clamped[1] == 1 && clamped[2] == 1 { clamped[0] } else { 0 }
        } else {
            s.slots
        };
        self.draws += 1;
        self.groups += u64::from(groups);
        if s.indirect {
            self.overflow += u64::from(groups.saturating_sub(s.slots));
        }
        // (A record of this run's twin: its mark; an empty draw wrote none.)
        if groups > 0 && header[3] == (s.base | 1) && header[2] >> 31 != 0 {
            let w = u64::from(groups);
            self.requests += 1;
            self.weight += w;
            self.vertices += u64::from(header[2] & 0xFFF) * w;
            self.primitives += u64::from(header[2] >> 12 & 0xFFF) * w;
        }
    }
}

/// A sampled run's read-back and its draws, and when it was recorded.
struct Taken {
    buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    samples: Vec<Sample>,
    at: std::time::Instant,
}

// SAFETY: a host buffer (free-threaded), read only behind the lock.
unsafe impl Send for Taken {}

/// Sampled runs not read yet, and the rows since the last line.
static CENSUS: Mutex<(Vec<Taken>, Option<std::collections::HashMap<String, Row>>)> = Mutex::new((Vec::new(), None));

/// A sampled run's read-back `buffer` (copies of [`SAMPLE_BYTES`] a draw, in `samples`' order,
/// recorded into a list), read once its list has long run.
pub(crate) fn census_taken(buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource, samples: Vec<Sample>) {
    let mut c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    c.0.push(Taken { buffer, samples, at: std::time::Instant::now() });
    RUNS[9].fetch_add(1, Relaxed);
}

/// What [`line`] says of the census.
#[derive(Default)]
struct Census {
    overflow: u64,
    rows: Vec<(String, Row)>,
}

impl Census {
    fn log(&self) {
        if self.rows.is_empty() {
            return;
        }
        for (program, r) in self.rows.iter().take(16) {
            let per = |x: u64| if r.weight > 0 { x as f64 / r.weight as f64 } else { 0.0 };
            tracing::info!(
                "  mesh census {program}: {} draws sampled, {:.1} groups a draw, {:.1} vertices and {:.1} primitives a \
                 group (the console's request, weighted by groups; {} of the draws told it), {} groups past the slot",
                r.draws,
                r.groups as f64 / r.draws.max(1) as f64,
                per(r.vertices),
                per(r.primitives),
                r.requests,
                r.overflow,
            );
        }
    }
}

/// Reads the sampled runs recorded more than two seconds ago (their lists have run), and gives
/// the rows since the last call, the most groups first.
fn census_read() -> Census {
    if !census() {
        return Census::default();
    }
    let mut c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let (old, young): (Vec<Taken>, Vec<Taken>) =
        std::mem::take(&mut c.0).into_iter().partition(|t| now.duration_since(t.at) >= std::time::Duration::from_secs(2));
    c.0 = young;
    let rows = c.1.get_or_insert_with(Default::default);
    for t in old {
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        let len = t.samples.len() * SAMPLE_BYTES as usize;
        let mut at = std::ptr::null_mut();
        let (range, none) = (D3D12_RANGE { Begin: 0, End: len }, D3D12_RANGE::default());
        // SAFETY: a read-back buffer of at least `len` bytes, its copies long done.
        if unsafe { t.buffer.Map(0, Some(&raw const range), Some(&mut at)) }.is_err() || at.is_null() {
            continue;
        }
        for (i, s) in t.samples.iter().enumerate() {
            // SAFETY: inside the mapped range, read as words.
            let word = |k: usize| unsafe { at.cast::<u32>().add(i * SAMPLE_BYTES as usize / 4 + k).read_volatile() };
            let header = [word(0), word(1), word(2), word(3)];
            let clamped = [word(4), word(5), word(6)];
            rows.entry(s.program.clone()).or_default().add(s, header, clamped);
        }
        // SAFETY: mapped above; nothing written.
        unsafe { t.buffer.Unmap(0, Some(&raw const none)) };
    }
    let mut rows: Vec<(String, Row)> = std::mem::take(rows).into_iter().collect();
    rows.sort_by_key(|(_, r)| std::cmp::Reverse(r.groups));
    Census { overflow: rows.iter().map(|(_, r)| r.overflow).sum(), rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOM: u64 = 16 << 20;

    #[test]
    fn records_follow_each_other_from_the_run_start() {
        let mut plan = Plan::default();
        // Records of 16,912 bytes (the bench's), then of 4,096.
        assert_eq!(plan.admit(1, 16_912, ROOM, RUN_DRAWS), Admit::At(0));
        assert_eq!(plan.admit(3, 16_912, ROOM, RUN_DRAWS), Admit::At(16_912));
        assert_eq!(plan.admit(2, 4_096, ROOM, RUN_DRAWS), Admit::At(4 * 16_912));
        assert_eq!(plan.admit(1, 4_096, ROOM, RUN_DRAWS), Admit::At(4 * 16_912 + 2 * 4_096));
        assert_eq!(plan, Plan { bytes: 4 * 16_912 + 3 * 4_096, draws: 4 });
    }

    #[test]
    fn every_base_is_the_sum_of_the_draws_before_and_on_16_bytes() {
        let mut plan = Plan::default();
        let draws: Vec<(u32, u32)> = (0..200).map(|i| (1 + i % 4, 16 * (1 + (i * 37) % 1100))).collect();
        let mut sum = 0u64;
        for &(groups, bytes) in &draws {
            match plan.admit(groups, bytes, ROOM, RUN_DRAWS) {
                Admit::At(base) => {
                    assert_eq!(u64::from(base), sum);
                    assert_eq!(base % 16, 0);
                    sum += u64::from(groups) * u64::from(bytes);
                }
                other => panic!("{other:?} at {sum}"),
            }
        }
    }

    /// An indirect draw takes a fixed slot whatever its groups (on the card): the draws after
    /// it start a slot of records later, direct ones mixed in as their groups.
    #[test]
    fn indirect_draws_take_a_slot_each() {
        let mut plan = Plan::default();
        let (slot, rec) = (16u32, 16_912u32);
        let mut bases = Vec::new();
        for groups in [slot, 3, slot, slot, 1] {
            match plan.admit(groups, rec, 128 << 20, RUN_DRAWS) {
                Admit::At(base) => bases.push(base),
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(bases, [0, 16 * rec, 19 * rec, 35 * rec, 51 * rec]);
        // Every group of a slot lies inside it: group g of a draw at its base, below the slot.
        for w in bases.windows(2) {
            assert!(w[1] - w[0] >= rec, "{bases:?}");
        }
        // 32 a slot: twice the bytes.
        let mut wide = Plan::default();
        assert_eq!(wide.admit(32, rec, 128 << 20, RUN_DRAWS), Admit::At(0));
        assert_eq!(wide.admit(32, rec, 128 << 20, RUN_DRAWS), Admit::At(32 * rec));
    }

    #[test]
    fn a_full_run_ends_and_the_next_takes_the_draw() {
        let mut plan = Plan::default();
        let room = 3 * 16_912;
        assert_eq!(plan.admit(2, 16_912, room, RUN_DRAWS), Admit::At(0));
        // Two more groups do not fit: the run ends, and is not changed.
        assert_eq!(plan.admit(2, 16_912, room, RUN_DRAWS), Admit::Ends(End::Full));
        assert_eq!(plan, Plan { bytes: 2 * 16_912, draws: 1 });
        // One does.
        assert_eq!(plan.admit(1, 16_912, room, RUN_DRAWS), Admit::At(2 * 16_912));
        // A new run takes the two from its start.
        let mut next = Plan::default();
        assert_eq!(next.admit(2, 16_912, room, RUN_DRAWS), Admit::At(0));
    }

    #[test]
    fn the_draw_cap_ends_a_run() {
        let mut plan = Plan::default();
        for i in 0..3 {
            assert_eq!(plan.admit(1, 16, ROOM, 3), Admit::At(16 * i));
        }
        assert_eq!(plan.admit(1, 16, ROOM, 3), Admit::Ends(End::Cap));
        assert_eq!(plan.draws, 3);
    }

    #[test]
    fn a_draw_no_run_holds_is_never_taken() {
        let mut plan = Plan::default();
        assert_eq!(plan.admit(1000, 16_912, ROOM, RUN_DRAWS), Admit::Never(Not::TooBig));
        assert_eq!(plan.admit(0, 16_912, ROOM, RUN_DRAWS), Admit::Never(Not::TooBig));
        // (Nor in a run of more room than a base can name.)
        assert_eq!(plan.admit(1, 16, 8 << 30, RUN_DRAWS), Admit::Never(Not::TooBig));
        assert_eq!(plan, Plan::default());
    }

    /// Runs of fewer taken draws than the least record no twins; the buffer is a power of two
    /// from 1 MiB.
    #[test]
    fn small_runs_and_buffer_sizes() {
        assert!(!twins_wanted(0, 0));
        assert!(!twins_wanted(7, 8));
        assert!(twins_wanted(8, 8));
        assert!(twins_wanted(1, 0));
        assert_eq!(buffer_bytes(1), 1 << 20);
        assert_eq!(buffer_bytes((1 << 20) + 1), 2 << 20);
        assert_eq!(buffer_bytes(100 << 20), 128 << 20);
    }

    #[test]
    fn the_programs_taken() {
        let listed = hashes("DF4B2C7798C14C90, nonsense,89a622617919c92a").expect("two hashes");
        assert_eq!(listed, ["df4b2c7798c14c90", "89a622617919c92a"]);
        assert_eq!(hashes(" , x"), None);
        // A list: those alone, whatever their size.
        assert!(choose(Some(&listed), "89a622617919c92a", || 0, 1000));
        assert!(!choose(Some(&listed), "fee9ff4dc2e5a1ff", || 9000, 1000));
        // None: the measured ones, and the big ones.
        assert!(choose(None, "fee9ff4dc2e5a1ff", || 500, 1000));
        assert!(choose(None, "0123456789abcdef", || 1000, 1000));
        assert!(!choose(None, "0123456789abcdef", || 999, 1000));
    }

    /// `=auto`: a draw's time is its groups' lifetime up to the groups the card runs at once,
    /// shared by their waves past that; the median decides.
    #[test]
    fn the_selection_by_group_lifetime() {
        assert_eq!(life_us(40, 5, 64), 40.0);
        assert_eq!(life_us(40, 0, 64), 40.0, "an indirect draw's groups are not known: one wave");
        assert_eq!(life_us(40, 64, 64), 40.0);
        assert_eq!(life_us(40, 65, 64), 20.0);
        assert_eq!(life_us(90, 300, 64), 18.0);
        // Heavy (31-53 us a group) is taken, light (4-5 us) is not, at 10 us.
        let mut heavy: Vec<f64> = vec![31.0, 53.0, 40.0, 2.0, 45.0];
        assert!(decide(&mut heavy, 10.0));
        let mut light: Vec<f64> = vec![4.0, 5.0, 4.5, 60.0, 4.2];
        assert!(!decide(&mut light, 10.0), "one slow sample does not take it");
        assert!(!decide(&mut [], 10.0));
        // The median: a program at the line is taken.
        assert!(decide(&mut [9.0, 10.0, 11.0], 10.0));
    }

    /// The census: groups from the clamped record of an indirect draw (overflow past its slot),
    /// a direct draw's own; the console's request from a marked header, weighted by groups.
    #[test]
    fn census_accounting() {
        let mut row = Row::default();
        let ind = Sample { program: "p".into(), base: 0x100, slots: 16, indirect: true };
        // 20 groups clamped, 4 past the slot; 64 vertices, 30 primitives.
        row.add(&ind, [128, 128, 1 << 31 | 30 << 12 | 64, 0x101], [20, 1, 1]);
        assert_eq!((row.draws, row.groups, row.overflow, row.requests, row.weight), (1, 20, 4, 1, 20));
        assert_eq!((row.vertices, row.primitives), (64 * 20, 30 * 20));
        // A direct draw of 5 groups: its own groups, never past.
        let dir = Sample { program: "p".into(), base: 0x2000, slots: 5, indirect: false };
        row.add(&dir, [128, 128, 1 << 31 | 10 << 12 | 32, 0x2001], [0; 3]);
        assert_eq!((row.draws, row.groups, row.overflow, row.weight), (2, 25, 4, 25));
        assert_eq!(row.vertices, 64 * 20 + 32 * 5);
        // Not this run's record (the mark of another base), or no request: counted, not told.
        row.add(&dir, [128, 128, 1 << 31 | 10 << 12 | 32, 0x3001], [0; 3]);
        row.add(&dir, [128, 128, 0, 0x2001], [0; 3]);
        assert_eq!((row.draws, row.requests, row.weight), (4, 2, 25));
        // An empty indirect draw (a record over the budget is all zeros): no groups, no request.
        row.add(&ind, [0; 4], [0; 3]);
        assert_eq!((row.draws, row.groups, row.requests), (5, 35, 2));
    }
}
