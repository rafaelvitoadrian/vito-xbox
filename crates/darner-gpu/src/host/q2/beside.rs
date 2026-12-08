//! Frame beside, check mode (`DARNER_FRAME_BESIDE=check`; off by default;
//! `1` runs as `check` until the real thing is built): what running frame
//! N's lighting compute on the compute queue while frame N+1's early and
//! geometry lists run on the direct queue would give, simulated per frame
//! pair on copies of what was planned. Nothing sent to the card changes:
//! the real plan, its ops, waits, fences, order and lists are the same as
//! without the switch.
//!
//! Why: at native 1440p a frame's lighting is mostly compute (the stretches
//! of S4, `super`'s notes) and the next frame's geometry mostly drawing;
//! today the submission's end joins its stretches on the direct queue and
//! the direct queue is FIFO, so nothing of N+1 runs beside N's lighting.
//! The design (`scarlett-results/overlap-study-20261208/t2-design.md`,
//! sections 1-3 and 5) relaxes only the edges between N's L calls and N+1's
//! E/G calls (rules R1-R7) and needs at least one swap of the direct
//! queue's order a frame. This module says how much would run at once, what
//! still waits and why, before any of it is built.
//!
//! - Phases, learned over the last [`LEARN`] frames (medians), by title list
//!   (a recording, all its host parts after cuts together) in the frame's
//!   order, from the title's draws counted per list ([`work`]): E ends at
//!   the first title list with at least `DARNER_FRAME_BESIDE_DRAWS` (64)
//!   draws by which the frame's draws so far pass 3 % (the geometry run's
//!   start); G ends just after the title list by which they pass
//!   `DARNER_FRAME_BESIDE_SHARE` (88) %; L is the rest. Every part takes its
//!   title list's phase. `DARNER_FRAME_BESIDE_SPLIT=<a>,<b>` fixes the two
//!   ends instead. (The first build took host parts for title lists and the
//!   end of geometry from the twins' E1 writes and the first stretch: run
//!   `bes-1`, E 0-10 G 10-23 L 23-673, nothing beside.)
//! - Recording ([`submitted`], under `super::ORDER` and the queues' state,
//!   on the thread that sends): each call becomes a node with its queue,
//!   host textures, twinned textures, phase, and the waits the real ops gave
//!   it (a wait on a queue stands for the queue's next call: FIFO). Each
//!   part's card time comes from the second queue's stamps of the same part
//!   (`super::StampRing`); a part without one takes the learned time of its
//!   program and title list; a title part on the direct queue with neither,
//!   between stamped ones of its frame, takes an even share of that queue's
//!   time in the frame that no stamp accounts for (an upper bound: idle time
//!   is in it too). Both are counted.
//! - The shadow ([`shadow`]), between N and N+1, once N+1 is
//!   [`LAG`] frames old: R1 the end joins of N's lighting submissions go,
//!   and N's next direct call waits for its latest compute call before it;
//!   R2 N+1's E stretches run on the direct queue; R7 a prelude of states a
//!   compute list may record runs in the stretch after it. An N+1 E/G call
//!   waits for an N call only for: a host texture both name (N+1's E1/E2
//!   textures are another copy, the twins' virtual copies), an E2 carry's
//!   source, an upload's target, title memory of unknown buffers (every two
//!   title calls: strict; left out in the column "if buffers are free"),
//!   the layer's work by kind (ranged kinds by what they touch: refreshes
//!   against declared writes, card copies against flights with declared
//!   writes; the others for all of N's compute), a title wait passed for an
//!   N flight (I2). Within a frame every wait of the real plan stays.
//! - Three policies, each scheduled on two FIFO queues ([`schedule`]): (a)
//!   `no reorder`; (b) `one swap`: N's submissions from a swap point on are
//!   held and N+1's E/G submissions go ahead until one would wait for a
//!   held call or meets a bound (ours, a send or work of the layer's own
//!   that is not ranged, a CPU wait, N+1's lighting); every candidate point
//!   is tried, the learned one (best mean over the last pairs) is reported;
//!   (c) `swap per island`: N's direct submissions after its first lighting
//!   compute are released one by one, each behind as many N+1 E/G
//!   submissions as the compute before it is expected to take.
//! - Checked: pairs the shadow runs at once or reversed that today's
//!   schedule does not, naming a host texture both (after twins) or, strict,
//!   title memory one writes; a schedule that cannot finish (a wait for a
//!   held signal); the host fence's values in plan order. Should be 0.
//!
//! - The CPU against the card: every call starts no sooner than its
//!   submission was sent, on the direct queue's clock (the PC counter at
//!   the send, by the queue's calibration), placed by frame N's first
//!   stamped direct part. A CPU wait releases a held tail only if it waits
//!   for a held value. A line says how much of N+1's E/G work was sent when
//!   the card reached the swap point, and when the first wait for a held
//!   value came; every 30 s one pair's schedule under (c) is traced. (Run
//!   `bes-2`, before these: every wait, mostly frame pacing on older values,
//!   ended the slice at once, and N+1's work counted as waiting from the
//!   pair's start: 0.00 ms beside everywhere.)
//!
//! What is not modelled: sends of the layer's own between
//! submissions other than as bounds and waits, the side queue (taken as the
//! direct queue), the line's and wall-clock bounds of the hold, and per-list
//! card meter times for parts without a stamp.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{CallMarks, Engine, K_BESIDE, K_CARD, K_OURS, K_OWNED, K_SEND, K_STEPS, K_SYNC, KIND_NAMES, Op, PRE_LEGAL, Part, Why};

/// `DARNER_FRAME_BESIDE` as given: asked for, and whether as `1`.
fn parse(value: Option<&str>) -> (bool, bool) {
    match value.map(str::trim) {
        Some("check") => (true, false),
        Some("1") => (true, true),
        _ => (false, false),
    }
}

/// The switches `check` needs that are not set.
fn missing(overlap: bool, ranges: bool, stretch: bool, twins: bool) -> Vec<&'static str> {
    let mut out = Vec::new();
    if !overlap {
        out.push("DARNER_ASYNC_QUEUE=1|check");
    }
    if !ranges {
        out.push("DARNER_Q2_RANGES=1");
    }
    if !stretch {
        out.push("DARNER_STRETCH_QUEUE=1");
    }
    if !twins {
        out.push("DARNER_FRAME_TWINS=check|1");
    }
    out
}

/// Whether the check runs (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let (asked, one) = parse(std::env::var("DARNER_FRAME_BESIDE").ok().as_deref());
        if !asked {
            return false;
        }
        if one {
            return false;
        }
        let missing = missing(
            super::overlap(),
            super::ranges(),
            super::stretch_mode() != super::StretchMode::Off,
            crate::twins::on(),
        );
        if !missing.is_empty() {
            tracing::warn!(
                target: "darner_gpu::beside",
                "DARNER_FRAME_BESIDE=check is left off: it needs {}",
                missing.join(", ")
            );
            return false;
        }
        tracing::info!(
            target: "darner_gpu::beside",
            draws = draws_least(),
            share = share(),
            split = ?split(),
            "DARNER_FRAME_BESIDE=check: frame N's lighting compute beside frame N+1's early and geometry lists, simulated per \
             frame pair on copies of the plan (nothing on the card changes); lines every 5 s, candidates every 30 s"
        );
        true
    })
}

/// The draws a title list needs to begin geometry
/// (`DARNER_FRAME_BESIDE_DRAWS`, 64).
fn draws_least() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_FRAME_BESIDE_DRAWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64).max(1))
}

/// The percent of a frame's draws by which geometry has ended
/// (`DARNER_FRAME_BESIDE_SHARE`, 88).
fn share() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_FRAME_BESIDE_SHARE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(88).clamp(1, 100))
}

/// `DARNER_FRAME_BESIDE_SPLIT=<a>,<b>`: E and G end at these title lists.
fn parse_split(value: Option<&str>) -> Option<(u16, u16)> {
    let (a, b) = value?.trim().split_once(',')?;
    let (a, b): (u16, u16) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (a <= b).then_some((a, b))
}

fn split() -> Option<(u16, u16)> {
    static SPLIT: OnceLock<Option<(u16, u16)>> = OnceLock::new();
    *SPLIT.get_or_init(|| parse_split(std::env::var("DARNER_FRAME_BESIDE_SPLIT").ok().as_deref()))
}

/// Where a frame's phases end, from its draws by title list: E at the
/// first list with at least `least` draws by which the frame's draws pass 3
/// %, G just after the list by which they pass `share` %.
fn phase_ends(draws: &[u32], least: u32, share: u32) -> Option<(u16, u16)> {
    let total: u64 = draws.iter().map(|&d| u64::from(d)).sum();
    if total == 0 {
        return None;
    }
    let (mut sum, mut e) = (0u64, None);
    for (i, &d) in draws.iter().enumerate() {
        sum += u64::from(d);
        if e.is_none() && d >= least && sum * 100 >= total * 3 {
            e = Some(i);
        }
    }
    let e = e?.min(usize::from(NONE) - 1) as u16;
    let g = (share_end(draws, share)? + 1).max(e);
    Some((e, g))
}

/// The title list (its ordinal in the frame) by which the frame's draws
/// `draws` (by title list) pass `share` % (`None`: no draws). Also frame
/// twins' split (`crate::twins`, `DARNER_FRAME_TWINS_SHARE`).
pub(crate) fn share_end(draws: &[u32], share: u32) -> Option<u16> {
    let total: u64 = draws.iter().map(|&d| u64::from(d)).sum();
    if total == 0 {
        return None;
    }
    let mut sum = 0u64;
    for (i, &d) in draws.iter().enumerate() {
        sum += u64::from(d);
        if sum * 100 >= total * u64::from(share) {
            return Some(i.min(usize::from(NONE) - 2) as u16);
        }
    }
    None
}

/// Whether the title's draws and dispatches are counted per host list and
/// parts after a cut marked ([`work`], `super::PartMarks::continues`): for
/// this check, and for frame twins' split (`crate::twins`).
pub(crate) fn counting() -> bool {
    on() || crate::twins::copies() || crate::passes::on()
}

/// A title draw (`compute`: dispatch) recorded into `list`
/// (`crate::draw::State::bind`, before every draw and dispatch).
pub(crate) fn work(list: &super::super::HostList, compute: bool) {
    if counting() {
        list.stretch.worked(compute);
    }
}

/// Sends of the layer's own to the direct queue since the last submission:
/// other sends, card syncs (`super::order_for`).
static SENDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// CPU waits for a value since the last submission (`super::wait_compute`):
/// the value, and the PC's counter when the wait began. (A leaf lock, of
/// any thread that waits; [`WAITS_KEPT`] at most, more counted.)
static CPU_WAITS: Mutex<Vec<(u64, i64)>> = Mutex::new(Vec::new());
static WAITS_DROPPED: AtomicU64 = AtomicU64::new(0);
const WAITS_KEPT: usize = 256;

thread_local! {
    /// When this thread began the wait it is in (`cpu_wait_begins`).
    static WAIT_BEGAN: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

/// A send of the layer's own went to the direct queue.
pub(crate) fn layer_sent(card_sync: bool) {
    if on() {
        SENDS[usize::from(card_sync)].fetch_add(1, Relaxed);
    }
}

/// This thread begins a CPU wait for the host fence (`super::super`'s
/// `wait_host_fence` and settle): [`cpu_waited`] dates it from here.
pub(crate) fn cpu_wait_begins() {
    if on() {
        WAIT_BEGAN.set(super::pc_now());
    }
}

/// The CPU waited for `value` (`super::wait_compute`, after the host
/// fence), since [`cpu_wait_begins`] on this thread if it was called.
pub(crate) fn cpu_waited(value: u64) {
    if !on() {
        return;
    }
    // The thread that lands flights waits for every flight in turn
    // (`super::super`'s `relay_worker`: 1,997 to 2,000 of each 2,000 waits,
    // run `bes-6`). It holds nobody up: a held flight lands later, that is
    // all. Its waits release nothing, so they are not counted.
    if std::thread::current().name() == Some("darner-relay") {
        WAIT_BEGAN.set(0);
        return;
    }
    let began = match WAIT_BEGAN.replace(0) {
        0 => super::pc_now(),
        at => at,
    };
    // Who waits (run `bes-5`: 5 waits a frame for a value of the held part
    // end every slice 0.45 ms after the swap point): the callers of the
    // last 2,000 waits, by count.
    {
        static WHO: Mutex<Option<(std::collections::HashMap<String, u64>, u64)>> = Mutex::new(None);
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let ours: Vec<&str> = trace
            .lines()
            .map(str::trim)
            .filter(|l| l.contains("darner_") && !l.contains("beside::") && !l.contains("wait_compute"))
            .map(|l| l.split_once(": ").map_or(l, |(_, f)| f))
            .take(5)
            .collect();
        let mut who = WHO.lock().unwrap_or_else(|e| e.into_inner());
        let (by, n) = who.get_or_insert_with(Default::default);
        *by.entry(ours.join(" <- ")).or_default() += 1;
        *n += 1;
        if *n >= 2000 {
            let mut top: Vec<(String, u64)> = by.drain().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1));
            for (callers, count) in top.iter().take(8) {
                tracing::info!("frame beside (check): CPU waits by caller, of the last 2000: {count} x {callers}");
            }
            *n = 0;
        }
    }
    let mut waits = CPU_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if waits.len() < WAITS_KEPT {
        waits.push((value, began));
    } else {
        WAITS_DROPPED.fetch_add(1, Relaxed);
    }
}

/// No list position.
const NONE: u16 = u16::MAX;
/// The queues, as [`Engine`] numbers them.
const D: u8 = 0;
const C: u8 = 1;
/// Frames kept, and frames learned over.
const KEEP: usize = 40;
const LEARN: usize = 32;
/// Frames learned before the first pair is simulated.
const LEARN_FIRST: usize = 8;
/// Frames after N+1 before the pair is simulated (its parts' stamps come
/// back once it has landed).
const LAG: u64 = 4;
/// Swap points tried a pair, at most.
const CANDIDATES_MOST: usize = 48;
/// Calls the window keeps at most (more: it starts over, counted).
const NODES_MOST: usize = KEEP * 4096;
/// Learned part times and program names kept at most.
const EST_MOST: usize = 16384;
const LEADS_MOST: usize = 4096;
/// Violations logged one by one.
const VIOLATIONS_LOGGED: u32 = 16;
const EPS: f64 = 1e-6;

/// The phase of a call in its frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Phase {
    /// Before the geometry run's first title list (cull, prep).
    #[default]
    E,
    /// Geometry.
    G,
    /// Lighting and the rest.
    L,
}

/// What a call is.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Kind {
    /// With a title direct list.
    #[default]
    Title,
    /// A stretch (S4).
    Stretch,
    /// A title compute queue's lists (S1).
    TitleCompute,
    /// A prelude of states alone a compute list may record (R7).
    Legal,
    /// Any other prelude.
    Prelude,
    /// Lists of the layer's own, or of a submission of ours.
    Layer,
}

/// Why an N+1 E/G call waits (the waits left, by cause).
const C_TEXTURE: u8 = 0;
const C_CARRY: u8 = 1;
const C_UPLOAD: u8 = 2;
const C_UNKNOWN: u8 = 3;
/// Plus the `K_` bit's place.
const C_LAYER: u8 = 4;
const C_TITLE_WAIT: u8 = 12;
const C_ISLAND: u8 = 13;
const C_PRELUDE: u8 = 14;
const C_EARLY: u8 = 15;
const C_TITLE_COMPUTE: u8 = 16;
/// A wait of the real plan within a frame, kept.
const C_KEPT: u8 = 17;
/// R1: N's direct call behind its latest compute call before it.
const C_R1: u8 = 18;
const CAUSES: usize = 19;

fn cause_name(c: usize) -> String {
    match c as u8 {
        C_TEXTURE => "texture named by both".into(),
        C_CARRY => "twin carry source".into(),
        C_UPLOAD => "upload target".into(),
        C_UNKNOWN => "unknown buffers".into(),
        C_TITLE_WAIT => "title wait".into(),
        C_ISLAND => "island order".into(),
        C_PRELUDE => "prelude not legal".into(),
        C_EARLY => "early stretch".into(),
        C_TITLE_COMPUTE => "title compute queue".into(),
        C_KEPT => "within the frame".into(),
        C_R1 => "R1".into(),
        k => format!("layer {}", KIND_NAMES[usize::from(k - C_LAYER)]),
    }
}

/// What releases a held tail (policies b and c).
const B_OURS: usize = 0;
const B_LAYER: usize = 1;
const B_CPU: usize = 2;
const B_LIGHTING: usize = 3;
const B_NAMED: usize = 4;
const BOUNDS: usize = 5;
const BOUND_NAMES: [&str; BOUNDS] =
    ["ours or synchronous", "layer sends or work not ranged", "a CPU wait", "N+1's lighting", "a slice call waiting for the tail"];

/// Work of the layer's own that waits for all of N's compute (R5).
const UNRANGED: u8 = K_BESIDE | K_OWNED | K_SEND | K_SYNC | K_OURS;

const POLICIES: usize = 3;
const POLICY_NAMES: [&str; POLICIES] = ["no reorder", "one swap", "swap per island"];

// ------------------------------------------------------------- the inputs

/// A run's facts, taken where its submission is prepared.
#[derive(Clone, Debug, Default)]
struct RunFacts {
    title: bool,
    /// Its title list's position among the title lists of its frame
    /// ([`NONE`]: not a title list): the parts of one recording share it.
    ord: u16,
    /// The title's draws and dispatches recorded into it.
    draws: u32,
    dispatches: u32,
    lead: Option<Box<str>>,
    /// Host copies of its E1/E2 textures, and of them the E2 ones (a carry
    /// at their first use in a frame); sorted.
    twinned: Vec<usize>,
    carried: Vec<usize>,
}

/// What the shadow planner needs of a submission's runs, by run (in the
/// order of `super::Ask`'s runs).
pub(crate) struct Facts {
    /// The title's frame (0: not known).
    frame: u64,
    runs: Vec<RunFacts>,
}

/// The learner's view of `runs`' title lists, right after
/// `crate::twins::walk` (the learner's mutex once).
pub(crate) fn view(runs: &[&super::super::HostList]) -> Option<crate::twins::BesideView> {
    if !on() {
        return None;
    }
    crate::twins::beside_view(runs.iter().filter(|r| r.mark_kind == crate::marks::ListKind::Title).map(|r| &r.frame_twins))
}

/// Title lists of a frame counted in submission order: the frame and the
/// next position. (Also frame twins' positions, `crate::twins`.)
#[derive(Default)]
pub(crate) struct Ordinals {
    frame: u64,
    next: u32,
}

impl Ordinals {
    /// The position of a title part of `frame`; `continued`: it goes on the
    /// recording of the title part before it.
    pub(crate) fn take(&mut self, frame: u64, continued: bool) -> u16 {
        if frame != self.frame {
            *self = Ordinals { frame, next: 0 };
        }
        if !(continued && self.next > 0) {
            self.next += 1;
        }
        (self.next - 1).min(u32::from(NONE) - 1) as u16
    }
}

/// Counted where submissions are prepared, one at a time (the submission
/// lock); the mutex once a submission.
static ORDINALS: Mutex<Ordinals> = Mutex::new(Ordinals { frame: 0, next: 0 });

/// The facts of `runs` with the learner's `view` of them. Twinned textures
/// are found as host copies here, before the queues' locks: a title texture
/// a list being submitted names is alive.
pub(crate) fn facts(runs: &[&super::super::HostList], view: Option<crate::twins::BesideView>) -> Option<Facts> {
    if !on() {
        return None;
    }
    let frame = view.as_ref().map_or(0, |v| v.frame);
    let mut ordinals = ORDINALS.lock().unwrap_or_else(|e| e.into_inner());
    let mut k = 0usize;
    let runs = runs
        .iter()
        .map(|run| {
            let title = run.mark_kind == crate::marks::ListKind::Title;
            let mut f = RunFacts { title, ord: NONE, ..RunFacts::default() };
            if !title {
                return f;
            }
            let (draws, dispatches, continued) = run.stretch.work();
            f.draws = draws;
            f.dispatches = dispatches;
            if frame != 0 {
                f.ord = ordinals.take(frame, continued);
            }
            if let Some((lead, textures)) = view.as_ref().and_then(|v| v.slots.get(k)) {
                f.lead = lead.clone();
                for &(resource, e1) in textures {
                    if let Some(copy) = crate::resource::made_copy(resource as crate::object::This) {
                        let key = std::sync::Arc::as_ptr(&copy) as usize;
                        f.twinned.push(key);
                        if !e1 {
                            f.carried.push(key);
                        }
                    }
                }
                f.twinned.sort_unstable();
                f.twinned.dedup();
                f.carried.sort_unstable();
                f.carried.dedup();
            }
            k += 1;
            f
        })
        .collect();
    Some(Facts { frame, runs })
}

/// A submission as `super::send_overlap` planned it.
pub(crate) struct Sent<'a> {
    pub(super) value: u64,
    pub(super) ask: Option<&'a super::Ask>,
    /// A synchronous one (no ask).
    pub(super) sync: bool,
    pub(super) calls: &'a [(Range<usize>, Engine)],
    /// By call, what it is to the stretches (`super::call_marks`).
    pub(super) marks: &'a [CallMarks],
    /// By list, its `ID3D12CommandList` pointer.
    pub(super) raws: &'a [usize],
    pub(super) ops: &'a [Op],
    pub(super) parts: &'a [Part],
    /// Parts read back since the last submission: queue, place, first and
    /// last tick.
    pub(super) timed: Vec<(Engine, u64, u64, u64)>,
    /// Each queue's ticks a second.
    pub(super) hz: [f64; 2],
    /// The PC's counter as it is sent, and the direct queue's clock against
    /// it: card ticks, PC ticks, card ticks per PC tick.
    pub(super) qpc: i64,
    pub(super) clock: Option<(f64, f64, f64)>,
}

/// The PC counter's `qpc` on the direct queue's clock.
fn on_card(clock: Option<(f64, f64, f64)>, qpc: i64) -> Option<f64> {
    clock.map(|(card, cpu, per)| card + (qpc as f64 - cpu) * per)
}

static SHADOW: Mutex<Option<Shadowing>> = Mutex::new(None);

/// A submission planned (`super::send_overlap`, before its ops go to the
/// queues): recorded, and the pairs of frames due simulated. The mutex
/// once.
pub(crate) fn submitted(sent: Sent) {
    if !on() {
        return;
    }
    let mut shadow = SHADOW.lock().unwrap_or_else(|e| e.into_inner());
    shadow.get_or_insert_with(Shadowing::new).submitted(sent);
}

// ------------------------------------------------------------- recording

#[derive(Clone, Copy, Debug)]
struct Dep {
    to: u64,
    why: u8,
    /// The end join of a submission (S4: its last wait, for its stretches).
    join: bool,
}

struct Node {
    q: u8,
    sub: u64,
    kind: Kind,
    /// Its card time (ms) and its stamps (ticks), once they came back.
    dur: Option<f64>,
    span: Option<(u64, u64)>,
    ord: u16,
    lead: u32,
    title: bool,
    draws: u32,
    textures: Vec<usize>,
    twinned: Vec<usize>,
    carried: Vec<usize>,
    deps: Vec<Dep>,
}

struct SubRec {
    value: u64,
    first: u64,
    end: u64,
    kinds: u8,
    layer: bool,
    ours: bool,
    sync: bool,
    uploads: Vec<usize>,
    reads: Vec<(usize, usize)>,
    writes: Vec<(usize, usize)>,
    sends: [u32; 2],
    /// When it was sent, and the CPU waits since the submission before
    /// (value, when the wait began), on the direct queue's clock (ticks).
    submit: Option<f64>,
    waits: Vec<(u64, Option<f64>)>,
    ord: u16,
    lead: u32,
}

struct FrameRec {
    frame: u64,
    first_node: u64,
    first_sub: u64,
}

/// What the lines say, since the last one.
#[derive(Default)]
struct Acc {
    pairs: u64,
    today: f64,
    pred: [[f64; 2]; POLICIES],
    beside: [[f64; 2]; POLICIES],
    waits: [[(f64, f64); CAUSES]; POLICIES],
    bounds: [[u64; BOUNDS]; POLICIES],
    violations: [u64; POLICIES],
    unknown_ms: f64,
    unknown_n: f64,
    /// Of them, filled from the direct queue's unaccounted time.
    filled_n: f64,
    filled_ms: f64,
    /// Frame N's draws and card ms by phase.
    draws: [f64; 3],
    ms: [f64; 3],
    no_learned: u64,
    skipped: u64,
    /// Pairs with no timeline; CPU waits for a held value and for an
    /// earlier one; the first for a held value (ms after the swap point,
    /// N+1 submissions sent by then); N+1's E/G work sent when the card
    /// reached the swap point; all of N+1's E/G work (ms).
    no_timeline: u64,
    cpu_held: f64,
    cpu_earlier: f64,
    first_held: Vec<(f64, f64)>,
    lead: Vec<f64>,
    n1_eg: f64,
}

/// The 30 s lines: swap candidates and islands by list position.
#[derive(Default)]
struct Long {
    pairs: u64,
    /// Calls with no time and no estimate, by queue and [`Kind`]: count,
    /// and of them filled.
    unknown: [[(f64, f64); KINDS]; 2],
    /// Position: lead, gain strict, gain free, pairs.
    candidates: HashMap<u16, (u32, f64, f64, u64)>,
    /// Position: lead, compute before it expected (ms), N+1 submissions
    /// ahead, pairs.
    islands: HashMap<u16, (u32, f64, f64, u64)>,
}

struct Shadowing {
    nodes: VecDeque<Node>,
    node_base: u64,
    subs: VecDeque<SubRec>,
    sub_base: u64,
    frames: VecDeque<FrameRec>,
    /// What waiting for a signal means, by signal: the compute fence, the
    /// host fence, a mark, the side queue's fence.
    sig: [HashMap<u64, Vec<u64>>; 4],
    /// Waits on each queue (direct, compute, side) for its next call.
    pending: [Vec<Dep>; 3],
    last: [Option<u64>; 3],
    /// Parts not timed yet: (queue, place) to call.
    by_part: HashMap<(u8, u64), u64>,
    /// Learned part times (ms) by queue, lead program, position.
    est: HashMap<(u8, u32, u16), f64>,
    leads: HashMap<Box<str>, u32>,
    lead_names: Vec<Box<str>>,
    last_ord: u16,
    /// Per frame lately: where E and G ended, title lists.
    e_at: VecDeque<u16>,
    g_at: VecDeque<u16>,
    lists: VecDeque<u16>,
    /// The direct queue's ticks a second.
    hz: f64,
    evaluated: u64,
    /// By pair lately: the swap points tried and their gain (free).
    history: VecDeque<Vec<(u16, f64)>>,
    acc: Acc,
    long: Long,
    logged: u32,
    /// Starts over for too many calls, learned times or names dropped.
    caps: [u64; 3],
    line_at: Instant,
    /// The last trace of a pair ([`TraceRow`]).
    trace_at: Instant,
    long_at: Instant,
}

fn median(mut v: Vec<u16>) -> Option<u16> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    Some(v[v.len() / 2])
}

/// A call as the recording sees it before its waits.
struct CallInfo {
    kind: Kind,
    ord: u16,
    lead: u32,
    title: bool,
    draws: u32,
    textures: Vec<usize>,
    twinned: Vec<usize>,
    carried: Vec<usize>,
}

impl Shadowing {
    fn new() -> Shadowing {
        let now = Instant::now();
        Shadowing {
            nodes: VecDeque::new(),
            node_base: 0,
            subs: VecDeque::new(),
            sub_base: 0,
            frames: VecDeque::new(),
            sig: Default::default(),
            pending: Default::default(),
            last: [None; 3],
            by_part: HashMap::new(),
            est: HashMap::new(),
            leads: HashMap::new(),
            lead_names: vec!["(none)".into()],
            last_ord: 0,
            e_at: VecDeque::new(),
            g_at: VecDeque::new(),
            lists: VecDeque::new(),
            hz: 0.0,
            evaluated: 0,
            history: VecDeque::new(),
            acc: Acc::default(),
            long: Long::default(),
            logged: 0,
            caps: [0; 3],
            line_at: now,
            trace_at: now,
            long_at: now,
        }
    }

    fn next_node(&self) -> u64 {
        self.node_base + self.nodes.len() as u64
    }

    fn next_sub(&self) -> u64 {
        self.sub_base + self.subs.len() as u64
    }

    fn lead(&mut self, name: Option<&str>) -> u32 {
        let Some(name) = name else { return 0 };
        if let Some(&id) = self.leads.get(name) {
            return id;
        }
        if self.lead_names.len() >= LEADS_MOST {
            self.caps[2] += 1;
            return 0;
        }
        let id = self.lead_names.len() as u32;
        self.lead_names.push(name.into());
        self.leads.insert(name.into(), id);
        id
    }

    fn lead_name(&self, id: u32) -> &str {
        self.lead_names.get(id as usize).map_or("(none)", |n| n)
    }

    fn submitted(&mut self, s: Sent) {
        self.timed(&s.timed, s.hz);
        self.hz = s.hz[Engine::Direct as usize];
        let facts = s.ask.and_then(|a| a.beside.as_deref());
        let current = self.frames.back().map(|f| f.frame);
        match (facts.map_or(0, |f| f.frame), current) {
            (f, Some(c)) if f > c => self.new_frame(f),
            (f, None) if f != 0 => self.new_frame(f),
            (_, None) => return,
            _ => {}
        }
        self.record(&s, facts);
        self.lines();
    }

    /// Parts read back: their card times.
    fn timed(&mut self, timed: &[(Engine, u64, u64, u64)], hz: [f64; 2]) {
        for &(engine, at, from, to) in timed {
            let q = engine as u8;
            let Some(id) = self.by_part.remove(&(q, at)) else { continue };
            let per = hz[engine as usize];
            if per <= 0.0 || id < self.node_base {
                continue;
            }
            let ms = to.saturating_sub(from) as f64 * 1e3 / per;
            let Some(node) = self.nodes.get_mut((id - self.node_base) as usize) else { continue };
            node.dur = Some(ms);
            node.span = Some((from, to));
            let key = (q, node.lead, node.ord);
            if !self.est.contains_key(&key) && self.est.len() >= EST_MOST {
                self.est.clear();
                self.caps[1] += 1;
            }
            let e = self.est.entry(key).or_insert(ms);
            *e += (ms - *e) * 0.25;
        }
    }

    /// The phases learned: E's end, G's end, lists a frame.
    fn phases(&self) -> Option<(u16, u16, u16)> {
        let n = median(self.lists.iter().copied().collect());
        if let Some((e, g)) = split() {
            return Some((e, g, n.unwrap_or(0).max(g)));
        }
        if self.e_at.len() < LEARN_FIRST {
            return None;
        }
        let e = median(self.e_at.iter().copied().collect())?;
        let g = median(self.g_at.iter().copied().collect())?.max(e);
        Some((e, g, n.unwrap_or(0).max(g)))
    }

    /// The frame before closes (its draws by title list are learned), `frame`
    /// begins; pairs due are simulated.
    fn new_frame(&mut self, frame: u64) {
        if let Some(last) = self.frames.back() {
            let first = (last.first_node.max(self.node_base) - self.node_base) as usize;
            let mut draws: Vec<u32> = Vec::new();
            for n in self.nodes.iter().skip(first).filter(|n| n.ord != NONE) {
                let at = usize::from(n.ord);
                if draws.len() <= at {
                    draws.resize(at + 1, 0);
                }
                draws[at] += n.draws;
            }
            let ends = phase_ends(&draws, draws_least(), share());
            let lists = (!draws.is_empty()).then_some(draws.len().min(usize::from(NONE)) as u16);
            for (ring, v) in [(&mut self.e_at, ends.map(|e| e.0)), (&mut self.g_at, ends.map(|e| e.1)), (&mut self.lists, lists)] {
                if let Some(v) = v {
                    if ring.len() == LEARN {
                        ring.pop_front();
                    }
                    ring.push_back(v);
                }
            }
        }
        self.frames.push_back(FrameRec { frame, first_node: self.next_node(), first_sub: self.next_sub() });
        self.last_ord = 0;
        self.simulate(frame);
        self.prune();
    }

    /// The learned swap point: the best mean gain over the pairs lately,
    /// among points seen in half of them.
    fn learned(&self) -> Option<u16> {
        let mut by: HashMap<u16, (f64, u32)> = HashMap::new();
        for pair in &self.history {
            for &(ord, gain) in pair {
                let e = by.entry(ord).or_default();
                e.0 += gain;
                e.1 += 1;
            }
        }
        let least = (self.history.len() as u32).div_ceil(2);
        by.into_iter()
            .filter(|(_, (_, n))| *n >= least)
            .max_by(|a, b| (a.1.0 / f64::from(a.1.1)).total_cmp(&(b.1.0 / f64::from(b.1.1))).then(b.0.cmp(&a.0)))
            .map(|(ord, _)| ord)
    }

    fn simulate(&mut self, newest: u64) {
        let Some(phases) = self.phases() else { return };
        let mut i = 0;
        while i + 1 < self.frames.len() {
            let (fa, fb) = (self.frames[i].frame, self.frames[i + 1].frame);
            if fb + LAG > newest {
                break;
            }
            if fa > self.evaluated {
                self.evaluated = fa;
                match self.pair(i, phases) {
                    Some(p) => {
                        let learned = self.learned();
                        let trace = self.trace_at.elapsed() >= Duration::from_secs(30);
                        if trace {
                            self.trace_at = Instant::now();
                        }
                        let e = evaluate_traced(&p, learned, trace);
                        self.absorb(&p, &e);
                    }
                    None => self.acc.skipped += 1,
                }
            }
            i += 1;
        }
    }

    /// Frames `i` and `i + 1` as a pair to simulate.
    fn pair(&self, i: usize, (e, g, _): (u16, u16, u16)) -> Option<Pair> {
        let (fa, fb) = (self.frames.get(i)?, self.frames.get(i + 1)?);
        if fb.frame != fa.frame + 1 || fa.first_node < self.node_base || fa.first_sub < self.sub_base {
            return None;
        }
        let end_node = self.frames.get(i + 2).map_or(self.next_node(), |f| f.first_node);
        let end_sub = self.frames.get(i + 2).map_or(self.next_sub(), |f| f.first_sub);
        let phase = |ord: u16| {
            if ord < e {
                Phase::E
            } else if ord < g {
                Phase::G
            } else {
                Phase::L
            }
        };
        let spans: Vec<Option<(u64, u64)>> = (fa.first_node..end_node).map(|id| self.nodes[(id - self.node_base) as usize].span).collect();
        let mut nodes: Vec<PNode> = (fa.first_node..end_node)
            .map(|id| {
                let n = &self.nodes[(id - self.node_base) as usize];
                let est = self.est.get(&(n.q, n.lead, n.ord)).copied().unwrap_or(0.0);
                PNode {
                    q: n.q,
                    n1: id >= fb.first_node,
                    phase: phase(n.ord),
                    sub: (n.sub - fa.first_sub) as usize,
                    kind: n.kind,
                    dur: n.dur.unwrap_or(est),
                    est,
                    timed: n.dur.is_some(),
                    filled: false,
                    draws: n.draws,
                    // (Stamps of the direct queue only: one clock.)
                    span: n.span.filter(|_| n.q == D).map(|(a, b)| (a as f64, b as f64)),
                    title: n.title,
                    ord: n.ord,
                    lead: n.lead,
                    textures: n.textures.clone(),
                    twinned: n.twinned.clone(),
                    carried: n.carried.clone(),
                    deps: n
                        .deps
                        .iter()
                        .filter(|d| d.to >= fa.first_node && d.to < end_node)
                        .map(|d| ((d.to - fa.first_node) as usize, d.why, d.join))
                        .collect(),
                }
            })
            .collect();
        let at = (fb.first_node - fa.first_node) as usize;
        let (n, n1) = nodes.split_at_mut(at);
        fill_unaccounted(n, &spans[..at], self.hz);
        fill_unaccounted(n1, &spans[at..], self.hz);
        let subs = (fa.first_sub..end_sub)
            .map(|id| {
                let s = &self.subs[(id - self.sub_base) as usize];
                PSub {
                    first: (s.first - fa.first_node) as usize,
                    end: (s.end - fa.first_node) as usize,
                    n1: id >= fb.first_sub,
                    value: s.value,
                    kinds: s.kinds,
                    layer: s.layer,
                    ours: s.ours,
                    sync: s.sync,
                    uploads: s.uploads.clone(),
                    reads: s.reads.clone(),
                    writes: s.writes.clone(),
                    sends: s.sends,
                    submit: s.submit,
                    waits: s.waits.clone(),
                    ord: s.ord,
                    lead: s.lead,
                }
            })
            .collect();
        Some(Pair { nodes, subs, hz: self.hz })
    }

    /// What was found of a pair goes on the lines.
    fn absorb(&mut self, p: &Pair, e: &Eval) {
        let a = &mut self.acc;
        a.pairs += 1;
        a.today += e.today;
        for (pi, pol) in e.pol.iter().enumerate() {
            for ci in 0..2 {
                a.pred[pi][ci] += e.today - (e.mk_today - pol.col[ci].mk);
                a.beside[pi][ci] += pol.col[ci].beside;
                a.violations[pi] += pol.col[ci].violations;
            }
            for c in 0..CAUSES {
                a.waits[pi][c].0 += pol.waits[c].0;
                a.waits[pi][c].1 += pol.waits[c].1;
            }
            for b in 0..BOUNDS {
                a.bounds[pi][b] += u64::from(pol.bounds[b]);
            }
        }
        a.unknown_ms += e.unknown_ms;
        a.unknown_n += e.unknown_n;
        a.filled_n += e.filled_n;
        a.filled_ms += e.filled_ms;
        for k in 0..3 {
            a.draws[k] += e.draws[k];
            a.ms[k] += e.ms[k];
        }
        a.no_learned += u64::from(e.no_learned);
        if e.timeline {
            a.cpu_held += e.cpu_held;
            a.cpu_earlier += e.cpu_earlier;
            a.first_held.extend(e.first_held);
            a.lead.extend(e.lead);
            a.n1_eg += e.n1_eg;
        } else {
            a.no_timeline += 1;
        }
        if !e.trace.is_empty() {
            self.trace_lines(p, e);
        }
        self.long.pairs += 1;
        for x in p.nodes.iter().filter(|x| !x.n1 && !x.timed && (x.est <= 0.0 || x.filled)) {
            let u = &mut self.long.unknown[usize::from(x.q.min(1))][x.kind as usize];
            u.0 += 1.0;
            u.1 += f64::from(u8::from(x.filled));
        }
        for &(ord, lead, gs, gf) in &e.candidates {
            let c = self.long.candidates.entry(ord).or_insert((lead, 0.0, 0.0, 0));
            c.1 += gs;
            c.2 += gf;
            c.3 += 1;
        }
        for island in &e.islands {
            let c = self.long.islands.entry(island.ord).or_insert((island.lead, 0.0, 0.0, 0));
            c.1 += island.expected;
            c.2 += f64::from(island.ahead);
            c.3 += 1;
        }
        if self.history.len() == LEARN {
            self.history.pop_front();
        }
        self.history.push_back(e.candidates.iter().map(|c| (c.0, c.3)).collect());
        for &(pi, ci, x, y, what) in &e.found {
            if self.logged >= VIOLATIONS_LOGGED {
                break;
            }
            self.logged += 1;
            let (nx, ny) = (&p.nodes[x], &p.nodes[y]);
            let frame = |n: &PNode| if n.n1 { "N+1" } else { "N" };
            tracing::warn!(
                target: "darner_gpu::beside",
                "frame beside (check): violation ({what}) in {} ({}): list {} [{}] of frame {} and list {} [{}] of frame {} run at \
                 once or reversed (logged {} of {VIOLATIONS_LOGGED})",
                POLICY_NAMES[pi as usize],
                if ci == 0 { "strict" } else { "if buffers are free" },
                nx.ord,
                self.lead_name(nx.lead),
                frame(nx),
                ny.ord,
                self.lead_name(ny.lead),
                frame(ny),
                self.logged
            );
        }
    }

    /// A traced pair's lines ([`trace_rows`]).
    fn trace_lines(&self, p: &Pair, e: &Eval) {
        let (direct, compute, span) = e.real.unwrap_or_default();
        tracing::info!(
            target: "darner_gpu::beside",
            "frame beside (check) trace of a frame pair (swap per island, buffers free): frame N card {:.2} ms and both frames \
             {:.2} ms today, both {:.2} ms so; the real frame N on the card: direct queue busy {direct:.2} ms, compute queue busy \
             {compute:.2} ms, direct queue from its first stamp to its last {span:.2} ms; {} parts shown of {}{}",
            e.today,
            e.mk_today,
            e.traced_mk,
            e.trace.len(),
            p.nodes.len(),
            if e.timeline { "" } else { " (no timeline: submissions all at the start)" }
        );
        for r in &e.trace {
            tracing::info!(target: "darner_gpu::beside", "{}", self.trace_line(p, r));
        }
    }

    fn trace_line(&self, p: &Pair, r: &TraceRow) -> String {
        trace_text(p, r, |l| self.lead_name(l))
    }

    /// Lets go of frames past [`KEEP`], and of everything if too much.
    fn prune(&mut self) {
        while self.frames.len() > KEEP {
            self.frames.pop_front();
        }
        if self.nodes.len() > NODES_MOST {
            self.caps[0] += 1;
            let at = self.next_node();
            self.nodes.clear();
            self.node_base = at;
            let at = self.next_sub();
            self.subs.clear();
            self.sub_base = at;
            self.frames.retain(|f| f.first_node >= self.node_base);
            self.by_part.clear();
            for s in &mut self.sig {
                s.clear();
            }
            return;
        }
        let Some(first) = self.frames.front() else { return };
        let (node_at, sub_at) = (first.first_node, first.first_sub);
        while self.node_base < node_at && self.nodes.pop_front().is_some() {
            self.node_base += 1;
        }
        while self.sub_base < sub_at && self.subs.pop_front().is_some() {
            self.sub_base += 1;
        }
        let base = self.node_base;
        self.by_part.retain(|_, id| *id >= base);
        for s in &mut self.sig {
            s.retain(|_, to| to.iter().any(|&t| t >= base));
        }
    }

    /// What call `ci` of `s` is, before its waits.
    fn call_info(&mut self, s: &Sent, facts: Option<&Facts>, ci: usize) -> CallInfo {
        let (range, engine) = &s.calls[ci];
        let runs = s.ask.map_or(&[][..], |a| &a.runs[..]);
        let leads = s.ask.map_or(&[][..], |a| &a.leads[..]);
        let mark = s.marks.get(ci);
        let run_at = |raw: usize| runs.iter().position(|r| r.raw == raw && raw != 0);
        let fact = |r: usize| facts.and_then(|f| f.runs.get(r));
        let (mut titled, mut all_preludes, mut led) = (Vec::new(), true, None);
        for i in range.clone() {
            let raw = s.raws.get(i).copied().unwrap_or(0);
            match run_at(raw) {
                Some(r) => {
                    all_preludes = false;
                    if fact(r).is_some_and(|f| f.title) {
                        titled.push(r);
                    }
                }
                None => match s.raws.get(i + 1).and_then(|&n| run_at(n)) {
                    Some(r) if *engine == Engine::Direct => led = led.or(Some(r)),
                    _ => all_preludes = false,
                },
            }
        }
        let ours = s.ask.is_none_or(|a| a.title.is_none());
        let kind = if *engine == Engine::Compute {
            if mark.is_some_and(|m| m.stretch) {
                Kind::Stretch
            } else if !titled.is_empty() {
                Kind::TitleCompute
            } else {
                Kind::Layer
            }
        } else if !titled.is_empty() {
            Kind::Title
        } else if all_preludes && let Some(r) = led {
            let bits = leads.iter().find(|l| l.0 == runs[r].raw).map_or(0, |l| l.1);
            if super::states_alone(bits) && bits & PRE_LEGAL != 0 { Kind::Legal } else { Kind::Prelude }
        } else {
            Kind::Layer
        };
        let of: Vec<usize> = if titled.is_empty() { led.into_iter().collect() } else { titled.clone() };
        let mut info = CallInfo {
            kind: if ours { Kind::Layer } else { kind },
            ord: NONE,
            lead: 0,
            title: !titled.is_empty() && !ours,
            draws: titled.iter().filter_map(|&r| fact(r)).map(|f| f.draws).sum(),
            textures: mark.map_or_else(Vec::new, |m| m.textures.clone()),
            twinned: Vec::new(),
            carried: Vec::new(),
        };
        let mut lead: Option<Box<str>> = None;
        for &r in &of {
            if let Some(f) = fact(r) {
                if f.ord != NONE {
                    info.ord = info.ord.min(f.ord);
                }
                info.twinned.extend_from_slice(&f.twinned);
                info.carried.extend_from_slice(&f.carried);
                if lead.is_none() {
                    lead = f.lead.clone();
                }
            }
            if lead.is_none() {
                lead = runs[r].programs.first().cloned();
            }
        }
        for v in [&mut info.twinned, &mut info.carried] {
            v.sort_unstable();
            v.dedup();
        }
        info.lead = self.lead(lead.as_deref());
        info
    }

    /// Records submission `s` into the current frame.
    fn record(&mut self, s: &Sent, facts: Option<&Facts>) {
        let mut infos: Vec<CallInfo> = (0..s.calls.len()).map(|ci| self.call_info(s, facts, ci)).collect();
        // (A call with no title list takes the place of the title lists
        // next to it.)
        let mut next = NONE;
        for info in infos.iter_mut().rev() {
            if info.ord == NONE {
                info.ord = next;
            } else {
                next = info.ord;
            }
        }
        let mut before = self.last_ord;
        for info in &mut infos {
            if info.ord == NONE {
                info.ord = before;
            } else {
                before = info.ord;
            }
        }
        self.last_ord = before;
        let sub = self.next_sub();
        let first = self.next_node();
        let last_run = s.ops.iter().rposition(|o| matches!(o, Op::Run(..) | Op::RunSide(..)));
        let (mut k, mut call) = (0usize, 0usize);
        let targets = |last: Option<u64>, pending: &[Dep]| -> Vec<u64> { last.into_iter().chain(pending.iter().map(|d| d.to)).collect() };
        for (oi, op) in s.ops.iter().enumerate() {
            let wait = |me: &mut Shadowing, queue: usize, key: usize, signal: u64, why: Why| {
                let join = queue == usize::from(D) && why == Why::Stretch && last_run.is_some_and(|r| oi > r);
                if let Some(to) = me.sig[key].get(&signal) {
                    let deps: Vec<Dep> = to.iter().map(|&t| Dep { to: t, why: why as u8, join }).collect();
                    me.pending[queue].extend(deps);
                }
            };
            match op {
                Op::Run(..) | Op::RunSide(..) => {
                    // (The side queue's calls go as direct ones.)
                    let (q, slot) = match op {
                        Op::Run(_, e) => (*e as u8, *e as usize),
                        _ => (D, 2),
                    };
                    let timed = matches!(op, Op::Run(..));
                    let Some(info) = infos.get_mut(call) else { continue };
                    call += 1;
                    let id = self.next_node();
                    let deps = std::mem::take(&mut self.pending[slot]);
                    self.nodes.push_back(Node {
                        q,
                        sub,
                        kind: info.kind,
                        dur: None,
                        ord: info.ord,
                        lead: info.lead,
                        title: info.title,
                        span: None,
                        draws: info.draws,
                        textures: std::mem::take(&mut info.textures),
                        twinned: std::mem::take(&mut info.twinned),
                        carried: std::mem::take(&mut info.carried),
                        deps,
                    });
                    self.last[slot] = Some(id);
                    if timed {
                        if let Some(part) = s.parts.get(k) {
                            self.by_part.insert((q, part.at), id);
                        }
                        k += 1;
                    }
                }
                Op::SignalCompute(v) => {
                    let to = targets(self.last[1], &self.pending[1]);
                    self.sig[0].insert(*v, to);
                }
                Op::SignalHost(v) => {
                    let to = targets(self.last[0], &self.pending[0]);
                    self.sig[1].insert(*v, to);
                }
                Op::Mark(v) => {
                    let to = targets(self.last[0], &self.pending[0]);
                    self.sig[2].insert(*v, to);
                }
                Op::SignalSide(v) => {
                    let to = targets(self.last[2], &self.pending[2]);
                    self.sig[3].insert(*v, to);
                }
                Op::DirectWaits(v, why) => wait(self, 0, 0, *v, *why),
                Op::ComputeWaitsHost(v, why) => wait(self, 1, 1, *v, *why),
                Op::ComputeWaitsMark(v, why) => wait(self, 1, 2, *v, *why),
                Op::ComputeWaitsSide(v, why) => wait(self, 1, 3, *v, *why),
                Op::SideWaitsHost(v, why) => wait(self, 2, 1, *v, *why),
                Op::SideWaitsCompute(v, why) => wait(self, 2, 0, *v, *why),
                Op::SideWaitsMark(v, why) => wait(self, 2, 2, *v, *why),
            }
        }
        let end = self.next_node();
        let ask = s.ask;
        let touches = ask.and_then(|a| a.touches.as_deref());
        let (ord, lead) = (first..end)
            .map(|id| &self.nodes[(id - self.node_base) as usize])
            .find(|n| n.title)
            .map_or((self.last_ord, 0), |n| (n.ord, n.lead));
        self.subs.push_back(SubRec {
            value: s.value,
            first,
            end,
            kinds: ask.map_or(K_OURS, |a| a.kinds),
            layer: ask.is_none_or(|a| a.layer),
            ours: ask.is_some_and(|a| a.title.is_none()),
            sync: s.sync,
            uploads: ask.map_or_else(Vec::new, |a| a.uploads.clone()),
            reads: touches.map_or_else(Vec::new, |t| t.reads.clone()),
            writes: touches.map_or_else(Vec::new, |t| t.writes.clone()),
            sends: [SENDS[0].swap(0, Relaxed) as u32, SENDS[1].swap(0, Relaxed) as u32],
            submit: on_card(s.clock, s.qpc),
            waits: std::mem::take(&mut *CPU_WAITS.lock().unwrap_or_else(|e| e.into_inner()))
                .into_iter()
                .map(|(v, at)| (v, on_card(s.clock, at)))
                .collect(),
            ord,
            lead,
        });
    }

    /// The lines, when due.
    fn lines(&mut self) {
        if self.line_at.elapsed() >= Duration::from_secs(5) {
            self.line_at = Instant::now();
            let acc = std::mem::take(&mut self.acc);
            let phases = self.phases();
            if acc.pairs == 0 {
                tracing::info!(
                    target: "darner_gpu::beside",
                    "frame beside (check): no frame pair simulated yet ({} frames' phases learned, {} pairs not whole)",
                    self.e_at.len(),
                    acc.skipped,
                );
            } else {
                for pi in 0..POLICIES {
                    tracing::info!(target: "darner_gpu::beside", "{}", policy_line(pi, &acc, phases));
                }
                tracing::info!(target: "darner_gpu::beside", "{}", timeline_line(&acc));
            }
        }
        if self.long_at.elapsed() >= Duration::from_secs(30) {
            self.long_at = Instant::now();
            let long = std::mem::take(&mut self.long);
            let unknown = unknown_line(&long);
            let mut c: Vec<(u16, (u32, f64, f64, u64))> = long.candidates.into_iter().collect();
            c.sort_by(|a, b| (b.1.2 / b.1.3 as f64).total_cmp(&(a.1.2 / a.1.3 as f64)));
            let text: Vec<String> = c
                .iter()
                .take(8)
                .map(|(ord, (lead, gs, gf, n))| {
                    format!("list {ord} [{}] {:.2}/{:.2} ms ({n} pairs)", self.lead_name(*lead), z(gs / *n as f64), z(gf / *n as f64))
                })
                .collect();
            tracing::info!(
                target: "darner_gpu::beside",
                "frame beside (check) one swap candidates (swap point, lead program, mean predicted gain strict/free): {}; caps \
                 hit: calls {}, learned times {}, names {}",
                if text.is_empty() { "none".to_owned() } else { text.join(", ") },
                self.caps[0],
                self.caps[1],
                self.caps[2]
            );
            tracing::info!(target: "darner_gpu::beside", "{unknown}");
            let mut i: Vec<(u16, (u32, f64, f64, u64))> = long.islands.into_iter().collect();
            i.sort_by_key(|x| x.0);
            for (ord, (lead, expected, ahead, n)) in i.iter().take(24) {
                tracing::info!(
                    target: "darner_gpu::beside",
                    "frame beside (check) swap per island: island at list {ord} [{}]: compute before it {:.2} ms expected, {:.1} \
                     N+1 submissions placed ahead, {n} pairs",
                    self.lead_name(*lead),
                    expected / *n as f64,
                    ahead / *n as f64
                );
            }
        }
    }
}

/// One policy's line.
fn policy_line(pi: usize, a: &Acc, phases: Option<(u16, u16, u16)>) -> String {
    let n = a.pairs.max(1) as f64;
    let today = a.today / n;
    let (ps, pf) = (a.pred[pi][0] / n, a.pred[pi][1] / n);
    let (bs, bf) = (z(a.beside[pi][0] / n), z(a.beside[pi][1] / n));
    let mut waits: Vec<String> = (0..CAUSES)
        .filter(|&c| c != usize::from(C_KEPT) && c != usize::from(C_R1) && a.waits[pi][c].0 > 0.0)
        .map(|c| format!("{} {:.1} ({:.2} ms)", cause_name(c), a.waits[pi][c].0 / n, a.waits[pi][c].1 / n))
        .collect();
    if pi > 0 {
        let bounds: Vec<String> =
            (0..BOUNDS).filter(|&b| a.bounds[pi][b] > 0).map(|b| format!("{} {:.1}", BOUND_NAMES[b], a.bounds[pi][b] as f64 / n)).collect();
        if !bounds.is_empty() {
            waits.push(format!("tail release by bound: {}", bounds.join(", ")));
        }
    }
    if pi == 1 && a.no_learned > 0 {
        waits.push(format!("no learned swap point {:.2}", a.no_learned as f64 / n));
    }
    let (e, g, lists) = phases.unwrap_or((0, 0, 0));
    let pct = |v: &[f64; 3], k: usize| {
        let all: f64 = v.iter().sum();
        if all > 0.0 { 100.0 * v[k] / all } else { 0.0 }
    };
    format!(
        "frame beside (check) {}: frame N card {today:.2} ms today, {ps:.2} ms predicted strict / {pf:.2} ms if buffers are free; \
         lighting compute beside N+1: {bs:.2} ms strict / {bf:.2} ms free (x0.6: {:.2}/{:.2} ms; x1.0: {:.2}/{:.2} ms); waits left \
         by cause: {}; violations {}; phases E 0-{e} G {e}-{g} L {g}-{lists} title lists{}; draws E {:.0} % G {:.0} % L {:.0} %; \
         card ms E {:.2} G {:.2} L {:.2}; parts without a time {:.2} ms ({:.1} with no estimate, {:.1} of them given {:.2} ms of \
         the direct queue's unaccounted time); {} pairs",
        POLICY_NAMES[pi],
        today - 0.6 * bs,
        today - 0.6 * bf,
        today - bs,
        today - bf,
        if waits.is_empty() { "none".to_owned() } else { waits.join(", ") },
        a.violations[pi],
        if split().is_some() { " (DARNER_FRAME_BESIDE_SPLIT)" } else { "" },
        pct(&a.draws, 0),
        pct(&a.draws, 1),
        pct(&a.draws, 2),
        a.ms[0] / n,
        a.ms[1] / n,
        a.ms[2] / n,
        a.unknown_ms / n,
        a.unknown_n / n,
        a.filled_n / n,
        a.filled_ms / n,
        a.pairs
    )
}

/// The value at `at` (0..=1) of `v` sorted.
fn quantile(v: &[f64], at: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    Some(v[((v.len() - 1) as f64 * at).round() as usize])
}

/// The 5 s line of when things happen on the CPU against the card, at the
/// swap point (the learned one, else the best).
fn timeline_line(a: &Acc) -> String {
    let n = a.pairs.saturating_sub(a.no_timeline).max(1) as f64;
    let shown = |v: Option<f64>| v.map_or("-".to_owned(), |v| format!("{v:.2}"));
    let firsts: Vec<f64> = a.first_held.iter().map(|f| f.0).collect();
    let sent: Vec<f64> = a.first_held.iter().map(|f| f.1).collect();
    format!(
        "frame beside (check) timeline at the swap point: CPU waits a frame for a held value {:.2}, for an earlier value {:.2}; \
         the first wait for a held value {} ms of card time after the swap point (median), {} N+1 submissions sent by then \
         ({} pairs with one); N+1's early and geometry card work sent when the card reached the swap point: median {} ms, \
         10th percentile {} ms, of {:.2} ms; pairs without a timeline {}",
        a.cpu_held / n,
        a.cpu_earlier / n,
        shown(quantile(&firsts, 0.5)),
        shown(quantile(&sent, 0.5)),
        a.first_held.len(),
        shown(quantile(&a.lead, 0.5)),
        shown(quantile(&a.lead, 0.1)),
        a.n1_eg / n,
        a.no_timeline
    )
}

/// Shown as 0 when it rounds to it (not "-0.00").
fn z(x: f64) -> f64 {
    if x.abs() < 0.005 { 0.0 } else { x }
}

const KINDS: usize = 6;
const KIND_LABELS: [&str; KINDS] = ["title", "stretch", "title compute", "legal prelude", "prelude", "layer"];

/// The 30 s line of frame N's calls with no time and no estimate, by queue
/// and kind (a frame).
fn unknown_line(long: &Long) -> String {
    let n = long.pairs.max(1) as f64;
    let mut parts = Vec::new();
    for (q, queue) in ["direct", "compute"].iter().enumerate() {
        for k in 0..KINDS {
            let (count, filled) = long.unknown[q][k];
            if count > 0.0 {
                parts.push(format!("{queue} {} {:.1} ({:.1} filled)", KIND_LABELS[k], count / n, filled / n));
            }
        }
    }
    format!(
        "frame beside (check): parts a frame with no stamp and no learned time, by queue and kind (filled: title parts on the \
         direct queue between stamped ones, given an even share of the queue's time no stamp accounts for; the card meter's \
         per-list times are not read): {}",
        if parts.is_empty() { "none".to_owned() } else { parts.join(", ") }
    )
}

/// Title parts on the direct queue of one frame (`nodes`, with their stamps
/// `spans` in ticks at `hz`) with no time and no estimate, between stamped
/// ones: each takes an even share of the direct queue's span between its
/// first and last stamp that no stamp or estimate accounts for. An upper
/// bound: the queue's idle time is in it.
fn fill_unaccounted(nodes: &mut [PNode], spans: &[Option<(u64, u64)>], hz: f64) {
    if hz <= 0.0 {
        return;
    }
    let stamped: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i].q == D && spans.get(i).copied().flatten().is_some()).collect();
    let (Some(&first), Some(&last)) = (stamped.first(), stamped.last()) else { return };
    let from = stamped.iter().filter_map(|&i| spans[i].map(|s| s.0)).min().unwrap_or(0);
    let to = stamped.iter().filter_map(|&i| spans[i].map(|s| s.1)).max().unwrap_or(0);
    let span = to.saturating_sub(from) as f64 * 1e3 / hz;
    let busy: f64 = stamped.iter().map(|&i| nodes[i].dur).sum();
    let mut known = 0.0;
    let mut empty = Vec::new();
    for i in first + 1..last {
        let x = &nodes[i];
        if x.q != D || x.timed {
            continue;
        }
        if x.est > 0.0 {
            known += x.est;
        } else if x.title {
            empty.push(i);
        }
    }
    let left = span - busy - known;
    if empty.is_empty() || left <= 0.0 {
        return;
    }
    let each = left / empty.len() as f64;
    for i in empty {
        let x = &mut nodes[i];
        x.dur = each;
        x.est = each;
        x.filled = true;
    }
}

// ------------------------------------------------------------- the pair

/// A call of a pair of frames.
#[derive(Clone, Debug, Default)]
struct PNode {
    q: u8,
    /// Of frame N+1 (else N).
    n1: bool,
    phase: Phase,
    sub: usize,
    kind: Kind,
    /// Its time (ms): measured, else learned, else 0.
    dur: f64,
    est: f64,
    timed: bool,
    /// Given a share of the direct queue's unaccounted time.
    filled: bool,
    /// The title's draws recorded into it.
    draws: u32,
    /// A direct part's stamps (ticks of the direct queue).
    span: Option<(f64, f64)>,
    title: bool,
    ord: u16,
    lead: u32,
    textures: Vec<usize>,
    twinned: Vec<usize>,
    carried: Vec<usize>,
    /// The real plan's waits: call, [`Why`], an end join.
    deps: Vec<(usize, u8, bool)>,
}

/// A submission of a pair: its calls `first..end`.
#[derive(Clone, Debug, Default)]
struct PSub {
    first: usize,
    end: usize,
    n1: bool,
    value: u64,
    kinds: u8,
    layer: bool,
    ours: bool,
    sync: bool,
    uploads: Vec<usize>,
    reads: Vec<(usize, usize)>,
    writes: Vec<(usize, usize)>,
    /// Sends of the layer's own before it: other, card syncs.
    sends: [u32; 2],
    /// When it was sent, and the CPU waits since the submission before
    /// (value, when it began), in direct queue ticks.
    submit: Option<f64>,
    waits: Vec<(u64, Option<f64>)>,
    ord: u16,
    lead: u32,
}

/// Frames N and N+1, in submission order, and the direct queue's ticks a
/// second.
#[derive(Default)]
struct Pair {
    nodes: Vec<PNode>,
    subs: Vec<PSub>,
    hz: f64,
}

impl Pair {
    fn first_n1(&self) -> usize {
        self.subs.iter().position(|s| s.n1).unwrap_or(self.subs.len())
    }

    fn n1_node(&self) -> usize {
        self.nodes.iter().position(|n| n.n1).unwrap_or(self.nodes.len())
    }
}

/// The pair as the rules see it: queue, time, calls gone into another
/// (R7), and the waits strict and with buffers free, each with its cause.
struct Shadow {
    q: Vec<u8>,
    dur: Vec<f64>,
    gone: Vec<bool>,
    strict: Vec<Vec<(usize, u8)>>,
    free: Vec<Vec<(usize, u8)>>,
    /// When each call's submission was sent, on the schedule's timeline (ms;
    /// empty: not known, all at once; [`availability`]).
    avail: Vec<f64>,
}

/// The rules (R1, R2, R3-R6 for N+1's E/G calls, R7).
fn shadow(p: &Pair) -> Shadow {
    let n = p.nodes.len();
    let mut q: Vec<u8> = p.nodes.iter().map(|x| x.q).collect();
    let mut dur: Vec<f64> = p.nodes.iter().map(|x| x.dur).collect();
    let mut gone = vec![false; n];
    let mut to: Vec<usize> = (0..n).collect();
    for i in 0..n {
        let x = &p.nodes[i];
        // R2: no stretch in N+1's E.
        if x.n1 && x.phase == Phase::E && x.kind == Kind::Stretch {
            q[i] = D;
        }
        // R7: a legal prelude of N's lighting goes into its stretch.
        if !x.n1
            && x.phase == Phase::L
            && x.kind == Kind::Legal
            && p.nodes.get(i + 1).is_some_and(|y| y.sub == x.sub && y.kind == Kind::Stretch)
        {
            gone[i] = true;
            to[i] = i + 1;
            dur[i + 1] += dur[i];
            dur[i] = 0.0;
        }
    }
    let resolve = |mut t: usize| {
        while to[t] != t {
            t = to[t];
        }
        t
    };
    let n1_at = p.n1_node();
    // The latest compute call of N before each call (R1).
    let mut latest_c: Vec<Option<usize>> = vec![None; n];
    let mut seen = None;
    for i in 0..n {
        latest_c[i] = seen;
        if i < n1_at && !gone[i] && q[i] == C {
            seen = Some(i);
        }
    }
    let mut strict: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    for i in 0..n {
        let x = &p.nodes[i];
        let at = resolve(i);
        let eg1 = x.n1 && x.phase != Phase::L;
        for &(t, why, join) in &x.deps {
            let t = resolve(t);
            if t == at {
                continue;
            }
            let y = &p.nodes[t];
            if eg1 && !y.n1 {
                // (Re-made below; a title wait stays, R6.)
                if why == Why::Value as u8 {
                    strict[at].push((t, C_TITLE_WAIT));
                }
                continue;
            }
            if join && !x.n1 && !y.n1 && y.phase == Phase::L {
                // R1: no end join; N's next direct call waits for the latest
                // open stretch.
                if let Some(c) = latest_c[p.subs[x.sub].first] {
                    strict[at].push((c, C_R1));
                }
                continue;
            }
            strict[at].push((t, C_KEPT));
        }
    }
    let last_n_compute = (0..n1_at).rev().find(|&j| !gone[j] && q[j] == C);
    let mut carried_seen: Vec<usize> = Vec::new();
    for i in n1_at..n {
        let x = &p.nodes[i];
        if gone[i] || x.phase == Phase::L {
            continue;
        }
        let xs = &p.subs[x.sub];
        let first_of_sub = (xs.first..xs.end).find(|&j| !gone[j]) == Some(i);
        // The latest call per queue and cause.
        let mut need: [[Option<usize>; CAUSES]; 2] = [[None; CAUSES]; 2];
        let mut want = |j: usize, c: u8| {
            let e = &mut need[usize::from(q[j])][usize::from(c)];
            *e = (*e).max(Some(j));
        };
        let named: Vec<usize> = x.textures.iter().copied().filter(|k| x.twinned.binary_search(k).is_err()).collect();
        let carry: Vec<usize> = x.carried.iter().copied().filter(|k| !carried_seen.contains(k)).collect();
        carried_seen.extend_from_slice(&carry);
        for j in 0..n1_at {
            if gone[j] {
                continue;
            }
            let y = &p.nodes[j];
            let ys = &p.subs[y.sub];
            if super::meets_sorted(&named, &y.textures) {
                want(j, C_TEXTURE);
            }
            if super::meets_sorted(&carry, &y.textures) {
                want(j, C_CARRY);
            }
            if first_of_sub && super::meets_sorted(&xs.uploads, &y.textures) {
                want(j, C_UPLOAD);
            }
            if x.title && y.title {
                want(j, C_UNKNOWN);
            }
            if xs.kinds & K_STEPS != 0 && super::meets(&xs.reads, &ys.writes).is_some() {
                want(j, C_LAYER + 2);
            }
            if xs.kinds & K_CARD != 0 && !ys.writes.is_empty() {
                want(j, C_LAYER);
            }
            if first_of_sub && xs.sends[1] > 0 && !ys.writes.is_empty() {
                want(j, C_LAYER + 6);
            }
        }
        if first_of_sub && let Some(c) = last_n_compute {
            for bit in 0..8u8 {
                if UNRANGED & (1 << bit) != 0 && xs.kinds & (1 << bit) != 0 {
                    want(c, C_LAYER + bit);
                }
            }
            if (xs.layer && xs.kinds == 0) || xs.sends[0] > 0 {
                want(c, C_LAYER + 5);
            }
            if xs.ours || xs.sync {
                want(c, C_LAYER + 7);
            }
        }
        for row in need {
            for (c, j) in row.into_iter().enumerate() {
                if let Some(j) = j {
                    strict[i].push((j, c as u8));
                }
            }
        }
    }
    let free = strict.iter().map(|d| d.iter().copied().filter(|&(_, c)| c != C_UNKNOWN).collect()).collect();
    Shadow { q, dur, gone, strict, free, avail: Vec::new() }
}

/// When each call starts and ends on two FIFO queues in `orders`, each
/// after every call it waits for; calls in no order are taken as done.
struct Sched {
    start: Vec<f64>,
    end: Vec<f64>,
    done: Vec<bool>,
    /// A call waits for one that cannot come before it.
    deadlock: bool,
    makespan: f64,
}

fn schedule(dur: &[f64], deps: &[Vec<(usize, u8)>], orders: &[Vec<usize>; 2]) -> Sched {
    schedule_from(dur, &[], deps, orders)
}

/// [`schedule`] where call `i` starts no sooner than `avail[i]` (ms: when
/// its submission was sent, on the card's timeline; empty: all at once).
fn schedule_from(dur: &[f64], avail: &[f64], deps: &[Vec<(usize, u8)>], orders: &[Vec<usize>; 2]) -> Sched {
    let n = dur.len();
    let mut placed = vec![false; n];
    for o in orders {
        for &i in o {
            placed[i] = true;
        }
    }
    let mut s = Sched { start: vec![0.0; n], end: vec![0.0; n], done: vec![false; n], deadlock: false, makespan: 0.0 };
    let (mut at, mut free) = ([0usize; 2], [0.0f64; 2]);
    loop {
        let mut moved = false;
        for k in 0..2 {
            while let Some(&i) = orders[k].get(at[k]) {
                let mut ready = free[k].max(avail.get(i).copied().unwrap_or(0.0));
                let mut blocked = false;
                for &(t, _) in &deps[i] {
                    if t == i || !placed[t] {
                        continue;
                    }
                    if !s.done[t] {
                        blocked = true;
                        break;
                    }
                    ready = ready.max(s.end[t]);
                }
                if blocked {
                    break;
                }
                s.start[i] = ready;
                s.end[i] = ready + dur[i];
                s.done[i] = true;
                free[k] = s.end[i];
                s.makespan = s.makespan.max(s.end[i]);
                at[k] += 1;
                moved = true;
            }
        }
        if at[0] == orders[0].len() && at[1] == orders[1].len() {
            break;
        }
        if !moved {
            s.deadlock = true;
            break;
        }
    }
    s
}

/// What N+1's E/G calls waited for frame N for, by cause (count, ms): from
/// when its own frame let it start (its waits for N+1 calls, its queue's
/// call before if that is N+1's) to its start, put on a wait for an N call
/// that ends then, else on its queue's call before if that is N's (FIFO).
fn waits(p: &Pair, deps: &[Vec<(usize, u8)>], avail: &[f64], orders: &[Vec<usize>; 2], s: &Sched, acc: &mut [(f64, f64); CAUSES]) {
    for (k, order) in orders.iter().enumerate() {
        let mut prev: Option<usize> = None;
        for &i in order {
            if !s.done[i] {
                continue;
            }
            let x = &p.nodes[i];
            let start = s.start[i];
            if x.n1 && x.phase != Phase::L {
                // (From when its own frame, and its submission, let it go:
                // without the submission's time every wait counted from the
                // pair's start, run `bes-2`'s 25.72 ms of island order.)
                let mut own = prev.filter(|&j| p.nodes[j].n1).map_or(0.0, |j| s.end[j]).max(avail.get(i).copied().unwrap_or(0.0));
                for &(t, _) in &deps[i] {
                    if t != i && s.done[t] && p.nodes[t].n1 {
                        own = own.max(s.end[t]);
                    }
                }
                let waited = start - own;
                let dep = deps[i]
                    .iter()
                    .filter(|&&(t, c)| t != i && s.done[t] && !p.nodes[t].n1 && s.end[t] >= start - EPS && c != C_KEPT && c != C_R1)
                    .map(|&(_, c)| c)
                    .next();
                let fifo = prev.filter(|&j| !p.nodes[j].n1 && s.end[j] >= start - EPS).map(|j| {
                    if k == usize::from(C) {
                        if x.kind == Kind::Stretch { C_EARLY } else { C_TITLE_COMPUTE }
                    } else if p.nodes[j].kind == Kind::Prelude {
                        C_PRELUDE
                    } else {
                        C_ISLAND
                    }
                });
                if waited > EPS
                    && let Some(c) = dep.or(fifo)
                {
                    acc[usize::from(c)].0 += 1.0;
                    acc[usize::from(c)].1 += waited;
                }
            }
            prev = Some(i);
        }
    }
}

/// The time N's lighting compute runs while N+1's E/G direct work runs.
fn beside_ms(p: &Pair, sh: &Shadow, s: &Sched) -> f64 {
    let (mut light, mut next) = (Vec::new(), Vec::new());
    for (i, x) in p.nodes.iter().enumerate() {
        if sh.gone[i] || !s.done[i] {
            continue;
        }
        if !x.n1 && x.phase == Phase::L && sh.q[i] == C {
            light.push((s.start[i], s.end[i]));
        }
        if x.n1 && x.phase != Phase::L && sh.q[i] == D {
            next.push((s.start[i], s.end[i]));
        }
    }
    super::common(&super::joined(light), &super::joined(next))
}

/// Whether two calls name one host copy: N+1's E/G calls name their own
/// copy of a twinned texture.
fn textures_meet(a: &PNode, b: &PNode) -> bool {
    if a.n1 != b.n1 {
        let (old, new) = if a.n1 { (b, a) } else { (a, b) };
        if new.phase != Phase::L {
            return old.textures.iter().any(|k| new.textures.binary_search(k).is_ok() && new.twinned.binary_search(k).is_err());
        }
    }
    super::meets_sorted(&a.textures, &b.textures)
}

fn memory(a: &PSub, b: &PSub) -> bool {
    super::meets(&a.writes, &b.writes).or_else(|| super::meets(&a.writes, &b.reads)).or_else(|| super::meets(&b.writes, &a.reads)).is_some()
}

/// Pairs of calls `s` runs at once or reversed that `today` does not, with
/// a host copy both name or (`strict`) title memory one writes.
fn violations(p: &Pair, sh: &Shadow, today: &Sched, s: &Sched, strict: bool, found: &mut Vec<(usize, usize, &'static str)>) -> u64 {
    let mut count = 0;
    for b in 0..p.nodes.len() {
        if sh.gone[b] || !s.done[b] {
            continue;
        }
        for a in 0..b {
            if sh.gone[a] || !s.done[a] || s.start[b] >= s.end[a] - EPS {
                continue;
            }
            if today.done[a] && today.done[b] && today.start[b] < today.end[a] - EPS {
                continue;
            }
            let (x, y) = (&p.nodes[a], &p.nodes[b]);
            let what = if textures_meet(x, y) {
                Some("a host copy both name")
            } else if strict && x.title && y.title && x.sub != y.sub && memory(&p.subs[x.sub], &p.subs[y.sub]) {
                Some("title memory one writes")
            } else {
                None
            };
            if let Some(what) = what {
                count += 1;
                if found.len() < VIOLATIONS_LOGGED as usize {
                    found.push((a, b, what));
                }
            }
        }
    }
    count
}

/// (a): every queue in submission order.
fn order_a(p: &Pair, sh: &Shadow) -> [Vec<usize>; 2] {
    let mut o = [Vec::new(), Vec::new()];
    for i in 0..p.nodes.len() {
        if !sh.gone[i] {
            o[usize::from(sh.q[i])].push(i);
        }
    }
    o
}

/// What keeps N+1's submission `k` from going ahead of N's held tail.
/// A CPU wait before it releases the tail only if it waits for a held value
/// (`held`, the first, and on): one for an earlier value (frame pacing on an
/// older frame) is met without the tail. (Run `bes-2` counted every wait,
/// 0.9 a frame, most at N+1's first submission: no slice at all.)
fn bound(p: &Pair, k: usize, held: u64) -> Option<usize> {
    let xs = &p.subs[k];
    if xs.ours || xs.sync {
        Some(B_OURS)
    } else if xs.sends[0] > 0 || xs.kinds & UNRANGED != 0 || (xs.layer && xs.kinds == 0) {
        Some(B_LAYER)
    } else if xs.waits.iter().any(|w| w.0 >= held) {
        Some(B_CPU)
    } else if p.nodes[xs.first..xs.end].iter().any(|x| x.phase == Phase::L) {
        Some(B_LIGHTING)
    } else {
        None
    }
}

/// Pushes the calls of `range` that `keep` takes onto their queues.
fn push(o: &mut [Vec<usize>; 2], sh: &Shadow, range: Range<usize>, keep: impl Fn(usize) -> bool) {
    for i in range {
        if !sh.gone[i] && keep(i) {
            o[usize::from(sh.q[i])].push(i);
        }
    }
}

/// (b): N's submissions from `from` on held; N+1's go ahead until a bound.
fn order_b(p: &Pair, sh: &Shadow, deps: &[Vec<(usize, u8)>], from: usize) -> ([Vec<usize>; 2], [u32; BOUNDS]) {
    let fs = p.first_n1();
    let held = |i: usize| !p.nodes[i].n1 && p.nodes[i].sub >= from;
    let mut bounds = [0; BOUNDS];
    let mut end = fs;
    while end < p.subs.len() {
        if let Some(b) = bound(p, end, p.subs[from].value) {
            bounds[b] += 1;
            break;
        }
        let xs = &p.subs[end];
        if (xs.first..xs.end).any(|i| !sh.gone[i] && deps[i].iter().any(|&(t, _)| held(t))) {
            bounds[B_NAMED] += 1;
            break;
        }
        end += 1;
    }
    let n_end = p.n1_node();
    let slice_end = p.subs.get(end).map_or(p.nodes.len(), |s| s.first);
    let mut o = [Vec::new(), Vec::new()];
    push(&mut o, sh, 0..n_end, |i| !held(i));
    push(&mut o, sh, n_end..slice_end, |_| true);
    push(&mut o, sh, 0..n_end, held);
    push(&mut o, sh, slice_end..p.nodes.len(), |_| true);
    (o, bounds)
}

/// The swap points (b) tries: N's submissions with a direct lighting call.
fn candidates(p: &Pair, sh: &Shadow) -> Vec<usize> {
    let fs = p.first_n1();
    (0..fs)
        .filter(|&k| {
            let s = &p.subs[k];
            (s.first..s.end).any(|i| !sh.gone[i] && sh.q[i] == D && p.nodes[i].phase == Phase::L)
        })
        .take(CANDIDATES_MOST)
        .collect()
}

/// An N submission held and released by (c).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Island {
    ord: u16,
    lead: u32,
    /// The compute before it, as expected from earlier frames (ms).
    expected: f64,
    /// N+1 submissions placed ahead of it.
    ahead: u32,
}

/// (c): N's direct submissions after its first lighting compute held, and
/// each released behind as many N+1 E/G submissions as the compute before
/// it is expected to take.
fn order_c(p: &Pair, sh: &Shadow, deps: &[Vec<(usize, u8)>]) -> ([Vec<usize>; 2], [u32; BOUNDS], Vec<Island>) {
    let fs = p.first_n1();
    let n_end = p.n1_node();
    let mut bounds = [0; BOUNDS];
    let mut islands = Vec::new();
    let first_direct = |k: usize| (p.subs[k].first..p.subs[k].end).find(|&i| !sh.gone[i] && sh.q[i] == D);
    let first_lc = (0..n_end).find(|&i| !sh.gone[i] && sh.q[i] == C && p.nodes[i].phase == Phase::L);
    let held: Vec<(usize, usize)> = match first_lc {
        Some(c) => (0..fs).filter_map(|k| first_direct(k).filter(|&d| d > c).map(|d| (k, d))).collect(),
        None => Vec::new(),
    };
    let held_value = held.first().map_or(u64::MAX, |h| p.subs[h.0].value);
    let mut o: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    // The direct calls of N not held, every compute call in its order.
    push(&mut o, sh, 0..n_end, |i| sh.q[i] == D && !held.iter().any(|h| h.0 == p.nodes[i].sub));
    for i in 0..p.nodes.len() {
        if !sh.gone[i] && sh.q[i] == C {
            o[usize::from(C)].push(i);
        }
    }
    let direct_of = |o: &mut [Vec<usize>; 2], k: usize| {
        for i in p.subs[k].first..p.subs[k].end {
            if !sh.gone[i] && sh.q[i] == D {
                o[usize::from(D)].push(i);
            }
        }
    };
    let est_direct = |k: usize| (p.subs[k].first..p.subs[k].end).filter(|&i| !sh.gone[i] && sh.q[i] == D).map(|i| p.nodes[i].est).sum::<f64>();
    // The compute between the direct call before an island and the island.
    let expect = |j: usize| -> f64 {
        let before = if j == 0 {
            (0..held[0].1).rev().find(|&i| !sh.gone[i] && sh.q[i] == D && !p.nodes[i].n1)
        } else {
            (p.subs[held[j - 1].0].first..p.subs[held[j - 1].0].end).rev().find(|&i| !sh.gone[i] && sh.q[i] == D)
        };
        (before.map_or(0, |b| b + 1)..held[j].1).filter(|&i| !sh.gone[i] && sh.q[i] == C).map(|i| p.nodes[i].est).sum()
    };
    let last_nc = (0..n_end).rev().find(|&i| !sh.gone[i] && sh.q[i] == C);
    // The last held submission (from `hq` on) a wait for `t` needs placed.
    let required = |t: usize, hq: usize| -> Option<usize> {
        let y = &p.nodes[t];
        if y.n1 {
            return None;
        }
        if sh.q[t] == D {
            (hq..held.len()).find(|&j| held[j].0 == y.sub)
        } else {
            (hq..held.len()).rev().find(|&j| held[j].1 < t)
        }
    };
    let (mut hq, mut xs, mut closed, mut cum, mut ahead) = (0usize, fs, false, 0.0f64, 0u32);
    let island = |j: usize, ahead: u32, islands: &mut Vec<Island>| {
        let s = &p.subs[held[j].0];
        islands.push(Island { ord: s.ord, lead: s.lead, expected: expect(j), ahead });
    };
    while hq < held.len() {
        if closed || xs >= p.subs.len() || cum >= expect(hq) - EPS {
            direct_of(&mut o, held[hq].0);
            island(hq, ahead, &mut islands);
            hq += 1;
            cum = 0.0;
            ahead = 0;
            continue;
        }
        if let Some(b) = bound(p, xs, held_value) {
            bounds[b] += 1;
            closed = true;
            continue;
        }
        let mut need: Option<usize> = None;
        for i in p.subs[xs].first..p.subs[xs].end {
            if sh.gone[i] {
                continue;
            }
            for &(t, _) in &deps[i] {
                need = need.max(required(t, hq));
            }
            // (Its compute calls stand behind all of N's on the queue.)
            if sh.q[i] == C
                && let Some(c) = last_nc
            {
                need = need.max(required(c, hq));
            }
        }
        if let Some(j) = need {
            bounds[B_NAMED] += 1;
            for jj in hq..=j {
                direct_of(&mut o, held[jj].0);
                island(jj, if jj == hq { ahead } else { 0 }, &mut islands);
            }
            hq = j + 1;
            cum = 0.0;
            ahead = 0;
        }
        direct_of(&mut o, xs);
        cum += est_direct(xs);
        ahead += 1;
        xs += 1;
    }
    for k in xs.max(fs)..p.subs.len() {
        direct_of(&mut o, k);
    }
    (o, bounds, islands)
}

/// One column of a policy.
#[derive(Clone, Copy, Debug, Default)]
struct Column {
    mk: f64,
    beside: f64,
    violations: u64,
}

#[derive(Clone, Debug, Default)]
struct PolicyEval {
    /// Strict, and if buffers are free.
    col: [Column; 2],
    /// Strict.
    waits: [(f64, f64); CAUSES],
    bounds: [u32; BOUNDS],
}

#[derive(Debug, Default)]
struct Eval {
    /// Frame N's card time today: N's last call's end, N from 0.
    today: f64,
    /// Both frames today.
    mk_today: f64,
    pol: [PolicyEval; POLICIES],
    /// Swap points tried: position, lead, gain strict, gain free.
    candidates: Vec<(u16, u32, f64, f64)>,
    no_learned: bool,
    islands: Vec<Island>,
    /// Violations to log: policy, column, the two calls, what.
    found: Vec<(u8, u8, usize, usize, &'static str)>,
    /// Frame N's calls without a time: their learned (or filled) ms, those
    /// with no estimate, and of them those filled ([`fill_unaccounted`]).
    unknown_ms: f64,
    unknown_n: f64,
    filled_n: f64,
    filled_ms: f64,
    /// Frame N's draws and card ms by phase.
    draws: [f64; 3],
    ms: [f64; 3],
    /// The timeline (submissions placed by when they were sent) was known.
    timeline: bool,
    /// At the swap point (the learned one, else the best): N+1's E/G card
    /// work sent by the time the card reached it in the real run (ms), and
    /// all of N+1's E/G card work.
    lead: Option<f64>,
    n1_eg: f64,
    /// CPU waits from the swap point on, for a held value and for an
    /// earlier one; the first for a held value: ms of card time after the
    /// swap point, N+1 submissions sent by then.
    cpu_held: f64,
    cpu_earlier: f64,
    first_held: Option<(f64, f64)>,
    /// With a trace asked: (c)'s schedule with buffers free, and the real
    /// frame N's totals (direct busy, compute busy, direct span, ms).
    trace: Vec<TraceRow>,
    real: Option<(f64, f64, f64)>,
    traced_mk: f64,
}

/// A part of a traced schedule.
#[derive(Clone, Copy, Debug)]
struct TraceRow {
    i: usize,
    q: u8,
    start: f64,
    end: f64,
    /// From its submission's time to its start (ms), and what it started
    /// behind.
    waited: f64,
    behind: Behind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Behind {
    /// A wait for a call, by cause.
    Dep(usize, u8),
    /// The call before it on its queue.
    Queue(usize),
    /// Its submission was sent then.
    Sent,
    Nothing,
}

/// Parts traced at most, and the longest of them always shown.
const TRACE_MOST: usize = 100;
const TRACE_LONGEST: usize = 60;
/// A wait shown in the trace, at least (ms).
const TRACE_WAIT: f64 = 0.2;

/// The rows of a traced schedule: the [`TRACE_LONGEST`] longest parts, and
/// then those that waited longest past [`TRACE_WAIT`], [`TRACE_MOST`] at
/// most, in start order.
fn trace_rows(sh: &Shadow, deps: &[Vec<(usize, u8)>], orders: &[Vec<usize>; 2], s: &Sched) -> Vec<TraceRow> {
    let mut rows = Vec::new();
    for (k, order) in orders.iter().enumerate() {
        let mut prev: Option<usize> = None;
        for &i in order {
            if !s.done[i] {
                continue;
            }
            let start = s.start[i];
            let sent = sh.avail.get(i).copied().unwrap_or(0.0);
            let dep = deps[i]
                .iter()
                .filter(|&&(t, _)| t != i && s.done[t] && s.end[t] >= start - EPS)
                .max_by(|a, b| a.1.cmp(&b.1).reverse())
                .map(|&(t, c)| Behind::Dep(t, c));
            let behind = dep
                .or_else(|| prev.filter(|&j| s.end[j] >= start - EPS && start > EPS).map(Behind::Queue))
                .unwrap_or(if sent > EPS && sent >= start - EPS { Behind::Sent } else { Behind::Nothing });
            rows.push(TraceRow { i, q: k as u8, start, end: s.end[i], waited: (start - sent).max(0.0), behind });
            prev = Some(i);
        }
    }
    let mut by_length: Vec<usize> = (0..rows.len()).collect();
    by_length.sort_by(|&a, &b| (rows[b].end - rows[b].start).total_cmp(&(rows[a].end - rows[a].start)));
    let mut keep: Vec<usize> = by_length.into_iter().take(TRACE_LONGEST).collect();
    let mut by_wait: Vec<usize> = (0..rows.len()).filter(|&r| rows[r].waited > TRACE_WAIT && !keep.contains(&r)).collect();
    by_wait.sort_by(|&a, &b| rows[b].waited.total_cmp(&rows[a].waited));
    keep.extend(by_wait.into_iter().take(TRACE_MOST.saturating_sub(keep.len())));
    let mut out: Vec<TraceRow> = keep.into_iter().map(|r| rows[r]).collect();
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    out
}

/// A trace line of `r`, with program names from `name`.
fn trace_text<'a>(p: &Pair, r: &TraceRow, name: impl Fn(u32) -> &'a str) -> String {
    let at = |i: usize| {
        let x = &p.nodes[i];
        let phase = match x.phase {
            Phase::E => "E",
            Phase::G => "G",
            Phase::L => "L",
        };
        (format!("{phase}{}", if x.ord == NONE { "-".to_owned() } else { x.ord.to_string() }), if x.n1 { "N+1" } else { "N" })
    };
    let x = &p.nodes[r.i];
    let kind = match x.kind {
        Kind::Stretch => "stretch",
        Kind::TitleCompute => "compute",
        Kind::Title if !x.n1 && x.phase == Phase::L => "island",
        Kind::Title => "direct",
        Kind::Legal | Kind::Prelude => "prelude",
        Kind::Layer => "layer",
    };
    let what = match r.behind {
        Behind::Dep(t, c) => {
            let (place, frame) = at(t);
            format!("{} ({place} of {frame})", cause_name(usize::from(c)))
        }
        Behind::Queue(j) => {
            let (place, frame) = at(j);
            format!("the queue ({place} of {frame})")
        }
        Behind::Sent => "its submission".to_owned(),
        Behind::Nothing => "nothing".to_owned(),
    };
    let (place, frame) = at(r.i);
    format!(
        "frame beside (check) trace: {} {:.2}-{:.2} {place} of {frame} {kind} [{}] waited {:.2} ms for {what}",
        if r.q == D { "direct" } else { "compute" },
        r.start,
        r.end,
        name(x.lead),
        r.waited
    )
}

/// When each call's submission was sent, on the schedule's timeline (ms):
/// the direct queue's ticks of its sending, placed by frame N's first
/// stamped direct part, whose start `today` (with none of this) says.
/// Empty without a clock or a stamp.
fn availability(p: &Pair, today: &Sched) -> Vec<f64> {
    if p.hz <= 0.0 || p.subs.iter().all(|s| s.submit.is_none()) {
        return Vec::new();
    }
    let n1 = p.n1_node();
    let Some(a) = (0..n1).find(|&i| p.nodes[i].span.is_some()) else { return Vec::new() };
    let tick = p.nodes[a].span.map_or(0.0, |s| s.0);
    let (per, at) = (1e3 / p.hz, today.start[a]);
    // `DARNER_FRAME_BESIDE_LEAD=free`: frame N+1's submissions count as sent
    // before frame N reaches the card (the CPU far enough ahead: what a
    // card-bound run gives). With the second queue as built today the run
    // itself is CPU-bound (run `bes-3`: N+1 sent 11 ms after N had run), so
    // the times as sent say nothing of the plan.
    let free = lead_free();
    p.nodes
        .iter()
        .map(|x| if free && x.n1 { 0.0 } else { p.subs[x.sub].submit.map_or(0.0, |t| ((t - tick) * per + at).max(0.0)) })
        .collect()
}

/// `DARNER_FRAME_BESIDE_LEAD=free` ([`availability`]).
fn lead_free() -> bool {
    static FREE: OnceLock<bool> = OnceLock::new();
    *FREE.get_or_init(|| {
        let free = std::env::var("DARNER_FRAME_BESIDE_LEAD").is_ok_and(|v| v.trim() == "free");
        if free {
            tracing::info!("frame beside (check): DARNER_FRAME_BESIDE_LEAD=free: frame N+1's submissions count as sent before frame N runs");
        }
        free
    })
}

/// The real run's tick at which the card reached N's submission `k`: its
/// first stamped direct part's start.
fn reached(p: &Pair, k: usize) -> Option<f64> {
    (p.subs[k].first..p.n1_node()).find_map(|i| p.nodes[i].span.map(|s| s.0))
}

/// The timeline at swap point `k` ([`Eval::lead`] and the CPU waits).
fn timeline(p: &Pair, k: usize, e: &mut Eval) {
    let per = if p.hz > 0.0 { 1e3 / p.hz } else { 0.0 };
    let eg = |x: &PNode| x.n1 && x.phase != Phase::L;
    e.n1_eg = p.nodes.iter().filter(|x| eg(x)).map(|x| x.dur).sum();
    let Some(at) = reached(p, k) else { return };
    e.lead = Some(p.nodes.iter().filter(|x| eg(x) && p.subs[x.sub].submit.is_some_and(|t| t <= at)).map(|x| x.dur).sum());
    let held = p.subs[k].value;
    for s in &p.subs[k..] {
        for &(value, when) in &s.waits {
            if value < held {
                e.cpu_earlier += 1.0;
                continue;
            }
            e.cpu_held += 1.0;
            if e.first_held.is_none()
                && let Some(t) = when
            {
                let sent = p.subs.iter().filter(|x| x.n1 && x.submit.is_some_and(|u| u <= t)).count();
                e.first_held = Some(((t - at) * per, sent as f64));
            }
        }
    }
}

/// The host fence's values in the order they are planned: rising.
fn fence_in_order(p: &Pair) -> bool {
    p.subs.windows(2).all(|w| w[0].value < w[1].value || w[1].value == 0)
}

fn column(
    p: &Pair,
    sh: &Shadow,
    today: &Sched,
    orders: &[Vec<usize>; 2],
    strict: bool,
    waits_into: Option<&mut [(f64, f64); CAUSES]>,
    found: &mut Vec<(usize, usize, &'static str)>,
) -> Column {
    let deps = if strict { &sh.strict } else { &sh.free };
    let s = schedule_from(&sh.dur, &sh.avail, deps, orders);
    if let Some(w) = waits_into {
        waits(p, deps, &sh.avail, orders, &s, w);
    }
    let v = violations(p, sh, today, &s, strict, found) + u64::from(s.deadlock);
    Column { mk: s.makespan, beside: beside_ms(p, sh, &s), violations: v }
}

/// The three policies on a pair; (b) at the swap point `learned` (or the
/// first after it).
fn evaluate(p: &Pair, learned: Option<u16>) -> Eval {
    evaluate_traced(p, learned, false)
}

/// [`evaluate`]; with `trace`, (c)'s schedule with buffers free too.
fn evaluate_traced(p: &Pair, learned: Option<u16>, trace: bool) -> Eval {
    let n = p.nodes.len();
    let mut sh = shadow(p);
    let today_deps: Vec<Vec<(usize, u8)>> = p.nodes.iter().map(|x| x.deps.iter().map(|&(t, _, _)| (t, C_KEPT)).collect()).collect();
    let mut today_orders = [Vec::new(), Vec::new()];
    for (i, x) in p.nodes.iter().enumerate() {
        today_orders[usize::from(x.q)].push(i);
    }
    let durs: Vec<f64> = p.nodes.iter().map(|x| x.dur).collect();
    // Every call no sooner than its submission was sent: without it N+1's
    // work could start at the pair's start in every policy.
    let first = schedule(&durs, &today_deps, &today_orders);
    sh.avail = availability(p, &first);
    let today = schedule_from(&durs, &sh.avail, &today_deps, &today_orders);
    let mut e = Eval {
        today: (0..n).filter(|&i| !p.nodes[i].n1).map(|i| today.end[i]).fold(0.0, f64::max),
        mk_today: today.makespan,
        timeline: !sh.avail.is_empty(),
        ..Eval::default()
    };
    for x in p.nodes.iter().filter(|x| !x.n1) {
        if !x.timed {
            e.unknown_ms += x.est;
            if x.est <= 0.0 || x.filled {
                e.unknown_n += 1.0;
            }
            if x.filled {
                e.filled_n += 1.0;
                e.filled_ms += x.est;
            }
        }
        e.draws[x.phase as usize] += f64::from(x.draws);
        e.ms[x.phase as usize] += x.dur;
    }
    let fence = u64::from(!fence_in_order(p));
    let mut found: Vec<(usize, usize, &'static str)> = Vec::new();
    let note = |e: &mut Eval, pi: u8, ci: u8, found: &mut Vec<(usize, usize, &'static str)>| {
        for (a, b, w) in found.drain(..) {
            e.found.push((pi, ci, a, b, w));
        }
    };
    // (a)
    let o = order_a(p, &sh);
    let mut w = [(0.0, 0.0); CAUSES];
    e.pol[0].col[0] = column(p, &sh, &today, &o, true, Some(&mut w), &mut found);
    note(&mut e, 0, 0, &mut found);
    e.pol[0].col[1] = column(p, &sh, &today, &o, false, None, &mut found);
    note(&mut e, 0, 1, &mut found);
    e.pol[0].waits = w;
    // (b): every swap point, then the learned one in full.
    let points = candidates(p, &sh);
    let mut best: Option<(usize, f64)> = None;
    for &k in &points {
        let (os, _) = order_b(p, &sh, &sh.strict, k);
        let (of, _) = order_b(p, &sh, &sh.free, k);
        let ms = schedule_from(&sh.dur, &sh.avail, &sh.strict, &os);
        let mf = schedule_from(&sh.dur, &sh.avail, &sh.free, &of);
        let gain = |s: &Sched| if s.deadlock { 0.0 } else { today.makespan - s.makespan };
        let (gs, gf) = (gain(&ms), gain(&mf));
        if best.is_none_or(|b| gf > b.1) {
            best = Some((k, gf));
        }
        // (One entry a position a pair, its best: several submissions share
        // a title list's position, run `bes-2` counted 1059 for 96 pairs.)
        let ord = p.subs[k].ord;
        match e.candidates.iter_mut().find(|c| c.0 == ord) {
            Some(c) if gf > c.3 => *c = (ord, p.subs[k].lead, gs, gf),
            Some(_) => {}
            None => e.candidates.push((ord, p.subs[k].lead, gs, gf)),
        }
    }
    let chosen = learned.and_then(|l| points.iter().copied().find(|&k| p.subs[k].ord >= l));
    e.no_learned = chosen.is_none();
    if let Some(k) = chosen.or(best.map(|b| b.0)).or(points.first().copied()) {
        timeline(p, k, &mut e);
    }
    match chosen {
        Some(k) => {
            let (os, bs) = order_b(p, &sh, &sh.strict, k);
            let (of, _) = order_b(p, &sh, &sh.free, k);
            let mut w = [(0.0, 0.0); CAUSES];
            e.pol[1].col[0] = column(p, &sh, &today, &os, true, Some(&mut w), &mut found);
            note(&mut e, 1, 0, &mut found);
            e.pol[1].col[1] = column(p, &sh, &today, &of, false, None, &mut found);
            note(&mut e, 1, 1, &mut found);
            e.pol[1].waits = w;
            e.pol[1].bounds = bs;
        }
        None => e.pol[1] = e.pol[0].clone(),
    }
    // (c)
    let (os, bs, islands) = order_c(p, &sh, &sh.strict);
    let (of, _, _) = order_c(p, &sh, &sh.free);
    let mut w = [(0.0, 0.0); CAUSES];
    e.pol[2].col[0] = column(p, &sh, &today, &os, true, Some(&mut w), &mut found);
    note(&mut e, 2, 0, &mut found);
    e.pol[2].col[1] = column(p, &sh, &today, &of, false, None, &mut found);
    note(&mut e, 2, 1, &mut found);
    e.pol[2].waits = w;
    e.pol[2].bounds = bs;
    e.islands = islands;
    if trace {
        let s = schedule_from(&sh.dur, &sh.avail, &sh.free, &of);
        e.trace = trace_rows(&sh, &sh.free, &of, &s);
        e.traced_mk = s.makespan;
        let per = if p.hz > 0.0 { 1e3 / p.hz } else { 0.0 };
        let mine = || p.nodes.iter().filter(|x| !x.n1 && x.timed);
        let busy = |q: u8| mine().filter(|x| x.q == q).map(|x| x.dur).sum::<f64>();
        let from = mine().filter_map(|x| x.span.map(|s| s.0)).fold(f64::MAX, f64::min);
        let to = mine().filter_map(|x| x.span.map(|s| s.1)).fold(0.0, f64::max);
        e.real = Some((busy(D), busy(C), if to > from { (to - from) * per } else { 0.0 }));
    }
    for pol in &mut e.pol {
        pol.col[0].violations += fence;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call of frame N (`n1` false) or N+1.
    fn node(q: u8, n1: bool, phase: Phase, sub: usize, kind: Kind, dur: f64) -> PNode {
        PNode { q, n1, phase, sub, kind, dur, est: dur, timed: true, title: kind == Kind::Title, ord: sub as u16, ..PNode::default() }
    }

    /// A pair of `nodes`, each submission the run of calls with one `sub`.
    fn pair(nodes: Vec<PNode>) -> Pair {
        let mut subs: Vec<PSub> = Vec::new();
        for (i, x) in nodes.iter().enumerate() {
            if subs.len() <= x.sub {
                subs.push(PSub { first: i, end: i + 1, n1: x.n1, value: x.sub as u64 + 1, ord: x.ord, ..PSub::default() });
            } else {
                subs[x.sub].end = i + 1;
            }
        }
        Pair { nodes, subs, hz: 0.0 }
    }

    fn orders(p: &Pair) -> [Vec<usize>; 2] {
        let mut o = [Vec::new(), Vec::new()];
        for (i, x) in p.nodes.iter().enumerate() {
            o[usize::from(x.q)].push(i);
        }
        o
    }

    fn kept(p: &Pair) -> Vec<Vec<(usize, u8)>> {
        p.nodes.iter().map(|x| x.deps.iter().map(|d| (d.0, C_KEPT)).collect()).collect()
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn only_check_or_one_asks_and_check_needs_the_four_switches() {
        assert_eq!(parse(None), (false, false));
        assert_eq!(parse(Some("0")), (false, false));
        assert_eq!(parse(Some("check")), (true, false));
        assert_eq!(parse(Some(" 1 ")), (true, true));
        assert!(missing(true, true, true, true).is_empty());
        assert_eq!(missing(false, true, false, true), vec!["DARNER_ASYNC_QUEUE=1|check", "DARNER_STRETCH_QUEUE=1"]);
        assert_eq!(missing(true, false, true, false), vec!["DARNER_Q2_RANGES=1", "DARNER_FRAME_TWINS=check|1"]);
    }

    #[test]
    fn a_serial_chain_takes_the_sum() {
        let mut p = pair(vec![
            node(D, false, Phase::L, 0, Kind::Title, 1.0),
            node(C, false, Phase::L, 0, Kind::Stretch, 2.0),
            node(D, false, Phase::L, 0, Kind::Title, 3.0),
        ]);
        p.nodes[1].deps.push((0, Why::Part as u8, false));
        p.nodes[2].deps.push((1, Why::Part as u8, false));
        let s = schedule(&[1.0, 2.0, 3.0], &kept(&p), &orders(&p));
        assert!(!s.deadlock);
        assert!(near(s.makespan, 6.0));
        assert!(near(s.start[2], 3.0));
    }

    #[test]
    fn independent_queues_overlap() {
        let p = pair(vec![node(D, false, Phase::L, 0, Kind::Title, 2.0), node(C, false, Phase::L, 1, Kind::Stretch, 3.0)]);
        let s = schedule(&[2.0, 3.0], &kept(&p), &orders(&p));
        assert!(near(s.makespan, 3.0));
        assert!(near(s.start[1], 0.0));
    }

    #[test]
    fn a_wait_for_a_call_placed_later_on_its_queue_is_a_deadlock() {
        let p = pair(vec![node(D, false, Phase::L, 0, Kind::Title, 1.0), node(D, false, Phase::L, 1, Kind::Title, 1.0)]);
        let deps = vec![vec![(1, C_KEPT)], vec![]];
        let s = schedule(&[1.0, 1.0], &deps, &orders(&p));
        assert!(s.deadlock);
    }

    /// N: a lighting stretch (4 ms) and an island behind it (1 ms, its end
    /// join and the next submission's wait); N+1: geometry (2 ms) that
    /// names nothing of N's. No reorder: N+1 waits behind the island; one
    /// swap at the island: it runs beside the stretch.
    fn one_island() -> Pair {
        let mut nodes = vec![
            node(C, false, Phase::L, 0, Kind::Stretch, 4.0),
            node(D, false, Phase::L, 1, Kind::Title, 1.0),
            node(D, true, Phase::G, 2, Kind::Layer, 2.0),
        ];
        nodes[1].deps.push((0, Why::Stretch as u8, true));
        // Today the end join stands before N+1's call too.
        nodes[2].deps.push((0, Why::Stretch as u8, true));
        pair(nodes)
    }

    #[test]
    fn one_island_overlaps_only_with_a_swap() {
        let p = one_island();
        let e = evaluate(&p, Some(1));
        assert!(near(e.mk_today, 7.0), "{}", e.mk_today);
        assert!(near(e.today, 5.0));
        // (a): N+1 behind the island.
        assert!(near(e.pol[0].col[1].mk, 7.0), "{:?}", e.pol[0]);
        assert!(near(e.pol[0].col[1].beside, 0.0));
        // (b) at the island: N+1 beside the stretch.
        assert!(near(e.pol[1].col[1].mk, 5.0), "{:?}", e.pol[1]);
        assert!(near(e.pol[1].col[1].beside, 2.0));
        assert_eq!(e.candidates, vec![(1, 0, 2.0, 2.0)]);
        // (c): the island waits for its compute (4 ms expected), N+1's
        // geometry (2 ms) goes ahead.
        assert!(near(e.pol[2].col[1].mk, 5.0), "{:?}", e.pol[2]);
        assert_eq!(e.islands, vec![Island { ord: 1, lead: 0, expected: 4.0, ahead: 1 }]);
        for pol in &e.pol {
            assert_eq!(pol.col[0].violations + pol.col[1].violations, 0, "{:?}", e.found);
        }
    }

    #[test]
    fn a_texture_both_name_keeps_the_wait_and_is_counted() {
        let mut p = one_island();
        p.nodes[0].textures = vec![7];
        p.nodes[2].textures = vec![7];
        let e = evaluate(&p, Some(1));
        // One swap: N+1 now waits for the stretch.
        assert!(near(e.pol[1].col[1].mk, 7.0), "{:?}", e.pol[1]);
        let w = e.pol[1].waits[usize::from(C_TEXTURE)];
        assert!(near(w.0, 1.0) && near(w.1, 4.0), "{w:?}");
        assert_eq!(e.pol[1].col[1].violations, 0, "{:?}", e.found);
    }

    #[test]
    fn twins_make_the_texture_another_copy() {
        let mut p = one_island();
        p.nodes[0].textures = vec![7];
        p.nodes[2].textures = vec![7];
        p.nodes[2].twinned = vec![7];
        let e = evaluate(&p, Some(1));
        assert!(near(e.pol[1].col[1].mk, 5.0), "{:?}", e.pol[1]);
        assert!(near(e.pol[1].waits[usize::from(C_TEXTURE)].0, 0.0));
        // An E2 texture carries from N's copy: a wait again.
        p.nodes[2].carried = vec![7];
        let e = evaluate(&p, Some(1));
        assert!(near(e.pol[1].waits[usize::from(C_CARRY)].0, 1.0), "{:?}", e.pol[1].waits);
    }

    #[test]
    fn unknown_buffers_wait_only_in_the_strict_column() {
        let mut p = one_island();
        p.nodes[2].kind = Kind::Title;
        p.nodes[2].title = true;
        let e = evaluate(&p, Some(1));
        assert!(near(e.pol[1].col[0].mk, 7.0), "{:?}", e.pol[1]);
        assert!(near(e.pol[1].col[1].mk, 5.0), "{:?}", e.pol[1]);
        assert!(near(e.pol[1].waits[usize::from(C_UNKNOWN)].1, 5.0), "{:?}", e.pol[1].waits);
        // A call ahead that waits for the held island ends the slice.
        assert_eq!(e.pol[1].bounds[B_NAMED], 1);
    }

    #[test]
    fn the_best_swap_point_is_found_and_the_learned_one_used() {
        // N: stretch 1 (3 ms), island 1 (1 ms), stretch 2 (1 ms), island 2
        // (1 ms); N+1: geometry 3 ms. Holding from island 1 hides 3 ms,
        // from island 2 only 1.
        let mut nodes = vec![
            node(C, false, Phase::L, 0, Kind::Stretch, 3.0),
            node(D, false, Phase::L, 1, Kind::Title, 1.0),
            node(C, false, Phase::L, 2, Kind::Stretch, 1.0),
            node(D, false, Phase::L, 3, Kind::Title, 1.0),
            node(D, true, Phase::G, 4, Kind::Layer, 3.0),
        ];
        nodes[1].deps.push((0, Why::Stretch as u8, true));
        nodes[2].deps.push((1, Why::Part as u8, false));
        nodes[3].deps.push((2, Why::Stretch as u8, true));
        let p = pair(nodes);
        let e = evaluate(&p, None);
        assert!(e.no_learned);
        let best = e.candidates.iter().max_by(|a, b| a.3.total_cmp(&b.3)).unwrap();
        assert_eq!(best.0, 1, "{:?}", e.candidates);
        let mut s = Shadowing::new();
        s.history.push_back(e.candidates.iter().map(|c| (c.0, c.3)).collect());
        assert_eq!(s.learned(), Some(1));
        let e = evaluate(&p, s.learned());
        assert!(!e.no_learned);
        assert!(near(e.pol[1].col[1].mk, e.mk_today - best.3));
    }

    #[test]
    fn swap_per_island_places_by_the_expected_compute() {
        // N: stretch (2 ms), island A, stretch (2 ms), island B; N+1: four
        // submissions of 1 ms each. Each island goes behind two of them.
        let mut nodes = vec![
            node(C, false, Phase::L, 0, Kind::Stretch, 2.0),
            node(D, false, Phase::L, 1, Kind::Title, 0.5),
            node(C, false, Phase::L, 2, Kind::Stretch, 2.0),
            node(D, false, Phase::L, 3, Kind::Title, 0.5),
        ];
        nodes[1].deps.push((0, Why::Stretch as u8, true));
        nodes[3].deps.push((2, Why::Stretch as u8, true));
        for k in 4..8 {
            nodes.push(node(D, true, Phase::G, k, Kind::Layer, 1.0));
        }
        let p = pair(nodes);
        let sh = shadow(&p);
        let (o, bounds, islands) = order_c(&p, &sh, &sh.free);
        assert_eq!(bounds, [0; BOUNDS]);
        assert_eq!(
            islands,
            vec![Island { ord: 1, lead: 0, expected: 2.0, ahead: 2 }, Island { ord: 3, lead: 0, expected: 2.0, ahead: 2 }]
        );
        assert_eq!(o[usize::from(D)], vec![4, 5, 1, 6, 7, 3]);
        assert_eq!(o[usize::from(C)], vec![0, 2]);
    }

    #[test]
    fn a_wrong_plan_is_caught() {
        let mut p = one_island();
        p.nodes[0].textures = vec![7];
        p.nodes[2].textures = vec![7];
        let sh = shadow(&p);
        let today_deps = kept(&p);
        let today = schedule(&p.nodes.iter().map(|x| x.dur).collect::<Vec<_>>(), &today_deps, &orders(&p));
        // N+1's call put ahead of the island without its texture wait.
        let mut found = Vec::new();
        let wrong = [vec![2, 1], vec![0]];
        let s = schedule(&sh.dur, &[vec![], vec![(0, C_KEPT)], vec![]], &wrong);
        assert_eq!(violations(&p, &sh, &today, &s, true, &mut found), 1);
        assert_eq!(found, vec![(0, 2, "a host copy both name")]);
        // And a wait for a call placed behind it: a deadlock.
        let s = schedule(&sh.dur, &[vec![], vec![(0, C_KEPT)], vec![(1, C_KEPT)]], &wrong);
        assert!(s.deadlock);
        // Values planned out of order.
        let mut q = one_island();
        q.subs[2].value = 1;
        assert!(!fence_in_order(&q));
        assert!(fence_in_order(&one_island()));
    }

    #[test]
    fn r1_and_r7_change_only_n() {
        // N: a legal prelude before its stretch, then an island whose join
        // goes (R1: it waits for the stretch itself).
        let mut nodes = vec![
            node(D, false, Phase::L, 0, Kind::Legal, 0.5),
            node(C, false, Phase::L, 0, Kind::Stretch, 2.0),
            node(D, false, Phase::L, 1, Kind::Title, 1.0),
            node(C, true, Phase::E, 2, Kind::Stretch, 1.0),
        ];
        nodes[1].deps.push((0, Why::Part as u8, false));
        nodes[2].deps.push((1, Why::Stretch as u8, true));
        let p = pair(nodes);
        let sh = shadow(&p);
        assert!(sh.gone[0]);
        assert!(near(sh.dur[1], 2.5));
        assert_eq!(sh.strict[2], vec![(1, C_R1)]);
        // R2: N+1's early stretch runs on the direct queue.
        assert_eq!(sh.q[3], D);
    }

    #[test]
    fn waits_are_counted_by_cause() {
        // N+1's geometry behind N's island on the direct queue (no reorder):
        // island order.
        let p = one_island();
        let sh = shadow(&p);
        let o = order_a(&p, &sh);
        let s = schedule(&sh.dur, &sh.free, &o);
        let mut acc = [(0.0, 0.0); CAUSES];
        waits(&p, &sh.free, &[], &o, &s, &mut acc);
        assert!(near(acc[usize::from(C_ISLAND)].0, 1.0) && near(acc[usize::from(C_ISLAND)].1, 5.0), "{acc:?}");
        // Sent at 3 ms, it waited 2 ms for the island, not 5.
        let mut acc = [(0.0, 0.0); CAUSES];
        waits(&p, &sh.free, &[0.0, 0.0, 3.0], &o, &s, &mut acc);
        assert!(near(acc[usize::from(C_ISLAND)].1, 2.0), "{acc:?}");
        // Layer work not ranged waits for all of N's compute.
        let mut p = one_island();
        p.subs[2].kinds = K_BESIDE;
        p.subs[2].layer = true;
        let sh = shadow(&p);
        assert!(sh.strict[2].contains(&(0, C_LAYER + 3)), "{:?}", sh.strict[2]);
        assert_eq!(bound(&p, 2, 2), Some(B_LAYER));
        assert_eq!(cause_name(usize::from(C_LAYER + 3)), "layer fills beside");
    }

    /// A CPU wait releases the held tail only if it waits for a held value.
    #[test]
    fn only_a_wait_for_a_held_value_releases_the_tail() {
        // Held from submission 1 (value 2); N+1's submission (value 3) came
        // after a CPU wait.
        let mut p = one_island();
        p.subs[2].waits = vec![(1, None)];
        assert_eq!(bound(&p, 2, 2), None);
        let e = evaluate(&p, Some(1));
        assert!(near(e.pol[1].col[1].mk, 5.0), "{:?}", e.pol[1]);
        p.subs[2].waits = vec![(1, None), (2, None)];
        assert_eq!(bound(&p, 2, 2), Some(B_CPU));
        let e = evaluate(&p, Some(1));
        assert!(near(e.pol[1].col[1].mk, 7.0), "{:?}", e.pol[1]);
        assert_eq!(e.pol[1].bounds[B_CPU], 1);
    }

    /// One island, on a timeline: 1,000 ticks a ms, N's stretch stamped
    /// from tick 0; N+1's submission sent at `sent` ms.
    fn one_island_sent(sent: f64) -> Pair {
        let mut p = one_island();
        p.hz = 1e6;
        p.nodes[1].span = Some((4000.0, 5000.0));
        p.subs[0].submit = Some(0.0);
        p.subs[1].submit = Some(0.0);
        p.subs[2].submit = Some(sent * 1000.0);
        p
    }

    #[test]
    fn a_part_starts_no_sooner_than_it_was_sent() {
        // Sent at once: as without a timeline.
        let e = evaluate(&one_island_sent(0.0), Some(1));
        assert!(e.timeline);
        assert!(near(e.pol[1].col[1].mk, 5.0), "{:?}", e.pol[1]);
        assert!(near(e.lead.unwrap(), 2.0), "{:?}", e.lead);
        // Sent at 3 ms (the island is reached at 4): 1 ms beside, both end
        // at 6.
        let e = evaluate(&one_island_sent(3.0), Some(1));
        assert!(near(e.pol[1].col[1].beside, 1.0), "{:?}", e.pol[1]);
        assert!(near(e.pol[1].col[1].mk, 6.0), "{:?}", e.pol[1]);
        assert!(near(e.lead.unwrap(), 2.0));
        // Sent at 6 ms, after the island was reached: nothing beside, and
        // none of N+1's work was there when the card reached the swap point.
        let e = evaluate(&one_island_sent(6.0), Some(1));
        assert!(near(e.pol[1].col[1].beside, 0.0), "{:?}", e.pol[1]);
        assert!(near(e.lead.unwrap(), 0.0));
        // Today with the timeline: N+1 starts when sent, not at N's end.
        assert!(near(e.mk_today, 8.0), "{}", e.mk_today);
    }

    #[test]
    fn cpu_waits_are_told_by_value_and_time() {
        let mut p = one_island_sent(0.0);
        // At 4.5 ms a wait for value 2 (held), one for 1 (earlier).
        p.subs[2].waits = vec![(1, Some(1000.0)), (2, Some(4500.0))];
        p.subs[2].submit = Some(5000.0);
        let mut e = Eval::default();
        timeline(&p, 1, &mut e);
        assert_eq!((e.cpu_held, e.cpu_earlier), (1.0, 1.0));
        let (ms, sent) = e.first_held.unwrap();
        assert!(near(ms, 0.5) && near(sent, 0.0), "{ms} {sent}");
    }

    #[test]
    fn swap_points_count_once_a_pair_and_the_trace_reads() {
        // Two submissions of one title list's position: one entry.
        let mut p = one_island();
        p.subs[0].ord = 1;
        p.nodes[0].ord = 1;
        p.nodes[0].kind = Kind::Title;
        p.nodes[0].q = D;
        let e = evaluate(&p, None);
        assert_eq!(e.candidates.iter().filter(|c| c.0 == 1).count(), 1, "{:?}", e.candidates);
        assert_eq!(z(-0.001), 0.0);
        let e = evaluate_traced(&one_island(), Some(1), true);
        assert_eq!(e.trace.len(), 3);
        let p = one_island();
        let last = e.trace.iter().find(|r| r.i == 1).unwrap();
        assert_eq!(
            trace_text(&p, last, |_| "p"),
            "frame beside (check) trace: direct 4.00-5.00 L1 of N island [p] waited 4.00 ms for R1 (L0 of N)"
        );
        let first = e.trace.iter().find(|r| r.i == 2).unwrap();
        assert_eq!(trace_text(&p, first, |_| "p"), "frame beside (check) trace: direct 0.00-2.00 G2 of N+1 layer [p] waited 0.00 ms for nothing");
    }

    #[test]
    fn the_line_reads_as_designed() {
        let mut a = Acc { pairs: 2, today: 60.0, ..Acc::default() };
        a.pred[1] = [58.0, 50.0];
        a.beside[1] = [2.0, 10.0];
        a.waits[1][usize::from(C_UNKNOWN)] = (4.0, 3.0);
        a.bounds[1][B_LIGHTING] = 2;
        a.unknown_ms = 0.5;
        a.unknown_n = 6.0;
        a.filled_n = 4.0;
        a.filled_ms = 0.8;
        a.draws = [1.0, 89.0, 10.0];
        a.ms = [2.0, 18.0, 30.0];
        let line = policy_line(1, &a, Some((54, 120, 213)));
        assert_eq!(
            line,
            "frame beside (check) one swap: frame N card 30.00 ms today, 29.00 ms predicted strict / 25.00 ms if buffers are free; \
             lighting compute beside N+1: 1.00 ms strict / 5.00 ms free (x0.6: 29.40/27.00 ms; x1.0: 29.00/25.00 ms); waits left \
             by cause: unknown buffers 2.0 (1.50 ms), tail release by bound: N+1's lighting 1.0; violations 0; phases E 0-54 G \
             54-120 L 120-213 title lists; draws E 1 % G 89 % L 10 %; card ms E 1.00 G 9.00 L 15.00; parts without a time 0.25 \
             ms (3.0 with no estimate, 2.0 of them given 0.40 ms of the direct queue's unaccounted time); 2 pairs"
        );
        let mut long = Long { pairs: 2, ..Long::default() };
        long.unknown[usize::from(D)][Kind::Title as usize] = (6.0, 4.0);
        long.unknown[usize::from(C)][Kind::Stretch as usize] = (2.0, 0.0);
        assert_eq!(
            unknown_line(&long),
            "frame beside (check): parts a frame with no stamp and no learned time, by queue and kind (filled: title parts on the \
             direct queue between stamped ones, given an even share of the queue's time no stamp accounts for; the card meter's \
             per-list times are not read): direct title 3.0 (2.0 filled), compute stretch 1.0 (0.0 filled)"
        );
    }

    /// Draws by title list as in the game (`bes-1`): early lists 0-40 with
    /// a few draws, geometry 54-122 with about 90 % of them (54: 1,904, 58:
    /// 1,294, 63: 1,359, 99: 1,818), draw lists 142-164 in the lighting.
    fn game_draws() -> Vec<u32> {
        let mut d = vec![0u32; 213];
        for x in d.iter_mut().take(41) {
            *x = 2;
        }
        for (i, x) in d.iter_mut().enumerate().take(123).skip(54) {
            *x = 54;
            match i {
                54 => *x = 1904,
                58 => *x = 1294,
                63 => *x = 1359,
                99 => *x = 1818,
                _ => {}
            }
        }
        for x in d.iter_mut().take(165).skip(142) {
            *x = 50;
        }
        d
    }

    #[test]
    fn phases_follow_the_draws_by_title_list() {
        let (e, g) = phase_ends(&game_draws(), 64, 88).unwrap();
        assert_eq!(e, 54);
        assert!((105..=123).contains(&g), "{g}");
        // No draws: nothing learned.
        assert_eq!(phase_ends(&[0, 0, 0], 64, 88), None);
        assert_eq!(parse_split(Some("54,123")), Some((54, 123)));
        assert_eq!(parse_split(Some(" 54 , 123 ")), Some((54, 123)));
        assert_eq!(parse_split(Some("123,54")), None);
        assert_eq!(parse_split(Some("54")), None);
        assert_eq!(parse_split(None), None);
    }

    #[test]
    fn parts_of_one_title_list_share_its_position() {
        let mut o = Ordinals::default();
        assert_eq!(o.take(7, false), 0);
        // A stretch and the direct part after it: list 0 still.
        assert_eq!(o.take(7, true), 0);
        assert_eq!(o.take(7, true), 0);
        assert_eq!(o.take(7, false), 1);
        // A new frame starts over, a continued part first takes a place.
        assert_eq!(o.take(8, true), 0);
        assert_eq!(o.take(8, false), 1);
    }

    fn part(sub: u64, ord: u16, draws: u32, q: u8) -> Node {
        Node {
            q,
            sub,
            kind: if q == C { Kind::Stretch } else { Kind::Title },
            dur: Some(0.1),
            span: None,
            ord,
            lead: 0,
            title: q == D,
            draws,
            textures: Vec::new(),
            twinned: Vec::new(),
            carried: Vec::new(),
            deps: Vec::new(),
        }
    }

    #[test]
    fn frames_learn_the_phases_and_parts_take_their_lists_phase() {
        let mut s = Shadowing::new();
        let draws = game_draws();
        for frame in 1..=10u64 {
            s.new_frame(frame);
            let sub = s.next_sub();
            let first = s.next_node();
            for (ord, &d) in draws.iter().enumerate() {
                // Every title list in two parts: a stretch, then its draws.
                s.nodes.push_back(part(sub, ord as u16, 0, C));
                s.nodes.push_back(part(sub, ord as u16, d, D));
            }
            let end = s.next_node();
            s.subs.push_back(SubRec {
                value: frame,
                first,
                end,
                kinds: 0,
                layer: false,
                ours: false,
                sync: false,
                uploads: Vec::new(),
                reads: Vec::new(),
                writes: Vec::new(),
                sends: [0; 2],
                submit: None,
                waits: Vec::new(),
                ord: 0,
                lead: 0,
            });
        }
        let (e, g, n) = s.phases().unwrap();
        assert_eq!((e, n), (54, 213));
        assert!((105..=123).contains(&g), "{g}");
        let i = s.frames.len() - 3;
        let p = s.pair(i, (e, g, n)).unwrap();
        for x in &p.nodes {
            let want = if x.ord < e {
                Phase::E
            } else if x.ord < g {
                Phase::G
            } else {
                Phase::L
            };
            assert_eq!(x.phase, want, "list {}", x.ord);
        }
        // The stretch part of list 60 is G like its draws.
        assert!(p.nodes.iter().any(|x| x.ord == 60 && x.q == C && x.phase == Phase::G));
        let ev = evaluate(&p, None);
        assert!(ev.draws[1] / ev.draws.iter().sum::<f64>() > 0.85, "{:?}", ev.draws);
    }

    #[test]
    fn title_parts_between_stamps_share_the_unaccounted_time() {
        // Direct parts: stamped 0-1 ms, a title part with no time, a prelude
        // with no time, a part estimated 0.5 ms, stamped 4-5 ms. At 1,000
        // ticks a ms: 5 ms of span, 2 busy, 0.5 estimated: 2.5 ms for the
        // title part alone.
        let mut nodes = vec![
            PNode { q: D, dur: 1.0, timed: true, title: true, ..PNode::default() },
            PNode { q: D, title: true, ..PNode::default() },
            PNode { q: D, kind: Kind::Prelude, ..PNode::default() },
            PNode { q: D, est: 0.5, dur: 0.5, title: true, ..PNode::default() },
            PNode { q: C, title: false, ..PNode::default() },
            PNode { q: D, dur: 1.0, timed: true, title: true, ..PNode::default() },
        ];
        let spans = [Some((0, 1000)), None, None, None, None, Some((4000, 5000))];
        fill_unaccounted(&mut nodes, &spans, 1e6);
        assert!(nodes[1].filled && near(nodes[1].dur, 2.5), "{:?}", nodes[1]);
        assert!(!nodes[2].filled && !nodes[3].filled && !nodes[4].filled);
        assert!(near(nodes[3].dur, 0.5));
    }
}
