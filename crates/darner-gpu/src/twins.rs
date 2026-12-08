//! Frame twins, check mode (`DARNER_FRAME_TWINS=check`; off by default):
//! what giving some GPU-written title textures a second host copy, chosen
//! by frame parity, would cost and which textures qualify. Counting and log
//! lines only: nothing recorded into any host list changes, nor the order,
//! waits, barriers or states of a submission, nor which host copy any use
//! resolves to.
//!
//! Why: at native 1440p frame N+1's geometry could draw while frame N's
//! lighting still reads, if what N+1 writes is not what N reads. With two
//! copies of a frame-local texture, one per frame parity, the two frames
//! touch different memory (`scarlett-results/overlap-study-20261208/
//! twins-design.md`). Correctness would rest on a mask per texture of the
//! copies that hold its latest content, kept per list in submission order:
//! a list whose copy is stale and whose first use of it is not a whole
//! write gets a carry (a copy from a valid one) in its prelude. Here the
//! mask is simulated with virtual copies keyed (title resource, parity)
//! while one real copy stays in use.
//!
//! - Record time ([`opened`]): each host list guesses its frame's parity,
//!   `(presented + 1) & 1`, when it is reset or opened as a part.
//! - Per list ([`texture`], [`whole`], [`program`]): its title textures'
//!   first use (a whole write, a partial write or a read: the overlap
//!   census's signal, `crate::alias_rt::current_init` and the census's
//!   whole hooks), whether it writes or reads them, the program bound at
//!   the first use, and the texture's identity and kind. The title's
//!   barriers, restorations and slots shown unsampled are no use.
//! - At submission ([`walk`]), on the thread that sends it, the title's
//!   lists in submission order with the submission's true frame
//!   ([`title_frame`]): parity misses, carries by cause and bytes, and per
//!   texture the first use of each of the last [`W`] frames it was used in:
//!   E1 (a whole write first in every one), E2 (a partial write first in
//!   every one, at most [`E2_MOST`] bytes). A carry of an E1 texture is a
//!   break.
//!
//! Textures that cannot be twinned by kind (filled by the title, depth with
//! unordered access and a colour twin, on aliased tiles, sharing a copy,
//! read back by the CPU, present planes, format aliases) are counted by kind
//! and not simulated. Uses from host lists that are not the title's are
//! counted as `outside`; lookups made with no list in hand (present,
//! captures) are not counted.
//!
//! `DARNER_FRAME_TWINS=1` (stage T1b): the copies are real. A texture the
//! learner finds E1 or E2 over [`W`] frames, twinnable by kind and never
//! used by a host list not the title's (`crate::resource`'s
//! `twin_described`: such lists see copy A only), gets a [`Pair`] while the
//! twins' memory stays under
//! `DARNER_FRAME_TWINS_MB`, the largest first. Copy B is made at the first
//! lookup that asks for it.
//!
//! - Lookups ([`copy_in`], `crate::resource::host_copy_in`): a title list's
//!   first lookup of a texture fixes the copy it uses for the whole
//!   recording (I1): B if the texture has a pair and the recording's parity
//!   is odd, else A. Every later lookup in the recording, and in the parts
//!   cut from it ([`hand_to`]), gets that copy, whatever happens to the pair
//!   meanwhile. Lists not the title's, and lookups with no list, get A.
//! - The parity is the recording's frame: the title's present count when it
//!   began the recording ([`late`]), or where no such frame is in hand (a
//!   list recorded at the title's call) the present count plus one, each
//!   counted. `DARNER_FRAME_TWINS_FLIP=<n>` gives every n-th recording the
//!   other parity, so that carries are made (pictures must not change).
//! - The mask ([`walk`]): at submission, on the thread that sends it, in
//!   the card's order, each title list's uses of twinned copies update the
//!   pair's `valid`; a copy outside it whose first use in the list is not a
//!   whole write gets a carry from the valid copy, recorded in the list's
//!   prelude (`crate::host::HostList::prepare_prelude`), which runs on the
//!   same queue right before the list (I2, I4).
//! - A use by a host list not the title's demotes a twinned texture: new
//!   recordings use A; the normal rule brings A up to date at the next list
//!   using it, and the pair goes once A is valid and no list holds B.
//!
//! Stage T1c, descriptors (design section 7, option (c)): shaders read and
//! write twinned textures through tables. The mirror heap's slots keep
//! describing copy A (lists in flight read them; it is never rewritten for
//! a parity). Each host view heap knows which of its title slots show copy A
//! of a live pair (`crate::descriptor::host::HostHeap`'s `twinned` bits,
//! kept where a slot's held resource is set, checked against [`twinned_raw`]
//! when read): a table spanning one is made afresh for the list that binds
//! it (`crate::draw::State::tables`), never shared, and its entries for
//! twinned textures are made from the list's copy
//! (`crate::resource::view_copy`), so the copy a table describes is the one
//! the list's states move (I1, I5). A pair is active (B may be chosen) only
//! once every slot showing its A has its bit ([`Pair::activate`]). Programs
//! that pick views from the whole heap by an index they compute read the
//! mirror slots: counted ([`picked`]); with `DARNER_SAMPLED_MARKS=1` a pair
//! whose A's slot the marks show read is demoted ([`marked_check`]), without
//! them each such program is logged once as one that cannot be checked.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use crate::resource::HostTexture;

/// What `DARNER_FRAME_TWINS` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// Counting only (`check`).
    Check,
    /// Second copies, carries and masks (`1`).
    On,
    /// The same, the copy chosen by the list's place in the frame (`phase`):
    /// B before the split, A (what every descriptor shows) after it
    /// ([`phase`]).
    Phase,
}

/// `DARNER_FRAME_TWINS` as given.
fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("check") => Mode::Check,
        Some("1") => Mode::On,
        Some("phase") => Mode::Phase,
        _ => Mode::Off,
    }
}

/// The switch of a second queue that is on, if one is: the carries keep the
/// card's order on one queue only.
fn second_queue() -> Option<&'static str> {
    ["DARNER_ASYNC_QUEUE", "DARNER_STRETCH_QUEUE", "DARNER_TITLE_ASYNC_COMPUTE"]
        .into_iter()
        .find(|name| std::env::var(name).is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off")))
}

/// The mode, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("DARNER_FRAME_TWINS").ok();
        let mut mode = parse(value.as_deref());
        if matches!(mode, Mode::On | Mode::Phase)
            && !std::env::var("DARNER_FRAME_BESIDE").is_ok_and(|v| matches!(v.trim(), "1" | "2"))
            && let Some(name) = second_queue()
        {
            tracing::error!(
                "DARNER_FRAME_TWINS={} refused: {name} is on, and the carries between the two copies keep the card's order on one queue only; running as =check (counting only)",
                value.as_deref().unwrap_or("").trim()
            );
            mode = Mode::Check;
        }
        match mode {
            Mode::Check => tracing::info!(
                "DARNER_FRAME_TWINS=check: what second host copies by frame parity would cost and which textures qualify (counting only)"
            ),
            Mode::On => tracing::info!(
                budget_mb = budget_bytes() >> 20,
                flip = flip_every(),
                "DARNER_FRAME_TWINS=1: second host copies by frame parity for textures written whole (or small and written in place) every frame; tables naming them made for each list's copy"
            ),
            Mode::Phase => tracing::info!(
                budget_mb = budget_bytes() >> 20,
                "DARNER_FRAME_TWINS=phase: second host copies by the list's place in the frame: B of a texture for a recording whose first lookup of it is as a target, else A; B copied to A once at the split"
            ),
            Mode::Off => {}
        }
        mode
    })
}

#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether the second copies are made and used (`DARNER_FRAME_TWINS=1`).
#[inline]
pub(crate) fn copies() -> bool {
    #[cfg(test)]
    if TEST_COPIES.get() {
        return true;
    }
    matches!(mode(), Mode::On | Mode::Phase)
}

/// Whether the copy is chosen by the list's place in the frame
/// (`DARNER_FRAME_TWINS=phase`), by role: a recording whose first lookup of
/// a twinned texture is as a target uses B of it throughout, one whose first
/// lookup is anything else A, which is what every descriptor shows ([`copy_in`]);
/// a list that chose B of nothing binds as without the switch. At
/// submission, in the card's order ([`walk`]), the prelude of the frame's
/// first list after the stable split ([`phase_split`]) copies B to A for
/// every pair whose B a list of this frame wrote ([`Sim::switch_over`]); the
/// carries keep everything else right. A texture whose B a list after the
/// split used is kept on A for [`STOP_FRAMES`] frames ([`Pair::stop`]).
#[inline]
pub(crate) fn phase() -> bool {
    #[cfg(test)]
    if TEST_PHASE.get() {
        return true;
    }
    mode() == Mode::Phase
}

#[cfg(test)]
thread_local! {
    /// Tests: [`copies`] on this thread without the switch.
    static TEST_COPIES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`phase`] on this thread without the switch.
    static TEST_PHASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `DARNER_FRAME_TWINS_FLIP=<n>`: every n-th recording takes the other
/// parity (0: none), a test of the carries.
fn flip_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_FRAME_TWINS_FLIP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Frames a texture's first uses are learned over.
const W: usize = 32;
/// The most bytes of an E2 texture (carried every frame).
const E2_MOST: u64 = 4 << 20;
/// The most textures the learner keeps (more are counted, not kept).
const LEARNER_MOST: usize = 4096;
/// Frames unused after which a texture is forgotten.
const FORGET_AFTER: u64 = 600;
/// Break lines logged one by one.
const BREAK_LINES: u64 = 16;
/// Texture lines a listing logs at most.
const LIST_LINES: usize = 120;
/// No list position.
const NONE: u16 = u16::MAX;

/// `DARNER_FRAME_TWINS_MB`: the most memory twins may take (1024).
fn budget_bytes() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| std::env::var("DARNER_FRAME_TWINS_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024)) << 20
}

/// `DARNER_FRAME_TWINS_SHARE`: the percent of a frame's draws by which its
/// early and geometry part has ended (88): the split ([`Sim::split`]).
fn twins_share() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_FRAME_TWINS_SHARE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(88).clamp(1, 100))
}

/// `DARNER_FRAME_TWINS_SPLIT=<n>`: the split fixed at title list `n`.
fn split_fixed() -> Option<u16> {
    static N: OnceLock<Option<u16>> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_FRAME_TWINS_SPLIT").ok().and_then(|v| v.trim().parse().ok()))
}

/// `DARNER_FRAME_TWINS_ALL=1`: every texture E1 or E2 is eligible, whether
/// or not it crosses the split (tests).
fn all_eligible() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DARNER_FRAME_TWINS_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// Frames learned before a split is used.
const SPLIT_FIRST: usize = 8;

/// The median of `values` (the upper one of an even count).
fn median_of(values: impl Iterator<Item = u16>) -> Option<u16> {
    let mut v: Vec<u16> = values.collect();
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    Some(v[v.len() / 2])
}

/// Whether a texture with frame uses `ring` crosses `split`: its median
/// first write at or before it, its median last read after it (frame
/// twins exist for frame N+1's early and geometry lists to run beside frame
/// N's lighting: only what the first part writes and the second reads needs
/// a second copy).
fn crosses_split(ring: &VecDeque<FrameUse>, split: u16) -> bool {
    let first_write = median_of(ring.iter().map(|f| f.first_write).filter(|&p| p != NONE));
    let last_read = median_of(ring.iter().map(|f| f.last_read).filter(|&p| p != NONE));
    matches!((first_write, last_read), (Some(w), Some(r)) if w <= split && r > split)
}

/// Whether frame use `f` crosses `split` (its own frame).
fn frame_crosses(f: &FrameUse, split: u16) -> bool {
    f.first_write != NONE && f.last_read != NONE && f.first_write <= split && f.last_read > split
}

/// A pair whose texture's frames have not crossed the split for this many
/// frames is demoted.
const UNCROSSED_FRAMES: u64 = 32;

/// A texture's first use in a list or a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum First {
    /// A write of every texel: a whole clear or copy.
    Whole,
    /// A write of some texels, or of all of them for all that is known.
    PartialWrite,
    Read,
}

impl First {
    fn name(self) -> &'static str {
        match self {
            First::Whole => "Whole",
            First::PartialWrite => "PartialWrite",
            First::Read => "Read",
        }
    }
}

/// What a texture is to twinning.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// GPU-written, plain committed or in a texture heap.
    Twinnable = 0,
    /// The title fills it (no target, depth or unordered access flag).
    Filled = 1,
    /// Depth with unordered access: shaders write a colour twin.
    DepthTwin = 2,
    /// On `crate::alias_rt`'s shared tiles.
    AliasedTiles = 3,
    /// May take another texture's host copy (`DARNER_ALIAS_SHARE`).
    Shared = 4,
    /// Read back by the CPU (`crate::texback`).
    Texback = 5,
    /// A present plane, resolved outside any list.
    Present = 6,
    /// Placed over another texture in another format, copied at bind.
    Alias = 7,
}

const KINDS: usize = 8;
const KIND_NAMES: [&str; KINDS] = ["twinnable", "filled", "depth-twin", "aliased tiles", "shared", "texback", "present", "alias"];

/// What a texture's kind is found from: the title's flags (1 target, 2
/// depth, 4 unordered access) and what the layer made of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Facts {
    pub(crate) flags: u32,
    pub(crate) tiles: bool,
    pub(crate) shared: bool,
    pub(crate) texback: bool,
    pub(crate) present: bool,
    pub(crate) alias: bool,
}

/// The kind a texture of `f` is.
pub(crate) fn kind_of(f: &Facts) -> Kind {
    if f.flags & 7 == 0 {
        Kind::Filled
    } else if f.flags & 6 == 6 {
        Kind::DepthTwin
    } else if f.tiles {
        Kind::AliasedTiles
    } else if f.shared {
        Kind::Shared
    } else if f.texback {
        Kind::Texback
    } else if f.present {
        Kind::Present
    } else if f.alias {
        Kind::Alias
    } else {
        Kind::Twinnable
    }
}

/// What names a texture: its title memory, size and format (DXGI's).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Ident {
    at: u64,
    width: u32,
    height: u32,
    format: u32,
}

/// A title texture's uses in one list.
#[derive(Clone, Copy, Debug)]
struct Use {
    first: First,
    wrote: bool,
    read: bool,
    uses: u32,
    /// The program bound at its first use ([`NONE`]: none).
    prog: u16,
    id: Ident,
    bytes: u64,
    facts: Facts,
}

/// What one recording noted.
struct Uses {
    textures: HashMap<usize, Use>,
    progs: Vec<Box<str>>,
    prog_at: HashMap<Box<str>, u16>,
    prog: u16,
}

impl Uses {
    fn new() -> Uses {
        Uses { textures: HashMap::new(), progs: Vec::new(), prog_at: HashMap::new(), prog: NONE }
    }

    /// A use of title texture `key`; `whole`: the use writes every texel;
    /// `named` gives its identity, size and facts at its first use only.
    fn texture(&mut self, key: usize, read: bool, write: bool, whole: bool, named: impl FnOnce() -> (Ident, u64, Facts)) {
        let prog = self.prog;
        match self.textures.get_mut(&key) {
            None => {
                let first = match (write, whole) {
                    (true, true) => First::Whole,
                    (true, false) => First::PartialWrite,
                    _ => First::Read,
                };
                let (id, bytes, facts) = named();
                self.textures.insert(key, Use { first, wrote: write, read, uses: 1, prog, id, bytes, facts });
            }
            Some(u) => {
                u.wrote |= write;
                u.read |= read;
                u.uses += 1;
            }
        }
    }

    /// The use just noted of `key` wrote every texel.
    fn whole(&mut self, key: usize) {
        if let Some(u) = self.textures.get_mut(&key)
            && u.first == First::PartialWrite
            && u.uses == 1
        {
            u.first = First::Whole;
        }
    }

    fn program(&mut self, name: &str) {
        self.prog = match self.prog_at.get(name) {
            Some(&p) => p,
            None if self.progs.len() < usize::from(NONE) - 1 => {
                let p = self.progs.len() as u16;
                self.progs.push(name.into());
                self.prog_at.insert(name.into(), p);
                p
            }
            None => NONE,
        };
    }

    fn name(&self, prog: u16) -> &str {
        self.progs.get(usize::from(prog)).map_or("(no pipeline)", |p| p)
    }
}

/// A host list's part: its parity guess and what its recording noted.
///
/// The notes are written by the thread that records the list and read by
/// the thread that submits it, after the list is closed and handed over:
/// the same hand-over as the list's `states`, under a mutex of the list's
/// own that no other list takes (uncontended but for that hand-over).
#[derive(Default)]
pub(crate) struct Slot {
    parity: AtomicU8,
    /// The present count the guess was taken at, plus one (0: none).
    guessed_at: AtomicU64,
    /// The recording last walked, plus one: met again, it is a recording
    /// submitted twice.
    walked: AtomicU64,
    uses: Mutex<Option<Box<Uses>>>,
    /// `=1`: the copy of each title texture the recording uses, by title
    /// resource, fixed at its first lookup ([`copy_in`]). Holds the copies
    /// (and pairs) until the list is reset.
    chosen: Mutex<HashMap<usize, Chosen>>,
    /// `=1`: the carries of the recording's submissions the walk found, one
    /// entry a submission in the walk's order, taken by its preludes in the
    /// same order ([`walk`], [`carries`]).
    carries: Mutex<VecDeque<Vec<Carry>>>,
    /// `=1` with `DARNER_FRAME_TWINS_POISON=1`: the copies to poison, one
    /// entry a submission as `carries` ([`poisons`]).
    poisons: Mutex<VecDeque<Vec<Arc<HostTexture>>>>,
    /// `=1`: the carries' sources, held until the list is reset (the card
    /// may copy from them until its flight lands; the list's own states
    /// hold the destinations).
    held: Mutex<Vec<Arc<HostTexture>>>,
    /// `=phase`: the textures the recording chose B of so far, folded (0:
    /// none; [`copy_in`]): what views made for it hold good for
    /// ([`views_key`]).
    b_set: AtomicU64,
    /// `=phase`: as the walk found its last submission ([`phase_clean`]):
    /// 0 not walked, 1 clean, 2 not.
    clean: AtomicU8,
    /// `=phase` with the pass table ready (`crate::passes`): where the
    /// recording's call site belongs: 0 unknown, 1 before the split (B of
    /// every doubled texture), 2 after it (A of every one).
    pass: AtomicU8,
}

/// `=phase`: the recording of `slot` was begun at the call site of `key`
/// ([`Slot::pass`]); told before the recording is translated.
pub(crate) fn pass_of(slot: &Slot, key: u64) {
    let pass = if !phase() || !crate::passes::ready() {
        0
    } else {
        match crate::passes::phase_of(key) {
            crate::passes::Phase::Before => 1,
            crate::passes::Phase::After => 2,
            _ => 0,
        }
    };
    slot.pass.store(pass, Relaxed);
}

/// The copy a recording uses of a title texture.
pub(crate) struct Chosen {
    copy: Arc<HostTexture>,
    /// The texture's pair when the copy was chosen (none: it had none then).
    pair: Option<Arc<Pair>>,
    /// Which copy: 0 A, 1 B.
    q: u8,
    /// `=phase`: chosen at a lookup as a target ([`as_target`]).
    target: bool,
}

/// A copy a list's prelude makes before the list: `to` (the copy the list
/// uses) from `from` (the copy that holds the texture's latest content).
pub(crate) struct Carry {
    pub(crate) from: Arc<HostTexture>,
    pub(crate) to: Arc<HostTexture>,
}

/// The list of `slot` opens for recording (a reset, or a part after a
/// cut): its parity is guessed; `reset`: what it noted goes.
pub(crate) fn opened(slot: &Slot, reset: bool) {
    if !on() {
        return;
    }
    // (The parity is guessed at the first use noted after this ([`guess`]),
    // which is when a copy would be chosen: taken here it is taken long
    // before the recording by a list that is reset at landing or opened
    // ahead. Run `twc-1`: 124 of 224 lists a frame "recorded later".)
    if reset {
        slot.walked.store(0, Relaxed);
        slot.guessed_at.store(0, Relaxed);
        slot.b_set.store(0, Relaxed);
        slot.clean.store(0, Relaxed);
        *slot.uses.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if copies() {
            // (Every submission of the recording has run: the copies and
            // pairs it held may go.)
            slot.chosen.lock().unwrap_or_else(|e| e.into_inner()).clear();
            slot.held.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

/// Parity guesses taken from the recording's frame ([`late`]) and from the
/// present count, and recordings given the other parity
/// (`DARNER_FRAME_TWINS_FLIP`).
static SOURCES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The parity guessed for `slot`'s recording, at its first note: the frame
/// the title began the recording in when this thread translates one of its
/// ([`late`], `crate::list::thin`: our threads translate a list after the
/// title has gone on; taken from the present count then, 38 lists a frame
/// took the next frame's parity, run `twc-2`; with the title's own frame
/// 0.0, run `twc-5`), else the present count's.
fn guess(slot: &Slot) {
    if phase() {
        // (The recording's frame alone: the copy goes by each texture's
        // first lookup, [`copy_in`].)
        let frame = match LATE.get() {
            0 => crate::queue::presented() + 1,
            frame => frame,
        };
        slot.parity.store(0, Relaxed);
        slot.guessed_at.store(frame, Relaxed);
        return;
    }
    let frame = match LATE.get() {
        0 => {
            SOURCES[1].fetch_add(1, Relaxed);
            crate::queue::presented() + 1
        }
        frame => {
            SOURCES[0].fetch_add(1, Relaxed);
            frame
        }
    };
    let mut parity = (frame & 1) as u8;
    let n = flip_every();
    if n > 0 && copies() {
        static GUESSES: AtomicU64 = AtomicU64::new(0);
        if GUESSES.fetch_add(1, Relaxed) % n == n - 1 {
            parity ^= 1;
            SOURCES[2].fetch_add(1, Relaxed);
        }
    }
    slot.parity.store(parity, Relaxed);
    slot.guessed_at.store(frame, Relaxed);
}

/// The parity of `slot`'s recording, guessed now if not yet.
fn parity(slot: &Slot) -> u8 {
    if slot.guessed_at.load(Relaxed) == 0 {
        guess(slot);
    }
    slot.parity.load(Relaxed)
}

/// `=1`: the copy of title texture `key` (host copy A `a`) the recording of
/// `slot` uses. In a title list (`title`) the one its first lookup chose,
/// else chosen now ([`Slot::chosen`]): B if the texture has a pair (`pair`)
/// not demoted and the recording's parity is odd (made now by `make_b` if
/// it is not made yet), else A. A in any other list (counted if twinned).
pub(crate) fn copy_in(
    slot: &Slot,
    title: bool,
    key: usize,
    a: Arc<HostTexture>,
    pair: impl FnOnce() -> Option<Arc<Pair>>,
    make_b: impl FnOnce(&HostTexture) -> Option<Arc<HostTexture>>,
) -> Arc<HostTexture> {
    if !title {
        if pair().is_some() {
            outside();
        }
        return a;
    }
    let mut chosen = slot.chosen.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = chosen.get(&key) {
        return c.copy.clone();
    }
    // (A pair holds the copy A it was made for, and pins it: no other is
    // made while it lives. Checked all the same.)
    let pair = pair().filter(|p| Arc::ptr_eq(&p.a, &a));
    // `=phase`: by the role of this first lookup of the texture in the
    // recording: as a target B, anything else A.
    let target = phase()
        && pair.is_some()
        && match slot.pass.load(Relaxed) {
            1 => true,
            2 => false,
            _ => as_target(),
        };
    let mut c = Chosen { copy: a, pair, q: 0, target };
    if let Some(p) = &c.pair
        && if phase() { target } else { parity(slot) == 1 }
        && let Some(b) = p.b_in(guessed(slot), || make_b(&p.a))
    {
        c.copy = b;
        c.q = 1;
        if phase() {
            PH[PH_GIVEN_B].fetch_add(1, Relaxed);
            slot.b_set.fetch_xor((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, Relaxed);
        }
    }
    let copy = c.copy.clone();
    chosen.insert(key, c);
    copy
}

/// The frame of `slot`'s recording, guessed now if not yet.
fn guessed(slot: &Slot) -> u64 {
    let _ = parity(slot);
    slot.guessed_at.load(Relaxed)
}

/// `=1`: a recording goes on in a new part (a cut, `crate::list`): the part
/// uses the copies the recording chose so far, and its parity, so that what
/// the title set before the cut (targets bound on the new part) names the
/// same copies as what the part records.
pub(crate) fn hand_to(from: &Slot, to: &Slot) {
    if !copies() {
        return;
    }
    to.parity.store(from.parity.load(Relaxed), Relaxed);
    to.guessed_at.store(from.guessed_at.load(Relaxed), Relaxed);
    to.b_set.store(from.b_set.load(Relaxed), Relaxed);
    to.pass.store(from.pass.load(Relaxed), Relaxed);
    let chosen = from.chosen.lock().unwrap_or_else(|e| e.into_inner());
    let mut next = to.chosen.lock().unwrap_or_else(|e| e.into_inner());
    for (&key, c) in chosen.iter() {
        next.entry(key).or_insert_with(|| Chosen { copy: c.copy.clone(), pair: c.pair.clone(), q: c.q, target: c.target });
    }
}

/// `=1`: the carries of the next submission of `slot`'s recording, for its
/// prelude (`crate::host::HostList::prepare_prelude`, in the walk's order);
/// their sources are held until the list is reset.
pub(crate) fn carries(slot: &Slot) -> Vec<Carry> {
    // (Tests queue carries without the switch, [`tests`].)
    if !copies() && !cfg!(test) {
        return Vec::new();
    }
    let carries = slot.carries.lock().unwrap_or_else(|e| e.into_inner()).pop_front().unwrap_or_default();
    if !carries.is_empty() {
        slot.held.lock().unwrap_or_else(|e| e.into_inner()).extend(carries.iter().map(|c| c.from.clone()));
    }
    carries
}

/// What a thread's views made for lists' tables (`crate::descriptor::host`'s
/// `ListViews`) hold good for: the parity of the list of `slot` and the
/// pairs' [`generation`]. 0 without `=1`.
pub(crate) fn views_key(slot: &Slot) -> u64 {
    if !copies() {
        return 0;
    }
    let mut key = ((GENERATION.load(Relaxed) << 1) | u64::from(parity(slot))) + 1;
    // (`=phase`: the textures chosen B so far tell them apart.)
    key ^= slot.b_set.load(Relaxed).rotate_left(17);
    // A frame for which a pair is told apart from the frames around it (not
    // yet in use, on A for that frame, paused: [`PairState`]) has views of
    // its own.
    let frame = slot.guessed_at.load(Relaxed);
    if frame <= FRAME_KEYED.load(Relaxed) {
        return (key ^ frame.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)).max(1);
    }
    key.max(1)
}

/// The latest frame for which some pair's copy may differ from what the
/// parity says ([`views_key`]).
static FRAME_KEYED: AtomicU64 = AtomicU64::new(0);

/// Whether the recording of `slot` uses B of some texture: `=1` parity B;
/// `=phase` B chosen of a texture so far.
fn uses_some_b(slot: &Slot) -> bool {
    if phase() { slot.b_set.load(Relaxed) != 0 } else { parity(slot) == 1 }
}

/// Whether tables the list of `slot` binds are checked for twinned slots
/// (`crate::draw::State::tables`): `=1` every list; `=phase` only a list
/// that chose B of some texture so far (one with A of all reads what every
/// descriptor shows; a texture read through a table is looked up as read
/// first, which chooses A).
pub(crate) fn tables_for(slot: &Slot) -> bool {
    copies() && (!phase() || uses_some_b(slot))
}

/// `=1`: the title's frame of the recording of `slot` if it uses B of some
/// texture (a table it binds in place reads copy A:
/// `crate::descriptor::host::HostHeap::bound_in_place`).
pub(crate) fn in_place_frame(slot: &Slot) -> Option<u64> {
    (copies() && uses_some_b(slot)).then(|| guessed(slot))
}

/// `=1`: a table kept for twins was found changed and made again
/// (`crate::draw::TwinTables`).
pub(crate) fn table_stale() {
    T1C[T1C_STALE].fetch_add(1, Relaxed);
}

/// Lookups of twinned textures with no title list in hand.
static OUTSIDE_LOOKUPS: AtomicU64 = AtomicU64::new(0);

// ------------------------------------------------- descriptors (stage T1c)

/// Changes of any pair that may change which copy a view made for a list
/// describes: made active, demoted, refused copy B, let go.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Copy A's host texture (raw pointer) of every pair registered, with its
/// pair; how many there are, asked without the lock.
static RAWS: RwLock<Option<HashMap<usize, Weak<Pair>>>> = RwLock::new(None);
static RAWS_LIVE: AtomicUsize = AtomicUsize::new(0);

/// Whether host texture `raw` is copy A of a registered pair. Asked under a
/// view heap slot's lock where the slot's held resource is set, and where a
/// table is checked: a slot showing such a copy is a twinned slot.
pub(crate) fn twinned_raw(raw: usize) -> bool {
    if raw == 0 || RAWS_LIVE.load(Relaxed) == 0 {
        return false;
    }
    RAWS.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&raw))
}

/// The pair whose copy A is host texture `raw`, if registered.
fn pair_of_raw(raw: usize) -> Option<Arc<Pair>> {
    RAWS.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&raw)?.upgrade()
}

/// Counts of stage T1c since the start: tables made for a list because they
/// span a twinned slot, entries of tables made from copy B, binds of
/// programs that pick views from the whole heap, pairs demoted because the
/// sampled marks showed a picked read of their A's slot, and such tables a
/// list took as kept for its parity (`crate::draw::TwinTables`).
/// And such kept tables found changed (made again).
static T1C: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const T1C_TABLES: usize = 0;
const T1C_B_ENTRIES: usize = 1;
const T1C_PICKS: usize = 2;
const T1C_MARKED: usize = 3;
const T1C_REUSED: usize = 4;
const T1C_STALE: usize = 5;

/// `=1`: a table that spans a twinned slot was made for the list binding it
/// (`crate::draw::State::tables`).
pub(crate) fn table_made() {
    T1C[T1C_TABLES].fetch_add(1, Relaxed);
}

/// `=1`: a list took such a table as made for its parity before.
pub(crate) fn table_reused() {
    T1C[T1C_REUSED].fetch_add(1, Relaxed);
}

/// `=1`: an entry of a table made for a list described copy B.
pub(crate) fn b_entry() {
    T1C[T1C_B_ENTRIES].fetch_add(1, Relaxed);
}

/// `DARNER_SAMPLED_MARKS` as the translator reads it.
fn marks_on() -> bool {
    darner_shader::emit::sampled_marks_on()
}

/// `=1`: whether `shader` (translated as `t`) picks views from the whole view
/// heap: its program has the heap among its parameters (as
/// `crate::picked` asks). Asked once per shader, at its first bind with the
/// switch on (its container parsed then); the translator records no such
/// read (it reads the heap's address as 0).
pub(crate) fn heap_picker(shader: &crate::pipeline::Shader, t: &crate::pipeline::Translated) -> bool {
    use darner_shader::native::RootType;
    match t.heap_picks.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = shader
                .programs()
                .is_some_and(|all| all.iter().any(|p| p.layout.iter().any(|param| param.root == RootType::ResourceHeap)));
            t.heap_picks.store(if yes { 2 } else { 1 }, Relaxed);
            yes
        }
    }
}

/// Programs logged as picking views that cannot be checked (marks off).
static UNCHECKED: Mutex<Option<HashSet<Box<str>>>> = Mutex::new(None);
/// The most programs [`UNCHECKED`] logs.
const UNCHECKED_MOST: usize = 64;

/// `=1`: a title list binds program `name`, which picks views from the whole
/// view heap by an index it computes: what it reads there is a mirror slot,
/// copy A. Counted; with the sampled marks on the pairs whose A it read are
/// demoted at the next check ([`marked_check`]); without them the program is
/// logged once as one whose picks cannot be checked.
pub(crate) fn picked(name: &str) {
    T1C[T1C_PICKS].fetch_add(1, Relaxed);
    if marks_on() || RAWS_LIVE.load(Relaxed) == 0 {
        return;
    }
    let mut seen = UNCHECKED.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(HashSet::new);
    if seen.len() < UNCHECKED_MOST && !seen.contains(name) {
        seen.insert(name.into());
        tracing::warn!(
            program = name,
            "frame twins: a program picks views from the whole heap while textures are twinned; its picks cannot be checked without DARNER_SAMPLED_MARKS=1 (a twinned texture it picks reads copy A)"
        );
    }
}

// --------------------------------------------- stage T1d: checks and poison

/// Counts since the start: title textures that share a twinned texture's
/// copy A (its pair refused, `crate::resource::host_copy_in`); carries left
/// out of a prelude for a texture in two roles ([`prelude_conflict`]);
/// prelude barrier calls naming a texture twice ([`prelude_doubled`]);
/// lists of parity B reading a pair's A through a table bound in place
/// ([`slot_turned`]); copies poisoned by kind (render target, depth,
/// unordered access); copies not poisoned, by why ([`UNPOISONED_NAMES`]);
/// pairs demoted because their texture stopped crossing the split
/// ([`Sim::promote`]); and of [`slot_turned`]: frames put on copy A, pauses,
/// pairs stopped after [`PAUSES_MOST`] pauses.
static T1D: [AtomicU64; T1D_N] = [const { AtomicU64::new(0) }; T1D_N];
const T1D_N: usize = 17;
const D_SHARED: usize = 0;
const D_CONFLICT: usize = 1;
const D_DOUBLED: usize = 2;
const D_LATE_SLOT: usize = 3;
const D_POISONED: usize = 4;
const D_UNPOISONED: usize = 7;
const UNPOISONED_NAMES: [&str; 5] = ["no second copy", "not 2D or multisampled", "typeless with no typed view", "no target, depth or unordered access", "unordered access to an integer format"];
const D_UNCROSSED: usize = 12;
const D_ON_A: usize = 14;
const D_PAUSED: usize = 15;
const D_STOPPED: usize = 16;
/// Lines logged one by one for the errors above.
const ERROR_LINES: u64 = 16;

/// Frames a pair is paused for ([`slot_turned`]), and the pauses after
/// which it is demoted for good.
const PAUSE_FRAMES: u64 = 64;
const PAUSES_MOST: u8 = 4;
/// Frames after its activation before a pair is used as one
/// ([`Pair::activate`]): a table bound in place before it was registered
/// then belongs to a frame that uses A.
const ACTIVE_AFTER: u64 = 2;
/// Frames told apart per pair ([`PairState::on_a`], [`PairState::b_chosen`]).
const FRAMES_TOLD: usize = 8;

/// `=1`: a list of parity B of the title's frame `frame` reads copy A
/// (host texture `raw`) of a pair through a table bound in place (a slot
/// under it set to show A after the bind, or a table spanning such a slot
/// that could not be made for the list). If that frame uses B of the pair,
/// the frame is put on A instead when no recording of it chose B yet (both
/// parities on A for one frame: no flip that frame); else the pair is
/// paused for [`PAUSE_FRAMES`] frames from it (a recording of that frame
/// that chose B keeps it: counted), and demoted for good at the
/// [`PAUSES_MOST`]th pause.
pub(crate) fn slot_turned(raw: usize, frame: u64) {
    let Some(pair) = pair_of_raw(raw) else { return };
    let mut s = pair.state.lock().unwrap_or_else(|e| e.into_inner());
    if !s.uses_b(frame) {
        return;
    }
    let logged = T1D[D_LATE_SLOT].fetch_add(1, Relaxed) < ERROR_LINES;
    let at = frame as usize % FRAMES_TOLD;
    let what = if s.b_chosen[at] != frame + 1 {
        s.on_a[at] = frame + 1;
        FRAME_KEYED.fetch_max(frame, Relaxed);
        T1D[D_ON_A].fetch_add(1, Relaxed);
        "its copy A for that frame"
    } else if s.pauses + 1 < PAUSES_MOST || phase() {
        // (`=phase`: membership stays; paused again each time.)
        s.pauses = s.pauses.saturating_add(1);
        s.paused = (frame, frame + PAUSE_FRAMES);
        FRAME_KEYED.fetch_max(frame + PAUSE_FRAMES, Relaxed);
        T1D[D_PAUSED].fetch_add(1, Relaxed);
        "paused (a recording of that frame had chosen B)"
    } else {
        s.demoted = true;
        DEMOTED[0].fetch_add(1, Relaxed);
        DEMOTED[1].fetch_add(1, Relaxed);
        T1D[D_STOPPED].fetch_add(1, Relaxed);
        "demoted after its pauses"
    };
    GENERATION.fetch_add(1, Relaxed);
    if logged {
        tracing::info!(
            "frame twins: {}x{} f{} @{:#x} {what}: a table bound in place by a list of parity B of frame {frame} reads a slot that shows its copy A",
            pair.id.width,
            pair.id.height,
            pair.id.format,
            pair.id.at
        );
    }
}

/// A title texture uses a twinned texture's copy A as its own host copy.
pub(crate) fn shared_copy() {
    T1D[D_SHARED].fetch_add(1, Relaxed);
}

/// A prelude left out the carry `from` -> `to`: one of them is named in
/// the other role by another copy of the prelude, or they are one texture.
/// An error: named, counted.
pub(crate) fn prelude_conflict(from: &HostTexture, to: &HostTexture) {
    use windows::core::Interface;
    if T1D[D_CONFLICT].fetch_add(1, Relaxed) < ERROR_LINES {
        tracing::error!(
            from = format_args!("{:#x}", from.texture.as_raw() as usize),
            to = format_args!("{:#x}", to.texture.as_raw() as usize),
            "frame twins: a carry left out of a prelude: a texture in two roles (copy source and destination) or both ends one texture"
        );
    }
}

/// `barriers`, one call of a prelude: an error is named and counted if a
/// texture has two transition descs in it.
pub(crate) fn prelude_doubled(barriers: &[windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER]) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    use windows::core::Interface;
    if barriers.len() < 2 {
        return;
    }
    let raw = |b: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER| -> Option<usize> {
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            return None;
        }
        // SAFETY: a transition barrier's union member.
        let t = unsafe { &b.Anonymous.Transition };
        t.pResource.as_ref().map(|r| r.as_raw() as usize)
    };
    let mut seen: Vec<usize> = barriers.iter().filter_map(raw).collect();
    seen.sort_unstable();
    let doubled = seen.windows(2).filter(|w| w[0] == w[1]).count() as u64;
    if doubled > 0 && T1D[D_DOUBLED].fetch_add(doubled, Relaxed) < ERROR_LINES {
        tracing::error!(doubled, "frame twins: a prelude barrier call names a texture in two descs");
    }
}

/// `DARNER_FRAME_TWINS_POISON=1` (with `=1`; off by default): a copy the
/// walk leaves stale (the list writes the other one: the mask becomes that
/// one) is overwritten with a marker in that list's prelude, so a read of
/// a stale copy shows (magenta; depth 0.5, stencil 0xAA). The mask does
/// not change: the copy was stale already; a carry into it later
/// overwrites it whole.
pub(crate) fn poison_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    copies() && *ON.get_or_init(|| std::env::var("DARNER_FRAME_TWINS_POISON").is_ok_and(|v| v.trim() == "1"))
}

/// `=1` with the poison: the copies to poison in the prelude of the next
/// submission of `slot`'s recording (in the walk's order, as [`carries`]);
/// held until the list is reset.
pub(crate) fn poisons(slot: &Slot) -> Vec<Arc<HostTexture>> {
    if !copies() && !cfg!(test) {
        return Vec::new();
    }
    let poisons = slot.poisons.lock().unwrap_or_else(|e| e.into_inner()).pop_front().unwrap_or_default();
    if !poisons.is_empty() {
        slot.held.lock().unwrap_or_else(|e| e.into_inner()).extend(poisons.iter().cloned());
    }
    poisons
}

/// How a copy is poisoned.
#[derive(Clone, Copy)]
enum How {
    Target(windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC),
    Depth(windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC, bool),
    Unordered(windows::Win32::Graphics::Direct3D12::D3D12_UNORDERED_ACCESS_VIEW_DESC),
}

/// A poison planned in a prelude: the copy, the state it is tracked in
/// (which the list does not change: it uses the other copy), and how.
pub(crate) struct PoisonOp {
    copy: Arc<HostTexture>,
    state: u32,
    how: How,
}

/// The marker's colour.
const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];
/// DXGI formats that are integer (unordered access is cleared to them with
/// integers, which the poison does not do).
const INTEGER_FORMATS: [i32; 21] = [3, 4, 7, 8, 12, 14, 17, 18, 25, 30, 32, 36, 38, 42, 43, 50, 52, 57, 59, 62, 64];

/// A typed format for a view of a texture of `format` (itself if typed):
/// as a depth view (`depth`) or a colour one; `None` for a typeless format
/// with none known here.
fn typed(format: i32, depth: bool) -> Option<i32> {
    const COLOUR: [(i32, i32); 13] =
        [(1, 2), (5, 6), (9, 10), (15, 16), (23, 24), (27, 28), (33, 34), (39, 41), (48, 49), (53, 54), (60, 61), (90, 87), (92, 88)];
    const DEPTH: [(i32, i32); 4] = [(19, 20), (39, 40), (44, 45), (53, 55)];
    let typeless = |f: i32| matches!(f, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97);
    if depth {
        if matches!(format, 20 | 40 | 45 | 55) {
            return Some(format);
        }
        return DEPTH.iter().find(|p| p.0 == format).map(|p| p.1);
    }
    if !typeless(format) {
        return Some(format);
    }
    COLOUR.iter().find(|p| p.0 == format).map(|p| p.1)
}

/// The poison of `copy`, planned at its prelude (on the thread that sends,
/// in the card's order: its tracked state is true here); `None` (counted
/// by why) if it cannot be.
pub(crate) fn poison_op(copy: Arc<HostTexture>) -> Option<PoisonOp> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let not = |why: usize| {
        T1D[D_UNPOISONED + why].fetch_add(1, Relaxed);
        None
    };
    // SAFETY: a live texture.
    let d = unsafe { copy.texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 {
        return not(1);
    }
    let layers = u32::from(d.DepthOrArraySize.max(1));
    let flags = d.Flags.0;
    let (how, kind) = if flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        let Some(format) = typed(d.Format.0, true) else { return not(2) };
        let mut v = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT(format), ..Default::default() };
        if layers > 1 {
            v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
        } else {
            v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
            v.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: 0 };
        }
        (How::Depth(v, matches!(format, 20 | 45)), 1)
    } else if flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0 {
        let Some(format) = typed(d.Format.0, false) else { return not(2) };
        let mut v = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT(format), ..Default::default() };
        if layers > 1 {
            v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers, PlaneSlice: 0 };
        } else {
            v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            v.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: 0, PlaneSlice: 0 };
        }
        (How::Target(v), 0)
    } else if flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        let Some(format) = typed(d.Format.0, false) else { return not(2) };
        if INTEGER_FORMATS.contains(&format) {
            return not(4);
        }
        let mut v = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT(format), ..Default::default() };
        if layers > 1 {
            v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers, PlaneSlice: 0 };
        } else {
            v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            v.Anonymous.Texture2D = D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 };
        }
        (How::Unordered(v), 2)
    } else {
        return not(3);
    };
    T1D[D_POISONED + kind].fetch_add(1, Relaxed);
    let state = copy.state.load(Relaxed);
    Some(PoisonOp { copy, state, how })
}

/// Descriptors for the poison's unordered access clears: a ring in a heap
/// shaders see and one they do not (a clear wants both), made at first use.
struct PoisonViews {
    shader: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    cpu: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    step: u32,
    next: u32,
}

impl PoisonViews {
    /// Slots in the ring: far more than the poisons of the frames in flight.
    const SLOTS: u32 = 16384;
}

static POISON_VIEWS: Mutex<Option<PoisonViews>> = Mutex::new(None);

/// Records `op` into the prelude `list`: the copy from its tracked state to
/// the clear's, the marker, and back (its tracked state stays true). Only
/// the first level is overwritten.
///
/// # Safety
/// `list` is open; the copy is live and not used by anything in the list.
pub(crate) unsafe fn record_poison(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList, op: &PoisonOp) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    let texture = &op.copy.texture;
    let to = match op.how {
        How::Target(_) => 0x4,
        How::Depth(..) => 0x10,
        How::Unordered(_) => 0x8,
    };
    let state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
    // SAFETY: the caller's.
    unsafe {
        if op.state != to {
            crate::barstat::rb(list, &[crate::host::transition(texture, state(op.state), state(to))]);
        }
        match op.how {
            How::Target(v) => {
                let rtv = host.rtv(Some(texture), Some(&v));
                list.ClearRenderTargetView(rtv, &MAGENTA, None);
            }
            How::Depth(v, stencil) => {
                let dsv = host.dsv(texture, Some(&v));
                let flags = if stencil { D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL } else { D3D12_CLEAR_FLAG_DEPTH };
                list.ClearDepthStencilView(dsv, flags, 0.5, 0xAA, None);
            }
            How::Unordered(v) => {
                let mut views = POISON_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
                if views.is_none() {
                    let heap = |flags| {
                        host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: PoisonViews::SLOTS,
                            Flags: flags,
                            NodeMask: 0,
                        })
                    };
                    if let (Ok(shader), Ok(cpu)) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)) {
                        let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                        *views = Some(PoisonViews { shader, cpu, step, next: 0 });
                    }
                }
                if let Some(views) = views.as_mut() {
                    let offset = (views.next % PoisonViews::SLOTS) * views.step;
                    views.next = views.next.wrapping_add(1);
                    let at = |heap: &ID3D12DescriptorHeap| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + offset as usize };
                    let (shader_cpu, cpu) = (at(&views.shader), at(&views.cpu));
                    host.device.CreateUnorderedAccessView(texture, None, Some(&v), shader_cpu);
                    host.device.CreateUnorderedAccessView(texture, None, Some(&v), cpu);
                    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: views.shader.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(offset) };
                    list.SetDescriptorHeaps(&[Some(views.shader.clone())]);
                    list.ClearUnorderedAccessViewFloat(gpu, cpu, texture, &MAGENTA, &[]);
                }
            }
        }
        if op.state != to {
            crate::barstat::rb(list, &[crate::host::transition(texture, state(to), state(op.state))]);
        }
    }
}

/// Frames between checks of the sampled marks ([`marked_check`]).
const MARKS_EVERY: u64 = 32;

/// `=1` with the sampled marks: every [`MARKS_EVERY`] frames, if a program
/// that picks views was bound since the last check, the pairs whose copy A
/// a title slot shows that the marks found read within the last
/// [`MARKS_EVERY`] frames are demoted: such a read was of copy A
/// (`crate::descriptor::marked_twinned`).
fn marked_check(frame: u64, picks_at: &mut u64) {
    if !marks_on() || !frame.is_multiple_of(MARKS_EVERY) || RAWS_LIVE.load(Relaxed) == 0 {
        return;
    }
    let picks = T1C[T1C_PICKS].load(Relaxed);
    if std::mem::replace(picks_at, picks) == picks {
        return;
    }
    for raw in crate::descriptor::marked_twinned(MARKS_EVERY) {
        if let Some(pair) = pair_of_raw(raw)
            && pair.demote()
        {
            DEMOTED[0].fetch_add(1, Relaxed);
            T1C[T1C_MARKED].fetch_add(1, Relaxed);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Relaxed) < BREAK_LINES {
                tracing::info!(
                    "frame twins: demoted {}x{} f{} @{:#x}: a program picking views from the heap read its slot (sampled marks)",
                    pair.id.width,
                    pair.id.height,
                    pair.id.format,
                    pair.id.at
                );
            }
        }
    }
}
/// Pairs demoted, and of them those demoted in a recording that had chosen
/// B (its read through a heap view sees A).
static DEMOTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `=1`: a twinned texture was looked up by a host list not the title's or
/// with no list in hand (it gets copy A).
pub(crate) fn outside() {
    OUTSIDE_LOOKUPS.fetch_add(1, Relaxed);
}

/// Lookups of twinned textures with no list in hand since the last listing,
/// by call site and whether the site uses the copy (else it reads only the
/// description).
type Sites = HashMap<(&'static std::panic::Location<'static>, bool), u64>;
static SITES: Mutex<Option<Sites>> = Mutex::new(None);
/// Sites listed in the 30 s lines.
const SITES_LISTED: usize = 12;

/// `=1`: a twinned texture was looked up with no list in hand at `at`
/// (`crate::resource`'s lookups); `uses`: the site uses the copy (the
/// texture is refused there).
pub(crate) fn outside_at(at: &'static std::panic::Location<'static>, uses: bool) {
    outside();
    *SITES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry((at, uses)).or_default() += 1;
}

/// A slot of no list, for refusals made where no list is in hand.
pub(crate) fn no_slot() -> &'static Slot {
    static NO_SLOT: OnceLock<Slot> = OnceLock::new();
    NO_SLOT.get_or_init(Slot::default)
}

/// The sites' lines for `frames` frames, the most first; the count starts
/// over.
fn site_lines(frames: u64) -> Vec<String> {
    let sites = SITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut sites: Vec<_> = sites.into_iter().collect();
    sites.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    sites
        .into_iter()
        .take(SITES_LISTED)
        .map(|((at, uses), n)| {
            format!(
                "frame twins: outside lookups at {}:{} ({}) {:.1}/frame",
                at.file(),
                at.line(),
                if uses { "uses the copy: texture refused" } else { "description only" },
                n as f64 / frames.max(1) as f64
            )
        })
        .collect()
}

/// `=1`: twinned title texture `key` with pair `pair` had a described use
/// (or one in a host list not the title's) in the list of `slot`: new
/// recordings use A from now on.
pub(crate) fn demote(pair: &Pair, slot: &Slot, key: usize) {
    if pair.demote() {
        DEMOTED[0].fetch_add(1, Relaxed);
        let late = slot.chosen.lock().unwrap_or_else(|e| e.into_inner()).get(&key).is_some_and(|c| c.q == 1);
        if late {
            DEMOTED[1].fetch_add(1, Relaxed);
        }
    }
}

// --------------------------------------------------------------- the pairs

/// Pairs alive by class (E1, E2): how many and copy A's bytes; second copies
/// made and their bytes since the start; second copies the card refused.
static PAIRS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static B_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A twinned title texture: its two host copies, A (the title resource's
/// own, `crate::resource`'s `Hosted::made`) and B, and which of them hold
/// its latest content in the card's order. Held by the title resource while
/// it is twinned, and by every recording that chose one of its copies.
pub(crate) struct Pair {
    /// The title resource (its address).
    key: usize,
    a: Arc<HostTexture>,
    /// Made at the first lookup that asks for it ([`Pair::b_for`]).
    b: OnceLock<Arc<HostTexture>>,
    state: Mutex<PairState>,
    /// A bit a copy: those that hold the latest content. Changed only by
    /// [`walk`], on the thread that sends a submission, in the card's order.
    valid: AtomicU8,
    class: Class,
    bytes: u64,
    id: Ident,
    /// Its copy A is in [`RAWS`] ([`Pair::register`]).
    registered: AtomicBool,
    /// `=phase`: the title's frame in which a list last wrote B (the walk's).
    b_written: AtomicU64,
}

#[derive(Default)]
struct PairState {
    /// Every view heap slot showing copy A is known as a twinned slot
    /// ([`Pair::activate`]): recordings may choose B. Before, they use A.
    active: bool,
    /// New recordings use A.
    demoted: bool,
    /// The card refused copy B: every recording uses A.
    failed: bool,
    /// Let go by its title resource ([`Pair::done`]).
    unpaired: bool,
    /// The title's first frame whose recordings may choose B
    /// ([`ACTIVE_AFTER`] past the activation).
    active_from: u64,
    /// By frame modulo [`FRAMES_TOLD`], the frame (plus one) put on A
    /// ([`slot_turned`]), and the last frame (plus one) a recording of which
    /// chose B.
    on_a: [u64; FRAMES_TOLD],
    b_chosen: [u64; FRAMES_TOLD],
    /// Frames from, to (not with) which recordings use A ([`slot_turned`]),
    /// and the pauses so far.
    paused: (u64, u64),
    pauses: u8,
    /// `=phase`: recordings of frames before this one use A: a list after
    /// the split used B ([`STOP_FRAMES`]).
    stopped_until: u64,
}

impl PairState {
    /// Whether recordings of the title's frame `frame` may choose B.
    fn uses_b(&self, frame: u64) -> bool {
        self.active
            && !self.demoted
            && !self.failed
            && frame >= self.active_from
            && self.on_a[frame as usize % FRAMES_TOLD] != frame + 1
            && !(self.paused.0..self.paused.1).contains(&frame)
            && frame >= self.stopped_until
    }
}

impl Pair {
    /// `=phase`: a list after the split of frame `frame` used B: recordings
    /// use A of it for [`STOP_FRAMES`] frames (counted); whether that began
    /// now.
    fn stop(&self, frame: u64) -> bool {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.stopped_until > frame {
            return false;
        }
        s.stopped_until = frame + STOP_FRAMES;
        GENERATION.fetch_add(1, Relaxed);
        PH[PH_STOPPED].fetch_add(1, Relaxed);
        true
    }
}

impl Pair {
    fn new(key: usize, a: Arc<HostTexture>, class: Class, id: Ident) -> Pair {
        let bytes = a.bytes();
        let k = if class == Class::E1 { 0 } else { 2 };
        PAIRS[k].fetch_add(1, Relaxed);
        PAIRS[k + 1].fetch_add(bytes, Relaxed);
        Pair {
            key,
            a,
            b: OnceLock::new(),
            state: Mutex::new(PairState::default()),
            valid: AtomicU8::new(1),
            class,
            bytes,
            id,
            registered: AtomicBool::new(false),
            b_written: AtomicU64::new(0),
        }
    }

    /// Its copy A goes into [`RAWS`]: from now on every view heap slot set
    /// to show it is a twinned slot (the slot notes it under its lock, after
    /// this). The slots that show it already are found next
    /// (`crate::descriptor::twinned_made`), then [`Pair::activate`].
    pub(crate) fn register(self: &Arc<Self>) {
        use windows::core::Interface;
        let raw = self.a.texture.as_raw() as usize;
        let mut raws = RAWS.write().unwrap_or_else(|e| e.into_inner());
        raws.get_or_insert_with(HashMap::new).insert(raw, Arc::downgrade(self));
        RAWS_LIVE.store(raws.as_ref().map_or(0, HashMap::len), Relaxed);
        self.registered.store(true, Relaxed);
    }

    /// Out of [`RAWS`] (its slots are no twinned slots any more: their bits
    /// are taken as clear when next read). Once.
    pub(crate) fn unregister(&self) {
        use windows::core::Interface;
        if !self.registered.swap(false, Relaxed) {
            return;
        }
        let raw = self.a.texture.as_raw() as usize;
        let mut raws = RAWS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = raws.as_mut()
            && m.get(&raw).is_some_and(|w| std::ptr::eq(w.as_ptr(), self))
        {
            m.remove(&raw);
        }
        RAWS_LIVE.store(raws.as_ref().map_or(0, HashMap::len), Relaxed);
        GENERATION.fetch_add(1, Relaxed);
    }

    /// Recordings of the title's frames from [`ACTIVE_AFTER`] past this one
    /// may choose B (every slot showing A is a twinned slot,
    /// [`Pair::register`]): a table bound in place before is of a frame that
    /// uses A.
    pub(crate) fn activate(&self) {
        // (`=phase` too: a recording translated across the activation may
        // have bound tables in place over slots showing A before their bits
        // were set.)
        let from = crate::queue::presented() + 1 + ACTIVE_AFTER;
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.active = true;
            s.active_from = from;
        }
        FRAME_KEYED.fetch_max(from - 1, Relaxed);
        GENERATION.fetch_add(1, Relaxed);
    }

    /// [`Pair::b_in`] with no frame told (`=phase`: made with the pair).
    fn b_for(&self, make: impl FnOnce() -> Option<Arc<HostTexture>>) -> Option<Arc<HostTexture>> {
        self.b_in(u64::MAX, make)
    }

    /// Copy B for a recording of the title's frame `frame` (`u64::MAX`: any),
    /// made now by `make` if it is not; none before it is active, for a
    /// frame before [`PairState::active_from`], on A or paused
    /// ([`slot_turned`]), once demoted or if the card refused it. Under the
    /// state's lock, so that a demotion, a frame put on A and the pair's end
    /// ([`Pair::done`]) see every recording that took B.
    fn b_in(&self, frame: u64, make: impl FnOnce() -> Option<Arc<HostTexture>>) -> Option<Arc<HostTexture>> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !s.active || s.demoted || s.failed || (frame != u64::MAX && !s.uses_b(frame)) {
            return None;
        }
        if frame != u64::MAX {
            s.b_chosen[frame as usize % FRAMES_TOLD] = frame + 1;
        }
        if let Some(b) = self.b.get() {
            return Some(b.clone());
        }
        match make() {
            Some(b) => {
                B_MADE[0].fetch_add(1, Relaxed);
                B_MADE[1].fetch_add(b.bytes(), Relaxed);
                let _ = self.b.set(b.clone());
                Some(b)
            }
            None => {
                B_MADE[2].fetch_add(1, Relaxed);
                s.failed = true;
                GENERATION.fetch_add(1, Relaxed);
                None
            }
        }
    }

    /// Copy B if made (the card ledger touches it with A).
    pub(crate) fn b(&self) -> Option<&Arc<HostTexture>> {
        self.b.get()
    }

    /// Copy `q` (0 A, 1 B), if made.
    fn copy(&self, q: u8) -> Option<Arc<HostTexture>> {
        if q == 0 { Some(self.a.clone()) } else { self.b.get().cloned() }
    }

    /// Demotes it; whether it was not demoted before.
    fn demote(&self) -> bool {
        let first = !std::mem::replace(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()).demoted, true);
        if first {
            GENERATION.fetch_add(1, Relaxed);
        }
        first
    }

    fn demoted(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).demoted
    }

    /// Whether a demoted pair may go now, marked so: A holds the latest
    /// content and nothing but the pair holds B (no recording chose it that
    /// is not reset, no list on the card uses it, no carry reads it). From
    /// the walk.
    fn done(&self) -> bool {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !s.demoted || s.unpaired || self.valid.load(Relaxed) & 1 == 0 || self.b.get().is_some_and(|b| Arc::strong_count(b) > 1) {
            return false;
        }
        s.unpaired = true;
        true
    }

    /// The title resource's copy A.
    pub(crate) fn a(&self) -> &Arc<HostTexture> {
        &self.a
    }

    /// The title resource it twins (its address).
    pub(crate) fn key(&self) -> usize {
        self.key
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        self.unregister();
        let k = if self.class == Class::E1 { 0 } else { 2 };
        PAIRS[k].fetch_sub(1, Relaxed);
        PAIRS[k + 1].fetch_sub(self.bytes, Relaxed);
    }
}

/// Why a texture got no pair.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Refused {
    /// Released, another texture now, or twinned already.
    Gone,
    /// Used by a list not the title's (or in a way no list's copy can be
    /// told for: `crate::resource::twin_refused`).
    Described,
    /// Its copy A is of a kind that is not twinned.
    Kind,
}

thread_local! {
    /// The title's frame of the recording this thread translates now
    /// ([`late`]; 0: none).
    static LATE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// `=phase`: the state the lookup made now is for ([`wanted`]; 0: none
    /// told).
    static WANTED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While it lives, lists recorded on this thread belong to `frame`.
pub(crate) struct Late(u64);

/// This thread translates a recording the title began in its frame `frame`
/// (0: not known) until the value returned is dropped
/// (`crate::list::thin`'s `translate_on`).
pub(crate) fn late(frame: u64) -> Late {
    if !on() {
        return Late(0);
    }
    Late(LATE.replace(frame))
}

/// While it lives, a lookup on this thread is for a use in state `state`.
pub(crate) struct Wanted(u32);

/// `=phase`: the lookups made until the value returned is dropped are for
/// a use in state `state` (`crate::host::HostList::transition`): a
/// recording's first lookup of a twinned texture as a target gives it B of
/// that texture ([`copy_in`], [`as_target`]).
pub(crate) fn wanted(state: u32) -> Wanted {
    Wanted(if phase() { WANTED.replace(state) } else { 0 })
}

impl Drop for Wanted {
    fn drop(&mut self) {
        if phase() {
            WANTED.set(self.0);
        }
    }
}

impl Drop for Late {
    fn drop(&mut self) {
        if on() {
            LATE.set(self.0);
        }
    }
}

// ------------------------------------------------------ `=phase`: the split

/// The frames' splits the split in use is the median of, how many of them
/// must lie within [`SPLIT_NEAR`] lists of it for it to be stable
/// ([`phase_split`]), and how many lists before it a list must land to
/// count as surely before it ([`Place`]).
const SPLIT_FRAMES: usize = 64;
const SPLIT_STABLE_OF: usize = 56;
const SPLIT_NEAR: u16 = 4;
const SPLIT_BAND: u16 = 6;

/// Where a list landed against the stable split.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Place {
    /// At least [`SPLIT_BAND`] lists before it.
    Before,
    /// Nearer, at or before it: before it, but a texture whose B it used is
    /// not taken out of use for that.
    Band,
    After,
}

fn place_of(pos: u16, split: u16) -> Place {
    if u32::from(pos) + u32::from(SPLIT_BAND) <= u32::from(split) {
        Place::Before
    } else if pos <= split {
        Place::Band
    } else {
        Place::After
    }
}

/// The split of the frames' splits `splits` (the last [`SPLIT_FRAMES`]):
/// their median, if [`SPLIT_STABLE_OF`] of them lie within [`SPLIT_NEAR`]
/// lists of it.
fn stable_split(splits: &VecDeque<u16>) -> Option<u16> {
    if splits.len() < SPLIT_FRAMES {
        return None;
    }
    let m = median_of(splits.iter().copied())?;
    (splits.iter().filter(|&&s| s.abs_diff(m) <= SPLIT_NEAR).count() >= SPLIT_STABLE_OF).then_some(m)
}

/// `=phase`: whether the lookup made now is for a target: a render target,
/// or a depth target to write or to read as one ([`wanted`]).
fn as_target() -> bool {
    WANTED.get() & (RENDER_TARGET | DEPTH_WRITE | DEPTH_READ) != 0
}

/// The host states a target lookup is told by ([`wanted`]).
pub(crate) const RENDER_TARGET: u32 = 0x4;
pub(crate) const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

/// The stable split ([`phase_split`]): the title list, `u32::MAX` none.
static PHASE_SPLIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// `=phase`: the split while it is stable (the median of the last
/// [`SPLIT_FRAMES`] frames' splits, [`SPLIT_STABLE_OF`] of them within
/// [`SPLIT_NEAR`] lists of it; always with `DARNER_FRAME_TWINS_SPLIT`):
/// lists at or before it are the frame's early and geometry part. `None`
/// while it is not. Once `crate::passes` is ready, the frame's own split
/// from who recorded its lists: the list before its first list recorded
/// after the split (all lists are before it until that one is submitted).
pub(crate) fn phase_split() -> Option<u16> {
    if crate::passes::ready() {
        return crate::passes::split_position().map_or(Some(u16::MAX), |p| p.checked_sub(1));
    }
    u16::try_from(PHASE_SPLIT.load(Relaxed)).ok()
}

/// `=phase`: whether the last submission of host list `list` landed before
/// the split and touched every twinned texture it touched as B, with no
/// carry into A in its prelude: it may run before the previous frame's
/// lists after the split. False for anything else, and without the mode. (For the reorder
/// that reads it at submission; nothing does yet.)
#[allow(dead_code)]
pub(crate) fn phase_clean(list: &crate::host::HostList) -> bool {
    phase() && list.frame_twins.clean.load(Relaxed) == 1
}

/// `=phase` counts since the start: switch-over copies and bytes, A to B
/// carries and bytes, lists before and after the split, frames without a
/// stable split, recordings x textures given B, B to A carries before the
/// split and bytes, target lookups of twinned textures by lists before the
/// split and of them those given B, textures taken out of use, lists before
/// the split found clean ([`phase_clean`]).
static PH: [AtomicU64; PH_N] = [const { AtomicU64::new(0) }; PH_N];
const PH_N: usize = 15;
/// Target lookups of twinned textures by lists after the split.
const PH_POST_TARGETS: usize = 14;
const PH_SWITCH: usize = 0;
const PH_SWITCH_BYTES: usize = 1;
const PH_A_TO_B: usize = 2;
const PH_A_TO_B_BYTES: usize = 3;
const PH_BEFORE: usize = 4;
const PH_AFTER: usize = 5;
const PH_UNSTABLE: usize = 6;
const PH_GIVEN_B: usize = 7;
const PH_READ_CARRY: usize = 8;
const PH_READ_CARRY_BYTES: usize = 9;
const PH_PRE_TARGETS: usize = 10;
const PH_PRE_TARGETS_B: usize = 11;
const PH_STOPPED: usize = 12;
const PH_CLEAN: usize = 13;

/// `=phase`: frames a texture a list after the split used B of is kept on
/// A, and frames the readers before the split are listed every.
const STOP_FRAMES: u64 = 600;
const READERS_EVERY: u64 = 2000;

/// Uses of title textures in host lists that are not the title's.
static OUTSIDE: AtomicU64 = AtomicU64::new(0);

/// A title texture `resource` (host copy `copy`) used in host state
/// `state` by the list of `slot` (`title`: one of the title's lists),
/// from `crate::host::HostList::transition`.
pub(crate) fn texture(slot: &Slot, title: bool, resource: crate::object::This, copy: &crate::resource::HostTexture, state: u32) {
    use crate::alias_rt::Via;
    if !on() {
        return;
    }
    // (As the overlap census: a barrier changes a state and touches no
    // texel; a restoration puts one back.)
    if matches!(crate::alias_rt::current_via(), Via::Barrier | Via::Idle) || crate::alias_rt::is_restoring() {
        return;
    }
    if !title {
        OUTSIDE.fetch_add(1, Relaxed);
        return;
    }
    let whole = crate::alias_rt::current_init();
    let (read, write, _) = crate::overlap::state_use(state);
    let mut uses = slot.uses.lock().unwrap_or_else(|e| e.into_inner());
    // (With `=1` the first lookup may have taken it already, [`copy_in`].)
    if slot.guessed_at.load(Relaxed) == 0 {
        guess(slot);
    }
    uses.get_or_insert_with(|| Box::new(Uses::new())).texture(resource as usize, read, write, whole, || named(resource, copy));
}

/// Texture `resource`'s identity (no lock taken).
fn ident_of(resource: crate::object::This) -> Option<Ident> {
    let (at, desc) = crate::resource::texture_memory(resource)?;
    let (_, width, height, _, _, format) = desc.shape();
    Some(Ident { at: at as u64, width: width as u32, height, format })
}

/// Texture `resource`'s identity, bytes and facts.
fn named(resource: crate::object::This, copy: &crate::resource::HostTexture) -> (Ident, u64, Facts) {
    let tiles = copy.aliased_rt.is_some();
    let Some((at, desc)) = crate::resource::texture_memory(resource) else {
        return (Ident { at: resource as u64, ..Ident::default() }, copy.bytes(), Facts { tiles, ..Facts::default() });
    };
    let (_, width, height, _, _, format) = desc.shape();
    let flags = desc.flags();
    // (The lookups below only for what could be twinned so far.)
    let plain = flags & 7 != 0 && flags & 6 != 6 && !tiles;
    let aliased = plain && crate::resource::is_aliased(resource);
    let shared = aliased && flags & 4 == 0 && crate::resource::alias_share();
    let facts = Facts {
        flags,
        tiles,
        shared,
        texback: plain && crate::texback::wanted(resource),
        present: false,
        alias: aliased && !shared,
    };
    (Ident { at: at as u64, width: width as u32, height, format }, copy.bytes(), facts)
}

/// The use just noted of title texture `resource` wrote every texel (the
/// overlap census's whole hooks, `crate::overlap::whole`).
pub(crate) fn whole(slot: &Slot, resource: crate::object::This) {
    if !on() {
        return;
    }
    if let Some(uses) = slot.uses.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        uses.whole(resource as usize);
    }
}

/// The title's list of `slot` binds pipeline `name`.
pub(crate) fn program(slot: &Slot, name: &str) {
    if !on() {
        return;
    }
    let mut uses = slot.uses.lock().unwrap_or_else(|e| e.into_inner());
    if slot.guessed_at.load(Relaxed) == 0 {
        guess(slot);
    }
    uses.get_or_insert_with(|| Box::new(Uses::new())).program(name);
}

/// The present planes seen last (title resources).
static PLANES: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static PLANE_NEXT: AtomicUsize = AtomicUsize::new(0);

/// Title texture `resource` is presented as a plane.
pub(crate) fn plane(resource: Option<crate::object::This>) {
    let Some(resource) = resource.filter(|r| !r.is_null()) else { return };
    let key = resource as usize;
    if PLANES.iter().any(|p| p.load(Relaxed) == key) {
        return;
    }
    PLANES[PLANE_NEXT.fetch_add(1, Relaxed) % PLANES.len()].store(key, Relaxed);
}

fn is_plane(key: usize) -> bool {
    PLANES.iter().any(|p| p.load(Relaxed) == key)
}

thread_local! {
    /// The title's frame of the submission this thread sends now.
    static FRAME: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The submission this thread sends next is of the title's frame `frame`
/// (`crate::streamline::render_submit_begin`).
pub(crate) fn title_frame(frame: u64) {
    if on() {
        FRAME.set(frame);
    }
}

// ---------------------------------------------------------------- the walk

/// Why a list would carry a texture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cause {
    /// Its first use writes part of it, at the right parity.
    InPlace = 0,
    /// Its first use reads it (history), at the right parity.
    History = 1,
    /// Its parity guess was wrong.
    Miss = 2,
    /// A recording submitted again.
    Resubmitted = 3,
}

const CAUSE_NAMES: [&str; 4] = ["in-place", "history", "miss", "resubmitted"];

/// A list using copy `q` of a texture with the copies `valid` (bit per
/// parity) holding its latest content: the carry it needs, if any, and the
/// mask after it. `miss`: its parity guess was wrong; `resubmitted`: a
/// recording submitted again.
fn step(valid: &mut u8, q: u8, first: First, wrote: bool, miss: bool, resubmitted: bool) -> Option<Cause> {
    let bit = 1 << q;
    let mut carry = None;
    if *valid & bit == 0 && first != First::Whole {
        carry = Some(if resubmitted {
            Cause::Resubmitted
        } else if miss {
            Cause::Miss
        } else if first == First::PartialWrite {
            Cause::InPlace
        } else {
            Cause::History
        });
        *valid |= bit;
    }
    if wrote {
        *valid = bit;
    }
    carry
}

/// `=1`: a list using copy `q` of `pair` ([`step`] on the pair's mask): the
/// carry its prelude makes, if any, with its cause and the copy it copies
/// from (the one that held the latest content before the list).
fn carry_step(pair: &Pair, q: u8, first: First, wrote: bool, miss: bool, resubmitted: bool) -> Option<(Cause, Arc<HostTexture>)> {
    let before = pair.valid.load(Relaxed);
    let mut valid = before;
    let cause = step(&mut valid, q, first, wrote, miss, resubmitted);
    pair.valid.store(valid, Relaxed);
    // (`q` was not valid, and the mask is never empty: the other one was.)
    let from = cause.and_then(|_| pair.copy(1 - q).filter(|_| before & (1 << (1 - q)) != 0));
    match (cause, from) {
        (Some(cause), Some(from)) => Some((cause, from)),
        (Some(_), None) => {
            // Not reachable: the other copy is valid only once a list used it.
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::error!("frame twins: a carry without a copy to carry from"));
            None
        }
        _ => None,
    }
}

/// `=phase`: a list that chose `chosen` landed at `place` in frame `frame`:
/// a texture it used B of after the split is taken out of use
/// ([`Pair::stop`]: a target writer after the split); before it, its target
/// lookups are counted with those given B. Whether it touched A of a
/// twinned texture.
fn phase_landed(chosen: &HashMap<usize, Chosen>, frame: u64, place: Place) -> bool {
    let mut touched_a = false;
    for c in chosen.values() {
        let Some(pair) = &c.pair else { continue };
        match place {
            Place::After => {
                PH[PH_POST_TARGETS].fetch_add(u64::from(c.target), Relaxed);
                if c.q == 1 {
                    pair.stop(frame);
                }
            }
            Place::Before | Place::Band => {
                if c.target {
                    PH[PH_PRE_TARGETS].fetch_add(1, Relaxed);
                    PH[PH_PRE_TARGETS_B].fetch_add(u64::from(c.q == 1), Relaxed);
                }
                touched_a |= c.q == 0;
            }
        }
    }
    touched_a
}

/// `=phase`: the switch-over carries of `pairs` in frame `frame`
/// ([`Sim::switch_over`]): B to A for each whose B a list of this frame
/// wrote and whose A is stale; both hold it then. A pair on A for the frame
/// (a fall-back frame: nothing wrote B) has none.
fn switch_over_of(pairs: &[Arc<Pair>], frame: u64) -> Vec<Carry> {
    let mut out = Vec::new();
    for pair in pairs {
        let valid = pair.valid.load(Relaxed);
        if pair.b_written.load(Relaxed) != frame || valid & 1 != 0 {
            continue;
        }
        let Some(b) = pair.copy(1) else { continue };
        pair.valid.store(valid | 1, Relaxed);
        PH[PH_SWITCH].fetch_add(1, Relaxed);
        PH[PH_SWITCH_BYTES].fetch_add(pair.bytes, Relaxed);
        out.push(Carry { from: b, to: pair.a.clone() });
    }
    out
}

/// Why a list's parity guess was wrong.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MissCause {
    /// Guessed at a present count before the submission's frame's.
    BeforePresent = 0,
    /// A recording submitted again.
    Twice = 1,
    /// Guessed after it (the line sends a frame's lists late).
    Later = 2,
}

const MISS_NAMES: [&str; 3] = ["recorded before present", "submitted twice", "recorded later"];

/// A list guessed `guess` at present count `guessed_at` (plus one; 0 none)
/// and submitted in frame `frame`: whether that is a miss, and why.
fn miss(guess: u8, guessed_at: u64, frame: u64, resubmitted: bool) -> Option<MissCause> {
    if guessed_at == 0 || u64::from(guess) == frame & 1 {
        return None;
    }
    Some(if resubmitted {
        MissCause::Twice
    } else if guessed_at < frame {
        MissCause::BeforePresent
    } else {
        MissCause::Later
    })
}

/// A texture in one frame: its first use in submission order, the first
/// list position that writes it and the last that reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FrameUse {
    frame: u64,
    first: First,
    first_write: u16,
    last_read: u16,
}

/// What a texture is to the learner.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    E1,
    E2,
    Neither,
}

/// The class of a texture of `bytes` with first uses `ring`.
fn class(ring: &VecDeque<FrameUse>, bytes: u64) -> Class {
    if ring.is_empty() {
        Class::Neither
    } else if ring.iter().all(|f| f.first == First::Whole) {
        Class::E1
    } else if bytes <= E2_MOST && ring.iter().all(|f| f.first == First::PartialWrite) {
        Class::E2
    } else {
        Class::Neither
    }
}

/// A texture's frame use in list `pos` of `frame`, its first use there
/// `first`, written or read.
fn learn(ring: &mut VecDeque<FrameUse>, frame: u64, pos: u16, first: First, wrote: bool, read: bool) {
    match ring.back_mut() {
        Some(f) if f.frame >= frame => {
            if f.first_write == NONE && wrote {
                f.first_write = pos;
            }
            if read {
                f.last_read = pos;
            }
        }
        _ => {
            if ring.len() == W {
                ring.pop_front();
            }
            ring.push_back(FrameUse {
                frame,
                first,
                first_write: if wrote { pos } else { NONE },
                last_read: if read { pos } else { NONE },
            });
        }
    }
}

/// A texture the learner keeps.
struct Tex {
    id: Ident,
    bytes: u64,
    kind: Kind,
    /// Copies holding its latest content, a bit per parity.
    valid: u8,
    ring: VecDeque<FrameUse>,
    last_frame: u64,
    breaks: u32,
    /// The program at the first use of its latest frame.
    first_prog: Box<str>,
    /// `=1`: its pair, while it has one.
    pair: Weak<Pair>,
    /// `=1`: used through a heap view or by a list not the title's: never
    /// twinned (again).
    described: bool,
    /// `=1`: refused a pair for its kind.
    refused: bool,
}

impl Tex {
    fn new(id: Ident, bytes: u64, kind: Kind, frame: u64, first_prog: &str) -> Tex {
        Tex {
            id,
            bytes,
            kind,
            valid: 1,
            ring: VecDeque::new(),
            last_frame: frame,
            breaks: 0,
            first_prog: first_prog.into(),
            pair: Weak::new(),
            described: false,
            refused: false,
        }
    }
}

/// Counts since the last summary line.
#[derive(Default, Clone)]
struct Window {
    frames: u64,
    lists: [u64; 2],
    misses: [u64; 3],
    unguessed: u64,
    carries: [u64; 4],
    carry_bytes: [u64; 4],
    breaks: u64,
    /// Filled textures used, with their bytes.
    filled: HashMap<usize, u64>,
    /// Draws at or before the split in use, and all draws, of the frames
    /// ended ([`Sim::frame_done`]).
    split_draws: (u64, u64),
    /// The first frame counted.
    since: u64,
}

struct Sim {
    textures: HashMap<usize, Tex>,
    frame: u64,
    pos: u32,
    lists_a_frame: VecDeque<u32>,
    window: Window,
    breaks: u64,
    by_lead: HashMap<Box<str>, u32>,
    dropped: u64,
    outside_at: u64,
    summary_at: std::time::Instant,
    listing_at: std::time::Instant,
    /// `=1`: the frame pairs were last made in ([`Sim::promote`]).
    promoted_at: u64,
    /// `=1`: the counters of [`SOURCES`], [`OUTSIDE_LOOKUPS`] and
    /// [`DEMOTED`] at the last summary.
    real_at: [u64; 6],
    /// `=1`: [`T1C`] at the last summary, and `crate::shadow::changes`.
    t1c_at: [u64; 6],
    buffers_at: u64,
    /// `=1`: the count of picks at the last check of the marks
    /// ([`marked_check`]).
    picks_at: u64,
    /// `=1` with the poison: the copies [`Sim::real`] found left stale by
    /// the list just walked (taken by [`walk`]).
    poisons: Vec<Arc<HostTexture>>,
    /// Tests: poison without the switch.
    poison_for_test: bool,
    /// The title-list positions of the frame ([`Sim::next_list`]), shared
    /// with `crate::host::q2::beside`'s count.
    ords: crate::host::q2::beside::Ordinals,
    /// The frame's draws by title list so far.
    draws: Vec<u32>,
    /// The last [`W`] frames' splits ([`split_of`]).
    splits: VecDeque<u16>,
    /// [`T1D`] at the last summary.
    t1d_at: [u64; T1D_N],
    /// Frames since the last listing.
    listing_frames: u64,
    /// The position of the list last taken ([`Sim::next_list`]).
    last_pos: u16,
    /// `=phase`: the split as last seen and the frame it became so; the
    /// frame whose switch-over was made ([`Sim::switch_over`]); [`PH`] at the
    /// last summary.
    splits64: VecDeque<u16>,
    switched: u64,
    ph_at: [u64; PH_N],
    /// `=phase`: where the list walked now landed ([`Sim::real`]); by
    /// texture, the B to A carries into lists before the split since the
    /// last listing of their readers (count, the programs at their first
    /// use), and the frame of that listing.
    place_now: Option<Place>,
    readers: HashMap<usize, (u64, HashSet<Box<str>>)>,
    readers_at: u64,
}

impl Sim {
    fn new() -> Sim {
        let now = std::time::Instant::now();
        Sim {
            textures: HashMap::new(),
            frame: 0,
            pos: 0,
            lists_a_frame: VecDeque::new(),
            window: Window::default(),
            breaks: 0,
            by_lead: HashMap::new(),
            dropped: 0,
            outside_at: 0,
            summary_at: now,
            listing_at: now,
            promoted_at: 0,
            real_at: [0; 6],
            t1c_at: [0; 6],
            buffers_at: 0,
            picks_at: 0,
            poisons: Vec::new(),
            poison_for_test: false,
            ords: Default::default(),
            draws: Vec::new(),
            splits: VecDeque::new(),
            t1d_at: [0; T1D_N],
            listing_frames: 0,
            last_pos: 0,
            splits64: VecDeque::new(),
            switched: 0,
            ph_at: [0; PH_N],
            place_now: None,
            readers: HashMap::new(),
            readers_at: 0,
        }
    }

    /// The next title list part of `frame`, with the title's `draws`
    /// recorded into it; `continued`: it goes on the recording of the part
    /// before it (a cut). Its position: the title list's ordinal in the frame
    /// (`crate::host::q2::beside::Ordinals`: the parts of one recording
    /// share it).
    fn next_list(&mut self, frame: u64, draws: u32, continued: bool) -> u16 {
        if frame > self.frame {
            if self.frame != 0 {
                if self.lists_a_frame.len() == W {
                    self.lists_a_frame.pop_front();
                }
                self.lists_a_frame.push_back(self.pos);
                self.frame_done();
            }
            if self.window.frames == 0 {
                self.window.since = frame;
            }
            self.window.frames += 1;
            self.listing_frames += 1;
            self.frame = frame;
            self.pos = 0;
            if frame.is_multiple_of(64) {
                self.textures.retain(|_, t| t.last_frame + FORGET_AFTER >= frame);
            }
        }
        let pos = self.ords.take(frame, continued);
        self.last_pos = pos;
        self.pos = self.pos.max(u32::from(pos) + 1);
        let at = usize::from(pos);
        if self.draws.len() <= at {
            self.draws.resize(at + 1, 0);
        }
        self.draws[at] = self.draws[at].saturating_add(draws);
        pos
    }

    /// The frame just ended: its split ([`split_of`]) is learned, and the
    /// share of its draws before the split in use is counted.
    fn frame_done(&mut self) {
        let draws = std::mem::take(&mut self.draws);
        if let Some(g) = crate::host::q2::beside::share_end(&draws, twins_share()) {
            if self.splits.len() == W {
                self.splits.pop_front();
            }
            self.splits.push_back(g);
            if self.splits64.len() == SPLIT_FRAMES {
                self.splits64.pop_front();
            }
            self.splits64.push_back(g);
        }
        if let Some(split) = self.split() {
            let total: u64 = draws.iter().map(|&d| u64::from(d)).sum();
            let before: u64 = draws.iter().take(usize::from(split) + 1).map(|&d| u64::from(d)).sum();
            self.window.split_draws.0 += before;
            self.window.split_draws.1 += total;
        }
        // `=phase`: the split in use, if stable ([`phase_split`]).
        let stable = split_fixed().or_else(|| stable_split(&self.splits64));
        PHASE_SPLIT.store(stable.map_or(u32::MAX, u32::from), Relaxed);
        if phase() && stable.is_none() {
            PH[PH_UNSTABLE].fetch_add(1, Relaxed);
        }
    }

    /// `=phase`: once in [`READERS_EVERY`] frames, the twinned textures B was
    /// carried to A for more than once a frame in lists before the split
    /// (readers through tables), the most first, with their size and the
    /// programs at those lists' first use of them.
    fn readers_listing(&mut self, frame: u64) {
        if frame < self.readers_at + READERS_EVERY {
            return;
        }
        let frames = frame - self.readers_at;
        self.readers_at = frame;
        let readers = std::mem::take(&mut self.readers);
        let mut top: Vec<_> = readers.into_iter().filter(|(_, (n, _))| *n > frames).collect();
        top.sort_unstable_by(|a, b| b.1.0.cmp(&a.1.0));
        for (key, (n, progs)) in top.into_iter().take(8) {
            let (id, bytes) = self.textures.get(&key).map_or((Ident::default(), 0), |t| (t.id, t.bytes));
            let mut progs: Vec<&str> = progs.iter().map(|p| &**p).collect();
            progs.sort_unstable();
            tracing::info!(
                "frame twins (phase): read before the split {}x{} f{} @{:#x} {:.1} MB: B to A {:.2}/frame; programs [{}]",
                id.width,
                id.height,
                id.format,
                id.at,
                mb(bytes),
                n as f64 / frames.max(1) as f64,
                progs.join("], [")
            );
        }
    }

    /// `=phase`: the frame's first list after the split, in the card's order
    /// (once a frame): the carries of its prelude that copy B to A for every
    /// pair whose B a list of this frame wrote and A does not hold, eagerly,
    /// all at that one point (the next frame's lists before the split could
    /// overwrite B before a carry at A's first use).
    fn switch_over(&mut self, frame: u64) -> Vec<Carry> {
        if self.switched == frame {
            return Vec::new();
        }
        self.switched = frame;
        let pairs: Vec<Arc<Pair>> = RAWS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|m| m.values().filter_map(Weak::upgrade).collect())
            .unwrap_or_default();
        switch_over_of(&pairs, frame)
    }

    /// The split in use: the last title list of a frame's early and
    /// geometry part (`DARNER_FRAME_TWINS_SPLIT`, else the median of the
    /// last [`W`] frames' once [`SPLIT_FIRST`] are learned).
    fn split(&self) -> Option<u16> {
        split_fixed().or_else(|| (self.splits.len() >= SPLIT_FIRST).then(|| median_of(self.splits.iter().copied())).flatten())
    }

    /// Whether texture `t` crosses the split: its median first write is at
    /// or before it and its median last read after it, over its frames.
    /// Always with `DARNER_FRAME_TWINS_ALL=1`.
    fn crosses(&self, t: &Tex) -> bool {
        if all_eligible() {
            return true;
        }
        let Some(split) = self.split() else { return false };
        crosses_split(&t.ring, split)
    }

    /// One title list as submitted: its guess, frame and uses; `simulate`:
    /// the carries of virtual copies counted (`=check`), else learned only
    /// (`=1` counts its real ones, [`Sim::real`]).
    #[cfg(test)]
    fn list(&mut self, guess: u8, guessed_at: u64, frame: u64, resubmitted: bool, uses: Option<&Uses>, simulate: bool) {
        self.list_part((0, false), guess, guessed_at, frame, resubmitted, uses, simulate);
    }

    /// [`Sim::list`] of a part with the title's draws recorded into it and
    /// whether it goes on the recording before it (`part`).
    #[allow(clippy::too_many_arguments)]
    fn list_part(&mut self, part: (u32, bool), guess: u8, guessed_at: u64, frame: u64, resubmitted: bool, uses: Option<&Uses>, simulate: bool) {
        let pos = self.next_list(frame, part.0, part.1);
        let missed = miss(guess, guessed_at, frame, resubmitted);
        if guessed_at == 0 {
            self.window.unguessed += 1;
        }
        // (A list without a guess would take the frame's copy.)
        let q = if guessed_at == 0 { (frame & 1) as u8 } else { guess };
        self.window.lists[usize::from(q)] += 1;
        if let Some(m) = missed {
            self.window.misses[m as usize] += 1;
        }
        let Some(uses) = uses else { return };
        let lead = uses.progs.first().map_or("(no pipeline)", |p| p);
        for (&key, u) in &uses.textures {
            let facts = Facts { present: is_plane(key), ..u.facts };
            let kind = kind_of(&facts);
            if kind == Kind::Filled {
                self.window.filled.insert(key, u.bytes);
                continue;
            }
            if !self.textures.contains_key(&key) && self.textures.len() >= LEARNER_MOST {
                self.dropped += 1;
                continue;
            }
            let prog = uses.name(u.prog);
            let t = self.textures.entry(key).or_insert_with(|| Tex::new(u.id, u.bytes, kind, frame, prog));
            if t.id != u.id {
                // (Another texture at a released one's address.)
                *t = Tex::new(u.id, u.bytes, kind, frame, prog);
            }
            t.kind = kind;
            t.bytes = u.bytes;
            t.last_frame = t.last_frame.max(frame);
            let was = class(&t.ring, t.bytes);
            if t.ring.back().is_none_or(|f| f.frame < frame) && *t.first_prog != *prog {
                t.first_prog = prog.into();
            }
            learn(&mut t.ring, frame, pos, u.first, u.wrote, u.read);
            if kind != Kind::Twinnable || !simulate {
                continue;
            }
            let Some(cause) = step(&mut t.valid, q, u.first, u.wrote, missed.is_some(), resubmitted) else { continue };
            self.window.carries[cause as usize] += 1;
            self.window.carry_bytes[cause as usize] += t.bytes;
            if was == Class::E1 {
                t.breaks += 1;
                self.window.breaks += 1;
                self.breaks += 1;
                *self.by_lead.entry(lead.into()).or_default() += 1;
                if self.breaks <= BREAK_LINES {
                    tracing::info!(
                        "frame twins: break {}x{} f{} @{:#x} first use {} list {}/{} lead [{}] carry {:.1}",
                        t.id.width,
                        t.id.height,
                        t.id.format,
                        t.id.at,
                        u.first.name(),
                        frame,
                        pos,
                        lead,
                        mb(t.bytes)
                    );
                }
            }
        }
    }

    /// `=1`: one title list as submitted, in the card's order: for each
    /// twinned copy it uses (`chosen`) the pair's mask, and the carries its
    /// prelude makes. Breaks (carries of E1 textures) are counted; demoted
    /// pairs whose B nothing holds any more go.
    #[allow(clippy::too_many_arguments)]
    fn real(
        &mut self,
        guess: u8,
        guessed_at: u64,
        frame: u64,
        resubmitted: bool,
        uses: Option<&Uses>,
        chosen: &HashMap<usize, Chosen>,
    ) -> Vec<Carry> {
        let Some(uses) = uses else { return Vec::new() };
        // (`=phase`: a copy is no guess of the frame's parity.)
        let missed = !phase() && frame != 0 && miss(guess, guessed_at, frame, resubmitted).is_some();
        let lead = uses.progs.first().map_or("(no pipeline)", |p| p);
        let pos = self.pos.saturating_sub(1);
        let mut out = Vec::new();
        for (&key, u) in &uses.textures {
            let Some(c) = chosen.get(&key) else { continue };
            // (Chosen before the texture was paired: A, of the pair it has
            // now. Only the texture's own pair: a host copy another title
            // texture shares (`DARNER_ALIAS_SHARE`) names the other's pair,
            // and taken for it, a list using both textures carried A into B
            // and B into A in one prelude: run `tw2-dbg2`, the debug
            // layer's copy and barrier errors.)
            let Some(pair) = c
                .pair
                .clone()
                .or_else(|| c.copy.twin_of.lock().unwrap_or_else(|e| e.into_inner()).upgrade())
                .filter(|p| p.key == key)
            else {
                continue;
            };
            let before = pair.valid.load(Relaxed);
            let carry = carry_step(&pair, c.q, u.first, u.wrote, missed, resubmitted);
            if c.q == 1 && u.wrote {
                pair.b_written.store(frame, Relaxed);
            }
            if phase() && carry.is_some() {
                if c.q == 1 {
                    PH[PH_A_TO_B].fetch_add(1, Relaxed);
                    PH[PH_A_TO_B_BYTES].fetch_add(pair.bytes, Relaxed);
                } else if self.place_now.is_some_and(|p| p != Place::After) {
                    // (A reader before the split: B to A.)
                    PH[PH_READ_CARRY].fetch_add(1, Relaxed);
                    PH[PH_READ_CARRY_BYTES].fetch_add(pair.bytes, Relaxed);
                    let r = self.readers.entry(key).or_default();
                    r.0 += 1;
                    if r.1.len() < 8 {
                        r.1.insert(uses.name(u.prog).into());
                    }
                }
            }
            // `DARNER_FRAME_TWINS_POISON=1`: the other copy left stale by this
            // list's write, poisoned in its prelude after the carry.
            let other = 1 - c.q;
            if (poison_on() || self.poison_for_test)
                && before & (1 << other) != 0
                && pair.valid.load(Relaxed) & (1 << other) == 0
            {
                match pair.copy(other) {
                    Some(copy) => self.poisons.push(copy),
                    None => {
                        T1D[D_UNPOISONED].fetch_add(1, Relaxed);
                    }
                }
            }
            if let Some((cause, from)) = carry {
                self.window.carries[cause as usize] += 1;
                self.window.carry_bytes[cause as usize] += pair.bytes;
                out.push(Carry { from, to: c.copy.clone() });
                if pair.class == Class::E1 {
                    self.window.breaks += 1;
                    self.breaks += 1;
                    *self.by_lead.entry(lead.into()).or_default() += 1;
                    if self.breaks <= BREAK_LINES {
                        tracing::info!(
                            "frame twins: break {}x{} f{} @{:#x} first use {} list {}/{} lead [{}] carry {:.1}",
                            pair.id.width,
                            pair.id.height,
                            pair.id.format,
                            pair.id.at,
                            u.first.name(),
                            frame,
                            pos,
                            lead,
                            mb(pair.bytes)
                        );
                    }
                }
            }
            if pair.demoted() {
                if let Some(t) = self.textures.get_mut(&key) {
                    t.described = true;
                }
                if pair.done() {
                    crate::resource::unpair(pair.key, &pair);
                }
            }
        }
        out
    }

    /// `=1`: pairs for the textures that qualify now (E1 or E2 over [`W`]
    /// frames, twinnable, never described), the largest first while the
    /// budget holds; every 16 frames.
    fn promote(&mut self, frame: u64) {
        if frame < self.promoted_at + 16 {
            return;
        }
        self.promoted_at = frame;
        // Pairs whose texture's frames stopped crossing the split: demoted
        // (they go as any demoted pair, [`Sim::real`]). `=phase`: kept (a
        // pair whose texture is not used costs memory only).
        if let Some(split) = self.split().filter(|_| !all_eligible() && !phase()) {
            for t in self.textures.values() {
                let Some(pair) = t.pair.upgrade() else { continue };
                let crossed = t.ring.iter().rev().find(|f| frame_crosses(f, split)).map_or(0, |f| f.frame);
                if crossed + UNCROSSED_FRAMES < frame && pair.demote() {
                    DEMOTED[0].fetch_add(1, Relaxed);
                    T1D[D_UNCROSSED].fetch_add(1, Relaxed);
                }
            }
        }
        let live = PAIRS[1].load(Relaxed) + PAIRS[3].load(Relaxed);
        let mut room = budget_bytes().saturating_sub(live);
        let mut candidates: Vec<(u64, usize, Class)> = self
            .textures
            .iter()
            .filter(|(_, t)| {
                t.kind == Kind::Twinnable
                    && !t.described
                    && !t.refused
                    && t.ring.len() == W
                    && t.last_frame + 2 >= frame
                    && t.pair.strong_count() == 0
                    && self.crosses(t)
            })
            .filter_map(|(&key, t)| match class(&t.ring, t.bytes) {
                Class::Neither => None,
                c => Some((t.bytes, key, c)),
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        // (Made inactive; active once the view heaps' slots showing their
        // copies A are known, below, all in one pass over the slots.)
        let mut made_now: Vec<Arc<Pair>> = Vec::new();
        for (bytes, key, class) in candidates {
            if bytes > room {
                continue;
            }
            let id = self.textures[&key].id;
            let made = crate::resource::make_pair(key, |this, a| {
                // (Under the table's lock: `this` lives. The same texture
                // the learner knows, not another at its address.)
                (ident_of(this) == Some(id)).then(|| Arc::new(Pair::new(key, a.clone(), class, id)))
            });
            let t = self.textures.get_mut(&key).expect("a candidate");
            match made {
                Ok(pair) => {
                    room -= bytes;
                    t.pair = Arc::downgrade(&pair);
                    pair.register();
                    made_now.push(pair.clone());
                    static MADE: AtomicU64 = AtomicU64::new(0);
                    if MADE.fetch_add(1, Relaxed) < LIST_LINES as u64 {
                        tracing::info!(
                            "frame twins: twinned {:?} {}x{} format {} @{:#x} {:.1} MB",
                            class,
                            id.width,
                            id.height,
                            id.format,
                            id.at,
                            mb(bytes)
                        );
                    }
                }
                Err(Refused::Described) => t.described = true,
                Err(Refused::Kind) => t.refused = true,
                Err(Refused::Gone) => {}
            }
        }
        if made_now.is_empty() {
            return;
        }
        // (Registered first: a slot set to show one of them from then on
        // notes it itself; this pass finds the slots that showed it before.)
        use windows::core::Interface;
        let raws: HashSet<usize> = made_now.iter().map(|p| p.a.texture.as_raw() as usize).collect();
        crate::descriptor::twinned_made(&raws);
        for pair in made_now {
            pair.activate();
            // (`=phase`: B made now, not at the first target lookup inside a
            // list's translation.)
            if phase() {
                let _ = pair.b_for(|| crate::resource::twin_b(pair.key as crate::object::This, &pair.a));
            }
        }
    }

    /// The summary of the window, which starts over.
    fn summary(&mut self) -> Summary {
        let w = std::mem::take(&mut self.window);
        let outside = OUTSIDE.load(Relaxed);
        let mut s = Summary {
            frames: w.frames,
            lists: w.lists,
            misses: w.misses,
            unguessed: w.unguessed,
            carries: w.carries,
            carry_bytes: w.carry_bytes,
            breaks: w.breaks,
            breaks_total: self.breaks,
            outside: outside - std::mem::replace(&mut self.outside_at, outside),
            dropped: self.dropped,
            ..Summary::default()
        };
        if copies() {
            let now = [
                SOURCES[0].load(Relaxed),
                SOURCES[1].load(Relaxed),
                SOURCES[2].load(Relaxed),
                OUTSIDE_LOOKUPS.load(Relaxed),
                DEMOTED[0].load(Relaxed),
                DEMOTED[1].load(Relaxed),
            ];
            let mut since = [0; 6];
            for (k, v) in now.iter().enumerate() {
                since[k] = v - self.real_at[k];
            }
            self.real_at = now;
            let t1c_now = T1C.each_ref().map(|c| c.load(Relaxed));
            let t1c = std::array::from_fn(|k| t1c_now[k] - self.t1c_at[k]);
            self.t1c_at = t1c_now;
            let buffers_now = crate::shadow::changes();
            let buffer_moves = buffers_now.saturating_sub(std::mem::replace(&mut self.buffers_at, buffers_now));
            let t1d_now = T1D.each_ref().map(|c| c.load(Relaxed));
            let t1d = std::array::from_fn(|k| t1d_now[k] - self.t1d_at[k]);
            self.t1d_at = t1d_now;
            let (before, all) = w.split_draws;
            let ph_now = PH.each_ref().map(|c| c.load(Relaxed));
            let ph: [u64; PH_N] = std::array::from_fn(|k| ph_now[k] - self.ph_at[k]);
            self.ph_at = ph_now;
            let phase_line = phase().then(|| PhaseLine { ph, split: phase_split() });
            s.on = Some(On {
                t1c,
                t1d,
                buffer_moves,
                phase: phase_line,
                split: self.split().map(|g| (g, if all == 0 { 0.0 } else { before as f64 * 100.0 / all as f64 })),
                poison: poison_on(),
                pairs: [(PAIRS[0].load(Relaxed), PAIRS[1].load(Relaxed)), (PAIRS[2].load(Relaxed), PAIRS[3].load(Relaxed))],
                b_made: (B_MADE[0].load(Relaxed), B_MADE[1].load(Relaxed)),
                b_refused: B_MADE[2].load(Relaxed),
                sources: [since[0], since[1]],
                flipped: since[2],
                outside: since[3],
                demoted: (since[4], since[5], now[4]),
                described: self.textures.values().filter(|t| t.kind == Kind::Twinnable && t.described).fold((0, 0), |(n, b), t| (n + 1, b + t.bytes)),
            });
        }
        s.refused[Kind::Filled as usize] = (w.filled.len() as u64, w.filled.values().sum());
        let mut candidates: Vec<u64> = Vec::new();
        for t in self.textures.values().filter(|t| t.last_frame >= w.since) {
            if t.kind != Kind::Twinnable {
                let r = &mut s.refused[t.kind as usize];
                *r = (r.0 + 1, r.1 + t.bytes);
                continue;
            }
            match class(&t.ring, t.bytes) {
                Class::E1 => s.e1 = (s.e1.0 + 1, s.e1.1 + t.bytes),
                Class::E2 => s.e2 = (s.e2.0 + 1, s.e2.1 + t.bytes),
                Class::Neither => continue,
            }
            // (`=1`: one described is no candidate; its count is its own.)
            if !(copies() && t.described) {
                candidates.push(t.bytes);
            }
        }
        // (The largest first, while the budget holds.)
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        let mut room = budget_bytes();
        for bytes in candidates {
            if bytes <= room {
                room -= bytes;
            } else {
                s.cap = (s.cap.0 + 1, s.cap.1 + bytes);
            }
        }
        s
    }

    /// The listing: candidates and GPU-written textures refused by kind.
    fn listing(&self) -> Vec<String> {
        let median = |mut v: Vec<u16>| -> String {
            if v.is_empty() {
                return "-".into();
            }
            v.sort_unstable();
            v[v.len() / 2].to_string()
        };
        let lists = median(self.lists_a_frame.iter().map(|&n| n.min(u32::from(NONE) - 1) as u16).collect());
        let mut shown: Vec<(&Tex, &str)> = self
            .textures
            .values()
            .filter_map(|t| {
                if t.kind != Kind::Twinnable {
                    return Some((t, KIND_NAMES[t.kind as usize]));
                }
                match class(&t.ring, t.bytes) {
                    Class::E1 => Some((t, "E1")),
                    Class::E2 => Some((t, "E2")),
                    Class::Neither => None,
                }
            })
            .collect();
        shown.sort_unstable_by(|a, b| b.0.bytes.cmp(&a.0.bytes));
        let mut out: Vec<String> = shown
            .into_iter()
            .take(LIST_LINES)
            .map(|(t, what)| {
                let mut most = (First::Read, 0);
                for f in [First::Whole, First::PartialWrite, First::Read] {
                    let n = t.ring.iter().filter(|u| u.first == f).count();
                    if n > most.1 {
                        most = (f, n);
                    }
                }
                let first_write = median(t.ring.iter().map(|u| u.first_write).filter(|&p| p != NONE).collect());
                let last_read = median(t.ring.iter().map(|u| u.last_read).filter(|&p| p != NONE).collect());
                texture_line(what, &t.id, t.bytes, most.0, most.1, t.ring.len(), &first_write, &last_read, &lists, &t.first_prog, t.breaks)
            })
            .collect();
        if !self.by_lead.is_empty() {
            let mut leads: Vec<(&str, u32)> = self.by_lead.iter().map(|(p, n)| (&**p, *n)).collect();
            leads.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let text: Vec<String> = leads.iter().take(8).map(|(p, n)| format!("[{p}] {n}")).collect();
            out.push(format!("frame twins: breaks by lead program: {}", text.join(", ")));
        }
        out
    }
}

/// Bytes in MiB.
fn mb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

#[allow(clippy::too_many_arguments)]
fn texture_line(
    what: &str,
    id: &Ident,
    bytes: u64,
    first: First,
    n: usize,
    frames: usize,
    first_write: &str,
    last_read: &str,
    lists: &str,
    prog: &str,
    breaks: u32,
) -> String {
    format!(
        "frame twins: texture {what} {}x{} format {} @{:#x} {:.1} MB; first use {} in {n} of {frames} frames; first write at list {first_write}, last read at list {last_read} of {lists}; first program [{prog}]; breaks {breaks}",
        id.width,
        id.height,
        id.format,
        id.at,
        mb(bytes),
        first.name()
    )
}

/// What the summary line says.
#[derive(Default, Clone, PartialEq, Debug)]
struct Summary {
    e1: (u64, u64),
    e2: (u64, u64),
    cap: (u64, u64),
    frames: u64,
    lists: [u64; 2],
    misses: [u64; 3],
    unguessed: u64,
    carries: [u64; 4],
    carry_bytes: [u64; 4],
    breaks: u64,
    breaks_total: u64,
    outside: u64,
    /// By [`Kind`] (count, bytes); the first is unused.
    refused: [(u64, u64); KINDS],
    dropped: u64,
    /// `=1`: what the real copies did.
    on: Option<On>,
}

/// `=1`: the summary's own part.
#[derive(Default, Clone, PartialEq, Debug)]
struct On {
    /// Pairs alive (E1, E2): count, bytes.
    pairs: [(u64, u64); 2],
    /// Second copies made since the start, and their bytes.
    b_made: (u64, u64),
    b_refused: u64,
    /// Recordings whose parity came from the recording's frame, from the
    /// present count.
    sources: [u64; 2],
    /// Recordings given the other parity (`DARNER_FRAME_TWINS_FLIP`).
    flipped: u64,
    /// Lookups of twinned textures from lists not the title's or with none.
    outside: u64,
    /// Demotions in the window, of them after a recording chose B, since
    /// the start.
    demoted: (u64, u64, u64),
    /// Twinnable textures refused for a list not the title's.
    described: (u64, u64),
    /// In the window ([`T1C`]): tables made for a list because they span a
    /// twinned slot, entries made from copy B, binds of programs picking
    /// views from the whole heap, pairs demoted for a picked read, kept
    /// tables reused, kept tables found changed.
    t1c: [u64; 6],
    /// Moves of the buffer copies' serial (`crate::shadow::changes`) in the
    /// window: each makes a kept table with a buffer's entry again.
    buffer_moves: u64,
    /// The split in use and the percent of the window's draws at or before
    /// it (`None`: not learned yet).
    split: Option<(u16, f64)>,
    /// In the window ([`T1D`]).
    t1d: [u64; T1D_N],
    /// Whether the poison is on.
    poison: bool,
    /// `=phase`: its part.
    phase: Option<PhaseLine>,
}

/// `=phase`: the summary's part of it.
#[derive(Default, Clone, PartialEq, Debug)]
struct PhaseLine {
    /// [`PH`] in the window.
    ph: [u64; PH_N],
    /// The stable split.
    split: Option<u16>,
}

impl Summary {
    fn text(&self) -> String {
        if let Some(on) = &self.on {
            return self.text_on(on);
        }
        let per = |n: u64| n as f64 / self.frames.max(1) as f64;
        let misses: u64 = self.misses.iter().sum();
        let carries: u64 = self.carries.iter().sum();
        let carry_bytes: u64 = self.carry_bytes.iter().sum();
        let miss_parts: Vec<String> = MISS_NAMES.iter().zip(self.misses).map(|(n, v)| format!("{n} {:.1}", per(v))).collect();
        let carry_parts: Vec<String> = CAUSE_NAMES.iter().zip(self.carries).map(|(n, v)| format!("{n} {:.1}", per(v))).collect();
        let refused: Vec<String> = (1..KINDS)
            .map(|k| format!("{} {} ({:.1} MB)", KIND_NAMES[k], self.refused[k].0, mb(self.refused[k].1)))
            .chain(std::iter::once(format!("cap {} ({:.1} MB)", self.cap.0, mb(self.cap.1))))
            .collect();
        format!(
            "frame twins (check): would-be twins {} ({:.1} MB; E1 {} {:.1} MB, E2 {} {:.1} MB); lists A {:.1} B {:.1}/frame; \
             parity misses {:.1}/frame ({}; unguessed {:.1}); carries {:.1}/frame {:.1} MB ({}); breaks {} ({} in all); \
             outside lookups {:.1}/frame (host lists not the title's; lookups with no list not counted); refused: {}; \
             learner dropped {}; frames {}",
            self.e1.0 + self.e2.0,
            mb(self.e1.1 + self.e2.1),
            self.e1.0,
            mb(self.e1.1),
            self.e2.0,
            mb(self.e2.1),
            per(self.lists[0]),
            per(self.lists[1]),
            per(misses),
            miss_parts.join(", "),
            per(self.unguessed),
            per(carries),
            mb(carry_bytes) / self.frames.max(1) as f64,
            carry_parts.join(", "),
            self.breaks,
            self.breaks_total,
            per(self.outside),
            refused.join(", "),
            self.dropped,
            self.frames
        )
    }

    /// The line of `=1` (the design's section 8).
    fn text_on(&self, on: &On) -> String {
        let per = |n: u64| n as f64 / self.frames.max(1) as f64;
        let misses: u64 = self.misses.iter().sum();
        let carries: u64 = self.carries.iter().sum();
        let carry_bytes: u64 = self.carry_bytes.iter().sum();
        let carry_parts: Vec<String> = CAUSE_NAMES
            .iter()
            .zip(self.carries.iter().zip(self.carry_bytes))
            .map(|(n, (&v, b))| format!("{n} {:.1} {:.1} MB", per(v), mb(b) / self.frames.max(1) as f64))
            .collect();
        let refused: Vec<String> = (1..KINDS)
            .map(|k| format!("{} {} ({:.1} MB)", KIND_NAMES[k], self.refused[k].0, mb(self.refused[k].1)))
            .chain([
                format!("described {} ({:.1} MB)", on.described.0, mb(on.described.1)),
                format!("cap {} ({:.1} MB)", self.cap.0, mb(self.cap.1)),
            ])
            .collect();
        let [(e1, e1_bytes), (e2, e2_bytes)] = on.pairs;
        let split = match on.split {
            Some((g, share)) => format!("split at title list {g} (draws before it {share:.1} %)"),
            None if all_eligible() => "split not used (DARNER_FRAME_TWINS_ALL=1)".into(),
            None => "split not learned yet".into(),
        };
        let d = &on.t1d;
        let mut checks = format!(
            "; stopped crossing {}; shared copies {}; late slots {} (frames on A {:.2}/frame, pauses {}, stopped {}); \
             errors: carries left out {}, doubled barriers {}",
            d[D_UNCROSSED],
            d[D_SHARED],
            d[D_LATE_SLOT],
            per(d[D_ON_A]),
            d[D_PAUSED],
            d[D_STOPPED],
            d[D_CONFLICT],
            d[D_DOUBLED]
        );
        // (`=phase`: its own part in place of the parity's.)
        let (tag, middle) = match &on.phase {
            Some(p) => {
                let ph = &p.ph;
                let mb_per = |b: u64| mb(b) / self.frames.max(1) as f64;
                (
                    "phase",
                    format!(
                        "split {}; recordings x textures given B {:.1}/frame; target uses (first lookups) before the split {:.1}, after it {:.1}/frame; \
                         target uses before the split given B {:.1} % of {:.1}/frame; \
                         B->A read carries before the split {:.1}/frame {:.1} MB; A->B carries {:.1}/frame {:.1} MB; \
                         switch-over copies {:.1}/frame {:.1} MB; textures taken out of use {}; \
                         lists clean {:.1} of {:.1} before the split ({:.1} after it)/frame; frames without a stable split {}; ",
                        p.split.map_or_else(|| "not stable".to_owned(), |s| format!("at title list {s}")),
                        per(ph[PH_GIVEN_B]),
                        per(ph[PH_PRE_TARGETS]),
                        per(ph[PH_POST_TARGETS]),
                        ph[PH_PRE_TARGETS_B] as f64 * 100.0 / ph[PH_PRE_TARGETS].max(1) as f64,
                        per(ph[PH_PRE_TARGETS]),
                        per(ph[PH_READ_CARRY]),
                        mb_per(ph[PH_READ_CARRY_BYTES]),
                        per(ph[PH_A_TO_B]),
                        mb_per(ph[PH_A_TO_B_BYTES]),
                        per(ph[PH_SWITCH]),
                        mb_per(ph[PH_SWITCH_BYTES]),
                        ph[PH_STOPPED],
                        per(ph[PH_CLEAN]),
                        per(ph[PH_BEFORE]),
                        per(ph[PH_AFTER]),
                        ph[PH_UNSTABLE]
                    ),
                )
            }
            None => (
                "on",
                format!(
                    "lists A {:.1} B {:.1}/frame; parity from the recording's frame {:.1}, from the present count {:.1}/frame, flipped {:.1}; \
                     parity misses {:.1}/frame; ",
                    per(self.lists[0]),
                    per(self.lists[1]),
                    per(on.sources[0]),
                    per(on.sources[1]),
                    per(on.flipped),
                    per(misses)
                ),
            ),
        };
        if on.poison {
            let not: Vec<String> = UNPOISONED_NAMES.iter().enumerate().map(|(k, n)| format!("{n} {:.1}", per(d[D_UNPOISONED + k]))).collect();
            checks.push_str(&format!(
                "; poisoned {:.1} targets, {:.1} depth, {:.1} unordered/frame; not poisoned: {}",
                per(d[D_POISONED]),
                per(d[D_POISONED + 1]),
                per(d[D_POISONED + 2]),
                not.join(", ")
            ));
        }
        format!(
            "frame twins ({tag}): twins {} ({:.1} MB; E1 {} {:.1} MB, E2 {} {:.1} MB; second copies made {} {:.1} MB, refused {}); \
             {middle}carries {:.1}/frame {:.1} MB ({}); breaks {} ({} in all); {}; \
             tables for twins made {:.1}, reused {:.1}, found changed {:.1}/frame (buffer copies moved {:.1}/frame), entries from B {:.1}/frame; \
             picks {:.1}/frame ({} demoted by the marks); \
             demotions {} ({} after B was chosen; {} in all); outside lookups {:.1}/frame; refused: {}; learner dropped {}; frames {}{}",
            e1 + e2,
            mb(e1_bytes + e2_bytes),
            e1,
            mb(e1_bytes),
            e2,
            mb(e2_bytes),
            on.b_made.0,
            mb(on.b_made.1),
            on.b_refused,
            per(carries),
            mb(carry_bytes) / self.frames.max(1) as f64,
            carry_parts.join(", "),
            self.breaks,
            self.breaks_total,
            split,
            per(on.t1c[T1C_TABLES]),
            per(on.t1c[T1C_REUSED]),
            per(on.t1c[T1C_STALE]),
            per(on.buffer_moves),
            per(on.t1c[T1C_B_ENTRIES]),
            per(on.t1c[T1C_PICKS]),
            on.t1c[T1C_MARKED],
            on.demoted.0,
            on.demoted.1,
            on.demoted.2,
            per(on.outside),
            refused.join(", "),
            self.dropped,
            self.frames,
            checks
        )
    }
}

static SIM: Mutex<Option<Sim>> = Mutex::new(None);

/// A title submission: its title lists in submission order, each as its
/// slot and recording number. On the thread that sends it, once per
/// submission (the submission lock orders them); the simulation's one
/// mutex is taken here only.
///
/// `=1`: the order here is the card's (the preludes are prepared in it
/// right after, `crate::host::Host::submit`, and run on one queue right
/// before their lists), and the pairs' masks change here only (I2): each
/// list's carries are queued on its slot for its prelude ([`carries`]),
/// also in a submission with no title frame.
pub(crate) fn walk<'a>(lists: impl Iterator<Item = (&'a Slot, u64, (u32, bool))>) {
    if !on() {
        return;
    }
    let frame = FRAME.get();
    let real = copies();
    if frame == 0 && !real {
        return;
    }
    let mut sim = SIM.lock().unwrap_or_else(|e| e.into_inner());
    let sim = sim.get_or_insert_with(Sim::new);
    let lists: Vec<(&Slot, u64, (u32, bool))> = lists.collect();
    if real {
        // (Left by a submission that did not reach its preludes; a list met
        // twice below queues twice, in order.)
        for (slot, ..) in &lists {
            slot.carries.lock().unwrap_or_else(|e| e.into_inner()).clear();
            slot.poisons.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
    for &(slot, recording, part) in &lists {
        let resubmitted = slot.walked.swap(recording + 1, Relaxed) == recording + 1;
        let uses = slot.uses.lock().unwrap_or_else(|e| e.into_inner());
        let (guess, guessed_at) = (slot.parity.load(Relaxed), slot.guessed_at.load(Relaxed));
        if frame != 0 {
            sim.list_part(part, guess, guessed_at, frame, resubmitted, uses.as_deref(), !real);
        }
        // `=phase`: where it landed: before the split (at or before it) or not.
        let place = if phase() && frame != 0 { phase_split().map(|s| place_of(sim.last_pos, s)) } else { None };
        if real {
            // (The frame's first list after the split copies B to A first.)
            let mut carries = if place == Some(Place::After) { sim.switch_over(frame) } else { Vec::new() };
            sim.place_now = place;
            let read_carries = PH[PH_READ_CARRY].load(Relaxed);
            let (own, touched_a) = {
                let chosen = slot.chosen.lock().unwrap_or_else(|e| e.into_inner());
                let own = sim.real(guess, guessed_at, frame, resubmitted, uses.as_deref(), &chosen);
                (own, place.map(|p| phase_landed(&chosen, frame, p)))
            };
            sim.place_now = None;
            if let (Some(p), Some(touched_a)) = (place, touched_a) {
                let before = p != Place::After;
                PH[if before { PH_BEFORE } else { PH_AFTER }].fetch_add(1, Relaxed);
                // (Clean: every twinned texture touched as B, nothing
                // carried into A; carries into B are fine.)
                let into_a = PH[PH_READ_CARRY].load(Relaxed) != read_carries;
                let clean = before && !touched_a && !into_a;
                PH[PH_CLEAN].fetch_add(u64::from(clean), Relaxed);
                slot.clean.store(if clean { 1 } else { 2 }, Relaxed);
            } else if phase() {
                slot.clean.store(2, Relaxed);
            }
            carries.extend(own);
            slot.carries.lock().unwrap_or_else(|e| e.into_inner()).push_back(carries);
            slot.poisons.lock().unwrap_or_else(|e| e.into_inner()).push_back(std::mem::take(&mut sim.poisons));
        }
    }
    if real && frame != 0 {
        sim.promote(frame);
        marked_check(frame, &mut sim.picks_at);
        if phase() {
            sim.readers_listing(frame);
        }
    }
    if frame == 0 {
        return;
    }
    if sim.summary_at.elapsed() >= std::time::Duration::from_secs(5) {
        sim.summary_at = std::time::Instant::now();
        tracing::info!("{}", sim.summary().text());
    }
    if sim.listing_at.elapsed() >= std::time::Duration::from_secs(30) {
        sim.listing_at = std::time::Instant::now();
        for line in sim.listing() {
            tracing::info!("{line}");
        }
        if real {
            for line in site_lines(std::mem::take(&mut sim.listing_frames)) {
                tracing::info!("{line}");
            }
        }
    }
}

/// What `crate::host::q2::beside` (`DARNER_FRAME_BESIDE=check`) reads of
/// the learner at a submission, right after [`walk`], on the same thread.
pub(crate) struct BesideView {
    /// The submission's frame.
    pub(crate) frame: u64,
    /// By slot asked: its lead program, and its twinnable textures (title
    /// resources) of class E1 (`true`) or E2 (`false`).
    pub(crate) slots: Vec<(Option<Box<str>>, Vec<(usize, bool)>)>,
}

/// The learner's view for [`BesideView`] of the title lists `slots` just
/// walked (the mutex once); `None` without a frame.
pub(crate) fn beside_view<'a>(slots: impl Iterator<Item = &'a Slot>) -> Option<BesideView> {
    if !on() || FRAME.get() == 0 {
        return None;
    }
    let sim = SIM.lock().unwrap_or_else(|e| e.into_inner());
    let sim = sim.as_ref()?;
    let twinned = |key: usize| -> Option<bool> {
        let t = sim.textures.get(&key).filter(|t| t.kind == Kind::Twinnable)?;
        match class(&t.ring, t.bytes) {
            Class::E1 => Some(true),
            Class::E2 => Some(false),
            Class::Neither => None,
        }
    };
    let slots = slots
        .map(|slot| {
            let uses = slot.uses.lock().unwrap_or_else(|e| e.into_inner());
            match uses.as_deref() {
                Some(u) => (
                    u.progs.first().cloned(),
                    u.textures.keys().filter_map(|&k| twinned(k).map(|e1| (k, e1))).collect(),
                ),
                None => (None, Vec::new()),
            }
        })
        .collect();
    Some(BesideView { frame: sim.frame, slots })
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u8 = 0;
    const B: u8 = 1;

    #[test]
    fn off_unless_check_or_one() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("phase")), Mode::Phase);
    }

    #[test]
    fn a_whole_write_first_needs_no_carry() {
        let mut valid = 1 << A;
        assert_eq!(step(&mut valid, B, First::Whole, true, false, false), None);
        assert_eq!(valid, 1 << B);
    }

    #[test]
    fn a_read_first_of_a_stale_copy_carries_history() {
        let mut valid = 1 << A;
        assert_eq!(step(&mut valid, B, First::Read, false, false, false), Some(Cause::History));
        assert_eq!(valid, 1 << A | 1 << B);
    }

    #[test]
    fn a_partial_write_first_carries_in_place_and_leaves_one_valid() {
        let mut valid = 1 << A;
        assert_eq!(step(&mut valid, B, First::PartialWrite, true, false, false), Some(Cause::InPlace));
        assert_eq!(valid, 1 << B);
        // (The valid copy needs none.)
        assert_eq!(step(&mut valid, B, First::PartialWrite, true, false, false), None);
    }

    #[test]
    fn a_wrong_parity_and_a_resubmission_carry_by_their_cause() {
        let mut valid = 1 << A;
        assert_eq!(step(&mut valid, B, First::Read, false, true, false), Some(Cause::Miss));
        let mut valid = 1 << A;
        assert_eq!(step(&mut valid, B, First::PartialWrite, true, true, true), Some(Cause::Resubmitted));
    }

    #[test]
    fn two_readers_of_a_stale_copy_carry_once() {
        let mut valid = 1 << A;
        assert_eq!(step(&mut valid, B, First::Read, false, false, false), Some(Cause::History));
        assert_eq!(step(&mut valid, B, First::Read, false, false, false), None);
        assert_eq!(step(&mut valid, A, First::Read, false, false, false), None);
    }

    #[test]
    fn misses_are_told_by_cause() {
        // Frame 8 (presented 7): guessed at 7 + 1 with parity 0.
        assert_eq!(miss(0, 8, 8, false), None);
        assert_eq!(miss(1, 7, 8, false), Some(MissCause::BeforePresent));
        assert_eq!(miss(1, 7, 8, true), Some(MissCause::Twice));
        assert_eq!(miss(1, 9, 8, false), Some(MissCause::Later));
        assert_eq!(miss(1, 0, 8, false), None);
        let mut sim = Sim::new();
        sim.list(1, 7, 8, false, None, true);
        sim.list(0, 8, 8, false, None, true);
        assert_eq!(sim.window.misses, [1, 0, 0]);
        assert_eq!(sim.window.lists, [1, 1]);
    }

    fn ring(firsts: &[First]) -> VecDeque<FrameUse> {
        let mut r = VecDeque::new();
        for (i, &f) in firsts.iter().enumerate() {
            learn(&mut r, i as u64 + 1, 3, f, f != First::Read, true);
            learn(&mut r, i as u64 + 1, 9, First::Read, false, true);
        }
        r
    }

    #[test]
    fn the_learner_tells_e1_e2_and_neither() {
        assert_eq!(class(&ring(&[First::Whole; 5]), 64 << 20), Class::E1);
        assert_eq!(class(&ring(&[First::PartialWrite; 5]), 4 << 20), Class::E2);
        assert_eq!(class(&ring(&[First::PartialWrite; 5]), (4 << 20) + 1), Class::Neither);
        assert_eq!(class(&ring(&[First::Whole, First::Read]), 1 << 20), Class::Neither);
        assert_eq!(class(&VecDeque::new(), 1), Class::Neither);
        let r = ring(&[First::Whole; 40]);
        assert_eq!(r.len(), W);
        assert_eq!((r[0].first_write, r[0].last_read), (3, 9));
    }

    fn uses_of(key: usize, read: bool, write: bool, whole: bool, flags: u32) -> Uses {
        let mut u = Uses::new();
        u.program("[lead]");
        u.texture(key, read, write, whole, || (Ident { at: 0x1000, width: 64, height: 64, format: 28 }, 1 << 20, Facts { flags, ..Facts::default() }));
        u
    }

    #[test]
    fn a_carry_of_an_e1_texture_is_a_break() {
        let mut sim = Sim::new();
        // Frames 2..6: cleared whole first, each list at its parity.
        for frame in 2..6 {
            sim.list((frame & 1) as u8, frame, frame, false, Some(&uses_of(7, true, true, true, 1)), true);
        }
        assert_eq!(sim.breaks, 0);
        assert_eq!(class(&sim.textures[&7].ring, 1 << 20), Class::E1);
        // Frame 6: cleared whole into A, then read by a list that took the
        // wrong parity (B, stale since).
        sim.list(0, 6, 6, false, Some(&uses_of(7, true, true, true, 1)), true);
        assert_eq!(sim.breaks, 0);
        sim.list(1, 5, 6, false, Some(&uses_of(7, true, false, false, 1)), true);
        assert_eq!(sim.breaks, 1);
        assert_eq!(sim.window.carries[Cause::Miss as usize], 1);
        assert_eq!(sim.by_lead.get("[lead]"), Some(&1));
        assert_eq!(sim.textures[&7].breaks, 1);
    }

    #[test]
    fn the_whole_hook_marks_only_a_first_use() {
        let mut u = uses_of(1, true, true, false, 1);
        u.whole(1);
        assert_eq!(u.textures[&1].first, First::Whole);
        let mut u = uses_of(2, true, true, false, 1);
        u.texture(2, true, true, false, || unreachable!());
        u.whole(2);
        assert_eq!(u.textures[&2].first, First::PartialWrite);
    }

    #[test]
    fn kinds_follow_the_flags_and_the_layers_facts() {
        let f = |flags| Facts { flags, ..Facts::default() };
        assert_eq!(kind_of(&f(0)), Kind::Filled);
        assert_eq!(kind_of(&f(1)), Kind::Twinnable);
        assert_eq!(kind_of(&f(4)), Kind::Twinnable);
        assert_eq!(kind_of(&f(2)), Kind::Twinnable);
        assert_eq!(kind_of(&f(6)), Kind::DepthTwin);
        assert_eq!(kind_of(&Facts { tiles: true, ..f(1) }), Kind::AliasedTiles);
        assert_eq!(kind_of(&Facts { shared: true, ..f(1) }), Kind::Shared);
        assert_eq!(kind_of(&Facts { texback: true, ..f(4) }), Kind::Texback);
        assert_eq!(kind_of(&Facts { present: true, ..f(1) }), Kind::Present);
        assert_eq!(kind_of(&Facts { alias: true, ..f(1) }), Kind::Alias);
        // Filled first: the title's own textures are never anything else.
        assert_eq!(kind_of(&Facts { tiles: true, present: true, ..f(0) }), Kind::Filled);
    }

    #[test]
    fn refused_textures_are_not_simulated() {
        let mut sim = Sim::new();
        sim.list(1, 1, 2, false, Some(&uses_of(3, true, false, false, 6)), true);
        sim.list(1, 1, 2, false, Some(&uses_of(4, true, false, false, 0)), true);
        assert_eq!(sim.window.carries, [0; 4]);
        assert_eq!(sim.textures[&3].kind, Kind::DepthTwin);
        assert!(!sim.textures.contains_key(&4));
        let s = sim.summary();
        assert_eq!(s.refused[Kind::DepthTwin as usize], (1, 1 << 20));
        assert_eq!(s.refused[Kind::Filled as usize], (1, 1 << 20));
    }

    #[test]
    fn the_summary_line_reads_as_designed() {
        let s = Summary {
            e1: (34, 120 << 20),
            e2: (7, 5 << 20),
            frames: 10,
            lists: [3180, 3170],
            carries: [70, 0, 0, 0],
            carry_bytes: [52 << 20, 0, 0, 0],
            ..Summary::default()
        };
        let text = s.text();
        assert!(text.starts_with("frame twins (check): would-be twins 41 (125.0 MB; E1 34 120.0 MB, E2 7 5.0 MB); lists A 318.0 B 317.0/frame; "), "{text}");
        assert!(text.contains("parity misses 0.0/frame (recorded before present 0.0, submitted twice 0.0, recorded later 0.0; unguessed 0.0)"), "{text}");
        assert!(text.contains("carries 7.0/frame 5.2 MB (in-place 7.0, history 0.0, miss 0.0, resubmitted 0.0); breaks 0 (0 in all)"), "{text}");
        assert!(text.contains("refused: filled 0 (0.0 MB), depth-twin 0 (0.0 MB), aliased tiles 0 (0.0 MB), shared 0 (0.0 MB), texback 0 (0.0 MB), present 0 (0.0 MB), alias 0 (0.0 MB), cap 0 (0.0 MB)"), "{text}");
        assert!(text.ends_with("learner dropped 0; frames 10"), "{text}");
        let line = texture_line("E1", &Ident { at: 0x2000, width: 2560, height: 1440, format: 10 }, 28 << 20, First::Whole, 32, 32, "4", "150", "175", "[p]", 0);
        assert_eq!(
            line,
            "frame twins: texture E1 2560x1440 format 10 @0x2000 28.0 MB; first use Whole in 32 of 32 frames; first write at list 4, last read at list 150 of 175; first program [[p]]; breaks 0"
        );
    }

    #[test]
    fn the_on_line_reads_as_designed() {
        let s = Summary {
            frames: 10,
            lists: [1590, 1580],
            carries: [70, 0, 10, 0],
            carry_bytes: [52 << 20, 0, 140 << 20, 0],
            breaks: 10,
            breaks_total: 12,
            on: Some(On {
                pairs: [(34, 120 << 20), (7, 5 << 20)],
                b_made: (41, 125 << 20),
                b_refused: 0,
                sources: [1500, 70],
                flipped: 0,
                outside: 20,
                demoted: (1, 0, 2),
                described: (3, 30 << 20),
                t1c: [4120, 2050, 30, 1, 9000, 25],
                buffer_moves: 5,
                split: Some((96, 88.4)),
                t1d: [1, 0, 0, 2, 20, 0, 4, 0, 0, 0, 0, 0, 3, 0, 5, 1, 0],
                poison: true,
                phase: None,
            }),
            ..Summary::default()
        };
        let text = s.text();
        assert!(text.contains("breaks 10 (12 in all); split at title list 96 (draws before it 88.4 %); tables for twins"), "{text}");
        assert!(
            text.ends_with(
                "frames 10; stopped crossing 3; shared copies 1; late slots 2 (frames on A 0.50/frame, pauses 1, stopped 0); \
                 errors: carries left out 0, doubled barriers 0; \
                 poisoned 2.0 targets, 0.0 depth, 0.4 unordered/frame; not poisoned: no second copy 0.0, not 2D or multisampled 0.0, \
                 typeless with no typed view 0.0, no target, depth or unordered access 0.0, unordered access to an integer format 0.0"
            ),
            "{text}"
        );
        assert!(
            text.starts_with(
                "frame twins (on): twins 41 (125.0 MB; E1 34 120.0 MB, E2 7 5.0 MB; second copies made 41 125.0 MB, refused 0); \
                 lists A 159.0 B 158.0/frame; parity from the recording's frame 150.0, from the present count 7.0/frame, flipped 0.0; "
            ),
            "{text}"
        );
        assert!(
            text.contains("carries 8.0/frame 19.2 MB (in-place 7.0 5.2 MB, history 0.0 0.0 MB, miss 1.0 14.0 MB, resubmitted 0.0 0.0 MB); breaks 10 (12 in all); "),
            "{text}"
        );
        assert!(
            text.contains(
                "tables for twins made 412.0, reused 900.0, found changed 2.5/frame (buffer copies moved 0.5/frame), entries from B 205.0/frame; \
                 picks 3.0/frame (1 demoted by the marks); "
            ),
            "{text}"
        );
        assert!(text.contains("demotions 1 (0 after B was chosen; 2 in all); outside lookups 2.0/frame; "), "{text}");
        assert!(text.contains("alias 0 (0.0 MB), described 3 (30.0 MB), cap 0 (0.0 MB); learner dropped 0; frames 10"), "{text}");
    }

    #[test]
    fn the_views_key_changes_with_parity_and_generation() {
        TEST_COPIES.set(true);
        let even = Slot::default();
        even.parity.store(0, Relaxed);
        even.guessed_at.store(10, Relaxed);
        let odd = Slot::default();
        odd.parity.store(1, Relaxed);
        odd.guessed_at.store(9, Relaxed);
        let (e, o) = (views_key(&even), views_key(&odd));
        assert_ne!(e, 0);
        assert_ne!(e, o);
        // (Another test thread may move the generation too: only "changed".)
        GENERATION.fetch_add(1, Relaxed);
        assert_ne!(views_key(&even), e);
        TEST_COPIES.set(false);
        assert_eq!(views_key(&odd), 0, "none without the switch");
    }

    #[test]
    fn picks_are_counted() {
        let before = T1C[T1C_PICKS].load(Relaxed);
        picked("[a program picking views]");
        picked("[a program picking views]");
        assert!(T1C[T1C_PICKS].load(Relaxed) >= before + 2);
    }

    // ------------------------------------------------ with the card (if any)

    use crate::object::This;

    /// A title render target, 4x4 RGBA8, in the render target state.
    fn target() -> Option<This> {
        use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
        use windows::core::Interface;
        crate::host::host()?;
        let g = ID3D12Resource::IID;
        let iid = crate::object::guid(g.data1, g.data2, g.data3, g.data4);
        let desc: [u32; 14] = [3, 0, 0, 0, 4, 0, 4, 1 | (1 << 16), 28, 1, 0, 0, 1, 0];
        let props = [1u32, 0, 0, 0, 0];
        let mut texture = std::ptr::null();
        let made = crate::resource::create_committed(
            std::ptr::null(),
            props.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0x4,
            std::ptr::null(),
            &iid,
            &mut texture,
        );
        (made == 0).then_some(texture)
    }

    fn release(this: This) {
        crate::object::slot::<extern "system" fn(This) -> u32>(this, 0x10)(this);
    }

    /// A pair over a title render target, copy B made.
    fn real_pair() -> Option<(This, Arc<Pair>, Arc<HostTexture>)> {
        let this = target()?;
        let a = crate::resource::host_copy(this)?;
        let pair = Arc::new(Pair::new(this as usize, a.clone(), Class::E1, Ident::default()));
        pair.activate();
        let b = pair.b_for(|| crate::resource::twin_b(this, &a))?;
        Some((this, pair, b))
    }

    #[test]
    fn an_inactive_pair_gives_a() {
        let Some(this) = target() else { return };
        let Some(a) = crate::resource::host_copy(this) else { return };
        let pair = Arc::new(Pair::new(this as usize, a.clone(), Class::E1, Ident::default()));
        assert!(pair.b_for(|| panic!("no B before it is active")).is_none());
        let odd = Slot::default();
        odd.parity.store(1, Relaxed);
        odd.guessed_at.store(9, Relaxed);
        let got = copy_in(&odd, true, this as usize, a.clone(), || Some(pair.clone()), |_| panic!("no B before it is active"));
        assert!(Arc::ptr_eq(&got, &a));
        drop((odd, pair, a, got));
        release(this);
    }

    #[test]
    fn the_planner_carries_over_real_pairs() {
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        assert_eq!(pair.valid.load(Relaxed), 1 << A);
        // Written whole first into B: no carry, B alone holds it.
        assert!(carry_step(&pair, B, First::Whole, true, false, false).is_none());
        assert_eq!(pair.valid.load(Relaxed), 1 << B);
        // Read first from A (history): A from B, both valid.
        let (cause, from) = carry_step(&pair, A, First::Read, false, false, false).expect("a carry");
        assert_eq!(cause, Cause::History);
        assert!(Arc::ptr_eq(&from, &b));
        assert_eq!(pair.valid.load(Relaxed), 1 << A | 1 << B);
        // A second reader of A: none.
        assert!(carry_step(&pair, A, First::Read, false, false, false).is_none());
        // Written in part first, in B (valid): none; B alone holds it then.
        assert!(carry_step(&pair, B, First::PartialWrite, true, false, false).is_none());
        assert_eq!(pair.valid.load(Relaxed), 1 << B);
        // Written in part first in A (stale): A from B, in place.
        let (cause, from) = carry_step(&pair, A, First::PartialWrite, true, false, false).expect("a carry");
        assert_eq!(cause, Cause::InPlace);
        assert!(Arc::ptr_eq(&from, &b));
        assert_eq!(pair.valid.load(Relaxed), 1 << A);
        // A list of the other parity (a miss, or `DARNER_FRAME_TWINS_FLIP`)
        // reading B: B from A.
        let (cause, from) = carry_step(&pair, B, First::Read, false, true, false).expect("a carry");
        assert_eq!(cause, Cause::Miss);
        assert!(Arc::ptr_eq(&from, &a));
        drop((pair, b, a));
        release(this);
    }

    #[test]
    fn two_lists_reading_a_stale_copy_carry_once_and_a_demoted_pair_goes() {
        let Some((this, pair, b)) = real_pair() else { return };
        let key = this as usize;
        let mut sim = Sim::new();
        let chosen_b: HashMap<usize, Chosen> = [(key, Chosen { copy: b.clone(), pair: Some(pair.clone()), q: B, target: false })].into();
        let reads = uses_of(key, true, false, false, 1);
        // Frame 9 (odd, B): both lists read B, which A holds the content of.
        let first = sim.real(B, 9, 9, false, Some(&reads), &chosen_b);
        assert_eq!(first.len(), 1);
        assert!(Arc::ptr_eq(&first[0].from, &pair.a) && Arc::ptr_eq(&first[0].to, &b));
        assert!(sim.real(B, 9, 9, false, Some(&reads), &chosen_b).is_empty());
        assert_eq!(sim.window.carries[Cause::History as usize], 1);
        assert_eq!(sim.window.breaks, 1);
        // B written whole: A stale. Demoted, the pair does not go while
        // anything but the pair holds B, nor before A is valid again.
        sim.real(B, 9, 9, false, Some(&uses_of(key, false, true, true, 1)), &chosen_b);
        assert_eq!(pair.valid.load(Relaxed), 1 << B);
        assert!(pair.demote());
        assert!(!pair.demote());
        drop((chosen_b, first));
        assert!(!pair.done());
        // The next list uses A (demoted): A from B, then the pair may go.
        let chosen_a: HashMap<usize, Chosen> = [(key, Chosen { copy: pair.a.clone(), pair: Some(pair.clone()), q: A, target: false })].into();
        let carried = sim.real(A, 10, 10, false, Some(&reads), &chosen_a);
        assert_eq!(carried.len(), 1);
        assert!(Arc::ptr_eq(&carried[0].from, &b));
        assert!(!pair.done(), "a carry still reads B");
        drop(carried);
        drop(b);
        assert!(pair.done());
        assert!(!pair.done(), "once");
        drop((chosen_a, pair));
        release(this);
    }

    #[test]
    fn lookups_give_the_recordings_copy() {
        let Some((this, pair, b)) = real_pair() else { return };
        let key = this as usize;
        let a = pair.a.clone();
        let no_b = |_: &HostTexture| -> Option<Arc<HostTexture>> { panic!("B is made") };
        let odd = Slot::default();
        odd.parity.store(1, Relaxed);
        odd.guessed_at.store(9, Relaxed);
        let got = copy_in(&odd, true, key, a.clone(), || Some(pair.clone()), no_b);
        assert!(Arc::ptr_eq(&got, &b));
        // Fixed for the recording, whatever the pair is later.
        let got = copy_in(&odd, true, key, a.clone(), || None, no_b);
        assert!(Arc::ptr_eq(&got, &b));
        // A part cut from it uses the same.
        let part = Slot::default();
        hand_to_always(&odd, &part);
        assert!(Arc::ptr_eq(&copy_in(&part, true, key, a.clone(), || None, no_b), &b));
        // An even recording, and a list not the title's: A.
        let even = Slot::default();
        even.parity.store(0, Relaxed);
        even.guessed_at.store(10, Relaxed);
        assert!(Arc::ptr_eq(&copy_in(&even, true, key, a.clone(), || Some(pair.clone()), no_b), &a));
        let other = Slot::default();
        other.parity.store(1, Relaxed);
        other.guessed_at.store(9, Relaxed);
        assert!(Arc::ptr_eq(&copy_in(&other, false, key, a.clone(), || Some(pair.clone()), no_b), &a));
        // Demoted: a new odd recording gets A; the one that chose B keeps B.
        assert!(pair.demote());
        let late = Slot::default();
        late.parity.store(1, Relaxed);
        late.guessed_at.store(11, Relaxed);
        assert!(Arc::ptr_eq(&copy_in(&late, true, key, a.clone(), || Some(pair.clone()), no_b), &a));
        assert!(Arc::ptr_eq(&copy_in(&odd, true, key, a.clone(), || Some(pair.clone()), no_b), &b));
        drop((odd, part, even, other, late, pair, a, b));
        release(this);
    }

    /// [`hand_to`] without the switch.
    fn hand_to_always(from: &Slot, to: &Slot) {
        to.parity.store(from.parity.load(Relaxed), Relaxed);
        to.guessed_at.store(from.guessed_at.load(Relaxed), Relaxed);
        let chosen = from.chosen.lock().unwrap();
        let mut next = to.chosen.lock().unwrap();
        for (&key, c) in chosen.iter() {
            next.insert(key, Chosen { copy: c.copy.clone(), pair: c.pair.clone(), q: c.q, target: c.target });
        }
    }

    #[test]
    fn a_described_use_refuses_a_pair() {
        let Some(host) = crate::host::host() else { return };
        let Some(this) = target() else { return };
        let key = this as usize;
        let title = host.new_list_of(crate::marks::ListKind::Title).expect("a host list");
        let list = host.new_list().expect("a host list");
        // Any use in the title's list (a shader read through a table
        // included, stage T1c) keeps it twinnable; a use in a list not the
        // title's does not.
        let make = |this: This, a: &Arc<HostTexture>| Some(Arc::new(Pair::new(this as usize, a.clone(), Class::E1, Ident::default())));
        assert!(crate::resource::host_copy(this).is_some());
        crate::resource::twin_noted(this, &title);
        let pair = crate::resource::make_pair(key, make).expect("twinnable after a title list's use");
        crate::resource::unpair(key, &pair);
        drop(pair);
        crate::resource::twin_noted(this, &list);
        assert_eq!(crate::resource::make_pair(key, make).err(), Some(Refused::Described));
        title.close();
        list.close();
        drop((title, list));
        release(this);
        // And a texture no list described is twinned.
        let Some(this) = target() else { return };
        assert!(crate::resource::host_copy(this).is_some());
        let pair = crate::resource::make_pair(this as usize, make).expect("a pair");
        assert!(crate::resource::make_pair(this as usize, make).is_err(), "one pair");
        crate::resource::unpair(this as usize, &pair);
        drop(pair);
        release(this);
    }

    /// The prelude's carry with the real barrier code
    /// (`crate::host::HostList::prepare_prelude`, `record_prelude`): copy A
    /// cleared by one list, copied into B before the next, which reads B
    /// back; both copies' tracked states as the lists leave them.
    #[test]
    fn a_prelude_carry_brings_the_stale_copy_up_to_date() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        const RENDER_TARGET: u32 = 0x4;
        const COPY_SOURCE: u32 = 0x800;
        let Some(host) = crate::host::host() else { return };
        let _ = host.log_messages();
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        // List 1: A cleared.
        let first = host.new_list().expect("a host list");
        first.use_copy_for_test(&a, RENDER_TARGET);
        let rtv = host.rtv(Some(&a.texture), None);
        // SAFETY: an open list; a view of a live texture in the state the list has it in.
        unsafe { first.list.ClearRenderTargetView(rtv, &[0.2, 0.4, 0.6, 1.0], None) };
        first.close();
        host.execute(&[&first]);
        assert_eq!(a.state.load(Relaxed), RENDER_TARGET);
        // List 2 reads B, stale: the walk would give its prelude a carry.
        let (cause, from) = carry_step(&pair, B, First::Read, false, false, false).expect("a carry");
        assert_eq!(cause, Cause::History);
        let second = host.new_list().expect("a host list");
        second.use_copy_for_test(&b, COPY_SOURCE);
        let readback: ID3D12Resource = {
            let mut made = None;
            // SAFETY: plain creation of a read-back buffer.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * 4,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
            }
            .expect("a read-back buffer");
            made.expect("a read-back buffer")
        };
        // SAFETY: an open list; B is in the copy source state the list
        // starts with; the buffer is ours and lives past the run.
        unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: b.texture.GetDesc().Format,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&b.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            second.list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        }
        second.frame_twins.carries.lock().unwrap().push_back(vec![Carry { from, to: b.clone() }]);
        second.close();
        host.execute(&[&second]);
        assert_eq!(host.log_messages(), None);
        // A back in its state, B in the one the list leaves it in.
        assert_eq!(a.state.load(Relaxed), RENDER_TARGET);
        assert_eq!(b.state.load(Relaxed), COPY_SOURCE);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the submission has run; the buffer holds 4 rows of 256 bytes.
        let rows: Vec<[u8; 16]> = unsafe {
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 1024 }), Some(&mut mapped)).expect("mapped");
            let rows = (0..4).map(|r| mapped.cast::<u8>().add(r * 256).cast::<[u8; 16]>().read()).collect();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            rows
        };
        for row in rows {
            for texel in row.chunks(4) {
                assert_eq!(texel, [51, 102, 153, 255], "{row:?}");
            }
        }
        drop((first, second, pair, a, b));
        release(this);
    }

    // ------------------------------------------- stage T1c, descriptors

    /// A pair over title texture `this` as the walk makes one: the
    /// texture's own (`crate::resource::make_pair`), registered, active,
    /// copy B made. Let go with `crate::resource::unpair`.
    fn title_pair(this: This) -> Option<(Arc<Pair>, Arc<HostTexture>)> {
        let make = |this: This, a: &Arc<HostTexture>| Some(Arc::new(Pair::new(this as usize, a.clone(), Class::E1, Ident::default())));
        let pair = crate::resource::make_pair(this as usize, make).ok()?;
        pair.register();
        pair.activate();
        let b = pair.b_for(|| crate::resource::twin_b(this, &pair.a))?;
        Some((pair, b))
    }

    /// A title list whose recording's parity is `parity`.
    fn title_list(host: &crate::host::Host, parity: u8) -> crate::host::HostList {
        let list = host.new_list_of(crate::marks::ListKind::Title).expect("a host list");
        list.frame_twins.parity.store(parity, Relaxed);
        list.frame_twins.guessed_at.store(10 + u64::from(parity), Relaxed);
        list
    }

    fn raw(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> usize {
        windows::core::Interface::as_raw(texture) as usize
    }

    #[test]
    fn a_table_spanning_a_twinned_slot_is_made_for_the_list_and_a_pair_let_go_leaves_no_bit() {
        use crate::descriptor::host::HostHeap;
        let Some(this) = target() else { return };
        let Some((pair, b)) = title_pair(this) else {
            release(this);
            return;
        };
        let a = pair.a.clone();
        TEST_COPIES.set(true);
        let heap = HostHeap::new(false, 8).expect("a view heap");
        // Without a slot showing A: nothing to make for a list.
        heap.keep_for_test(1, Some(b.texture.clone()));
        assert!(!heap.spans_twinned(0, 8));
        // A slot set to show A while the pair is registered notes it.
        heap.keep_for_test(3, Some(a.texture.clone()));
        assert!(heap.spans_twinned(0, 8));
        assert!(heap.spans_twinned(3, 1));
        assert!(!heap.spans_twinned(0, 3), "a table before it is left as it is");
        assert!(!heap.spans_twinned(4, 4), "a table after it is left as it is");
        // Rewritten with something else: no more.
        heap.keep_for_test(3, None);
        assert!(!heap.spans_twinned(0, 8));
        // A slot that showed A before the pair was registered is found by
        // the registration's pass.
        let other = HostHeap::new(false, 70).expect("a view heap");
        pair.unregister();
        other.keep_for_test(66, Some(a.texture.clone()));
        assert!(!other.spans_twinned(0, 70));
        pair.register();
        other.note_twinned(&[raw(&a.texture)].into());
        assert!(other.spans_twinned(60, 10));
        assert!(other.spans_twinned(66, 1));
        // The pair let go: its slots' bits are read as clear (and cleared).
        crate::resource::unpair(this as usize, &pair);
        assert!(!other.spans_twinned(0, 70));
        // Without the switch nothing is made for a list.
        pair.register();
        TEST_COPIES.set(false);
        assert!(!other.spans_twinned(0, 70));
        pair.unregister();
        drop((heap, other, pair, a, b));
        release(this);
    }

    #[test]
    fn list_views_are_made_again_for_another_parity_and_the_entry_is_the_lists_copy() {
        use crate::descriptor::View;
        use crate::descriptor::host::HostHeap;
        let Some(host) = crate::host::host() else { return };
        let Some(this) = target() else { return };
        let Some((pair, b)) = title_pair(this) else {
            release(this);
            return;
        };
        let a = pair.a.clone();
        TEST_COPIES.set(true);
        let heap = HostHeap::new(false, 4).expect("a view heap");
        let mut record = [0u32; 8];
        crate::descriptor::record_for_test(record.as_mut_ptr() as u64, View::Shader(this as usize, None));
        let words = [record[0], record[1], record[2]];
        let (even, odd) = (title_list(host, 0), title_list(host, 1));
        let index = heap.dynamic(3).expect("dynamic slots");
        let cleared = crate::descriptor::host::list_views_twin_clears();
        let b_entries = T1C[T1C_B_ENTRIES].load(Relaxed);
        assert!(heap.make_listed_in(7, words, index, &even).is_some());
        assert!(heap.make_listed_in(7, words, index + 1, &odd).is_some());
        // (The thread's views were made for the even list, then not used
        // for the odd one.)
        assert!(crate::descriptor::host::list_views_twin_clears() >= cleared + 2);
        assert_eq!(heap.kept_for_test(index).map(|t| raw(&t)), Some(raw(&a.texture)));
        assert_eq!(heap.kept_for_test(index + 1).map(|t| raw(&t)), Some(raw(&b.texture)));
        assert!(T1C[T1C_B_ENTRIES].load(Relaxed) > b_entries);
        // And made at once in a table's slot: the list's copy too.
        assert!(heap.make_at_in(index + 2, &View::Shader(this as usize, None), Some(&even)));
        assert_eq!(heap.kept_for_test(index + 2).map(|t| raw(&t)), Some(raw(&a.texture)));
        assert!(heap.make_at_in(index + 2, &View::Shader(this as usize, None), Some(&odd)));
        assert_eq!(heap.kept_for_test(index + 2).map(|t| raw(&t)), Some(raw(&b.texture)));
        // Without a list (the mirror's slots): A.
        assert!(heap.make_at_in(index + 2, &View::Shader(this as usize, None), None));
        assert_eq!(heap.kept_for_test(index + 2).map(|t| raw(&t)), Some(raw(&a.texture)));
        TEST_COPIES.set(false);
        heap.release(heap.id(), index, 3, true);
        even.close();
        odd.close();
        crate::resource::unpair(this as usize, &pair);
        drop((even, odd, heap, pair, a, b));
        release(this);
    }

    /// On the card: a pair whose copies hold different texels; a table made
    /// for a title list of each parity (its entry made by the table path,
    /// `make_at_in`; the texture moved to a shader read by the list's
    /// states); a compute shader copies the texel it reads through the
    /// table to a buffer: A's for the even list, B's for the odd one.
    #[test]
    fn a_table_made_for_a_list_reads_the_copy_of_its_parity() {
        use crate::descriptor::View;
        use crate::descriptor::host::HostHeap;
        use windows::Win32::Graphics::Direct3D12::*;
        const RENDER_TARGET: u32 = 0x4;
        const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
        const CS: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<float4> source : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    output.Store(0, (uint)round(source.Load(int3(0, 0, 0)).x * 255.0));
}
"#;
        let Some(host) = crate::host::host() else { return };
        let _ = host.log_messages();
        let Some(this) = target() else { return };
        let Some((pair, b)) = title_pair(this) else {
            release(this);
            return;
        };
        let a = pair.a.clone();
        TEST_COPIES.set(true);
        // A and B told apart: 64 and 191 in their first channel.
        let clear = host.new_list().expect("a host list");
        for (copy, value) in [(&a, 64.0f32 / 255.0), (&b, 191.0 / 255.0)] {
            clear.use_copy_for_test(copy, RENDER_TARGET);
            let rtv = host.rtv(Some(&copy.texture), None);
            // SAFETY: an open list; a view of a live texture in the state the list has it in.
            unsafe { clear.list.ClearRenderTargetView(rtv, &[value, 0.0, 0.0, 1.0], None) };
        }
        clear.close();
        host.execute(&[&clear]);
        let code = crate::host::compile(CS, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("the test's shader");
        // SAFETY: compiled code and a live device.
        let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &code) }.expect("a root signature");
        // SAFETY: the root signature and code outlive the call.
        let pso: ID3D12PipelineState = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
        .expect("a pipeline");
        let (output, output_ptr) = host.shared_buffer(256).expect("an output buffer");
        let heap = HostHeap::new(false, 4).expect("a view heap");
        let read = |parity: u8| -> u32 {
            let list = title_list(host, parity);
            let index = heap.dynamic(1).expect("a dynamic slot");
            assert!(heap.make_at_in(index, &View::Shader(this as usize, None), Some(&list)));
            // (The copy the entry describes is the one the list's states move.)
            crate::list::ensure_state(&list, this, NON_PIXEL_SHADER_RESOURCE);
            // SAFETY: an open list, live objects; the mapping holds a dword.
            unsafe {
                output_ptr.cast::<u32>().write_volatile(0xDEAD_BEEF);
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(index));
                list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            heap.release(heap.id(), index, 1, true);
            // SAFETY: the submission has run; the mapping holds a dword.
            unsafe { output_ptr.cast::<u32>().read_volatile() }
        };
        assert_eq!(read(0), 64, "an even list reads copy A");
        assert_eq!(read(1), 191, "an odd list reads copy B");
        assert_eq!(read(0), 64, "and an even one A again");
        assert_eq!(host.log_messages(), None);
        TEST_COPIES.set(false);
        crate::resource::unpair(this as usize, &pair);
        drop((heap, pair, a, b));
        release(this);
    }

    /// Tables spanning a twinned slot, kept per parity
    /// (`crate::draw::TwinTables`): a second bind of a parity takes the
    /// run made for the first; the other parity gets its own; a record
    /// written, a pair let go or another stamp makes it again; a run a list
    /// holds goes back only once let go.
    #[test]
    fn a_table_spanning_twins_is_kept_per_parity_and_made_again_after_a_write_or_a_pair_let_go() {
        use crate::draw::{TwinTables, table_key};
        TEST_COPIES.set(true);
        let kept_stale = T1C[T1C_STALE].load(Relaxed);
        let (even, odd) = (Slot::default(), Slot::default());
        even.parity.store(0, Relaxed);
        even.guessed_at.store(10, Relaxed);
        odd.parity.store(1, Relaxed);
        odd.guessed_at.store(11, Relaxed);
        // Title memory of a table of four records.
        let mut records = [[0u32; 8]; 4];
        for (k, r) in records.iter_mut().enumerate() {
            r[0] = 0x100 + k as u32;
        }
        let (heap, id) = (0x5000usize, 7u64);
        let at = |first: u32| (heap, id, first);
        let key = |records: &[[u32; 8]; 4], slot: &Slot| {
            // SAFETY: the four records above.
            ((heap, unsafe { table_key(records.as_ptr() as u64, 4, &[]) }), id, views_key(slot))
        };
        let mut kept = TwinTables::default();
        // The first bind of the even parity finds none: made and kept.
        let k_even = key(&records, &even);
        assert_eq!(kept.find_in(k_even, |_| 5), None);
        assert!(kept.add_in(k_even, 100, 4, 5, false));
        kept.let_go_in(at(100));
        // The second takes it, frames later too.
        kept.sweep(200);
        assert_eq!(kept.find_in(key(&records, &even), |_| 5), Some(100), "the same parity reuses");
        kept.let_go_in(at(100));
        // The other parity gets its own.
        let k_odd = key(&records, &odd);
        assert_ne!(k_odd, k_even);
        assert_eq!(kept.find_in(k_odd, |_| 5), None);
        assert!(kept.add_in(k_odd, 104, 4, 5, true));
        assert!(!kept.add_in(k_odd, 108, 4, 5, true), "one run kept a key");
        kept.let_go_in(at(104));
        assert_eq!(kept.find_in(k_even, |_| 5), Some(100));
        // (The stamp asked for is the one of the run's kind.)
        assert_eq!(kept.find_in(k_odd, |buffers| if buffers { 5 } else { 9 }), Some(104));
        kept.let_go_in(at(104));
        // A record written: the next bind makes it again.
        records[2][1] ^= 1;
        let k_written = key(&records, &even);
        assert_ne!(k_written, k_even);
        assert_eq!(kept.find_in(k_written, |_| 5), None, "a record written is made again");
        records[2][1] ^= 1;
        assert_eq!(key(&records, &even), k_even);
        // A pair let go: so does the next bind of either parity.
        let before = views_key(&even);
        let mut let_go = false;
        if let Some(this) = target() {
            if let Some((pair, b)) = title_pair(this) {
                crate::resource::unpair(this as usize, &pair);
                drop((pair, b));
                let_go = true;
            }
            release(this);
        }
        if !let_go {
            // (Without a card: what letting one go moves.)
            GENERATION.fetch_add(1, Relaxed);
        }
        assert_ne!(views_key(&even), before);
        assert_eq!(kept.find_in(key(&records, &even), |_| 5), None, "a pair let go is made again");
        assert_eq!(kept.find_in(key(&records, &odd), |_| 5), None);
        // Another stamp (a slot of its span written): no longer found; the
        // run still held by a list goes back once that list lets it go, the
        // other at once.
        assert!(kept.taken_gone().is_empty());
        assert_eq!(kept.find_in(k_even, |_| 6), None, "stale");
        kept.let_go_in(at(100));
        assert_eq!(kept.taken_gone(), vec![(heap, id, 100, 4)]);
        assert_eq!(kept.find_in(k_odd, |_| 6), None);
        assert_eq!(kept.taken_gone(), vec![(heap, id, 104, 4)]);
        assert!(T1C[T1C_STALE].load(Relaxed) >= kept_stale + 2);
        // (What the stamp reads: a host slot written moves the serials of a
        // span over it, nothing else does.)
        if crate::host::host().is_some() {
            use crate::descriptor::host::HostHeap;
            let host_heap = HostHeap::new(false, 8).expect("a view heap");
            let s0 = host_heap.serials(0, 4).expect("serials with the switch");
            assert_eq!(host_heap.serials(0, 4), Some(s0), "untouched");
            host_heap.make_null(2);
            assert_ne!(host_heap.serials(0, 4), Some(s0), "a slot written");
            let s4 = host_heap.serials(4, 4);
            host_heap.make_null(2);
            assert_eq!(host_heap.serials(4, 4), s4, "a write beside the span");
            assert_eq!(host_heap.serials(6, 4), None, "past the title's slots");
            TEST_COPIES.set(false);
            let without = HostHeap::new(false, 8).expect("a view heap");
            assert_eq!(without.serials(0, 4), None, "none without the switch");
            TEST_COPIES.set(true);
        }
        // A run no list found for long goes back at a sweep.
        let k_idle = key(&records, &odd);
        assert!(kept.add_in(k_idle, 120, 4, 5, false));
        kept.let_go_in(at(120));
        kept.sweep(1000);
        assert_eq!(kept.taken_gone(), vec![(heap, id, 120, 4)]);
        TEST_COPIES.set(false);
        assert_eq!(views_key(&even), 0, "nothing kept by parity without the switch");
    }

    /// A slot of parity B of the title's frame `frame`.
    fn odd_of(frame: u64) -> Slot {
        let slot = Slot::default();
        slot.parity.store(1, Relaxed);
        slot.guessed_at.store(frame, Relaxed);
        slot
    }

    /// A pair is used as one from [`ACTIVE_AFTER`] frames past its
    /// activation: a recording of an earlier frame uses A.
    #[test]
    fn a_pair_is_used_from_the_second_frame_after_its_activation() {
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        let from = pair.state.lock().unwrap().active_from;
        assert!(from >= ACTIVE_AFTER + 1);
        let no_b = |_: &HostTexture| -> Option<Arc<HostTexture>> { panic!("B is made") };
        let early = copy_in(&odd_of(from - 1), true, this as usize, a.clone(), || Some(pair.clone()), no_b);
        assert!(Arc::ptr_eq(&early, &a), "a frame before uses A");
        let late = copy_in(&odd_of(from), true, this as usize, a.clone(), || Some(pair.clone()), no_b);
        assert!(Arc::ptr_eq(&late, &b), "from then on B");
        // (Views of a frame before are told apart from those after.)
        TEST_COPIES.set(true);
        assert_ne!(views_key(&odd_of(from - 1)), views_key(&odd_of(from + 1)));
        TEST_COPIES.set(false);
        drop((early, late, pair, a, b));
        release(this);
    }

    /// A list of parity B reading A through a table bound in place: its
    /// frame goes on A while no recording of it chose B; else the pair is
    /// paused, and demoted for good at the last pause.
    #[test]
    fn a_slot_turned_puts_its_frame_on_a_or_pauses_the_pair() {
        let Some(this) = target() else { return };
        let Some((pair, b)) = title_pair(this) else {
            release(this);
            return;
        };
        let a = pair.a.clone();
        let key = this as usize;
        let no_b = |_: &HostTexture| -> Option<Arc<HostTexture>> { panic!("B is made") };
        let pick = |frame: u64| copy_in(&odd_of(frame), true, key, a.clone(), || Some(pair.clone()), no_b);
        let f = pair.state.lock().unwrap().active_from + 10;
        let (on_a, paused) = (T1D[D_ON_A].load(Relaxed), T1D[D_PAUSED].load(Relaxed));
        // No recording of frame f chose B: the frame goes on A.
        slot_turned(raw(&a.texture), f);
        assert!(T1D[D_ON_A].load(Relaxed) > on_a);
        assert!(Arc::ptr_eq(&pick(f), &a), "frame f on A");
        assert!(Arc::ptr_eq(&pick(f + 2), &b), "the next frame of parity B on B");
        TEST_COPIES.set(true);
        assert_ne!(views_key(&odd_of(f)), views_key(&odd_of(f + 2)), "views of frame f its own");
        TEST_COPIES.set(false);
        // Frame f + 2 chose B: the pair is paused from it.
        slot_turned(raw(&a.texture), f + 2);
        assert!(T1D[D_PAUSED].load(Relaxed) > paused);
        assert!(Arc::ptr_eq(&pick(f + 4), &a), "paused");
        assert!(Arc::ptr_eq(&pick(f + 2 + PAUSE_FRAMES), &b), "the pause over");
        assert!(!pair.demoted());
        // At the last pause it is demoted for good.
        for k in 1..u64::from(PAUSES_MOST) {
            let g = f + 1000 * k;
            assert!(Arc::ptr_eq(&pick(g), &b));
            slot_turned(raw(&a.texture), g);
        }
        assert!(pair.demoted());
        crate::resource::unpair(key, &pair);
        drop((pair, a, b));
        release(this);
    }

    // ------------------------------------------------------------- `=phase`

    /// `=phase`: each texture's copy goes by the role of the recording's
    /// first lookup of it: as a render or depth target (written or read as
    /// one) B, anything else A; later lookups keep it. A recording that chose
    /// B of a texture has views of its own and has its tables checked.
    #[test]
    fn the_copy_goes_by_the_role_of_the_first_lookup() {
        let Some(this) = target() else { return };
        let Some(a) = crate::resource::host_copy(this) else {
            release(this);
            return;
        };
        let pair = Arc::new(Pair::new(this as usize, a.clone(), Class::E1, Ident::default()));
        pair.activate();
        let Some(b) = pair.b_for(|| crate::resource::twin_b(this, &a)) else {
            release(this);
            return;
        };
        TEST_PHASE.set(true);
        TEST_COPIES.set(true);
        let from = pair.state.lock().unwrap().active_from;
        let key = this as usize;
        let no_b = |_: &HostTexture| -> Option<Arc<HostTexture>> { panic!("B is made") };
        let pick = |slot: &Slot, state: u32| {
            let _w = wanted(state);
            copy_in(slot, true, key, a.clone(), || Some(pair.clone()), no_b)
        };
        for (state, is_b, what) in [(0x4, true, "a render target"), (0x10, true, "a depth target"), (0x20, true, "a read-only depth target"), (0x80 | 0x40, false, "a read"), (0x800, false, "a copy source"), (0x8, false, "unordered access")] {
            let slot = Slot::default();
            slot.guessed_at.store(from + 1, Relaxed);
            let first = pick(&slot, state);
            assert_eq!(Arc::ptr_eq(&first, &b), is_b, "{what}");
            assert_eq!(tables_for(&slot), is_b, "{what}: tables checked");
            // A later lookup in another role keeps it.
            let later = pick(&slot, if is_b { 0x80 } else { 0x4 });
            assert!(Arc::ptr_eq(&first, &later), "{what}: kept");
        }
        // Views of a recording with B of it are its own.
        let (with_b, without) = (Slot::default(), Slot::default());
        with_b.guessed_at.store(from + 1, Relaxed);
        without.guessed_at.store(from + 1, Relaxed);
        pick(&with_b, 0x4);
        pick(&without, 0x80);
        assert_ne!(views_key(&with_b), views_key(&without));
        // A texture taken out of use (a list after the split used B): A for
        // all, from the frame of the stop for STOP_FRAMES frames.
        let stopped = PH[PH_STOPPED].load(Relaxed);
        assert!(pair.stop(from + 2));
        assert!(!pair.stop(from + 3), "once while it lasts");
        assert!(PH[PH_STOPPED].load(Relaxed) > stopped);
        let slot = Slot::default();
        slot.guessed_at.store(from + 4, Relaxed);
        assert!(Arc::ptr_eq(&pick(&slot, 0x4), &a), "stopped: A");
        let slot = Slot::default();
        slot.guessed_at.store(from + 2 + STOP_FRAMES, Relaxed);
        assert!(Arc::ptr_eq(&pick(&slot, 0x4), &b), "the stop over");
        TEST_PHASE.set(false);
        TEST_COPIES.set(false);
        drop((pair, a, b));
        release(this);
    }

    /// `=phase`: the host resource a title list resolves for a target (as
    /// `crate::draw::State::set_targets` and the clears do, told
    /// [`wanted`]) is B of a twinned texture; a lookup told nothing is A.
    #[test]
    fn a_target_bind_resolves_b() {
        let Some(host) = crate::host::host() else { return };
        let Some(this) = target() else { return };
        let Some((pair, b)) = title_pair(this) else {
            release(this);
            return;
        };
        TEST_PHASE.set(true);
        TEST_COPIES.set(true);
        let (bound, read) = (title_list(host, 0), title_list(host, 0));
        let as_target = {
            let _t = wanted(RENDER_TARGET);
            crate::resource::host_resource_in(this, &bound).map(raw)
        };
        assert_eq!(as_target, Some(raw(&b.texture)), "a target bind: B");
        assert_eq!(crate::resource::host_resource_in(this, &read).map(raw), Some(raw(&pair.a.texture)), "a lookup told nothing: A");
        TEST_PHASE.set(false);
        TEST_COPIES.set(false);
        bound.close();
        read.close();
        crate::resource::unpair(this as usize, &pair);
        drop((bound, read, pair, b));
        release(this);
    }

    /// `=phase`: a list after the split that used B of a texture takes it out
    /// of use; one before it counts its target lookups and whether it
    /// touched A.
    #[test]
    fn a_target_writer_after_the_split_takes_the_texture_out_of_use() {
        let Some((this, pair, b)) = real_pair() else { return };
        let from = pair.state.lock().unwrap().active_from;
        let on_b: HashMap<usize, Chosen> = [(pair.key, Chosen { copy: b.clone(), pair: Some(pair.clone()), q: B, target: true })].into();
        let on_a: HashMap<usize, Chosen> = [(pair.key, Chosen { copy: pair.a.clone(), pair: Some(pair.clone()), q: A, target: false })].into();
        let (targets, given) = (PH[PH_PRE_TARGETS].load(Relaxed), PH[PH_PRE_TARGETS_B].load(Relaxed));
        assert!(!phase_landed(&on_b, from + 5, Place::Before), "B only: clean");
        assert!(phase_landed(&on_a, from + 5, Place::Band), "A touched");
        assert!(PH[PH_PRE_TARGETS].load(Relaxed) > targets && PH[PH_PRE_TARGETS_B].load(Relaxed) > given);
        assert!(pair.state.lock().unwrap().uses_b(from + 6), "still in use");
        phase_landed(&on_a, from + 5, Place::After);
        assert!(pair.state.lock().unwrap().uses_b(from + 6), "A after the split is right");
        phase_landed(&on_b, from + 5, Place::After);
        assert!(!pair.state.lock().unwrap().uses_b(from + 6), "B after the split: out of use");
        assert!(pair.state.lock().unwrap().uses_b(from + 5 + STOP_FRAMES));
        drop((on_a, on_b, pair, b));
        release(this);
    }

    /// The split in use is the median of the last frames' splits, stable
    /// while nearly all lie close to it; a list counts as surely before it
    /// only some lists before it, nearer it is in the band.
    #[test]
    fn the_split_is_stable_with_a_tolerance_and_a_band() {
        let mut splits: VecDeque<u16> = (0..SPLIT_FRAMES).map(|i| [129, 133, 135, 133][i % 4]).collect();
        assert_eq!(stable_split(&splits), Some(133), "a wobble of a few lists");
        for s in splits.iter_mut().take(SPLIT_FRAMES - SPLIT_STABLE_OF + 1) {
            *s = 90;
        }
        assert_eq!(stable_split(&splits), None, "too many far from it");
        splits.truncate(SPLIT_FRAMES - 1);
        assert_eq!(stable_split(&splits), None, "too few frames");
        assert_eq!(place_of(127, 133), Place::Before);
        assert_eq!(place_of(128, 133), Place::Band);
        assert_eq!(place_of(133, 133), Place::Band);
        assert_eq!(place_of(134, 133), Place::After);
        assert_eq!(place_of(0, 3), Place::Band);
    }

    #[test]
    fn the_phase_line_reads_as_designed() {
        let mut ph = [0u64; PH_N];
        ph[PH_GIVEN_B] = 700;
        ph[PH_PRE_TARGETS] = 400;
        ph[PH_PRE_TARGETS_B] = 360;
        ph[PH_READ_CARRY] = 25;
        ph[PH_READ_CARRY_BYTES] = 250 << 20;
        ph[PH_SWITCH] = 90;
        ph[PH_SWITCH_BYTES] = 900 << 20;
        ph[PH_STOPPED] = 2;
        ph[PH_CLEAN] = 1000;
        ph[PH_BEFORE] = 1340;
        ph[PH_AFTER] = 890;
        let s = Summary {
            frames: 10,
            on: Some(On { phase: Some(PhaseLine { ph, split: Some(133) }), ..On::default() }),
            ..Summary::default()
        };
        let text = s.text();
        assert!(text.starts_with("frame twins (phase): "), "{text}");
        assert!(!text.contains("parity"), "{text}");
        assert!(
            text.contains(
                "split at title list 133; recordings x textures given B 70.0/frame; target uses (first lookups) before the split 40.0, after it 0.0/frame; \
                 target uses before the split given B 90.0 % of 40.0/frame; \
                 B->A read carries before the split 2.5/frame 25.0 MB; A->B carries 0.0/frame 0.0 MB; \
                 switch-over copies 9.0/frame 90.0 MB; textures taken out of use 2; \
                 lists clean 100.0 of 134.0 before the split (89.0 after it)/frame; frames without a stable split 0; "
            ),
            "{text}"
        );
    }

    /// `=phase`: the switch-over at the frame's first list after the split
    /// copies B to A for the pairs whose B this frame wrote and whose A is
    /// stale; not for a pair written in another frame, one whose A holds it,
    /// nor one on A for the frame (nothing wrote B).
    #[test]
    fn the_switch_over_copies_only_what_this_frame_wrote_into_b() {
        let mut pairs = Vec::new();
        let mut things = Vec::new();
        for _ in 0..3 {
            let Some((this, pair, b)) = real_pair() else { break };
            things.push((this, b));
            pairs.push(pair);
        }
        if pairs.len() < 3 {
            for (this, _) in things {
                release(this);
            }
            return;
        }
        let f = 77;
        // Written this frame, A stale.
        pairs[0].b_written.store(f, Relaxed);
        pairs[0].valid.store(1 << B, Relaxed);
        // Written the frame before (this frame on A).
        pairs[1].b_written.store(f - 1, Relaxed);
        pairs[1].valid.store(1 << B, Relaxed);
        // Written this frame, A holds it too.
        pairs[2].b_written.store(f, Relaxed);
        pairs[2].valid.store(1 << A | 1 << B, Relaxed);
        let switch = PH[PH_SWITCH].load(Relaxed);
        let carries = switch_over_of(&pairs, f);
        assert_eq!(carries.len(), 1);
        assert!(Arc::ptr_eq(&carries[0].from, &things[0].1) && Arc::ptr_eq(&carries[0].to, &pairs[0].a));
        assert_eq!(pairs[0].valid.load(Relaxed), 1 << A | 1 << B, "both hold it after");
        assert_eq!(pairs[1].valid.load(Relaxed), 1 << B);
        assert!(PH[PH_SWITCH].load(Relaxed) > switch);
        drop((carries, pairs));
        for (this, b) in things {
            drop(b);
            release(this);
        }
    }

    // ------------------------------------------ stage T1d: split, checks

    /// Uses of title textures `keys` in one list: (key, read, write, whole).
    fn uses_many(textures: &[(usize, bool, bool, bool)]) -> Uses {
        let mut u = Uses::new();
        u.program("[lead]");
        for &(key, read, write, whole) in textures {
            u.texture(key, read, write, whole, || {
                (Ident { at: key as u64, width: 64, height: 64, format: 28 }, 1 << 20, Facts { flags: 1, ..Facts::default() })
            });
        }
        u
    }

    #[test]
    fn the_split_is_where_the_draws_pass_the_share_and_only_crossing_textures_qualify() {
        let mut sim = Sim::new();
        // Each frame: title list 0 (10 draws) writes 1 whole; list 1 (80
        // draws, cut in two parts) is geometry; list 2 (10 draws) reads 1
        // and writes and reads 2. 88 % of the draws are passed by list 1.
        for frame in 1..=12 {
            let parity = (frame & 1) as u8;
            sim.list_part((10, false), parity, frame, frame, false, Some(&uses_many(&[(1, false, true, true)])), true);
            sim.list_part((60, false), parity, frame, frame, false, None, true);
            sim.list_part((20, true), parity, frame, frame, false, None, true);
            sim.list_part((10, false), parity, frame, frame, false, Some(&uses_many(&[(1, true, false, false), (2, true, true, true)])), true);
        }
        assert_eq!(sim.splits.back(), Some(&1));
        assert_eq!(sim.split(), Some(1));
        assert!(sim.crosses(&sim.textures[&1]), "written before the split, read after it");
        assert!(!sim.crosses(&sim.textures[&2]), "written and read after the split");
        assert_eq!(sim.textures[&1].ring.back().map(|f| (f.first_write, f.last_read)), Some((0, 2)), "positions are title lists, not parts");
        // The share of the draws before the split, counted per frame ended.
        assert_eq!(sim.window.split_draws, (90 * 4, 100 * 4));
        assert_eq!(crate::host::q2::beside::share_end(&[10, 80, 10], 88), Some(1));
        assert_eq!(crate::host::q2::beside::share_end(&[0, 0], 88), None);
        assert!(crosses_split(&sim.textures[&1].ring, 0));
        assert!(!crosses_split(&sim.textures[&1].ring, 2));
    }

    #[test]
    fn a_host_copy_another_texture_shares_is_not_carried_for_it() {
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        *a.twin_of.lock().unwrap() = Arc::downgrade(&pair);
        // B holds the content; another title texture (sharing A) reads A.
        pair.valid.store(1 << B, Relaxed);
        let other = this as usize + 8;
        let chosen: HashMap<usize, Chosen> = [(other, Chosen { copy: a.clone(), pair: None, q: A, target: false })].into();
        let mut sim = Sim::new();
        let carried = sim.real(A, 10, 10, false, Some(&uses_many(&[(other, true, false, false)])), &chosen);
        assert!(carried.is_empty(), "not the other's pair: no carry into A in its name");
        assert_eq!(pair.valid.load(Relaxed), 1 << B);
        // Its own texture's use is still carried.
        let own: HashMap<usize, Chosen> = [(this as usize, Chosen { copy: a.clone(), pair: None, q: A, target: false })].into();
        assert_eq!(sim.real(A, 10, 10, false, Some(&uses_many(&[(this as usize, true, false, false)])), &own).len(), 1);
        *a.twin_of.lock().unwrap() = Weak::new();
        drop((chosen, own, pair, a, b));
        release(this);
    }

    #[test]
    fn a_barrier_call_naming_a_texture_twice_is_counted() {
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        let t = |copy: &HostTexture| {
            crate::host::transition(
                &copy.texture,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_RENDER_TARGET,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_SOURCE,
            )
        };
        let before = T1D[D_DOUBLED].load(Relaxed);
        prelude_doubled(&[t(&a), t(&b)]);
        assert_eq!(T1D[D_DOUBLED].load(Relaxed), before);
        prelude_doubled(&[t(&a), t(&b), t(&a)]);
        assert!(T1D[D_DOUBLED].load(Relaxed) > before);
        drop((pair, a, b));
        release(this);
    }

    /// A texture's first level read back: its texels, 4x4 RGBA8.
    fn read_texels(host: &crate::host::Host, copy: &Arc<HostTexture>) -> Vec<[u8; 4]> {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        const COPY_SOURCE: u32 = 0x800;
        let list = host.new_list().expect("a host list");
        list.use_copy_for_test(copy, COPY_SOURCE);
        let readback: ID3D12Resource = {
            let mut made = None;
            // SAFETY: plain creation of a read-back buffer.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * 4,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
            }
            .expect("a read-back buffer");
            made.expect("a read-back buffer")
        };
        // SAFETY: an open list; the copy is in the copy source state the
        // list starts with; the buffer is ours.
        unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: copy.texture.GetDesc().Format, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                    },
                },
            };
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&copy.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the submission has run; 4 rows of 256 bytes.
        unsafe {
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 1024 }), Some(&mut mapped)).expect("mapped");
            let texels = (0..4)
                .flat_map(|r| (0..4).map(move |c| (r, c)))
                .map(|(r, c)| mapped.cast::<u8>().add(r * 256 + c * 4).cast::<[u8; 4]>().read())
                .collect();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            texels
        }
    }

    /// Clears `copy` to `value` in a list of its own.
    fn clear_to(host: &crate::host::Host, copy: &Arc<HostTexture>, value: [f32; 4]) {
        let list = host.new_list().expect("a host list");
        list.use_copy_for_test(copy, 0x4);
        let rtv = host.rtv(Some(&copy.texture), None);
        // SAFETY: an open list; a view of a live texture in the state the list has it in.
        unsafe { list.list.ClearRenderTargetView(rtv, &value, None) };
        list.close();
        host.execute(&[&list]);
    }

    /// The poison on the card: the walk finds A left stale by a whole write
    /// of B; the next prelude overwrites A with the marker (read back:
    /// magenta), tracked states true; a carry into A later restores it.
    #[test]
    fn a_poisoned_copy_shows_the_marker_until_a_carry_restores_it() {
        const RENDER_TARGET: u32 = 0x4;
        let Some(host) = crate::host::host() else { return };
        let _ = host.log_messages();
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        clear_to(host, &a, [0.25, 0.5, 0.75, 1.0]);
        clear_to(host, &b, [0.0, 1.0, 0.0, 1.0]);
        let key = this as usize;
        // B written whole by an odd list: A was valid, is stale now.
        pair.valid.store(1 << A, Relaxed);
        let mut sim = Sim::new();
        sim.poison_for_test = true;
        let chosen: HashMap<usize, Chosen> = [(key, Chosen { copy: b.clone(), pair: Some(pair.clone()), q: B, target: false })].into();
        assert!(sim.real(B, 9, 9, false, Some(&uses_many(&[(key, false, true, true)])), &chosen).is_empty());
        assert_eq!(pair.valid.load(Relaxed), 1 << B);
        assert_eq!(sim.poisons.len(), 1);
        assert!(Arc::ptr_eq(&sim.poisons[0], &a));
        // Its prelude: A poisoned; the list itself uses B.
        let list = host.new_list().expect("a host list");
        list.use_copy_for_test(&b, RENDER_TARGET);
        list.frame_twins.poisons.lock().unwrap().push_back(std::mem::take(&mut sim.poisons));
        let targets = T1D[D_POISONED].load(Relaxed);
        list.close();
        host.execute(&[&list]);
        assert!(T1D[D_POISONED].load(Relaxed) > targets);
        assert_eq!(a.state.load(Relaxed), RENDER_TARGET, "A's tracked state as it was");
        assert!(read_texels(host, &a).iter().all(|t| *t == [255, 0, 255, 255]), "A shows the marker");
        // A list using A again: the walk carries B into it, whole.
        let carry = carry_step(&pair, A, First::Read, false, false, false).expect("a carry");
        let list = host.new_list().expect("a host list");
        list.use_copy_for_test(&a, RENDER_TARGET);
        list.frame_twins.carries.lock().unwrap().push_back(vec![Carry { from: carry.1, to: a.clone() }]);
        list.close();
        host.execute(&[&list]);
        assert!(read_texels(host, &a).iter().all(|t| *t == [0, 255, 0, 255]), "A holds B's content again");
        assert_eq!(host.log_messages(), None);
        drop((chosen, pair, a, b));
        release(this);
    }

    /// The prelude's planning with a texture in both roles: carries A -> B
    /// and B -> A for one list (what a host copy shared by two title
    /// textures gave, run `tw2-dbg2`): the second is left out and counted,
    /// one barrier desc a texture, no error from the debug layer.
    #[test]
    fn a_carry_naming_a_texture_in_the_other_role_is_left_out() {
        const RENDER_TARGET: u32 = 0x4;
        let Some(host) = crate::host::host() else { return };
        let _ = host.log_messages();
        let Some((this, pair, b)) = real_pair() else { return };
        let a = pair.a.clone();
        clear_to(host, &a, [0.0, 0.0, 1.0, 1.0]);
        clear_to(host, &b, [1.0, 0.0, 0.0, 1.0]);
        let conflicts = T1D[D_CONFLICT].load(Relaxed);
        let doubled = T1D[D_DOUBLED].load(Relaxed);
        let list = host.new_list().expect("a host list");
        list.use_copy_for_test(&a, RENDER_TARGET);
        list.use_copy_for_test(&b, RENDER_TARGET);
        list.frame_twins
            .carries
            .lock()
            .unwrap()
            .push_back(vec![Carry { from: a.clone(), to: b.clone() }, Carry { from: b.clone(), to: a.clone() }]);
        list.close();
        TEST_COPIES.set(true);
        host.execute(&[&list]);
        TEST_COPIES.set(false);
        assert_eq!(T1D[D_CONFLICT].load(Relaxed), conflicts + 1);
        assert_eq!(T1D[D_DOUBLED].load(Relaxed), doubled);
        assert_eq!(host.log_messages(), None);
        assert_eq!((a.state.load(Relaxed), b.state.load(Relaxed)), (RENDER_TARGET, RENDER_TARGET));
        assert!(read_texels(host, &b).iter().all(|t| *t == [0, 0, 255, 255]), "the first carry made");
        drop((pair, a, b));
        release(this);
    }

    #[test]
    fn a_use_of_a_twinned_copy_with_no_list_refuses_it_and_a_look_does_not() {
        let Some(this) = target() else { return };
        let Some((pair, b)) = title_pair(this) else {
            release(this);
            return;
        };
        TEST_COPIES.set(true);
        assert!(crate::resource::look_copy(this).is_some());
        {
            let _look = crate::resource::looking();
            assert!(crate::resource::host_copy(this).is_some());
        }
        assert!(!pair.demoted(), "a description, or a texture pass, refuses nothing");
        assert!(crate::resource::host_copy(this).is_some());
        assert!(pair.demoted(), "a use of the copy with no list refuses it");
        TEST_COPIES.set(false);
        let lines = site_lines(1);
        assert!(lines.iter().any(|l| l.contains("twins.rs") && l.contains("(uses the copy: texture refused)")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("twins.rs") && l.contains("(description only)")), "{lines:?}");
        crate::resource::unpair(this as usize, &pair);
        drop((pair, b));
        release(this);
    }
}
