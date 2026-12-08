//! The game's passes by who records them (`DARNER_PASS_TABLE=1`; off by
//! default, on with `DARNER_FRAME_TWINS=phase` and `DARNER_FRAME_BESIDE=2`).
//!
//! Why: the game renders fixed passes in a fixed order every frame: early
//! work, geometry (~89 % of the draws), then lighting and post. Second
//! texture copies (`crate::twins`, `=phase`) and the held tail
//! (`crate::host::q2::hold`) need to know whether a list is before or after
//! the split between geometry and lighting. Learned from draw counts, the
//! split is a statistic that is known only at submission and wobbles from
//! frame to frame (runs saw 116, 129, 133, 135 and 153). The code that
//! records a list does not wobble: the pass a list belongs to is decided by
//! where in the game it is recorded.
//!
//! So at the game's reset of a list, on its thread, where a thin recording
//! starts (`crate::list::thin::Recording`), the call site is taken
//! ([`capture`]): the return addresses of the first [`depth`] frames
//! outside our image (`RtlCaptureStackBackTrace`; the game's engine records
//! through a common wrapper, so one frame names the wrapper only), relative
//! to the game's image base so they are the same in every run, folded into
//! one key. No allocation, no symbol lookup.
//!
//! At submission ([`submitted`], ahead of the twins' walk, in the card's
//! order) each list lands at its position in the frame. When the frame ends,
//! that frame's own split is the list by which [`SHARE`] % of its draws have
//! passed, and every key is counted as landing before (at or before it) or
//! after it. A key seen in [`FREEZE_FRAMES`] frames is frozen: Before if at
//! least [`SURE_PERCENT`] % of its landings were before and none after
//! within [`NEAR`] lists of the split, After likewise, else Mixed. A frozen
//! key changes only after [`CONTRADICTIONS`] contradictions in a row; it is
//! then learned anew.
//!
//! What is read ([`phase_of`], [`split_position`], [`ready`]): the split of
//! a frame is exact, the position of its first list whose key is After.
//! Ready once [`READY_PERCENT`] % of a frame's lists have a frozen Before or
//! After key; until then the users keep their statistics.
//!
//! The frozen table is written to `%LOCALAPPDATA%\darner\passes-<hash>.txt`
//! (the hash of the game image's size and time stamp) at the end of the run
//! and every [`EVERY`] frames, and read at the first submission, so later
//! runs are ready from their first frame (`DARNER_PASS_TABLE_FILE=0`: no
//! file).
//!
//! shortcut: a recording's continued parts (cuts) take the key of the part
//! before them, which is the same recording's.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};

/// The share of a frame's draws, in percent, its split is where it passes.
const SHARE: u32 = 88;
/// Frames a key is seen in before it freezes.
const FREEZE_FRAMES: u32 = 64;
/// The share of a key's landings on one side it needs to be that side.
const SURE_PERCENT: u64 = 98;
/// Lists either side of a frame's split counted as near it.
const NEAR: u16 = 2;
/// Contradictions in a row that make a frozen key learned anew.
const CONTRADICTIONS: u8 = 8;
/// The share of a frame's lists with a frozen Before or After key for
/// [`ready`].
const READY_PERCENT: usize = 95;
/// Frames between log lines and file writes.
const EVERY: u64 = 2000;
/// The most keys learned.
const KEYS_MOST: usize = 1 << 16;
/// Return addresses captured: ours first, then the game's.
const CAPTURED: usize = 24;
/// The most game frames a key folds ([`depth`]); the deep key always has
/// this many.
const DEEP: usize = 8;

/// Whether the table is kept: `DARNER_PASS_TABLE=1`, or a switch that
/// reads it.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("DARNER_PASS_TABLE").is_ok_and(|v| v.trim() == "1")
            || crate::twins::phase()
            || crate::host::q2::hold::asked();
        if on {
            tracing::info!(
                depth = depth(),
                file = file_on(),
                "DARNER_PASS_TABLE: the game's lists placed before or after the frame's split by the call site that records them"
            );
        }
        on
    })
}

/// `DARNER_PASS_TABLE_DEPTH` (4, 1 to 8): the game frames a key folds.
fn depth() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_PASS_TABLE_DEPTH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).clamp(1, DEEP))
}

/// `DARNER_PASS_TABLE_FILE=0`: the table is neither read nor written.
fn file_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DARNER_PASS_TABLE_FILE").as_deref().map(str::trim) != Ok("0"))
}

/// Where a list belongs in its frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    Before,
    After,
    /// Not frozen yet, frozen Mixed, or no key.
    Unknown,
}

/// What a frozen key is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Before,
    After,
    Mixed,
}

impl Class {
    fn word(self) -> &'static str {
        match self {
            Class::Before => "before",
            Class::After => "after",
            Class::Mixed => "mixed",
        }
    }
}

// ------------------------------------------------------------- the capture

/// The keys of a recording: at [`depth`] game frames, and at [`DEEP`] (for
/// the log: whether the depth tells lists apart). 0: none taken.
#[derive(Default)]
pub(crate) struct Slot {
    key: AtomicU64,
    deep: AtomicU64,
}

/// Captures, game frames taken, and of them inside the game's image.
static CAPTURES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The keys of the call site recording now ([`Slot`]), `[0, 0]` without the
/// switch. On the game's thread at its reset of a list.
#[inline(never)]
pub(crate) fn capture() -> [u64; 2] {
    if !on() {
        return [0; 2];
    }
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let mut raw = [std::ptr::null_mut(); CAPTURED];
    // SAFETY: a buffer of as many entries as asked for; the walk stops at
    // what it cannot unwind.
    let n = unsafe { RtlCaptureStackBackTrace(1, raw.len() as u32, raw.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let (from, to) = ours();
    let (base, end) = game_image();
    let keys = fold(raw[..n].iter().map(|&f| f as u64), (from as u64, to as u64), (base, end), depth());
    CAPTURES[0].fetch_add(1, Relaxed);
    CAPTURES[1].fetch_add(u64::from(keys.2), Relaxed);
    CAPTURES[2].fetch_add(u64::from(keys.3), Relaxed);
    [keys.0, keys.1]
}

/// The keys of return addresses `frames`: those inside `ours` at the top
/// skipped, the next `depth` (and [`DEEP`]) folded, made relative to the
/// game's image `game` where inside it; with the frames taken and of them
/// inside the game.
fn fold(frames: impl Iterator<Item = u64>, ours: (u64, u64), game: (u64, u64), depth: usize) -> (u64, u64, u32, u32) {
    const FNV: u64 = 0xcbf2_9ce4_8422_2325;
    let (mut key, mut deep, mut taken, mut inside) = (FNV, FNV, 0u32, 0u32);
    for a in frames.skip_while(|a| (ours.0..ours.1).contains(a)).take(DEEP) {
        let rel = if (game.0..game.1).contains(&a) {
            inside += 1;
            a - game.0
        } else {
            // (Outside the game: not the same in another run.)
            a | 1 << 63
        };
        let mix = |h: u64| (h ^ rel).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
        deep = mix(deep);
        if (taken as usize) < depth {
            key = mix(key);
        }
        taken += 1;
    }
    if taken == 0 { (0, 0, 0, 0) } else { (key | 1, deep | 1, taken, inside) }
}

/// Where our own code lies: from, to.
fn ours() -> (usize, usize) {
    static OURS: OnceLock<(usize, usize)> = OnceLock::new();
    *OURS.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
        };
        const FLAGS: u32 = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        let mut module = std::ptr::null_mut();
        // SAFETY: an address of ours, and room for the answer.
        if unsafe { GetModuleHandleExW(FLAGS, ours as *const u16, &mut module) } == 0 {
            return (0, 0);
        }
        let base = module as usize;
        // SAFETY: a loaded image's headers: e_lfanew at 0x3c, and in the
        // optional header (24 bytes after the signature) SizeOfImage at 56.
        let size = unsafe {
            let nt = base + std::ptr::read_unaligned((base + 0x3c) as *const u32) as usize;
            std::ptr::read_unaligned((nt + 24 + 56) as *const u32) as usize
        };
        (base, base + size)
    })
}

/// The game's image, `[base, end)` (`(0, 0)` until the loader names it).
fn game_image() -> (u64, u64) {
    static IMAGE: OnceLock<(u64, u64)> = OnceLock::new();
    if let Some(&image) = IMAGE.get() {
        return image;
    }
    match crate::remote::title_image() {
        Some(image) => *IMAGE.get_or_init(|| image),
        None => (0, 0),
    }
}

/// A recording's keys are on host list `slot` (on the thread translating
/// it, ahead of each piece: the host list stays the recording's until it
/// ends).
#[cfg_attr(test, allow(dead_code))]
pub(crate) fn tag(slot: &Slot, keys: [u64; 2]) {
    if keys[0] != 0 {
        slot.key.store(keys[0], Relaxed);
        slot.deep.store(keys[1], Relaxed);
    }
}

/// The key on host list `slot` ([`tag`]).
pub(crate) fn key_of(slot: &Slot) -> u64 {
    slot.key.load(Relaxed)
}

// ---------------------------------------------------------------- the table

/// What is known of one key.
#[derive(Clone, Debug)]
struct Entry {
    before: u32,
    after: u32,
    /// Landings before the split within [`NEAR`] lists of it, and after.
    near_before: u32,
    near_after: u32,
    /// Frames it was seen in, the last of them.
    frames: u32,
    last_frame: u64,
    /// Positions it landed at.
    lo: u16,
    hi: u16,
    /// Landings since the start (or since it was read from the file).
    uses: u64,
    frozen: Option<Class>,
    /// Contradictions in a row of what it is frozen as.
    against: u8,
}

impl Entry {
    fn new() -> Self {
        Entry {
            before: 0,
            after: 0,
            near_before: 0,
            near_after: 0,
            frames: 0,
            last_frame: 0,
            lo: u16::MAX,
            hi: 0,
            uses: 0,
            frozen: None,
            against: 0,
        }
    }

    /// It landed at `pos` of `frame`, whose split was `split`.
    fn land(&mut self, frame: u64, pos: u16, split: u16) -> Landed {
        let before = pos <= split;
        self.uses += 1;
        self.lo = self.lo.min(pos);
        self.hi = self.hi.max(pos);
        if let Some(class) = self.frozen {
            let wrong = matches!((class, before), (Class::Before, false) | (Class::After, true));
            if !wrong {
                self.against = 0;
                return Landed::Fine;
            }
            self.against += 1;
            if self.against < CONTRADICTIONS {
                return Landed::Contradicted;
            }
            let uses = self.uses;
            *self = Entry::new();
            self.uses = uses;
            return Landed::Changed;
        }
        if before {
            self.before += 1;
            self.near_before += u32::from(pos + NEAR > split);
        } else {
            self.after += 1;
            self.near_after += u32::from(pos <= split.saturating_add(NEAR));
        }
        if self.last_frame != frame {
            self.last_frame = frame;
            self.frames += 1;
        }
        Landed::Fine
    }

    /// What it is, once seen in [`FREEZE_FRAMES`] frames.
    fn classify(&self) -> Option<Class> {
        if self.frames < FREEZE_FRAMES {
            return None;
        }
        let n = u64::from(self.before) + u64::from(self.after);
        Some(if u64::from(self.before) * 100 >= SURE_PERCENT * n && self.near_after == 0 {
            Class::Before
        } else if u64::from(self.after) * 100 >= SURE_PERCENT * n && self.near_before == 0 {
            Class::After
        } else {
            Class::Mixed
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Landed {
    Fine,
    Contradicted,
    Changed,
}

/// One list of the frame being submitted.
struct Landing {
    key: u64,
    deep: u64,
    pos: u16,
    draws: u32,
}

/// Counts over the frames since the last line.
#[derive(Default)]
struct Window {
    frames: u64,
    lists: u64,
    unknown: u64,
    mixed: u64,
    contradicted: u64,
    changed: u64,
    /// The frames' exact splits: least, most, and frames with one.
    split: Option<(u16, u16)>,
    split_frames: u64,
    /// Distinct keys a frame, summed (at the depth, and deep), and frames
    /// whose lists all had one key.
    distinct: u64,
    distinct_deep: u64,
    one_key: u64,
}

struct Table {
    keys: HashMap<u64, Entry>,
    /// The frame being submitted, its positions, and its lists so far.
    frame: u64,
    ords: crate::host::q2::beside::Ordinals,
    lists: Vec<Landing>,
    /// The keys of the last list (a continued part takes them).
    last: (u64, u64),
    /// The frame's first list whose key is After.
    first_after: Option<u16>,
    /// Read from the frame before ([`ready`]).
    ready: bool,
    frames: u64,
    window: Window,
    contradicted: u64,
    changed: u64,
    /// Ready was said.
    told: bool,
    /// The statics are kept (not in tests).
    publish: bool,
}

impl Table {
    fn new(publish: bool) -> Self {
        Table {
            keys: HashMap::new(),
            frame: 0,
            ords: Default::default(),
            lists: Vec::new(),
            last: (0, 0),
            first_after: None,
            ready: false,
            frames: 0,
            window: Window::default(),
            contradicted: 0,
            changed: 0,
            told: false,
            publish,
        }
    }

    fn class(&self, key: u64) -> Option<Class> {
        self.keys.get(&key).and_then(|e| e.frozen)
    }

    /// A submission of `frame`: its title lists in order, each as its keys,
    /// draws, and whether it continues the part before it.
    fn submission(&mut self, frame: u64, lists: impl Iterator<Item = ([u64; 2], u32, bool)>) {
        if frame < self.frame {
            return;
        }
        if frame > self.frame {
            if self.frame != 0 {
                self.frame_done();
            }
            self.frame = frame;
            self.first_after = None;
            if self.publish {
                SPLIT.store(u32::MAX, Relaxed);
            }
        }
        for (keys, draws, continued) in lists {
            let (key, deep) = if continued { self.last } else { (keys[0], keys[1]) };
            self.last = (key, deep);
            let pos = self.ords.take(frame, continued);
            self.lists.push(Landing { key, deep, pos, draws });
            if self.ready && self.first_after.is_none() && self.class(key) == Some(Class::After) {
                self.first_after = Some(pos);
                if self.publish {
                    SPLIT.store(u32::from(pos), Relaxed);
                }
            }
        }
    }

    /// The frame submitted ends: its lists are learned at its own split.
    fn frame_done(&mut self) {
        let lists = std::mem::take(&mut self.lists);
        self.frames += 1;
        let most = lists.iter().map(|l| usize::from(l.pos)).max().unwrap_or(0);
        let mut draws = vec![0u32; most + 1];
        for l in &lists {
            draws[usize::from(l.pos)] = draws[usize::from(l.pos)].saturating_add(l.draws);
        }
        let w = &mut self.window;
        w.frames += 1;
        w.lists += lists.len() as u64;
        if let Some(p) = self.first_after {
            w.split = Some(w.split.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))));
            w.split_frames += 1;
        }
        let distinct = |f: fn(&Landing) -> u64| {
            let mut ks: Vec<u64> = lists.iter().map(f).collect();
            ks.sort_unstable();
            ks.dedup();
            ks.len() as u64
        };
        let d = distinct(|l| l.key);
        w.distinct += d;
        w.distinct_deep += distinct(|l| l.deep);
        w.one_key += u64::from(d <= 1 && lists.len() > 1);
        let mut moved: Vec<(u64, Option<Class>)> = Vec::new();
        if let Some(split) = crate::host::q2::beside::share_end(&draws, SHARE) {
            for l in lists.iter().filter(|l| l.key != 0) {
                if !self.keys.contains_key(&l.key) && self.keys.len() >= KEYS_MOST {
                    continue;
                }
                let e = self.keys.entry(l.key).or_insert_with(Entry::new);
                match e.land(self.frame, l.pos, split) {
                    Landed::Fine => {}
                    Landed::Contradicted => {
                        self.window.contradicted += 1;
                        self.contradicted += 1;
                    }
                    Landed::Changed => {
                        self.window.contradicted += 1;
                        self.contradicted += 1;
                        self.window.changed += 1;
                        self.changed += 1;
                        moved.push((l.key, None));
                    }
                }
                if e.frozen.is_none()
                    && let Some(class) = e.classify()
                {
                    e.frozen = Some(class);
                    moved.push((l.key, Some(class)));
                }
            }
        }
        let (mut sure, mut mixed, mut unknown) = (0usize, 0u64, 0u64);
        for l in &lists {
            match self.class(l.key) {
                Some(Class::Before | Class::After) => sure += 1,
                Some(Class::Mixed) => mixed += 1,
                None => unknown += 1,
            }
        }
        self.window.mixed += mixed;
        self.window.unknown += unknown;
        self.ready = !lists.is_empty() && sure * 100 >= READY_PERCENT * lists.len();
        if self.publish {
            READY.store(self.ready, Relaxed);
            if !moved.is_empty() {
                let mut frozen = FROZEN.write().unwrap_or_else(|e| e.into_inner());
                let frozen = frozen.get_or_insert_with(HashMap::new);
                for (key, class) in moved {
                    match class {
                        Some(c) => frozen.insert(key, c),
                        None => frozen.remove(&key),
                    };
                }
            }
            let first = self.ready && !self.told;
            if first || self.frames.is_multiple_of(EVERY) {
                self.told |= self.ready;
                tracing::info!("{}", self.line(if first { " (ready)" } else { "" }));
                self.window = Window::default();
                if self.frames.is_multiple_of(EVERY) {
                    let text = self.text();
                    if let Some(path) = file() {
                        // (Off the submission thread.)
                        let _ = std::thread::Builder::new().name("darner-passes".into()).spawn(move || save(&path, &text));
                    }
                }
            }
        }
    }

    /// The log line of the window.
    fn line(&self, why: &str) -> String {
        let w = &self.window;
        let f = w.frames.max(1) as f64;
        let count = |c: Class| self.keys.values().filter(|e| e.frozen == Some(c)).count();
        let [captures, taken, inside] = CAPTURES.each_ref().map(|c| c.load(Relaxed));
        let mean_distinct = w.distinct as f64 / f;
        let mixed_at = self
            .keys
            .values()
            .filter(|e| e.frozen == Some(Class::Mixed) && e.lo <= e.hi)
            .fold(None, |r: Option<(u16, u16)>, e| Some(r.map_or((e.lo, e.hi), |(lo, hi)| (lo.min(e.lo), hi.max(e.hi)))));
        format!(
            "pass table{why}: keys {} (frozen before {}, after {}, mixed {} landing at {}; depth {}); a frame: lists {:.1}, unknown {:.1}, mixed {:.1}, \
             distinct keys {:.1} (8 frames deep {:.1}){}, frames with one key {}; contradictions {} ({} since the start), keys learned anew {} ({}); \
             split this frame {}, over the window {} in {} of {} frames; ready {}; captures {} with {:.2} game frames ({:.2} inside its image)",
            self.keys.len(),
            count(Class::Before),
            count(Class::After),
            count(Class::Mixed),
            mixed_at.map_or("-".to_owned(), |(lo, hi)| format!("{lo}..{hi}")),
            depth(),
            w.lists as f64 / f,
            w.unknown as f64 / f,
            w.mixed as f64 / f,
            mean_distinct,
            w.distinct_deep as f64 / f,
            if mean_distinct < 2.0 && w.frames > 0 { " (the depth is too shallow: one key for all lists)" } else { "" },
            w.one_key,
            w.contradicted,
            self.contradicted,
            w.changed,
            self.changed,
            self.first_after.map_or("none".to_owned(), |p| p.to_string()),
            w.split.map_or("none".to_owned(), |(lo, hi)| format!("{lo}..{hi}")),
            w.split_frames,
            w.frames,
            self.ready,
            captures,
            taken as f64 / captures.max(1) as f64,
            inside as f64 / captures.max(1) as f64,
        )
    }

    /// The frozen keys as the file holds them.
    fn text(&self) -> String {
        let mut keys: Vec<(&u64, &Entry)> = self.keys.iter().filter(|(_, e)| e.frozen.is_some()).collect();
        keys.sort_unstable_by_key(|(k, _)| **k);
        let mut text = format!("# darner pass table: key, phase, uses; depth={}\n", depth_of_file());
        for (key, e) in keys {
            text.push_str(&format!("{key:016x} {} {}\n", e.frozen.map_or("mixed", Class::word), e.uses));
        }
        text
    }

    /// Reads the frozen keys of `text` (a file of the same depth); how many.
    fn load(&mut self, text: &str) -> usize {
        let mut lines = text.lines();
        if lines.next().and_then(|h| h.rsplit_once("depth=")).and_then(|(_, d)| d.trim().parse::<usize>().ok()) != Some(depth_of_file()) {
            return 0;
        }
        let mut n = 0;
        for line in lines {
            let mut words = line.split_whitespace();
            let (Some(key), Some(class), Some(uses)) = (words.next(), words.next(), words.next()) else { continue };
            let (Ok(key), Ok(uses)) = (u64::from_str_radix(key, 16), uses.parse::<u64>()) else { continue };
            let class = match class {
                "before" => Class::Before,
                "after" => Class::After,
                "mixed" => Class::Mixed,
                _ => continue,
            };
            let mut e = Entry::new();
            e.frozen = Some(class);
            e.uses = uses;
            e.frames = FREEZE_FRAMES;
            self.keys.insert(key, e);
            n += 1;
        }
        if self.publish {
            let mut frozen = FROZEN.write().unwrap_or_else(|e| e.into_inner());
            let frozen = frozen.get_or_insert_with(HashMap::new);
            for (k, e) in &self.keys {
                if let Some(c) = e.frozen {
                    frozen.insert(*k, c);
                }
            }
        }
        n
    }
}

/// The depth a file is of ([`depth`]; the tests' 4).
fn depth_of_file() -> usize {
    if cfg!(test) { 4 } else { depth() }
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);
/// The frozen keys, for [`phase_of`] on any thread.
static FROZEN: RwLock<Option<HashMap<u64, Class>>> = RwLock::new(None);
static READY: AtomicBool = AtomicBool::new(false);
/// This frame's first list whose key is After (`u32::MAX`: none yet).
static SPLIT: AtomicU32 = AtomicU32::new(u32::MAX);

thread_local! {
    static FRAME: Cell<u64> = const { Cell::new(0) };
}

/// The submission this thread sends next is of the game's frame `frame`
/// (`crate::streamline::render_submit_begin`).
pub(crate) fn title_frame(frame: u64) {
    if on() {
        FRAME.set(frame);
    }
}

/// A submission: its title lists in order, each as its host list's keys
/// ([`Slot`]), draws, and whether it continues the part before it. On the
/// thread that sends it, before `crate::twins::walk` (the submission lock
/// orders them).
pub(crate) fn submitted<'a>(lists: impl Iterator<Item = (&'a Slot, u32, bool)>) {
    if !on() {
        return;
    }
    let frame = FRAME.get();
    if frame == 0 {
        return;
    }
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let table = table.get_or_insert_with(|| {
        let mut t = Table::new(true);
        if let Some(path) = file()
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            let n = t.load(&text);
            tracing::info!(keys = n, path = %path.display(), "pass table read");
        }
        t
    });
    table.submission(frame, lists.map(|(slot, draws, continued)| ([slot.key.load(Relaxed), slot.deep.load(Relaxed)], draws, continued)));
}

/// Where a list recorded at the call site of key `key` belongs.
pub(crate) fn phase_of(key: u64) -> Phase {
    if key == 0 {
        return Phase::Unknown;
    }
    match FROZEN.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key).copied()) {
        Some(Class::Before) => Phase::Before,
        Some(Class::After) => Phase::After,
        _ => Phase::Unknown,
    }
}

/// The current frame's split: the position of its first list whose key is
/// After, once one was submitted (exact per frame).
pub(crate) fn split_position() -> Option<u16> {
    u16::try_from(SPLIT.load(Relaxed)).ok()
}

/// Whether [`READY_PERCENT`] % of the last frame's lists had a frozen Before
/// or After key (fixed for a frame: decided as it begins).
pub(crate) fn ready() -> bool {
    on() && READY.load(Relaxed)
}

/// The end of the game's run: the table written.
pub(crate) fn at_exit() {
    if !on() {
        return;
    }
    let text = TABLE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|t| {
        tracing::info!("{}", t.line(" (at exit)"));
        t.text()
    });
    if let (Some(text), Some(path)) = (text, file()) {
        save(&path, &text);
    }
}

/// The table's file, once the game's image is known.
fn file() -> Option<PathBuf> {
    if !file_on() {
        return None;
    }
    let (base, end) = game_image();
    if base == 0 || end <= base {
        return None;
    }
    // SAFETY: the game's mapped image: e_lfanew at 0x3c, TimeDateStamp 8
    // bytes into the headers, SizeOfImage 56 into the optional header.
    let (stamp, size) = unsafe {
        let nt = base as usize + std::ptr::read_unaligned((base as usize + 0x3c) as *const u32) as usize;
        (std::ptr::read_unaligned((nt + 8) as *const u32), std::ptr::read_unaligned((nt + 24 + 56) as *const u32))
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in size.to_le_bytes().into_iter().chain(stamp.to_le_bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("darner");
    Some(dir.join(format!("passes-{h:016x}.txt")))
}

fn save(path: &Path, text: &str) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(path, text) {
        tracing::warn!(path = %path.display(), error = %e, "pass table not written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEFORE: u64 = 0x11;
    const AFTER: u64 = 0x21;
    const EDGE: u64 = 0x31;

    /// A frame of 10 lists: 5 before (100 draws each) and 5 after (5 each):
    /// its split is list 4. `edge`: where key EDGE lands.
    fn frame(t: &mut Table, frame: u64, edge: u16) {
        let mut lists: Vec<([u64; 2], u32, bool)> = Vec::new();
        for pos in 0..10u16 {
            let key = if pos == edge {
                EDGE
            } else if pos < 5 {
                BEFORE
            } else {
                AFTER
            };
            lists.push(([key, key], if pos < 5 { 100 } else { 5 }, false));
        }
        t.submission(frame, lists.into_iter());
    }

    #[test]
    fn stable_keys_freeze_and_a_mixed_one_stays_mixed() {
        let mut t = Table::new(false);
        // (A frame is learned as the next one is submitted.)
        for f in 1..=FREEZE_FRAMES as u64 {
            // (EDGE lands on the split, then just after it.)
            frame(&mut t, f, if f % 2 == 0 { 4 } else { 5 });
        }
        assert_eq!(t.class(BEFORE), None, "not before 64 frames of it");
        frame(&mut t, FREEZE_FRAMES as u64 + 1, 4);
        assert_eq!(t.class(BEFORE), Some(Class::Before));
        assert_eq!(t.class(AFTER), Some(Class::After));
        assert_eq!(t.class(EDGE), Some(Class::Mixed));
        // 9 of 10 lists sure: under 95 %.
        assert!(!t.ready);
    }

    #[test]
    fn near_the_split_on_the_wrong_side_is_mixed() {
        let mut t = Table::new(false);
        for f in 1..=FREEZE_FRAMES as u64 + 1 {
            // (EDGE is before, once just after the split.)
            frame(&mut t, f, if f == 3 { 5 } else { 1 });
        }
        assert_eq!(t.class(EDGE), Some(Class::Mixed));
    }

    #[test]
    fn a_frozen_key_changes_after_eight_contradictions_in_a_row() {
        let mut t = Table::new(false);
        for f in 1..=FREEZE_FRAMES as u64 + 1 {
            frame(&mut t, f, 1);
        }
        assert_eq!(t.class(EDGE), Some(Class::Before));
        assert!(t.ready);
        let mut f = FREEZE_FRAMES as u64 + 2;
        for _ in 0..7 {
            frame(&mut t, f, 8);
            f += 1;
        }
        // (The frame learned is the one before the frame submitted.)
        frame(&mut t, f, 1);
        f += 1;
        assert_eq!(t.contradicted, 7);
        assert_eq!(t.class(EDGE), Some(Class::Before), "a confirmation resets the run");
        for _ in 0..9 {
            frame(&mut t, f, 8);
            f += 1;
        }
        assert_eq!(t.changed, 1);
        assert_eq!(t.class(EDGE), None, "learned anew");
    }

    #[test]
    fn the_split_is_the_first_after_list_of_the_frame() {
        let mut t = Table::new(false);
        for f in 1..=FREEZE_FRAMES as u64 + 2 {
            frame(&mut t, f, 2);
        }
        assert!(t.ready);
        assert_eq!(t.first_after, Some(5));
        // A frame whose geometry runs longer: the split moves with it.
        let f = FREEZE_FRAMES as u64 + 3;
        let keys = [BEFORE, BEFORE, BEFORE, BEFORE, BEFORE, BEFORE, BEFORE, AFTER, AFTER];
        t.submission(f, keys[..3].iter().map(|&k| ([k, k], 10, false)));
        assert_eq!(t.first_after, None, "none yet");
        t.submission(f, keys[3..].iter().map(|&k| ([k, k], 10, false)));
        assert_eq!(t.first_after, Some(7));
        // A continued part keeps its recording's key.
        t.submission(f + 1, [([BEFORE, BEFORE], 1, false), ([AFTER, AFTER], 1, true)].into_iter());
        assert_eq!(t.first_after, None);
    }

    #[test]
    fn the_file_gives_back_the_frozen_keys() {
        let mut t = Table::new(false);
        for f in 1..=FREEZE_FRAMES as u64 + 1 {
            frame(&mut t, f, if f % 2 == 0 { 4 } else { 5 });
        }
        let path = std::env::temp_dir().join(format!("darner-passes-test-{}.txt", std::process::id()));
        save(&path, &t.text());
        let mut back = Table::new(false);
        assert_eq!(back.load(&std::fs::read_to_string(&path).unwrap()), 3);
        let _ = std::fs::remove_file(&path);
        for key in [BEFORE, AFTER, EDGE] {
            assert_eq!(back.class(key), t.class(key));
            assert_eq!(back.keys[&key].uses, t.keys[&key].uses);
        }
        assert_eq!(Table::new(false).load(&t.text().replace("depth=4", "depth=8")), 0, "another depth");
        frame(&mut back, 1, 4);
        frame(&mut back, 2, 4);
        assert_eq!(back.first_after, None, "9 of 10 sure: not ready");
        // With every key sure, ready after its first frame.
        let mut t = Table::new(false);
        for f in 1..=FREEZE_FRAMES as u64 + 1 {
            frame(&mut t, f, 1);
        }
        let mut sure = Table::new(false);
        sure.load(&t.text());
        frame(&mut sure, 1, 1);
        assert!(!sure.ready);
        frame(&mut sure, 2, 1);
        assert!(sure.ready);
        assert_eq!(sure.first_after, Some(5));
    }

    #[test]
    fn keys_skip_our_frames_and_are_relative_to_the_game() {
        let ours = (0x1000, 0x2000);
        let game = (0x10_0000, 0x20_0000);
        let a = fold([0x1100, 0x1200, 0x10_0010, 0x10_0020].into_iter(), ours, game, 4);
        let b = fold([0x1300, 0x18_0000 - 0x8_0000 + 0x10, 0x10_0020].into_iter(), ours, (0x10_0000, 0x20_0000), 4);
        assert_eq!((a.0, a.2, a.3), (b.0, 2, 2));
        let moved = fold([0x1100, 0x30_0010, 0x30_0020].into_iter(), ours, (0x30_0000, 0x40_0000), 4);
        assert_eq!(moved.0, a.0, "the same site where the game lies elsewhere");
        let shallow = fold([0x10_0010, 0x10_0020, 0x10_0030].into_iter(), ours, game, 1);
        assert_eq!(shallow.0, fold([0x10_0010, 0x10_0099].into_iter(), ours, game, 1).0);
        assert_ne!(shallow.1, fold([0x10_0010, 0x10_0099].into_iter(), ours, game, 1).1);
        assert_eq!(fold([0x1100].into_iter(), ours, game, 4), (0, 0, 0, 0));
    }
}
