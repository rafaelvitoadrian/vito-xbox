//! `DARNER_FRAME_BESIDE=2` (T2d): frame N's tail held so frame N+1's early
//! and geometry submissions go to the direct queue ahead of it.
//!
//! The split of a frame is the first submission holding a title list at or
//! after the frame's split list (learned here: the title list by which 88 %
//! of a frame's draws have passed, the median of the last 32 frames if most
//! of them agree; or `DARNER_FRAME_BESIDE_SPLIT=<list>`). From there on frame
//! N's pieces form the tail: its compute pieces are sent at once where what
//! they wait for on the card has been sent, its direct pieces (and the
//! compute pieces behind them) are held, in order, as already recorded and
//! closed lists ([`Hold`]). Frame N+1's submissions before its own split,
//! direct ones alone, are sent ahead of them; before each, the held pieces
//! whose wait for the compute queue has completed slot in. Everything held
//! goes out, in order, at N+1's split, at a release (the reasons are
//! [`Reason`]), or when it has been held [`hold_ms`] (a thread of its own,
//! `darner-hold`, sees to that when nothing else comes).
//!
//! The order logic is here, pure; what it holds and sends is `super`'s
//! (`super::send_overlap`, `super::release`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `DARNER_FRAME_BESIDE=2` is asked for (`=1` with
/// `DARNER_FRAME_BESIDE_REORDER=1` is the same: frame twins accept `=1` only).
pub(crate) fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| match std::env::var("DARNER_FRAME_BESIDE").as_deref().map(str::trim) {
        Ok("2") => true,
        Ok("1") => std::env::var("DARNER_FRAME_BESIDE_REORDER").is_ok_and(|v| v.trim() == "1"),
        _ => false,
    })
}

/// `DARNER_FRAME_BESIDE=2` in force: asked for, with everything `=1` needs.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !asked() {
            return false;
        }
        if !super::beside_run() {
            tracing::warn!("DARNER_FRAME_BESIDE=2 is left off: it needs what =1 needs");
            return false;
        }
        // (Second copies keep N+1's targets apart from what N's tail reads;
        // with them the draws are counted by list, which the split needs:
        // without, run `bd-2` counted none and never learned it.)
        if !crate::twins::copies() {
            tracing::warn!("DARNER_FRAME_BESIDE=2 is left off: it needs DARNER_FRAME_TWINS=phase (or =1)");
            return false;
        }
        tracing::info!(
            hold_ms = hold_ms().as_millis() as u64,
            split = ?split_fixed(),
            serial = serial(),
            "DARNER_FRAME_BESIDE=2: frame N's tail from its split on is held (compute pieces sent as they can be), frame \
             N+1's early and geometry submissions go to the direct queue ahead of it; a line every {} frames",
            super::BESIDE_LINE_FRAMES
        );
        true
    })
}

/// `DARNER_FRAME_BESIDE_SERIAL=1`: the tail is held as with `=2`, but nothing
/// of frame N+1 is sent ahead of it (its first submission releases it).
pub(crate) fn serial() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DARNER_FRAME_BESIDE_SERIAL").is_ok_and(|v| v.trim() == "1"))
}

/// `DARNER_FRAME_BESIDE_HOLD_MS` (8): the longest a tail is held.
pub(crate) fn hold_ms() -> Duration {
    static MS: OnceLock<Duration> = OnceLock::new();
    *MS.get_or_init(|| {
        Duration::from_millis(std::env::var("DARNER_FRAME_BESIDE_HOLD_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(100).max(1))
    })
}

/// `DARNER_FRAME_BESIDE_SPLIT=<list>`: the split list, not learned.
fn split_fixed() -> Option<u16> {
    static SPLIT: OnceLock<Option<u16>> = OnceLock::new();
    *SPLIT.get_or_init(|| std::env::var("DARNER_FRAME_BESIDE_SPLIT").ok().and_then(|v| v.trim().parse().ok()))
}

// ------------------------------------------------------------- the frames

/// What the hold needs of a submission, taken where it is prepared (on the
/// line's thread, in the title's order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    /// Its frame: the presents counted where submissions are prepared.
    pub(crate) frame: u64,
    /// Its last title list's position in the frame (none: no title list).
    pub(crate) last: Option<u16>,
    /// With `DARNER_FRAME_TWINS=phase`: every title list of it landed before
    /// the split on B copies alone (`crate::twins::phase_clean`); only such
    /// a submission goes ahead. Always with the other modes.
    pub(crate) clean: bool,
    /// Once `crate::passes` is ready: whether it holds a title list recorded
    /// after the split (`crate::passes::phase_of`); the tail begins at the
    /// first such submission, whatever the split list. `None`: not ready.
    pub(crate) after: Option<bool>,
}

/// Presents counted on the line's thread ([`presenting`]).
static FRAME: AtomicU64 = AtomicU64::new(1);

/// A share of a frame's draws, in percent, the split list is where it passes.
const SPLIT_SHARE: u64 = 88;
/// Frames the split is learned over.
const SPLIT_FRAMES: usize = 32;
/// Of them, how many must be within [`SPLIT_NEAR`] lists of the median.
const SPLIT_AGREE: usize = 24;
const SPLIT_NEAR: u16 = 4;

/// The split learner: the frame being counted, its draws by title list
/// position, and the splits of the frames before.
#[derive(Default)]
pub(crate) struct Learner {
    frame: u64,
    ordinals: super::beside::Ordinals,
    draws: Vec<u64>,
    splits: VecDeque<u16>,
    split: Option<u16>,
}

impl Learner {
    /// A title list of `frame` at position `ord` with `draws` draws.
    fn list(&mut self, frame: u64, ord: u16, draws: u32) {
        if frame != self.frame {
            self.end_frame();
            self.frame = frame;
        }
        let at = usize::from(ord);
        if self.draws.len() <= at {
            self.draws.resize(at + 1, 0);
        }
        self.draws[at] += u64::from(draws);
    }

    /// The frame counted ends: its split, and the split of the last frames.
    fn end_frame(&mut self) {
        let draws = std::mem::take(&mut self.draws);
        let all: u64 = draws.iter().sum();
        if all == 0 {
            return;
        }
        let mut before = 0u64;
        let mut at = draws.len() - 1;
        for (i, d) in draws.iter().enumerate() {
            before += d;
            if before * 100 >= all * SPLIT_SHARE {
                at = i;
                break;
            }
        }
        // (The split list is the one after: the draws have passed by then.)
        self.splits.push_back((at + 1).min(usize::from(u16::MAX)) as u16);
        if self.splits.len() > SPLIT_FRAMES {
            self.splits.pop_front();
        }
        self.split = learned(&self.splits);
    }
}

/// The median of `splits` if there are [`SPLIT_FRAMES`] and most agree.
fn learned(splits: &VecDeque<u16>) -> Option<u16> {
    if splits.len() < SPLIT_FRAMES {
        return None;
    }
    let mut sorted: Vec<u16> = splits.iter().copied().collect();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let near = sorted.iter().filter(|&&s| s.abs_diff(median) <= SPLIT_NEAR).count();
    (near >= SPLIT_AGREE).then_some(median)
}

static LEARNER: Mutex<Option<Learner>> = Mutex::new(None);

/// The facts of `runs` ([`Facts`]); the split learner is told their draws.
/// `None` without `=2`.
pub(crate) fn facts(runs: &[&super::super::HostList]) -> Option<Facts> {
    if !on() {
        return None;
    }
    let frame = FRAME.load(Relaxed);
    let mut learner = LEARNER.lock().unwrap_or_else(|e| e.into_inner());
    let learner = learner.get_or_insert_with(Learner::default);
    let (mut last, mut clean) = (None, true);
    let mut after = crate::passes::ready().then_some(false);
    for run in runs.iter().filter(|r| r.mark_kind == crate::marks::ListKind::Title) {
        let (draws, _, continued) = run.stretch.work();
        let ord = learner.ordinals.take(frame, continued);
        learner.list(frame, ord, draws);
        last = Some(ord);
        clean &= !crate::twins::phase() || crate::twins::phase_clean(run);
        if let Some(after) = after.as_mut() {
            *after |= crate::passes::phase_of(crate::passes::key_of(&run.passes)) == crate::passes::Phase::After;
        }
    }
    Some(Facts { frame, last, clean, after })
}

/// The split list now: fixed; the twins' stable split with
/// `DARNER_FRAME_TWINS=phase`; else learned here (`None`: not yet).
pub(crate) fn split() -> Option<u16> {
    if let Some(split) = split_fixed() {
        return Some(split);
    }
    if crate::twins::phase() {
        return crate::twins::phase_split();
    }
    LEARNER.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|l| l.split)
}

/// A present is being made (`super::super::Presenter::show`, on the line's
/// thread): the frame ends where submissions are prepared. `own_queue`: the
/// present goes to a queue of its own behind a signal of the direct queue
/// (`DARNER_PRESENT_QUEUE=1`), which the hold keeps in its place; otherwise
/// the present is a call of the direct queue's and everything held goes
/// first (reason A).
pub(crate) fn presenting(own_queue: bool) {
    if !on() {
        return;
    }
    FRAME.fetch_add(1, Relaxed);
    split_presented();
    if !own_queue {
        super::release(Reason::Visible);
    }
}

// ------------------------------------------------------------- the order

/// Why everything held was sent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Reason {
    /// (a) A present on the direct queue (not on a queue of its own).
    Visible = 0,
    /// (a) A title queue's signal set on the CPU at once (one set behind a
    /// flight lands in flight order, after what is held: kept, not released).
    SignalNow,
    /// (b) A thread waits on the CPU for what may be held.
    Waiter,
    /// (c) Held [`hold_ms`].
    Timeout,
    /// (d) Something that drains the queues (a synchronous submission).
    Drain,
    /// (e) A submission of N+1 not before its split's or not of the direct
    /// queue alone, a send of the layer's own, or a wait on the card for a
    /// compute piece not sent yet.
    Depends,
    /// Frame N+1 reached its split.
    Split,
    /// `DARNER_FRAME_BESIDE_SERIAL=1`: N+1's first submission.
    Serial,
}
pub(crate) const REASONS: usize = 8;
const REASON_NAMES: [&str; REASONS] =
    ["(a) present on the direct queue", "(a) title signal set at once", "(b) waiter", "(c) timeout", "(d) drain", "(e) depends", "split", "serial"];

/// The queue a held item goes to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Side {
    Direct,
    Compute,
}

/// A held item: its queue, the compute fence's value it waits for on the
/// card (a direct queue's wait; 0: none), whether it is a direct piece
/// (lists), and what is sent.
#[derive(Debug)]
pub(crate) struct Item<T> {
    pub(crate) side: Side,
    pub(crate) waits: u64,
    pub(crate) piece: bool,
    pub(crate) what: T,
}

/// What comes to the hold: a submission as [`Hold::decide`] sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Incoming {
    /// Its facts (`None`: not known, a synchronous submission).
    pub(crate) facts: Option<Facts>,
    /// All its calls are on the direct queue.
    pub(crate) direct_only: bool,
}

/// What to do with a submission.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Decision {
    /// Sent as without the hold (nothing held, and it starts no tail).
    Plain,
    /// Part of the tail held: its direct pieces held (a tail begins here if
    /// none is held).
    Tail,
    /// Frame N+1's, sent ahead of what is held.
    Ahead,
    /// Everything held is sent first, then it is decided again.
    Release(Reason),
}

/// Frame N's tail held: its items in order, when it began, its frame.
pub(crate) struct Hold<T> {
    items: VecDeque<Item<T>>,
    since: Option<Instant>,
    frame: u64,
    /// The compute fence's value sent when it began (a wait past it is a
    /// wait for the tail's compute).
    compute: u64,
}

impl<T> Default for Hold<T> {
    fn default() -> Self {
        Hold { items: VecDeque::new(), since: None, frame: 0, compute: 0 }
    }
}

impl<T> Hold<T> {
    /// A tail is held (begun, its items not all sent).
    pub(crate) fn active(&self) -> bool {
        self.since.is_some()
    }

    pub(crate) fn since(&self) -> Option<Instant> {
        self.since
    }

    pub(crate) fn since_compute(&self) -> u64 {
        self.compute
    }

    /// A compute item is held (the compute queue's later items wait too).
    pub(crate) fn holds_compute(&self) -> bool {
        self.items.iter().any(|i| i.side == Side::Compute)
    }

    /// What to do with `s`, the split list being `split`.
    pub(crate) fn decide(&self, s: Incoming, split: Option<u16>, serial: bool) -> Decision {
        let Some(facts) = s.facts else {
            return if self.active() { Decision::Release(Reason::Drain) } else { Decision::Plain };
        };
        let at_split = match (facts.after, split) {
            (Some(after), _) => after,
            (None, Some(split)) => facts.last.is_some_and(|l| l >= split),
            (None, None) => return if self.active() { Decision::Release(Reason::Depends) } else { Decision::Plain },
        };
        if !self.active() {
            return if at_split { Decision::Tail } else { Decision::Plain };
        }
        if facts.frame == self.frame {
            return Decision::Tail;
        }
        if facts.frame != self.frame + 1 {
            return Decision::Release(Reason::Depends);
        }
        if at_split {
            return Decision::Release(Reason::Split);
        }
        if serial {
            return Decision::Release(Reason::Serial);
        }
        if !s.direct_only || facts.last.is_none() || !facts.clean {
            return Decision::Release(Reason::Depends);
        }
        Decision::Ahead
    }

    /// The tail of `frame` begins at `now`, the compute fence's value sent
    /// being `compute`.
    pub(crate) fn begin(&mut self, frame: u64, now: Instant, compute: u64) {
        if self.since.is_none() {
            self.since = Some(now);
            self.frame = frame;
            self.compute = compute;
        }
    }

    pub(crate) fn push(&mut self, item: Item<T>) {
        self.items.push_back(item);
    }

    /// The items to send before a submission sent ahead, the compute queue
    /// having completed `completed`: from the front, up to a direct queue's
    /// wait not met yet. The second value: direct pieces among them.
    pub(crate) fn slot_in(&mut self, completed: u64) -> (Vec<T>, u64) {
        let mut out = Vec::new();
        let mut pieces = 0;
        while let Some(front) = self.items.front() {
            if front.side == Side::Direct && front.waits > completed {
                break;
            }
            let item = self.items.pop_front().expect("a front");
            pieces += u64::from(item.piece && item.side == Side::Direct);
            out.push(item.what);
        }
        (out, pieces)
    }

    /// The compute value the front held item waits for, if it is a direct
    /// one not met at `completed` (what [`Hold::slot_in`] stops at).
    pub(crate) fn front_wait(&self, completed: u64) -> Option<u64> {
        self.items.front().filter(|i| i.side == Side::Direct && i.waits > completed).map(|i| i.waits)
    }

    /// Items held.
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    /// Everything held, in order, and the direct pieces among it; the tail
    /// ends (its time held).
    pub(crate) fn drain(&mut self, now: Instant) -> (Vec<T>, u64, Option<Duration>) {
        let held = self.since.take().map(|s| now.saturating_duration_since(s));
        let pieces = self.items.iter().filter(|i| i.piece && i.side == Side::Direct).count() as u64;
        (self.items.drain(..).map(|i| i.what).collect(), pieces, held)
    }

    /// Held longer than `limit` at `now`.
    pub(crate) fn expired(&self, now: Instant, limit: Duration) -> bool {
        self.since.is_some_and(|s| now.saturating_duration_since(s) >= limit)
    }
}

// ------------------------------------------------------------- the counts

/// Since the last line: tails begun, direct pieces held, submissions sent
/// ahead, held direct pieces slotted in early, of those sent ahead the ones
/// that waited on the card for the tail's compute, tails ended and their
/// microseconds held, then releases by [`Reason`].
static STATS: [AtomicU64; 14 + REASONS] = [const { AtomicU64::new(0) }; 14 + REASONS];
/// Title signals kept in order behind a held tail ([`title_signal_kept`]).
pub(crate) const H_SIGNALS_KEPT: usize = 7 + REASONS;
/// Held direct pieces the hold thread sent on their compute's completion;
/// microseconds from its wake to the send, summed and the most; the direct
/// queue's waits for the compute queue put on the card, and held ones left
/// out as complete; held items still unsent when one of N+1 went ahead.
pub(crate) const H_ON_DONE: usize = 8 + REASONS;
pub(crate) const H_LAG_US: usize = 9 + REASONS;
pub(crate) const H_LAG_MOST_US: usize = 10 + REASONS;
pub(crate) const H_DWAITS: usize = 11 + REASONS;
pub(crate) const H_DWAITS_LEFT: usize = 12 + REASONS;
pub(crate) const H_UNSENT: usize = 13 + REASONS;

pub(crate) fn most(at: usize, n: u64) {
    STATS[at].fetch_max(n, Relaxed);
}
pub(crate) const H_TAILS: usize = 0;
pub(crate) const H_HELD: usize = 1;
pub(crate) const H_AHEAD: usize = 2;
pub(crate) const H_SLOTTED: usize = 3;
pub(crate) const H_AHEAD_WAITED: usize = 4;
pub(crate) const H_ENDED: usize = 5;
pub(crate) const H_HELD_US: usize = 6;

pub(crate) fn count(at: usize, n: u64) {
    STATS[at].fetch_add(n, Relaxed);
}

pub(crate) fn released(reason: Reason) {
    STATS[7 + reason as usize].fetch_add(1, Relaxed);
}

/// The line over `frames` frames (the counts start over).
pub(crate) fn line(frames: u64) {
    if !on() {
        return;
    }
    let f = frames.max(1) as f64;
    let take = |i: usize| STATS[i].swap(0, Relaxed);
    let [tails, held, ahead, slotted, waited, ended, held_us] = [0, 1, 2, 3, 4, 5, 6].map(take);
    let reasons: Vec<String> = (0..REASONS).map(|r| format!("{} {:.2}", REASON_NAMES[r], take(7 + r) as f64 / f)).collect();
    let kept = take(H_SIGNALS_KEPT) as f64 / f;
    let (on_done, lag, lag_most) = (take(H_ON_DONE), take(H_LAG_US), take(H_LAG_MOST_US));
    let (dwaits, left, unsent) = (take(H_DWAITS) as f64 / f, take(H_DWAITS_LEFT) as f64 / f, take(H_UNSENT));
    tracing::info!(
        "DARNER_FRAME_BESIDE=2, the hold's thread a frame over {frames}: held direct pieces sent on their compute's completion \
         {:.2} (from its wake to the send {:.3} ms mean, {:.3} ms most); the direct queue's waits for the compute queue on the \
         card {dwaits:.1}, held ones left out as complete {left:.1}; held items still unsent when one of N+1 went ahead {:.1} \
         (mean)",
        on_done as f64 / f,
        if on_done == 0 { 0.0 } else { lag as f64 / on_done as f64 / 1000.0 },
        lag_most as f64 / 1000.0,
        if ahead == 0 { 0.0 } else { unsent as f64 / ahead as f64 }
    );
    tracing::info!(
        "DARNER_FRAME_BESIDE=2, a frame over {frames}: tails held {:.2} (split {}, held on {}), held direct pieces {:.1}, N+1 \
         submissions sent ahead {:.1} (of them waited on the card for the tail's compute {:.1}), held pieces slotted in early \
         {:.1}; title signals kept in order behind a held tail {kept:.1}; releases {}; mean hold {:.2} ms",
        tails as f64 / f,
        split().map_or("not learned".to_owned(), |s| s.to_string()),
        held_split().map_or("none yet".to_owned(), |s| s.to_string()),
        held as f64 / f,
        ahead as f64 / f,
        waited as f64 / f,
        slotted as f64 / f,
        reasons.join(", "),
        if ended == 0 { 0.0 } else { held_us as f64 / ended as f64 / 1000.0 }
    );
}

// ------------------------------------------------------------- the thread

/// Something is held ([`super::release`]'s quick look).
pub(crate) static HELD: AtomicBool = AtomicBool::new(false);

/// The hold thread's wake (an auto-reset event, as its raw handle): a tail
/// begun, more held, a release asked for.
fn wake_event() -> windows::Win32::Foundation::HANDLE {
    static EVENT: OnceLock<usize> = OnceLock::new();
    let raw = *EVENT.get_or_init(|| {
        // SAFETY: a plain event of our own, never closed.
        match unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) } {
            Ok(event) => event.0 as usize,
            Err(e) => super::super::fail(format_args!("DARNER_FRAME_BESIDE=2: no event for the hold's thread ({e})")),
        }
    });
    windows::Win32::Foundation::HANDLE(raw as *mut std::ffi::c_void)
}

/// Wakes the hold thread: something new is held, or asked for.
pub(crate) fn wake() {
    // SAFETY: our own live event.
    let _ = unsafe { windows::Win32::System::Threading::SetEvent(wake_event()) };
}

/// A tail was begun: the hold thread (started here once) sends its held
/// pieces as their compute completes, and lets it go [`hold_ms`] after
/// `_since` at the latest.
pub(crate) fn armed(_since: Instant) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("darner-hold".into()).spawn(thread) {
            super::super::fail(format_args!("DARNER_FRAME_BESIDE=2: no thread to let held tails go ({e})"));
        }
    });
    wake();
}

/// The hold is empty.
pub(crate) fn disarmed() {
    REQUESTED.store(0, Relaxed);
}

/// What the hold thread does next ([`super::hold_step`]).
pub(crate) enum Next {
    /// Nothing held: sleep until woken.
    Idle,
    /// Wait until the compute fence reaches the value (0: no wait on it),
    /// a wake, or the time.
    Until(u64, Instant),
}

/// `darner-hold`: sends held direct pieces the moment the compute piece
/// each waits for has completed, and what follows them; lets a tail go at
/// the safety time [`hold_ms`]; does what title threads asked.
fn thread() {
    let mut woke = Instant::now();
    loop {
        match super::hold_step(woke) {
            Next::Idle => {
                // SAFETY: our own live event.
                unsafe { windows::Win32::System::Threading::WaitForSingleObject(wake_event(), windows::Win32::System::Threading::INFINITE) };
            }
            Next::Until(value, until) => super::hold_wait(value, until, wake_event()),
        }
        woke = Instant::now();
    }
}

/// A release asked of the timer (its [`Reason`] + 1; 0: none).
static REQUESTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// A title thread asks for what is held to go now, for `reason`, without
/// waiting for the queues' lock itself: the timer does it at once.
pub(crate) fn request(reason: Reason) {
    if !HELD.load(Relaxed) {
        return;
    }
    let _ = REQUESTED.compare_exchange(0, reason as u8 + 1, Relaxed, Relaxed);
    wake();
}

/// What [`request`] asked for, taken.
pub(crate) fn take_request() -> Option<Reason> {
    const ALL: [Reason; REASONS] =
        [Reason::Visible, Reason::SignalNow, Reason::Waiter, Reason::Timeout, Reason::Drain, Reason::Depends, Reason::Split, Reason::Serial];
    match REQUESTED.swap(0, Relaxed) {
        0 => None,
        n => ALL.get(usize::from(n) - 1).copied(),
    }
}

/// A title queue's wait for a fence value not reached (reason b), on a
/// title thread: what is held goes, by the timer.
pub(crate) fn title_queue_call(wait: bool) {
    if on() {
        request(if wait { Reason::Waiter } else { Reason::SignalNow });
    }
}

/// A title queue's signal while a tail is held, set behind a flight or held
/// by its queue: it lands in flight order, after the held pieces (never
/// earlier than on one queue), so nothing is released; counted.
pub(crate) fn title_signal_kept() {
    if on() && HELD.load(Relaxed) {
        count(H_SIGNALS_KEPT, 1);
    }
}

/// Presents in a row that saw the same split ([`held_split`]).
static SPLIT_SEEN: Mutex<(Option<u16>, u32)> = Mutex::new((None, 0));
/// Presents the split must stay the same before a tail is held on it.
const SPLIT_HELD_AFTER: u32 = 32;

/// The split a tail is held on: [`split`], once it has been the same at
/// the last [`SPLIT_HELD_AFTER`] presents (run `full-1` began on a split of
/// 3 in the loading screens).
pub(crate) fn held_split() -> Option<u16> {
    let seen = SPLIT_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    seen.0.filter(|_| seen.1 >= SPLIT_HELD_AFTER)
}

fn split_presented() {
    let now = split();
    let mut seen = SPLIT_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    *seen = if seen.0 == now && now.is_some() { (now, seen.1.saturating_add(1)) } else { (now, 0) };
}


#[cfg(test)]
mod tests {
    use super::*;

    fn facts(frame: u64, last: Option<u16>) -> Incoming {
        Incoming { facts: Some(Facts { frame, last, clean: true, after: None }), direct_only: true }
    }

    fn direct(waits: u64, what: &'static str) -> Item<&'static str> {
        Item { side: Side::Direct, waits, piece: true, what }
    }

    fn compute(what: &'static str) -> Item<&'static str> {
        Item { side: Side::Compute, waits: 0, piece: true, what }
    }

    /// Frame 1's tail C1 D1 C2 D2 (C1 sent at once, D1 behind compute value
    /// 1, C2 behind D1 on the card, D2 behind value 2); frame 2's geometry
    /// in six submissions, the compute queue done with value 1 after the
    /// second and value 2 after the fifth.
    #[test]
    fn a_tail_slots_in_as_its_compute_finishes() {
        let mut h: Hold<&str> = Hold::default();
        let t0 = Instant::now();
        assert_eq!(h.decide(facts(1, Some(90)), Some(100), false), Decision::Plain);
        assert_eq!(h.decide(facts(1, Some(100)), Some(100), false), Decision::Tail);
        h.begin(1, t0, 0);
        // (C1 went out: nothing compute is held before it.)
        h.push(direct(1, "D1"));
        h.push(compute("C2"));
        h.push(direct(2, "D2"));
        h.push(Item { side: Side::Direct, waits: 0, piece: false, what: "present" });
        assert_eq!(h.decide(facts(1, Some(140)), Some(100), false), Decision::Tail, "the rest of frame 1");
        let mut sent = Vec::new();
        let mut completed = 0;
        for n in 1..=6u64 {
            assert_eq!(h.decide(facts(2, Some(n as u16 * 10)), Some(100), false), Decision::Ahead);
            let (out, _) = h.slot_in(completed);
            sent.extend(out);
            sent.push(["G1", "G2", "G3", "G4", "G5", "G6"][n as usize - 1]);
            completed = match n {
                2 => 1,
                5 => 2,
                _ => completed,
            };
        }
        assert_eq!(sent, ["G1", "G2", "D1", "C2", "G3", "G4", "G5", "D2", "present", "G6"]);
        assert!(!h.holds_compute());
        assert_eq!(h.decide(facts(2, Some(100)), Some(100), false), Decision::Release(Reason::Split));
        let (rest, pieces, held) = h.drain(t0);
        assert!(rest.is_empty() && pieces == 0 && held.is_some() && !h.active());
    }

    #[test]
    fn each_release_reason() {
        let mut h: Hold<&str> = Hold::default();
        h.begin(5, Instant::now(), 0);
        h.push(direct(3, "D1"));
        let split = Some(50);
        // (a) is the caller's (a present on the direct queue); here: (b)-(e).
        assert_eq!(h.decide(Incoming { facts: None, direct_only: true }, split, false), Decision::Release(Reason::Drain));
        assert_eq!(
            h.decide(Incoming { facts: Some(Facts { frame: 6, last: Some(3), clean: true, after: None }), direct_only: false }, split, false),
            Decision::Release(Reason::Depends)
        );
        let unclean = Incoming { facts: Some(Facts { frame: 6, last: Some(3), clean: false, after: None }), direct_only: true };
        // (With the pass table: who recorded the lists decides, not the split list.)
        let by_key = |after| Incoming { facts: Some(Facts { frame: 6, last: Some(90), clean: true, after: Some(after) }), direct_only: true };
        assert_eq!(h.decide(by_key(true), None, false), Decision::Release(Reason::Split));
        assert_eq!(h.decide(by_key(false), None, false), Decision::Ahead);
        assert_eq!(h.decide(unclean, split, false), Decision::Release(Reason::Depends), "a list not on B copies alone");
        assert_eq!(h.decide(facts(6, None), split, false), Decision::Release(Reason::Depends), "no title list: not known");
        assert_eq!(h.decide(facts(7, Some(1)), split, false), Decision::Release(Reason::Depends), "two frames on");
        assert_eq!(h.decide(facts(6, Some(1)), None, false), Decision::Release(Reason::Depends), "no split");
        assert_eq!(h.decide(facts(6, Some(60)), split, false), Decision::Release(Reason::Split));
        assert_eq!(h.decide(facts(6, Some(1)), split, true), Decision::Release(Reason::Serial));
        assert_eq!(h.decide(facts(6, Some(1)), split, false), Decision::Ahead);
        let (out, pieces, _) = h.drain(Instant::now());
        assert_eq!((out, pieces), (vec!["D1"], 1));
        assert_eq!(h.decide(facts(6, Some(1)), split, false), Decision::Plain, "nothing held");
    }

    #[test]
    fn a_hold_expires_with_nothing_coming() {
        let mut h: Hold<&str> = Hold::default();
        let t0 = Instant::now();
        h.begin(1, t0, 0);
        h.push(direct(9, "D1"));
        let limit = Duration::from_millis(8);
        assert!(!h.expired(t0 + Duration::from_millis(7), limit));
        assert!(h.expired(t0 + Duration::from_millis(8), limit));
        // A wait not met keeps it from slotting in; the timeout sends it.
        assert!(h.slot_in(0).0.is_empty());
        assert_eq!(h.len(), 1);
        let (out, _, held) = h.drain(t0 + Duration::from_millis(8));
        assert_eq!((out, held), (vec!["D1"], Some(Duration::from_millis(8))));
        assert!(!h.expired(t0 + Duration::from_secs(1), limit), "nothing held, nothing expires");
    }

    #[test]
    fn the_split_is_where_most_draws_have_passed() {
        let mut l = Learner::default();
        for frame in 1..=(SPLIT_FRAMES as u64 + 1) {
            // Ten lists of 9 draws, then ten of 1: 88 % of 100 by list 9.
            for ord in 0..20u16 {
                l.list(frame, ord, if ord < 10 { 9 } else { 1 });
            }
            if frame <= SPLIT_FRAMES as u64 {
                assert_eq!(l.split, None, "frame {frame}: not yet");
            }
        }
        assert_eq!(l.split, Some(10));
        let mut wild: VecDeque<u16> = (0..SPLIT_FRAMES as u16).map(|i| i * 10).collect();
        assert_eq!(learned(&wild), None, "frames that disagree");
        wild.iter_mut().for_each(|s| *s = 40);
        assert_eq!(learned(&wild), Some(40));
    }
}
