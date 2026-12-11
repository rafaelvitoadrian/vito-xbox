//! List calls that only write down their arguments (`DARNER_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Adapted from the old base's `crates/darner-gpu/src/list/thin.rs`
//! (`gtahub/pre-rebase`), without its submission line: the thread that
//! submits waits for its lists' translation itself.
//!
//! Why: the title makes tens of thousands of list calls a frame, and each was
//! translated inside the call on the title's recording threads, so nothing
//! else of the title's frame could go on meanwhile. On the console such a call
//! writes a few words into the list's memory and the card reads them when the
//! list runs. So it is here: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a
//! list of ours ([`Recording::back`]) that the title never sees. They begin
//! while the title still records (every [`CHUNK`] words are handed over),
//! several lists at a time. A submission ([`submitted`]) waits until its
//! lists are translated (translating one itself that no thread has begun) and
//! goes on with the lists of ours in their place (`crate::queue`).
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments) must stay as it is until the
//! list has run. What D3D12 reads at the call is copied at the call: the
//! arrays and structures passed, the barrier groups and their records, the
//! render target and depth views (whose slots may be written again right
//! after), PIX names, and what the title's hooks left for the calling thread
//! (the fill note of `crate::tablefill`, the root view size of
//! `crate::rootsize`). Objects named (pipelines, resources) must live until
//! the list has run; a recording the title resets or releases without
//! submitting it is not run any further. Work of ours at a place in a title
//! list ([`super::external`]: the upscalers, the host ray-tracing builds and
//! copies, readback item copies) goes into the stream and runs in its order.

use super::*;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`DARNER_THIN=1`, with a host
/// GPU): read once; the first call starts the translating threads.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && {
            start();
            true
        }
    })
}

/// Whether it is asked for (`DARNER_THIN=1`).
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
    /// Where in `words` the call [`Self::put`] wrote last begins.
    last: Option<usize>,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        discard(&self.words);
        self.words.clear();
        self.last = None;
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        if coalesce() && repeats(&self.words, self.last, op, args) {
            REPEATS.fetch_add(1, Relaxed);
            return;
        }
        self.last = Some(self.words.len());
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.last = None;
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        self.last = None;
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
#[cfg_attr(test, allow(dead_code))]
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated,
/// recordings let go of in the middle; submissions, those that waited for a
/// translation, the microseconds they waited, recordings the submitting
/// thread translated itself.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const S_CALLS: usize = 0;
const S_US: usize = 1;
const S_LISTS: usize = 2;
const S_LEFT: usize = 3;
const S_SUBMITS: usize = 4;
const S_WAITED: usize = 5;
const S_WAIT_US: usize = 6;
const S_HELPED: usize = 7;
/// The translating threads' processor cycles in [`Recording::translate_on`]
/// since the start (never emptied: the benchmark record takes differences),
/// and at the last line of the log.
static CYCLES: AtomicU64 = AtomicU64::new(0);
static CYCLES_LINE: AtomicU64 = AtomicU64::new(0);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
}

/// This thread's processor cycles so far: the kernel's sum of the time-stamp
/// counter's ticks while the thread ran (`QueryThreadCycleTime`).
fn thread_cycles() -> u64 {
    tsc_hz_start();
    let mut c = 0u64;
    // SAFETY: our own thread's pseudo handle and a valid out pointer.
    unsafe { QueryThreadCycleTime(windows_sys::Win32::System::Threading::GetCurrentThread(), &mut c) };
    c
}

#[cfg(target_arch = "x86_64")]
fn tsc() -> u64 {
    // SAFETY: the time-stamp counter is there on every x86-64 processor.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn tsc() -> u64 {
    0
}

fn tsc_hz_start() -> (u64, std::time::Instant) {
    static START: OnceLock<(u64, std::time::Instant)> = OnceLock::new();
    *START.get_or_init(|| (tsc(), std::time::Instant::now()))
}

/// The time-stamp counter's ticks a second, measured against the clock since
/// the first translation; fixed once two seconds have passed, so that
/// [`cpu_us`] only grows.
fn tsc_hz() -> f64 {
    static FIXED: OnceLock<f64> = OnceLock::new();
    if let Some(&hz) = FIXED.get() {
        return hz;
    }
    let (t0, at) = tsc_hz_start();
    let secs = at.elapsed().as_secs_f64();
    let hz = tsc().wrapping_sub(t0) as f64 / secs.max(1e-9);
    if secs >= 2.0 {
        let _ = FIXED.set(hz);
    }
    hz
}

/// Microseconds the translating threads ran on a processor in
/// [`Recording::translate_on`] since the start (the benchmark record's
/// `list_cpu_ms`); 0 without thin lists.
pub(crate) fn cpu_us() -> u64 {
    let cycles = CYCLES.load(Relaxed);
    if cycles == 0 {
        return 0;
    }
    (cycles as f64 / tsc_hz() * 1e6) as u64
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// While a stream is translated on this thread: a list skipped the heap
    /// buffer pass ([`heap_order::skipped`]).
    static SKIPPED_PASS: Cell<bool> = const { Cell::new(false) };
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// A list of it skipped the frame's heap buffer pass ([`heap_order`]).
    heap_skipped: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            heap_skipped: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self) {
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let closed = self.translate_on(back, &chunk);
            self.translated(chunk, closed);
        }
    }

    /// [`translate`] of a stream, counted; whether it closed the list.
    fn translate_on(&self, back: This, stream: &[u64]) -> bool {
        let began = std::time::Instant::now();
        let cycles = thread_cycles();
        SKIPPED_PASS.set(false);
        #[cfg(not(test))]
        let (calls, closed) = translate(back, stream, || self.abandoned.load(Acquire));
        #[cfg(test)]
        let (calls, closed) = tests::translate(back, stream);
        if SKIPPED_PASS.replace(false) {
            self.heap_skipped.store(true, Relaxed);
        }
        CYCLES.fetch_add(thread_cycles().wrapping_sub(cycles), Relaxed);
        STATS[S_CALLS].fetch_add(calls, Relaxed);
        STATS[S_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        closed
    }

    /// A stream is translated.
    fn translated(&self, chunk: Vec<u64>, closed: bool) {
        let mut inner = held(&self.inner);
        inner.kept.push(chunk);
        if closed {
            inner.closed = true;
            let kept = std::mem::take(&mut inner.kept);
            self.done.store(true, Release);
            self.moved.notify_all();
            drop(inner);
            give_back(kept);
            STATS[S_LISTS].fetch_add(1, Relaxed);
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        // Streams never translated: what they hold of ours goes.
        for chunk in &inner.chunks {
            discard(chunk);
        }
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[S_LEFT].fetch_add(1, Relaxed);
                #[cfg(not(test))]
                super::close(inner.back as This);
            }
            #[cfg(not(test))]
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// Lets go of what a stream that is not translated holds of ours: upload
/// blocks and work of ours (boxed, named once in the stream).
fn discard(stream: &[u64]) {
    let mut i = 0;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..(i + 1 + len).min(stream.len())];
        i += 1 + len;
        match op {
            // SAFETY: made by `allocate_upload`, named once.
            UPLOAD => drop(unsafe { Box::from_raw(w[0] as *mut Vec<u8>) }),
            // SAFETY: made by `put_external`, named once.
            EXTERNAL => drop(unsafe { Box::from_raw(w[0] as *mut super::External) }),
            _ => {}
        }
    }
}

/// A list of ours, closed (in the tests: none).
#[cfg(test)]
fn back_list(_kind: u32) -> This {
    std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast()
}

/// A list of ours, closed.
#[cfg(not(test))]
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

/// The number of translating threads and why, read once:
/// `DARNER_THIN_THREADS=<n>` (1 to 32), else half the logical processors,
/// 2 to 8.
pub(crate) fn threads() -> (usize, String) {
    if let Some(n) = std::env::var("DARNER_THIN_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return (n.clamp(1, 32), format!("DARNER_THIN_THREADS={n}"));
    }
    match std::thread::available_parallelism() {
        Ok(n) => ((n.get() / 2).clamp(2, 8), format!("half of {n} logical processors, 2..=8")),
        Err(_) => (4, "4, the logical processors not known".to_owned()),
    }
}

fn start() {
    let (threads, why) = threads();
    for i in 0..threads {
        let worker = move || {
            // A frame thread: bound to the host's better cores with the title's threads
            // (`DARNER_CORES`) and raised as the others are (`DARNER_HELPER_PRIORITY`). Unbound,
            // the host put these anywhere, its slower cores included, a different place each run.
            crate::host::frame_thread();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("darner-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, why, "list calls are written down and translated by threads of ours (DARNER_THIN=1)");
}

/// Translates `recording` on this thread if no thread of ours has taken it
/// yet: whether it did.
fn help(recording: &Arc<Recording>) -> bool {
    let taken = {
        let mut ready = held(&READY);
        match ready.iter().position(|r| Arc::ptr_eq(r, recording)) {
            Some(at) => ready.remove(at),
            None => None,
        }
    };
    let Some(taken) = taken else { return false };
    taken.run();
    true
}

/// The title submits `lists`: each title list's recording is closed and
/// waited for (one no thread of ours has begun is translated here), and the
/// lists of ours that hold them come back in their places (a null or a list
/// that is not written down stays as it is). The heap buffer pass's
/// refreshes are claimed ahead of them ([`heap_order::claim`]).
pub(crate) fn submitted(lists: &[This]) -> Vec<This> {
    let recordings: Vec<Option<Arc<Recording>>> = lists
        .iter()
        .map(|&l| {
            if !super::written_down(l) {
                return None;
            }
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            front.recording.clone()
        })
        .collect();
    let began = std::time::Instant::now();
    let mut waited = false;
    let mut skipped = false;
    let backs = lists
        .iter()
        .zip(&recordings)
        .map(|(&l, r)| match r {
            None => l,
            Some(r) => {
                if !r.done() {
                    waited = true;
                    if help(r) {
                        STATS[S_HELPED].fetch_add(1, Relaxed);
                    }
                    r.wait();
                }
                skipped |= r.heap_skipped.load(Relaxed);
                r.back()
            }
        })
        .collect::<Vec<This>>();
    STATS[S_SUBMITS].fetch_add(1, Relaxed);
    if waited {
        STATS[S_WAITED].fetch_add(1, Relaxed);
        STATS[S_WAIT_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
    heap_order::claim(&backs, skipped);
    backs
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let cycles = CYCLES.load(Relaxed);
    let cpu_ms = cycles.wrapping_sub(CYCLES_LINE.swap(cycles, Relaxed)) as f64 / tsc_hz() * 1e3 / frames;
    tracing::info!(
        "list calls translated by threads of ours per frame (DARNER_THIN): {:.0} in {:.1} ms (all threads), on a \
         processor {:.1} ms; {:.1} lists, {:.1} pieces, left in the middle {:.2}; repeated state calls left out {:.0}; \
         submissions {:.1}, of them waited for a translation {:.1}, the submitting thread waited {:.2} ms (thin_wait_ms) \
         and translated {:.2} lists itself; {}",
        s[S_CALLS],
        s[S_US] / 1000.0,
        cpu_ms,
        s[S_LISTS],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[S_LEFT],
        REPEATS.swap(0, Relaxed) as f64 / frames,
        s[S_SUBMITS],
        s[S_WAITED],
        s[S_WAIT_US] / 1000.0,
        s[S_HELPED],
        heap_order::line_text(frames),
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// Whether a state call written again right after itself is left out of the
/// stream (`DARNER_THIN_COALESCE=1`, off by default).
fn coalesce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_THIN_COALESCE").is_some_and(|v| v == "1"))
}

/// Calls left out as repeats since the last line of the log.
static REPEATS: AtomicU64 = AtomicU64::new(0);

/// Whether the call `op` with `args` is the one that begins at `last` in
/// `words` once more, with nothing written since, and run twice in a row it
/// does what it does run once: true of the plain ops up to `SET_PIPELINE`
/// (root arguments, the pipeline, topology, stencil reference, depth
/// bounds, quad mask). Draws, dispatches, copies, writes and waits behind
/// them do their work each time and are never left out.
fn repeats(words: &[u64], last: Option<usize>, op: u64, args: &[u64]) -> bool {
    op <= Plain::SET_PIPELINE as u64
        && last.is_some_and(|at| {
            words.len() == at + 1 + args.len() && words[at] == op | (args.len() as u64) << 16 && words[at + 1..] == *args
        })
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(pub(super) extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
/// An upload block handed out at the call (`allocate_upload`): the boxed
/// block, its place and its size.
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);
/// A table bind, with the layout of the calling thread's fill note taken at
/// the call (`crate::tablefill::noted`; 0: none).
const TABLE: u64 = after(18);
/// A root shader resource or unordered access view, with the size the
/// engine's setter left for the calling thread (`crate::rootsize::bound`).
const VIEW_SIZED: u64 = after(19);

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down or
/// takes no more calls.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !super::written_down(this) {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe { std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>()) };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

/// `allocate_upload` as the list's own (`super::allocate_upload`): the block
/// is handed out at the call, and the list of ours takes it in order.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let mut block = Box::new(vec![0u8; len]);
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(block) as u64, place as u64, size]);
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}

/// A group's records pointer as written down: none, one not followed (the
/// group is not read record by record: `crate::barriers::read`), or the
/// place of its copied records among the call's words.
const GROUP_NULL: u64 = u64::MAX;
const GROUP_UNREAD: u64 = u64::MAX - 1;

/// The barrier groups `(count, groups)` as their words, with the records of
/// each group copied after them: the title's groups and the records they
/// point at are live only for the call.
fn pack_groups(count: u32, groups: *const u8) -> (Vec<u64>, Vec<u8>) {
    if groups.is_null() || count > crate::barriers::MOST_GROUPS {
        return (vec![u64::from(count) | 1 << 63], Vec::new());
    }
    // SAFETY: the title passes `count` groups of 16 bytes: type, count, records.
    let raw = unsafe { std::slice::from_raw_parts(groups.cast::<[u64; 2]>(), count as usize) };
    let head = 1 + 2 * raw.len();
    let mut args = Vec::with_capacity(head);
    args.push(u64::from(count));
    let mut blob: Vec<u8> = Vec::new();
    for &[kind_count, records] in raw {
        let (kind, n) = (kind_count as u32, (kind_count >> 32) as u32);
        let place = match crate::barriers::record_bytes(kind) {
            _ if records == 0 => GROUP_NULL,
            Some(bytes) if n > 0 && n <= crate::barriers::MOST_RECORDS => {
                let at = head as u64 + (blob.len() / 8) as u64;
                // SAFETY: the group holds `n` records of `bytes` each.
                let from = unsafe { std::slice::from_raw_parts(records as *const u8, n as usize * bytes) };
                blob.extend_from_slice(from);
                blob.resize(blob.len().next_multiple_of(8), 0);
                at
            }
            _ => GROUP_UNREAD,
        };
        args.push(kind_count);
        args.push(place);
    }
    (args, blob)
}

/// The groups of [`pack_groups`] again, pointing into `w` (the call's
/// words): the count and the groups (empty for null).
fn unpack_groups(w: &[u64]) -> (u32, Vec<[u64; 2]>) {
    let count = w[0] as u32;
    if w[0] >> 63 != 0 {
        return (count, Vec::new());
    }
    let groups = (0..count as usize)
        .map(|g| {
            let (kind_count, place) = (w[1 + 2 * g], w[2 + 2 * g]);
            let records = match place {
                GROUP_NULL => 0,
                // (Not followed: any address that is not null.)
                GROUP_UNREAD => w.as_ptr() as u64,
                at => at_or::<u8>(w, at as usize) as u64,
            };
            [kind_count, records]
        })
        .collect();
    (count, groups)
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let (args, blob) = pack_groups(count, groups);
    front(this).put_with(BARRIER_GROUPS, &args, &[&blob]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(op, &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)], &[bytes_of(values, count as usize)]);
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let layout = crate::tablefill::noted(handle).unwrap_or(0);
    front(this).put(TABLE, &[u64::from(compute) | u64::from(slot) << 32, handle, layout]);
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}
fn view_sized(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size(compute, uav, slot, address);
    front(this).put(VIEW_SIZED, &[u64::from(compute) | u64::from(slot) << 32, address, size]);
}
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    view_sized(this, true, false, slot, address);
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    view_sized(this, false, false, slot, address);
}
extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    view_sized(this, true, true, slot, address);
}
extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    view_sized(this, false, true, slot, address);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(TARGETS, &[count as u64, present, u64::from(depth != 0)], &[bytes_of(records.as_ptr(), records.len())]);
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const Rect) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// A PIX marker or event, decoded at the call (its name is a pointer into
/// the title's memory), applied in its place on the list of ours.
fn pix(this: This, decoded: Option<crate::pix::DecodedMarker>) {
    if let Some(decoded) = decoded {
        // SAFETY: a decoded marker is plain data (a name, a colour, a time).
        unsafe { super::external(this, move |list| super::apply_pix_marker(list, decoded)) };
    }
}
extern "system" fn set_marker(this: This, metadata: u32, data: *const std::ffi::c_void, size: u32) {
    // SAFETY: the title passes `data` readable for `size` bytes (or null/0) for the call.
    pix(this, unsafe { crate::pix::decode_marker_ptr(crate::pix::EventKind::SetMarker, metadata, data, size) });
}
extern "system" fn begin_event(this: This, metadata: u32, data: *const std::ffi::c_void, size: u32) {
    // SAFETY: as above.
    pix(this, unsafe { crate::pix::decode_marker_ptr(crate::pix::EventKind::BeginEvent, metadata, data, size) });
}
extern "system" fn end_event(this: This) {
    if crate::pix::enabled() {
        pix(this, Some(crate::pix::DecodedMarker::end_event()));
    }
}
extern "system" fn insert_gpu_marker(this: This, opcode: u8, data: *const std::ffi::c_void, size: u32) {
    // SAFETY: as above.
    pix(this, unsafe { crate::pix::decode_gpu_marker_ptr(opcode, data, size) });
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Vec<u8>) };
            if !list.is_null() {
                // SAFETY: a list of ours.
                let uploads = unsafe { &(*list.cast::<List>()).uploads };
                // Moving the vector keeps its heap block where it is.
                held(uploads).push(block);
                with_state(list, |_, s| s.upload_block(w[1], w[2]));
            }
            continue;
        }
        if op == EXTERNAL {
            // SAFETY: made by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            // (A recording let go of drops it unrun.)
            if !skip {
                work(list);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let (count, groups) = unpack_groups(w);
                let at = if groups.is_empty() { std::ptr::null() } else { groups.as_ptr().cast() };
                super::barrier_groups(list, count, at);
            }
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            TABLE => {
                let (compute, slot, handle, layout) = (w[0] & 1 != 0, (w[0] >> 32) as u32, w[1], w[2]);
                // The fill note the title's thread had at the call, for the
                // bind here (`crate::draw::State::set_table` takes it).
                crate::tablefill::renote(handle, layout);
                if compute {
                    state::compute_table(list, slot, handle);
                } else {
                    state::graphics_table(list, slot, handle);
                }
            }
            VIEW_SIZED => {
                let (compute, slot, address, size) = (w[0] & 1 != 0, (w[0] >> 32) as u32, w[1], w[2]);
                with_state(list, |_, s| s.set_view(compute, slot, address, size));
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// Whether `this` is a title list whose calls are written down (its table
/// is one of [`table`]'s).
pub(super) fn is_thin(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose
    // first field is its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast() || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[59] = insert_gpu_marker as *const ();
        // (Slot 60, the timing marker, only logs at the call.)
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 59] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (56, set_marker as *const ()),
    (57, begin_event as *const ()),
    (58, end_event as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    // (Kept as the others' are: they record nothing.)
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

/// The heap buffer pass's refreshes put in the order lists are submitted, not
/// the order they were translated. Adapted from the old base's
/// `crates/darner-gpu/src/heap_order.rs` (the #302 hazard).
///
/// The pass over the heap's buffer views (`crate::draw::State::heap_buffers`)
/// runs once a frame, in the first list that reaches it with a shader that
/// picks buffers by index; it asks for refreshes of the host copies the
/// heap's buffer views show, taken from title memory when that list is
/// submitted. Lists that reach it after it in the same frame skip it. With
/// thin lists such a list can be submitted before the pass's list, and would
/// run on host copies the pass has not brought up to date (last frame's
/// bytes). So with thin lists a pass's refreshes are also queued here, and
/// each submission claims what is queued, as refreshes in front of its first
/// list's ([`claim`]). A pass is counted open from before it marks the
/// frame's pass begun until its refreshes are queued; a submission one of
/// whose lists skipped a pass waits for the open ones, at most
/// `DARNER_THIN_HEAP_WAIT_US` (20,000 unless set). The pass's own list keeps
/// its refreshes: claimed by an earlier submission they run twice (only
/// pages written since are copied again where memory is write-watched).
pub(crate) mod heap_order {
    use super::*;
    use crate::shadow::Shadow;

    /// What a pass asked to refresh: the copy, the address, the bytes.
    pub(crate) type Span = (Arc<Shadow>, u64, u64);

    /// Passes open and what ended ones queued.
    pub(super) struct Order<T> {
        state: Mutex<(u32, Vec<T>)>,
        moved: Condvar,
    }

    impl<T> Order<T> {
        pub(super) const fn new() -> Self {
            Order { state: Mutex::new((0, Vec::new())), moved: Condvar::new() }
        }

        pub(super) fn open(&self) {
            held(&self.state).0 += 1;
        }

        /// A pass ends, with what it found.
        pub(super) fn end(&self, found: impl IntoIterator<Item = T>) {
            let mut state = held(&self.state);
            state.0 = state.0.saturating_sub(1);
            state.1.extend(found);
            drop(state);
            self.moved.notify_all();
        }

        /// What is queued, once the passes open have ended if `wait` (at
        /// most `limit`): the items, the time waited, whether it ran out.
        pub(super) fn take(&self, wait: bool, limit: std::time::Duration) -> (Vec<T>, std::time::Duration, bool) {
            let began = std::time::Instant::now();
            let mut state = held(&self.state);
            let mut timed_out = false;
            if wait && state.0 > 0 {
                let (s, result) = self
                    .moved
                    .wait_timeout_while(state, limit, |s| s.0 > 0)
                    .unwrap_or_else(|e| e.into_inner());
                state = s;
                timed_out = result.timed_out();
            }
            let waited = if wait { began.elapsed() } else { std::time::Duration::ZERO };
            (std::mem::take(&mut state.1), waited, timed_out)
        }
    }

    static QUEUED: Order<Span> = Order::new();

    /// Since the last line: passes queued, spans queued, submissions that
    /// claimed some, spans claimed, waits, microseconds waited, timeouts.
    static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

    fn limit() -> std::time::Duration {
        static US: OnceLock<u64> = OnceLock::new();
        std::time::Duration::from_micros(*US.get_or_init(|| {
            std::env::var("DARNER_THIN_HEAP_WAIT_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(20_000)
        }))
    }

    /// A pass, counted open until [`Pass::done`] (or dropped: it found
    /// nothing).
    pub(crate) struct Pass(bool);

    impl Pass {
        /// The pass ends with the refreshes it asked for.
        pub(crate) fn done(mut self, found: Vec<Span>) {
            self.0 = false;
            if !found.is_empty() {
                COUNTS[0].fetch_add(1, Relaxed);
                COUNTS[1].fetch_add(found.len() as u64, Relaxed);
            }
            QUEUED.end(found);
        }
    }

    impl Drop for Pass {
        fn drop(&mut self) {
            if self.0 {
                QUEUED.end(std::iter::empty());
            }
        }
    }

    /// Before a pass marks the frame's pass begun: counted open, with thin
    /// lists (none without).
    pub(crate) fn open() -> Option<Pass> {
        if !on() {
            return None;
        }
        QUEUED.open();
        Some(Pass(true))
    }

    /// A list skipped the frame's pass (with thin lists: the translating
    /// thread notes it for the recording).
    pub(crate) fn skipped() {
        if on() {
            SKIPPED_PASS.set(true);
        }
    }

    /// At a submission of the lists of ours `backs`: what passes queued goes
    /// in front of the first one's refreshes; with `wait` (one of them
    /// skipped a pass) once the passes open have ended.
    pub(super) fn claim(backs: &[This], wait: bool) {
        let (spans, waited, timed_out) = QUEUED.take(wait, limit());
        if wait {
            COUNTS[4].fetch_add(1, Relaxed);
            COUNTS[5].fetch_add(waited.as_micros() as u64, Relaxed);
            COUNTS[6].fetch_add(u64::from(timed_out), Relaxed);
        }
        if spans.is_empty() {
            return;
        }
        let Some(first) = backs.iter().find_map(|&b| super::super::host_lists_of(b).into_iter().next()) else {
            return;
        };
        COUNTS[2].fetch_add(1, Relaxed);
        COUNTS[3].fetch_add(spans.len() as u64, Relaxed);
        first.defer_refreshes_first(
            spans
                .into_iter()
                .filter(|(_, _, len)| *len > 0)
                .map(|(shadow, at, len)| {
                    (shadow, at as usize, len as usize, crate::askwhy::Ask::sized(crate::askwhy::Who::HeapViews, len))
                })
                .collect(),
        );
    }

    /// For [`super::line`].
    pub(super) fn line_text(frames: f64) -> String {
        let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
        format!(
            "heap buffer passes queued {:.2} ({:.0} ranges), claimed ahead by {:.2} submissions ({:.0} ranges); \
             submissions that waited for open passes {:.2}, {:.2} ms, {} timeouts (DARNER_THIN_HEAP_WAIT_US)",
            c[0] as f64 / frames,
            c[1] as f64 / frames,
            c[2] as f64 / frames,
            c[3] as f64 / frames,
            c[4] as f64 / frames,
            c[5] as f64 / 1000.0 / frames,
            c[6]
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Duration;

        /// What ended passes queued is taken whole, without waiting when not
        /// asked, and a pass still open stays open.
        #[test]
        fn a_take_without_wait_leaves_open_passes() {
            let order = Order::<u32>::new();
            order.open();
            order.end([1, 2]);
            order.open();
            let (items, waited, timed_out) = order.take(false, Duration::from_secs(10));
            assert_eq!((items, waited, timed_out), (vec![1, 2], Duration::ZERO, false));
            order.end([3]);
            assert_eq!(order.take(false, Duration::ZERO).0, vec![3]);
        }

        /// A take that waits gets what an open pass queues when it ends.
        #[test]
        fn a_take_waits_for_an_open_pass() {
            let order = Arc::new(Order::<u32>::new());
            order.open();
            let pass = {
                let order = order.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(30));
                    order.end([7]);
                })
            };
            let (items, waited, timed_out) = order.take(true, Duration::from_secs(10));
            assert_eq!(items, vec![7]);
            assert!(!timed_out);
            assert!(waited >= Duration::from_millis(20));
            pass.join().unwrap();
        }

        /// The wait is bounded: a pass that does not end leaves the take
        /// with what is queued, timed out.
        #[test]
        fn a_take_waits_at_most_its_limit() {
            let order = Order::<u32>::new();
            order.open();
            order.open();
            order.end([4]);
            let (items, _, timed_out) = order.take(true, Duration::from_millis(5));
            assert_eq!(items, vec![4]);
            assert!(timed_out);
        }
    }
}

#[cfg(test)]
mod repeat_tests {
    use super::{CLOSE, Plain, repeats};

    /// A stream holding one call, and where it begins (behind another word).
    fn written(op: u64, args: &[u64]) -> (Vec<u64>, Option<usize>) {
        let mut words = vec![7, op | (args.len() as u64) << 16];
        words.extend_from_slice(args);
        (words, Some(1))
    }

    fn after(first: (u64, &[u64]), op: u64, args: &[u64]) -> bool {
        let (words, last) = written(first.0, first.1);
        repeats(&words, last, op, args)
    }

    #[test]
    fn a_state_call_written_again_is_a_repeat() {
        let pipeline = Plain::SET_PIPELINE as u64;
        let constant = Plain::GRAPHICS_CONSTANT as u64;
        assert!(after((pipeline, &[0x1000]), pipeline, &[0x1000]));
        assert!(after((constant, &[2, 5, 0]), constant, &[2, 5, 0]));
        let mask = Plain::QUAD_MASK as u64;
        assert!(after((mask, &[0xffff]), mask, &[0xffff]));
    }

    #[test]
    fn another_call_or_other_words_are_not() {
        let constant = Plain::GRAPHICS_CONSTANT as u64;
        assert!(!after((constant, &[2, 5, 0]), constant, &[2, 6, 0]));
        assert!(!after((constant, &[2, 5, 0]), Plain::COMPUTE_CONSTANT as u64, &[2, 5, 0]));
        // The words that end a call are not taken for a call: a draw whose
        // base vertex is 0 and first instance TOPOLOGY's number, then
        // topology 0.
        let draw = Plain::DRAW_INDEXED as u64;
        assert!(!after((draw, &[36, 1, 0, 0, Plain::TOPOLOGY as u64]), Plain::TOPOLOGY as u64, &[0]));
        // A constant at the offset that is CLOSE's number, then the close.
        assert!(!after((Plain::COMPUTE_CONSTANT as u64, &[0, 7, CLOSE]), CLOSE, &[]));
    }

    #[test]
    fn work_is_done_each_time() {
        for op in [Plain::DRAW, Plain::DISPATCH, Plain::COPY_RESOURCE, Plain::WRITE32, Plain::SYNC_WAIT] {
            let op = op as u64;
            assert!(!after((op, &[1, 1, 1]), op, &[1, 1, 1]));
        }
        assert!(!after((CLOSE, &[]), CLOSE, &[]));
    }

    #[test]
    fn nothing_may_be_written_between() {
        let constant = Plain::GRAPHICS_CONSTANT as u64;
        let (mut words, last) = written(constant, &[2, 5, 0]);
        words.push(0);
        assert!(!repeats(&words, last, constant, &[2, 5, 0]));
        assert!(!repeats(&words, None, constant, &[2, 5, 0]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the tests' translation saw: the value of each `TOPOLOGY` call.
    static LOG: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    /// [`super::translate`] in the tests' recordings: no list is made, the
    /// calls are written into [`LOG`].
    pub(super) fn translate(_list: This, stream: &[u64]) -> (u64, bool) {
        let (mut i, mut calls, mut closed) = (0, 0, false);
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let w = &stream[i + 1..i + 1 + len];
            i += 1 + len;
            calls += 1;
            if op == CLOSE {
                closed = true;
            } else if op == Plain::TOPOLOGY as u64 {
                held(&LOG).push(w[0]);
            }
        }
        (calls, closed)
    }

    /// A recording's calls are translated in order, piece by piece as they
    /// are handed over, and it is done once its close is translated.
    #[test]
    fn a_recording_is_translated_in_order_and_done_at_its_close() {
        let topology = Plain::TOPOLOGY as u64;
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        let recording = f.recording.clone().unwrap();
        // Enough calls for several pieces.
        let calls = (CHUNK as u64) * 2;
        for v in 0..calls {
            f.put(topology, &[1_000_000 + v]);
        }
        assert!(held(&recording.inner).chunks.len() >= 3);
        assert!(!recording.done());
        // Not in READY for the threads (there are none in the tests): taken
        // out and run here, as a submission that helps does.
        assert!(help(&recording));
        assert!(!recording.done());
        f.close();
        assert!(help(&recording));
        assert!(recording.done());
        recording.wait();
        let log: Vec<u64> = held(&LOG).iter().copied().filter(|&v| v >= 1_000_000).collect();
        assert_eq!(log, (0..calls).map(|v| 1_000_000 + v).collect::<Vec<_>>());
        assert!(!recording.back().is_null());
        f.submitted = true;
    }

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 5] = [0, 2, 7, 8, 99];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot), "slot {slot} is written down and not there");
        }
        // Newer lists' own methods: written down, but for the timing marker,
        // which only logs.
        let newer = table(true);
        let plain = list_table(true);
        for (slot, method) in NEWER_METHODS {
            if slot == 60 {
                assert_eq!(newer[slot], method);
            } else {
                assert_ne!(newer[slot], plain[slot], "newer slot {slot}");
            }
        }
        assert_eq!(newer[61], execute_indirect as *const ());
        assert_eq!(newer[142], quad_mask as *const ());
        assert_eq!(newer[148], allocate_upload as *const ());
        let older = table(false);
        assert_eq!(older[59], execute_indirect as *const ());
        assert_eq!(older[56], set_marker as *const ());
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    struct Counted(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Relaxed);
        }
    }

    /// Work of ours written down in a stream is taken out of it once: run
    /// on the list the stream is translated on, or dropped unrun when the
    /// recording was let go of, or when the stream is never translated.
    #[test]
    fn external_work_is_taken_out_once() {
        use std::sync::atomic::AtomicUsize;
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(Mutex::new(Vec::<usize>::new()));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |list| {
                let _kept = &guard;
                held(&ran).push(list as usize);
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(super::translate(std::ptr::null(), &s, || true), (3, false));
        assert_eq!((held(&ran).len(), dropped.load(Relaxed)), (0, 2));
        // Not let go of: run on the list the stream is translated on.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(super::translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((held(&ran).clone(), dropped.load(Relaxed)), (vec![0], 3));
        // Never translated: dropped when the front lets go of its words.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.leave();
        assert_eq!(dropped.load(Relaxed), 4);
        // Handed over and dropped with its recording untranslated.
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.hand_over();
        let r = f.recording.take().unwrap();
        held(&READY).retain(|q| !Arc::ptr_eq(q, &r));
        drop(r);
        assert_eq!((held(&ran).len(), dropped.load(Relaxed)), (1, 5));
    }

    /// An upload block handed out at the call stays where it is, and goes
    /// with a stream that is never translated.
    #[test]
    fn an_upload_block_is_handed_out_at_the_call() {
        let mut list = super::super::tests_support::bare_list();
        let this: This = std::ptr::from_mut(&mut *list).cast();
        list.thin.begin(0, std::ptr::null());
        let place = allocate_upload(this, 100, 256);
        assert!(!place.is_null());
        assert_eq!(place as usize % 256, 0);
        // SAFETY: the 100 bytes just handed out.
        unsafe { std::ptr::write_bytes(place, 0xab, 100) };
        let s = &list.thin.words;
        let w = &s[s.len() - 4..];
        assert_eq!(w[0] & 0xffff, UPLOAD);
        assert_eq!((w[2], w[3]), (place as u64, 100));
        // SAFETY: the block written down, alive until the stream lets it go.
        let block = unsafe { &*(w[1] as *const Vec<u8>) };
        let into = place as usize - block.as_ptr() as usize;
        assert_eq!(block[into..into + 100], [0xab; 100]);
        list.thin.leave();
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    #[allow(unused_assignments)] // slot[1] is written only to show the record keeps what was there at the call
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        std::hint::black_box(&mut slot)[1] = 99;
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    /// Barrier groups and their records are copied at the call: the groups
    /// rebuilt from the words name copies with the same bytes; a group not
    /// read record by record keeps its count and a non-null pointer, a null
    /// one stays null, and null groups stay null.
    #[test]
    fn barrier_groups_are_copied_at_the_call() {
        let buffers: Vec<[u64; 5]> = vec![[1, 2, 0x100, 16, 32], [3, 4, 0x200, 0, 64]];
        let textures: Vec<[u64; 8]> = vec![[9; 8]];
        let groups: [[u64; 2]; 4] = [
            [2 | 2 << 32, buffers.as_ptr() as u64],
            [1 | 1 << 32, textures.as_ptr() as u64],
            [0 | 3 << 32, 0x1234],
            [2 | 1 << 32, 0],
        ];
        let (args, blob) = pack_groups(4, groups.as_ptr().cast());
        let mut words = args.clone();
        words.extend(blob.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())));
        let (count, again) = unpack_groups(&words);
        assert_eq!((count, again.len()), (4, 4));
        assert_eq!(again[0][0], groups[0][0]);
        // SAFETY: two buffer records rebuilt in `words`.
        assert_eq!(unsafe { std::slice::from_raw_parts(again[0][1] as *const [u64; 5], 2) }, &buffers[..]);
        // SAFETY: one texture record.
        assert_eq!(unsafe { *(again[1][1] as *const [u64; 8]) }, textures[0]);
        assert_eq!(again[2][0], groups[2][0]);
        assert_ne!(again[2][1], 0);
        assert_eq!(again[3], [groups[3][0], 0]);
        let (args, blob) = pack_groups(3, std::ptr::null());
        assert!(blob.is_empty());
        assert_eq!(unpack_groups(&args), (3, Vec::new()));
    }

    /// A table bind carries the calling thread's fill note to the
    /// translating thread, which finds it at the bind.
    #[test]
    fn a_table_bind_carries_its_fill_note() {
        let mut list = super::super::tests_support::bare_list();
        let this: This = std::ptr::from_mut(&mut *list).cast();
        list.thin.begin(0, std::ptr::null());
        // (A layout the fill reads two bytes of.)
        let layout = [0u8; 16];
        let layout = layout.as_ptr() as u64;
        crate::tablefill::filled(0x7000, 0);
        crate::tablefill::filled(0x5000, layout);
        graphics_table(this, 3, 0x5000);
        // Taken at the call.
        assert_eq!(crate::tablefill::noted(0x5000), None);
        let s = &list.thin.words;
        let w = &s[s.len() - 4..];
        assert_eq!((w[0] & 0xffff, w[1], w[2], w[3]), (TABLE, 3 << 32, 0x5000, layout));
        let note = std::thread::spawn(move || {
            crate::tablefill::renote(0x5000, layout);
            crate::tablefill::noted(0x5000)
        });
        assert_eq!(note.join().unwrap(), Some(layout));
        list.thin.leave();
    }
}
