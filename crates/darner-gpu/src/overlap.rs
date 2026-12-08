//! What frame N+1's early lists depend on of frame N's late lists
//! (`DARNER_OVERLAP_CENSUS=1`; off by default). Counting and log lines only:
//! nothing the card runs changes.
//!
//! Why: at native 1440p the card is idle for much of the frame, and frame
//! N's late compute (the lighting and GI main stretch, about 4.9 ms
//! profiled, roughly lists 38 to 52 of a frame; `scarlett-results/
//! overlap-study-20261207`) could run on a compute queue beside frame N+1's
//! early work (its compute, then the G-buffer mesh draws) if nothing of the
//! early work needs it: a skewed frame pipeline. Whether it can is a
//! question of the real dependencies between the two, which only the
//! running game shows.
//!
//! What is noted, per host list of the title (each part of a list the layer
//! cuts at its waits counts as a list), in sampled frames only: frame pairs
//! (N, N+1) with N a multiple of `DARNER_OVERLAP_CENSUS_EVERY` (64), the
//! frame before as context. A list's frame is the one the title was making
//! when it submitted the list (`crate::streamline::render_submit_begin`
//! gives it, on the thread that sends the submission), its position the
//! order the host submits the title's lists in that frame.
//!
//! - The card's time of the list (`crate::cardmeter`, a second late), its
//!   draws, dispatches, copies and clears, and its stretches (runs of
//!   dispatches, copies and unordered-access clears with no draw between)
//!   and islands (runs of draws and target clears).
//! - The textures it uses ([`crate::host::HostList::transition`]: every use
//!   by a draw's bindings, a copy, a clear, a resolve; the title's barriers,
//!   restorations and table slots shown unsampled are no use), by kind
//!   (render target, depth, unordered access, shader read, copy source and
//!   destination), and its first use: a write of every texel (a whole clear,
//!   a whole copy), a write, or a read. A texture whose first use in a frame
//!   is a whole write is the frame's own ("frame-local"); one read first
//!   carries history. The layer's own uses (depth twins, the upscaler's
//!   inputs and output) are told apart.
//! - Title memory by the views its draws and dispatches bind (buffer views
//!   of resources and of memory, constant buffers, the title's root views),
//!   written when the view is one of unordered access and the program
//!   stores; buffer copies; the refreshes and the declared writes of its
//!   steps at submission. Views picked from a heap by an index the shader
//!   computes, and title memory a shader reads or writes by address, are not
//!   known: such a list is flagged, and counted as touching anything
//!   ([`UNKNOWN`]).
//! - Its waits for memory values and the values it writes at the bottom of
//!   the pipe, by address: a wait depends on the latest list that writes
//!   that address.
//! - The layer's work in its submission (steps on the card, copies in the
//!   card's memory, fills beside, blocks on the card, uploads), which the
//!   second queue's rule I3 (`crate::host::q2`) orders behind everything, and
//!   its own scratch (the indirect clamps' budget, arguments and batches,
//!   depth twins).
//! - At each submission, how many submissions were in flight and the card
//!   time they hold (of the title's lists timed in the sampled frames).
//!
//! For each list of frame N+1 among the first `DARNER_OVERLAP_CENSUS_K`
//! (40), the lists of frame N it depends on directly are found by cause
//! ([`Cause`]), and every few seconds the latest of them is logged (median
//! and largest over the pairs), with the frame's main compute stretch (the
//! longest run of compute-only lists by card time, or
//! `DARNER_OVERLAP_CENSUS_C=<from>-<to>`) and how much of its card time no
//! early list of N+1 depends on, the largest buffer conflicts, and the CPU's
//! lead. Then, to say how much of frame N could run beside N+1's first
//! lists and what stops it: the textures that give the latest dependencies
//! (by memory, size and format), frame N's timeline, the split summary (for
//! N+1's lists before K, the latest list of N they depend on by cumulative
//! cause set, and the card time of N after it), buffer conflicts by
//! position, and N's lists with memory by address or views picked. A pair
//! whose frame N has under 80 % of the median list count is partial and
//! left out. Off, every hook returns at its first test.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether the census runs (`DARNER_OVERLAP_CENSUS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("DARNER_OVERLAP_CENSUS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                every = every(),
                first = first_k(),
                "DARNER_OVERLAP_CENSUS=1: what frame N+1's first lists depend on of frame N's, in frame pairs every {} frames \
                 (counting only)",
                every()
            );
        }
        on
    })
}

/// Frames between sampled pairs (`DARNER_OVERLAP_CENSUS_EVERY`, 64).
fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DARNER_OVERLAP_CENSUS_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64).clamp(8, 1 << 20)
    })
}

/// The early lists of frame N+1 looked at (`DARNER_OVERLAP_CENSUS_K`, 40).
fn first_k() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DARNER_OVERLAP_CENSUS_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(40).clamp(1, 256)
    })
}

/// `DARNER_OVERLAP_CENSUS_C=<from>-<to>`: frame N's main stretch by
/// position, instead of the one found.
fn stretch_set() -> Option<(u32, u32)> {
    static C: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *C.get_or_init(|| {
        let v = std::env::var("DARNER_OVERLAP_CENSUS_C").ok()?;
        let (a, b) = v.trim().split_once('-')?;
        let (a, b) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
        (a <= b).then_some((a, b))
    })
}

/// What a sampled frame is to the census.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    /// The frame before N: its card times count toward the CPU's lead.
    Before,
    /// Frame N.
    N,
    /// Frame N+1.
    Next,
}

fn role(frame: u64, every: u64) -> Option<Role> {
    match frame % every {
        0 => Some(Role::N),
        1 => Some(Role::Next),
        r if r == every - 1 => Some(Role::Before),
        _ => None,
    }
}

/// Whether lists recorded now are noted: the title is making a frame from
/// two before a sampled pair to two after it (lists are translated by
/// threads of ours, a little after the title's calls).
pub(crate) fn recording() -> bool {
    on() && window(crate::queue::presented().wrapping_add(1), every())
}

fn window(making: u64, every: u64) -> bool {
    let f = making % every;
    f + 2 >= every || f <= 3
}

/// A host list's notes: the recording they are of (plus one; 0 none open)
/// and what was noted.
#[derive(Default)]
pub(crate) struct Slot {
    open: AtomicU64,
    rec: Mutex<Option<Box<Rec>>>,
}

/// What draws, dispatches and clears are to the census.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Work {
    Draw = 0,
    Dispatch = 1,
    Copy = 2,
    /// A clear of a render target or depth (the drawing queue's only).
    ClearTarget = 3,
    /// A clear of an unordered access view.
    ClearUav = 4,
}

impl Work {
    /// 1: may run in a stretch of compute; 2: an island of drawing.
    fn class(self) -> u8 {
        match self {
            Work::Draw | Work::ClearTarget => ISLAND,
            _ => STRETCH,
        }
    }
}

const STRETCH: u8 = 1;
const ISLAND: u8 = 2;

/// [`Rec::unknown`]: views picked from a heap by a computed index, read or
/// written; title memory by address, read or written.
pub(crate) const PICK_READ: u8 = 1;
pub(crate) const PICK_WRITE: u8 = 2;
pub(crate) const ADDR_READ: u8 = 4;
pub(crate) const ADDR_WRITE: u8 = 8;
const UNKNOWN_READS: u8 = PICK_READ | ADDR_READ;
const UNKNOWN_WRITES: u8 = PICK_WRITE | ADDR_WRITE;

/// The layer's scratch a list uses ([`Listed::scratch`]).
pub(crate) const S_BUDGET: u8 = 1;
pub(crate) const S_ARGS: u8 = 2;
pub(crate) const S_BATCHES: u8 = 4;
pub(crate) const S_TWINS: u8 = 8;

/// A texture's first use in a list or a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum First {
    Read,
    /// A write of some texels, or of all of them for all that is known.
    Write,
    /// A write of every texel: a whole clear or copy.
    Whole,
}

/// Kinds of use ([`Tex::kinds`]).
const K_TARGET: u8 = 1;
const K_DEPTH: u8 = 2;
const K_UAV: u8 = 4;
const K_READ: u8 = 8;
const K_COPY_SRC: u8 = 16;
const K_COPY_DST: u8 = 32;

/// A texture's uses in one list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Tex {
    first: First,
    read: bool,
    write: bool,
    kinds: u8,
    /// Every use is the layer's own.
    layer_only: bool,
    uses: u32,
    /// The program bound at its first use and at its first write
    /// (`u16::MAX`: none; a target is set before the draw's pipeline, so
    /// its program may be the draw's before).
    prog: u16,
    write_prog: u16,
    id: Ident,
}

/// What names a texture in the report: its memory (the title's; for the
/// layer's own, the host copy's key), size and format (DXGI's numbering).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(crate) struct Ident {
    at: u64,
    width: u32,
    height: u32,
    format: u32,
    layer: bool,
}

impl Ident {
    /// Title texture `resource`'s.
    fn of(resource: crate::object::This) -> Ident {
        match crate::resource::texture_memory(resource) {
            Some((at, desc)) => {
                let (_, width, height, _, _, format) = desc.shape();
                Ident { at: at as u64, width: width as u32, height, format, layer: false }
            }
            None => Ident { at: resource as u64, ..Ident::default() },
        }
    }

    /// A texture of the layer's, `key` its host copy.
    fn layer(key: usize, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> Ident {
        // SAFETY: a live resource the caller's list holds.
        let d = unsafe { texture.GetDesc() };
        Ident { at: key as u64, width: d.Width as u32, height: d.Height, format: d.Format.0 as u32, layer: true }
    }

    fn text(&self) -> String {
        format!(
            "{} {:#x} {}x{} format {}",
            if self.layer { "layer copy" } else { "at" },
            self.at,
            self.width,
            self.height,
            self.format
        )
    }
}

/// Kinds of use as text ('-': none).
fn kinds_text(kinds: u8) -> String {
    let names = ["target", "depth", "unordered", "read", "copy source", "copy destination"];
    let v: Vec<&str> = names.iter().enumerate().filter(|(i, _)| kinds >> i & 1 != 0).map(|(_, n)| *n).collect();
    if v.is_empty() { "-".into() } else { v.join("+") }
}

/// Host states (D3D12's).
const RENDER_TARGET: u32 = 0x4;
const UNORDERED: u32 = 0x8;
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_READS: u32 = 0x40 | 0x80;
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
const RESOLVE_DEST: u32 = 0x1000;
const RESOLVE_SOURCE: u32 = 0x2000;

/// What a state is a use of: (reads, writes, kinds).
pub(crate) fn state_use(state: u32) -> (bool, bool, u8) {
    let mut kinds = 0;
    if state & RENDER_TARGET != 0 {
        kinds |= K_TARGET;
    }
    if state & (DEPTH_WRITE | DEPTH_READ) != 0 {
        kinds |= K_DEPTH;
    }
    if state & UNORDERED != 0 {
        kinds |= K_UAV;
    }
    if state & SHADER_READS != 0 {
        kinds |= K_READ;
    }
    if state & (COPY_SOURCE | RESOLVE_SOURCE) != 0 {
        kinds |= K_COPY_SRC;
    }
    if state & (COPY_DEST | RESOLVE_DEST) != 0 {
        kinds |= K_COPY_DST;
    }
    let write = state & (RENDER_TARGET | UNORDERED | DEPTH_WRITE | COPY_DEST | RESOLVE_DEST) != 0;
    // (A target is read by blending, a depth target by its test, an unordered
    // view perhaps: each a read as well; the common state too.)
    let read = state & !(COPY_DEST | RESOLVE_DEST) != 0 || state == 0;
    (read, write, kinds)
}

/// The most buffer ranges a list keeps (more are counted).
const RANGES_MOST: usize = 8192;

/// What one list did, as noted.
pub(crate) struct Rec {
    recording: u64,
    textures: HashMap<usize, Tex>,
    /// Title memory by view: (address, bytes) -> (1 read | 2 written, program).
    ranges: HashMap<(u64, u64), (u8, u16)>,
    overflow: u64,
    progs: Vec<Box<str>>,
    prog_at: HashMap<Box<str>, u16>,
    prog: u16,
    unknown: u8,
    labels: Vec<u64>,
    waits: Vec<u64>,
    counts: [u32; 5],
    first_class: u8,
    last_class: u8,
    stretches: u32,
    islands: u32,
}

impl Rec {
    pub(crate) fn new(recording: u64) -> Rec {
        Rec {
            recording,
            textures: HashMap::new(),
            ranges: HashMap::new(),
            overflow: 0,
            progs: Vec::new(),
            prog_at: HashMap::new(),
            prog: u16::MAX,
            unknown: 0,
            labels: Vec::new(),
            waits: Vec::new(),
            counts: [0; 5],
            first_class: 0,
            last_class: 0,
            stretches: 0,
            islands: 0,
        }
    }

    /// [`Rec::texture_as`], unnamed.
    #[cfg(test)]
    fn texture(&mut self, key: usize, state: u32, whole: bool, layer: bool) {
        self.texture_as(key, state, whole, layer, Ident::default);
    }

    /// A use of texture `key` in host state `state`; `whole`: the use
    /// writes every texel; `layer`: the layer's own; `id` names it, asked
    /// at its first use in the list only.
    fn texture_as(&mut self, key: usize, state: u32, whole: bool, layer: bool, id: impl FnOnce() -> Ident) {
        let (read, write, kinds) = state_use(state);
        let prog = self.prog;
        match self.textures.get_mut(&key) {
            None => {
                let first = match (write, whole) {
                    (true, true) => First::Whole,
                    (true, false) => First::Write,
                    _ => First::Read,
                };
                let write_prog = if write { prog } else { u16::MAX };
                self.textures
                    .insert(key, Tex { first, read, write, kinds, layer_only: layer, uses: 1, prog, write_prog, id: id() });
            }
            // (A whole write after other uses is not the first use.)
            Some(t) => {
                if write && !t.write {
                    t.write_prog = prog;
                }
                t.read |= read;
                t.write |= write;
                t.kinds |= kinds;
                t.layer_only &= layer;
                t.uses += 1;
            }
        }
    }

    /// `key` is written whole before anything the list records (a frame
    /// twin's carry in its prelude, [`carried`]): its first use whatever
    /// the list's own first one was.
    fn carried_into(&mut self, key: usize, id: impl FnOnce() -> Ident) {
        const COPY_DEST: u32 = 0x400;
        match self.textures.get_mut(&key) {
            Some(t) => {
                t.first = First::Whole;
                if !t.write {
                    t.write_prog = u16::MAX;
                }
                t.write = true;
                t.uses += 1;
            }
            None => self.texture_as(key, COPY_DEST, true, true, id),
        }
    }

    /// The use just noted of `key` writes every texel (a whole clear or copy).
    pub(crate) fn whole(&mut self, key: usize) {
        if let Some(t) = self.textures.get_mut(&key)
            && t.first == First::Write
            && t.uses == 1
        {
            t.first = First::Whole;
        }
    }

    /// `bytes` of title memory at `at`, read or written.
    pub(crate) fn buffer(&mut self, at: u64, bytes: u64, write: bool) {
        if at == 0 || bytes == 0 {
            return;
        }
        let bit = if write { 2 } else { 1 };
        let prog = self.prog;
        if let Some(e) = self.ranges.get_mut(&(at, bytes)) {
            e.0 |= bit;
            return;
        }
        if self.ranges.len() >= RANGES_MOST {
            self.overflow += 1;
            return;
        }
        self.ranges.insert((at, bytes), (bit, prog));
    }

    /// A piece of work; with the pipeline bound for it.
    pub(crate) fn work(&mut self, work: Work, pipeline: Option<&str>) {
        self.counts[work as usize] += 1;
        let class = work.class();
        if self.last_class != class {
            if class == STRETCH {
                self.stretches += 1;
            } else {
                self.islands += 1;
            }
            if self.first_class == 0 {
                self.first_class = class;
            }
            self.last_class = class;
        }
        if let Some(name) = pipeline {
            self.prog = match self.prog_at.get(name) {
                Some(&p) => p,
                None if self.progs.len() < u16::MAX as usize - 1 => {
                    let p = self.progs.len() as u16;
                    self.progs.push(name.into());
                    self.prog_at.insert(name.into(), p);
                    p
                }
                None => u16::MAX,
            };
        }
    }

    pub(crate) fn unknown(&mut self, bits: u8) {
        self.unknown |= bits;
    }

    /// A value written at the bottom of the pipe at `address`.
    pub(crate) fn label(&mut self, address: u64) {
        if !self.labels.contains(&address) {
            self.labels.push(address);
        }
    }

    /// A wait for the value at `address`.
    pub(crate) fn wait(&mut self, address: u64) {
        if !self.waits.contains(&address) {
            self.waits.push(address);
        }
    }

    fn name(&self, prog: u16) -> &str {
        self.progs.get(usize::from(prog)).map_or("(no pipeline)", |p| p)
    }

    /// Its first two programs, and how many more.
    fn leads(&self) -> String {
        // (A pipeline's name is its programs in brackets.)
        let mut s: Vec<String> = self.progs.iter().take(2).map(|p| p.chars().take(56).collect()).collect();
        if self.progs.len() > 2 {
            s.push(format!("+{} more", self.progs.len() - 2));
        }
        if s.is_empty() { "-".into() } else { s.join(" ") }
    }
}

/// Runs `f` on `list`'s notes of its recording now, made if there are none.
fn with(list: &crate::host::HostList, f: impl FnOnce(&mut Rec)) {
    let recording = list.recording();
    let mut slot = list.overlap.rec.lock().unwrap_or_else(|e| e.into_inner());
    if slot.as_ref().is_none_or(|r| r.recording != recording) {
        *slot = Some(Box::new(Rec::new(recording)));
        list.overlap.open.store(recording + 1, Relaxed);
    }
    if let Some(rec) = slot.as_mut() {
        f(rec);
    }
}

/// Whether what `list` records now is noted: in the frames around a pair,
/// and to its end for a list begun then.
#[inline]
pub(crate) fn wants(list: &crate::host::HostList) -> bool {
    on() && (recording() || list.overlap.open.load(Relaxed) == list.recording() + 1)
}

/// A title texture's host copy `key` used in host state `state` by
/// `list` ([`crate::host::HostList::transition`]).
pub(crate) fn texture(list: &crate::host::HostList, resource: crate::object::This, key: usize, state: u32) {
    use crate::alias_rt::Via;
    if !wants(list) {
        return;
    }
    let via = crate::alias_rt::current_via();
    // (A barrier changes a state and touches no texel; a restoration puts one
    // back; a slot shown unsampled is no read.)
    if matches!(via, Via::Barrier | Via::Idle) || crate::alias_rt::is_restoring() {
        return;
    }
    let whole = crate::alias_rt::current_init();
    with(list, |r| r.texture_as(key, state, whole, via == Via::Layer, || Ident::of(resource)));
}

/// A texture of the layer's (`key`: a depth twin, a plane; `texture` its
/// host resource) used in `state`.
pub(crate) fn layer_texture(
    list: &crate::host::HostList,
    key: usize,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
) {
    if wants(list) {
        with(list, |r| r.texture_as(key, state, false, true, || Ident::layer(key, texture)));
    }
}

/// The use just noted of title resource `resource` wrote every texel.
pub(crate) fn whole(list: &crate::host::HostList, resource: crate::object::This) {
    // (`DARNER_FRAME_TWINS=check` takes the same signal.)
    crate::twins::whole(&list.frame_twins, resource);
    if !wants(list) {
        return;
    }
    // (The copy the list uses, `crate::twins`: the census keys by copy.)
    if let Some(copy) = crate::resource::host_copy_in(resource, list) {
        let key = std::sync::Arc::as_ptr(&copy) as usize;
        with(list, |r| r.whole(key));
    }
}

/// `DARNER_FRAME_TWINS=1`: the prelude of `list` copies frame twin copy
/// `to` whole from copy `from` before the list runs (`crate::twins::Carry`):
/// noted as the list's read of `from` and its whole write of `to`, first, so
/// the census shows the renaming. Before the list's notes are taken.
pub(crate) fn carried(
    list: &crate::host::HostList,
    from: &crate::resource::HostTexture,
    to: &crate::resource::HostTexture,
) {
    const COPY_SOURCE: u32 = 0x800;
    if !wants(list) {
        return;
    }
    let (from_key, to_key) = (std::ptr::from_ref(from) as usize, std::ptr::from_ref(to) as usize);
    with(list, |r| {
        r.texture_as(from_key, COPY_SOURCE, false, true, || Ident::layer(from_key, &from.texture));
        r.carried_into(to_key, || Ident::layer(to_key, &to.texture));
    });
}

/// A piece of work recorded into `list`, with the pipeline it runs.
pub(crate) fn work(list: &crate::host::HostList, work: Work, pipeline: Option<&str>) {
    if wants(list) {
        with(list, |r| r.work(work, pipeline));
    }
}

/// Title memory `list` reads or writes: (address, bytes, written), and what
/// is not known of it ([`PICK_READ`] and the rest).
pub(crate) fn buffers(list: &crate::host::HostList, ranges: &[(u64, u64, bool)], unknown: u8) {
    if ranges.is_empty() && unknown == 0 {
        return;
    }
    with(list, |r| {
        for &(at, bytes, write) in ranges {
            r.buffer(at, bytes, write);
        }
        r.unknown(unknown);
    });
}

/// A copy of title memory in `list`: `bytes` from `from` to `to`.
pub(crate) fn copy(list: &crate::host::HostList, to: u64, from: u64, bytes: u64) {
    if wants(list) {
        with(list, |r| {
            r.work(Work::Copy, None);
            r.buffer(to, bytes, true);
            r.buffer(from, bytes, false);
        });
    }
}

/// `list` writes a value at `address` at the bottom of the pipe.
pub(crate) fn label(list: &crate::host::HostList, address: u64) {
    if wants(list) {
        with(list, |r| r.label(address));
    }
}

/// `list` (the part a wait stands before) waits for the value at `address`.
pub(crate) fn wait(list: &crate::host::HostList, address: u64) {
    if wants(list) {
        with(list, |r| r.wait(address));
    }
}

thread_local! {
    /// The title's frame of the submission this thread sends now.
    static FRAME: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The submission this thread sends next is of the title's frame `frame`.
pub(crate) fn title_frame(frame: u64) {
    if on() {
        FRAME.set(frame);
    }
}

/// Whether the submission this thread sends is of a sampled frame.
pub(crate) fn sampled_submission() -> bool {
    on() && sampled(FRAME.get())
}

/// Whether the title's frame `frame` is one of a sampled pair or its context
/// (0: not given).
fn sampled(frame: u64) -> bool {
    frame != 0 && role(frame, every()).is_some()
}

/// A title list as submitted, for [`submitted`].
pub(crate) struct Listed {
    pub(crate) rec: Option<Box<Rec>>,
    /// Its card meter pair (`u32::MAX`: none).
    pub(crate) pair: u32,
    /// Title memory its steps refresh (read) and its shaders' declared
    /// writes, at submission.
    pub(crate) steps_reads: Vec<(u64, u64)>,
    pub(crate) steps_writes: Vec<(u64, u64)>,
    /// [`S_BUDGET`] and the rest.
    pub(crate) scratch: u8,
    // Filled here.
    pos: u32,
    sub: u64,
    queue: u8,
    work: u8,
    us: Option<u64>,
}

impl Listed {
    pub(crate) fn new(rec: Option<Box<Rec>>, pair: u32, steps_reads: Vec<(u64, u64)>, steps_writes: Vec<(u64, u64)>, scratch: u8) -> Listed {
        Listed { rec, pair, steps_reads, steps_writes, scratch, pos: 0, sub: 0, queue: 0, work: 0, us: None }
    }
}

/// `list`'s notes, taken at its submission.
pub(crate) fn take(list: &crate::host::HostList) -> Option<Box<Rec>> {
    let recording = list.recording();
    list.overlap.open.store(0, Relaxed);
    list.overlap.rec.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|r| r.recording == recording)
}

/// A sampled frame's lists and submissions as they come.
struct Gathered {
    lists: Vec<Listed>,
    /// (number, submissions finished then).
    subs: Vec<(u64, u64)>,
    last: std::time::Instant,
}

#[derive(Default)]
struct Collect {
    frames: std::collections::BTreeMap<u64, Gathered>,
    /// Card meter pair -> (frame, index in its lists).
    pairs: HashMap<u32, (u64, usize)>,
}

static COLLECT: Mutex<Option<Collect>> = Mutex::new(None);
/// Pairs waiting for their card time ([`card_read`] looks only if any).
static WAITING: AtomicUsize = AtomicUsize::new(0);

/// A title submission of the frame [`title_frame`] gave: its number, the
/// submissions finished then, its title queue's list type, the layer's work
/// in it (`crate::host::compute_queue::KEPT_STEPS` and the rest), its lists.
pub(crate) fn submitted(number: u64, finished: u64, queue: Option<u32>, work: u8, lists: Vec<Listed>) {
    let frame = FRAME.get();
    if !on() || !sampled(frame) {
        return;
    }
    let mut collect = COLLECT.lock().unwrap_or_else(|e| e.into_inner());
    let c = collect.get_or_insert_with(Collect::default);
    let g = c.frames.entry(frame).or_insert_with(|| Gathered { lists: Vec::new(), subs: Vec::new(), last: std::time::Instant::now() });
    g.subs.push((number, finished));
    g.last = std::time::Instant::now();
    for mut l in lists {
        l.pos = g.lists.len() as u32;
        l.sub = number;
        l.queue = queue.unwrap_or(0) as u8;
        l.work = work;
        if l.pair != u32::MAX {
            c.pairs.insert(l.pair, (frame, g.lists.len()));
            WAITING.fetch_add(1, Relaxed);
        }
        g.lists.push(l);
    }
}

/// The card meter read pair `pair`, a title list's: `us` microseconds.
pub(crate) fn card_read(pair: u32, us: u64) {
    if WAITING.load(Relaxed) == 0 {
        return;
    }
    let mut collect = COLLECT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = collect.as_mut() else { return };
    if let Some((frame, i)) = c.pairs.remove(&pair) {
        WAITING.fetch_sub(1, Relaxed);
        if let Some(l) = c.frames.get_mut(&frame).and_then(|g| g.lists.get_mut(i)) {
            l.us = Some(us);
        }
    }
}

/// The title presented frame `frame`: a pair whose lists are all in and
/// timed (or waited for long enough) goes to a thread of ours to be looked at.
pub(crate) fn presented(frame: u64) {
    if !on() {
        return;
    }
    let every = every();
    let taken = {
        let mut collect = COLLECT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = collect.as_mut() else { return };
        let Some(&n) = c.frames.keys().find(|&&f| role(f, every) == Some(Role::N)) else {
            // (Context frames whose pair never came.)
            c.frames.retain(|&f, _| f + every > frame);
            return;
        };
        // Frame N+1 is done being submitted once the title makes N+3; its
        // pairs are read a second after.
        let next = c.frames.get(&(n + 1));
        let quiet = next.is_some_and(|g| g.last.elapsed() > std::time::Duration::from_millis(1500));
        let timed = [n - 1, n, n + 1].iter().all(|f| {
            c.frames.get(f).is_none_or(|g| g.lists.iter().all(|l| l.us.is_some() || l.pair == u32::MAX))
        });
        let late = next.is_some_and(|g| g.last.elapsed() > std::time::Duration::from_secs(4));
        if frame < n + 3 || !(quiet && timed || late) {
            if frame > n + every {
                // (A pair without its second frame.)
                c.frames.remove(&n);
            }
            return;
        }
        let before = c.frames.remove(&(n - 1));
        let (Some(fn0), Some(fn1)) = (c.frames.remove(&n), c.frames.remove(&(n + 1))) else {
            return;
        };
        c.pairs.retain(|_, (f, _)| *f > n + 1);
        WAITING.store(c.pairs.len(), Relaxed);
        (n, before, fn0, fn1)
    };
    let (n, before, fn0, fn1) = taken;
    let spawned = std::thread::Builder::new().name("darner-overlap".into()).spawn(move || {
        // (Card time by submission, of the title's timed lists.)
        let mut card: HashMap<u64, u64> = HashMap::new();
        for g in before.iter().chain([&fn0, &fn1]) {
            for l in &g.lists {
                if let Some(us) = l.us {
                    *card.entry(l.sub).or_default() += us;
                }
            }
        }
        let subs: Vec<(u64, u64)> = fn0.subs.iter().chain(&fn1.subs).copied().collect();
        let result = analyze(&fn0.lists, &fn1.lists, first_k(), stretch_set());
        let lead = lead(&subs, &card);
        add(n, result, lead, &fn1.lists);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "overlap census: no thread to look at a pair");
    }
}

// ---------------------------------------------------------------- the look

/// Why a list of frame N+1 depends on one of frame N.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cause {
    /// A texture: read after a write (history), or written after a use, no
    /// renaming.
    Texture = 0,
    /// The same, frame-local textures (first used by a whole write in N+1)
    /// renamed: only reads of history and writes of carried textures stay.
    Renamed = 1,
    /// As [`Cause::Renamed`], with every texture first written in N+1
    /// renamed (whole or not: the coverage of a draw is not known).
    Loose = 2,
    /// Title memory one writes and the other reads or writes.
    Buffer = 3,
    /// Views picked by an index, or memory by address, on either side: what
    /// it touches is not known (a bound: anything).
    Unknown = 4,
    /// A wait for a memory value the frame N list writes.
    Wait = 5,
    /// A texture only the layer's own uses touch (depth twins, the
    /// upscaler's).
    LayerTexture = 6,
    /// The layer's work in the submission, which rule I3 orders behind
    /// everything given before.
    LayerWork = 7,
}

const CAUSES: usize = 8;
const CAUSE_NAMES: [&str; CAUSES] =
    ["texture", "renamed", "loose", "buffer", "unknown", "wait", "layer textures", "layer work"];

/// Causes joined: all (no renaming), renamed (frame-local textures), seen
/// (renamed, without what is not known and without rule I3).
const COMBOS: [(&str, &[Cause]); 3] = [
    ("all", &[Cause::Texture, Cause::Buffer, Cause::Unknown, Cause::Wait, Cause::LayerTexture, Cause::LayerWork]),
    ("renamed", &[Cause::Renamed, Cause::Buffer, Cause::Unknown, Cause::Wait, Cause::LayerTexture, Cause::LayerWork]),
    ("seen", &[Cause::Renamed, Cause::Buffer, Cause::Wait, Cause::LayerTexture]),
];

/// The split summary's cause sets, each with the ones before it: (a) the
/// loose textures and title waits, (b) the renamed textures, (c) buffers,
/// (d) what is not known, (e) the layer's textures and work (all of it is
/// the 'renamed' combination of [`COMBOS`]).
const SETS: usize = 5;
const SET_CAUSES: [(&str, &[Cause]); SETS] = [
    ("a loose+waits", &[Cause::Loose, Cause::Wait]),
    ("b +renamed", &[Cause::Renamed]),
    ("c +buffers", &[Cause::Buffer]),
    ("d +unknown", &[Cause::Unknown]),
    ("e +layer", &[Cause::LayerTexture, Cause::LayerWork]),
];

/// N+1's first lists the split summary looks at.
const SPLIT_K: [usize; 5] = [8, 12, 20, 30, 40];

/// A set of frame N's lists by index.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
struct Bits(Vec<u64>);

impl Bits {
    fn with(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }
    fn set(&mut self, i: usize) {
        if let Some(w) = self.0.get_mut(i / 64) {
            *w |= 1 << (i % 64);
        }
    }
    fn all(&mut self, n: usize) {
        for i in 0..n {
            self.set(i);
        }
    }
    fn has(&self, i: usize) -> bool {
        self.0.get(i / 64).is_some_and(|w| w & (1 << (i % 64)) != 0)
    }
    fn or(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= b;
        }
    }
    fn last(&self) -> Option<usize> {
        self.0.iter().enumerate().rev().find(|(_, w)| **w != 0).map(|(i, w)| i * 64 + 63 - w.leading_zeros() as usize)
    }
}

/// Joined spans of `ranges` (from, to), sorted.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|r| r.1 > r.0);
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match out.last_mut() {
            Some(l) if r.0 <= l.1 => l.1 = l.1.max(r.1),
            _ => out.push(r),
        }
    }
    out
}

/// Bytes in both joined span lists, and the first span of them.
fn common(a: &[(u64, u64)], b: &[(u64, u64)]) -> (u64, Option<(u64, u64)>) {
    let (mut i, mut j, mut bytes, mut first) = (0, 0, 0, None);
    while i < a.len() && j < b.len() {
        let from = a[i].0.max(b[j].0);
        let to = a[i].1.min(b[j].1);
        if to > from {
            bytes += to - from;
            first.get_or_insert((from, to));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    (bytes, first)
}

/// A list ready to be compared.
struct Prep<'a> {
    l: &'a Listed,
    reads: Vec<(u64, u64)>,
    writes: Vec<(u64, u64)>,
    /// The program of the view at an address: (from, to, 1 read | 2 written, program).
    views: Vec<(u64, u64, u8, u16)>,
    unknown: u8,
    any_read: bool,
    any_write: bool,
}

impl<'a> Prep<'a> {
    fn of(l: &'a Listed) -> Prep<'a> {
        let (mut reads, mut writes) = (l.steps_reads.clone(), l.steps_writes.clone());
        let mut views = Vec::new();
        let (mut unknown, mut tex_read, mut tex_write) = (0, false, false);
        if let Some(r) = &l.rec {
            for (&(at, len), &(rw, prog)) in &r.ranges {
                let end = at.saturating_add(len);
                if rw & 1 != 0 {
                    reads.push((at, end));
                }
                if rw & 2 != 0 {
                    writes.push((at, end));
                }
                views.push((at, end, rw, prog));
            }
            unknown = r.unknown;
            tex_read = r.textures.values().any(|t| t.read);
            tex_write = r.textures.values().any(|t| t.write);
        }
        views.sort_unstable();
        let (reads, writes) = (joined(reads), joined(writes));
        Prep {
            l,
            any_read: !reads.is_empty() || tex_read || unknown & UNKNOWN_READS != 0,
            any_write: !writes.is_empty() || tex_write || unknown & UNKNOWN_WRITES != 0,
            reads,
            writes,
            views,
            unknown,
        }
    }

    /// The program whose view (read: 1, written: 2) holds `at`.
    fn program(&self, at: u64, bit: u8) -> &str {
        let found = self.views.iter().find(|v| v.0 <= at && at < v.1 && v.2 & bit != 0);
        match (found, &self.l.rec) {
            (Some(v), Some(r)) => r.name(v.3),
            _ => "(steps at submission)",
        }
    }
}

/// A buffer conflict found between two lists.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Conflict {
    /// "read after write" (N+1 reads what N wrote), "write after read",
    /// "write after write".
    kind: &'static str,
    bytes: u64,
    n_prog: String,
    next_prog: String,
    n_pos: u32,
    next_pos: u32,
    /// The lists' first programs ([`Rec::leads`]).
    n_lead: String,
    next_lead: String,
}

/// The texture that gives an early list of N+1 its latest dependency on
/// frame N, by one texture cause.
#[derive(Clone, Debug)]
struct TexDep {
    next_pos: u32,
    /// [`Cause::Texture`], [`Cause::Renamed`] or [`Cause::Loose`].
    cause: usize,
    id: Ident,
    n_pos: u32,
    n_kinds: u8,
    /// The program of N's use (its write, if it wrote) and N's list's lead.
    n_use: String,
    n_lead: String,
    next_kinds: u8,
    next_use: String,
    next_lead: String,
}

/// A list of frame N, for the timeline and the lists not known.
#[derive(Clone, Default, Debug)]
struct Line {
    pos: u32,
    queue: u8,
    us: Option<u64>,
    draws: u32,
    dispatches: u32,
    leads: String,
    unknown: u8,
    recorded: bool,
    work: u8,
}

/// What one pair showed.
#[derive(Default, Debug)]
struct PairResult {
    /// Frame N.
    frame: u64,
    /// Lists of frame N.
    n_lists: usize,
    /// Frame N's lists by position.
    lines: Vec<Line>,
    /// Per early list of N+1 and texture cause, the texture of its latest
    /// dependency.
    tex: Vec<TexDep>,
    /// The CPU's lead at each submission ([`lead`]); N+1's first lists
    /// looked at, and of them those with the layer's work and scratch.
    leads: Vec<(u64, u64, u64)>,
    early: u64,
    work: [u64; 8],
    scratch: [u64; 4],
    /// Per list of N+1 looked at: its position, its card time, its first
    /// pipeline, draws and dispatches, queue, layer work and scratch; the
    /// latest list of N by cause and by combination, and the latest "seen"
    /// in order (the most of it and of every list before).
    rows: Vec<Row>,
    /// Frame N's main stretch: positions, card microseconds, whether set.
    stretch: Option<(u32, u32, u64, bool)>,
    /// Of it, by combination: microseconds free of N+1's early lists, and
    /// the free tail (after the latest dependency inside it).
    free: [(u64, u64); 3],
    conflicts: Vec<Conflict>,
    stats: Stats,
}

#[derive(Default, Debug, Clone)]
struct Row {
    us: Option<u64>,
    lead: String,
    draws: u32,
    dispatches: u32,
    queue: u8,
    work: u8,
    scratch: u8,
    recorded: bool,
    latest: [Option<u32>; CAUSES],
    combos: [Option<u32>; 3],
    in_order: Option<u32>,
    /// The latest by the split summary's cause sets ([`SET_CAUSES`]).
    sets: [Option<u32>; SETS],
}

#[derive(Default, Debug, Clone)]
struct Stats {
    card_us: u64,
    timed: u32,
    counts: [u64; 5],
    stretches: u64,
    islands: u64,
    /// Across list ends (the frame's lists one after the other).
    stretches_frame: u64,
    islands_frame: u64,
    textures: u64,
    local: u64,
    written_first: u64,
    carried: u64,
    /// Textures by kind of use: targets, depth, unordered, shader reads,
    /// copy sources, copy destinations; used by the layer alone somewhere.
    kinds: [u64; 7],
    ranges: u64,
    overflow: u64,
    picked: u64,
    by_address: u64,
    unrecorded: u64,
    /// Waits of N+1's early lists: on a frame N list, on an earlier N+1
    /// list, on neither.
    waits: [u64; 3],
    labels: u64,
}

/// What `n` (frame N's lists, by position) and `next` (N+1's) show, for
/// N+1's first `k` lists; `set`: N's main stretch by position.
fn analyze(n: &[Listed], next: &[Listed], k: usize, set: Option<(u32, u32)>) -> PairResult {
    let m = n.len();
    let prep_n: Vec<Prep> = n.iter().map(Prep::of).collect();
    let prep_next: Vec<Prep> = next.iter().map(Prep::of).collect();
    let mut out = PairResult { n_lists: m, ..Default::default() };
    stats(n, &mut out.stats);
    out.lines = n
        .iter()
        .map(|l| {
            let mut line = Line { pos: l.pos, queue: l.queue, us: l.us, work: l.work, recorded: l.rec.is_some(), ..Default::default() };
            match &l.rec {
                Some(r) => {
                    line.draws = r.counts[Work::Draw as usize];
                    line.dispatches = r.counts[Work::Dispatch as usize];
                    line.leads = r.leads();
                    line.unknown = r.unknown;
                }
                None => line.leads = "-".into(),
            }
            line
        })
        .collect();
    let leads = |l: &Listed| l.rec.as_ref().map_or_else(|| "-".to_string(), |r| r.leads());
    // Frame N's uses by texture, and the latest writer of each address.
    let mut by_tex: HashMap<usize, Vec<(usize, Tex)>> = HashMap::new();
    let mut labels_n: HashMap<u64, usize> = HashMap::new();
    for (i, l) in n.iter().enumerate() {
        if let Some(r) = &l.rec {
            for (&key, &t) in &r.textures {
                by_tex.entry(key).or_default().push((i, t));
            }
            for &a in &r.labels {
                labels_n.insert(a, i);
            }
        }
    }
    // Frame N+1's first use of each texture.
    let mut first_next: HashMap<usize, First> = HashMap::new();
    for l in next {
        if let Some(r) = &l.rec {
            for (&key, t) in &r.textures {
                first_next.entry(key).or_insert(t.first);
            }
        }
    }
    let mut wrote: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut labels_next: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut in_order: Option<u32> = None;
    let mut union = [Bits::with(m), Bits::with(m), Bits::with(m)];
    let mut conflicts: HashMap<(usize, usize, &'static str), (u64, Option<(u64, u64)>)> = HashMap::new();
    for (j, l) in next.iter().enumerate().take(k) {
        let p = &prep_next[j];
        let mut deps: [Bits; CAUSES] = std::array::from_fn(|_| Bits::with(m));
        // The latest (list of N, texture) by texture cause.
        let mut by_cause: [Option<(usize, usize)>; 3] = [None; 3];
        let mut later = |c: Cause, i: usize, key: usize| {
            let b = &mut by_cause[c as usize];
            if b.is_none_or(|b| i > b.0) {
                *b = Some((i, key));
            }
        };
        if let Some(r) = &l.rec {
            for (&key, t) in &r.textures {
                let Some(uses) = by_tex.get(&key) else { continue };
                let carried_write = wrote.contains(&key);
                // Read of what frame N left (no write before it in N+1).
                if t.first == First::Read && !carried_write {
                    for &(i, u) in uses.iter().filter(|(_, u)| u.write) {
                        if t.layer_only || u.layer_only {
                            deps[Cause::LayerTexture as usize].set(i);
                        } else {
                            for c in [Cause::Texture, Cause::Renamed, Cause::Loose] {
                                deps[c as usize].set(i);
                                later(c, i, key);
                            }
                        }
                    }
                }
                // Write over what frame N used.
                if t.write && !carried_write {
                    let first = first_next.get(&key).copied().unwrap_or(t.first);
                    for &(i, u) in uses {
                        if t.layer_only || u.layer_only {
                            deps[Cause::LayerTexture as usize].set(i);
                            continue;
                        }
                        deps[Cause::Texture as usize].set(i);
                        later(Cause::Texture, i, key);
                        if first != First::Whole {
                            deps[Cause::Renamed as usize].set(i);
                            later(Cause::Renamed, i, key);
                        }
                        if first == First::Read {
                            deps[Cause::Loose as usize].set(i);
                            later(Cause::Loose, i, key);
                        }
                    }
                }
            }
            for (c, found) in by_cause.iter().enumerate() {
                let Some((i, key)) = *found else { continue };
                let (Some(t), Some(nr)) = (r.textures.get(&key), n[i].rec.as_ref()) else { continue };
                let Some(u) = nr.textures.get(&key) else { continue };
                out.tex.push(TexDep {
                    next_pos: l.pos,
                    cause: c,
                    id: if u.id == Ident::default() { t.id } else { u.id },
                    n_pos: n[i].pos,
                    n_kinds: u.kinds,
                    n_use: nr.name(if u.write { u.write_prog } else { u.prog }).to_string(),
                    n_lead: nr.leads(),
                    next_kinds: t.kinds,
                    next_use: r.name(t.prog).to_string(),
                    next_lead: r.leads(),
                });
            }
            for &a in &r.waits {
                if labels_next.contains(&a) {
                    out.stats.waits[1] += 1;
                } else if let Some(&i) = labels_n.get(&a) {
                    out.stats.waits[0] += 1;
                    deps[Cause::Wait as usize].set(i);
                } else {
                    out.stats.waits[2] += 1;
                }
            }
        }
        for (i, x) in prep_n.iter().enumerate() {
            for (kind, a, b) in [("read after write", &p.reads, &x.writes), ("write after read", &p.writes, &x.reads), ("write after write", &p.writes, &x.writes)] {
                let (bytes, first) = common(a, b);
                if bytes > 0 {
                    deps[Cause::Buffer as usize].set(i);
                    let e = conflicts.entry((i, j, kind)).or_insert((0, first));
                    e.0 += bytes;
                }
            }
            let unknown = (p.unknown & UNKNOWN_READS != 0 && x.any_write)
                || (p.unknown & UNKNOWN_WRITES != 0 && (x.any_read || x.any_write))
                || (x.unknown & UNKNOWN_READS != 0 && p.any_write)
                || (x.unknown & UNKNOWN_WRITES != 0 && (p.any_read || p.any_write));
            if unknown {
                deps[Cause::Unknown as usize].set(i);
            }
        }
        if l.work != 0 {
            deps[Cause::LayerWork as usize].all(m);
        }
        if let Some(r) = &l.rec {
            wrote.extend(r.textures.iter().filter(|(_, t)| t.write).map(|(&key, _)| key));
            labels_next.extend(r.labels.iter().copied());
        }
        let mut row = Row {
            us: l.us,
            queue: l.queue,
            work: l.work,
            scratch: l.scratch,
            recorded: l.rec.is_some(),
            ..Default::default()
        };
        if let Some(r) = &l.rec {
            row.lead = r.progs.first().map_or_else(String::new, |p| p.chars().take(56).collect());
            row.draws = r.counts[Work::Draw as usize];
            row.dispatches = r.counts[Work::Dispatch as usize];
        }
        for c in 0..CAUSES {
            row.latest[c] = deps[c].last().map(|i| n[i].pos);
        }
        for (ci, (_, causes)) in COMBOS.iter().enumerate() {
            let mut b = Bits::with(m);
            for &c in *causes {
                b.or(&deps[c as usize]);
            }
            row.combos[ci] = b.last().map(|i| n[i].pos);
            union[ci].or(&b);
        }
        let mut b = Bits::with(m);
        for (si, (_, causes)) in SET_CAUSES.iter().enumerate() {
            for &c in *causes {
                b.or(&deps[c as usize]);
            }
            row.sets[si] = b.last().map(|i| n[i].pos);
        }
        in_order = in_order.max(row.combos[2]);
        row.in_order = in_order;
        out.rows.push(row);
    }
    // Frame N's main stretch, and what of it is free.
    let stretch = match set {
        Some((a, b)) => {
            let us = n.iter().filter(|l| (a..=b).contains(&l.pos)).map(|l| l.us.unwrap_or(0)).sum();
            Some((a, b, us, true))
        }
        None => main_stretch(n).map(|(a, b, us)| (a, b, us, false)),
    };
    if let Some((a, b, _, _)) = stretch {
        for (ci, u) in union.iter().enumerate() {
            let inside = |i: usize| (a..=b).contains(&n[i].pos);
            let free = (0..m).filter(|&i| inside(i) && !u.has(i)).map(|i| n[i].us.unwrap_or(0)).sum();
            let latest = (0..m).filter(|&i| inside(i) && u.has(i)).max();
            let tail = (0..m).filter(|&i| inside(i) && latest.is_none_or(|l| i > l)).map(|i| n[i].us.unwrap_or(0)).sum();
            out.free[ci] = (free, tail);
        }
    }
    out.stretch = stretch;
    for ((i, j, kind), (bytes, first)) in conflicts {
        let (bit_n, bit_next) = match kind {
            "read after write" => (2, 1),
            "write after read" => (1, 2),
            _ => (2, 2),
        };
        let at = first.map_or(0, |f| f.0);
        out.conflicts.push(Conflict {
            kind,
            bytes,
            n_prog: prep_n[i].program(at, bit_n).to_string(),
            next_prog: prep_next[j].program(at, bit_next).to_string(),
            n_pos: n[i].pos,
            next_pos: next[j].pos,
            n_lead: leads(&n[i]),
            next_lead: leads(&next[j]),
        });
    }
    out.conflicts.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    out
}

/// The longest run (by card time) of consecutive lists of `n` that only
/// dispatch, copy and clear unordered views: (from, to, microseconds). A
/// list not recorded with no card time above [`QUIET_US`] does not end a
/// run (its time counts if the run goes on past it).
fn main_stretch(n: &[Listed]) -> Option<(u32, u32, u64)> {
    let compute_only = |l: &Listed| {
        l.rec.as_ref().is_some_and(|r| {
            r.counts[Work::Draw as usize] == 0
                && r.counts[Work::ClearTarget as usize] == 0
                && r.counts[Work::Dispatch as usize] + r.counts[Work::Copy as usize] + r.counts[Work::ClearUav as usize] > 0
        })
    };
    let mut best: Option<(u32, u32, u64)> = None;
    let mut run: Option<(u32, u32, u64)> = None;
    // (Card time of quiet unrecorded lists since the run's last list.)
    let mut between = 0;
    for l in n {
        if compute_only(l) {
            let us = l.us.unwrap_or(0);
            run = Some(match run {
                Some((a, _, sum)) => (a, l.pos, sum + between + us),
                None => (l.pos, l.pos, us),
            });
            between = 0;
            let r = run.unwrap_or_default();
            if best.is_none_or(|b| (r.2, r.1 - r.0) > (b.2, b.1 - b.0)) {
                best = Some(r);
            }
        } else if l.rec.is_none() && l.us.unwrap_or(0) <= QUIET_US {
            between += l.us.unwrap_or(0);
        } else {
            run = None;
            between = 0;
        }
    }
    best
}

/// Card time a list may have and still count as quiet (0.05 ms).
const QUIET_US: u64 = 50;

fn stats(n: &[Listed], s: &mut Stats) {
    let mut last = 0u8;
    // (First use, kinds of use, used by the layer alone somewhere.)
    let mut first_of: HashMap<usize, (First, u8, bool)> = HashMap::new();
    for l in n {
        if let Some(us) = l.us {
            s.card_us += us;
            s.timed += 1;
        }
        let Some(r) = &l.rec else {
            s.unrecorded += 1;
            continue;
        };
        for (c, v) in s.counts.iter_mut().zip(r.counts) {
            *c += u64::from(v);
        }
        s.stretches += u64::from(r.stretches);
        s.islands += u64::from(r.islands);
        if r.first_class != 0 {
            // (A list beginning in the class the one before ended in goes on its run.)
            let joined = u64::from(r.first_class == last);
            let (st, is) = (u64::from(r.stretches), u64::from(r.islands));
            if r.first_class == STRETCH {
                s.stretches_frame += st - joined.min(st);
                s.islands_frame += is;
            } else {
                s.islands_frame += is - joined.min(is);
                s.stretches_frame += st;
            }
            last = r.last_class;
        }
        for (&key, t) in &r.textures {
            first_of.entry(key).or_insert((t.first, 0, false)).1 |= t.kinds;
            if t.layer_only {
                first_of.entry(key).or_insert((t.first, 0, false)).2 = true;
            }
        }
        s.ranges += r.ranges.len() as u64;
        s.overflow += r.overflow;
        s.picked += u64::from(r.unknown & (PICK_READ | PICK_WRITE) != 0);
        s.by_address += u64::from(r.unknown & (ADDR_READ | ADDR_WRITE) != 0);
        s.labels += r.labels.len() as u64;
    }
    s.textures = first_of.len() as u64;
    for (f, kinds, layer) in first_of.values() {
        match f {
            First::Whole => s.local += 1,
            First::Write => s.written_first += 1,
            First::Read => s.carried += 1,
        }
        for (i, k) in [K_TARGET, K_DEPTH, K_UAV, K_READ, K_COPY_SRC, K_COPY_DST].into_iter().enumerate() {
            s.kinds[i] += u64::from(kinds & k != 0);
        }
        s.kinds[6] += u64::from(*layer);
    }
}

/// The CPU's lead at each submission of `subs` (number, finished then):
/// submissions in flight before it, the card time of those known (`card`:
/// microseconds by submission), and how many of them are not known.
fn lead(subs: &[(u64, u64)], card: &HashMap<u64, u64>) -> Vec<(u64, u64, u64)> {
    subs.iter()
        .map(|&(number, finished)| {
            let ahead = number.saturating_sub(finished + 1);
            let (mut us, mut unknown) = (0, 0);
            for s in finished + 1..number {
                match card.get(&s) {
                    Some(&c) => us += c,
                    None => unknown += 1,
                }
            }
            (ahead, us, unknown)
        })
        .collect()
}

// ---------------------------------------------------------------- the report

#[derive(Default)]
struct Agg {
    pairs: u64,
    since: Option<std::time::Instant>,
    first_frame: u64,
    results: Vec<PairResult>,
}

/// Which of `results` count: a pair whose frame N has fewer than 80 % of
/// the median list count is partial and left out.
fn whole_pairs(results: &[PairResult]) -> Vec<bool> {
    let mut v: Vec<i64> = results.iter().map(|r| r.n_lists as i64).collect();
    let (mid, _) = mid_max(&mut v);
    results.iter().map(|r| r.n_lists as i64 * 5 >= mid * 4).collect()
}

/// Of pair `r`, for N+1's lists before position `k` and the split
/// summary's cause set `set` (with the ones before it): the latest list of
/// frame N any of them depends on, the card microseconds of N's lists after
/// it (all of N's if none), and the card microseconds of those N+1 lists.
fn split(r: &PairResult, k: usize, set: usize) -> (Option<u32>, u64, u64) {
    let rows = &r.rows[..k.min(r.rows.len())];
    let p = rows.iter().filter_map(|row| row.sets[set]).max();
    let tail = r.lines.iter().filter(|l| p.is_none_or(|p| l.pos > p)).map(|l| l.us.unwrap_or(0)).sum();
    let next = rows.iter().map(|row| row.us.unwrap_or(0)).sum();
    (p, tail, next)
}

static AGG: Mutex<Option<Agg>> = Mutex::new(None);

/// Pairs between reports.
const PAIRS_A_REPORT: usize = 3;

fn add(n: u64, mut result: PairResult, lead: Vec<(u64, u64, u64)>, next: &[Listed]) {
    result.frame = n;
    result.leads = lead;
    for l in next.iter().take(first_k()) {
        result.early += 1;
        for b in 0..8 {
            result.work[b] += u64::from(l.work >> b & 1);
        }
        for b in 0..4 {
            result.scratch[b] += u64::from(l.scratch >> b & 1);
        }
    }
    let mut agg = AGG.lock().unwrap_or_else(|e| e.into_inner());
    let a = agg.get_or_insert_with(Agg::default);
    if a.results.is_empty() {
        a.first_frame = n;
        a.since = Some(std::time::Instant::now());
    }
    a.pairs += 1;
    a.results.push(result);
    if a.results.len() >= PAIRS_A_REPORT || a.since.is_some_and(|s| s.elapsed().as_secs() >= 20) {
        let taken = std::mem::take(a);
        drop(agg);
        report(&taken);
        let mut agg = AGG.lock().unwrap_or_else(|e| e.into_inner());
        agg.get_or_insert_with(Agg::default).pairs = taken.pairs;
    }
}

/// The median and the largest of `v` (none counts as -1).
fn mid_max(v: &mut [i64]) -> (i64, i64) {
    if v.is_empty() {
        return (-1, -1);
    }
    v.sort_unstable();
    (v[v.len() / 2], v[v.len() - 1])
}

fn pos_text((mid, max): (i64, i64)) -> String {
    match (mid, max) {
        (-1, -1) => "-".into(),
        (-1, b) => format!("-/{b}"),
        (a, b) => format!("{a}/{b}"),
    }
}

fn report(a: &Agg) {
    // (Partial pairs are left out of everything below.)
    let whole = whole_pairs(&a.results);
    let used: Vec<&PairResult> = a.results.iter().zip(&whole).filter(|(_, w)| **w).map(|(r, _)| r).collect();
    let left_out = a.results.len() - used.len();
    let pairs = used.len().max(1) as f64;
    let mut s = Stats::default();
    for r in &used {
        let t = &r.stats;
        s.card_us += t.card_us;
        s.timed += t.timed;
        for (x, y) in s.counts.iter_mut().zip(t.counts) {
            *x += y;
        }
        s.stretches += t.stretches;
        s.islands += t.islands;
        s.stretches_frame += t.stretches_frame;
        s.islands_frame += t.islands_frame;
        s.textures += t.textures;
        s.local += t.local;
        s.written_first += t.written_first;
        s.carried += t.carried;
        for (x, y) in s.kinds.iter_mut().zip(t.kinds) {
            *x += y;
        }
        s.ranges += t.ranges;
        s.overflow += t.overflow;
        s.picked += t.picked;
        s.by_address += t.by_address;
        s.unrecorded += t.unrecorded;
        s.labels += t.labels;
        for (x, y) in s.waits.iter_mut().zip(t.waits) {
            *x += y;
        }
    }
    let lists: usize = used.iter().map(|r| r.n_lists).sum();
    let per = |v: u64| v as f64 / pairs;
    tracing::info!(
        "overlap census: frame N per pair over {} pairs (frames {}..; {} pairs since the start): {:.1} lists, {:.2} card ms \
         ({:.1} lists timed), {:.0} draws {:.0} dispatches {:.0} copies {:.0} target clears {:.0} unordered clears; stretches \
         {:.1} islands {:.1} inside lists, {:.1} / {:.1} across list ends; textures {:.0}: {:.0} frame-local (a whole write first), \
         {:.0} written first, {:.0} carried (read first); title memory ranges by view {:.0} (over the cap {:.0}); lists with \
         views picked by index {:.1}, with title memory by address {:.1}; bottom-of-pipe values written {:.1}; lists not \
         recorded {:.1}; pairs left out as partial (frame N under 80 % of the median list count) {}",
        used.len(),
        a.first_frame,
        a.pairs,
        lists as f64 / pairs,
        per(s.card_us) / 1e3,
        per(u64::from(s.timed)),
        per(s.counts[0]),
        per(s.counts[1]),
        per(s.counts[2]),
        per(s.counts[3]),
        per(s.counts[4]),
        per(s.stretches),
        per(s.islands),
        per(s.stretches_frame),
        per(s.islands_frame),
        per(s.textures),
        per(s.local),
        per(s.written_first),
        per(s.carried),
        per(s.ranges),
        per(s.overflow),
        per(s.picked),
        per(s.by_address),
        per(s.labels),
        per(s.unrecorded),
        left_out,
    );
    tracing::info!(
        "overlap census: frame N's textures per pair by use (one texture may count in several): {:.0} render targets, {:.0} \
         depth, {:.0} unordered access, {:.0} shader reads, {:.0} copy sources, {:.0} copy destinations; {:.0} used by the \
         layer alone in a list. Title waits of N+1's first {} lists per pair: {:.1} on a value a frame N list writes, {:.1} on \
         one an earlier N+1 list writes, {:.1} on neither (the CPU's, or older)",
        per(s.kinds[0]),
        per(s.kinds[1]),
        per(s.kinds[2]),
        per(s.kinds[3]),
        per(s.kinds[4]),
        per(s.kinds[5]),
        per(s.kinds[6]),
        first_k(),
        per(s.waits[0]),
        per(s.waits[1]),
        per(s.waits[2]),
    );
    // (a) by position of N+1.
    let rows = used.iter().map(|r| r.rows.len()).max().unwrap_or(0);
    let n_lists = {
        let mut v: Vec<i64> = used.iter().map(|r| r.n_lists as i64).collect();
        mid_max(&mut v)
    };
    tracing::info!(
        "overlap census: the latest list of frame N (of {}/{} lists, median/largest) each of N+1's first lists depends on, \
         by cause, median/largest over {} pairs ('-': none); 'in order': the latest 'seen' of it and every list before it",
        n_lists.0,
        n_lists.1,
        used.len()
    );
    for p in 0..rows {
        let at: Vec<&Row> = used.iter().filter_map(|r| r.rows.get(p)).collect();
        let col = |f: &dyn Fn(&Row) -> Option<u32>| {
            let mut v: Vec<i64> = at.iter().map(|r| f(r).map_or(-1, i64::from)).collect();
            pos_text(mid_max(&mut v))
        };
        let us: Vec<u64> = at.iter().filter_map(|r| r.us).collect();
        let ms = if us.is_empty() { "untimed".to_string() } else { format!("{:.3} ms", us.iter().sum::<u64>() as f64 / us.len() as f64 / 1e3) };
        let last = at.last().copied().cloned().unwrap_or_default();
        let causes: Vec<String> = (0..CAUSES).map(|c| format!("{} {}", CAUSE_NAMES[c], col(&|r: &Row| r.latest[c]))).collect();
        let combos: Vec<String> = (0..3).map(|c| format!("{} {}", COMBOS[c].0, col(&|r: &Row| r.combos[c]))).collect();
        tracing::info!(
            "overlap census: N+1 list {p} ({}, {ms}, {}d/{}c, work {:#x} scratch {:#x}{}, lead {}): {}; {}; seen in order {}",
            match last.queue {
                2 => "title compute queue",
                3 => "title copy queue",
                _ => "title direct queue",
            },
            last.draws,
            last.dispatches,
            last.work,
            last.scratch,
            if last.recorded { "" } else { ", NOT RECORDED" },
            if last.lead.is_empty() { "-" } else { last.lead.as_str() },
            causes.join(", "),
            combos.join(", "),
            col(&|r: &Row| r.in_order),
        );
    }
    // (c) frame N's main stretch.
    for r in &used {
        if let Some((from, to, us, set)) = r.stretch {
            tracing::info!(
                "overlap census: frame N's main compute stretch, lists {from}-{to} ({:.3} ms, {}), free of N+1's first {} lists \
                 (ms; free tail after the latest dependency inside it): all {:.3} ({:.3}), renamed {:.3} ({:.3}), seen {:.3} ({:.3})",
                us as f64 / 1e3,
                if set { "set by DARNER_OVERLAP_CENSUS_C" } else { "the longest run of compute-only lists by card time" },
                first_k(),
                r.free[0].0 as f64 / 1e3,
                r.free[0].1 as f64 / 1e3,
                r.free[1].0 as f64 / 1e3,
                r.free[1].1 as f64 / 1e3,
                r.free[2].0 as f64 / 1e3,
                r.free[2].1 as f64 / 1e3,
            );
        }
    }
    // (b) the largest buffer conflicts, by programs.
    let mut by: HashMap<(&str, &str, &str), (u64, u64, (u32, u32), (u32, u32))> = HashMap::new();
    for r in &used {
        for c in &r.conflicts {
            let e = by.entry((c.kind, c.n_prog.as_str(), c.next_prog.as_str())).or_insert((0, 0, (u32::MAX, 0), (u32::MAX, 0)));
            e.0 += c.bytes;
            e.1 += 1;
            e.2 = (e.2.0.min(c.n_pos), e.2.1.max(c.n_pos));
            e.3 = (e.3.0.min(c.next_pos), e.3.1.max(c.next_pos));
        }
    }
    let mut top: Vec<_> = by.into_iter().collect();
    top.sort_by(|x, y| y.1.0.cmp(&x.1.0).then(y.1.1.cmp(&x.1.1)));
    let count = top.len();
    for (i, ((kind, np, xp), (bytes, pairs_found, npos, xpos))) in top.into_iter().take(10).enumerate() {
        tracing::info!(
            "overlap census: buffer conflict {} of {count}: {kind}, {:.2} MB a pair in {:.1} list pairs: frame N {np} (lists \
             {}-{}) / N+1 {xp} (lists {}-{})",
            i + 1,
            bytes as f64 / pairs / (1 << 20) as f64,
            pairs_found as f64 / pairs,
            npos.0,
            npos.1,
            xpos.0,
            xpos.1,
        );
    }
    // (d) the CPU's lead.
    let leads: Vec<(u64, u64, u64)> = used.iter().flat_map(|r| r.leads.iter().copied()).collect();
    let mut ahead: Vec<i64> = leads.iter().map(|l| l.0 as i64).collect();
    let mut queued: Vec<i64> = leads.iter().map(|l| l.1 as i64).collect();
    let unknown: u64 = leads.iter().map(|l| l.2).sum();
    let (ah, qu) = (mid_max(&mut ahead), mid_max(&mut queued));
    tracing::info!(
        "overlap census: CPU lead at the title's submissions of frames N and N+1: {}/{} submissions not landed ahead of it \
         (median/largest), {:.2}/{:.2} card ms in the title's timed lists of them (a lower bound; {:.1} of them a submission \
         outside the sampled frames or untimed)",
        ah.0,
        ah.1,
        qu.0 as f64 / 1e3,
        qu.1 as f64 / 1e3,
        unknown as f64 / leads.len().max(1) as f64,
    );
    let (mut work, mut scratch, mut early) = ([0u64; 8], [0u64; 4], 0u64);
    for r in &used {
        early += r.early;
        for (x, y) in work.iter_mut().zip(r.work) {
            *x += y;
        }
        for (x, y) in scratch.iter_mut().zip(r.scratch) {
            *x += y;
        }
    }
    let early = early.max(1) as f64;
    tracing::info!(
        "overlap census: N+1's first {} lists, share in a submission with the layer's work (rule I3): steps on the card {:.2}, \
         copies in the card's memory {:.2}, fills beside {:.2}, blocks on the card {:.2}, uploads {:.2}; using the layer's \
         scratch: indirect budget {:.2}, clamped arguments {:.2}, clamp batches {:.2}, depth twins {:.2}",
        first_k(),
        work[0] as f64 / early,
        work[1] as f64 / early,
        work[2] as f64 / early,
        work[3] as f64 / early,
        work[4] as f64 / early,
        scratch[0] as f64 / early,
        scratch[1] as f64 / early,
        scratch[2] as f64 / early,
        scratch[3] as f64 / early,
    );
    report_more(&used);
}

/// The title's queue of a list, as text.
fn queue_text(queue: u8) -> &'static str {
    match queue {
        2 => "title compute queue",
        3 => "title copy queue",
        _ => "title direct queue",
    }
}

/// The median of `v` (0 if empty).
fn median(v: &mut [u64]) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[v.len() / 2]
}

/// Lines printed of a kind at most (more are counted).
const LINES_MOST: usize = 40;

/// The report's lines past the first ones: textures named, frame N's
/// timeline, the split summary, buffer conflicts by position, the lists
/// not known; over the pairs `used`.
fn report_more(used: &[&PairResult]) {
    let pairs = used.len();
    // Textures: by (texture, N+1's lead, cause).
    let mut by: HashMap<(Ident, &str, usize), Vec<(u64, &TexDep)>> = HashMap::new();
    for r in used {
        for t in &r.tex {
            by.entry((t.id, t.next_lead.as_str(), t.cause)).or_default().push((r.frame, t));
        }
    }
    let mut lines: Vec<(usize, u32, Vec<(u64, &TexDep)>)> = by
        .into_values()
        .map(|v| {
            let mut pos: Vec<u64> = v.iter().map(|t| u64::from(t.1.n_pos)).collect();
            let mid = median(&mut pos) as u32;
            (v[0].1.cause, mid, v)
        })
        .collect();
    // (Loose first, then renamed, then texture; latest first.)
    lines.sort_by(|x, y| {
        let order = |c: usize| match c {
            c if c == Cause::Loose as usize => 0,
            c if c == Cause::Renamed as usize => 1,
            _ => 2,
        };
        order(x.0).cmp(&order(y.0)).then(y.1.cmp(&x.1))
    });
    let count = lines.len();
    for (i, (cause, mid, v)) in lines.iter().take(LINES_MOST).enumerate() {
        let mut frames: Vec<u64> = v.iter().map(|t| t.0).collect();
        frames.sort_unstable();
        frames.dedup();
        let last = v[v.len() - 1].1;
        let (nmin, nmax) = v.iter().fold((u32::MAX, 0), |a, t| (a.0.min(t.1.n_pos), a.1.max(t.1.n_pos)));
        let (xmin, xmax) = v.iter().fold((u32::MAX, 0), |a, t| (a.0.min(t.1.next_pos), a.1.max(t.1.next_pos)));
        tracing::info!(
            "overlap census: texture {} {} of {count}: {}; in {} of {pairs} pairs ({} list pairs); frame N list {mid} \
             (median; {nmin}-{nmax}) use {} by {} lead {} / N+1 lists {xmin}-{xmax} use {} by {} lead {}",
            CAUSE_NAMES[*cause],
            i + 1,
            last.id.text(),
            frames.len(),
            v.len(),
            kinds_text(last.n_kinds),
            last.n_use,
            last.n_lead,
            kinds_text(last.next_kinds),
            last.next_use,
            last.next_lead,
        );
    }
    if count > LINES_MOST {
        tracing::info!("overlap census: texture lines not shown {}", count - LINES_MOST);
    }
    // Frame N's timeline, of the pair with the most lists recorded.
    if let Some(r) = used.iter().max_by_key(|r| r.lines.iter().filter(|l| l.recorded).count()) {
        let (mut cum, mut shown) = (0u64, 0usize);
        for l in &r.lines {
            let us = l.us.unwrap_or(0);
            cum += us;
            if us < QUIET_US && l.draws + l.dispatches == 0 {
                continue;
            }
            shown += 1;
            let mut flags: Vec<String> = Vec::new();
            if l.unknown & ADDR_READ != 0 {
                flags.push("address read".into());
            }
            if l.unknown & ADDR_WRITE != 0 {
                flags.push("address write".into());
            }
            if l.unknown & (PICK_READ | PICK_WRITE) != 0 {
                flags.push("picked views".into());
            }
            if !l.recorded {
                flags.push("not recorded".into());
            }
            if l.work != 0 {
                flags.push(format!("work {:#x}", l.work));
            }
            tracing::info!(
                "overlap census: timeline N list {} ({}): {}, from the start {:.3} ms, {}d/{}c, lead {}, flags {}",
                l.pos,
                queue_text(l.queue),
                l.us.map_or_else(|| "untimed".to_string(), |us| format!("{:.3} ms", us as f64 / 1e3)),
                cum as f64 / 1e3,
                l.draws,
                l.dispatches,
                l.leads,
                if flags.is_empty() { "-".to_string() } else { flags.join(",") },
            );
        }
        tracing::info!(
            "overlap census: timeline total {:.3} card ms in {} lists (frame {}; {} recorded; {} lines shown, the rest under \
             {:.2} ms with no draw or dispatch)",
            cum as f64 / 1e3,
            r.lines.len(),
            r.frame,
            r.lines.iter().filter(|l| l.recorded).count(),
            shown,
            QUIET_US as f64 / 1e3,
        );
    }
    // The split summary.
    let mut total: Vec<u64> = used.iter().map(|r| r.lines.iter().map(|l| l.us.unwrap_or(0)).sum()).collect();
    tracing::info!(
        "overlap census: split: for N+1's lists before K, per cause set (each with those before it), P = the latest list of \
         frame N any of them depends on (median/largest over {pairs} pairs; '-': none) and the free tail = card ms of N's \
         lists after P (median); frame N {:.3} card ms (median); sets: {}",
        median(&mut total) as f64 / 1e3,
        SET_CAUSES.iter().map(|s| s.0).collect::<Vec<_>>().join(", "),
    );
    let k_most = used.iter().map(|r| r.rows.len()).max().unwrap_or(0);
    for k in SPLIT_K.into_iter().filter(|&k| k <= k_most) {
        let mut next: Vec<u64> = used.iter().map(|r| split(r, k, 0).2).collect();
        let parts: Vec<String> = (0..SETS)
            .map(|s| {
                let got: Vec<(Option<u32>, u64, u64)> = used.iter().map(|r| split(r, k, s)).collect();
                let mut p: Vec<i64> = got.iter().map(|g| g.0.map_or(-1, i64::from)).collect();
                let mut tail: Vec<u64> = got.iter().map(|g| g.1).collect();
                format!("{} P {} tail {:.3} ms", SET_CAUSES[s].0, pos_text(mid_max(&mut p)), median(&mut tail) as f64 / 1e3)
            })
            .collect();
        tracing::info!(
            "overlap census: split K {k} (N+1 lists before it {:.3} card ms, median): {}",
            median(&mut next) as f64 / 1e3,
            parts.join("; ")
        );
    }
    // Buffer conflicts by frame N's position, latest first.
    let mut by: HashMap<(&str, u32, u32, &str, &str), (u64, u64, &Conflict)> = HashMap::new();
    for r in used {
        for c in &r.conflicts {
            let e = by.entry((c.kind, c.n_pos, c.next_pos, c.n_prog.as_str(), c.next_prog.as_str())).or_insert((0, 0, c));
            e.0 += c.bytes;
            e.1 += 1;
        }
    }
    let mut top: Vec<_> = by.into_values().collect();
    top.sort_by(|x, y| y.2.n_pos.cmp(&x.2.n_pos).then(y.0.cmp(&x.0)));
    let count = top.len();
    for (i, (bytes, found, c)) in top.into_iter().take(10).enumerate() {
        tracing::info!(
            "overlap census: by position {} of {count}: frame N list {} {} (lead {}) / N+1 list {} {} (lead {}): {}, {:.2} MB a \
             pair, in {found} of {pairs} pairs",
            i + 1,
            c.n_pos,
            c.n_prog,
            c.n_lead,
            c.next_pos,
            c.next_prog,
            c.next_lead,
            c.kind,
            bytes as f64 / pairs.max(1) as f64 / (1 << 20) as f64,
        );
    }
    // Frame N's lists with title memory by address or views picked by index.
    let mut by: HashMap<(u32, &str, u8), (u64, u64, u64, u64)> = HashMap::new();
    for r in used {
        for l in r.lines.iter().filter(|l| l.unknown != 0) {
            let e = by.entry((l.pos, l.leads.as_str(), l.unknown)).or_default();
            e.0 += 1;
            e.1 += l.us.unwrap_or(0);
            e.2 += u64::from(l.draws);
            e.3 += u64::from(l.dispatches);
        }
    }
    let mut named: Vec<_> = by.into_iter().collect();
    named.sort_by(|x, y| x.0.0.cmp(&y.0.0).then(x.0.1.cmp(y.0.1)));
    let count = named.len();
    for ((pos, leads, unknown), (found, us, draws, dispatches)) in named.into_iter().take(LINES_MOST) {
        let rw = |r: u8, w: u8| match (unknown & r != 0, unknown & w != 0) {
            (true, true) => "read+write",
            (true, false) => "read",
            (false, true) => "write",
            _ => "-",
        };
        tracing::info!(
            "overlap census: by-address N list {pos} {leads} (memory by address {}; views picked {}): {:.3} ms, {:.0}d/{:.0}c, in \
             {found} of {pairs} pairs",
            rw(ADDR_READ, ADDR_WRITE),
            rw(PICK_READ, PICK_WRITE),
            us as f64 / found as f64 / 1e3,
            draws as f64 / found as f64,
            dispatches as f64 / found as f64,
        );
    }
    if count > LINES_MOST {
        tracing::info!("overlap census: by-address lines not shown {}", count - LINES_MOST);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: usize = 0xa0; // a target cleared whole each frame
    const H: usize = 0xb0; // history: read first, written later
    const D: usize = 0xc0; // drawn into, not cleared

    fn listed(pos: u32, us: u64, rec: Rec) -> Listed {
        let mut l = Listed::new(Some(Box::new(rec)), u32::MAX, Vec::new(), Vec::new(), 0);
        l.pos = pos;
        l.us = Some(us);
        l
    }

    fn rec() -> Rec {
        Rec::new(1)
    }

    #[test]
    fn first_uses_and_kinds() {
        let mut r = rec();
        r.texture(A, RENDER_TARGET, true, false);
        r.texture(A, SHADER_READS, false, false);
        r.texture(H, 0x40, false, false);
        r.texture(H, UNORDERED, false, false);
        r.texture(D, UNORDERED, false, false);
        r.whole(D);
        assert_eq!(r.textures[&A].first, First::Whole);
        assert!(r.textures[&A].read && r.textures[&A].write);
        assert_eq!(r.textures[&H].first, First::Read);
        assert_eq!(r.textures[&D].first, First::Whole);
        // A whole write after other uses is no first whole write.
        let mut r = rec();
        r.texture(D, UNORDERED, false, false);
        r.texture(D, UNORDERED, false, false);
        r.whole(D);
        assert_eq!(r.textures[&D].first, First::Write);
        r.work(Work::Dispatch, Some("c1"));
        r.work(Work::Copy, None);
        r.work(Work::Draw, Some("g1"));
        r.work(Work::ClearUav, None);
        assert_eq!((r.stretches, r.islands, r.first_class, r.last_class), (2, 1, STRETCH, STRETCH));
    }

    #[test]
    fn dependencies_by_cause() {
        // Frame N: 0 clears A and draws; 1 reads A and writes buffer X;
        // 2-3 the compute stretch: 2 writes H and buffer Y, 3 writes label L
        // and reads Y; 4 draws into D.
        let mut n0 = rec();
        n0.work(Work::ClearTarget, None);
        n0.texture(A, RENDER_TARGET, true, false);
        n0.work(Work::Draw, Some("g0"));
        let mut n1 = rec();
        n1.work(Work::Draw, Some("g1"));
        n1.texture(A, SHADER_READS, false, false);
        n1.buffer(0x1000, 0x1000, true);
        let mut n2 = rec();
        n2.work(Work::Dispatch, Some("lighting"));
        n2.texture(H, UNORDERED, false, false);
        n2.buffer(0x5000, 0x1000, true);
        let mut n3 = rec();
        n3.work(Work::Dispatch, Some("gi"));
        n3.buffer(0x5000, 0x1000, false);
        n3.label(0x77);
        let mut n4 = rec();
        n4.work(Work::Draw, Some("post"));
        n4.texture(D, RENDER_TARGET, false, false);
        let n = vec![listed(0, 100, n0), listed(1, 100, n1), listed(2, 3000, n2), listed(3, 2000, n3), listed(4, 100, n4)];
        // Frame N+1: 0 clears A (frame-local); 1 reads H (history); 2 reads
        // buffer Y; 3 waits for label L; 4 picks views by index; 5 draws
        // into D (written, not whole) .
        let mut x0 = rec();
        x0.work(Work::ClearTarget, None);
        x0.texture(A, RENDER_TARGET, true, false);
        let mut x1 = rec();
        x1.work(Work::Dispatch, Some("a1"));
        x1.texture(H, SHADER_READS, false, false);
        let mut x2 = rec();
        x2.work(Work::Dispatch, Some("a2"));
        x2.buffer(0x5800, 0x100, false);
        let mut x3 = rec();
        x3.wait(0x77);
        let mut x4 = rec();
        x4.work(Work::Draw, Some("b"));
        x4.unknown(PICK_READ);
        let mut x5 = rec();
        x5.work(Work::Draw, Some("b2"));
        x5.texture(D, RENDER_TARGET, false, false);
        let mut x6 = rec();
        x6.work(Work::Draw, Some("b3"));
        let next = vec![
            listed(0, 10, x0),
            listed(1, 10, x1),
            listed(2, 10, x2),
            listed(3, 10, x3),
            listed(4, 10, x4),
            listed(5, 10, x5),
            {
                let mut l = listed(6, 10, x6);
                l.work = crate_kept_steps();
                l
            },
        ];
        let r = analyze(&n, &next, 40, None);
        let latest = |j: usize, c: Cause| r.rows[j].latest[c as usize];
        // 0: A written over what N used (lists 0, 1): gone when renamed.
        assert_eq!(latest(0, Cause::Texture), Some(1));
        assert_eq!(latest(0, Cause::Renamed), None);
        assert_eq!(latest(0, Cause::Loose), None);
        // 1: H read after N's write (list 2): stays when renamed.
        assert_eq!(latest(1, Cause::Texture), Some(2));
        assert_eq!(latest(1, Cause::Renamed), Some(2));
        // 2: buffer Y read after list 2 wrote it.
        assert_eq!(latest(2, Cause::Buffer), Some(2));
        assert_eq!(latest(2, Cause::Texture), None);
        // 3: the wait on list 3's label.
        assert_eq!(latest(3, Cause::Wait), Some(3));
        assert_eq!(r.stats.waits, [1, 0, 0]);
        // 4: picked views read anything written: the last writer (list 4).
        assert_eq!(latest(4, Cause::Unknown), Some(4));
        assert_eq!(r.rows[4].combos[2], None);
        // 5: D written first, not whole: renamed keeps it, loose does not.
        assert_eq!(latest(5, Cause::Renamed), Some(4));
        assert_eq!(latest(5, Cause::Loose), None);
        // 6: the layer's work orders it behind all of N.
        assert_eq!(latest(6, Cause::LayerWork), Some(4));
        assert_eq!(r.rows[6].combos[2], None);
        // In order: the most of 'seen' so far.
        assert_eq!(r.rows[6].in_order, Some(4));
        assert_eq!(r.rows[2].in_order, Some(2));
        // The main stretch is lists 2-3; seen: list 2 is depended on (H,
        // Y), list 3 by the wait: none free.
        assert_eq!(r.stretch, Some((2, 3, 5000, false)));
        assert_eq!(r.free[2], (0, 0));
        // The largest buffer conflict names both programs.
        assert_eq!(r.conflicts.len(), 1);
        assert_eq!(
            (r.conflicts[0].kind, r.conflicts[0].bytes, r.conflicts[0].n_prog.as_str(), r.conflicts[0].next_prog.as_str()),
            ("read after write", 0x100, "lighting", "a2")
        );
        // Only the first k lists are looked at.
        assert_eq!(analyze(&n, &next, 3, None).rows.len(), 3);
    }

    #[test]
    fn free_stretch_and_carried_writes() {
        // N: 0 draws; 1-2 compute stretch writing buffers nobody of N+1 reads.
        let mut n0 = rec();
        n0.work(Work::Draw, Some("g"));
        n0.texture(H, RENDER_TARGET, false, false);
        let mut n1 = rec();
        n1.work(Work::Dispatch, Some("c1"));
        n1.buffer(0x9000, 0x100, true);
        let mut n2 = rec();
        n2.work(Work::Dispatch, Some("c2"));
        n2.buffer(0xa000, 0x100, true);
        let n = vec![listed(0, 50, n0), listed(1, 400, n1), listed(2, 600, n2)];
        // N+1: 0 writes H first (a whole clear), 1 reads H: carried by list 0.
        let mut x0 = rec();
        x0.texture(H, RENDER_TARGET, true, false);
        let mut x1 = rec();
        x1.texture(H, SHADER_READS, false, false);
        let next = vec![listed(0, 5, x0), listed(1, 5, x1)];
        let r = analyze(&n, &next, 40, None);
        assert_eq!(r.rows[0].latest[Cause::Texture as usize], Some(0));
        assert_eq!(r.rows[0].latest[Cause::Renamed as usize], None);
        assert_eq!(r.rows[1].latest[Cause::Texture as usize], None);
        assert_eq!(r.stretch, Some((1, 2, 1000, false)));
        assert_eq!(r.free[0], (1000, 1000));
        let set = analyze(&n, &next, 40, Some((0, 2)));
        assert_eq!(set.stretch, Some((0, 2, 1050, true)));
        assert_eq!(set.free[0], (1000, 1000));
        assert_eq!(set.free[1], (1050, 1050));
    }

    #[test]
    fn bits_spans_and_roles() {
        let mut b = Bits::with(130);
        assert_eq!(b.last(), None);
        b.set(3);
        b.set(129);
        assert_eq!(b.last(), Some(129));
        assert!(b.has(3) && !b.has(4));
        assert_eq!(joined(vec![(5, 9), (1, 3), (2, 6)]), vec![(1, 9)]);
        assert_eq!(common(&[(0, 10), (20, 30)], &[(5, 25)]), (10, Some((5, 10))));
        assert_eq!(role(128, 64), Some(Role::N));
        assert_eq!(role(129, 64), Some(Role::Next));
        assert_eq!(role(127, 64), Some(Role::Before));
        assert_eq!(role(130, 64), None);
        assert!(window(126, 64) && window(131, 64) && !window(132, 64) && !window(125, 64));
        let card: HashMap<u64, u64> = [(5, 1000), (6, 2000)].into_iter().collect();
        assert_eq!(lead(&[(8, 4)], &card), vec![(3, 3000, 1)]);
    }

    fn crate_kept_steps() -> u8 {
        1
    }

    fn unrecorded(pos: u32, us: u64) -> Listed {
        let mut l = Listed::new(None, u32::MAX, Vec::new(), Vec::new(), 0);
        l.pos = pos;
        l.us = Some(us);
        l
    }

    #[test]
    fn split_by_cause_sets() {
        // Frame N: 0 draws; 1 writes label L; 2 writes H; 3 draws into D;
        // 4 writes buffer Y; 5 writes title memory by address; 6 compute.
        let mut n0 = rec();
        n0.work(Work::Draw, Some("g0"));
        let mut n1 = rec();
        n1.work(Work::Dispatch, Some("c1"));
        n1.label(0x77);
        let mut n2 = rec();
        n2.work(Work::Dispatch, Some("lighting"));
        n2.texture(H, UNORDERED, false, false);
        let mut n3 = rec();
        n3.work(Work::Draw, Some("post"));
        n3.texture(D, RENDER_TARGET, false, false);
        let mut n4 = rec();
        n4.work(Work::Dispatch, Some("c4"));
        n4.buffer(0x5000, 0x1000, true);
        let mut n5 = rec();
        n5.work(Work::Dispatch, Some("rt"));
        n5.unknown(ADDR_WRITE);
        let mut n6 = rec();
        n6.work(Work::Dispatch, Some("c6"));
        let n: Vec<Listed> = [n0, n1, n2, n3, n4, n5, n6]
            .into_iter()
            .enumerate()
            .map(|(i, r)| listed(i as u32, 100 * (i as u64 + 1), r))
            .collect();
        // Frame N+1: 0 reads H (history: loose) and waits for L; 1 draws into
        // D (written first, not whole: renamed); 2 reads Y; 3 has the
        // layer's work.
        let mut x0 = rec();
        x0.work(Work::Dispatch, Some("a0"));
        x0.texture(H, SHADER_READS, false, false);
        x0.wait(0x77);
        let mut x1 = rec();
        x1.work(Work::Draw, Some("a1"));
        x1.texture(D, RENDER_TARGET, false, false);
        let mut x2 = rec();
        x2.work(Work::Dispatch, Some("a2"));
        x2.buffer(0x5800, 0x100, false);
        let x3 = rec();
        let mut next: Vec<Listed> = [x0, x1, x2, x3].into_iter().enumerate().map(|(i, r)| listed(i as u32, 10 + i as u64, r)).collect();
        next[3].work = crate_kept_steps();
        let r = analyze(&n, &next, 40, None);
        let tail_after = |p: u64| (p + 1..7).map(|i| 100 * (i + 1)).sum::<u64>();
        // All four lists: (a) 2, (b) 3, (c) 4, (d) 5 (the by-address
        // writer against any use), (e) 6 (the layer's work: all of N).
        let want = [2, 3, 4, 5, 6];
        for (s, &p) in want.iter().enumerate() {
            assert_eq!(split(&r, 4, s), (Some(p), tail_after(u64::from(p)), 10 + 11 + 12 + 13), "set {s}");
        }
        // Only list 0: the loose and renamed sets stop at H's writer; the
        // unknown one at the by-address writer; no layer work yet.
        let want = [2, 2, 2, 5, 5];
        for (s, &p) in want.iter().enumerate() {
            assert_eq!(split(&r, 1, s), (Some(p), tail_after(u64::from(p)), 10), "set {s}");
        }
        // The textures named: H for list 0 by every texture cause, written
        // by N's lighting; D for list 1, renamed and texture only.
        let named: Vec<(u32, usize, u32, &str)> = {
            let mut v: Vec<_> = r.tex.iter().map(|t| (t.next_pos, t.cause, t.n_pos, t.n_use.as_str())).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(
            named,
            vec![(0, 0, 2, "lighting"), (0, 1, 2, "lighting"), (0, 2, 2, "lighting"), (1, 0, 3, "post"), (1, 1, 3, "post")]
        );
        assert_eq!(r.tex[0].n_kinds & K_UAV, K_UAV);
        // The lines: frame N's lists, the by-address one flagged.
        assert_eq!(r.lines.len(), 7);
        assert_eq!(r.lines[5].unknown, ADDR_WRITE);
        assert_eq!(r.lines[2].leads, "lighting");
        // No dependency at all: all of N is a free tail.
        let empty = analyze(&n, &[], 40, None);
        assert_eq!(split(&empty, 8, 4), (None, 2800, 0));
    }

    #[test]
    fn partial_pairs_left_out() {
        let with = |n_lists| PairResult { n_lists, ..Default::default() };
        assert_eq!(whole_pairs(&[with(211), with(213), with(143)]), vec![true, true, false]);
        // 80 % of the median is still whole.
        assert_eq!(whole_pairs(&[with(200), with(200), with(160), with(159)]), vec![true, true, true, false]);
        assert!(whole_pairs(&[]).is_empty());
    }

    #[test]
    fn main_stretch_across_unrecorded_lists() {
        let compute = |pos, us| {
            let mut r = rec();
            r.work(Work::Dispatch, Some("c"));
            listed(pos, us, r)
        };
        let mut draw = rec();
        draw.work(Work::Draw, Some("g"));
        // A quiet unrecorded list inside the run does not end it; a busy one
        // (0.1 ms) does.
        let n = vec![listed(0, 50, draw), compute(1, 400), unrecorded(2, 10), compute(3, 600), unrecorded(4, 100), compute(5, 50)];
        assert_eq!(main_stretch(&n), Some((1, 3, 1010)));
        // Quiet lists after the run's end do not lengthen it.
        let n = vec![compute(0, 400), unrecorded(1, 10), unrecorded(2, 20)];
        assert_eq!(main_stretch(&n), Some((0, 0, 400)));
    }
}
