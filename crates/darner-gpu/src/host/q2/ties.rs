//! `DARNER_Q2_TIES=1|check` (off by default; with `DARNER_ASYNC_QUEUE=1`):
//! the queues wait for each other where the data asks, not by order.
//!
//! With `=1` the order rules I1 (the next part of a submission waits for the
//! one before on the other queue), S4 (a direct part waits for the stretches
//! of its submission before it, the end joins them) and R1 (the next direct
//! call waits for a submission that ended on the compute queue) are not
//! applied. In their stead a part (a run of host lists sent to one queue)
//! waits on the card for the latest earlier part on the other queue that
//! touches something it touches, where at least one of the two writes it or
//! changes its state ([`tie`]). Everything else of the planner stays (I2,
//! I3, I4, I8, the values the CPU and the landing thread wait for).
//!
//! What a part touches ([`Touch`]), from what its lists know at submission:
//!
//! - host textures, from the list's states (the textures it names, the state
//!   it starts and ends in) and every state it used them in ([`Uses`], noted
//!   at each transition): written where one of those states writes (render
//!   target, unordered access, depth write, copy or resolve destination,
//!   stream out), a state change where the list or its prelude changes the
//!   texture's state (the prelude's transitions, twin copies, uploads and
//!   carries noted in `prepare_prelude`), a read in its one state otherwise;
//! - title memory by range: the list's refreshes (read), the ranges its
//!   shaders are declared to write and those left on the card (written), the
//!   title's buffer copies done on the card (both);
//! - conservative entries where the list cannot say: a list of the layer's
//!   own or one without facts (everything); buffer reads (a shader reads
//!   memory through views it picks from the heap, indirect arguments, what
//!   another list wrote on the card: none of it is a refresh), so every
//!   title list counts as reading all buffer memory; stores through views a
//!   shader picks from the heap (known only with `DARNER_PICKED_WRITES`:
//!   without it every list with stretch dispatches counts as writing all
//!   buffer memory); card steps in a prelude; aliased transient textures
//!   (they share pages with others).
//!
//! `=check` plans as before and counts what the rule would have needed.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use super::{Engine, Op, WHY_NAMES, WHYS, Why};

/// What `DARNER_Q2_TIES` asks.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Ties {
    #[default]
    Off,
    /// `1`: the tie rule in place of the order rules.
    On,
    /// `check`: the order rules, with what the tie rule would need counted.
    Check,
}

pub(crate) fn mode() -> Ties {
    static MODE: OnceLock<Ties> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = match std::env::var("DARNER_Q2_TIES").as_deref().map(str::trim) {
            Ok("1") => Ties::On,
            Ok("check") => Ties::Check,
            _ => Ties::Off,
        };
        if asked == Ties::Off {
            return asked;
        }
        if !super::overlap() {
            tracing::warn!("DARNER_Q2_TIES is left off: it needs DARNER_ASYNC_QUEUE=1");
            return Ties::Off;
        }
        tracing::info!(
            mode = ?asked,
            "DARNER_Q2_TIES: a part waits for the other queue only where both touch a texture or buffer range and one writes \
             it or changes its state (=check: counted beside the order rules); a line every {LINE_FRAMES} frames"
        );
        if !crate::picked::on() {
            tracing::warn!(
                "DARNER_Q2_TIES: stores through views shaders pick from the heap are not known without DARNER_PICKED_WRITES: \
                 every list with stretch dispatches counts as writing all buffer memory"
            );
        }
        asked
    })
}

/// Whether what lists touch is noted for the rule (`=1` or `=check`).
pub(crate) fn wanted() -> bool {
    mode() != Ties::Off
}

/// Host states that write the texture.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;

/// What a list does with a host texture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Use {
    /// Read in this one state, no change of it.
    Read(u32),
    /// Its state changed (by the list or its prelude), no writing state.
    State,
    /// Used in a state that writes it.
    Written,
}

impl Use {
    fn join(self, other: Use) -> Use {
        match (self, other) {
            (Use::Written, _) | (_, Use::Written) => Use::Written,
            (Use::State, _) | (_, Use::State) => Use::State,
            (Use::Read(a), Use::Read(b)) if a == b => Use::Read(a),
            _ => Use::State,
        }
    }

    fn changes(self) -> bool {
        !matches!(self, Use::Read(_))
    }
}

/// What a recording did with its textures beyond its states' first and last
/// (`super::PartMarks`): every state it used each in, whether it changed one,
/// and what the prelude of its latest submission changed.
#[derive(Default, Debug)]
pub(crate) struct Uses {
    textures: HashMap<usize, (u32, bool)>,
    prelude: Vec<usize>,
    prelude_card: bool,
}

impl Uses {
    pub(crate) fn clear(&mut self) {
        self.textures.clear();
        self.prelude.clear();
        self.prelude_card = false;
    }

    /// Host texture `key` used in `state`; `changed`: the list moved it there.
    pub(crate) fn used(&mut self, key: usize, state: u32, changed: bool) {
        let e = self.textures.entry(key).or_insert((0, false));
        e.0 |= state;
        e.1 |= changed;
    }

    /// The prelude of this submission changes the states of `keys`
    /// (`card`: it does steps on the card).
    pub(crate) fn prelude(&mut self, keys: Vec<usize>, card: bool) {
        self.prelude = keys;
        self.prelude_card = card;
    }
}

/// A host texture a part touches.
#[derive(Clone)]
pub(crate) struct TexUse {
    key: usize,
    how: Use,
    /// For the line's names (none in tests).
    tex: Option<Arc<crate::resource::HostTexture>>,
}

impl std::fmt::Debug for TexUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#x} {:?}", self.key, self.how)
    }
}

/// What a part touches ([`tie`]).
#[derive(Clone, Default, Debug)]
pub(crate) struct Touch {
    /// Sorted by key, one each.
    textures: Vec<TexUse>,
    /// Title memory written and read: joined spans.
    writes: Vec<(usize, usize)>,
    reads: Vec<(usize, usize)>,
    /// It may read any buffer memory (conservative).
    any_read: bool,
    /// It may write any buffer memory (conservative), and why.
    any_write: Option<&'static str>,
    /// It uses an aliased transient texture, and changes one.
    aliased_use: bool,
    aliased_change: bool,
    /// Nothing is known of it: everything, written; and why.
    all: Option<&'static str>,
    /// Dispatches of stretches in it (for `=check`).
    dispatches: u32,
    /// Hashed keys of what it touches and changes (a quick no).
    touch_mask: u64,
    change_mask: u64,
}

fn bit(key: usize) -> u64 {
    1 << ((key >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15_usize) >> 58)
}

impl Touch {
    /// Everything, written: nothing is known of it.
    pub(crate) fn all(why: &'static str) -> Touch {
        Touch { all: Some(why), ..Default::default() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.all.is_none() && self.textures.is_empty() && !self.buffers() && !self.aliased_use
    }

    fn buffers(&self) -> bool {
        self.any_read || self.any_write.is_some() || !self.writes.is_empty() || !self.reads.is_empty()
    }

    fn writes_buffers(&self) -> bool {
        self.any_write.is_some() || !self.writes.is_empty()
    }

    /// Sorts and joins what was added, and makes the masks.
    fn finish(mut self) -> Touch {
        self.textures.sort_unstable_by_key(|t| t.key);
        self.textures.dedup_by(|next, kept| {
            if next.key != kept.key {
                return false;
            }
            kept.how = kept.how.join(next.how);
            if kept.tex.is_none() {
                kept.tex = next.tex.take();
            }
            true
        });
        let (writes, reads) = (std::mem::take(&mut self.writes), std::mem::take(&mut self.reads));
        super::super::join_ranges(&mut self.writes, writes);
        super::super::join_ranges(&mut self.reads, reads);
        self.touch_mask = 0;
        self.change_mask = 0;
        for t in &self.textures {
            self.touch_mask |= bit(t.key);
            if t.how.changes() {
                self.change_mask |= bit(t.key);
            }
        }
        self
    }

    /// The parts joined.
    fn joined<'a>(parts: impl IntoIterator<Item = &'a Touch>) -> Touch {
        let mut out = Touch::default();
        for p in parts {
            out.textures.extend(p.textures.iter().cloned());
            out.writes.extend_from_slice(&p.writes);
            out.reads.extend_from_slice(&p.reads);
            out.any_read |= p.any_read;
            out.any_write = out.any_write.or(p.any_write);
            out.aliased_use |= p.aliased_use;
            out.aliased_change |= p.aliased_change;
            out.all = out.all.or(p.all);
            out.dispatches += p.dispatches;
        }
        out.finish()
    }

    #[cfg(test)]
    pub(crate) fn of_textures(textures: &[(usize, Use)]) -> Touch {
        Touch {
            textures: textures.iter().map(|&(key, how)| TexUse { key, how, tex: None }).collect(),
            ..Default::default()
        }
        .finish()
    }
}

/// What a host list touches: its own work, and its prelude's.
#[derive(Debug, Default)]
pub(crate) struct ListTouch {
    body: Touch,
    prelude: Touch,
}

impl ListTouch {
    /// Of `list`, at its submission (its prelude prepared).
    pub(crate) fn of(list: &super::super::HostList) -> ListTouch {
        let mut body = Touch::default();
        let mut prelude = Touch::default();
        // (The states first, then the uses: `prepare_prelude`'s order.)
        let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
        let uses = list.stretch.uses();
        {
            for (&key, (first, last, copy)) in states.iter() {
                let (seen, changed) = uses.textures.get(&key).copied().unwrap_or((*first | *last, false));
                let mut how = if (seen | *first | *last) & WRITE_STATES != 0 {
                    Use::Written
                } else if changed || first != last {
                    Use::State
                } else {
                    Use::Read(*first)
                };
                if uses.prelude.contains(&key) {
                    how = how.join(Use::State);
                    prelude.textures.push(TexUse { key, how: Use::State, tex: Some(copy.clone()) });
                }
                if copy.aliased_rt.is_some() {
                    body.aliased_use = true;
                    body.aliased_change |= how.changes();
                }
                body.textures.push(TexUse { key, how, tex: Some(copy.clone()) });
            }
        }
        // (Textures its prelude copies that the list does not use: moved to
        // the copy states and back.)
        for &key in &uses.prelude {
            if !prelude.textures.iter().any(|t| t.key == key) {
                prelude.textures.push(TexUse { key, how: Use::State, tex: None });
                body.textures.push(TexUse { key, how: Use::State, tex: None });
            }
        }
        if uses.prelude_card {
            prelude.any_write = Some("card steps in a prelude");
            body.any_write = body.any_write.or(prelude.any_write);
        }
        drop(uses);
        drop(states);
        {
            let deferred = list.deferred();
            for step in &deferred.copies {
                match step {
                    super::super::Step::Refresh(_, at, len) => body.reads.push((*at, *at + *len)),
                    super::super::Step::GpuWrite(_, at, len) | super::super::Step::GpuOwned(_, at, len) => {
                        body.writes.push((*at, *at + *len));
                    }
                    super::super::Step::Placed(p) => {
                        body.writes.push((p.dst, p.dst + p.len));
                        body.reads.push((p.src, p.src + p.len));
                    }
                    _ => {}
                }
            }
        }
        let dispatches = list.stretch.dispatch_count();
        body.dispatches = dispatches;
        // Buffer reads are not known by range (views picked from the heap,
        // indirect arguments, what other lists wrote on the card).
        body.any_read = list.is_title();
        if crate::picked::stores_in(list) {
            body.any_write = body.any_write.or(Some("stores through views picked from the heap"));
        } else if !crate::picked::on() && dispatches > 0 {
            body.any_write = body.any_write.or(Some("dispatches, picked stores not known (DARNER_PICKED_WRITES off)"));
        }
        if !list.is_title() {
            body.all = Some("a list of the layer's own");
        }
        ListTouch { body: body.finish(), prelude: prelude.finish() }
    }
}

/// By call of a submission, what it touches: its lists' (`runs` by `raw`),
/// a prelude's those of the run it leads, any other list everything.
pub(crate) fn calls(calls: &[(std::ops::Range<usize>, Engine)], raws: &[usize], runs: &[super::RunMarks]) -> Vec<Arc<Touch>> {
    let run_of = |raw: usize| runs.iter().find(|r| r.raw == raw && raw != 0);
    let layer = Touch::all("a list of the layer's own");
    let unknown = Touch::all("a list without its facts");
    calls
        .iter()
        .map(|(range, _)| {
            let mut parts: Vec<&Touch> = Vec::with_capacity(range.len());
            for i in range.clone() {
                let raw = raws.get(i).copied().unwrap_or(0);
                match (run_of(raw), raws.get(i + 1).and_then(|&n| run_of(n))) {
                    (Some(r), _) => parts.push(r.ties.as_ref().map_or(&unknown, |t| &t.body)),
                    (None, Some(next)) => parts.push(next.ties.as_ref().map_or(&unknown, |t| &t.prelude)),
                    _ => parts.push(&layer),
                }
            }
            Arc::new(Touch::joined(parts))
        })
        .collect()
}

/// Why a tie is one.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Class {
    /// A texture one of them writes.
    Written = 0,
    /// A texture whose state one of them changes.
    State,
    /// A buffer range one writes and the other reads or writes.
    Range,
    /// A conservative entry.
    Conservative,
}
const CLASSES: usize = 4;
const CLASS_NAMES: [&str; CLASSES] = ["texture written", "texture state", "buffer range", "conservative"];

/// What a tie is on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Cause {
    Texture(usize),
    Range(usize, usize),
    Conservative(&'static str),
}

/// The first span in both joined span lists.
fn meets(a: &[(usize, usize)], b: &[(usize, usize)]) -> Option<(usize, usize)> {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let from = a[i].0.max(b[j].0);
        let to = a[i].1.min(b[j].1);
        if to > from {
            return Some((from, to));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    None
}

/// Whether two parts on different queues may not run at once: both touch
/// a texture and one writes it or changes its state (or they read it in
/// different states), both touch a buffer range and one writes it, or a
/// conservative entry says they may.
pub(crate) fn tie(a: &Touch, b: &Touch) -> Option<(Class, Cause)> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    if let Some(why) = a.all.or(b.all) {
        return Some((Class::Conservative, Cause::Conservative(why)));
    }
    if a.touch_mask & b.touch_mask != 0 {
        let mut state = None;
        let (mut i, mut j) = (0, 0);
        while i < a.textures.len() && j < b.textures.len() {
            let (x, y) = (&a.textures[i], &b.textures[j]);
            match x.key.cmp(&y.key) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    match x.how.join(y.how) {
                        Use::Written => return Some((Class::Written, Cause::Texture(x.key))),
                        Use::State => state = state.or(Some(x.key)),
                        Use::Read(_) => {}
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        if let Some(key) = state {
            return Some((Class::State, Cause::Texture(key)));
        }
    }
    if let Some((from, to)) = meets(&a.writes, &b.writes).or_else(|| meets(&a.writes, &b.reads)).or_else(|| meets(&b.writes, &a.reads)) {
        return Some((Class::Range, Cause::Range(from, to)));
    }
    if (a.aliased_change && b.aliased_use) || (b.aliased_change && a.aliased_use) {
        return Some((Class::Conservative, Cause::Conservative("aliased transient textures share pages")));
    }
    for (w, r) in [(a, b), (b, a)] {
        if let Some(why) = w.any_write
            && r.buffers()
        {
            return Some((Class::Conservative, Cause::Conservative(why)));
        }
        if w.writes_buffers() && r.any_read {
            return Some((Class::Conservative, Cause::Conservative("buffer reads not known by range")));
        }
    }
    None
}

/// A part sent: its submission, the value behind it (a mark on the direct
/// queue, the compute fence's on the compute queue; with `=check` a count of
/// its own), the host value and the queue's parts by then, what it touches.
struct Rec {
    number: u64,
    value: u64,
    host: u64,
    at: u64,
    touch: Arc<Touch>,
}

/// What [`Book::need`] found: the part waited for and why.
pub(crate) struct Need {
    pub(crate) value: u64,
    pub(crate) host: u64,
    pub(crate) at: u64,
    pub(crate) class: Class,
    pub(crate) cause: Cause,
    touch: Arc<Touch>,
}

/// The parts of each queue in the air that the other queue does not wait
/// behind yet (`super::Planner`).
#[derive(Default)]
pub(crate) struct Book {
    parts: [VecDeque<Rec>; 2],
    /// `=check`: the value each queue waits behind (by the queue that
    /// waits), the values given to each queue's parts, and the compute
    /// parts since the last direct part.
    sim: [u64; 2],
    seq: [u64; 2],
    pending: Vec<(u32, Arc<Touch>)>,
}

impl std::fmt::Debug for Book {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Book {{ direct {}, compute {} }}", self.parts[0].len(), self.parts[1].len())
    }
}

fn other(engine: Engine) -> Engine {
    match engine {
        Engine::Direct => Engine::Compute,
        Engine::Compute => Engine::Direct,
    }
}

impl Book {
    /// The latest part on `on` past `waited` that ties with `touch`.
    pub(crate) fn need(&self, on: Engine, waited: u64, touch: &Touch) -> Option<Need> {
        if touch.is_empty() {
            return None;
        }
        for r in self.parts[on as usize].iter().rev() {
            if r.value <= waited {
                break;
            }
            if let Some((class, cause)) = tie(&r.touch, touch) {
                return Some(Need { value: r.value, host: r.host, at: r.at, class, cause, touch: r.touch.clone() });
            }
        }
        None
    }

    /// A part of submission `number` sent to `engine`, behind `value`.
    pub(crate) fn push(&mut self, engine: Engine, number: u64, value: u64, host: u64, at: u64, touch: Arc<Touch>) {
        if !touch.is_empty() {
            self.parts[engine as usize].push_back(Rec { number, value, host, at, touch });
        }
    }

    /// Lets go of parts landed (submissions up to `finished`) and of those
    /// the other queue waits behind: `covered` by the queue of the parts
    /// (the direct queue's by the compute queue's wait, and the other way).
    pub(crate) fn prune(&mut self, finished: u64, covered: [u64; 2]) {
        for (parts, covered) in self.parts.iter_mut().zip(covered) {
            while parts.front().is_some_and(|r| r.value <= covered || r.number <= finished) {
                parts.pop_front();
            }
        }
    }

    /// `=check`: part of submission `number` on `engine`: what the rule
    /// would wait for, counted, and the part kept.
    pub(crate) fn check_part(&mut self, engine: Engine, number: u64, finished: u64, touch: Arc<Touch>) {
        let away = other(engine);
        self.prune(finished, [self.sim[Engine::Compute as usize], self.sim[Engine::Direct as usize]]);
        match self.need(away, self.sim[engine as usize], &touch) {
            Some(n) => {
                self.sim[engine as usize] = n.value;
                STATS[T_NEEDED].fetch_add(1, Relaxed);
                counted(&n, &touch);
            }
            None => {
                STATS[T_NO_TIE].fetch_add(1, Relaxed);
            }
        }
        if engine == Engine::Direct {
            for (dispatches, c) in self.pending.drain(..) {
                if tie(&c, &touch).is_none() {
                    STATS[T_FREE_DISPATCHES].fetch_add(u64::from(dispatches), Relaxed);
                    STATS[T_FREE_COMPUTE].fetch_add(1, Relaxed);
                }
            }
        } else {
            self.pending.push((touch.dispatches, touch.clone()));
        }
        STATS[T_PARTS + engine as usize].fetch_add(1, Relaxed);
        self.seq[engine as usize] += 1;
        let seq = self.seq[engine as usize];
        self.push(engine, number, seq, 0, 0, touch);
    }
}

/// Frames between two lines.
const LINE_FRAMES: u64 = 2000;

/// Since the last line: frames; parts by queue; parts sent with no wait
/// before them (`=1`); tie waits by [`Class`]; `=check`: waits by order
/// made, waits the rule needs, parts with no tie, compute parts with no tie
/// to the next direct part and their stretch dispatches; waits made by
/// [`Why`] (`=1`).
static STATS: [AtomicU64; T_WHY + WHYS] = [const { AtomicU64::new(0) }; T_WHY + WHYS];
const T_FRAMES: usize = 0;
const T_PARTS: usize = 1;
const T_FREE: usize = 3;
const T_CLASS: usize = 4;
const T_ORDER: usize = T_CLASS + CLASSES;
const T_NEEDED: usize = T_ORDER + 1;
const T_NO_TIE: usize = T_ORDER + 2;
const T_FREE_COMPUTE: usize = T_ORDER + 3;
const T_FREE_DISPATCHES: usize = T_ORDER + 4;
const T_WHY: usize = T_ORDER + 5;

/// What the ties were on since the last line: count, and its name.
static CAUSES: Mutex<Option<HashMap<Cause, (u64, String)>>> = Mutex::new(None);

/// A tie counted (a wait made with `=1`, needed with `=check`).
pub(crate) fn counted(n: &Need, touch: &Touch) {
    STATS[T_CLASS + n.class as usize].fetch_add(1, Relaxed);
    let mut causes = CAUSES.lock().unwrap_or_else(|e| e.into_inner());
    let causes = causes.get_or_insert_with(HashMap::new);
    if let Some(e) = causes.get_mut(&n.cause) {
        e.0 += 1;
        return;
    }
    if causes.len() >= 4096 {
        return;
    }
    let name = match n.cause {
        Cause::Texture(key) => {
            let tex = [touch, &*n.touch].into_iter().flat_map(|t| t.textures.iter()).find(|t| t.key == key).and_then(|t| t.tex.clone());
            match tex {
                Some(tex) => named(&tex),
                None => format!("texture {key:#x}"),
            }
        }
        Cause::Range(from, to) => format!("buffer {from:#x}..{to:#x} ({} KiB)", (to - from).div_ceil(1024)),
        Cause::Conservative(why) => format!("conservative: {why}"),
    };
    causes.insert(n.cause, (1, name));
}

fn named(tex: &crate::resource::HostTexture) -> String {
    // SAFETY: a live texture.
    let d = unsafe { tex.texture.GetDesc() };
    format!(
        "texture {}x{}x{} format {} {:.1} MB{}",
        d.Width,
        d.Height,
        d.DepthOrArraySize,
        d.Format.0,
        tex.bytes() as f64 / 1e6,
        if tex.aliased_rt.is_some() { " aliased" } else { "" }
    )
}

/// `=1`: what a planned submission's ops did: parts sent with no wait
/// before them, waits by [`Why`].
pub(crate) fn planned(ops: &[Op]) {
    let mut waited = false;
    for op in ops {
        match op {
            Op::Run(_, engine) => {
                STATS[T_PARTS + *engine as usize].fetch_add(1, Relaxed);
                if !waited {
                    STATS[T_FREE].fetch_add(1, Relaxed);
                }
                waited = false;
            }
            _ => {
                if let Some(why) = why_of(op) {
                    waited = true;
                    STATS[T_WHY + why as usize].fetch_add(1, Relaxed);
                }
            }
        }
    }
}

/// `=check`: the waits by order (I1, S4, R1) in a planned submission.
pub(crate) fn order_waits(ops: &[Op]) {
    let n = ops.iter().filter(|op| matches!(why_of(op), Some(Why::Part | Why::Stretch))).count();
    STATS[T_ORDER].fetch_add(n as u64, Relaxed);
}

fn why_of(op: &Op) -> Option<Why> {
    match *op {
        Op::DirectWaits(_, w)
        | Op::ComputeWaitsHost(_, w)
        | Op::ComputeWaitsMark(_, w)
        | Op::SideWaitsHost(_, w)
        | Op::SideWaitsCompute(_, w)
        | Op::SideWaitsMark(_, w)
        | Op::ComputeWaitsSide(_, w) => Some(w),
        _ => None,
    }
}

/// A frame was presented: a line every [`LINE_FRAMES`] frames.
pub(crate) fn presented() {
    let mode = mode();
    if mode == Ties::Off {
        return;
    }
    let frames = STATS[T_FRAMES].fetch_add(1, Relaxed) + 1;
    if frames < LINE_FRAMES {
        return;
    }
    STATS[T_FRAMES].store(0, Relaxed);
    let f = frames as f64;
    let per = |i: usize| STATS[i].swap(0, Relaxed) as f64 / f;
    let (direct, compute) = (per(T_PARTS), per(T_PARTS + 1));
    let classes: Vec<String> = (0..CLASSES).map(|c| format!("{} {:.1}", CLASS_NAMES[c], per(T_CLASS + c))).collect();
    let mut top: Vec<(u64, String)> =
        CAUSES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_values().collect();
    top.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let top: Vec<String> = top.iter().take(6).map(|(n, name)| format!("{name} {:.1}", *n as f64 / f)).collect();
    let top = if top.is_empty() { "none".to_owned() } else { top.join("; ") };
    match mode {
        Ties::On => {
            let free = per(T_FREE);
            let whys: Vec<String> = (0..WHYS)
                .filter_map(|w| {
                    let n = per(T_WHY + w);
                    (n > 0.0).then(|| format!("{} {n:.1}", WHY_NAMES[w]))
                })
                .collect();
            tracing::info!(
                "DARNER_Q2_TIES=1, a frame over {frames}: parts {direct:.1} on the direct queue, {compute:.1} on the compute queue, \
                 {free:.1} sent with no wait before them; waits by reason: {} (the ties: {}); ties most on: {top}",
                if whys.is_empty() { "none".to_owned() } else { whys.join(", ") },
                classes.join(", ")
            );
        }
        _ => {
            let (order, needed, none, free_c, free_d) =
                (per(T_ORDER), per(T_NEEDED), per(T_NO_TIE), per(T_FREE_COMPUTE), per(T_FREE_DISPATCHES));
            tracing::info!(
                "DARNER_Q2_TIES=check, a frame over {frames}: parts {direct:.1} direct, {compute:.1} compute; waits by order made \
                 {order:.1}, waits the ties need {needed:.1} ({}), parts with no tie {none:.1}; compute parts with no tie to the \
                 direct part that follows {free_c:.1}, {free_d:.1} stretch dispatches in them (~25 us each); ties most on: {top}",
                classes.join(", ")
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: Engine = Engine::Direct;
    const C: Engine = Engine::Compute;

    fn book_with(parts: &[(Engine, u64, Touch)]) -> Book {
        let mut b = Book::default();
        for (engine, value, t) in parts {
            b.push(*engine, 1, *value, 0, 0, Arc::new(t.clone()));
        }
        b
    }

    #[test]
    fn no_tie_no_wait() {
        let b = book_with(&[(D, 1, Touch::of_textures(&[(1, Use::Written)]))]);
        assert!(b.need(D, 0, &Touch::of_textures(&[(2, Use::Written)])).is_none());
        assert!(b.need(D, 0, &Touch::default()).is_none(), "touches nothing");
    }

    #[test]
    fn write_then_read_waits_for_the_latest() {
        let b = book_with(&[
            (D, 1, Touch::of_textures(&[(5, Use::Written)])),
            (D, 2, Touch::of_textures(&[(5, Use::Written)])),
            (D, 3, Touch::of_textures(&[(6, Use::Read(0x40))])),
        ]);
        let n = b.need(D, 0, &Touch::of_textures(&[(5, Use::Read(0x40))])).expect("a tie");
        assert_eq!((n.value, n.class, n.cause), (2, Class::Written, Cause::Texture(5)));
        assert!(b.need(D, 2, &Touch::of_textures(&[(5, Use::Read(0x40))])).is_none(), "waited behind it already");
    }

    #[test]
    fn two_reads_no_tie() {
        let a = Touch::of_textures(&[(5, Use::Read(0x40))]);
        assert!(tie(&a, &a.clone()).is_none());
    }

    #[test]
    fn a_state_change_is_a_tie() {
        let a = Touch::of_textures(&[(5, Use::State)]);
        let b = Touch::of_textures(&[(5, Use::Read(0x40))]);
        assert_eq!(tie(&a, &b), Some((Class::State, Cause::Texture(5))));
        let c = Touch::of_textures(&[(5, Use::Read(0x80))]);
        assert_eq!(tie(&b, &c), Some((Class::State, Cause::Texture(5))), "read in two states: a transition between");
    }

    #[test]
    fn conservative_entries_tie() {
        let a = Touch::all("a list of the layer's own");
        let b = Touch::of_textures(&[(9, Use::Read(0x40))]);
        assert_eq!(tie(&a, &b).map(|t| t.0), Some(Class::Conservative));
        let w = Touch { any_write: Some("picked"), ..Default::default() }.finish();
        let r = Touch { any_read: true, ..Default::default() }.finish();
        assert_eq!(tie(&w, &r).map(|t| t.0), Some(Class::Conservative));
        let ranged = Touch { writes: vec![(0x100, 0x200)], ..Default::default() }.finish();
        assert_eq!(tie(&ranged, &r).map(|t| t.0), Some(Class::Conservative), "buffer reads not known by range");
    }

    #[test]
    fn buffer_ranges() {
        let w = Touch { writes: vec![(0x100, 0x200)], ..Default::default() }.finish();
        let r = Touch { reads: vec![(0x180, 0x190)], ..Default::default() }.finish();
        let away = Touch { reads: vec![(0x300, 0x400)], ..Default::default() }.finish();
        assert_eq!(tie(&w, &r), Some((Class::Range, Cause::Range(0x180, 0x190))));
        assert!(tie(&w, &away).is_none());
        assert!(tie(&r, &away).is_none(), "two reads");
    }

    fn plan(p: &mut super::super::Planner, calls: &[(std::ops::Range<usize>, Engine)], number: u64, touches: &[Touch]) -> Vec<Op> {
        let ties: Vec<Arc<Touch>> = touches.iter().cloned().map(Arc::new).collect();
        let s = super::super::Shape {
            number,
            title: Some(0),
            layer: false,
            kinds: 0,
            sync: false,
            textures: &[],
            uploads: &[],
            side: &[],
            stretch: &[],
            ties: &ties,
        };
        p.plan(calls, number, &s, 0, &super::super::Passed::default()).ops
    }

    fn tie_waits(ops: &[Op]) -> Vec<Op> {
        ops.iter().filter(|op| why_of(op).is_some()).cloned().collect()
    }

    /// A submission direct, compute, direct: nothing shared, no wait; the
    /// compute part writes what the last direct part reads: that one waits
    /// for it, for nothing else.
    #[test]
    fn the_planner_waits_for_ties_only() {
        let mut p = super::super::Planner { ties: Ties::On, ..Default::default() };
        let calls = [(0..1, D), (1..2, C), (2..3, D)];
        let a = Touch::of_textures(&[(1, Use::Written)]);
        let b = Touch::of_textures(&[(2, Use::Written)]);
        let c = Touch::of_textures(&[(3, Use::Read(0x40))]);
        assert!(tie_waits(&plan(&mut p, &calls, 1, &[a.clone(), b.clone(), c])).is_empty());
        let reads = Touch::of_textures(&[(2, Use::Read(0x40))]);
        let ops = plan(&mut p, &calls, 2, &[a, b, reads]);
        assert_eq!(tie_waits(&ops), vec![Op::DirectWaits(2, Why::Tie)], "{ops:?}");
        // The next submission's compute part reads what direct part 1 wrote.
        let ops = plan(&mut p, &[(0..1, C)], 3, &[Touch::of_textures(&[(1, Use::Read(0x40))])]);
        assert!(matches!(tie_waits(&ops)[..], [Op::ComputeWaitsMark(_, Why::Tie)]), "{ops:?}");
    }

    #[test]
    fn landed_and_covered_parts_go() {
        let mut b = Book::default();
        b.push(D, 1, 1, 0, 0, Arc::new(Touch::of_textures(&[(5, Use::Written)])));
        b.push(D, 2, 2, 0, 0, Arc::new(Touch::of_textures(&[(5, Use::Written)])));
        b.prune(1, [0, 0]);
        assert_eq!(b.parts[0].len(), 1);
        b.prune(0, [2, 0]);
        assert!(b.parts[0].is_empty());
    }
}
