//! Wider batches of clamps (`DARNER_INDIRECT_BATCH_WIDE=1`; `=count` counts
//! only): a batch (`super::batch`, `crate::draw::batches`) ends only where a
//! record it covers can have changed.
//!
//! The pass of a batch is recorded at its first execution and reads every
//! record later executions join with. A record may join only if no call
//! since the pass can have written it: what each dispatch, storing draw and
//! copy writes is taken from what it binds writable (its table entries and
//! root views by title range, `crate::draw::State::barstat_access`; a copy's
//! destination) and noted in the batch ([`Open`]); a record in a noted range
//! opens a new batch, recorded after that writer. A writer whose writes are
//! not known (a program that picks views from the whole heap or stores by
//! address, a view not understood) leaves every record open to change: a
//! draw of such a program ends the batch at once; a dispatch ends it at the
//! next wait that covers what the batch reads (a global or aliasing barrier,
//! one on the arguments' buffer, a pipeline sync, a barrier group, a draw
//! after it), as a dispatch's writes are there for later commands only after
//! a wait. Barriers do not end it otherwise: they write nothing.
//!
//! With the switch, a line every 2,000 frames: clamp passes a frame,
//! executions a pass, and what ended the batches, by kind, apart for lists
//! of 100 draws or more (the frame's geometry) and the rest.
//!
//! `DARNER_INDIRECT_BATCH_ENDS=<names>` (a test setting, to try them in the
//! game kind by kind; unset: all): the kinds that end a batch ([`End`], by
//! the names of [`SWITCH_NAMES`]); one left out never ends one, even where
//! it can write a record (the pictures may break), and is counted as such.
//! A list's end and a full table always end one.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::batch::WriteLog;

/// 0 off, 1 counts only, 2 counts and widens.
fn mode() -> u8 {
    crate::valued!("DARNER_INDIRECT_BATCH_WIDE", u8, |v| match v.map(str::trim) {
        Some("1") => 2,
        Some("count") => 1,
        _ => 0,
    })
}

/// Whether batches are counted ([`line`]).
pub(crate) fn counting() -> bool {
    mode() > 0 || ends_mask() != ALL
}

/// Every kind that can be switched off.
const ALL: u16 = (1 << ENDS) - 1 & !(1 << End::ListEnd as u16) & !(1 << End::TableFull as u16);

/// The names of `DARNER_INDIRECT_BATCH_ENDS` by kind (a kind no batch ends
/// at today has a name too: `clear`, `target`).
const SWITCH_NAMES: [(&str, Option<End>); 10] = [
    ("barrier", Some(End::WaitAfterWrite)),
    ("drawafter", Some(End::DrawAfterWrite)),
    ("dispatch", Some(End::Dispatch)),
    ("draw", Some(End::StoringDraw)),
    ("copy", Some(End::Copy)),
    ("record", Some(End::RecordWritten)),
    ("heap", Some(End::UnknownThenWait)),
    ("other", Some(End::Other)),
    ("clear", None),
    ("target", None),
];

/// `DARNER_INDIRECT_BATCH_ENDS`'s list: the kinds that end a batch (bit by
/// [`End`]), and the names not known. `listend` and `table` are taken and
/// always end one.
fn parse_ends(list: &str) -> (u16, Vec<String>) {
    let mut mask = 0;
    let mut unknown = Vec::new();
    for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match SWITCH_NAMES.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
            Some((_, Some(end))) => mask |= 1 << *end as u16,
            Some((_, None)) => {}
            None if name.eq_ignore_ascii_case("listend") || name.eq_ignore_ascii_case("table") => {}
            None => unknown.push(name.to_owned()),
        }
    }
    (mask, unknown)
}

/// The kinds that end a batch (`DARNER_INDIRECT_BATCH_ENDS=<names>`, a test
/// setting: the pictures may break; unset: all, as before). One WARN names
/// the kinds left out.
fn ends_mask() -> u16 {
    static MASK: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let Ok(list) = std::env::var("DARNER_INDIRECT_BATCH_ENDS") else {
            return ALL;
        };
        let (mask, unknown) = parse_ends(&list);
        let out: Vec<&str> = SWITCH_NAMES
            .iter()
            .filter(|(_, e)| e.is_some_and(|e| mask & (1 << e as u16) == 0))
            .map(|(n, _)| *n)
            .collect();
        tracing::warn!(
            left_out = out.join(","),
            not_known = unknown.join(","),
            "DARNER_INDIRECT_BATCH_ENDS: these kinds no longer end a batch of clamps (records may be clamped before what writes them: a test setting)"
        );
        mask
    })
}

/// Whether `why` ends a batch ([`ends_mask`]; a list's end and a full table always do).
pub(crate) fn ends(why: End) -> bool {
    matches!(why, End::ListEnd | End::TableFull) || ends_mask() & (1 << why as u16) != 0
}

/// Whether a batch opened now is widened (with `DARNER_INDIRECT_BATCH=2|3`).
pub(crate) fn widens() -> bool {
    mode() == 2 && crate::draw::batches() >= 2
}

/// What ended a batch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum End {
    /// A title wait (barrier, pipeline sync, barrier group) after a dispatch
    /// since the pass (not widened).
    WaitAfterWrite,
    /// An indirect draw after a dispatch since the pass: it waits for it
    /// (not widened).
    DrawAfterWrite,
    /// A dispatch with batches off (`DARNER_INDIRECT_BATCH=1`).
    Dispatch,
    /// A draw whose shaders store to buffers (widened: whose writes are not
    /// known).
    StoringDraw,
    /// A title copy recorded on the card (not widened).
    Copy,
    /// A record in a range written since the pass (the list's declared
    /// writes, or widened: what was bound writable).
    RecordWritten,
    /// Widened: a wait that covers what the batch reads after a dispatch
    /// whose writes are not known.
    UnknownThenWait,
    /// Another host list, or this one after its reset.
    ListEnd,
    /// The table is full, or the pass cannot read the record's copy.
    TableFull,
    /// The title list's state cleared.
    Other,
}

const ENDS: usize = End::Other as usize + 1;
const END_NAMES: [&str; ENDS] = [
    "wait after a dispatch",
    "draw after a dispatch",
    "dispatch",
    "storing draw",
    "copy",
    "record written",
    "unknown writer then a wait",
    "list end",
    "table full",
    "other",
];

/// What a wait covers of title memory.
#[derive(Clone, Copy)]
pub(crate) enum Cover<'a> {
    /// Everything (a global or aliasing barrier, a pipeline sync, a barrier
    /// group, a draw after dispatches).
    All,
    /// These title ranges (start, end): the buffers of a barrier's
    /// transitions and unordered-access barriers (textures name none).
    Ranges(&'a [(u64, u64)]),
}

/// What a writer bound writable.
pub(crate) enum Writes<'a> {
    /// These title ranges (start, end).
    Known(&'a [(u64, u64)]),
    /// Anything.
    Unknown,
}

/// A widened batch's account of what may have changed since its pass.
#[derive(Default)]
pub(crate) struct Open {
    /// Title ranges written since the pass.
    written: WriteLog,
    /// A dispatch since the pass whose writes are not known.
    unknown: bool,
    /// The title ranges of the records the batch clamps (start, end).
    reads: Vec<(u64, u64)>,
}

impl Open {
    /// A dispatch, draw or copy since the pass writes `w`.
    pub(crate) fn wrote(&mut self, w: Writes) {
        match w {
            Writes::Known(ranges) => {
                for &(a, b) in ranges {
                    self.written.note(a, b.saturating_sub(a));
                }
            }
            Writes::Unknown => self.unknown = true,
        }
    }

    /// Whether a record of `len` bytes at `address` may join: nothing
    /// since the pass can have written it.
    pub(crate) fn may_join(&self, address: u64, len: u64) -> bool {
        !self.written.touches(address, len)
    }

    /// The record at `address` joined.
    pub(crate) fn joined(&mut self, address: u64, len: u64) {
        let end = address.saturating_add(len);
        if !self.reads.iter().any(|&(a, b)| a <= address && end <= b) {
            self.reads.push((address, end));
        }
    }

    /// Whether a wait that covers `cover` ends the batch: after a writer
    /// whose writes are not known, if it covers a record the batch reads.
    pub(crate) fn ends_at_wait(&self, cover: Cover) -> bool {
        self.unknown
            && match cover {
                Cover::All => true,
                Cover::Ranges(ranges) => {
                    ranges.iter().any(|&(a, b)| self.reads.iter().any(|&(c, d)| a < d && c < b))
                }
            }
    }
}

/// Counts of the host list a title list records into now.
#[derive(Default)]
pub(crate) struct Tally {
    /// The host list (its address, its number since its reset).
    list: (usize, u64),
    draws: u64,
    passes: u64,
    executions: u64,
    ends: [u64; ENDS],
    /// Ends switched off ([`ends`]).
    off: [u64; ENDS],
}

/// Lists of fewer than 100 draws, then the rest: passes, executions, ends,
/// ends switched off.
static TOTALS: [[AtomicU64; 2 + 2 * ENDS]; 2] = [const { [const { AtomicU64::new(0) }; 2 + 2 * ENDS] }; 2];
/// Lists of each class.
static LISTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Tally {
    /// Whether `list` is the host list counted.
    pub(crate) fn counts(&self, list: (usize, u64)) -> bool {
        self.list == list
    }

    /// The counts so far go to the totals, and `list` is counted from here
    /// on.
    pub(crate) fn begin(&mut self, list: (usize, u64)) {
        self.flush();
        self.list = list;
    }

    fn flush(&mut self) {
        if self.passes > 0 || self.ends.iter().chain(&self.off).any(|&e| e > 0) {
            let class = usize::from(self.draws >= 100);
            let t = &TOTALS[class];
            t[0].fetch_add(self.passes, Relaxed);
            t[1].fetch_add(self.executions, Relaxed);
            for (i, &e) in self.ends.iter().chain(&self.off).enumerate() {
                t[2 + i].fetch_add(e, Relaxed);
            }
            LISTS[class].fetch_add(1, Relaxed);
        }
        // (Field by field: an assignment of the whole would drop it, [`Tally::drop`].)
        self.draws = 0;
        self.passes = 0;
        self.executions = 0;
        self.ends = [0; ENDS];
        self.off = [0; ENDS];
    }

    pub(crate) fn drew(&mut self) {
        self.draws += 1;
    }

    pub(crate) fn opened(&mut self) {
        self.passes += 1;
    }

    pub(crate) fn executed(&mut self) {
        self.executions += 1;
    }

    pub(crate) fn ended(&mut self, why: End) {
        self.ends[why as usize] += 1;
    }

    /// `why` would have ended a batch, but is switched off ([`ends`]).
    pub(crate) fn kept(&mut self, why: End) {
        self.off[why as usize] += 1;
    }
}

/// A title list's state goes with its host list at submission
/// (`crate::list::Detached`) and a new one counts from there: the counts
/// of the list submitted go to the totals when it is dropped, its list's
/// last.
impl Drop for Tally {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Frames since the last [`line`].
static FRAMES: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);

/// With the frame-rate line: every 2,000 frames, the counts since the last.
pub(crate) fn line(frames: f64) {
    if !counting() {
        return;
    }
    let frames = {
        let mut since = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *since += frames;
        if *since < 2000.0 {
            return;
        }
        std::mem::take(&mut *since)
    };
    use std::fmt::Write;
    let mut text = format!(
        "clamp batches (DARNER_INDIRECT_BATCH_WIDE={}), a frame",
        ["0", "count", "1"][usize::from(mode())]
    );
    for (class, name) in [(1, "lists of 100 draws or more"), (0, "other lists")] {
        let t: [u64; 2 + 2 * ENDS] = std::array::from_fn(|i| TOTALS[class][i].swap(0, Relaxed));
        let lists = LISTS[class].swap(0, Relaxed);
        let _ = write!(
            text,
            "; {name}: {:.1} lists, {:.1} passes, {:.1} executions a pass, ended by",
            lists as f64 / frames,
            t[0] as f64 / frames,
            t[1] as f64 / t[0].max(1) as f64
        );
        for (i, end) in END_NAMES.iter().enumerate() {
            if t[2 + i] > 0 {
                let _ = write!(text, " {end} {:.1},", t[2 + i] as f64 / frames);
            }
        }
        if t[2 + ENDS..].iter().any(|&n| n > 0) {
            text.push_str(" would have ended (switched off)");
            for (i, end) in END_NAMES.iter().enumerate() {
                if t[2 + ENDS + i] > 0 {
                    let _ = write!(text, " {end} {:.1},", t[2 + ENDS + i] as f64 / frames);
                }
            }
        }
        if text.ends_with(',') {
            text.pop();
        }
    }
    tracing::info!("{text}");
}

#[cfg(test)]
mod tests {
    use super::{ALL, Cover, End, Open, Writes, parse_ends};

    /// A title list's state is taken at submission with its counts
    /// (`crate::list::Detached`): they reach the totals when it is dropped,
    /// split by the list's draws.
    #[test]
    fn a_tally_dropped_counts() {
        use super::{LISTS, TOTALS, Tally};
        use std::sync::atomic::Ordering::Relaxed;
        let before = (TOTALS[1][0].load(Relaxed), TOTALS[1][1].load(Relaxed), LISTS[1].load(Relaxed));
        let mut t = Tally::default();
        t.begin((1, 1));
        for _ in 0..150 {
            t.drew();
        }
        t.opened();
        t.executed();
        t.executed();
        t.ended(End::WaitAfterWrite);
        drop(t);
        let after = (TOTALS[1][0].load(Relaxed), TOTALS[1][1].load(Relaxed), LISTS[1].load(Relaxed));
        assert!(after.0 > before.0 && after.1 >= before.1 + 2 && after.2 > before.2);
    }

    #[test]
    fn the_list_of_ends() {
        let (mask, unknown) = parse_ends("dispatch, barrier,COPY,clear,target,listend,heap,other,nonsense");
        let on = |e: End| mask & (1 << e as u16) != 0;
        assert!(on(End::Dispatch) && on(End::WaitAfterWrite) && on(End::Copy) && on(End::UnknownThenWait) && on(End::Other));
        assert!(!on(End::StoringDraw) && !on(End::RecordWritten) && !on(End::DrawAfterWrite));
        assert!(!on(End::ListEnd) && !on(End::TableFull), "always ending, not in the mask");
        assert_eq!(unknown, ["nonsense"]);
        assert_eq!(parse_ends("").0, 0);
        let every = "barrier,drawafter,dispatch,draw,copy,record,heap,other";
        assert_eq!(parse_ends(every).0, ALL);
    }

    /// An open batch that clamps the record at 0x1000 (16 bytes) of an
    /// arguments buffer at 0x1000..0x2000.
    fn open() -> Open {
        let mut o = Open::default();
        o.joined(0x1000, 16);
        o
    }

    #[test]
    fn a_dispatch_writing_an_unrelated_buffer_does_not_end() {
        let mut o = open();
        o.wrote(Writes::Known(&[(0x8000, 0x9000)]));
        assert!(o.may_join(0x1000, 16));
        assert!(o.may_join(0x1010, 16));
        assert!(!o.ends_at_wait(Cover::All));
    }

    #[test]
    fn a_dispatch_writing_the_arguments_ends_for_those_records() {
        let mut o = open();
        o.wrote(Writes::Known(&[(0x8000, 0x9000), (0x1008, 0x100c)]));
        assert!(!o.may_join(0x1000, 16));
        assert!(o.may_join(0x1010, 16), "a record past the written range joins");
        // (The copy's destination is noted the same way.)
        o.wrote(Writes::Known(&[(0x1010, 0x1020)]));
        assert!(!o.may_join(0x1010, 16));
    }

    #[test]
    fn heap_picked_writes_end_at_the_next_wait() {
        let mut o = open();
        o.wrote(Writes::Unknown);
        assert!(o.ends_at_wait(Cover::All));
        assert!(o.ends_at_wait(Cover::Ranges(&[(0x1000, 0x2000)])));
    }

    #[test]
    fn a_barrier_on_the_arguments_buffer_ends() {
        let mut o = open();
        o.wrote(Writes::Unknown);
        assert!(o.ends_at_wait(Cover::Ranges(&[(0x5000, 0x6000), (0x1000, 0x2000)])));
    }

    #[test]
    fn an_unrelated_barrier_does_not_end() {
        let mut o = open();
        o.wrote(Writes::Unknown);
        assert!(!o.ends_at_wait(Cover::Ranges(&[(0x5000, 0x6000)])));
        assert!(!o.ends_at_wait(Cover::Ranges(&[])), "a barrier on textures only");
    }

    #[test]
    fn a_barrier_after_known_writes_does_not_end_but_the_written_record_waits() {
        let mut o = open();
        o.wrote(Writes::Known(&[(0x1000, 0x1010)]));
        assert!(!o.ends_at_wait(Cover::Ranges(&[(0x1000, 0x2000)])));
        assert!(!o.may_join(0x1000, 16));
    }
}
