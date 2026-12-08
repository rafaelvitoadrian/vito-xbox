//! `DARNER_FEW_LISTS`: fewer host command lists a frame (off by default).
//!
//! Why: the card switches command buffers about 3.4 us each, and of the 305
//! host lists a frame (capture `ngfx-20261207c`, native 1440p standstill)
//! 188 do no work: 139 of the 224 title lists (43 of them with nothing in
//! them at all, 96 with one barrier and nothing else) and 49 of the 68
//! preludes. On the console the title's lists chain into one another for
//! free; here each is a list of its own on the card.
//!
//! Values (read per submission; `DARNER_AB` may name it as
//! `DARNER_FEW_LISTS=0|carry`):
//!
//! - `empty` (or `1`): a title host list that recorded nothing with an effect
//!   on the card ([`Title::Empty`]) is not given to the queue. Everything
//!   else about it stays: it is one of the submission's runs, its flight,
//!   landing, reset and recycling are as before (a closed list that never
//!   ran is reset as one that ran), its deferred steps (none) run, its
//!   prelude (if any) goes to the queue in its place.
//! - `carry` (or `2`): also a title list whose only commands are UAV or
//!   aliasing barriers ([`Title::Carry`]: the title's waits in a list that
//!   then records no work) is not given to the queue; its barriers are
//!   carried, as one barrier on every resource (UAV, and aliasing if it had
//!   one), into a prelude list next to its place. And preludes that would
//!   follow one another once the lists between them are left out are
//!   recorded as one list (their plans in order, [`plan`]).
//! - `all` (or `3`): also the card meter's timestamps are resolved once per
//!   frame instead of once per list (`crate::cardmeter`, see there).
//!
//! What "no effect" means, and how it is known: a host list's barrier state
//! (`crate::barstat::Shared`, one per host list, reset with the list) keeps
//! the bits [`UAV`], [`ALIAS`], [`TRANSITION`] and [`WORK`]: every
//! `ResourceBarrier` the layer records into it through `crate::barstat`
//! (`rb`, `rb_for`, `rb_queued`: all of the title's barriers and waits) sets
//! the first three by kind, and every piece of work (`crate::barstat::work`,
//! called before every draw, dispatch, copy, clear, resolve, query, enhanced
//! barrier, the upscaler's and our own passes) sets [`WORK`]. The card
//! meter's timestamps, the marks and the list's close flush
//! (`crate::barstat::bookkeeping`) do not count. The thread that records a
//! title call is homed on its host list (`crate::barstat::home`, called for
//! every title call and at the close) while the switch can be on, so the bits
//! are those of that list. A list counts as [`Title::Empty`] only if besides
//! the bits being clear it is untouched by the layer's own book
//! (`HostList::untouched`: no deferred step, upload, pipeline kept, texture
//! state or twin), the test the cut at waits already trusts, and if it is a
//! title list (`crate::marks::ListKind::Title`; our own lists are never
//! left out). Two independent books must both miss a command for a list
//! with work to be taken for empty.
//!
//! Ordering argument. The queue runs a submission's lists in order; a list
//! left out runs nothing, so the order of everything that runs is the
//! order it had, minus nothing that had an effect:
//!
//! 1. An empty list (`empty`): no barrier, no work. Removing it changes no
//!    order and no state: there was nothing between the list before it and
//!    the list after it. Its card meter pair is never written; the meter
//!    already leaves out places the card did not write (`seen`). Its
//!    timestamps and resolve are the only commands in it.
//! 2. A barrier-only list (`carry`, direct lists only): its barriers stood
//!    between everything before it on the queue and everything after it.
//!    A barrier on every resource (UAV; aliasing too when it had one) is a
//!    superset of any UAV or aliasing barrier (D3D12: a UAV barrier with
//!    no resource orders every UAV access; an aliasing barrier with neither
//!    resource covers every placed resource). It is recorded either at the
//!    end of the list's own prelude, which runs right before the list's
//!    place, or at the head of the prelude next after its place, reached
//!    only through lists that are left out too and with no cut (a new
//!    `ExecuteCommandLists` call, `parts`) in between: so it still stands
//!    after everything that ran before the list and before everything that
//!    ran after it. No transition is ever carried ([`TRANSITION`] keeps the
//!    list), and compute lists (`crate::host::q2`) are only left out when
//!    empty: their barriers stay on their own queue.
//! 3. Preludes merged (`carry`): prelude B is recorded behind prelude A in
//!    A's list only if every list between them is left out and no cut lies
//!    between them, so the two ran back to back before as well; their plans
//!    are recorded in their own order, each as it would have been
//!    (`HostList::record_prelude_items`). The textures' states the plans
//!    move were decided in run order when the plans were made; a plan does
//!    not look at the list it is recorded in. Resources the plans name are
//!    held by their runs' host lists until the flight lands, as before; the
//!    merged list is the head run's prelude, reset at that run's reset, which
//!    comes at the same landing (the runs are one flight).
//! 4. Fences, landing and retirement: nothing changes. The flight holds the
//!    same host lists; the host fence is signalled behind the same call
//!    sequence; allocators come back at landing. A list never executed is
//!    reset like one that ran (D3D12 allows resetting a closed list and its
//!    allocator once no submission of it is in flight; none ever was).
//! 5. The second queue (`crate::host::q2`, `DARNER_ASYNC_QUEUE`) plans by
//!    the type of each list given to it (`q2::engines` reads the lists
//!    themselves), so a list left out is simply not planned; an empty
//!    compute list left out removes a pair of waits around nothing.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A UAV barrier was recorded into the list.
pub(crate) const UAV: u8 = 1;
/// An aliasing barrier was recorded into the list.
pub(crate) const ALIAS: u8 = 2;
/// A transition (or a barrier of another kind) was recorded.
pub(crate) const TRANSITION: u8 = 4;
/// A piece of work (or an enhanced barrier) was recorded.
pub(crate) const WORK: u8 = 8;

/// The value of `DARNER_FEW_LISTS`: 0 off, 1 `empty`, 2 `carry`, 3 `all`.
pub(crate) fn level() -> u8 {
    crate::valued!("DARNER_FEW_LISTS", u8, parse)
}

fn parse(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some("1" | "empty") => 1,
        Some("2" | "carry" | "preludes") => 2,
        Some("3" | "all") => 3,
        Some(_) => 1,
    }
}

/// Whether the switch can be on in this run (set, or named by `DARNER_AB`):
/// the lists' effect bits are kept only then.
pub(crate) fn tracking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(any(feature = "diagnostics", feature = "ab"))]
        let named = crate::ab::bit("DARNER_FEW_LISTS").is_some();
        #[cfg(not(any(feature = "diagnostics", feature = "ab")))]
        let named = false;
        let set = parse(std::env::var("DARNER_FEW_LISTS").ok().as_deref()) != 0;
        if set || named {
            tracing::info!(
                value = std::env::var("DARNER_FEW_LISTS").unwrap_or_default(),
                ab = named,
                "DARNER_FEW_LISTS: title host lists that record nothing for the card are left out of their submissions"
            );
        }
        set || named
    })
}

/// The bits a barrier of type `kind` sets.
pub(crate) fn barrier_bits(kind: i32) -> u8 {
    use windows::Win32::Graphics::Direct3D12::*;
    match kind {
        k if k == D3D12_RESOURCE_BARRIER_TYPE_UAV.0 => UAV,
        k if k == D3D12_RESOURCE_BARRIER_TYPE_ALIASING.0 => ALIAS,
        _ => TRANSITION,
    }
}

/// What a submission's run is, for the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Title {
    /// Given to the queue (work, a transition, not a title list, or the
    /// switch's value does not leave it out).
    Keep,
    /// Nothing with an effect on the card.
    Empty,
    /// UAV or aliasing barriers alone, on a direct list.
    Carry { alias: bool },
}

impl Title {
    /// The class of a title list with effect bits `bits` that is `untouched`
    /// (`HostList::untouched`), of the direct type or not.
    pub(crate) fn of(title_list: bool, untouched: bool, bits: u8, direct: bool) -> Title {
        if !title_list || !untouched || bits & (WORK | TRANSITION) != 0 {
            return Title::Keep;
        }
        if bits == 0 {
            return Title::Empty;
        }
        if !direct {
            return Title::Keep;
        }
        Title::Carry { alias: bits & ALIAS != 0 }
    }
}

/// A run of a submission, for [`plan`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    pub(crate) title: Title,
    /// It has a prelude (recorded before its title list).
    pub(crate) prelude: bool,
    /// A new `ExecuteCommandLists` call begins with this run's lists.
    pub(crate) cut_before: bool,
}

/// What a prelude list records, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    /// The prelude plan of this run.
    Plan(usize),
    /// A barrier on every resource carried from this run's title list (and
    /// an aliasing one on every resource with `alias`).
    Carry { run: usize, alias: bool },
}

/// What [`plan`] decides for a submission.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// By run: its title list is given to the queue.
    pub(crate) keep: Vec<bool>,
    /// The prelude lists, each with the run whose place (and prelude list)
    /// it takes and what it records. A run with a prelude whose plan is in
    /// another's list has none.
    pub(crate) preludes: Vec<(usize, Vec<Item>)>,
}

impl Plan {
    /// Title lists left out, those of them whose barriers are carried, and
    /// prelude plans recorded in another run's prelude list.
    pub(crate) fn counts(&self, runs: &[Run]) -> (u64, u64, u64) {
        let dropped = self.keep.iter().filter(|k| !**k).count() as u64;
        let carried = self
            .preludes
            .iter()
            .flat_map(|(_, items)| items)
            .filter(|i| matches!(i, Item::Carry { .. }))
            .count() as u64;
        let plans = runs.iter().filter(|r| r.prelude).count() as u64;
        let merged = plans - self.preludes.len() as u64;
        (dropped, carried, merged)
    }
}

/// The plan for `runs` at `level` ([`level`]): which title lists go to the
/// queue and what each prelude list records (the ordering argument is the
/// module's).
pub(crate) fn plan(runs: &[Run], level: u8) -> Plan {
    let mut out = Plan { keep: vec![true; runs.len()], preludes: Vec::new() };
    if level >= 1 && level < 2 {
        for (k, run) in runs.iter().enumerate() {
            if run.title == Title::Empty {
                out.keep[k] = false;
            }
        }
    }
    if level < 2 {
        out.preludes = runs.iter().enumerate().filter(|(_, r)| r.prelude).map(|(k, _)| (k, vec![Item::Plan(k)])).collect();
        return out;
    }
    // The prelude list that takes what comes next (an index in
    // `out.preludes`), if only left-out lists stand after its last item.
    let mut open: Option<usize> = None;
    // Carries waiting for a prelude list after them, with no list given to
    // the queue and no cut in between.
    let mut waiting: Vec<(usize, bool)> = Vec::new();
    for (k, run) in runs.iter().enumerate() {
        if run.cut_before {
            open = None;
            // (Their lists stay.)
            waiting.clear();
        }
        if run.prelude {
            match open {
                Some(at) => out.preludes[at].1.push(Item::Plan(k)),
                None => {
                    let mut items: Vec<Item> = waiting.drain(..).map(|(run, alias)| Item::Carry { run, alias }).collect();
                    for item in &items {
                        if let Item::Carry { run, .. } = item {
                            out.keep[*run] = false;
                        }
                    }
                    items.push(Item::Plan(k));
                    out.preludes.push((k, items));
                    open = Some(out.preludes.len() - 1);
                }
            }
        }
        match run.title {
            Title::Keep => {
                open = None;
                waiting.clear();
            }
            Title::Empty => out.keep[k] = false,
            Title::Carry { alias } => match open {
                Some(at) => {
                    out.preludes[at].1.push(Item::Carry { run: k, alias });
                    out.keep[k] = false;
                }
                None => waiting.push((k, alias)),
            },
        }
    }
    out
}

/// Since the last frame line: lists given to the queue in submissions,
/// title lists left out as empty, those left out with their barriers
/// carried, prelude plans recorded in another's list, and the card meter's
/// resolves (one a list, and the batched ones of `all`).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) const EXECUTED: usize = 0;
pub(crate) const DROPPED_EMPTY: usize = 1;
pub(crate) const DROPPED_CARRIED: usize = 2;
pub(crate) const MERGED: usize = 3;
pub(crate) const RESOLVES: usize = 4;
pub(crate) const RESOLVES_BATCHED: usize = 5;

pub(crate) fn add(what: usize, n: u64) {
    if n != 0 {
        COUNTS[what].fetch_add(n, Relaxed);
    }
}

/// The frame line, over `frames` frames (while the switch can be on).
pub(crate) fn line(frames: f64) {
    if !tracking() || frames <= 0.0 {
        return;
    }
    let [executed, empty, carried, merged, resolves, batched] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        level = level(),
        "fewer lists (DARNER_FEW_LISTS) per frame: {executed:.1} host lists executed in submissions, {empty:.1} title lists left out \
         as empty, {carried:.1} left out with their barriers carried into a prelude, {merged:.1} preludes merged into another's \
         list, card meter resolves {resolves:.1} in lists and {batched:.1} batched"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(title: Title, prelude: bool) -> Run {
        Run { title, prelude, cut_before: false }
    }
    const C: Title = Title::Carry { alias: false };

    #[test]
    fn values() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("1")), 1);
        assert_eq!(parse(Some("empty")), 1);
        assert_eq!(parse(Some("carry")), 2);
        assert_eq!(parse(Some("all")), 3);
    }

    #[test]
    fn classes() {
        assert_eq!(Title::of(true, true, 0, true), Title::Empty);
        assert_eq!(Title::of(true, true, 0, false), Title::Empty);
        assert_eq!(Title::of(true, true, UAV, true), Title::Carry { alias: false });
        assert_eq!(Title::of(true, true, UAV | ALIAS, true), Title::Carry { alias: true });
        // Compute lists keep their barriers; transitions and work keep the list.
        assert_eq!(Title::of(true, true, UAV, false), Title::Keep);
        assert_eq!(Title::of(true, true, UAV | TRANSITION, true), Title::Keep);
        assert_eq!(Title::of(true, true, WORK, true), Title::Keep);
        // Touched by the layer's book, or not a title list.
        assert_eq!(Title::of(true, false, 0, true), Title::Keep);
        assert_eq!(Title::of(false, true, 0, true), Title::Keep);
    }

    #[test]
    fn off_keeps_everything() {
        let runs = [run(Title::Empty, true), run(C, false), run(Title::Keep, true)];
        let p = plan(&runs, 0);
        assert_eq!(p.keep, vec![true; 3]);
        assert_eq!(p.preludes, vec![(0, vec![Item::Plan(0)]), (2, vec![Item::Plan(2)])]);
    }

    #[test]
    fn empty_drops_only_empty_lists() {
        let runs = [run(Title::Empty, true), run(C, false), run(Title::Keep, true), run(Title::Empty, false)];
        let p = plan(&runs, 1);
        assert_eq!(p.keep, vec![false, true, true, false]);
        // No merging: each prelude its own list.
        assert_eq!(p.preludes, vec![(0, vec![Item::Plan(0)]), (2, vec![Item::Plan(2)])]);
        assert_eq!(p.counts(&runs), (2, 0, 0));
    }

    #[test]
    fn carry_goes_to_own_prelude_tail() {
        let runs = [run(C, true), run(Title::Keep, false)];
        let p = plan(&runs, 2);
        assert_eq!(p.keep, vec![false, true]);
        assert_eq!(p.preludes, vec![(0, vec![Item::Plan(0), Item::Carry { run: 0, alias: false }])]);
    }

    #[test]
    fn carry_goes_to_next_prelude_head() {
        let runs = [run(Title::Keep, false), run(Title::Carry { alias: true }, false), run(Title::Empty, false), run(Title::Keep, true)];
        let p = plan(&runs, 2);
        assert_eq!(p.keep, vec![true, false, false, true]);
        assert_eq!(p.preludes, vec![(3, vec![Item::Carry { run: 1, alias: true }, Item::Plan(3)])]);
        assert_eq!(p.counts(&runs), (2, 1, 0));
    }

    #[test]
    fn carry_without_a_prelude_keeps_its_list() {
        // Nothing after it.
        let p = plan(&[run(C, false)], 2);
        assert_eq!(p.keep, vec![true]);
        // A list given to the queue between it and the next prelude.
        let p = plan(&[run(C, false), run(Title::Keep, false), run(Title::Keep, true)], 2);
        assert_eq!(p.keep, vec![true, true, true]);
        assert_eq!(p.preludes, vec![(2, vec![Item::Plan(2)])]);
        // The next run's prelude stands right after its place: it takes the carry.
        let p = plan(&[run(C, false), run(Title::Keep, true)], 2);
        assert_eq!(p.keep, vec![false, true]);
        assert_eq!(p.preludes, vec![(1, vec![Item::Carry { run: 0, alias: false }, Item::Plan(1)])]);
    }

    #[test]
    fn carry_never_crosses_a_cut() {
        let runs = [run(C, false), Run { title: Title::Keep, prelude: true, cut_before: true }];
        let p = plan(&runs, 2);
        assert_eq!(p.keep, vec![true, true]);
        // Nor does a merge.
        let runs = [run(Title::Empty, true), Run { title: Title::Keep, prelude: true, cut_before: true }];
        let p = plan(&runs, 2);
        assert_eq!(p.keep, vec![false, true]);
        assert_eq!(p.preludes, vec![(0, vec![Item::Plan(0)]), (1, vec![Item::Plan(1)])]);
    }

    #[test]
    fn preludes_merge_across_left_out_lists() {
        let runs = [run(Title::Empty, true), run(C, true), run(Title::Empty, false), run(Title::Keep, true), run(Title::Keep, true)];
        let p = plan(&runs, 2);
        assert_eq!(p.keep, vec![false, false, false, true, true]);
        assert_eq!(
            p.preludes,
            vec![
                (0, vec![Item::Plan(0), Item::Plan(1), Item::Carry { run: 1, alias: false }, Item::Plan(3)]),
                (4, vec![Item::Plan(4)]),
            ]
        );
        assert_eq!(p.counts(&runs), (3, 1, 2));
    }

    #[test]
    fn order_of_items_is_the_order_of_places() {
        // Every combination of five runs: a group's items lie in the order of
        // their places (a run's prelude at 2k, its title list at 2k + 1), and
        // between its first and last place there is nothing given to the
        // queue and no cut; every plan is recorded once; kept lists stay.
        let titles = [Title::Keep, Title::Empty, C, Title::Carry { alias: true }];
        for mask in 0..4u32.pow(5) {
            for preludes in 0..32u32 {
                for cut in [None, Some(2usize), Some(4)] {
                    let runs: Vec<Run> = (0..5)
                        .map(|k| Run {
                            title: titles[((mask >> (2 * k)) & 3) as usize],
                            prelude: preludes & (1 << k) != 0,
                            cut_before: cut == Some(k),
                        })
                        .collect();
                    let p = plan(&runs, 2);
                    let mut planned = vec![0; runs.len()];
                    for (head, items) in &p.preludes {
                        let places: Vec<usize> = items
                            .iter()
                            .map(|item| match *item {
                                Item::Plan(k) => {
                                    planned[k] += 1;
                                    2 * k
                                }
                                Item::Carry { run, .. } => {
                                    assert!(!p.keep[run]);
                                    assert!(matches!(runs[run].title, Title::Carry { .. }));
                                    2 * run + 1
                                }
                            })
                            .collect();
                        assert!(places.windows(2).all(|w| w[0] < w[1]), "{runs:?} {p:?}");
                        assert!(items.contains(&Item::Plan(*head)));
                        let (a, b) = (places[0], places[places.len() - 1]);
                        for at in a + 1..b {
                            if places.contains(&at) {
                                continue;
                            }
                            let k = at / 2;
                            if at % 2 == 0 {
                                assert!(!runs[k].prelude, "{runs:?} {p:?}");
                            } else {
                                assert!(!p.keep[k], "{runs:?} {p:?}");
                            }
                        }
                        for (k, r) in runs.iter().enumerate() {
                            if r.cut_before {
                                assert!(!(a < 2 * k && 2 * k <= b), "{runs:?} {p:?}");
                            }
                        }
                    }
                    for (k, r) in runs.iter().enumerate() {
                        assert_eq!(planned[k], usize::from(r.prelude));
                        if r.title == Title::Keep {
                            assert!(p.keep[k]);
                        }
                        if r.title == Title::Empty {
                            assert!(!p.keep[k]);
                        }
                    }
                }
            }
        }
    }
}
