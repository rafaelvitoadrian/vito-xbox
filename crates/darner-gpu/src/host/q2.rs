//! A host queue of compute type beside the direct queue, for the title's
//! compute queues (`DARNER_ASYNC_QUEUE=serial`, `=1`, `=check`; off by
//! default).
//!
//! Why: at native 1440p the card is mostly idle (SM issue about 24 %, about
//! 10 of 48 warps an SM; `scarlett-results/native-20261207`), and the
//! title's own async compute (kept on with more than five recording
//! threads, `DARNER_TITLE_ASYNC_COMPUTE=1`) could fill the latency-bound
//! drawing stretches, as it does on the console, if it ran on a queue of its
//! own. `super::compute_queue` (`DARNER_COMPUTE_QUEUE=1`) is a second
//! *direct* queue that the direct queue waits for behind every submission:
//! no overlap by construction. `super::two_queues` (`=plan`) only counts.
//!
//! S1, compute lists ([`compute_lists`]): a recording of a title compute
//! queue's list (`crate::list::thin`, `DARNER_THIN=1`) records into a host
//! list of compute type, with allocators of that type
//! (`crate::allocators::COMPUTE`). D3D12 runs a list only on a queue of its
//! own type (`ExecuteCommandLists` with a compute list on a direct queue is
//! refused, the debug layer's EXECUTECOMMANDLISTS_WRONGTYPE), so those lists
//! go to the compute queue made here. A compute list may name only compute
//! states (`super::two_queues::COMPUTE_STATES`) and may not draw, clear
//! targets, set graphics state, run occlusion queries or the upscaler.
//! What the layer records follows from the title's call, so the recording is
//! cut before the first call that may record such a thing, at the call's
//! start, where nothing of it is recorded yet (`crate::list::type_cut`, the
//! cut at waits for memory values without a wait): the part so far stays a
//! compute list, the rest of the recording goes to a direct list. Reads of
//! textures are recorded in the non-pixel read state alone in a compute list
//! (`super::HostList::settle`, `super::HostList::transition`). The preludes
//! that move textures to the states a list assumes are direct lists, run
//! before it. Cuts are counted by cause ([`Cut`]); anything not legal on a
//! compute list that still reaches one is counted too ([`illegal`]), and
//! should stay 0.
//!
//! S2, two fences: a submission whose last list ran on the compute queue
//! signals its value on the compute queue's fence ([`Queues::ended`]); the
//! values that ended there are kept ([`Book`]), and the value every
//! submission up to which has run is [`completed_value`]: the longest run of
//! values whose own queue's fence has reached them. Flights land by it
//! (`super::relay_worker`, `super::Host::fence_reached`).
//!
//! `=serial`: nothing overlaps. Every submission goes to the queues in the
//! order its lists have today, one queue at a time: where the next lists are
//! on the other queue, that queue waits on the card for a value the first
//! one signals behind what it was given ([`send`]). Behind a submission that
//! ends on the compute queue the direct queue waits for it and signals the
//! host fence as before, so the host fence still means "every submission up
//! to this value has run" and every wait, landing, retirement, settle and
//! present that reads it holds as it did. The whole sequence of a
//! submission with compute lists is put on the queues under [`ORDER`], which
//! every other send of the layer to the direct queue takes too
//! (`super::compute_queue::to_queue`): no other work of the layer lands on
//! the direct queue between a submission's parts, so the card runs what it
//! ran before in the order it ran it, only on two engines.
//!
//! S3, `=1` (and `=check`): the two queues overlap, and wait for each other
//! only where something asks ([`Planner`]). Every submission goes through
//! [`send`] under [`ORDER`], in value order, and is planned there:
//!
//! - I1. A part keeps its list type's queue, and each queue the order the
//!   submissions were given in. The parts of one submission run one after
//!   the other: where the queue changes inside it, the next part waits for
//!   the one before (the compute part for everything on the direct queue,
//!   its preludes among it; a direct part for everything on the compute
//!   queue).
//! - I2. A title wait passed on the CPU because a flight in the air writes
//!   what it waits for: a bottom-of-pipe value (`super::late_met_known`) is
//!   that flight's ([`passed`]); a title fence signalled in the line
//!   (`super::late_fence_known`) stands behind every flight put in the line
//!   before it, of whichever title queue, so it is every flight up to the
//!   last one before it ([`passed_through`]), as on one queue. Every later
//!   submission whose first part is on the other queue waits on the card
//!   for the latest such flight that ended there, until it has landed.
//!   (Which title queue passed the wait is not known there, so submissions
//!   of other title queues wait too while it is in the air: more waits than
//!   needed, none missing.) The flight is always sent by then: values are
//!   sent in the order they are given, and the flight's is lower. Waits met
//!   by what has landed need nothing: their submission is held on the CPU
//!   until then, as before.
//! - I3. Work of the layer's own on the direct queue: before every send of
//!   the layer to the direct queue outside [`send`] (lists, tile mappings,
//!   waits; `super::compute_queue::to_queue`, [`order_for`]) the direct
//!   queue waits for everything given to the compute queue so far, and the
//!   next submission whose first part is a compute part waits for
//!   everything on the direct queue. So do submissions with work of the
//!   layer's own in their lists (preludes with uploads, steps on the card,
//!   fills beside or put off, blocks left on the card, copies in the card's
//!   memory and their compare: `super::compute_queue::KEPT_STEPS` and the
//!   rest; not read-backs and depth twins, which touch only textures the
//!   lists name, I4, and which a compute list never holds): a direct one
//!   waits for everything on the compute queue first, and a compute one for
//!   everything on the direct queue. This is CNF-Larp's rule (its
//!   `queues.rs`): the layer's sends stay on the direct queue, each behind
//!   every compute flight the card may still run, and compute lists behind
//!   every send before them.
//! - I4. A texture a submission's lists name that the other queue's last
//!   flight naming it has not finished: the submission's first part waits
//!   for that flight's end (states are moved per texture in submission
//!   order, and one queue at a time may write a resource).
//! - I5. Flights land in the line's order, by [`completed_value`]: the
//!   longest run of values that have run on their own queue. The direct
//!   queue signals the host fence with every value, also of a submission
//!   that ended on the compute queue (with no wait there: the host fence
//!   now means "the direct queue's parts up to this value have run"); the
//!   compute queue signals its fence (`done`, its own count) behind each of
//!   its parts, and the values that ended there are kept with that count
//!   ([`Planner::book`]).
//! - I6. Host objects (lists, allocators, upload memory, retired objects)
//!   come back once their submission has landed, as before: by the same
//!   prefix.
//! - I7. CPU waits for a value wait for both queues ([`wait_compute`] after
//!   the host fence: `super::wait_host_fence`, `super::Host::settle`,
//!   `crate::gpu_owned`, the fills put off to the card's turn). No GPU wait
//!   of the layer's waits on the host fence for a flight.
//! - I8. Submissions of ours (the present's copy, synchronous submissions,
//!   anything sent with no title queue): their first part waits for
//!   everything on the compute queue; a synchronous one's end waits for its
//!   compute part, so the host fence covers all of it.
//!
//! Measured with `=1` at a standstill (native 1440p, eight recording
//! threads): 11 submissions a frame with compute lists, the compute queue
//! busy 2.0 ms and 0.0 ms of it beside the direct queue's parts. Nothing
//! overlaps by construction: a compute submission's first part is mostly a
//! prelude on the direct queue that moves the textures its compute lists
//! name to the states they assume (I1: 9.8 waits a frame), and its compute
//! part waits for a signal behind that prelude, which on a queue stands
//! behind every list given to it before; and the next direct submission
//! with work of the layer's own waits for everything on the compute queue
//! (I3: 8.5 a frame). A line a frame says what leads the compute
//! submissions and which work of the layer's own the waits are for, by kind
//! and by place ([`line`]).
//!
//! `DARNER_Q2_NARROW` (with `=1` or `=check`; off by default): narrower
//! waits, each exact as argued here: `prelude` (I1'), `layer` (I3'), `all`
//! (both), joined by commas.
//!
//! - I1' (`prelude`). A direct part made of one prelude that moves texture
//!   states and nothing else (no uploads, detiles, twin copies, card copies,
//!   aliasing or activations: [`PRE_STATES`]), right before a compute part,
//!   with no part of its submission on the direct queue before it, of a
//!   submission with no work of the layer's own that is not ours or
//!   synchronous, while no work of the layer's own other than card syncs
//!   (I3') went to the direct queue since the compute queue last waited for
//!   all of it, runs on a third queue, of direct type (the side queue). The
//!   side queue first waits for what the compute part would wait for if it
//!   came first (I2 and I4 against the direct queue: the latest flight there
//!   a title wait was passed for, or that names one of the submission's
//!   textures; the latest card sync's mark, I3'), and for everything given
//!   to the compute queue so far (for a prelude between two compute parts of
//!   one submission: the part before it, I1); the compute part then waits
//!   for the side queue's signal behind the prelude. Exact: the prelude's
//!   barriers move textures its compute list names (the list's states) from
//!   the state that the last work naming each, in submission order, left it
//!   in. That work is a submission on the direct queue (I4's flight, waited
//!   for), a part on the compute queue (waited for), or work of the layer's
//!   own that may move or write a texture (uploads, tile mappings,
//!   activations, any send of the layer's other than a card sync), which
//!   sets I3's flag: the prelude then stays on the direct queue as before. A
//!   later direct submission naming one of the textures waits for the
//!   compute part's end (I4), which comes after the prelude. The prelude's
//!   list comes back when its submission lands (I6), after the compute
//!   part's end. (As I4: textures reached by views a shader picks from a
//!   heap are not named, and are ordered by the title's own waits, I2.)
//! - I3' (`layer`). Copies in the card's memory (`KEPT_CARD`): the list
//!   that brings their card side up to date with what the CPU wrote and
//!   hashes the pieces sent, sent as a send of the layer's own
//!   ([`SendKind::CardSync`]), and the compare of the ranges a submission's
//!   shaders declare written, in its lists. Their hazards against a compute
//!   flight F in the air: (1) F writes a copy by a declared write, and the
//!   "before" hashes of each 64 KiB piece, which the sync's hashing and
//!   every compare read and write, would be hashed by two at once and lose
//!   a change; or a sync would put the CPU's bytes under F's; (2) F reads
//!   bytes the sync writes. (1): a flight with a declared write has work of
//!   the layer's own (`KEPT_CARD`); its compute part either ends its
//!   submission, and then a card sync, or a direct submission whose only
//!   work of the layer's own is card copies, waits for the latest such
//!   flight not landed (the compute queue runs in order); or a direct part
//!   of it (the compare) follows, which waited for the compute part (I1) and
//!   is on the direct queue ahead. Not for all of the compute queue. (2): a
//!   sync sends what the CPU wrote since the submission before took what had
//!   changed (every submission takes it); F took nothing (no work of the
//!   layer's own), so those bytes were written after F was submitted, by a
//!   title that did not wait for F (a CPU wait for a title fence is met
//!   when its flight lands, and F is in the air): on the console F may read
//!   them old or new as well. Bytes sent that the CPU did not change are the
//!   card's already. One writer and readers of a buffer at once is legal
//!   (buffers are simultaneous-access), as for a title direct list writing
//!   memory a compute flight reads, which `=1` allows. The other way: a
//!   compute part with no work of the layer's own needs of the layer's card
//!   work only the bytes of the card syncs before it (title data it may
//!   read): a mark is signalled on the direct queue right behind each card
//!   sync ([`Order`]), and it waits for the latest one, not for all the
//!   direct queue was given. A direct submission's compare reads the ranges
//!   its own shaders wrote and the hashes, which a compute part with no
//!   declared write does not touch (its reads of what a direct submission
//!   wrote are the title's own order, I2). A compute part with work of the
//!   layer's own waits for everything as before; so does every submission
//!   and send with other work of the layer's own (uploads, steps on the
//!   card, fills beside, blocks on the card, tile mappings, every other
//!   send: what they touch is not known well enough here), every card sync
//!   that is not plain (tiles mapped for it, sent from a copy queue, looked
//!   at by the upload check), and every submission of ours.
//!
//! `DARNER_Q2_RANGES=1` (with `=1` or `=check`; off by default; takes I3'
//! for card syncs with it): I3'' in place of I3 for a submission of a title
//! queue other than a compute one whose work of the layer's own is uploads,
//! steps on the card or card copies, nothing else ([`RANGED_KINDS`]; not
//! ours, not synchronous).
//!
//! - I3''. Such a submission's first part on the direct queue waits for a
//!   compute flight in the air only where they share something the title's
//!   own order does not cover: (a) a host texture the flight names that the
//!   submission names or that its preludes' uploads write (the uploads'
//!   textures are taken as textures it names, I4, both ways: a later
//!   compute part naming one waits for this submission's end); (b) with
//!   card copies among its work, the latest compute flight with work of the
//!   layer's own (I3' (1), the pieces' hashes); (c) I2 as before. Not for
//!   all of the compute queue.
//!
//!   Why that is enough. Every flight on the compute queue is a submission
//!   of a title compute queue (`engine_for`), so of another title queue
//!   than this submission's. Between two title queues the title orders its
//!   work by fences only: a wait for a fence the flight signals is met on
//!   the CPU when the flight lands (the submission is held until then) or
//!   passed while it is in the air, and then the submission waits for it on
//!   the card (I2). So what is left is work of the two that the title does
//!   not order, which on the console may run at the same time and see each
//!   other's bytes in either order, and the layer's own state that the
//!   title does not know:
//!   * The texture states. The uploads (`crate::texture::PreludeUpload`)
//!     move a texture to the copy destination state and back in the
//!     prelude, and the preludes move the textures the lists name; one
//!     queue at a time may move or write a texture: (a).
//!   * Title memory the steps on the card read and write. The fills read
//!     a host copy into memory of the submission's own; the copies are the
//!     title's buffer copies of this submission, done ahead of its lists
//!     (`super::card_steps`); the forwards copy what a copy done on the card
//!     wrote, and those are on the direct queue, ahead. A compute flight F
//!     not waited for writes bytes they read, or reads bytes they write,
//!     only where the title did not order this submission behind F: on the
//!     console the title's copy and constant reads of this submission run
//!     beside F the same way. The census (`ovc-1`) found no list with views
//!     picked from a heap, and the ranges bound views give are whole title
//!     pools (464-928 MB a frame pair), so ranges could not narrow this:
//!     the argument is the title's order, not the bytes.
//!   * The hashes of the copies in the card's memory, which the compare
//!     after the lists and the syncs read and write per 64 KiB piece: (b),
//!     as I3'. (A compute flight with a compare ends on the direct queue,
//!     the compare being a direct list, so (b) seldom waits.)
//!   * The texture uploads write a host texture whose title memory the
//!     title's CPU wrote. A flight in the air that reads it by a view it
//!     names is (a); by a view picked from a heap (none in the census) the
//!     title wrote the memory without waiting for that flight, which on
//!     the console may then read either bytes too.
//!
//!   After it, a compute part with no work of its own waits for all of the
//!   direct queue as before if steps on the card were among the work (the
//!   steps' copies write title memory such a part may read in the title's
//!   order through a fence met on the CPU: kept as I3), for the latest card
//!   sync's mark if card copies were (I3'), and for nothing more if only
//!   uploads were (their textures are ordered by I4). A compute part with
//!   work of its own, and submissions of the title's compute queues with
//!   work of the layer's own, wait as I3 says: their steps may read what
//!   the flights of their own title queue ahead wrote, which the title
//!   orders by queue, not by fence.
//!
//! S4, `DARNER_STRETCH_QUEUE=1|check` (with `DARNER_Q2_RANGES=1`; off by
//! default): runs of compute in the title's DIRECT lists run on the compute
//! queue, beside the direct work after them in their submission.
//!
//! - Recording (`crate::list::thin`): in a title direct list, a dispatch
//!   that begins a run of at least `DARNER_STRETCH_MIN` (16) dispatches
//!   before the first call a compute list cannot hold (the cuts of S1, as
//!   far as the piece of the stream at hand shows) begins a host compute
//!   list marked as a stretch (`crate::list::stretch_cut`); S1's cut ends it
//!   where such a call comes. A title barrier of the full kind (one that is
//!   not a transition of a host texture: UAV, aliasing, a buffer's
//!   transition, barrier groups; a pipeline sync; a wait for a memory value)
//!   recorded after a stretch part's first dispatch marks it full, and the
//!   next dispatch goes on in a new stretch part; one recorded in a direct
//!   part marks that part full ([`PartMarks`]).
//! - Planning ([`Planner::plan`], [`call_marks`], [`stretch_cuts`]): calls
//!   are cut after a full stretch part and around every list of the layer's
//!   own (the compare after the lists, and anything else not a title list or
//!   the prelude of one: full, as its work is not known here). A stretch
//!   waits for all the direct work before it (I1), and the compute queue
//!   signals behind each stretch call. A later direct call of the submission
//!   waits for the latest stretch not yet waited for that is full, or that
//!   names a host texture the call names (its preludes: the textures of the
//!   runs they lead), or for the latest of all if the call is full; else it
//!   runs beside them. A stretch heading its submission waits for all of
//!   the direct queue (I1 against the work before it), and no prelude of a
//!   submission with stretches goes to the side queue (I1'). The
//!   submission's end on the direct queue waits for every stretch of it,
//!   also where it ended on one, so the host fence, its landing, I2, I4,
//!   I5 and I7 hold as they did.
//! - Why that is exact, by D3D12's rules for one queue, which the title
//!   keeps (its lists run in order on one queue only through its barriers:
//!   work with no barrier between may overlap on the console's card as on
//!   ours). A direct call X after stretch S in the title's order may depend
//!   on S only through a barrier between S's work and X's work: in S after
//!   its first dispatch (S is then full), or in the direct calls from S's
//!   end to X (each of them then full, and waited for S first, which X
//!   stands behind on the direct queue), or in X (X full). A barrier of the
//!   full kind orders all work; a transition of a host texture orders only
//!   work naming that texture, and a texture's states are moved per list in
//!   the order of the parts, so a call naming one S names waits for S. Title
//!   memory S writes and X reads is ordered by the title only with a barrier
//!   of the full kind (title buffers have no texture's states here: a
//!   buffer's transition is full). The layer's work in X's preludes moves
//!   the states of X's textures (named) and uploads textures X names; the
//!   layer's lists that are not preludes are full. The census (`ovc-1`)
//!   found no list with views picked from a heap, the one way a texture S
//!   writes could be read unnamed. Not past its submission: D3D12 runs the
//!   work of one `ExecuteCommandLists` before the next one's on a queue
//!   (lists within one call may overlap), and the title may count on it; so
//!   a stretch overlaps only the direct work after it in its own
//!   submission. The title's barriers are taken as written, not narrowed by
//!   the bytes a dispatch really touches (the ranges bound views give are
//!   whole title pools: `ovc-1`, 464-928 MB a frame pair).
//! - `check` ([`stretch_pairs`]): every pair of a stretch call and a later
//!   direct call of its submission that may run at once by the ops given to
//!   the queues is counted, and those against the rule above (should be 0).
//!   A line a frame counts what moved and why direct calls waited.
//!
//! `=check` adds a check on the CPU ([`Check`]): every two flights that may
//! run at once (no chain of waits between their parts) are looked at for a
//! texture both name and for title memory one writes (declared writes) that
//! the other reads (refreshes) or writes; views picked from a heap are not
//! known there and are counted apart. A frame line says how many pairs were
//! found; the first are logged by name. With `DARNER_Q2_NARROW=layer` it
//! also counts the pairs that may run at once where one was narrowed (I3')
//! and the other declares a write or has work of the layer's own on the
//! compute queue (should be 0). And the parts are timed on the card
//! (`DARNER_ASYNC_QUEUE_STAMPS=0`: not): a timestamp before and after each
//! part, put on each queue's clock by its own calibration, for "the compute
//! queue was busy X ms a frame, Y ms of it beside the direct queue's
//! submissions".

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
use windows::core::Interface;

pub(crate) use super::two_queues::Engine;

/// `DARNER_FRAME_BESIDE=check`: frame N's lighting beside frame N+1's early
/// and geometry work, simulated ([`beside`]).
pub(crate) mod beside;

/// `DARNER_FRAME_BESIDE=2`: frame N's tail held, frame N+1's early and
/// geometry submissions sent ahead of it ([`hold`]).
pub(crate) mod hold;

/// `DARNER_Q2_TIES=1|check`: the queues wait for each other where the data
/// asks, not by order ([`ties`]).
pub(crate) mod ties;

/// What `DARNER_ASYNC_QUEUE` asks of the second host queue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// `serial`: today's order, on two engines (S1, S2).
    Serial,
    /// `1`: the two queues overlap, ordered where something asks (S3).
    Overlap,
    /// `check`: as `1`, with the check of what may run at once ([`Check`]).
    Check,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DARNER_ASYNC_QUEUE").as_deref().map(str::trim) {
        Ok("serial") => Mode::Serial,
        Ok("1") => Mode::Overlap,
        Ok("check") => Mode::Check,
        _ => Mode::Off,
    })
}

/// Whether the title's compute queues get a host compute queue
/// (`DARNER_ASYNC_QUEUE=serial`, `=1` or `=check`; off by default).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether the two queues overlap (`=1`, `=check`).
pub(crate) fn overlap() -> bool {
    matches!(mode(), Mode::Overlap | Mode::Check)
}

/// Whether what may run at once is checked (`=check`).
pub(crate) fn checking() -> bool {
    mode() == Mode::Check
}

/// The switch as set, for the log.
fn named() -> &'static str {
    match mode() {
        Mode::Serial => "DARNER_ASYNC_QUEUE=serial",
        Mode::Check => "DARNER_ASYNC_QUEUE=check",
        _ => "DARNER_ASYNC_QUEUE=1",
    }
}

/// The narrower waits asked for with overlap (`DARNER_Q2_NARROW`; the
/// module's notes, I1' and I3').
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Narrow {
    /// I1': preludes of states alone on the side queue.
    pub(crate) prelude: bool,
    /// I3': card copies ordered by what they touch.
    pub(crate) layer: bool,
}

fn parse_narrow(value: Option<&str>) -> Narrow {
    let mut narrow = Narrow::default();
    for word in value.unwrap_or("").split(',').map(str::trim) {
        match word {
            "prelude" => narrow.prelude = true,
            "layer" => narrow.layer = true,
            "all" | "1" => {
                narrow.prelude = true;
                narrow.layer = true;
            }
            _ => {}
        }
    }
    narrow
}

/// `DARNER_Q2_FREE=1|2` (a test switch, off): the queues run free of each
/// other on the card. 1: the direct queue never waits for the compute queue;
/// 2: the compute queue never waits for the direct queue either. What a
/// piece reads may then not be written yet: for seeing what the waits cost
/// and which of them the picture needs.
fn free() -> u8 {
    static FREE: OnceLock<u8> = OnceLock::new();
    *FREE.get_or_init(|| {
        let level = std::env::var("DARNER_Q2_FREE").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0).min(2);
        if level > 0 {
            tracing::warn!(level, "DARNER_Q2_FREE: waits between the queues on the card are left out (a test: the picture may be wrong)");
        }
        level
    })
}

/// `DARNER_Q2_NARROW` as set (with overlap only; [`Queues::narrow`] is what
/// was made of it).
fn narrow_asked() -> Narrow {
    static NARROW: OnceLock<Narrow> = OnceLock::new();
    *NARROW.get_or_init(|| {
        if overlap() { parse_narrow(std::env::var("DARNER_Q2_NARROW").ok().as_deref()) } else { Narrow::default() }
    })
}

fn narrow_named(narrow: Narrow) -> &'static str {
    match (narrow.prelude, narrow.layer) {
        (true, true) => "DARNER_Q2_NARROW=all",
        (true, false) => "DARNER_Q2_NARROW=prelude",
        (false, true) => "DARNER_Q2_NARROW=layer",
        _ => "DARNER_Q2_NARROW unset",
    }
}

/// `DARNER_Q2_RANGES=1` (with `DARNER_ASYNC_QUEUE=1` or `=check`; off by
/// default): the layer's uploads, steps on the card and card copies in a
/// submission of a title queue other than a compute one wait only for what
/// they share with a compute flight in the air (I3'' in the module's
/// notes), not for all of the compute queue. Implies the card syncs' rule
/// of `DARNER_Q2_NARROW=layer` (I3').
pub(crate) fn ranges() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| overlap() && std::env::var("DARNER_Q2_RANGES").is_ok_and(|v| v.trim() == "1"))
}

/// The kinds of the layer's work I3'' orders by what they share (the rest:
/// fills beside, blocks on the card, other sends, ours, wait for all).
const RANGED_KINDS: u8 = K_CARD | K_UPLOADS | K_STEPS;

/// The title's list type of its compute queues.
const TITLE_COMPUTE_TYPE: u32 = 2;

/// What a send of the layer's own to the direct queue is ([`order_for`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SendKind {
    /// Anything: with overlap the direct queue waits for all of the compute
    /// queue first, and the next compute part for everything (I3).
    Other,
    /// The list that brings copies in the card's memory up to date with
    /// their CPU sides and hashes the pieces sent, alone (I3'; as `Other`
    /// without `DARNER_Q2_NARROW=layer`).
    CardSync,
}

/// What a prelude records (`super::Host`'s prelude plans), for [`Ask::new`]:
/// barriers that move texture states, all of them nameable in a compute
/// list too ([`compute_legal`]), twin copies, texture uploads, detiles,
/// copies into the table ring, other barriers (aliasing, copy states,
/// activations).
pub(crate) const PRE_STATES: u8 = 1;
pub(crate) const PRE_LEGAL: u8 = 2;
pub(crate) const PRE_TWINS: u8 = 4;
pub(crate) const PRE_UPLOADS: u8 = 8;
pub(crate) const PRE_DETILES: u8 = 16;
pub(crate) const PRE_COPIES: u8 = 32;
pub(crate) const PRE_OTHER: u8 = 64;

/// A prelude that moves texture states and does nothing else (I1').
fn states_alone(kind: u8) -> bool {
    kind & PRE_STATES != 0 && kind & !(PRE_STATES | PRE_LEGAL) == 0
}

/// Work of the layer's own, by kind ([`Shape::kinds`], the counts on the
/// line): copies in the card's memory, uploads, steps on the card, fills
/// beside, blocks left on the card, sends other than card syncs, card
/// syncs, submissions of ours.
const K_CARD: u8 = 1;
const K_UPLOADS: u8 = 2;
const K_STEPS: u8 = 4;
const K_BESIDE: u8 = 8;
const K_OWNED: u8 = 16;
const K_SEND: u8 = 32;
const K_SYNC: u8 = 64;
const K_OURS: u8 = 128;
const KIND_NAMES: [&str; 8] =
    ["card copies", "uploads", "steps on the card", "fills beside", "blocks on the card", "other sends", "card syncs", "ours"];

/// The kinds of the layer's work in a submission's `KEPT_` bits
/// (`super::compute_queue`; read-backs and depth twins are not: I4).
fn kinds_of(kept: u8) -> u8 {
    use super::compute_queue::{KEPT_BESIDE, KEPT_CARD, KEPT_OWNED, KEPT_STEPS, KEPT_UPLOADS};
    let mut kinds = 0;
    for (bit, kind) in
        [(KEPT_CARD, K_CARD), (KEPT_UPLOADS, K_UPLOADS), (KEPT_STEPS, K_STEPS), (KEPT_BESIDE, K_BESIDE), (KEPT_OWNED, K_OWNED)]
    {
        if kept & bit != 0 {
            kinds |= kind;
        }
    }
    kinds
}

/// Whether a title compute list's recording goes to a host compute list:
/// with [`on`], once the compute queue is made, with thin lists (only
/// their translation cuts a recording at a call's start), and without the
/// aliased targets (`DARNER_ALIAS_TARGETS`, whose activations discard render
/// targets in whatever list uses them).
pub(crate) fn compute_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // (The queue first, each time: asked before it is made, nothing is kept.)
    if !on() || queues().is_none() {
        return false;
    }
    *ON.get_or_init(|| {
        let thin = crate::list::thin::wanted();
        let aliased = crate::alias_rt::on();
        if !thin || aliased {
            tracing::warn!(
                thin,
                aliased,
                "{}: the title's compute lists stay direct lists (they need DARNER_THIN=1 and no DARNER_ALIAS_TARGETS); the \
                 compute queue is made and stays unused",
                named()
            );
        }
        thin && !aliased
    })
}

/// The host list type a title list of type `kind` records into.
pub(crate) fn engine_for(kind: u32) -> Engine {
    const TITLE_COMPUTE: u32 = 2;
    if kind == TITLE_COMPUTE && compute_lists() { Engine::Compute } else { Engine::Direct }
}

/// The D3D12 type of host lists of `engine`, and its allocators' kind
/// (`crate::allocators`).
pub(crate) fn list_type(engine: Engine) -> D3D12_COMMAND_LIST_TYPE {
    match engine {
        Engine::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
        Engine::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
    }
}

pub(crate) fn allocator_kind(engine: Engine) -> usize {
    match engine {
        Engine::Direct => crate::allocators::DIRECT,
        Engine::Compute => crate::allocators::COMPUTE,
    }
}

/// `state` as a compute list may name it: a read of shaders is the
/// non-pixel one alone (no pixel shader runs in a compute list). Other
/// bits a compute list may not name are left, and counted when recorded
/// ([`illegal`]).
pub(crate) fn compute_state(state: u32) -> u32 {
    const NON_PIXEL: u32 = 0x40;
    const PIXEL: u32 = 0x80;
    if state & PIXEL != 0 { (state & !PIXEL) | NON_PIXEL } else { state }
}

/// Whether a compute list may name `state` in a barrier.
pub(crate) fn compute_legal(state: u32) -> bool {
    state & !super::two_queues::COMPUTE_STATES == 0
}

/// Why a compute recording went on in a direct list ([`cut`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cut {
    /// A draw, a mesh dispatch, a target, a viewport or any other graphics
    /// state, a resolve, a clear of a target or depth.
    Graphics = 0,
    /// A pipeline that is not a compute pipeline.
    Pipeline,
    /// An indirect execution whose signature is not of dispatches.
    Indirect,
    /// A copy of textures (depth and multisampled ones copy only on a
    /// direct queue).
    TextureCopy,
    /// A query (occlusion queries are not allowed on compute lists; the
    /// others are cut too, for now).
    Query,
    /// Work of the layer's own (the upscaler, frame generation's inputs).
    External,
    /// A depth texture with a colour twin used in the list (its copies go
    /// through a drawn pass).
    Twin,
    /// A barrier of the title's to a state a compute list may not name.
    State,
    /// A call not known to be fine on a compute list.
    Other,
}
const CUTS: usize = 9;
const CUT_NAMES: [&str; CUTS] =
    ["graphics", "pipeline", "indirect", "texture copy", "query", "external", "twin", "state", "other"];

/// Counters since the last line, by place.
static STATS: [AtomicU64; 9 + CUTS] = [const { AtomicU64::new(0) }; 9 + CUTS];
/// Submissions that had compute lists, and of them those that ended on
/// the compute queue.
const SUBMISSIONS: usize = 0;
const ENDED: usize = 1;
/// Lists sent to the compute queue and to the direct queue in those
/// submissions.
const COMPUTE_SENT: usize = 2;
const DIRECT_SENT: usize = 3;
/// Waits on the card between the queues: the compute queue for the direct
/// one, the direct one for the compute one (the end's included).
const WAIT_COMPUTE: usize = 4;
const WAIT_DIRECT: usize = 5;
/// Compute host lists recorded (at their reset), and recordings that began
/// in a direct list because their first call was cut.
const RECORDED: usize = 6;
/// Barriers recorded into a compute list naming a state it may not name.
const ILLEGAL: usize = 7;
/// Sends of the layer to the direct queue that waited for [`ORDER`].
const ORDERED: usize = 8;
const CUT_AT: usize = 9;

/// A recording of a compute list was cut for `why` ([`Cut`]).
pub(crate) fn cut(why: Cut) {
    STATS[CUT_AT + why as usize].fetch_add(1, Relaxed);
}

/// A compute host list began a recording.
pub(crate) fn recorded() {
    STATS[RECORDED].fetch_add(1, Relaxed);
}

/// A barrier naming a state not allowed on compute lists was recorded into
/// one (`crate::barstat`): counted, and logged once with the states.
pub(crate) fn illegal(before: u32, after: u32) {
    if STATS[ILLEGAL].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            before = format_args!("{before:#x}"),
            after = format_args!("{after:#x}"),
            "{}: a compute list recorded a barrier to a state it may not name (logged once; counted on the line)",
            named()
        );
    }
}

/// The values the card has run, by queue ([`completed_value`]): those of
/// submissions that ended on the compute queue, ascending, as long as they
/// can matter. Every other value ended on the direct queue. (`=serial`.)
#[derive(Default, Debug)]
pub(crate) struct Book {
    compute: VecDeque<u64>,
}

impl Book {
    /// The submission of `value` ended on the compute queue.
    pub(crate) fn ended_on_compute(&mut self, value: u64) {
        // (Sent in value order; kept sorted if ever not.)
        match self.compute.back() {
            Some(&last) if last >= value => {
                let at = self.compute.partition_point(|&v| v < value);
                if self.compute.get(at) != Some(&value) {
                    self.compute.insert(at, value);
                }
            }
            _ => self.compute.push_back(value),
        }
    }

    /// The highest value up to which every submission has run, with the
    /// direct queue's fence at `direct` and the compute queue's at
    /// `compute`: the run from the start of values whose own queue has
    /// reached them. A value ended on the compute queue counts once the
    /// compute fence is there, whatever the direct fence says, and the other
    /// way round. What can no longer matter is let go.
    pub(crate) fn finished_prefix(&mut self, direct: u64, compute: u64) -> u64 {
        // The first value on the compute queue not reached.
        let waiting = self.compute.iter().copied().find(|&v| v > compute).unwrap_or(u64::MAX);
        // The first value on the direct queue not reached: past `direct`,
        // over the values that are the compute queue's.
        let mut next = direct.saturating_add(1);
        for &v in &self.compute {
            if v < next {
                continue;
            }
            if v == next {
                next = next.saturating_add(1);
            } else {
                break;
            }
        }
        let prefix = waiting.min(next) - 1;
        // Values both fences are past say nothing any more.
        let past = direct.min(compute);
        while self.compute.front().is_some_and(|&v| v <= past) {
            self.compute.pop_front();
        }
        prefix
    }

    #[cfg(test)]
    fn kept(&self) -> usize {
        self.compute.len()
    }
}

/// Why one queue waits for the other on the card (`=1`; [`Planner`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    /// The next part of the same submission, on the other queue (I1).
    Part = 0,
    /// A send of the layer's own to the direct queue (I3, [`order_for`]).
    Send,
    /// Work of the layer's own in the submission's lists, or on the direct
    /// queue since the compute queue last waited for it (I3).
    Layer,
    /// A submission of ours (I8).
    Ours,
    /// A title wait passed for what a flight in the air writes (I2).
    Value,
    /// A texture both queues name (I4).
    Texture,
    /// The end of a synchronous submission (I8).
    End,
    /// I3': a card sync, for the latest compute flight with work of the
    /// layer's own; a compute part, for the latest card sync's mark.
    Sync,
    /// I1': a compute part, for its prelude on the side queue.
    Side,
    /// S4: a direct part, for a stretch of its submission before it, or the
    /// submission's end for all of them.
    Stretch,
    /// `DARNER_Q2_TIES=1`: a part, for the latest part on the other queue
    /// that touches what it touches, one of them writing it ([`ties`]).
    Tie,
}
const WHYS: usize = 11;
const WHY_NAMES: [&str; WHYS] = [
    "within a submission",
    "the layer's sends",
    "layer work",
    "ours",
    "a value or fence",
    "a texture",
    "a synchronous end",
    "card syncs (narrowed)",
    "a prelude on the side queue",
    "a stretch",
    "a tie",
];

/// Where a flight is done: the queue it ended on, the value of the signal
/// behind it there (the host fence's on the direct queue, the compute
/// fence's on the compute queue), and how many parts that queue had been
/// given at that signal (for [`Check`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct End {
    pub(crate) engine: Engine,
    pub(crate) value: u64,
    pub(crate) at: u64,
}

/// A part of a submission as planned: its queue, its place among that
/// queue's parts (from 1), and the place among the other queue's parts that
/// its queue waits behind when it begins.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Part {
    pub(crate) engine: Engine,
    pub(crate) at: u64,
    pub(crate) behind: u64,
}

/// What [`send`] does, in order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    /// The lists of the range, on the queue.
    Run(std::ops::Range<usize>, Engine),
    /// The compute queue signals its fence (`done`) with the value.
    SignalCompute(u64),
    /// The direct queue signals a mark (`mark`).
    Mark(u64),
    /// The direct queue signals the host fence with the submission's value.
    SignalHost(u64),
    /// The direct queue waits for the compute fence.
    DirectWaits(u64, Why),
    /// The compute queue waits for the host fence.
    ComputeWaitsHost(u64, Why),
    /// The compute queue waits for a mark.
    ComputeWaitsMark(u64, Why),
    /// I1': the lists of the range on the side queue.
    RunSide(std::ops::Range<usize>),
    /// The side queue signals its fence with the value.
    SignalSide(u64),
    /// The side queue waits for the host fence, the compute fence, a mark.
    SideWaitsHost(u64, Why),
    SideWaitsCompute(u64, Why),
    SideWaitsMark(u64, Why),
    /// The compute queue waits for the side queue's fence.
    ComputeWaitsSide(u64, Why),
}

impl Op {
    /// A queue waits on the card for another queue's fence.
    fn waits(&self) -> bool {
        matches!(
            self,
            Op::DirectWaits(..)
                | Op::ComputeWaitsHost(..)
                | Op::ComputeWaitsMark(..)
                | Op::SideWaitsHost(..)
                | Op::SideWaitsCompute(..)
                | Op::SideWaitsMark(..)
                | Op::ComputeWaitsSide(..)
        )
    }
}

/// What the planner is told of a submission.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape<'a> {
    /// Its number among the submissions started (0: a synchronous one,
    /// not remembered: it is waited for before anything follows it).
    pub(crate) number: u64,
    /// The title queue's list type; `None`: ours.
    pub(crate) title: Option<u32>,
    /// Work of the layer's own in its lists (I3).
    pub(crate) layer: bool,
    /// Its kinds (`K_` bits; 0 with `layer`: not known, as anything).
    pub(crate) kinds: u8,
    /// Waited for on the host fence by the CPU (I8).
    pub(crate) sync: bool,
    /// The host textures its lists name.
    pub(crate) textures: &'a [usize],
    /// The host textures the uploads of its preludes write (I3''; filled
    /// with `DARNER_Q2_RANGES=1` only): ordered as textures it names (I4).
    pub(crate) uploads: &'a [usize],
    /// By call: a prelude of states alone before a compute call (I1').
    pub(crate) side: &'a [bool],
    /// By call, with `DARNER_STRETCH_QUEUE` (S4; empty: none): what each is
    /// to the stretches.
    pub(crate) stretch: &'a [CallMarks],
    /// By call, with `DARNER_Q2_TIES` (empty: nothing known), what it
    /// touches ([`ties`]).
    pub(crate) ties: &'a [Arc<ties::Touch>],
}

/// A planned submission.
#[derive(Debug)]
pub(crate) struct Planned {
    pub(crate) ops: Vec<Op>,
    pub(crate) parts: Vec<Part>,
    pub(crate) end: End,
    /// Its card copies were ordered by I3' (for [`Check`]).
    pub(crate) narrowed: bool,
}

/// The planner's counts since the last line ([`Planner::counts`]).
const N_SIDE_RUNS: usize = 0;
/// Compute submissions led on the side queue (I1').
const N_SIDE_LEAD: usize = 1;
/// Direct waits for all of the compute queue that I3' made narrower, and of
/// them those left out.
const N_DIRECT_NARROWED: usize = 2;
const N_DIRECT_SKIPPED: usize = 3;
/// Compute parts that had layer work before them and waited for a card
/// sync's mark or nothing, not for all of the direct queue (I3').
const N_COMPUTE_NARROWED: usize = 4;
/// Card syncs whose wait for the compute queue I3' made narrower, and of
/// them those left out.
const N_SYNC_NARROWED: usize = 5;
const N_SYNC_SKIPPED: usize = 6;
/// Compute submissions led by a direct part, with no layer work on the
/// direct queue since the compute queue last waited for all of it, none of
/// their own, not ours.
const N_LEAD_CLEAN: usize = 7;
/// By `K_` bit: what the direct queue waited for all of the compute queue
/// for (I3, I8), what the compute queue waited for all of the direct queue
/// for (I3, I8), and what was on the direct queue (and of their own) when a
/// compute submission led by a direct part came.
const N_KD: usize = 8;
const N_KC: usize = N_KD + 8;
const N_KP: usize = N_KC + 8;
/// I3'' (`DARNER_Q2_RANGES=1`): direct submissions whose layer work was
/// ordered by what it shares, with compute work in the air not yet waited
/// for; of them those that waited for a compute flight (a texture both
/// name or upload, card copies, a title wait), and those that waited for
/// nothing.
const N_RANGED: usize = 0;
const N_RANGED_WAITED: usize = N_RANGED + 1;
const N_RANGED_FREE: usize = N_RANGED + 2;
const COUNTS: usize = N_KP + 8;
const RCOUNTS: usize = 3;

fn count_kinds(counts: &mut [u64; COUNTS], at: usize, kinds: u8) {
    for bit in 0..8 {
        if kinds & (1 << bit) != 0 {
            counts[at + bit] += 1;
        }
    }
}

/// How many submissions the planner remembers by number (a frame has some
/// thirty; a flight older than this has landed long since).
const REMEMBERED: usize = 4096;

fn other(engine: Engine) -> Engine {
    match engine {
        Engine::Direct => Engine::Compute,
        Engine::Compute => Engine::Direct,
    }
}

/// The order between the two queues with overlap (`=1`): what each
/// submission waits for, and the values that say what has run. Pure: the
/// ops it gives are put on the queues by [`send`]. Its rules are I1-I8 of
/// the module's notes.
#[derive(Default, Debug)]
pub(crate) struct Planner {
    /// The last value signalled on the compute fence, and the compute parts
    /// given by then.
    cseq: u64,
    cseq_at: u64,
    /// Parts given to each queue.
    sent: [u64; 2],
    /// The last mark signalled on the direct queue, the host value and the
    /// direct parts given by then.
    marks: u64,
    mark_host: u64,
    mark_at: u64,
    /// The last value signalled on the host fence.
    host: u64,
    /// Something went to the direct queue since the last mark.
    direct_new: bool,
    /// Work of the layer's own that a compute part waits for all of the
    /// direct queue for (I3; with I3' not card copies) went to the direct
    /// queue since the compute queue last waited for everything there.
    layer_full: bool,
    /// The narrower waits (I1', I3').
    narrow: Narrow,
    /// I3'' (`DARNER_Q2_RANGES=1`).
    ranges: bool,
    /// I3': the kinds of the layer's work on the direct queue since the
    /// compute queue last waited for everything there (for the counts), and
    /// whether card work went there since the compute queue last waited for
    /// it.
    layer_kinds: u8,
    narrow_since: bool,
    /// I3': the mark behind the latest card sync, and the host value and
    /// direct parts given by then.
    sync_mark: u64,
    sync_mark_host: u64,
    sync_mark_at: u64,
    /// I3': the latest submission with work of the layer's own that ended on
    /// the compute queue: number and end.
    layer_compute: Option<(u64, End)>,
    /// I1': the side queue's signals, what it waits behind already (the
    /// host fence, the compute fence, the marks) and the direct parts that
    /// is.
    side_seq: u64,
    s_waited_host: u64,
    s_waited_compute: u64,
    s_waited_mark: u64,
    side_behind: u64,
    /// What each queue waits behind already: the direct queue the compute
    /// fence at this value; the compute queue the host fence and the marks.
    d_waited: u64,
    c_waited_host: u64,
    c_waited_mark: u64,
    /// The other queue's parts each queue waits behind (for [`Check`]).
    behind: [u64; 2],
    /// Counts since the last line (`N_`).
    pub(crate) counts: [u64; COUNTS],
    /// I3'' counts since the last line (`N_RANGED` and the rest).
    pub(crate) rcounts: [u64; RCOUNTS],
    /// Submissions that ended on the compute queue: value, and the compute
    /// fence's value behind them; ascending in both.
    book: VecDeque<(u64, u64)>,
    /// The submissions lately: number and end.
    recent: VecDeque<(u64, End)>,
    /// The last submission that named each texture, by the queue it ended
    /// on.
    textures: HashMap<usize, [Option<(u64, End)>; 2]>,
    /// Flights a title wait was passed for, until they land (I2); and the
    /// last flight every one up to which a title wait was passed for.
    passed: Vec<u64>,
    passed_through: u64,
    /// `DARNER_FRAME_BESIDE=1` ([`beside_run`], R1): a submission whose last
    /// call is on the compute queue ends there with no join, and
    /// [`Planner::carried`] is its end until a direct call waits for it.
    beside: bool,
    carried: Option<End>,
    /// `DARNER_Q2_TIES` ([`ties`]): as asked, and the parts in the air.
    ties: ties::Ties,
    tied: ties::Book,
}

impl Planner {
    fn all_compute(&self) -> Option<End> {
        (self.cseq > 0).then_some(End { engine: Engine::Compute, value: self.cseq, at: self.cseq_at })
    }

    fn signal_compute(&mut self, ops: &mut Vec<Op>) -> End {
        self.cseq += 1;
        self.cseq_at = self.sent[Engine::Compute as usize];
        ops.push(Op::SignalCompute(self.cseq));
        End { engine: Engine::Compute, value: self.cseq, at: self.cseq_at }
    }

    fn direct_waits(&mut self, ops: &mut Vec<Op>, end: End, why: Why) {
        if end.value > self.d_waited {
            ops.push(Op::DirectWaits(end.value, why));
            self.d_waited = end.value;
        }
        let behind = &mut self.behind[Engine::Direct as usize];
        *behind = (*behind).max(end.at);
    }

    fn compute_waits_host(&mut self, ops: &mut Vec<Op>, end: End, why: Why) {
        if end.value > self.c_waited_host {
            ops.push(Op::ComputeWaitsHost(end.value, why));
            self.c_waited_host = end.value;
        }
        let behind = &mut self.behind[Engine::Compute as usize];
        *behind = (*behind).max(end.at);
    }

    /// The compute queue waits for everything given to the direct queue.
    fn compute_waits_all(&mut self, ops: &mut Vec<Op>, why: Why) {
        if self.direct_new {
            self.marks += 1;
            ops.push(Op::Mark(self.marks));
            self.mark_host = self.host;
            self.mark_at = self.sent[Engine::Direct as usize];
            self.direct_new = false;
        }
        if self.marks > self.c_waited_mark {
            ops.push(Op::ComputeWaitsMark(self.marks, why));
            self.c_waited_mark = self.marks;
            self.c_waited_host = self.c_waited_host.max(self.mark_host);
            let behind = &mut self.behind[Engine::Compute as usize];
            *behind = (*behind).max(self.mark_at);
        }
        self.layer_full = false;
        self.layer_kinds = 0;
        self.narrow_since = false;
    }

    /// I3': the compute queue waits for the latest card sync's mark.
    fn compute_waits_sync(&mut self, ops: &mut Vec<Op>) {
        if self.sync_mark > self.c_waited_mark {
            ops.push(Op::ComputeWaitsMark(self.sync_mark, Why::Sync));
            self.c_waited_mark = self.sync_mark;
            self.c_waited_host = self.c_waited_host.max(self.sync_mark_host);
            let behind = &mut self.behind[Engine::Compute as usize];
            *behind = (*behind).max(self.sync_mark_at);
        }
        self.narrow_since = false;
    }

    /// I1': the side queue waits for a flight's end on the direct queue (a
    /// host value), for a mark (with the host value and direct parts it
    /// stands behind), for the compute fence.
    fn side_waits_host(&mut self, ops: &mut Vec<Op>, end: End, why: Why) {
        if end.value > self.s_waited_host {
            ops.push(Op::SideWaitsHost(end.value, why));
            self.s_waited_host = end.value;
        }
        self.side_behind = self.side_behind.max(end.at);
    }

    fn side_waits_mark(&mut self, ops: &mut Vec<Op>, (mark, host, at): (u64, u64, u64), why: Why) {
        if mark > self.s_waited_mark {
            ops.push(Op::SideWaitsMark(mark, why));
            self.s_waited_mark = mark;
            self.s_waited_host = self.s_waited_host.max(host);
        }
        self.side_behind = self.side_behind.max(at);
    }

    fn side_waits_compute(&mut self, ops: &mut Vec<Op>, end: End, why: Why) {
        if end.value > self.s_waited_compute {
            ops.push(Op::SideWaitsCompute(end.value, why));
            self.s_waited_compute = end.value;
        }
    }

    /// I3': the latest flight with work of the layer's own that ended on the
    /// compute queue, if it has not landed (those before it ran before it).
    fn layer_compute(&self, finished: u64) -> Option<End> {
        self.layer_compute.filter(|(n, _)| *n > finished).map(|(_, e)| e)
    }


    /// A planner with the narrower waits `narrow`.
    #[cfg(test)]
    pub(crate) fn new(narrow: Narrow) -> Planner {
        Planner { narrow, ..Default::default() }
    }

    /// A planner with the narrower waits `narrow` and, with `ranges`, I3''
    /// (which takes I3' for card syncs with it).
    pub(crate) fn with_ranges(narrow: Narrow, ranges: bool) -> Planner {
        let narrow = Narrow { layer: narrow.layer || ranges, ..narrow };
        Planner { narrow, ranges, beside: ranges && beside_run(), ties: ties::mode(), ..Default::default() }
    }

    /// `DARNER_Q2_TIES=1`: a part to `engine` that touches `touch` waits for the latest part on the other queue it ties
    /// with, if its queue does not wait behind that already.
    fn tie_waits(&mut self, ops: &mut Vec<Op>, engine: Engine, finished: u64, touch: &ties::Touch) {
        self.tied.prune(finished, [self.c_waited_mark, self.d_waited]);
        match engine {
            Engine::Direct => {
                if let Some(n) = self.tied.need(Engine::Compute, self.d_waited, touch) {
                    ties::counted(&n, touch);
                    self.direct_waits(ops, End { engine: Engine::Compute, value: n.value, at: n.at }, Why::Tie);
                }
            }
            Engine::Compute => {
                if let Some(n) = self.tied.need(Engine::Direct, self.c_waited_mark, touch) {
                    ties::counted(&n, touch);
                    ops.push(Op::ComputeWaitsMark(n.value, Why::Tie));
                    self.c_waited_mark = n.value;
                    self.c_waited_host = self.c_waited_host.max(n.host);
                    let behind = &mut self.behind[Engine::Compute as usize];
                    *behind = (*behind).max(n.at);
                }
            }
        }
    }

    /// `DARNER_Q2_TIES=1`: a part of submission `number` was put on
    /// `engine`: the value behind it (a mark on the direct queue, none for a
    /// direct part that touches nothing), kept with what it touches. The
    /// compute part's end, if it was one.
    fn tie_sent(&mut self, ops: &mut Vec<Op>, engine: Engine, number: u64, touch: Arc<ties::Touch>) -> Option<End> {
        match engine {
            Engine::Compute => {
                let end = self.signal_compute(ops);
                self.tied.push(engine, number, end.value, self.host, end.at, touch);
                Some(end)
            }
            Engine::Direct if touch.is_empty() => None,
            Engine::Direct => {
                self.marks += 1;
                ops.push(Op::Mark(self.marks));
                self.mark_host = self.host;
                self.mark_at = self.sent[Engine::Direct as usize];
                self.direct_new = false;
                self.tied.push(engine, number, self.marks, self.host, self.mark_at, touch);
                None
            }
        }
    }

    /// A send of the layer's own to the direct queue (I3).
    #[cfg(test)]
    pub(crate) fn layer_send(&mut self) -> Option<u64> {
        self.layer_send_as(SendKind::Other, 0).map(|w| w.0)
    }

    /// A send of the layer's own of `kind` to the direct queue (I3, I3'),
    /// with the submissions up to `finished` landed: the compute fence's
    /// value the direct queue waits for first, if it has to, and why. A card
    /// sync narrowed is followed by [`Planner::sync_sent`] once it is on the
    /// queue.
    pub(crate) fn layer_send_as(&mut self, kind: SendKind, finished: u64) -> Option<(u64, Why)> {
        let mut ops = Vec::new();
        let all = self.all_compute();
        if self.narrow.layer && kind == SendKind::CardSync {
            // I3': behind the compute flights that may write the copies.
            let fresh = all.is_some_and(|a| a.value > self.d_waited);
            if let Some(end) = self.layer_compute(finished) {
                self.direct_waits(&mut ops, end, Why::Sync);
            }
            if fresh && all.is_some_and(|a| a.value > self.d_waited) {
                self.counts[N_SYNC_NARROWED] += 1;
                if ops.is_empty() {
                    self.counts[N_SYNC_SKIPPED] += 1;
                }
            }
            self.layer_kinds |= K_SYNC;
        } else {
            if let Some(all) = all {
                self.direct_waits(&mut ops, all, Why::Send);
            }
            if !ops.is_empty() {
                count_kinds(&mut self.counts, N_KD, if kind == SendKind::CardSync { K_SYNC } else { K_SEND });
            }
            self.layer_full = true;
            self.layer_kinds |= if kind == SendKind::CardSync { K_SYNC } else { K_SEND };
        }
        self.direct_new = true;
        ops.into_iter().find_map(|op| match op {
            Op::DirectWaits(value, why) => Some((value, why)),
            _ => None,
        })
    }

    /// I3': a card sync narrowed is on the direct queue; the mark to signal
    /// there behind it, which the next compute part waits for.
    pub(crate) fn sync_sent(&mut self) -> u64 {
        self.marks += 1;
        self.mark_host = self.host;
        self.mark_at = self.sent[Engine::Direct as usize];
        self.direct_new = false;
        self.sync_mark = self.marks;
        self.sync_mark_host = self.mark_host;
        self.sync_mark_at = self.mark_at;
        self.narrow_since = true;
        self.marks
    }

    /// Plans submission `value` of the calls `calls` (each a range of its
    /// lists and its queue, [`calls`]); `finished`: the submissions up to
    /// this number have landed; `passed`: flights a title wait was passed
    /// for since the last submission, and the last flight every one up to
    /// which one was passed for ([`Passed`]).
    pub(crate) fn plan(
        &mut self,
        calls: &[(std::ops::Range<usize>, Engine)],
        value: u64,
        s: &Shape,
        finished: u64,
        passed: &Passed,
    ) -> Planned {
        let mut ops = Vec::new();
        for &n in &passed.flights {
            if n > finished && !self.passed.contains(&n) {
                self.passed.push(n);
            }
        }
        self.passed.retain(|&n| n > finished);
        self.passed_through = self.passed_through.max(passed.through);
        let ours = s.title.is_none();
        let first = calls.first().map_or(Engine::Direct, |c| c.1);
        // `DARNER_Q2_TIES` ([`ties`]): a title submission's parts by what they
        // touch; with `=1` the tie rule in place of I1, S4 and R1 (ours and
        // synchronous ones keep them).
        let tie_mode = if ours || s.sync || s.number == 0 { ties::Ties::Off } else { self.ties };
        let tie = tie_mode == ties::Ties::On;
        let touch_of = |i: usize| match s.ties.get(i) {
            Some(t) if s.ties.len() == calls.len() => t.clone(),
            _ => Arc::new(ties::Touch::all("a submission without its lists' facts")),
        };
        // (The compute part of it whose end the direct queue has not waited
        // for: with `=1` its end is then on both queues.)
        let mut tie_tail: Option<End> = None;
        // I3'': uploads, steps on the card and card copies of a submission of
        // a title queue other than a compute one, ordered by what they share.
        let ranged = self.ranges
            && !ours
            && !s.sync
            && s.layer
            && s.kinds != 0
            && s.kinds & !RANGED_KINDS == 0
            && s.title.is_some_and(|t| t != TITLE_COMPUTE_TYPE);
        // I3': work of the layer's own of card copies alone.
        let narrowable = ranged || (self.narrow.layer && !ours && !s.sync && s.kinds != 0 && s.kinds & !K_CARD == 0);
        let full = ours || (s.layer && !narrowable);
        // (I3'': card copies among it keep the wait of I3'.)
        let card_rule = !ranged || s.kinds & K_CARD != 0;
        let ours_kind = if ours { K_OURS } else { 0 };
        // I1': the calls that are preludes of states alone run on the side
        // queue, if nothing asks the compute part to wait for all of the
        // direct queue.
        // (S4: not with stretches, which come after all the direct work of
        // their title queue before them.)
        let stretched = s.stretch.iter().any(|m| m.stretch);
        // (Not with `DARNER_Q2_TIES=1`: a prelude goes as a direct part, tied
        // by what it touches.)
        let side_allowed = self.narrow.prelude && !ours && !s.sync && !s.layer && !self.layer_full && !stretched && !tie;
        let side_at = |i: usize| {
            side_allowed
                && calls[i].1 == Engine::Direct
                && s.side.get(i) == Some(&true)
                && calls.get(i + 1).is_some_and(|c| c.1 == Engine::Compute)
        };
        let lead_side = !calls.is_empty() && side_at(0);
        // The queue its first part waits on.
        let lead = if lead_side { Engine::Compute } else { first };
        let away = other(lead);
        // (What led a compute submission, for the line.)
        if first == Engine::Direct && calls.iter().any(|c| c.1 == Engine::Compute) {
            let kinds = self.layer_kinds | s.kinds | ours_kind | if s.layer && s.kinds == 0 { K_SEND } else { 0 };
            if kinds == 0 {
                self.counts[N_LEAD_CLEAN] += 1;
            } else {
                count_kinds(&mut self.counts, N_KP, kinds);
            }
        }
        // What its first part comes behind on the other queue (I2, I4): the
        // latest such end.
        let mut need: Option<(End, Why)> = None;
        let mut behind = |end: End, why: Why| {
            if end.engine == away && need.is_none_or(|(e, _)| end.value > e.value) {
                need = Some((end, why));
            }
        };
        for &n in &self.passed {
            // (`DARNER_Q2_TIES=1`: a flight may have an end on each queue.)
            for r in self.recent.iter().rev().filter(|r| r.0 == n) {
                behind(r.1, Why::Value);
            }
        }
        if self.passed_through > finished {
            // The latest flight up to it on the other queue: that queue ran
            // the ones before it first.
            let through = self.passed_through;
            let latest = self
                .recent
                .iter()
                .rev()
                .take_while(|r| r.0 > finished)
                .filter(|r| r.0 <= through && r.1.engine == away)
                .map(|r| r.1)
                .max_by_key(|e| e.value);
            if let Some(end) = latest {
                behind(end, Why::Value);
            }
        }
        // (I3'': the textures its uploads write, as textures it names.)
        for t in s.textures.iter().chain(s.uploads) {
            if let Some((n, end)) = self.textures.get(t).and_then(|e| e[away as usize])
                && n > finished
            {
                behind(end, Why::Texture);
            }
        }
        // I1': what the side queue waits for ahead of the first prelude, in
        // the compute part's stead.
        let mut side_need: Option<(End, Why)> = None;
        let mut side_sync = false;
        let mut narrowed = false;
        match lead {
            Engine::Direct => {
                if full {
                    // Everything on the compute queue covers the rest (I3, I8).
                    if let Some(all) = self.all_compute() {
                        need = Some((all, if ours { Why::Ours } else { Why::Layer }));
                    }
                } else if s.layer {
                    // I3': behind the latest compute flight with work of the
                    // layer's own, not landed (I3'': where card copies are
                    // among it; its uploads came in as textures, I4).
                    narrowed = card_rule;
                    if card_rule
                        && let Some(end) = self.layer_compute(finished)
                        && need.is_none_or(|(e, _)| end.value > e.value)
                    {
                        need = Some((end, Why::Layer));
                    }
                    if let Some(all) = self.all_compute()
                        && all.value > self.d_waited
                    {
                        let to = need.map_or(0, |(e, _)| e.value);
                        if ranged {
                            self.rcounts[N_RANGED] += 1;
                            self.rcounts[if to > self.d_waited { N_RANGED_WAITED } else { N_RANGED_FREE }] += 1;
                        } else if to < all.value {
                            self.counts[N_DIRECT_NARROWED] += 1;
                            if to <= self.d_waited {
                                self.counts[N_DIRECT_SKIPPED] += 1;
                            }
                        }
                    }
                }
                if let Some((end, why)) = need {
                    if matches!(why, Why::Layer | Why::Ours) && end.value > self.d_waited {
                        count_kinds(&mut self.counts, N_KD, s.kinds | ours_kind);
                    }
                    self.direct_waits(&mut ops, end, why);
                }
            }
            Engine::Compute => {
                if !tie && s.stretch.first().is_some_and(|m| m.stretch) {
                    // S4: a stretch heading its submission comes after all
                    // the direct work before it (its title queue's, I1).
                    self.compute_waits_all(&mut ops, Why::Part);
                } else if ours || s.layer || self.layer_full {
                    let kinds = self.layer_kinds | s.kinds | ours_kind | if s.layer && s.kinds == 0 { K_SEND } else { 0 };
                    let was = self.c_waited_mark;
                    self.compute_waits_all(&mut ops, if ours { Why::Ours } else { Why::Layer });
                    if self.c_waited_mark > was {
                        count_kinds(&mut self.counts, N_KC, kinds);
                    }
                } else if self.narrow_since {
                    // I3': card work alone since: the latest card sync's mark.
                    self.counts[N_COMPUTE_NARROWED] += 1;
                    if lead_side {
                        side_sync = self.sync_mark > self.c_waited_mark;
                        self.narrow_since = false;
                    } else {
                        self.compute_waits_sync(&mut ops);
                    }
                }
                if lead_side {
                    side_need = need;
                } else if let Some((end, why)) = need {
                    self.compute_waits_host(&mut ops, end, why);
                }
            }
        }
        // The parts, each behind the one before (I1, I1').
        let mut parts = Vec::with_capacity(calls.len());
        let mut on: Option<Engine> = None;
        // A part of it went to the direct queue (no prelude after it goes to
        // the side queue: it would not wait for that part).
        let mut direct_part = false;
        // S4: its stretches the direct queue has not waited for, and the end
        // of the call before if it was a stretch (signalled behind it).
        let mut open: Vec<(End, CallMarks)> = Vec::new();
        let mut stretch_ended: Option<End> = None;
        for (i, (range, engine)) in calls.iter().enumerate() {
            let engine = *engine;
            if !direct_part && side_at(i) && (i > 0 || lead_side) {
                if i == 0 {
                    // What the compute part would wait for, coming first,
                    // and everything on the compute queue.
                    if let Some((end, why)) = side_need {
                        self.side_waits_host(&mut ops, end, why);
                    }
                    if side_sync {
                        self.side_waits_mark(&mut ops, (self.sync_mark, self.sync_mark_host, self.sync_mark_at), Why::Sync);
                    }
                    if let Some(all) = self.all_compute() {
                        self.side_waits_compute(&mut ops, all, Why::Part);
                    }
                    self.counts[N_SIDE_LEAD] += 1;
                } else {
                    // Behind the compute part before it (I1).
                    let end = self.signal_compute(&mut ops);
                    self.side_waits_compute(&mut ops, end, Why::Part);
                }
                self.side_seq += 1;
                ops.push(Op::RunSide(range.clone()));
                ops.push(Op::SignalSide(self.side_seq));
                ops.push(Op::ComputeWaitsSide(self.side_seq, Why::Side));
                // The compute queue is behind what the side queue waited for.
                self.c_waited_host = self.c_waited_host.max(self.s_waited_host);
                self.c_waited_mark = self.c_waited_mark.max(self.s_waited_mark);
                let behind = &mut self.behind[Engine::Compute as usize];
                *behind = (*behind).max(self.side_behind);
                self.counts[N_SIDE_RUNS] += 1;
                on = Some(Engine::Compute);
                continue;
            }
            if engine == Engine::Direct {
                direct_part = true;
            }
            let mark = s.stretch.get(i);
            if !tie && on.is_some_and(|prev| prev != engine) {
                match engine {
                    Engine::Compute => self.compute_waits_all(&mut ops, Why::Part),
                    // S4: behind a stretch, signalled already, as below.
                    Engine::Direct if stretch_ended.is_some() => {}
                    Engine::Direct => {
                        let end = self.signal_compute(&mut ops);
                        self.direct_waits(&mut ops, end, Why::Part);
                    }
                }
            }
            // R1: the first direct call after a submission that ended on the
            // compute queue unjoined comes after all of it (the title's next
            // submission to its queue comes after all of the one before);
            // nothing new where a wait above covers it.
            if engine == Engine::Direct
                && !tie
                && let Some(end) = self.carried.take()
            {
                if end.value > self.d_waited {
                    BESIDE_STATS[B_CARRIED].fetch_add(1, Relaxed);
                }
                self.direct_waits(&mut ops, end, Why::Stretch);
            }
            // S4: a direct call behind stretches of this submission not
            // waited for waits for the latest one it may depend on: one with
            // a full title barrier after its work, any if the call has one
            // (or work of the layer's own not known here), one naming a
            // texture it names.
            if engine == Engine::Direct && !open.is_empty() {
                let m = mark.cloned().unwrap_or(CallMarks { full: true, ..Default::default() });
                let need = open
                    .iter()
                    .rev()
                    .find_map(|(e, o)| {
                        let why = if o.full {
                            S_WAIT_FULL
                        } else if m.full {
                            S_WAIT_CALL
                        } else if meets_sorted(&o.textures, &m.textures) {
                            S_WAIT_TEXTURE
                        } else {
                            return None;
                        };
                        Some((*e, why))
                    });
                match need {
                    Some((e, why)) => {
                        self.direct_waits(&mut ops, e, Why::Stretch);
                        STRETCH_STATS[why].fetch_add(1, Relaxed);
                    }
                    None => {
                        STRETCH_STATS[S_BESIDE].fetch_add(1, Relaxed);
                    }
                }
                let waited = self.d_waited;
                open.retain(|(e, _)| e.value > waited);
            }
            // `DARNER_Q2_TIES`: behind the latest part on the other queue it
            // ties with (`=check`: counted only).
            let touch = (tie_mode != ties::Ties::Off).then(|| touch_of(i));
            match (&touch, tie_mode) {
                (Some(t), ties::Ties::On) => self.tie_waits(&mut ops, engine, finished, t),
                (Some(t), ties::Ties::Check) => self.tied.check_part(engine, s.number, finished, t.clone()),
                _ => {}
            }
            stretch_ended = None;
            self.sent[engine as usize] += 1;
            if engine == Engine::Direct {
                self.direct_new = true;
            }
            parts.push(Part { engine, at: self.sent[engine as usize], behind: self.behind[engine as usize] });
            ops.push(Op::Run(range.clone(), engine));
            on = Some(engine);
            if tie && let Some(t) = touch {
                if mark.is_some_and(|m| m.stretch) {
                    STRETCH_STATS[S_SENT].fetch_add(1, Relaxed);
                }
                if let Some(end) = self.tie_sent(&mut ops, engine, s.number, t) {
                    stretch_ended = Some(end);
                    tie_tail = Some(end);
                }
                continue;
            }
            // S4: a stretch is signalled behind, and stays open.
            if engine == Engine::Compute
                && let Some(m) = mark.filter(|m| m.stretch)
            {
                let end = self.signal_compute(&mut ops);
                STRETCH_STATS[S_SENT].fetch_add(1, Relaxed);
                open.push((end, m.clone()));
                stretch_ended = Some(end);
            }
        }
        if !s.stretch.is_empty() && s.stretch.iter().any(|m| m.stretch) {
            STRETCH_STATS[S_SUBMISSIONS].fetch_add(1, Relaxed);
        }
        // S4: the submission's end on the direct queue stands behind its
        // stretches, also where it ended on one (the title's next submission
        // to its queue comes after all of this one).
        // R1 (`DARNER_FRAME_BESIDE=1`): not where its last call is on the
        // compute queue: it ends there, and the next direct call waits.
        // (`DARNER_Q2_TIES=1`: nothing is open; its end is on both queues.)
        let unjoined = self.beside && on == Some(Engine::Compute) && !s.sync && !ours && !open.is_empty();
        if let Some((last, _)) = open.last()
            && !unjoined
        {
            let last = *last;
            if last.value > self.d_waited {
                STRETCH_STATS[S_JOINED].fetch_add(1, Relaxed);
            }
            self.direct_waits(&mut ops, last, Why::Stretch);
            on = Some(Engine::Direct);
        }
        // Its end (I5): the compute fence behind a compute part, the host
        // fence on the direct queue always.
        let mut end = None;
        if on == Some(Engine::Compute) {
            // (Unjoined behind a stretch: its signal is the end.)
            let ended = match stretch_ended {
                Some(e) if (unjoined || tie) && e.value == self.cseq => e,
                _ => self.signal_compute(&mut ops),
            };
            if unjoined {
                BESIDE_STATS[B_UNJOINED].fetch_add(1, Relaxed);
                self.carried = Some(ended);
            }
            if s.sync {
                self.direct_waits(&mut ops, ended, Why::End);
            } else {
                self.book.push_back((value, ended.value));
                end = Some(ended);
            }
        } else if let Some(tail) = tie_tail.filter(|t| t.value > self.d_waited) {
            // `DARNER_Q2_TIES=1`: ended on the direct queue with compute parts
            // it did not wait for: done once the compute fence is past them
            // too (I5, for the CPU's waits and the landing).
            self.book.push_back((value, tail.value));
        }
        ops.push(Op::SignalHost(value));
        self.host = value;
        let end = end.unwrap_or(End { engine: Engine::Direct, value, at: self.sent[Engine::Direct as usize] });
        // `DARNER_Q2_TIES=1`: what waits for this submission (I2, I3', I4)
        // waits for its end on each queue it has work on not covered there.
        let mut ends = [Some(end), None];
        if tie {
            let direct = parts.iter().any(|p| p.engine == Engine::Direct);
            ends[1] = match end.engine {
                Engine::Compute if direct => Some(End { engine: Engine::Direct, value, at: self.sent[Engine::Direct as usize] }),
                Engine::Direct => tie_tail.filter(|t| t.value > self.d_waited),
                Engine::Compute => None,
            };
        }
        if tie_mode == ties::Ties::On {
            ties::planned(&ops);
        } else if tie_mode == ties::Ties::Check {
            ties::order_waits(&ops);
        }
        if (ours || s.layer) && on != Some(Engine::Compute) {
            if full || (ranged && s.kinds & K_STEPS != 0) {
                // (I3'': a compute part with no work of its own still waits
                // for all of the direct queue behind steps on the card.)
                self.layer_full = true;
            } else if card_rule {
                // I3': its compare: nothing a compute part with no work of
                // the layer's own waits for.
                self.narrow_since = true;
            }
            self.layer_kinds |= s.kinds | ours_kind | if s.layer && s.kinds == 0 { K_SEND } else { 0 };
        }
        for end in ends.into_iter().flatten() {
            if (ours || s.layer) && end.engine == Engine::Compute && s.number != 0 {
                self.layer_compute = Some((s.number, end));
            }
        }
        if s.number != 0 {
            for end in ends.into_iter().flatten() {
                self.recent.push_back((s.number, end));
                for &t in s.textures.iter().chain(s.uploads) {
                    self.textures.entry(t).or_default()[end.engine as usize] = Some((s.number, end));
                }
            }
            while self.recent.len() > REMEMBERED {
                self.recent.pop_front();
            }
            if self.textures.len() > 4 * REMEMBERED {
                self.textures.retain(|_, e| e.iter().flatten().any(|(n, _)| *n > finished));
            }
        }
        Planned { ops, parts, end, narrowed }
    }

    /// The highest value up to which every submission has run, with the
    /// host fence at `host` and the compute fence at `compute` (I5). What
    /// the compute fence is past is let go.
    pub(crate) fn prefix(&mut self, host: u64, compute: u64) -> u64 {
        while self.book.front().is_some_and(|&(_, s)| s <= compute) {
            self.book.pop_front();
        }
        match self.book.front() {
            Some(&(v, _)) => host.min(v.saturating_sub(1)),
            None => host,
        }
    }

    /// The compute fence's value behind every submission up to `value`
    /// that ended on the compute queue (0: none left to wait for).
    pub(crate) fn seq_at(&self, value: u64) -> u64 {
        self.book.iter().take_while(|&&(v, _)| v <= value).last().map_or(0, |&(_, s)| s)
    }
}

/// The compute queue, its fences, and what [`send`] keeps between calls.
pub(crate) struct Queues {
    compute: ID3D12CommandQueue,
    /// Signalled on the compute queue behind its part of a submission where
    /// the direct queue's next part waits for it; with `=1` behind every
    /// part ([`Planner`]).
    done: ID3D12Fence,
    /// Signalled on the direct queue where the compute queue's next part
    /// waits for everything sent there.
    mark: ID3D12Fence,
    /// Signalled on the compute queue with a submission's value when the
    /// submission ends there (S2, [`Book`]; `=serial`).
    ended: ID3D12Fence,
    /// The direct queue (its interface pointer), for [`order_for`].
    main: usize,
    /// The direct queue, for its clock ([`line`]).
    main_queue: ID3D12CommandQueue,
    /// `=1`: the timestamps around the parts ([`Stamps`]).
    stamps: Option<Stamps>,
    /// I1' (`DARNER_Q2_NARROW=prelude`): the side queue, of direct type, and
    /// the fence it signals behind each prelude.
    side: Option<(ID3D12CommandQueue, ID3D12Fence)>,
    /// The narrower waits in use (`DARNER_Q2_NARROW`; the side queue's only
    /// if it was made).
    narrow: Narrow,
    state: Mutex<State>,
}

// SAFETY: D3D12 queues, fences, query heaps and closed lists are
// free-threaded; the mapping of the stamps is read under `state`.
unsafe impl Send for Queues {}
// SAFETY: as above.
unsafe impl Sync for Queues {}

#[derive(Default)]
struct State {
    /// The last values signalled on `done` and `mark` (`=serial`).
    done: u64,
    marks: u64,
    book: Book,
    /// `=1`.
    plan: Planner,
    ring: StampRing,
    check: Check,
    /// A call's lists with the stamps between its parts (kept, not made
    /// for each call).
    call: Vec<Option<ID3D12CommandList>>,
    /// `DARNER_FRAME_BESIDE=2`: the tail held ([`hold`]), what of the plan's
    /// values has been put on the queues, and the host fence.
    hold: hold::Hold<Held>,
    given: Given,
    fence: Option<ID3D12Fence>,
}

/// A held item of the tail ([`hold`]): lists for a queue (already
/// recorded and closed; the stamps around its parts among them), an op of
/// the plan without lists, or a signal of a fence of the layer's own on the
/// direct queue (the present's, [`signal_direct`]).
enum Held {
    Run(Engine, Vec<Option<ID3D12CommandList>>),
    Op(Op),
    Signal(ID3D12Fence, u64),
}

/// With `DARNER_FRAME_BESIDE=2`, the highest values put on the queues so far
/// (the plan's are ahead of them while something is held): the compute
/// fence's value the direct queue waits for, the compute fence's signalled,
/// the marks, the host fence's.
#[derive(Default, Clone, Copy, Debug)]
struct Given {
    d_waited: u64,
    compute: u64,
    mark: u64,
    host: u64,
}

impl Given {
    fn saw(&mut self, op: &Op) {
        match *op {
            Op::DirectWaits(v, _) => self.d_waited = self.d_waited.max(v),
            Op::SignalCompute(v) => self.compute = self.compute.max(v),
            Op::Mark(v) => self.mark = self.mark.max(v),
            Op::SignalHost(v) => self.host = self.host.max(v),
            _ => {}
        }
    }
}

/// The queue an op of the plan is put on (the side queue's as the direct
/// queue's: a plan with them is never held apart).
fn side_of(op: &Op) -> hold::Side {
    match op {
        Op::Run(_, Engine::Compute)
        | Op::SignalCompute(_)
        | Op::ComputeWaitsHost(..)
        | Op::ComputeWaitsMark(..)
        | Op::ComputeWaitsSide(..) => hold::Side::Compute,
        _ => hold::Side::Direct,
    }
}

fn is_side(op: &Op) -> bool {
    matches!(op, Op::RunSide(_) | Op::SignalSide(_) | Op::SideWaitsHost(..) | Op::SideWaitsCompute(..) | Op::SideWaitsMark(..) | Op::ComputeWaitsSide(..))
}

static QUEUES: OnceLock<Option<Queues>> = OnceLock::new();

/// Held while a submission is put on the queues (with compute lists, or
/// any with `=1`), and by every other send of the layer to the direct queue
/// while it is put there ([`order_for`]).
static ORDER: Mutex<()> = Mutex::new(());

thread_local! {
    /// This thread holds [`ORDER`] ([`OrderGuard`]): a release of the hold
    /// from here ([`release`]) is left to the hold's timer.
    static ORDERED_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`ORDER`], held, marked on its thread ([`ORDERED_HERE`]).
pub(crate) struct OrderGuard {
    _order: MutexGuard<'static, ()>,
}

impl OrderGuard {
    fn of(order: MutexGuard<'static, ()>) -> OrderGuard {
        ORDERED_HERE.set(true);
        OrderGuard { _order: order }
    }

    fn lock() -> OrderGuard {
        OrderGuard::of(ORDER.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Drop for OrderGuard {
    fn drop(&mut self) {
        ORDERED_HERE.set(false);
    }
}

fn queues() -> Option<&'static Queues> {
    if !on() {
        return None;
    }
    QUEUES.get().and_then(Option::as_ref)
}

/// Makes the compute queue beside `main`, with [`on`] (once). Without
/// it, or if it cannot be made, everything stays on `main` as before.
pub(crate) fn init(device: &ID3D12Device, main: &ID3D12CommandQueue) {
    if !on() {
        return;
    }
    QUEUES.get_or_init(|| {
        // SAFETY: plain object creation on a live device.
        let made = unsafe {
            (|| -> windows::core::Result<(ID3D12CommandQueue, [ID3D12Fence; 3])> {
                let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                })?;
                let fence = || device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE);
                Ok((compute, [fence()?, fence()?, fence()?]))
            })()
        };
        match made {
            Ok((compute, [done, mark, ended])) => {
                // SAFETY: naming our own object.
                unsafe {
                    let _ = compute.SetName(if overlap() {
                        windows::core::w!("darner title compute queue (overlapping)")
                    } else {
                        windows::core::w!("darner title compute queue (serial)")
                    });
                }
                let stamps = (overlap() && crate::toggled!("DARNER_ASYNC_QUEUE_STAMPS"))
                    .then(|| make_stamps(device).inspect_err(|e| tracing::warn!(error = %e, "{}: the parts are not timed on the card", named())).ok())
                    .flatten();
                let asked = narrow_asked();
                // SAFETY: plain object creation on a live device.
                let side = asked
                    .prelude
                    .then(|| unsafe {
                        (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence)> {
                            let side: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                                ..Default::default()
                            })?;
                            let _ = side.SetName(windows::core::w!("darner side queue (preludes of the compute queue's parts)"));
                            Ok((side, device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?))
                        })()
                        .inspect_err(|e| tracing::warn!(error = %e, "{}: no side queue; the preludes stay on the direct queue", named()))
                        .ok()
                    })
                    .flatten();
                // (I3'' takes I3' for card syncs with it.)
                let narrow = Narrow { prelude: side.is_some(), layer: asked.layer || ranges() };
                if ranges() {
                    tracing::info!(
                        "{} with DARNER_Q2_RANGES=1: the layer's uploads, steps on the card and card copies in a submission of a \
                         title queue other than a compute one wait only for compute flights that name a texture they write or \
                         name, and card copies for the latest compute flight with card work (I3''); card syncs as I3'",
                        named()
                    );
                }
                if narrow != Narrow::default() {
                    tracing::info!(
                        prelude = narrow.prelude,
                        layer = narrow.layer,
                        "{} with {}: preludes of states alone before a compute part run on a side queue (prelude); card \
                         copies wait only for what may write them (layer)",
                        named(),
                        narrow_named(narrow)
                    );
                }
                if overlap() {
                    tracing::info!(
                        stamps = stamps.is_some(),
                        check = checking(),
                        "{}: the title's compute lists record as host compute lists and run on a compute queue beside the direct \
                         queue; the queues wait for each other only where something asks",
                        named()
                    );
                } else {
                    tracing::info!(
                        "DARNER_ASYNC_QUEUE=serial: the title's compute lists record as host compute lists and run on a compute \
                         queue, in the order of today's one queue (nothing overlaps)"
                    );
                }
                Some(Queues {
                    compute,
                    done,
                    mark,
                    ended,
                    main: main.as_raw() as usize,
                    main_queue: main.clone(),
                    stamps,
                    side,
                    narrow,
                    state: Mutex::new(State { plan: Planner::with_ranges(narrow, ranges()), ..State::default() }),
                })
            }
            Err(e) => {
                tracing::warn!(error = %e, "{}: no compute queue could be made; everything stays on one queue", named());
                None
            }
        }
    });
}

/// Sends of the layer to the direct queue that waited there for the
/// compute queue first (I3), since the last line.
static JOINS: AtomicU64 = AtomicU64::new(0);

/// For a send of the layer to `queue` other than through [`send`]: with a
/// compute queue, [`ORDER`] if `queue` is the direct queue, held until the
/// send is on the queue (`super::compute_queue::to_queue`). With `=1` the
/// direct queue waits for everything given to the compute queue first, and
/// the next compute part for the send (I3); with `DARNER_Q2_NARROW=layer` a
/// card sync (`kind`) as I3' says. Counted by the caller's place.
#[track_caller]
pub(crate) fn order_for(queue: &ID3D12CommandQueue, kind: SendKind) -> Option<Order> {
    let q = queues()?;
    if queue.as_raw() as usize != q.main {
        return None;
    }
    let order = match ORDER.try_lock() {
        Ok(order) => order,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            STATS[ORDERED].fetch_add(1, Relaxed);
            let waiting = std::time::Instant::now();
            let order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
            if beside_run() {
                cost(C_OTHERS, waiting);
                COST[C_OTHERS_N].fetch_add(1, Relaxed);
            }
            order
        }
    };
    let order = OrderGuard::of(order);
    // `DARNER_FRAME_BESIDE=2`: what is held goes first (it may signal the
    // host fence, or wait for it; reason e).
    if hold::HELD.load(Relaxed) {
        let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: under `ORDER`, as every send.
        unsafe { flush_held(q, &mut state, hold::Reason::Depends) };
    }
    let mut sync = false;
    if overlap() {
        let finished = super::FINISHED.load(std::sync::atomic::Ordering::Acquire);
        let wait = q.state.lock().unwrap_or_else(|e| e.into_inner()).plan.layer_send_as(kind, finished);
        sync = q.narrow.layer && kind == SendKind::CardSync;
        beside::layer_sent(kind == SendKind::CardSync);
        site(std::panic::Location::caller(), wait.is_some());
        if let Some((value, why)) = wait {
            JOINS.fetch_add(1, Relaxed);
            WAITS[Engine::Direct as usize][why as usize].fetch_add(1, Relaxed);
            // SAFETY: our fence, a value given to the compute queue already,
            // and the caller's live direct queue, before its send.
            if let Err(e) = unsafe { queue.Wait(&q.done, value) } {
                super::fail(format_args!("{}: the direct queue could not wait for the compute queue ({e})", named()));
            }
        }
    }
    Some(Order { sync, _order: order })
}

/// What [`order_for`] holds while a send of the layer's own is put on the
/// direct queue: [`ORDER`], and for a card sync with
/// `DARNER_Q2_NARROW=layer` the mark signalled behind it once it is there
/// (I3'), on drop, before [`ORDER`] is let go.
pub(crate) struct Order {
    sync: bool,
    _order: OrderGuard,
}

impl Drop for Order {
    fn drop(&mut self) {
        if !self.sync {
            return;
        }
        let Some(q) = queues() else {
            return;
        };
        let mark = q.state.lock().unwrap_or_else(|e| e.into_inner()).plan.sync_sent();
        // SAFETY: our fence, on the direct queue, behind the send (under
        // `ORDER`, still held: the field is dropped after this).
        if let Err(e) = unsafe { q.main_queue.Signal(&q.mark, mark) } {
            super::fail(format_args!("{}: no mark behind a card sync ({e})", named()));
        }
    }
}

/// The layer's sends to the direct queue by the place they are made from
/// (`super::compute_queue::to_queue`'s caller), with overlap: sends, and of
/// them those that waited for the compute queue; since the last line.
static SITES: Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> = Mutex::new(Vec::new());

fn site(at: &'static std::panic::Location<'static>, waited: bool) {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    match sites.iter_mut().find(|s| s.0 == at) {
        Some(s) => {
            s.1 += 1;
            s.2 += u64::from(waited);
        }
        None => sites.push((at, 1, u64::from(waited))),
    }
}

/// The engine each list of a submission runs on, by its type.
fn engines(lists: &[Option<ID3D12CommandList>]) -> Vec<Engine> {
    lists
        .iter()
        .map(|l| {
            // SAFETY: a plain query of a live list.
            let compute = l.as_ref().is_some_and(|l| unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE);
            if compute { Engine::Compute } else { Engine::Direct }
        })
        .collect()
}

/// The calls of `ExecuteCommandLists` a submission is made of, in order:
/// each a range of its lists and the engine it goes to. `cuts` are where
/// the submission's own calls begin (`DARNER_SUBMIT_SPLIT` parts); each is
/// split further where the engine changes.
pub(crate) fn calls(engines: &[Engine], cuts: &[usize]) -> Vec<(std::ops::Range<usize>, Engine)> {
    let mut out = Vec::new();
    let mut from = 0;
    for to in cuts.iter().copied().chain([engines.len()]) {
        let to = to.clamp(from, engines.len());
        let mut start = from;
        for i in from..to {
            if engines[i] != engines[start] {
                out.push((start..i, engines[start]));
                start = i;
            }
        }
        if start < to {
            out.push((start..to, engines[start]));
        } else if from == to {
            // (An empty call, as before: the direct queue's.)
            out.push((from..to, Engine::Direct));
        }
        from = to;
    }
    out
}

/// What [`send`] needs to know of a submission sent ahead with `=1`
/// (`super::Host::submit`, made where its lists are prepared).
pub(crate) struct Ask {
    number: u64,
    title: Option<u32>,
    layer: bool,
    kinds: u8,
    textures: Vec<usize>,
    /// I3'': the host textures the uploads of its preludes write.
    uploads: Vec<usize>,
    /// S4: by run, what it is to the stretches (empty without them).
    runs: Vec<RunMarks>,
    touches: Option<Arc<Touches>>,
    /// By run: its list (the pointer of its `ID3D12CommandList`) and what
    /// its prelude records (`PRE_` bits, 0: none).
    leads: Vec<(usize, u8)>,
    /// `DARNER_FRAME_BESIDE=check`: what the shadow planner needs of its
    /// runs ([`beside::facts`]).
    beside: Option<Box<beside::Facts>>,
    /// `DARNER_FRAME_BESIDE=2`: its frame and last title list ([`hold::facts`]).
    hold: Option<hold::Facts>,
}

impl Ask {
    /// Submission `number` of the lists `runs`: `compute` as
    /// `super::compute_queue::Ask::new` makes it of them (the title queue's
    /// type, the layer's work, the textures), with `=check` what they touch,
    /// by run its list and what its prelude records, and with
    /// `DARNER_Q2_RANGES=1` the host textures its preludes' uploads write.
    pub(crate) fn new(
        number: u64,
        compute: super::compute_queue::Ask,
        touches: Option<Touches>,
        leads: Vec<(usize, u8)>,
        mut uploads: Vec<usize>,
    ) -> Ask {
        let (title, kept, textures) = compute.into_parts();
        // (Read-backs and depth twins touch textures the lists name, I4.)
        let layer = kept & !(super::compute_queue::KEPT_BACKS | super::compute_queue::KEPT_TWINS) != 0;
        uploads.sort_unstable();
        uploads.dedup();
        uploads.retain(|t| textures.binary_search(t).is_err());
        // (`=check`: a texture an upload writes is one the submission touches.)
        let touches = touches.map(|mut t| {
            if !uploads.is_empty() {
                t.textures.extend_from_slice(&uploads);
                t.textures.sort_unstable();
                t.textures.dedup();
            }
            Arc::new(t)
        });
        Ask { number, title, layer, kinds: kinds_of(kept), textures, uploads, runs: Vec::new(), touches, leads, beside: None, hold: None }
    }

    /// `DARNER_FRAME_BESIDE=2`: its facts for the hold ([`hold::facts`]).
    pub(crate) fn with_hold(mut self, facts: Option<hold::Facts>) -> Ask {
        self.hold = facts;
        self
    }

    /// S4: what each run is to the stretches ([`RunMarks::of`]).
    pub(crate) fn with_runs(mut self, runs: Vec<RunMarks>) -> Ask {
        self.runs = runs;
        self
    }

    /// `DARNER_FRAME_BESIDE=check`: its runs' facts ([`beside::facts`]).
    pub(crate) fn with_beside(mut self, facts: Option<beside::Facts>) -> Ask {
        self.beside = facts.map(Box::new);
        self
    }
}

/// By call of a submission: whether it is one prelude of states alone,
/// right before a call of the compute queue that begins with that prelude's
/// own list (I1'). `leads` as [`Ask::new`] has them.
fn side_calls(calls: &[(std::ops::Range<usize>, Engine)], lists: &[Option<ID3D12CommandList>], leads: &[(usize, u8)]) -> Vec<bool> {
    let raw = |i: usize| lists.get(i).and_then(Option::as_ref).map(|l| l.as_raw() as usize);
    calls
        .iter()
        .enumerate()
        .map(|(i, (range, engine))| {
            if *engine != Engine::Direct || range.len() != 1 || calls.get(i + 1).is_none_or(|c| c.1 != Engine::Compute) {
                return false;
            }
            let (Some(at), Some(next)) = (raw(range.start), raw(range.start + 1)) else {
                return false;
            };
            // Not a run's own list, and the next list's prelude, of states alone.
            !leads.iter().any(|l| l.0 == at)
                && leads.iter().any(|l| l.0 == next)
                && leads.iter().filter(|l| l.0 == next).all(|l| states_alone(l.1))
        })
        .collect()
}

/// What led compute submissions (a direct first call), by list, for the
/// line: preludes of states alone (all nameable in a compute list, or not),
/// preludes with more (and by what: twin copies, uploads, detiles, table
/// copies, other barriers), title direct lists, lists of the layer's own.
const L_SUBMISSIONS: usize = 0;
const L_STATES_LEGAL: usize = 1;
const L_STATES: usize = 2;
const L_MORE: usize = 3;
const L_TITLE: usize = 4;
const L_LAYER: usize = 5;
const L_TWINS: usize = 6;
const L_UPLOADS: usize = 7;
const L_DETILES: usize = 8;
const L_COPIES: usize = 9;
const L_OTHER: usize = 10;
const LEADS: usize = 11;
static LEAD: [AtomicU64; LEADS] = [const { AtomicU64::new(0) }; LEADS];

fn count_lead(range: std::ops::Range<usize>, lists: &[Option<ID3D12CommandList>], leads: &[(usize, u8)]) {
    let raw = |i: usize| lists.get(i).and_then(Option::as_ref).map(|l| l.as_raw() as usize);
    let mut seen = [false; LEADS];
    seen[L_SUBMISSIONS] = true;
    for i in range {
        let Some(at) = raw(i) else {
            continue;
        };
        if leads.iter().any(|l| l.0 == at) {
            seen[L_TITLE] = true;
            continue;
        }
        let kind = raw(i + 1).and_then(|next| leads.iter().find(|l| l.0 == next && l.1 != 0)).map(|l| l.1);
        match kind {
            Some(kind) if states_alone(kind) => seen[if kind & PRE_LEGAL != 0 { L_STATES_LEGAL } else { L_STATES }] = true,
            Some(kind) => {
                seen[L_MORE] = true;
                for (bit, at) in
                    [(PRE_TWINS, L_TWINS), (PRE_UPLOADS, L_UPLOADS), (PRE_DETILES, L_DETILES), (PRE_COPIES, L_COPIES), (PRE_OTHER, L_OTHER)]
                {
                    seen[at] |= kind & bit != 0;
                }
            }
            None => seen[L_LAYER] = true,
        }
    }
    for (count, seen) in LEAD.iter().zip(seen) {
        if seen {
            count.fetch_add(1, Relaxed);
        }
    }
}

/// `DARNER_STRETCH_QUEUE` (S4 in the module's notes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StretchMode {
    Off,
    /// `1`: stretches of the title's direct lists run on the compute queue.
    On,
    /// `check`: as `1`, with what may run at once looked at ([`stretch_pairs`]).
    Check,
}

/// `DARNER_STRETCH_QUEUE=1|check` (with `DARNER_ASYNC_QUEUE=1|check` and
/// `DARNER_Q2_RANGES=1`; off by default).
pub(crate) fn stretch_mode() -> StretchMode {
    static MODE: OnceLock<StretchMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = match std::env::var("DARNER_STRETCH_QUEUE").as_deref().map(str::trim) {
            Ok("1") => StretchMode::On,
            Ok("check") => StretchMode::Check,
            _ => StretchMode::Off,
        };
        if asked != StretchMode::Off && !ranges() {
            tracing::warn!(
                "DARNER_STRETCH_QUEUE is left off: it needs DARNER_ASYNC_QUEUE=1 (or =check) and DARNER_Q2_RANGES=1 (the layer's \
                 work behind a stretch would wait for all of the compute queue)"
            );
            return StretchMode::Off;
        }
        if asked != StretchMode::Off {
            tracing::info!(
                least = stretch_least(),
                "DARNER_STRETCH_QUEUE: runs of at least {} dispatches in the title's direct lists record as compute lists and run \
                 on the compute queue; direct work after one in its submission runs beside it up to a title barrier that is not a \
                 transition of a texture, or a texture both name (S4)",
                stretch_least()
            );
        }
        asked
    })
}

/// `DARNER_FRAME_BESIDE=1` (T2c, with `DARNER_ASYNC_QUEUE=1`,
/// `DARNER_Q2_RANGES=1` and `DARNER_STRETCH_QUEUE=1`; off by default; `check`
/// is [`beside`]'s and changes nothing here): a submission whose last call
/// is on the compute queue ends there, with no join of the direct queue (R1);
/// the next direct call, of any later submission, waits on the card for that
/// end. A prelude of compute-legal states alone ahead of a compute host list
/// records as a compute list and runs in the stretch's call (R7).
pub(crate) fn beside_run() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // (`=2` is `=1` with the tail held, [`hold`].)
        if !std::env::var("DARNER_FRAME_BESIDE").is_ok_and(|v| matches!(v.trim(), "1" | "2")) {
            return false;
        }
        let mut missing = Vec::new();
        if mode() != Mode::Overlap {
            missing.push("DARNER_ASYNC_QUEUE=1");
        }
        if !ranges() {
            missing.push("DARNER_Q2_RANGES=1");
        }
        if stretch_mode() != StretchMode::On {
            missing.push("DARNER_STRETCH_QUEUE=1");
        }
        if !missing.is_empty() {
            tracing::warn!("DARNER_FRAME_BESIDE=1 is left off on the card: it needs {}", missing.join(", "));
            return false;
        }
        tracing::info!(
            least = stretch_least(),
            "DARNER_FRAME_BESIDE=1: submissions ending on the compute queue end there (no join); the next direct call waits on \
             the card; legal state preludes of compute lists run on the compute queue; a line every {BESIDE_LINE_FRAMES} frames"
        );
        true
    })
}

/// Frames between two lines of [`beside_presented`].
const BESIDE_LINE_FRAMES: u64 = 2000;

/// With [`beside_run`], since the last line: frames, compute pieces (`Run`s
/// on the compute queue), of them those that followed a compute piece with
/// no direct one between (chained), waits on the card between the queues,
/// submissions that ended on the compute queue without a join, and direct
/// calls that waited for such an end.
static BESIDE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const B_FRAMES: usize = 0;
const B_PIECES: usize = 1;
const B_CHAINED: usize = 2;
const B_CARD_WAITS: usize = 3;
const B_UNJOINED: usize = 4;
const B_CARRIED: usize = 5;

/// The queue of the last `Run` sent (0 none, 1 direct, 2 compute; [`B_CHAINED`]).
static LAST_RUN: AtomicU64 = AtomicU64::new(0);

/// CPU waits for the compute queue ([`wait_compute`]) with [`beside_run`],
/// by the waiting thread's name, since the last line.
static BESIDE_CPU_WAITS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

fn beside_cpu_wait() {
    let name = std::thread::current().name().unwrap_or("(unnamed)").to_owned();
    let mut waits = BESIDE_CPU_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    match waits.iter_mut().find(|(n, _)| *n == name) {
        Some((_, n)) => *n += 1,
        None => waits.push((name, 1)),
    }
}

/// A frame was presented: with [`beside_run`], a line every
/// [`BESIDE_LINE_FRAMES`] frames.
pub(crate) fn beside_presented() {
    if !beside_run() {
        return;
    }
    let frames = BESIDE_STATS[B_FRAMES].fetch_add(1, Relaxed) + 1;
    if frames < BESIDE_LINE_FRAMES {
        return;
    }
    BESIDE_STATS[B_FRAMES].store(0, Relaxed);
    let per = |i: usize| BESIDE_STATS[i].swap(0, Relaxed) as f64 / frames as f64;
    let (pieces, chained, waits, unjoined, carried) = (per(B_PIECES), per(B_CHAINED), per(B_CARD_WAITS), per(B_UNJOINED), per(B_CARRIED));
    let cpu: Vec<(String, u64)> = std::mem::take(&mut *BESIDE_CPU_WAITS.lock().unwrap_or_else(|e| e.into_inner()));
    let cpu_total = cpu.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames as f64;
    let by: Vec<String> = cpu.iter().map(|(name, n)| format!("{name} {:.2}", *n as f64 / frames as f64)).collect();
    tracing::info!(
        "DARNER_FRAME_BESIDE=1, a frame over {frames}: {pieces:.1} pieces on the compute queue ({chained:.1} right behind \
         another), {waits:.1} waits on the card between the queues, {unjoined:.1} submissions ended on the compute queue \
         unjoined, {carried:.1} direct calls waited for such an end; CPU waits for the compute queue {cpu_total:.2} (by thread: \
         {})",
        if by.is_empty() { "none".to_owned() } else { by.join(", ") }
    );
    cost_line(frames);
    hold::line(frames);
}

/// What putting submissions on the queues costs the CPU with `=1`, since
/// the last line ([`cost_line`]), nanoseconds and counts: [`send_overlap`]
/// in all; of it waiting for [`ORDER`]; the planning (from the lists'
/// engines to the plan); `ExecuteCommandLists` calls, their count and the
/// longest; `Signal` calls and their count; `Wait` calls and their count;
/// sends of the layer's own waiting for [`ORDER`] ([`order_for`]) and their
/// count; calls saved by putting runs of one queue in one call, and compute
/// signals left out with them.
/// Then on the line's thread: making the asks of submissions ([`Ask`],
/// with the runs' marks), and waiting for the queue's order to take what
/// goes up to copies in the card's memory (`super::QUEUE_ORDER`); and host
/// lists of submissions sent ahead, and of them those counted against the
/// lists in the air (`super::in_air`).
static COST: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
pub(crate) const C_ASK: usize = 15;
pub(crate) const C_QORDER: usize = 16;
const C_LISTS: usize = 17;
const C_COUNTED: usize = 18;

/// `since` is added to [`COST`] at `at` (with `DARNER_FRAME_BESIDE`).
pub(crate) fn timed(at: usize, since: std::time::Instant) {
    if beside_run() {
        cost(at, since);
    }
}

/// A submission sent ahead with `lists` host lists, `counted` of them
/// against the lists in the air.
pub(crate) fn lists_in_air(lists: usize, counted: usize) {
    if beside_run() {
        COST[C_LISTS].fetch_add(lists as u64, Relaxed);
        COST[C_COUNTED].fetch_add(counted as u64, Relaxed);
    }
}
const C_ALL: usize = 0;
const C_ORDER: usize = 1;
const C_PLAN: usize = 2;
const C_EXEC: usize = 3;
const C_EXECS: usize = 4;
const C_EXEC_MOST: usize = 5;
const C_SIGNAL: usize = 6;
const C_SIGNALS: usize = 7;
const C_WAIT: usize = 8;
const C_WAITS: usize = 9;
const C_OTHERS: usize = 10;
const C_OTHERS_N: usize = 11;
const C_MERGED: usize = 12;
const C_DROPPED: usize = 13;
const C_SUBMISSIONS: usize = 14;

fn cost(at: usize, since: std::time::Instant) {
    COST[at].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
}

/// The line of [`COST`] over `frames` frames, ms a frame.
fn cost_line(frames: u64) {
    let f = frames.max(1) as f64;
    let take = |i: usize| COST[i].swap(0, Relaxed);
    let ms = |i: usize| take(i) as f64 / 1e6 / f;
    let per = |i: usize| take(i) as f64 / f;
    let (all, order, plan, exec) = (ms(C_ALL), ms(C_ORDER), ms(C_PLAN), ms(C_EXEC));
    let (execs, most) = (per(C_EXECS), take(C_EXEC_MOST) as f64 / 1e3);
    let (signal, signals, wait, waits) = (ms(C_SIGNAL), per(C_SIGNALS), ms(C_WAIT), per(C_WAITS));
    let (others, others_n, merged, dropped, subs) = (ms(C_OTHERS), per(C_OTHERS_N), per(C_MERGED), per(C_DROPPED), per(C_SUBMISSIONS));
    let (ask, qorder, in_lists, counted) = (ms(C_ASK), ms(C_QORDER), per(C_LISTS), per(C_COUNTED));
    tracing::info!(
        "DARNER_FRAME_BESIDE, the line's thread a frame over {frames}: {ask:.2} ms making the submissions' asks for the queues, \
         {qorder:.2} ms waiting for the queue's order to take what goes up to copies in the card's memory; host lists sent \
         {in_lists:.1}, {counted:.1} of them counted against the lists in the air (DARNER_LATE_WAIT_LISTS; settles for them on \
         the line \"submissions sent ahead per frame\")"
    );
    tracing::info!(
        "DARNER_FRAME_BESIDE, putting submissions on the queues a frame over {frames}: {all:.2} ms in {subs:.1} submissions \
         (waiting for the order lock {order:.2}, planning {plan:.2}, ExecuteCommandLists {exec:.2} in {execs:.1} calls, the \
         longest {most:.0} us, Signal {signal:.2} in {signals:.1}, Wait {wait:.2} in {waits:.1}); the layer's own sends waited \
         {others:.2} ms for the order lock in {others_n:.1}; {merged:.1} calls saved by putting runs of one queue in one call, \
         {dropped:.1} compute signals left out with them"
    );
}

/// Whether stretches are cut out of the title's direct lists now: asked
/// for, and the title's compute lists record as compute lists.
pub(crate) fn stretches() -> bool {
    stretch_mode() != StretchMode::Off && compute_lists()
}

/// The fewest dispatches a run of compute in a title direct list needs to
/// become a stretch (`DARNER_STRETCH_MIN`, 16: a proxy for its card time,
/// about 25 us a dispatch in the lighting stretch).
pub(crate) fn stretch_least() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DARNER_STRETCH_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16).max(1))
}

/// What a host list is to the stretches (`super::HostList::stretch`): set
/// while it records, cleared at its reset.
#[derive(Default, Debug)]
pub(crate) struct PartMarks {
    /// 0: not a stretch; 1: a stretch; 2: a stretch with a title barrier of
    /// the full kind after its first dispatch ([`PartMarks::full_op`]).
    kind: std::sync::atomic::AtomicU8,
    /// A title barrier of the full kind was recorded into it (direct parts).
    full: std::sync::atomic::AtomicBool,
    /// Dispatches recorded into it as a stretch.
    dispatches: std::sync::atomic::AtomicU32,
    /// A stretch: a full barrier came after its work; the next dispatch
    /// begins a new part.
    split: std::sync::atomic::AtomicBool,
    /// With `DARNER_FRAME_BESIDE` ([`beside`]): the title's draws and
    /// dispatches recorded into it, and whether it goes on a recording begun
    /// in a part before it (a cut, `crate::list`), not a title list of its
    /// own.
    draws: std::sync::atomic::AtomicU32,
    works: std::sync::atomic::AtomicU32,
    continued: std::sync::atomic::AtomicBool,
    /// With `DARNER_Q2_TIES` ([`ties`]): the states it used its textures in,
    /// and what its prelude changes.
    uses: Mutex<ties::Uses>,
}

impl PartMarks {
    /// `DARNER_Q2_TIES`: host texture `key` used in `state` (`changed`: moved
    /// there in the list).
    pub(crate) fn tie_use(&self, key: usize, state: u32, changed: bool) {
        if ties::wanted() {
            self.uses.lock().unwrap_or_else(|e| e.into_inner()).used(key, state, changed);
        }
    }

    /// `DARNER_Q2_TIES`: the prelude of this submission changes the states of
    /// `keys` (`card`: it does steps on the card).
    pub(crate) fn tie_prelude(&self, keys: Vec<usize>, card: bool) {
        if ties::wanted() {
            self.uses.lock().unwrap_or_else(|e| e.into_inner()).prelude(keys, card);
        }
    }

    fn uses(&self) -> MutexGuard<'_, ties::Uses> {
        self.uses.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn dispatch_count(&self) -> u32 {
        self.dispatches.load(Relaxed)
    }

    pub(crate) fn clear(&self) {
        if ties::wanted() {
            self.uses().clear();
        }
        self.kind.store(0, Relaxed);
        self.full.store(false, Relaxed);
        self.dispatches.store(0, Relaxed);
        self.split.store(false, Relaxed);
        self.draws.store(0, Relaxed);
        self.works.store(0, Relaxed);
        self.continued.store(false, Relaxed);
    }

    /// The list is a part after a cut of a recording begun before it.
    pub(crate) fn continues(&self) {
        if beside::counting() || stretches() {
            self.continued.store(true, Relaxed);
        }
    }

    /// It goes on a recording begun in a part before it (with stretches:
    /// the lists in the air count a title list once, `super::late_most`).
    pub(crate) fn continued(&self) -> bool {
        self.continued.load(Relaxed)
    }

    /// A title draw (`compute`: dispatch) is recorded into the list.
    pub(crate) fn worked(&self, compute: bool) {
        if compute { &self.works } else { &self.draws }.fetch_add(1, Relaxed);
    }

    /// Draws, dispatches, and whether it goes on a recording begun before.
    pub(crate) fn work(&self) -> (u32, u32, bool) {
        (self.draws.load(Relaxed), self.works.load(Relaxed), self.continued.load(Relaxed))
    }

    /// The list records a stretch from here on.
    pub(crate) fn begin(&self) {
        self.kind.store(1, Relaxed);
        STRETCH_STATS[S_PARTS].fetch_add(1, Relaxed);
    }

    pub(crate) fn is_stretch(&self) -> bool {
        self.kind.load(Relaxed) != 0
    }

    /// A dispatch recorded into a stretch.
    pub(crate) fn dispatched(&self) {
        self.dispatches.fetch_add(1, Relaxed);
        STRETCH_STATS[S_DISPATCHES].fetch_add(1, Relaxed);
    }

    /// A title barrier of the full kind is recorded into the list: every
    /// later piece of work of the title queue may depend on all before it.
    pub(crate) fn full_op(&self) {
        self.full.store(true, Relaxed);
        if self.is_stretch() && self.dispatches.load(Relaxed) > 0 {
            self.kind.store(2, Relaxed);
            self.split.store(true, Relaxed);
        }
    }

    /// Whether the next dispatch of a stretch begins a new part.
    pub(crate) fn take_split(&self) -> bool {
        let split = self.split.swap(false, Relaxed);
        if split {
            STRETCH_STATS[S_SPLITS].fetch_add(1, Relaxed);
        }
        split
    }

    fn kind(&self) -> u8 {
        self.kind.load(Relaxed)
    }
}

/// What a run of a submission is to the stretches, taken at submission
/// ([`Ask::with_runs`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct RunMarks {
    /// Its list (the pointer of its `ID3D12CommandList`).
    pub(crate) raw: usize,
    /// [`PartMarks`]' kind.
    pub(crate) kind: u8,
    /// A title barrier of the full kind in it.
    pub(crate) full: bool,
    /// The host textures it names, sorted.
    pub(crate) textures: Vec<usize>,
    /// The programs (pipelines) it binds, a few, by name; with
    /// `DARNER_FRAME_BESIDE` only (empty otherwise; [`beside`]).
    pub(crate) programs: Vec<Box<str>>,
    /// With `DARNER_Q2_TIES`: what it and its prelude touch ([`ties`]).
    pub(crate) ties: Option<Arc<ties::ListTouch>>,
}

/// Programs [`RunMarks::of`] keeps of a run.
const PROGRAMS_KEPT: usize = 8;

impl RunMarks {
    pub(crate) fn of(run: &super::HostList, raw: usize) -> RunMarks {
        let mut textures: Vec<usize> = run.states.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect();
        textures.sort_unstable();
        let programs = if beside::on() {
            run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).iter().take(PROGRAMS_KEPT).map(|p| p.as_str().into()).collect()
        } else {
            Vec::new()
        };
        let ties = ties::wanted().then(|| Arc::new(ties::ListTouch::of(run)));
        RunMarks { raw, kind: run.stretch.kind(), full: run.stretch.full.load(Relaxed), textures, programs, ties }
    }
}

/// A call of a submission as the stretches see it ([`Shape::stretch`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CallMarks {
    /// A compute call of stretches (S4).
    pub(crate) stretch: bool,
    /// Of a stretch: a title barrier of the full kind after its first
    /// dispatch. Of a direct call: one anywhere in it, or a list of the
    /// layer's own whose work is not known here.
    pub(crate) full: bool,
    /// The host textures it names (a prelude: those of the run it leads).
    pub(crate) textures: Vec<usize>,
}

/// Counts of the stretches since the last line: parts begun (recording),
/// dispatches in them, splits at a title barrier, and at submission:
/// stretch calls sent; direct calls behind a stretch not waited for that
/// ran beside it, that waited for one (its full barrier, one in the call,
/// a texture both name), submissions joined at their end; with `check`,
/// pairs that may run at once and of them against the rule.
static STRETCH_STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const S_PARTS: usize = 0;
const S_DISPATCHES: usize = 1;
const S_SPLITS: usize = 2;
const S_SENT: usize = 3;
const S_BESIDE: usize = 4;
const S_WAIT_FULL: usize = 5;
const S_WAIT_CALL: usize = 6;
const S_WAIT_TEXTURE: usize = 7;
const S_JOINED: usize = 8;
const S_PAIRS: usize = 9;
const S_BAD: usize = 10;
/// Submissions with a stretch.
const S_SUBMISSIONS: usize = 11;

/// The calls of a submission as the stretches see them: by list, its run
/// (`runs`, by `raw`) or the run it leads (a prelude); any other list is
/// work of the layer's own not known here (full).
fn call_marks(calls: &[(std::ops::Range<usize>, Engine)], raws: &[usize], runs: &[RunMarks]) -> Vec<CallMarks> {
    let run_of = |raw: usize| runs.iter().find(|r| r.raw == raw && raw != 0);
    calls
        .iter()
        .map(|(range, engine)| {
            let mut m = CallMarks { stretch: *engine == Engine::Compute, ..Default::default() };
            for i in range.clone() {
                let raw = raws.get(i).copied().unwrap_or(0);
                match (run_of(raw), raws.get(i + 1).and_then(|&n| run_of(n))) {
                    (Some(r), _) => {
                        if *engine == Engine::Compute {
                            m.stretch &= r.kind != 0;
                            m.full |= r.kind == 2;
                        } else {
                            m.full |= r.full;
                        }
                        m.textures.extend_from_slice(&r.textures);
                    }
                    (None, Some(next)) if *engine == Engine::Direct => m.textures.extend_from_slice(&next.textures),
                    // (R7, `DARNER_FRAME_BESIDE=1`: a prelude of legal states
                    // recorded as a compute list, leading its run.)
                    (None, Some(next)) if beside_run() => m.textures.extend_from_slice(&next.textures),
                    _ => {
                        m.stretch = false;
                        m.full = true;
                    }
                }
            }
            m.textures.sort_unstable();
            m.textures.dedup();
            m
        })
        .collect()
}

/// Where a submission's calls are cut further for the stretches: after a
/// stretch list with a full barrier followed by more compute lists, and
/// around every list of the layer's own (so the direct lists beside them
/// need not wait for what those do): `cuts` with these added, sorted.
fn stretch_cuts(engines: &[Engine], raws: &[usize], runs: &[RunMarks], cuts: &[usize]) -> Vec<usize> {
    let run_of = |raw: usize| runs.iter().find(|r| r.raw == raw && raw != 0);
    let mut out = cuts.to_vec();
    for i in 0..raws.len() {
        let raw = raws[i];
        let is_run = run_of(raw).is_some();
        let leads = raws.get(i + 1).is_some_and(|&n| run_of(n).is_some());
        if !is_run && !leads && engines[i] == Engine::Direct {
            out.push(i);
            out.push(i + 1);
        }
        if run_of(raw).is_some_and(|r| r.kind == 2) && engines.get(i + 1) == Some(&Engine::Compute) {
            out.push(i + 1);
        }
    }
    out.retain(|&c| c > 0 && c < raws.len());
    out.sort_unstable();
    out.dedup();
    out
}

/// `check`: in the ops of a planned submission, the pairs of a stretch
/// call and a later direct call of it that may run at once (no wait of the
/// direct queue for the stretch's signal between them), and of them those
/// the rule (S4) does not allow: a full barrier on either side, a texture
/// both name. `marks` by call, in the order of the `Run` ops.
pub(crate) fn stretch_pairs(ops: &[Op], marks: &[CallMarks]) -> (u64, u64) {
    let (mut pairs, mut bad) = (0, 0);
    // Stretches run: (the compute signal behind them, their marks).
    let mut open: Vec<(u64, &CallMarks)> = Vec::new();
    let mut waited = 0u64;
    let mut call = 0usize;
    let mut last_stretch: Option<&CallMarks> = None;
    for op in ops {
        match op {
            Op::Run(_, engine) => {
                let m = marks.get(call);
                call += 1;
                match (engine, m) {
                    (Engine::Compute, Some(m)) if m.stretch => last_stretch = Some(m),
                    (Engine::Direct, Some(m)) => {
                        for (seq, s) in &open {
                            if *seq > waited {
                                pairs += 1;
                                if s.full || m.full || meets_sorted(&s.textures, &m.textures) {
                                    bad += 1;
                                }
                            }
                        }
                    }
                    _ => last_stretch = None,
                }
            }
            Op::SignalCompute(seq) => {
                if let Some(s) = last_stretch.take() {
                    open.push((*seq, s));
                }
            }
            Op::DirectWaits(seq, _) => waited = waited.max(*seq),
            _ => {}
        }
    }
    (pairs, bad)
}

/// Whether two sorted lists share an element.
fn meets_sorted(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

/// Flights in the air a title wait was passed for (I2).
#[derive(Default, Debug)]
pub(crate) struct Passed {
    /// The flights themselves.
    pub(crate) flights: Vec<u64>,
    /// The last flight of a run from the first in the air, every one of
    /// which may write it (0: none).
    pub(crate) through: u64,
}

/// What was passed since the next submission took it.
static PASSED: Mutex<Passed> = Mutex::new(Passed { flights: Vec::new(), through: 0 });

/// A title wait was passed on the CPU because flight `number`, in the air,
/// writes the value it waits for (`super::late_met_known`).
pub(crate) fn passed(number: u64) {
    if !overlap() {
        return;
    }
    let mut passed = PASSED.lock().unwrap_or_else(|e| e.into_inner());
    if !passed.flights.contains(&number) {
        passed.flights.push(number);
    }
}

/// A title wait was passed on the CPU because a fence it waits for is
/// signalled behind flight `number` and every flight in the air before it
/// (`super::late_fence_known`): which of them signals it is not known.
pub(crate) fn passed_through(number: u64) {
    if !overlap() {
        return;
    }
    let mut passed = PASSED.lock().unwrap_or_else(|e| e.into_inner());
    passed.through = passed.through.max(number);
}

/// Waits between the queues by queue that waits (the direct, the compute,
/// the side queue) and [`Why`], since the last line (`=1`).
static WAITS: [[AtomicU64; WHYS]; 3] = [const { [const { AtomicU64::new(0) }; WHYS] }; 3];
const SIDE: usize = 2;
/// Submissions sent with `=1`, and the parts sent to each queue (the
/// direct, the compute, the side queue).
static SENT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Sends a submission: `lists`, a call of `ExecuteCommandLists` from each
/// of `cuts` on, and `value` signalled on the host fence `fence` behind
/// them on the direct queue `main`. Without compute lists among them this
/// is what the caller did before. With some (`=serial`): each run of lists
/// of one type goes to its queue, in order, each behind a wait on the card
/// for everything the other queue was given before it; the direct queue
/// waits for the last compute part, and signals `value` behind it. With
/// `=1`: as [`Planner::plan`] says; `ask` as [`Ask::new`] made it, `None`
/// for a submission the caller waits for (synchronous: its end is waited
/// for on the direct queue too, I8).
///
/// # Safety
/// Closed lists; `fence` is the host fence and `value` the next value given
/// for it, sent in that order.
pub(crate) unsafe fn send(
    main: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    lists: &[Option<ID3D12CommandList>],
    cuts: &[usize],
    ask: Option<&Ask>,
) -> windows::core::Result<()> {
    if overlap()
        && let Some(q) = queues()
    {
        // SAFETY: as the caller says.
        return unsafe { send_overlap(q, main, fence, value, lists, cuts, ask) };
    }
    let plain = |queue: &ID3D12CommandQueue| {
        let mut from = 0;
        for to in cuts.iter().copied().chain([lists.len()]) {
            // Every send through a queue runs the pre-send work first (#190).
            super::before_send(queue);
            // SAFETY: the caller's closed lists.
            unsafe { queue.ExecuteCommandLists(&lists[from..to]) };
            from = to;
        }
        // SAFETY: the caller's fence and value.
        unsafe { queue.Signal(fence, value) }
    };
    let Some(q) = queues() else {
        return plain(main);
    };
    // Nothing else of the layer's goes to the direct queue until the
    // whole submission is on the queues (one with direct lists alone too:
    // nothing of it may land between the parts of another).
    let _order = OrderGuard::lock();
    let engines = engines(lists);
    if !engines.contains(&Engine::Compute) {
        return plain(main);
    }
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    STATS[SUBMISSIONS].fetch_add(1, Relaxed);
    let mut on = Engine::Direct;
    for (range, engine) in calls(&engines, cuts) {
        if engine != on {
            // SAFETY: our fences and queues.
            unsafe {
                match engine {
                    Engine::Compute => {
                        state.marks += 1;
                        main.Signal(&q.mark, state.marks)?;
                        q.compute.Wait(&q.mark, state.marks)?;
                        STATS[WAIT_COMPUTE].fetch_add(1, Relaxed);
                    }
                    Engine::Direct => {
                        state.done += 1;
                        q.compute.Signal(&q.done, state.done)?;
                        main.Wait(&q.done, state.done)?;
                        STATS[WAIT_DIRECT].fetch_add(1, Relaxed);
                    }
                }
            }
            on = engine;
        }
        let queue = match engine {
            Engine::Direct => main,
            Engine::Compute => &q.compute,
        };
        STATS[if engine == Engine::Compute { COMPUTE_SENT } else { DIRECT_SENT }].fetch_add(range.len() as u64, Relaxed);
        super::before_send(queue);
        // SAFETY: the caller's closed lists, each on a queue of its type.
        unsafe { queue.ExecuteCommandLists(&lists[range]) };
    }
    if on == Engine::Compute {
        // It ended on the compute queue: its value there (S2), and the
        // direct queue behind it with the host fence's value, as before.
        STATS[ENDED].fetch_add(1, Relaxed);
        STATS[WAIT_DIRECT].fetch_add(1, Relaxed);
        state.book.ended_on_compute(value);
        // SAFETY: our fence and queues.
        unsafe {
            q.compute.Signal(&q.ended, value)?;
            main.Wait(&q.ended, value)?;
        }
    }
    // SAFETY: the caller's fence and value.
    unsafe { main.Signal(fence, value) }
}

/// The side queue and its fence (I1'; planned only when it was made).
fn side_queue(q: &Queues) -> (&ID3D12CommandQueue, &ID3D12Fence) {
    match &q.side {
        Some((side, fence)) => (side, fence),
        None => super::fail(format_args!("{}: a prelude was planned on a side queue that was not made", named())),
    }
}

/// [`send`] with `=1`.
///
/// # Safety
/// As [`send`].
unsafe fn send_overlap(
    q: &Queues,
    main: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    lists: &[Option<ID3D12CommandList>],
    cuts: &[usize],
    ask: Option<&Ask>,
) -> windows::core::Result<()> {
    let began = std::time::Instant::now();
    // One submission at a time, and no send of the layer's in between
    // ([`order_for`]): the plan is the order on the queues.
    let _order = OrderGuard::lock();
    let timed = beside_run();
    if timed {
        cost(C_ORDER, began);
        COST[C_SUBMISSIONS].fetch_add(1, Relaxed);
    }
    let planning = std::time::Instant::now();
    let engines = engines(lists);
    // S4: with stretches among the lists, cut further where they need it and
    // see what each call is to them.
    let runs = ask.map_or(&[][..], |a| &a.runs[..]);
    let stretched = !runs.is_empty() && runs.iter().any(|r| r.kind != 0);
    // `DARNER_Q2_TIES`: what each call touches, by its lists (with `=1` the
    // layer's own lists cut out as with stretches: they touch everything).
    let tied = ties::wanted() && !runs.is_empty();
    let cut = stretched || (tied && ties::mode() == ties::Ties::On);
    let raws: Vec<usize> = if stretched || beside::on() || tied {
        lists.iter().map(|l| l.as_ref().map_or(0, |l| l.as_raw() as usize)).collect()
    } else {
        Vec::new()
    };
    let more_cuts = if cut { stretch_cuts(&engines, &raws, runs, cuts) } else { Vec::new() };
    let calls = calls(&engines, if cut { &more_cuts } else { cuts });
    let marks = if stretched { call_marks(&calls, &raws, runs) } else { Vec::new() };
    let touches = if tied { ties::calls(&calls, &raws, runs) } else { Vec::new() };
    let finished = super::FINISHED.load(std::sync::atomic::Ordering::Acquire);
    let passed: Passed = std::mem::take(&mut *PASSED.lock().unwrap_or_else(|e| e.into_inner()));
    let compute = engines.contains(&Engine::Compute);
    let leads = ask.map_or(&[][..], |a| &a.leads[..]);
    if compute && calls.first().is_some_and(|c| c.1 == Engine::Direct) {
        count_lead(calls[0].0.clone(), lists, leads);
    }
    let side = if q.narrow.prelude && compute { side_calls(&calls, lists, leads) } else { Vec::new() };
    let shape = match ask {
        Some(a) => Shape {
            number: a.number,
            title: a.title,
            layer: a.layer,
            kinds: a.kinds,
            sync: false,
            textures: &a.textures,
            uploads: &a.uploads,
            side: &side,
            stretch: &marks,
            ties: &touches,
        },
        None => Shape {
            number: 0,
            title: None,
            layer: true,
            kinds: K_OURS,
            sync: true,
            textures: &[],
            uploads: &[],
            side: &[],
            stretch: &[],
            ties: &[],
        },
    };
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    // `DARNER_FRAME_BESIDE=2`: what to do with it beside the tail held.
    let mut decision = hold::Decision::Plain;
    if hold::on() {
        if state.fence.is_none() {
            state.fence = Some(fence.clone());
        }
        let now = std::time::Instant::now();
        if state.hold.expired(now, hold::hold_ms()) {
            // SAFETY: under `ORDER`.
            unsafe { flush_held(q, &mut state, hold::Reason::Timeout) };
        }
        let incoming = hold::Incoming {
            facts: ask.and_then(|a| a.hold),
            direct_only: calls.iter().all(|c| c.1 == Engine::Direct) && side.iter().all(|s| !s),
        };
        let split = hold::held_split();
        decision = state.hold.decide(incoming, split, hold::serial());
        while let hold::Decision::Release(reason) = decision {
            // SAFETY: under `ORDER`.
            unsafe { flush_held(q, &mut state, reason) };
            decision = state.hold.decide(incoming, split, hold::serial());
        }
        if decision == hold::Decision::Ahead {
            // What of the tail can go first: the direct pieces whose wait for
            // the compute queue has completed, and what follows them.
            // SAFETY: a plain query.
            let completed = unsafe { q.done.GetCompletedValue() };
            let (out, pieces) = state.hold.slot_in(completed);
            hold::count(hold::H_SLOTTED, pieces);
            hold::count(hold::H_HELD, pieces);
            // SAFETY: under `ORDER`, in the held order.
            unsafe { put_ready(q, fence, &mut state.given, out, completed)? };
            hold::count(hold::H_UNSENT, state.hold.len() as u64);
        }
    }
    let planned = if decision == hold::Decision::Ahead {
        // Planned against what is on the direct queue: its held waits are
        // not there yet, and it does not come after the tail's compute end.
        let st = &mut *state;
        let plan = &mut st.plan;
        let (d_waited, carried) = (plan.d_waited, plan.carried.take());
        plan.d_waited = st.given.d_waited;
        let planned = plan.plan(&calls, value, &shape, finished, &passed);
        plan.d_waited = plan.d_waited.max(d_waited);
        plan.carried = carried.or(plan.carried.take());
        // A wait for a compute value not sent yet would stand before held
        // pieces it may need: everything goes first (e).
        let given = state.given;
        let unsent = planned.ops.iter().any(|op| is_side(op) || matches!(*op, Op::DirectWaits(v, _) if v > given.compute));
        if unsent {
            // SAFETY: under `ORDER`.
            unsafe { flush_held(q, &mut state, hold::Reason::Depends) };
            decision = hold::Decision::Plain;
            // (The tail's end it did not wait for: as without the hold.)
            if let Some(end) = carried.filter(|e| e.value > state.given.d_waited) {
                // SAFETY: our fence, a value given to the compute queue.
                unsafe { main.Wait(&q.done, end.value)? };
                state.given.d_waited = end.value;
            }
        } else {
            hold::count(hold::H_AHEAD, 1);
            let from = state.hold.since_compute();
            if planned.ops.iter().any(|op| matches!(*op, Op::DirectWaits(v, _) if v > from)) {
                hold::count(hold::H_AHEAD_WAITED, 1);
            }
        }
        planned
    } else {
        state.plan.plan(&calls, value, &shape, finished, &passed)
    };
    if decision == hold::Decision::Tail && planned.ops.iter().any(is_side) {
        // (A side queue's part is not held apart: not as a tail.)
        // SAFETY: under `ORDER`.
        unsafe { flush_held(q, &mut state, hold::Reason::Depends) };
        decision = hold::Decision::Plain;
    }
    if decision == hold::Decision::Tail && !state.hold.active() {
        let now = std::time::Instant::now();
        let frame = ask.and_then(|a| a.hold).map_or(0, |f| f.frame);
        let compute = state.given.compute;
        state.hold.begin(frame, now, compute);
        hold::HELD.store(true, Relaxed);
        hold::count(hold::H_TAILS, 1);
        hold::armed(now);
    }
    if timed {
        cost(C_PLAN, planning);
    }
    if stretched && stretch_mode() == StretchMode::Check {
        let (pairs, bad) = stretch_pairs(&planned.ops, &marks);
        STRETCH_STATS[S_PAIRS].fetch_add(pairs, Relaxed);
        if bad > 0 && STRETCH_STATS[S_BAD].fetch_add(bad, Relaxed) == 0 {
            tracing::warn!(
                number = shape.number,
                value,
                "DARNER_STRETCH_QUEUE=check: a stretch and a direct call of a submission may run at once against S4 (logged once; \
                 counted on the line)"
            );
        }
    }
    SENT[0].fetch_add(1, Relaxed);
    if compute {
        STATS[SUBMISSIONS].fetch_add(1, Relaxed);
        if planned.end.engine == Engine::Compute {
            STATS[ENDED].fetch_add(1, Relaxed);
        }
    }
    if checking()
        && let Some(touches) = ask.and_then(|a| a.touches.clone())
    {
        state.check.add(
            Seen {
                number: shape.number,
                value,
                parts: planned.parts.clone(),
                touches,
                narrowed: planned.narrowed,
                layer: shape.layer,
            },
            finished,
        );
    }
    // `DARNER_FRAME_BESIDE=check`: the shadow planner, on copies of what
    // was planned (nothing sent changes), with the parts timed so far.
    if beside::on() {
        if let Some(stamps) = &q.stamps {
            state.ring.collect(stamps);
        }
        let timed = std::mem::take(&mut state.ring.timed);
        let own;
        let call_marks_seen = if stretched {
            &marks[..]
        } else {
            own = call_marks(&calls, &raws, runs);
            &own[..]
        };
        beside::submitted(beside::Sent {
            value,
            ask,
            sync: ask.is_none(),
            calls: &calls,
            marks: call_marks_seen,
            raws: &raws,
            ops: &planned.ops,
            parts: &planned.parts,
            timed,
            hz: stamp_hz(q),
            qpc: pc_now(),
            clock: direct_clock(q),
        });
    }
    let State { ring, hold: held, given, call, .. } = &mut *state;
    let ops = &planned.ops;
    let mut run_at = 0usize;
    let mut i = 0usize;
    while i < ops.len() {
        let op = &ops[i];
        if beside_run() && op.waits() {
            BESIDE_STATS[B_CARD_WAITS].fetch_add(1, Relaxed);
        }
        let &Op::Run(ref range, engine) = op else {
            // `=2`: a tail's direct ops, and its compute ops behind a held one
            // or waiting for one, are held; one sent ahead signals the host
            // fence behind the tail (the values in the order sent).
            let hold_it = match decision {
                hold::Decision::Tail => {
                    side_of(op) == hold::Side::Direct
                        || held.holds_compute()
                        || matches!(*op, Op::ComputeWaitsMark(m, _) if m > given.mark)
                        || matches!(*op, Op::ComputeWaitsHost(v, _) if v > given.host)
                }
                hold::Decision::Ahead => matches!(op, Op::SignalHost(_)),
                _ => false,
            };
            if hold_it {
                let waits = if let Op::DirectWaits(v, _) = *op { v } else { 0 };
                held.push(hold::Item { side: side_of(op), waits, piece: false, what: Held::Op(op.clone()) });
            } else {
                // SAFETY: the caller's closed lists; our fences and queues;
                // each wait for a value signalled before it.
                unsafe { put_op(q, main, fence, lists, op, given)? };
            }
            i += 1;
            continue;
        };
        // The runs of this queue that follow with nothing between (a compute
        // signal no op of this submission waits for left out: a later one
        // covers it) go in one call, but not across a call of the title's
        // (with `DARNER_FRAME_BESIDE`).
        let (mut last, mut end) = (i, range.end);
        while beside_run() {
            let mut k = last + 1;
            if engine == Engine::Compute
                && let Some(&Op::SignalCompute(s)) = ops.get(k)
                && !ops[k + 1..].iter().any(|o| matches!(*o, Op::DirectWaits(v, _) | Op::SideWaitsCompute(v, _) if v == s))
            {
                k += 1;
            }
            match ops.get(k) {
                Some(&Op::Run(ref r, e)) if e == engine && r.start == end && !cuts.contains(&r.start) => {
                    if k > last + 1 {
                        COST[C_DROPPED].fetch_add(1, Relaxed);
                    }
                    COST[C_MERGED].fetch_add(1, Relaxed);
                    (last, end) = (k, r.end);
                }
                _ => break,
            }
        }
        call.clear();
        let mut stamped = false;
        for o in &ops[i..=last] {
            let Op::Run(r, _) = o else { continue };
            if beside_run() {
                let was = LAST_RUN.swap(1 + engine as u64, Relaxed);
                if engine == Engine::Compute {
                    BESIDE_STATS[B_PIECES].fetch_add(1, Relaxed);
                    if was == 1 + Engine::Compute as u64 {
                        BESIDE_STATS[B_CHAINED].fetch_add(1, Relaxed);
                    }
                }
            }
            if compute {
                STATS[if engine == Engine::Compute { COMPUTE_SENT } else { DIRECT_SENT }].fetch_add(r.len() as u64, Relaxed);
            }
            SENT[1 + engine as usize].fetch_add(1, Relaxed);
            let at = planned.parts.get(run_at).map_or(0, |p| p.at);
            run_at += 1;
            match q.stamps.as_ref().and_then(|s| ring.take(s, engine, value, at)) {
                Some((b, e)) => {
                    if !stamped {
                        stamped = true;
                        call.extend_from_slice(&lists[range.start..r.start]);
                    }
                    call.push(Some(b));
                    call.extend_from_slice(&lists[r.clone()]);
                    call.push(Some(e));
                }
                None if stamped => call.extend_from_slice(&lists[r.clone()]),
                None => {}
            }
        }
        let these: &[Option<ID3D12CommandList>] = if stamped { &call[..] } else { &lists[range.start..end] };
        let hold_it = decision == hold::Decision::Tail && (engine == Engine::Direct || held.holds_compute());
        if hold_it {
            let side = if engine == Engine::Direct { hold::Side::Direct } else { hold::Side::Compute };
            held.push(hold::Item { side, waits: 0, piece: true, what: Held::Run(engine, these.to_vec()) });
        } else {
            let queue = match engine {
                Engine::Direct => main,
                Engine::Compute => &q.compute,
            };
            // SAFETY: the caller's closed lists, each on a queue of its type.
            unsafe { put_run(queue, these) };
        }
        i = last + 1;
    }
    // A tail's direct pieces with no wait left to meet go on at once (the
    // direct queue does not stand on them), and its compute pieces behind
    // them: only what waits for the compute queue stays held.
    if decision == hold::Decision::Tail {
        // SAFETY: a plain query.
        let completed = unsafe { q.done.GetCompletedValue() };
        let (out, _) = held.slot_in(completed);
        // SAFETY: under `ORDER`, in the held order.
        unsafe { put_ready(q, fence, given, out, completed)? };
        // (The hold's thread waits for what the front now waits for.)
        hold::wake();
    }
    if timed {
        cost(C_ALL, began);
    }
    Ok(())
}

/// Puts `lists` on `queue` in one call (timed with `=1`).
///
/// # Safety
/// Closed lists of the queue's type.
unsafe fn put_run(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    // Every send through a queue runs the pre-send work first (#190).
    super::before_send(queue);
    let began = std::time::Instant::now();
    // SAFETY: as the caller says.
    unsafe { queue.ExecuteCommandLists(lists) };
    if beside_run() {
        let ns = began.elapsed().as_nanos() as u64;
        COST[C_EXEC].fetch_add(ns, Relaxed);
        COST[C_EXECS].fetch_add(1, Relaxed);
        COST[C_EXEC_MOST].fetch_max(ns, Relaxed);
    }
}

/// Puts an op of the plan on its queue (`lists`: the submission's, for a
/// side queue's run); `given` follows what was put there.
///
/// # Safety
/// As [`send`]: `fence` the host fence; each wait for a value signalled
/// before it.
unsafe fn put_op(
    q: &Queues,
    main: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    lists: &[Option<ID3D12CommandList>],
    op: &Op,
    given: &mut Given,
) -> windows::core::Result<()> {
    let began = std::time::Instant::now();
    // SAFETY: as the caller says.
    unsafe {
        match *op {
            Op::Run(ref range, engine) => {
                put_run(if engine == Engine::Direct { main } else { &q.compute }, &lists[range.clone()]);
                return Ok(());
            }
            Op::SignalCompute(s) => q.compute.Signal(&q.done, s)?,
            Op::Mark(m) => main.Signal(&q.mark, m)?,
            Op::SignalHost(v) => main.Signal(fence, v)?,
            Op::DirectWaits(s, why) => {
                WAITS[Engine::Direct as usize][why as usize].fetch_add(1, Relaxed);
                if hold::on() {
                    hold::count(hold::H_DWAITS, 1);
                }
                if free() >= 1 {
                    return Ok(());
                }
                main.Wait(&q.done, s)?;
            }
            Op::ComputeWaitsHost(v, why) => {
                WAITS[Engine::Compute as usize][why as usize].fetch_add(1, Relaxed);
                if free() >= 2 {
                    return Ok(());
                }
                q.compute.Wait(fence, v)?;
            }
            Op::ComputeWaitsMark(m, why) => {
                WAITS[Engine::Compute as usize][why as usize].fetch_add(1, Relaxed);
                if free() >= 2 {
                    return Ok(());
                }
                q.compute.Wait(&q.mark, m)?;
            }
            Op::RunSide(ref range) => {
                let (side, _) = side_queue(q);
                // (Only in a submission with compute lists.)
                STATS[DIRECT_SENT].fetch_add(range.len() as u64, Relaxed);
                SENT[1 + SIDE].fetch_add(1, Relaxed);
                put_run(side, &lists[range.clone()]);
                return Ok(());
            }
            Op::SignalSide(k) => {
                let (side, fence) = side_queue(q);
                side.Signal(fence, k)?;
            }
            Op::SideWaitsHost(v, why) => {
                WAITS[SIDE][why as usize].fetch_add(1, Relaxed);
                side_queue(q).0.Wait(fence, v)?;
            }
            Op::SideWaitsCompute(s, why) => {
                WAITS[SIDE][why as usize].fetch_add(1, Relaxed);
                side_queue(q).0.Wait(&q.done, s)?;
            }
            Op::SideWaitsMark(m, why) => {
                WAITS[SIDE][why as usize].fetch_add(1, Relaxed);
                side_queue(q).0.Wait(&q.mark, m)?;
            }
            Op::ComputeWaitsSide(k, why) => {
                WAITS[Engine::Compute as usize][why as usize].fetch_add(1, Relaxed);
                q.compute.Wait(side_queue(q).1, k)?;
            }
        }
    }
    given.saw(op);
    if beside_run() {
        let (ns, n) = if op.waits() { (C_WAIT, C_WAITS) } else { (C_SIGNAL, C_SIGNALS) };
        cost(ns, began);
        COST[n].fetch_add(1, Relaxed);
    }
    Ok(())
}

/// Puts a held item on its queue, in its place among what was held.
///
/// # Safety
/// Under [`ORDER`], in the held order; `fence` the host fence.
unsafe fn put_held(q: &Queues, fence: &ID3D12Fence, given: &mut Given, held: Held) -> windows::core::Result<()> {
    // SAFETY: as the caller says; the lists were closed when held, and are
    // not reset before their flight lands, which is after this.
    unsafe {
        match held {
            Held::Run(engine, lists) => {
                put_run(if engine == Engine::Direct { &q.main_queue } else { &q.compute }, &lists);
                Ok(())
            }
            Held::Op(op) => put_op(q, &q.main_queue, fence, &[], &op, given),
            Held::Signal(other, value) => q.main_queue.Signal(&other, value),
        }
    }
}

/// `DARNER_FRAME_BESIDE=2`: everything held goes on the queues, in order,
/// for `reason`; the tail ends.
///
/// # Safety
/// Under [`ORDER`].
unsafe fn flush_held(q: &Queues, state: &mut State, reason: hold::Reason) {
    if !state.hold.active() {
        return;
    }
    let (items, pieces, held) = state.hold.drain(std::time::Instant::now());
    hold::HELD.store(false, Relaxed);
    hold::disarmed();
    hold::released(reason);
    hold::count(hold::H_HELD, pieces);
    hold::count(hold::H_ENDED, 1);
    hold::count(hold::H_HELD_US, held.map_or(0, |d| d.as_micros() as u64));
    let Some(fence) = state.fence.clone() else {
        super::fail(format_args!("DARNER_FRAME_BESIDE=2: a tail was held before the host fence was known"));
    };
    // (Waits on the card only where the compute is not done yet.)
    // SAFETY: a plain query; then as the caller says.
    let completed = unsafe { q.done.GetCompletedValue() };
    if let Err(e) = unsafe { put_ready(q, &fence, &mut state.given, items, completed) } {
        super::fail(format_args!("DARNER_FRAME_BESIDE=2: a held piece could not be put on its queue ({e})"));
    }
}

/// `DARNER_FRAME_BESIDE=2`: what is held goes on the queues now, for
/// `reason` (nothing held: nothing to do). Left to the hold's timer on a
/// thread that holds [`ORDER`] already.
pub(crate) fn release(reason: hold::Reason) {
    if !hold::HELD.load(Relaxed) || ORDERED_HERE.get() {
        return;
    }
    let Some(q) = queues() else {
        return;
    };
    let _order = OrderGuard::lock();
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: under `ORDER`.
    unsafe { flush_held(q, &mut state, reason) };
}

/// Whether the thread is the one that lands flights: it waits for every
/// flight in turn and holds nobody up (a held flight lands later; the
/// timeout lets it go), so its waits release nothing.
fn lands_flights() -> bool {
    std::thread::current().name() == Some("darner-relay")
}

/// `DARNER_FRAME_BESIDE=2`: a thread is about to wait on the CPU for the
/// host fence to reach `value`: what is held goes first if that value is
/// not on the queue yet (reason b).
pub(crate) fn release_for_value(value: u64) {
    if !hold::HELD.load(Relaxed) || ORDERED_HERE.get() || lands_flights() {
        return;
    }
    let Some(q) = queues() else {
        return;
    };
    let _order = OrderGuard::lock();
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    if value > state.given.host {
        // SAFETY: under `ORDER`.
        unsafe { flush_held(q, &mut state, hold::Reason::Waiter) };
    }
}

/// `DARNER_FRAME_BESIDE=2`: a thread is about to wait on the CPU for
/// something the held tail may hold back (flights landed, a title fence):
/// what is held goes first (reason b).
pub(crate) fn release_waiter() {
    if !lands_flights() {
        release(hold::Reason::Waiter);
    }
}

/// Puts held items on their queues in order, leaving out a direct queue's
/// wait for a compute value already `completed` (nothing to wait for on the
/// card); the direct pieces among them are counted as sent on completion
/// `woke` after the hold's thread woke.
///
/// # Safety
/// Under [`ORDER`], in the held order; `fence` the host fence.
unsafe fn put_ready(
    q: &Queues,
    fence: &ID3D12Fence,
    given: &mut Given,
    items: Vec<Held>,
    completed: u64,
) -> windows::core::Result<()> {
    for item in items {
        if let Held::Op(Op::DirectWaits(v, _)) = item
            && v <= completed
        {
            given.d_waited = given.d_waited.max(v);
            hold::count(hold::H_DWAITS_LEFT, 1);
            continue;
        }
        // SAFETY: as the caller says.
        unsafe { put_held(q, fence, given, item)? };
    }
    Ok(())
}

/// The hold's thread ([`hold`]): what a title thread asked for; the tail
/// held past the safety time (reason c); else the held direct pieces whose
/// compute has completed, sent now with no wait on the card, and what
/// follows them. Then what to wait for.
pub(super) fn hold_step(woke: std::time::Instant) -> hold::Next {
    let Some(q) = queues() else {
        return hold::Next::Idle;
    };
    let _order = OrderGuard::lock();
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let reason = match hold::take_request() {
        Some(reason) => Some(reason),
        None if state.hold.expired(now, hold::hold_ms()) => Some(hold::Reason::Timeout),
        None => None,
    };
    if let Some(reason) = reason {
        // SAFETY: under `ORDER`.
        unsafe { flush_held(q, &mut state, reason) };
        return hold::Next::Idle;
    }
    let Some(since) = state.hold.since() else {
        return hold::Next::Idle;
    };
    // SAFETY: a plain query.
    let completed = unsafe { q.done.GetCompletedValue() };
    let (out, pieces) = state.hold.slot_in(completed);
    if !out.is_empty() {
        let Some(fence) = state.fence.clone() else {
            return hold::Next::Idle;
        };
        let st = &mut *state;
        // SAFETY: under `ORDER`, in the held order.
        if let Err(e) = unsafe { put_ready(q, &fence, &mut st.given, out, completed) } {
            super::fail(format_args!("DARNER_FRAME_BESIDE=2: a held piece could not be put on its queue ({e})"));
        }
        if pieces > 0 {
            let lag = woke.elapsed().as_micros() as u64;
            hold::count(hold::H_ON_DONE, pieces);
            hold::count(hold::H_HELD, pieces);
            hold::count(hold::H_LAG_US, lag * pieces);
            hold::most(hold::H_LAG_MOST_US, lag);
        }
    }
    hold::Next::Until(state.hold.front_wait(completed).unwrap_or(0), since + hold::hold_ms())
}

/// The hold's thread waits until the compute fence reaches `value` (0: not
/// on it), `wake` is set, or `until`.
pub(super) fn hold_wait(value: u64, until: std::time::Instant, wake: HANDLE) {
    use windows::Win32::System::Threading::WaitForMultipleObjects;
    thread_local! {
        static EVENT: HANDLE = {
            // SAFETY: a plain event of this thread's own, never closed.
            unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.unwrap_or_default()
        };
    }
    let ms = until.saturating_duration_since(std::time::Instant::now()).as_millis().min(u128::from(u32::MAX - 1)) as u32;
    let Some(q) = queues() else {
        return;
    };
    let event = EVENT.with(|e| *e);
    // SAFETY: our fence and events, live while this waits.
    unsafe {
        if value > 0 && !event.is_invalid() && q.done.SetEventOnCompletion(value, event).is_ok() {
            WaitForMultipleObjects(&[event, wake], false, ms);
        } else {
            WaitForSingleObject(wake, ms);
        }
    }
}

/// A signal of a fence of the layer's own on the direct queue (`fence` at
/// `value`, the present's on a queue of its own): with a tail held it is
/// held behind it, in its place.
pub(crate) fn signal_direct(main: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    if hold::HELD.load(Relaxed)
        && let Some(q) = queues()
        && q.main == main.as_raw() as usize
    {
        let _order = (!ORDERED_HERE.get()).then(OrderGuard::lock);
        let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.hold.active() {
            state.hold.push(hold::Item { side: hold::Side::Direct, waits: 0, piece: false, what: Held::Signal(fence.clone(), value) });
            return Ok(());
        }
    }
    // SAFETY: the caller's live queue and fence.
    unsafe { main.Signal(fence, value) }
}

/// The highest prefix [`completed_value`] has said with `=1` (the stamps'
/// slots come back by it).
static LANDED: AtomicU64 = AtomicU64::new(0);

/// The value up to which every submission has run, with the host fence
/// (the direct queue's) at `direct` ([`Book::finished_prefix`],
/// [`Planner::prefix`]); `direct` itself without a compute queue, and
/// `u64::MAX` (a device removed) as it is.
pub(crate) fn completed_value(direct: u64) -> u64 {
    let Some(q) = queues() else {
        return direct;
    };
    if direct == u64::MAX {
        return direct;
    }
    if overlap() {
        // SAFETY: a plain query.
        let compute = unsafe { q.done.GetCompletedValue() };
        if compute == u64::MAX {
            return compute;
        }
        // (Not above the host fence: the direct queue signals every value,
        // and with `=1` without waiting for the compute queue.)
        let prefix = q.state.lock().unwrap_or_else(|e| e.into_inner()).plan.prefix(direct, compute);
        LANDED.fetch_max(prefix, Relaxed);
        return prefix;
    }
    // SAFETY: a plain query.
    let compute = unsafe { q.ended.GetCompletedValue() };
    if compute == u64::MAX {
        return compute;
    }
    let prefix = q.state.lock().unwrap_or_else(|e| e.into_inner()).book.finished_prefix(direct, compute);
    // (Never below the host fence: in this mode the direct queue signals
    // every value, the compute queue's after them.)
    prefix.max(direct)
}

/// With `=1`, once the host fence has reached `value` (I7): waits until the
/// compute queue has run every submission up to `value` that ended there,
/// with `event` (none: the call blocks). Nothing to do otherwise.
pub(crate) fn wait_compute(value: u64, event: HANDLE) {
    if !overlap() {
        return;
    }
    let Some(q) = queues() else {
        return;
    };
    release_for_value(value);
    beside::cpu_waited(value);
    let seq = q.state.lock().unwrap_or_else(|e| e.into_inner()).plan.seq_at(value);
    if seq == 0 {
        return;
    }
    // SAFETY: our fence; the caller's event, its own while it waits. (A
    // removed device reads every value as reached; the caller finds out.)
    unsafe {
        if q.done.GetCompletedValue() >= seq {
            return;
        }
        if beside_run() {
            beside_cpu_wait();
        }
        match q.done.SetEventOnCompletion(seq, event) {
            Ok(()) if !event.0.is_null() => {
                WaitForSingleObject(event, INFINITE);
            }
            Ok(()) => {}
            Err(e) => super::fail(format_args!("{}: no wait for the compute queue's value {seq} ({e})", named())),
        }
    }
}

/// The timestamps around each part with `=1` (`DARNER_ASYNC_QUEUE_STAMPS=0`:
/// none): for each queue a ring of slots, each a list that takes a
/// timestamp and one that takes the second and resolves both, recorded
/// once and sent again with each part that takes the slot, in the part's
/// own call. A slot comes back once its submission has landed (the lists
/// have run, and the bytes are in the read-back memory). Each queue
/// resolves into a buffer of its own (one queue writes a resource at a
/// time).
struct Stamps {
    _heap: ID3D12QueryHeap,
    _backs: Vec<ID3D12Resource>,
    /// By queue: the mapping of its read-back buffer, two ticks a slot.
    ticks: [usize; 2],
    lists: [Vec<(ID3D12CommandList, ID3D12CommandList)>; 2],
    _allocators: Vec<ID3D12CommandAllocator>,
}

/// Slots per queue.
const STAMP_SLOTS: usize = 256;

/// The first query of `slot` of `engine`'s ring in the query heap.
fn stamp_place(engine: Engine, slot: usize) -> u32 {
    ((engine as usize * STAMP_SLOTS + slot) * 2) as u32
}

fn make_stamps(device: &ID3D12Device) -> windows::core::Result<Stamps> {
    let bytes = STAMP_SLOTS * 2 * 8;
    // SAFETY: plain object creation and recording of lists of our own; the
    // read-back buffers are mapped once and stay so.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: (4 * STAMP_SLOTS) as u32, NodeMask: 0 },
            &mut heap,
        )?;
        let heap = heap.ok_or_else(windows::core::Error::empty)?;
        let mut lists = [Vec::with_capacity(STAMP_SLOTS), Vec::with_capacity(STAMP_SLOTS)];
        let (mut backs, mut ticks, mut allocators) = (Vec::new(), [0usize; 2], Vec::new());
        for engine in [Engine::Direct, Engine::Compute] {
            let mut back: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bytes as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut back,
            )?;
            let back = back.ok_or_else(windows::core::Error::empty)?;
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped))?;
            if mapped.is_null() {
                return Err(windows::core::Error::empty());
            }
            std::ptr::write_bytes(mapped.cast::<u8>(), 0, bytes);
            ticks[engine as usize] = mapped as usize;
            let kind = list_type(engine);
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            for slot in 0..STAMP_SLOTS {
                let first = stamp_place(engine, slot);
                let begin: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                begin.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, first);
                begin.Close()?;
                let end: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                end.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, first + 1);
                end.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, first, 2, &back, (slot * 2 * 8) as u64);
                end.Close()?;
                lists[engine as usize].push((begin.cast()?, end.cast()?));
            }
            backs.push(back);
            allocators.push(allocator);
        }
        Ok(Stamps { _heap: heap, _backs: backs, ticks, lists, _allocators: allocators })
    }
}

/// Which slots of [`Stamps`] are taken, by whom, and what came back.
#[derive(Default)]
struct StampRing {
    next: [usize; 2],
    /// The value of the submission each slot was taken for (0: free).
    taken: [Vec<u64>; 2],
    /// Parts timed since the last line: queue, first and last tick.
    spans: Vec<(Engine, u64, u64)>,
    /// Parts sent without stamps (their slot not back yet).
    skipped: u64,
    /// `DARNER_FRAME_BESIDE=check`: by slot the part's place on its queue
    /// ([`Part::at`]), and the parts read back since [`beside`] took them:
    /// queue, place, first and last tick.
    taken_at: [Vec<u64>; 2],
    timed: Vec<(Engine, u64, u64, u64)>,
}

impl StampRing {
    /// A slot for a part of submission `value` on `engine`, the `at`-th
    /// part given to that queue: its two lists.
    fn take(&mut self, stamps: &Stamps, engine: Engine, value: u64, at: u64) -> Option<(ID3D12CommandList, ID3D12CommandList)> {
        let e = engine as usize;
        if self.taken[e].is_empty() {
            self.taken[e] = vec![0; STAMP_SLOTS];
        }
        if beside::on() && self.taken_at[e].is_empty() {
            self.taken_at[e] = vec![0; STAMP_SLOTS];
        }
        let slot = self.next[e];
        let was = self.taken[e][slot];
        if was != 0 {
            if was > LANDED.load(Relaxed) {
                self.skipped += 1;
                return None;
            }
            self.read(stamps, engine, slot);
        }
        self.taken[e][slot] = value;
        if let Some(place) = self.taken_at[e].get_mut(slot) {
            *place = at;
        }
        self.next[e] = (slot + 1) % STAMP_SLOTS;
        stamps.lists[e].get(slot).cloned()
    }

    /// What came back of `slot`, into [`StampRing::spans`]; the slot is free.
    fn read(&mut self, stamps: &Stamps, engine: Engine, slot: usize) {
        // SAFETY: inside the queue's mapping (two ticks a slot); the lists
        // that wrote there have run (their submission has landed).
        let (from, to) = unsafe {
            let ticks = (stamps.ticks[engine as usize] as *const u64).add(slot * 2);
            (ticks.read_volatile(), ticks.add(1).read_volatile())
        };
        if from != 0 && to >= from {
            self.spans.push((engine, from, to));
            if let Some(&at) = self.taken_at[engine as usize].get(slot) {
                self.timed.push((engine, at, from, to));
            }
        }
        self.taken[engine as usize][slot] = 0;
    }

    /// Every slot whose submission has landed.
    fn collect(&mut self, stamps: &Stamps) {
        let landed = LANDED.load(Relaxed);
        for engine in [Engine::Direct, Engine::Compute] {
            for slot in 0..self.taken[engine as usize].len() {
                let was = self.taken[engine as usize][slot];
                if was != 0 && was <= landed {
                    self.read(stamps, engine, slot);
                }
            }
        }
    }
}

/// Spans (from, to) in order and joined where they meet.
fn joined(mut spans: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    spans.retain(|s| s.1 > s.0);
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(spans.len());
    for s in spans {
        match out.last_mut() {
            Some(last) if s.0 <= last.1 => last.1 = last.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
}

/// The time joined spans `a` and `b` (each from [`joined`]) have in common.
fn common(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let (mut i, mut j, mut sum) = (0, 0, 0.0);
    while i < a.len() && j < b.len() {
        let from = a[i].0.max(b[j].0);
        let to = a[i].1.min(b[j].1);
        if to > from {
            sum += to - from;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

/// The compute queue's busy time, the part of it the direct queue's parts
/// were busy too, and the direct queue's busy time, from spans in seconds.
fn busy(compute: Vec<(f64, f64)>, direct: Vec<(f64, f64)>) -> (f64, f64, f64) {
    let (c, d) = (joined(compute), joined(direct));
    let length = |s: &[(f64, f64)]| s.iter().map(|s| s.1 - s.0).sum::<f64>();
    (length(&c), common(&c, &d), length(&d))
}

/// What a submission touches, for [`Check`].
pub(crate) struct Touches {
    /// The host textures its lists name, sorted.
    textures: Vec<usize>,
    /// Title memory its shaders write (declared) and its lists refresh
    /// (read): joined spans (from, to).
    writes: Vec<(usize, usize)>,
    reads: Vec<(usize, usize)>,
    /// A list runs a shader that stores through views it picks from a heap
    /// (`crate::picked`, known with `DARNER_PICKED_WRITES`).
    picked: bool,
    /// Pipelines its lists bind (a few), for the log.
    names: String,
}

impl Touches {
    /// Of the lists `runs` of a submission, whose shaders' writes declared
    /// are `declared`.
    pub(crate) fn of(runs: &[&super::HostList], declared: &[super::Declared]) -> Touches {
        let (mut textures, mut writes, mut reads, mut names) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut picked = false;
        for list in runs {
            textures.extend(list.states.lock().unwrap_or_else(|e| e.into_inner()).keys().copied());
            for step in &list.deferred().copies {
                match step {
                    super::Step::Refresh(_, at, len) => reads.push((*at, *at + *len)),
                    super::Step::GpuWrite(_, at, len) | super::Step::GpuOwned(_, at, len) => writes.push((*at, *at + *len)),
                    _ => {}
                }
            }
            picked |= crate::picked::stores_in(list);
            if names.len() < 3 {
                let bound = list.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                names.extend(bound.iter().take(3 - names.len()).cloned());
            }
        }
        for (_, ranges) in declared {
            writes.extend(ranges.iter().copied());
        }
        textures.sort_unstable();
        textures.dedup();
        let (mut w, mut r) = (Vec::new(), Vec::new());
        super::join_ranges(&mut w, writes);
        super::join_ranges(&mut r, reads);
        Touches { textures, writes: w, reads: r, picked, names: names.join(", ") }
    }
}

/// The first span of title memory in both joined span lists.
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

/// What two flights that may run at once both touch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Hazard {
    /// A host texture both name.
    Texture(usize),
    /// Title memory one writes and the other reads or writes.
    Memory(usize, usize),
}

fn hazard(a: &Touches, b: &Touches) -> Option<Hazard> {
    let (mut i, mut j) = (0, 0);
    while i < a.textures.len() && j < b.textures.len() {
        match a.textures[i].cmp(&b.textures[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return Some(Hazard::Texture(a.textures[i])),
        }
    }
    meets(&a.writes, &b.writes)
        .or_else(|| meets(&a.writes, &b.reads))
        .or_else(|| meets(&b.writes, &a.reads))
        .map(|(from, to)| Hazard::Memory(from, to))
}

/// Whether parts `new` of a later flight may run at the same time as parts
/// `old` of an earlier one: a part on the other queue that the new part's
/// queue does not wait behind.
fn unordered(old: &[Part], new: &[Part]) -> bool {
    new.iter().any(|n| old.iter().any(|o| o.engine != n.engine && o.at > n.behind))
}

/// A flight as [`Check`] keeps it.
struct Seen {
    number: u64,
    value: u64,
    parts: Vec<Part>,
    touches: Arc<Touches>,
    /// Its card copies were ordered by I3' ([`Planned::narrowed`]).
    narrowed: bool,
    /// Work of the layer's own in it.
    layer: bool,
}

impl Seen {
    /// What I3' orders a narrowed submission's card copies against: a part
    /// on the compute queue of a flight with work of the layer's own or a
    /// declared write.
    fn card_work_on_compute(&self) -> bool {
        (self.layer || !self.touches.writes.is_empty()) && self.parts.iter().any(|p| p.engine == Engine::Compute)
    }
}

/// `=check`: flights not landed, and what was found since the last line.
#[derive(Default)]
struct Check {
    flights: VecDeque<Seen>,
    /// Pairs that may run at once; of them with a texture both name, with
    /// title memory one writes; with views picked from a heap; with card
    /// copies narrowed (I3') against card work on the compute queue.
    counts: [u64; 5],
    logged: u32,
}

/// Hazards logged by name over a run.
const LOGGED: u32 = 24;

impl Check {
    fn add(&mut self, seen: Seen, finished: u64) {
        self.flights.retain(|f| f.number > finished);
        while self.flights.len() >= REMEMBERED {
            self.flights.pop_front();
        }
        for old in &self.flights {
            if !unordered(&old.parts, &seen.parts) {
                continue;
            }
            self.counts[0] += 1;
            if old.touches.picked || seen.touches.picked {
                self.counts[3] += 1;
            }
            if (seen.narrowed && old.card_work_on_compute()) || (old.narrowed && seen.card_work_on_compute()) {
                self.counts[4] += 1;
                if self.logged < LOGGED {
                    self.logged += 1;
                    tracing::warn!(
                        "{}: submissions {} (value {}, pipelines {}) and {} (value {}, pipelines {}) may run at once, one with card \
                         copies ordered by DARNER_Q2_NARROW=layer, the other with a declared write or layer work on the compute \
                         queue (logged {} of {LOGGED})",
                        named(),
                        old.number,
                        old.value,
                        old.touches.names,
                        seen.number,
                        seen.value,
                        seen.touches.names,
                        self.logged
                    );
                }
            }
            let Some(found) = hazard(&old.touches, &seen.touches) else {
                continue;
            };
            self.counts[match found {
                Hazard::Texture(_) => 1,
                Hazard::Memory(..) => 2,
            }] += 1;
            if self.logged < LOGGED {
                self.logged += 1;
                let what = match found {
                    Hazard::Texture(t) => format!("both name host texture {t:#x}"),
                    Hazard::Memory(from, to) => format!("touch title memory {from:#x}..{to:#x}, one writing it"),
                };
                let queues = |parts: &[Part]| {
                    let on = |e| parts.iter().any(|p| p.engine == e);
                    match (on(Engine::Direct), on(Engine::Compute)) {
                        (true, true) => "both queues",
                        (false, true) => "the compute queue",
                        _ => "the direct queue",
                    }
                };
                tracing::warn!(
                    "{}: submissions {} (value {}, on {}, pipelines {}) and {} (value {}, on {}, pipelines {}) may run at once and \
                     {what} (logged {} of {LOGGED})",
                    named(),
                    old.number,
                    old.value,
                    queues(&old.parts),
                    old.touches.names,
                    seen.number,
                    seen.value,
                    queues(&seen.parts),
                    seen.touches.names,
                    self.logged
                );
            }
        }
        self.flights.push_back(seen);
    }
}

/// The PC's counter's ticks a second.
fn pc_frequency() -> f64 {
    let mut ticks = 0i64;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut ticks) };
    ticks.max(1) as f64
}

/// The PC's counter now.
pub(crate) fn pc_now() -> i64 {
    let mut ticks = 0i64;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut ticks) };
    ticks
}

/// `DARNER_FRAME_BESIDE=check`: the direct queue's clock against the PC's
/// counter (card ticks, PC ticks, card ticks per PC tick), asked again
/// every quarter second.
fn direct_clock(q: &Queues) -> Option<(f64, f64, f64)> {
    static CLOCK: Mutex<Option<(std::time::Instant, (f64, f64, f64))>> = Mutex::new(None);
    let mut clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, c)) = *clock
        && at.elapsed() < std::time::Duration::from_millis(250)
    {
        return Some(c);
    }
    let hz = stamp_hz(q)[Engine::Direct as usize];
    let (mut card, mut cpu) = (0u64, 0u64);
    // SAFETY: a plain query of a live queue.
    if hz <= 0.0 || unsafe { q.main_queue.GetClockCalibration(&mut card, &mut cpu) }.is_err() {
        return None;
    }
    let c = (card as f64, cpu as f64, hz / pc_frequency());
    *clock = Some((std::time::Instant::now(), c));
    Some(c)
}

/// Each queue's timestamp ticks a second, by [`Engine`] (0: not known);
/// asked once.
fn stamp_hz(q: &Queues) -> [f64; 2] {
    static HZ: OnceLock<[f64; 2]> = OnceLock::new();
    *HZ.get_or_init(|| {
        // SAFETY: plain queries of live queues.
        let hz = |queue: &ID3D12CommandQueue| unsafe { queue.GetTimestampFrequency() }.unwrap_or(0) as f64;
        [hz(&q.main_queue), hz(&q.compute)]
    })
}

/// The spans of `engine`'s queue in seconds of the PC's counter, by the
/// queue's own calibration.
fn on_pc_clock(queue: &ID3D12CommandQueue, spans: &[(Engine, u64, u64)], engine: Engine, pc: f64) -> Vec<(f64, f64)> {
    let (mut card, mut cpu) = (0u64, 0u64);
    // SAFETY: plain queries of a live queue.
    let frequency = unsafe {
        if queue.GetClockCalibration(&mut card, &mut cpu).is_err() {
            return Vec::new();
        }
        queue.GetTimestampFrequency().unwrap_or(0)
    };
    if frequency == 0 {
        return Vec::new();
    }
    let at = |ticks: u64| cpu as f64 / pc + (i128::from(ticks) - i128::from(card)) as f64 / frequency as f64;
    spans.iter().filter(|s| s.0 == engine).map(|s| (at(s.1), at(s.2))).collect()
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let Some(q) = queues() else {
        return;
    };
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let cuts: Vec<String> =
        CUT_NAMES.iter().enumerate().filter(|&(i, _)| s[CUT_AT + i] > 0.0).map(|(i, n)| format!("{n} {:.1}", s[CUT_AT + i])).collect();
    let cuts = if cuts.is_empty() { "none".to_owned() } else { cuts.join(", ") };
    if !overlap() {
        tracing::info!(
            "compute queue per frame (DARNER_ASYNC_QUEUE=serial): {:.1} submissions with compute lists ({:.1} ended there), {:.1} \
             lists on the compute queue, {:.1} direct lists in those submissions; waits between the queues: compute for direct \
             {:.1}, direct for compute {:.1}; {:.1} compute lists recorded, recordings cut to direct lists: {cuts}; barriers not \
             legal on a compute list {:.2} (should be 0); sends of the layer held for the order {:.1}",
            s[SUBMISSIONS],
            s[ENDED],
            s[COMPUTE_SENT],
            s[DIRECT_SENT],
            s[WAIT_COMPUTE],
            s[WAIT_DIRECT],
            s[RECORDED],
            s[ILLEGAL],
            s[ORDERED],
        );
        return;
    }
    let waits = |row: usize| -> (f64, String) {
        let w: Vec<f64> = WAITS[row].iter().map(|w| w.swap(0, Relaxed) as f64 / frames).collect();
        let named: Vec<String> =
            WHY_NAMES.iter().zip(&w).filter(|(_, n)| **n > 0.0).map(|(name, n)| format!("{name} {n:.1}")).collect();
        (w.iter().sum(), if named.is_empty() { "none".to_owned() } else { named.join(", ") })
    };
    let (compute_waits, compute_why) = waits(Engine::Compute as usize);
    let (direct_waits, direct_why) = waits(Engine::Direct as usize);
    let (side_waits, side_why) = waits(SIDE);
    let sent: Vec<f64> = SENT.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let joins = JOINS.swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "compute queue per frame ({}, overlapping): {:.1} submissions, {:.1} with compute lists ({:.1} ended there), parts \
         {:.1} on the direct queue and {:.1} on the compute queue, {:.1} lists on the compute queue, {:.1} direct lists in those \
         submissions; the compute queue waited for the direct queue {compute_waits:.1} times ({compute_why}), the direct queue \
         for the compute queue {direct_waits:.1} times ({direct_why}; {joins:.1} of them before the layer's own sends); {:.1} \
         compute lists recorded, recordings cut to direct lists: {cuts}; barriers not legal on a compute list {:.2} (should be \
         0); sends of the layer held for the order {:.1}",
        named(),
        sent[0],
        s[SUBMISSIONS],
        s[ENDED],
        sent[1 + Engine::Direct as usize],
        sent[1 + Engine::Compute as usize],
        s[COMPUTE_SENT],
        s[DIRECT_SENT],
        s[RECORDED],
        s[ILLEGAL],
        s[ORDERED],
    );
    // (What has landed, for the stamps' slots: the relay asks often, but
    // not every run has one.)
    if let Some(host) = super::host() {
        // SAFETY: a plain query.
        completed_value(unsafe { host.fence.GetCompletedValue() });
    }
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(stamps) = &q.stamps {
        state.ring.collect(stamps);
        let spans = std::mem::take(&mut state.ring.spans);
        let skipped = std::mem::take(&mut state.ring.skipped);
        let pc = pc_frequency();
        let compute = on_pc_clock(&q.compute, &spans, Engine::Compute, pc);
        let direct = on_pc_clock(&q.main_queue, &spans, Engine::Direct, pc);
        let (busy, beside, direct_busy) = busy(compute, direct);
        let ms = |seconds: f64| seconds * 1e3 / frames;
        tracing::info!(
            "compute queue on the card per frame ({}, timestamps around each part): busy {:.2} ms, {:.2} ms of it beside the \
             direct queue's submissions (those busy {:.2} ms); {:.1} parts timed, {:.1} not (their slot not back yet)",
            named(),
            ms(busy),
            ms(beside),
            ms(direct_busy),
            spans.len() as f64 / frames,
            skipped as f64 / frames,
        );
    }
    // What led the compute submissions and what the waits were for.
    let n = std::mem::take(&mut state.plan.counts);
    let r = std::mem::take(&mut state.plan.rcounts);
    let per = |x: u64| x as f64 / frames;
    let kinds = |at: usize| -> String {
        let named: Vec<String> = KIND_NAMES
            .iter()
            .enumerate()
            .filter(|&(i, _)| n[at + i] > 0)
            .map(|(i, name)| format!("{name} {:.1}", per(n[at + i])))
            .collect();
        if named.is_empty() { "none".to_owned() } else { named.join(", ") }
    };
    let lead: Vec<f64> = LEAD.iter().map(|l| per(l.swap(0, Relaxed))).collect();
    let mut sites: Vec<_> = std::mem::take(&mut *SITES.lock().unwrap_or_else(|e| e.into_inner()));
    sites.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)));
    let places: Vec<String> = sites
        .iter()
        .take(6)
        .map(|(at, sends, waited)| {
            let file = at.file().rsplit(['/', '\\']).next().unwrap_or(at.file());
            format!("{file}:{} {:.1}/{:.1}", at.line(), per(*sends), per(*waited))
        })
        .collect();
    let places = if places.is_empty() { "none".to_owned() } else { places.join(", ") };
    tracing::info!(
        "compute queue causes per frame ({}): {:.1} compute submissions led by direct lists, {:.1} of them by a prelude of \
         states alone that a compute list could record, {:.1} by one of states alone naming graphics states, {:.1} by a \
         prelude with more (twin copies {:.1}, uploads {:.1}, detiles {:.1}, table copies {:.1}, other barriers {:.1}), {:.1} \
         by a title direct list, {:.1} by a list of the layer's own; of them {:.1} with no work of the layer's own on the direct \
         queue since the compute queue last waited for all of it, none of theirs, else with: {}; the direct queue waited for all \
         of the compute queue for: {}; the compute queue for all of the direct queue for: {}; the layer's sends to the direct \
         queue by place (sends/waited for the compute queue): {places}",
        named(),
        lead[L_SUBMISSIONS],
        lead[L_STATES_LEGAL],
        lead[L_STATES],
        lead[L_MORE],
        lead[L_TWINS],
        lead[L_UPLOADS],
        lead[L_DETILES],
        lead[L_COPIES],
        lead[L_OTHER],
        lead[L_TITLE],
        lead[L_LAYER],
        per(n[N_LEAD_CLEAN]),
        kinds(N_KP),
        kinds(N_KD),
        kinds(N_KC),
    );
    if q.narrow != Narrow::default() {
        tracing::info!(
            "compute queue narrowing per frame ({}): {:.1} preludes on the side queue, {:.1} of them heading a compute \
             submission (whose compute part so waits for no direct work but what it names); the side queue waited \
             {side_waits:.1} times ({side_why}); direct waits for layer work narrowed {:.1} ({:.1} left out), card syncs \
             narrowed {:.1} ({:.1} left out), compute parts behind a card sync's mark or nothing instead of all direct work \
             {:.1}; parts on the side queue {:.1}",
            narrow_named(q.narrow),
            per(n[N_SIDE_RUNS]),
            per(n[N_SIDE_LEAD]),
            per(n[N_DIRECT_NARROWED]),
            per(n[N_DIRECT_SKIPPED]),
            per(n[N_SYNC_NARROWED]),
            per(n[N_SYNC_SKIPPED]),
            per(n[N_COMPUTE_NARROWED]),
            sent[1 + SIDE],
        );
    }
    if ranges() {
        tracing::info!(
            "compute queue ranges per frame (DARNER_Q2_RANGES=1, I3''): {:.1} direct submissions with uploads, steps on the card \
             or card copies alone found compute work in the air not yet waited for: {:.1} of them waited for a compute flight \
             (a texture both name or an upload writes, card copies, a title wait), {:.1} for nothing (instead of all of the \
             compute queue each)",
            per(r[N_RANGED]),
            per(r[N_RANGED_WAITED]),
            per(r[N_RANGED_FREE]),
        );
    }
    if stretch_mode() != StretchMode::Off {
        let s: Vec<f64> = STRETCH_STATS.iter().map(|s| per(s.swap(0, Relaxed))).collect();
        let check = if stretch_mode() == StretchMode::Check {
            format!(
                "; checked: {:.1} pairs of a stretch and a direct call that may run at once, {:.2} of them against S4 (should be 0)",
                s[S_PAIRS], s[S_BAD]
            )
        } else {
            String::new()
        };
        tracing::info!(
            "stretches per frame (DARNER_STRETCH_QUEUE, S4): {:.1} parts begun in the title's direct lists, {:.0} dispatches in \
             them, {:.1} split at a full title barrier; {:.1} submissions with stretches, {:.1} stretch calls on the compute \
             queue; direct calls behind a stretch not waited for: {:.1} ran beside it, waited for one with a full barrier \
             {:.1}, for a full barrier or work of the layer's own in the call {:.1}, for a texture both name {:.1}; \
             submissions whose end waited for a stretch {:.1}{check}",
            s[S_PARTS],
            s[S_DISPATCHES],
            s[S_SPLITS],
            s[S_SUBMISSIONS],
            s[S_SENT],
            s[S_BESIDE],
            s[S_WAIT_FULL],
            s[S_WAIT_CALL],
            s[S_WAIT_TEXTURE],
            s[S_JOINED],
        );
    }
    if checking() {
        let c = std::mem::take(&mut state.check.counts);
        tracing::info!(
            "flights that may run at once per frame (DARNER_ASYNC_QUEUE=check): {:.1} pairs, {:.2} of them name a texture both \
             (should be 0), {:.2} touch title memory one of them writes (declared writes against refreshes or writes), {:.1} \
             have views picked from a heap (not known here; counted with DARNER_PICKED_WRITES=1), {:.2} have card copies \
             narrowed against a declared write or layer work on the compute queue (DARNER_Q2_NARROW=layer; should be 0)",
            c[0] as f64 / frames,
            c[1] as f64 / frames,
            c[2] as f64 / frames,
            c[3] as f64 / frames,
            c[4] as f64 / frames,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use Engine::{Compute as C, Direct as D};

    #[test]
    fn calls_keep_the_order_and_split_where_the_queue_changes() {
        assert_eq!(calls(&[D, D, D], &[]), vec![(0..3, D)]);
        assert_eq!(calls(&[D, C, C, D], &[]), vec![(0..1, D), (1..3, C), (3..4, D)]);
        // The submission's own cuts stay calls of their own.
        assert_eq!(calls(&[C, C, C], &[1]), vec![(0..1, C), (1..3, C)]);
        assert_eq!(calls(&[D, C, D, C], &[2]), vec![(0..1, D), (1..2, C), (2..3, D), (3..4, C)]);
        // An empty submission is one empty call, as before.
        assert_eq!(calls(&[], &[]), vec![(0..0, D)]);
    }

    /// Every list comes once, in its place.
    #[test]
    fn calls_cover_every_list_once() {
        let engines = [D, C, C, D, D, C, D];
        for cuts in [&[][..], &[1][..], &[3, 5][..], &[2, 3, 6][..]] {
            let all: Vec<usize> = calls(&engines, cuts).into_iter().flat_map(|(r, e)| {
                assert!(r.clone().all(|i| engines[i] == e));
                r
            }).collect();
            assert_eq!(all, (0..engines.len()).collect::<Vec<_>>(), "{cuts:?}");
        }
    }

    /// In `=serial` the direct queue signals every value: the prefix is the
    /// host fence's value, or past it where the compute fence is ahead.
    #[test]
    fn serial_values_finish_by_the_host_fence() {
        let mut book = Book::default();
        for v in [3, 4, 7] {
            book.ended_on_compute(v);
        }
        assert_eq!(book.finished_prefix(0, 0), 0);
        assert_eq!(book.finished_prefix(2, 0), 2);
        // 3 and 4 ran on the compute queue; the direct queue has not
        // signalled them yet.
        assert_eq!(book.finished_prefix(2, 4), 4);
        assert_eq!(book.finished_prefix(6, 4), 6);
        assert_eq!(book.finished_prefix(6, 7), 7);
        assert_eq!(book.finished_prefix(9, 7), 9);
        assert_eq!(book.kept(), 0, "both fences are past them all");
    }

    /// With overlap (S3) a value finishes when its own queue has run it,
    /// and the prefix stops at the first that has not.
    #[test]
    fn the_prefix_stops_at_the_first_value_not_run_on_its_queue() {
        let mut book = Book::default();
        for v in [2, 3, 6] {
            book.ended_on_compute(v);
        }
        // Direct at 5 (1, 4, 5 ran), compute at 0: 2 is waited for.
        assert_eq!(book.finished_prefix(5, 0), 1);
        // Compute ran 2 and 3: up to 5.
        assert_eq!(book.finished_prefix(5, 3), 5);
        // Compute ran 6 as well, the direct queue not yet 7.
        assert_eq!(book.finished_prefix(5, 6), 6);
        // Direct at 1, compute at 6: 4 and 5 are the direct queue's.
        let mut book = Book::default();
        for v in [2, 3, 6] {
            book.ended_on_compute(v);
        }
        assert_eq!(book.finished_prefix(1, 6), 3);
        // A value the book kept for being past the compute fence only is
        // still known as the compute queue's later.
        assert_eq!(book.finished_prefix(4, 6), 4);
        assert_eq!(book.finished_prefix(5, 6), 6);
    }

    #[test]
    fn values_sent_out_of_order_are_kept_sorted_once() {
        let mut book = Book::default();
        for v in [5, 3, 9, 5] {
            book.ended_on_compute(v);
        }
        assert_eq!(book.compute, [3, 5, 9]);
    }

    #[test]
    fn compute_lists_read_with_the_non_pixel_state() {
        assert_eq!(compute_state(0x40 | 0x80), 0x40);
        assert_eq!(compute_state(0x80), 0x40);
        assert_eq!(compute_state(0x8), 0x8);
        assert_eq!(compute_state(0), 0);
        assert!(compute_legal(compute_state(0x40 | 0x80)));
        assert!(compute_legal(0x8 | 0x200));
        assert!(!compute_legal(0x4));
        assert!(!compute_legal(0x10));
        assert!(!compute_legal(0x2));
    }

    // The planner (`=1`).

    const TITLE_DIRECT: Option<u32> = Some(0);
    const TITLE_COMPUTE: Option<u32> = Some(2);

    fn shape(number: u64, title: Option<u32>) -> Shape<'static> {
        Shape { number, title, layer: false, kinds: 0, sync: false, textures: &[], uploads: &[], side: &[], stretch: &[], ties: &[] }
    }

    /// The waits a plan holds, in order.
    fn waits(p: &Planned) -> Vec<Op> {
        p.ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Op::DirectWaits(..)
                        | Op::ComputeWaitsHost(..)
                        | Op::ComputeWaitsMark(..)
                        | Op::SideWaitsHost(..)
                        | Op::SideWaitsCompute(..)
                        | Op::SideWaitsMark(..)
                        | Op::ComputeWaitsSide(..)
                )
            })
            .cloned()
            .collect()
    }

    /// A plan for a submission of one call on `engine`.
    fn one(p: &mut Planner, engine: Engine, value: u64, s: Shape, finished: u64) -> Planned {
        p.plan(&[(0..1, engine)], value, &s, finished, &Passed::default())
    }

    /// Flights passed for.
    fn flights(flights: &[u64]) -> Passed {
        Passed { flights: flights.to_vec(), through: 0 }
    }

    /// Title submissions that share nothing: no wait either way, the host
    /// fence signalled with every value, the compute fence behind each
    /// compute part, and the values that ended there booked.
    #[test]
    fn plain_submissions_of_the_two_queues_overlap() {
        let mut p = Planner::default();
        let a = one(&mut p, D, 1, shape(1, TITLE_DIRECT), 0);
        let b = one(&mut p, C, 2, shape(2, TITLE_COMPUTE), 0);
        let c = one(&mut p, D, 3, shape(3, TITLE_DIRECT), 0);
        assert!(waits(&a).is_empty() && waits(&b).is_empty() && waits(&c).is_empty());
        assert_eq!(b.ops, vec![Op::Run(0..1, C), Op::SignalCompute(1), Op::SignalHost(2)]);
        assert_eq!(b.end, End { engine: C, value: 1, at: 1 });
        assert_eq!(c.ops, vec![Op::Run(0..1, D), Op::SignalHost(3)]);
        assert_eq!(p.book, [(2, 1)]);
        // 2 is not done until the compute fence says so, whatever the host fence.
        assert_eq!(p.prefix(3, 0), 1);
        assert_eq!(p.seq_at(3), 1);
        assert_eq!(p.seq_at(1), 0);
        assert_eq!(p.prefix(3, 1), 3);
        assert_eq!(p.seq_at(3), 0, "let go once run");
    }

    /// A submission's parts run one after the other: a compute part behind
    /// the direct parts before it, a direct part behind the compute part
    /// before it (I1).
    #[test]
    fn the_parts_of_a_submission_follow_each_other() {
        let mut p = Planner::default();
        let s = p.plan(&[(0..1, D), (1..3, C), (3..4, D)], 1, &shape(1, TITLE_COMPUTE), 0, &Passed::default());
        assert_eq!(
            s.ops,
            vec![
                Op::Run(0..1, D),
                Op::Mark(1),
                Op::ComputeWaitsMark(1, Why::Part),
                Op::Run(1..3, C),
                Op::SignalCompute(1),
                Op::DirectWaits(1, Why::Part),
                Op::Run(3..4, D),
                Op::SignalHost(1),
            ]
        );
        assert_eq!(s.end.engine, D, "ended on the direct queue: the host fence covers it");
        assert!(p.book.is_empty());
        assert_eq!(
            s.parts,
            vec![Part { engine: D, at: 1, behind: 0 }, Part { engine: C, at: 1, behind: 1 }, Part { engine: D, at: 2, behind: 1 }]
        );
    }

    /// A texture named on both queues: the later submission's first part
    /// waits for the other queue's last flight that named it, until that
    /// one has landed (I4).
    #[test]
    fn a_texture_named_by_both_queues_orders_them() {
        let t = [0x1000usize];
        let mut p = Planner::default();
        let a = one(&mut p, C, 1, Shape { textures: &t, ..shape(1, TITLE_COMPUTE) }, 0);
        let b = one(&mut p, D, 2, Shape { textures: &t, ..shape(2, TITLE_DIRECT) }, 0);
        assert_eq!(waits(&b), vec![Op::DirectWaits(a.end.value, Why::Texture)]);
        // Back on the compute queue: behind the direct flight that named it.
        let c = one(&mut p, C, 3, Shape { textures: &t, ..shape(3, TITLE_COMPUTE) }, 0);
        assert_eq!(waits(&c), vec![Op::ComputeWaitsHost(2, Why::Texture)]);
        // Named last on the same queue: nothing.
        let d = one(&mut p, C, 4, Shape { textures: &t, ..shape(4, TITLE_COMPUTE) }, 0);
        assert!(waits(&d).is_empty());
        // Landed: nothing either.
        let e = one(&mut p, D, 5, Shape { textures: &t, ..shape(5, TITLE_DIRECT) }, 4);
        assert!(waits(&e).is_empty());
        // Another texture: nothing.
        let u = [0x2000usize];
        let f = one(&mut p, C, 6, Shape { textures: &u, ..shape(6, TITLE_COMPUTE) }, 0);
        assert!(waits(&f).is_empty());
    }

    /// A title wait passed for what a flight in the air writes: later
    /// submissions on the other queue wait for that flight's end, until it
    /// lands; those on its own queue need nothing (I2).
    #[test]
    fn a_wait_passed_for_a_flight_waits_for_it_on_the_card() {
        let mut p = Planner::default();
        let a = one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        let b = p.plan(&[(0..1, D)], 2, &shape(2, TITLE_DIRECT), 0, &flights(&[1]));
        assert_eq!(waits(&b), vec![Op::DirectWaits(a.end.value, Why::Value)]);
        // Behind it already: no second wait.
        let c = one(&mut p, D, 3, shape(3, TITLE_DIRECT), 0);
        assert!(waits(&c).is_empty());
        // A direct flight passed: the compute queue waits for its value.
        let d = p.plan(&[(0..1, C)], 4, &shape(4, TITLE_COMPUTE), 0, &flights(&[3]));
        assert_eq!(waits(&d), vec![Op::ComputeWaitsHost(3, Why::Value)]);
        // Landed flights are let go.
        let mut p = Planner::default();
        one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        let e = p.plan(&[(0..1, D)], 2, &shape(2, TITLE_DIRECT), 1, &flights(&[1]));
        assert!(waits(&e).is_empty());
        assert!(p.passed.is_empty());
    }

    /// A title fence signalled in the line stands behind every flight there
    /// before it, of whichever queue: a wait passed for it comes behind the
    /// latest of them on the other queue, though the last before the
    /// signal is on its own queue (I2).
    #[test]
    fn a_fence_passed_for_waits_for_every_flight_before_its_signal() {
        let mut p = Planner::default();
        one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        one(&mut p, C, 2, shape(2, TITLE_COMPUTE), 0);
        let c = one(&mut p, C, 3, shape(3, TITLE_COMPUTE), 0);
        one(&mut p, D, 4, shape(4, TITLE_DIRECT), 0);
        // The signal stood behind 4 (direct): exactly 4 would ask nothing of
        // a direct part; through 4 it is behind compute flight 3.
        let w = p.plan(&[(0..1, D)], 5, &shape(5, TITLE_DIRECT), 0, &Passed { flights: Vec::new(), through: 4 });
        assert_eq!(waits(&w), vec![Op::DirectWaits(c.end.value, Why::Value)]);
        // Through 2: behind 2, which 3's wait covers already.
        let mut q = Planner::default();
        one(&mut q, C, 1, shape(1, TITLE_COMPUTE), 0);
        let b = one(&mut q, C, 2, shape(2, TITLE_COMPUTE), 0);
        one(&mut q, C, 3, shape(3, TITLE_COMPUTE), 0);
        let x = q.plan(&[(0..1, D)], 4, &shape(4, TITLE_DIRECT), 0, &Passed { flights: Vec::new(), through: 2 });
        assert_eq!(waits(&x), vec![Op::DirectWaits(b.end.value, Why::Value)]);
        // Landed by then: nothing.
        let y = q.plan(&[(0..1, D)], 5, &shape(5, TITLE_DIRECT), 3, &Passed::default());
        assert!(waits(&y).is_empty());
    }

    /// The layer's own sends to the direct queue wait for everything on the
    /// compute queue, and the next compute part for them (I3); so do
    /// submissions with work of the layer's in their lists.
    #[test]
    fn the_layers_own_work_waits_for_both_queues() {
        let mut p = Planner::default();
        assert_eq!(p.layer_send(), None, "nothing on the compute queue yet");
        let a = one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        // (The send before it went to the direct queue: behind it.)
        assert_eq!(waits(&a), vec![Op::ComputeWaitsMark(1, Why::Layer)]);
        assert_eq!(p.layer_send(), Some(a.end.value));
        assert_eq!(p.layer_send(), None, "behind it already");
        let b = one(&mut p, C, 2, shape(2, TITLE_COMPUTE), 0);
        assert_eq!(waits(&b), vec![Op::ComputeWaitsMark(2, Why::Layer)]);
        let c = one(&mut p, C, 3, shape(3, TITLE_COMPUTE), 0);
        assert!(waits(&c).is_empty(), "nothing of the layer's since");
        // A direct submission with work of the layer's: behind the compute
        // queue first, and the next compute part behind it.
        let d = one(&mut p, D, 4, Shape { layer: true, ..shape(4, TITLE_DIRECT) }, 0);
        assert_eq!(waits(&d), vec![Op::DirectWaits(c.end.value, Why::Layer)]);
        let e = one(&mut p, C, 5, shape(5, TITLE_COMPUTE), 0);
        assert_eq!(waits(&e), vec![Op::ComputeWaitsMark(3, Why::Layer)]);
        // A plain direct one after it does not wait.
        let f = one(&mut p, D, 6, shape(6, TITLE_DIRECT), 0);
        assert!(waits(&f).is_empty());
    }

    /// Submissions of ours wait for everything on the compute queue; a
    /// synchronous one's end waits for its own compute part, so that the
    /// host fence covers it (I8).
    #[test]
    fn ours_and_synchronous_submissions_wait_for_both_queues() {
        let mut p = Planner::default();
        let a = one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        let ours = one(&mut p, D, 2, shape(2, None), 0);
        assert_eq!(waits(&ours), vec![Op::DirectWaits(a.end.value, Why::Ours)]);
        let sync = Shape { number: 0, title: None, layer: true, kinds: K_OURS, sync: true, textures: &[], uploads: &[], side: &[], stretch: &[], ties: &[] };
        let s = p.plan(&[(0..1, C)], 3, &sync, 0, &Passed::default());
        assert_eq!(s.end.engine, D);
        assert!(s.ops.ends_with(&[Op::SignalCompute(2), Op::DirectWaits(2, Why::End), Op::SignalHost(3)]));
        assert_eq!(p.book, [(1, 1)], "the synchronous one is not booked: the host fence covers it");
        assert!(p.recent.iter().all(|r| r.0 != 0), "not remembered");
    }

    /// The prefix and the CPU's waits: every value up to one counts once
    /// both fences are past what it needs (I5, I7).
    #[test]
    fn values_land_in_order_by_both_fences() {
        let mut p = Planner::default();
        one(&mut p, D, 1, shape(1, TITLE_DIRECT), 0);
        one(&mut p, C, 2, shape(2, TITLE_COMPUTE), 0);
        one(&mut p, D, 3, shape(3, TITLE_DIRECT), 0);
        one(&mut p, C, 4, shape(4, TITLE_COMPUTE), 0);
        one(&mut p, D, 5, shape(5, TITLE_DIRECT), 0);
        assert_eq!(p.seq_at(5), 2);
        assert_eq!(p.seq_at(3), 1);
        assert_eq!(p.prefix(5, 0), 1);
        assert_eq!(p.prefix(2, 1), 2);
        assert_eq!(p.prefix(5, 1), 3);
        assert_eq!(p.prefix(5, 2), 5);
        // A removed device's value is passed through by the caller; a host
        // fence behind the compute fence holds the prefix.
        let mut p = Planner::default();
        one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        assert_eq!(p.prefix(0, 1), 0);
    }

    /// Waits are put only where they are new, on each fence.
    #[test]
    fn waits_are_not_repeated() {
        let t = [1usize];
        let mut p = Planner::default();
        one(&mut p, D, 1, Shape { textures: &t, ..shape(1, TITLE_DIRECT) }, 0);
        let b = one(&mut p, C, 2, Shape { textures: &t, ..shape(2, TITLE_COMPUTE) }, 0);
        assert_eq!(waits(&b), vec![Op::ComputeWaitsHost(1, Why::Texture)]);
        let c = one(&mut p, C, 3, Shape { textures: &t, ..shape(3, TITLE_COMPUTE) }, 0);
        assert!(waits(&c).is_empty());
        // A mark covers the host values signalled before it.
        let mut p = Planner::default();
        one(&mut p, D, 1, Shape { textures: &t, ..shape(1, TITLE_DIRECT) }, 0);
        p.layer_send();
        one(&mut p, C, 2, shape(2, TITLE_COMPUTE), 0);
        let d = one(&mut p, C, 3, Shape { textures: &t, ..shape(3, TITLE_COMPUTE) }, 0);
        assert!(waits(&d).is_empty(), "behind the mark, which is behind value 1");
    }

    /// Every wait the planner gives is for a value signalled before it, on
    /// the fence it names: nothing waits for what is not on the queues yet.
    #[test]
    fn every_wait_is_for_a_value_already_given() {
        let t = [7usize];
        let narrowings =
            [Narrow::default(), Narrow { prelude: true, layer: false }, Narrow { prelude: false, layer: true }, BOTH];
        for narrow in narrowings {
            let mut p = Planner::new(narrow);
            let (mut compute, mut marks, mut host, mut side) = (0, 0, 0, 0);
            let mut check = |ops: &[Op]| {
                for op in ops {
                    match *op {
                        Op::SignalCompute(s) => compute = s,
                        Op::Mark(m) => marks = m,
                        Op::SignalHost(v) => host = v,
                        Op::SignalSide(k) => side = k,
                        Op::DirectWaits(s, _) | Op::SideWaitsCompute(s, _) => assert!(s <= compute, "{op:?} {narrow:?}"),
                        Op::ComputeWaitsHost(v, _) | Op::SideWaitsHost(v, _) => assert!(v <= host, "{op:?} {narrow:?}"),
                        Op::ComputeWaitsMark(m, _) | Op::SideWaitsMark(m, _) => assert!(m <= marks, "{op:?} {narrow:?}"),
                        Op::ComputeWaitsSide(k, _) => assert!(k <= side, "{op:?} {narrow:?}"),
                        Op::Run(..) | Op::RunSide(..) => {}
                    }
                }
            };
            let shapes: [(&[(std::ops::Range<usize>, Engine)], Shape); 9] = [
                (&[(0..1, D), (1..2, C)], Shape { textures: &t, ..shape(0, TITLE_COMPUTE) }),
                (&[(0..1, D)], Shape { textures: &t, ..shape(0, TITLE_DIRECT) }),
                (&[(0..1, C), (1..2, D)], Shape { layer: true, ..shape(0, TITLE_COMPUTE) }),
                (&[(0..1, C)], shape(0, TITLE_COMPUTE)),
                (&[(0..1, D)], shape(0, None)),
                (&[(0..2, C)], Shape { textures: &t, ..shape(0, TITLE_COMPUTE) }),
                (&[(0..1, D), (1..2, C)], Shape { textures: &t, side: SIDE_FIRST, ..shape(0, TITLE_COMPUTE) }),
                (&[(0..1, D), (1..2, C), (2..3, D), (3..4, C)], Shape { side: &[true, false, true, false], ..shape(0, TITLE_COMPUTE) }),
                (&[(0..1, D), (1..2, C), (2..3, D)], Shape { textures: &t, ..card(0, TITLE_DIRECT) }),
            ];
            for round in 0..60u64 {
                let (calls, s) = shapes[(round * 7 % 9) as usize];
                let number = round + 1;
                let passed = match round % 5 {
                    4 => flights(&[round]),
                    2 => Passed { flights: Vec::new(), through: round },
                    _ => Passed::default(),
                };
                let mut ops = Vec::new();
                let kind = if round % 2 == 0 { SendKind::CardSync } else { SendKind::Other };
                if round % 3 == 0
                    && let Some((w, why)) = p.layer_send_as(kind, round / 4)
                {
                    ops.push(Op::DirectWaits(w, why));
                }
                if round % 3 == 0 && kind == SendKind::CardSync && narrow.layer {
                    ops.push(Op::Mark(p.sync_sent()));
                }
                ops.extend(p.plan(calls, number, &Shape { number, ..s }, round / 4, &passed).ops);
                check(&ops);
            }
        }
    }

    // The narrower waits (`DARNER_Q2_NARROW`).

    const BOTH: Narrow = Narrow { prelude: true, layer: true };
    const PRELUDE: Narrow = Narrow { prelude: true, layer: false };
    const LAYER: Narrow = Narrow { prelude: false, layer: true };
    const SIDE_FIRST: &[bool] = &[true, false];

    /// A submission whose only work of the layer's own is card copies.
    fn card(number: u64, title: Option<u32>) -> Shape<'static> {
        Shape { layer: true, kinds: K_CARD, ..shape(number, title) }
    }

    #[test]
    fn the_narrowing_is_read() {
        assert_eq!(parse_narrow(None), Narrow::default());
        assert_eq!(parse_narrow(Some("prelude")), PRELUDE);
        assert_eq!(parse_narrow(Some(" layer , prelude")), BOTH);
        assert_eq!(parse_narrow(Some("all")), BOTH);
        assert_eq!(parse_narrow(Some("nonsense")), Narrow::default());
        assert!(states_alone(PRE_STATES) && states_alone(PRE_STATES | PRE_LEGAL));
        assert!(!states_alone(0) && !states_alone(PRE_STATES | PRE_UPLOADS) && !states_alone(PRE_TWINS));
        assert_eq!(kinds_of(super::super::compute_queue::KEPT_CARD | super::super::compute_queue::KEPT_BACKS), K_CARD);
    }

    /// I1': a prelude of states alone heading a compute part runs on the
    /// side queue, which waits for the direct flight that names its texture;
    /// the compute part waits for the side queue, not for everything on the
    /// direct queue.
    #[test]
    fn a_prelude_of_states_alone_runs_on_the_side_queue() {
        let t = [0x10usize];
        let calls = [(0..1, D), (1..2, C)];
        let mut p = Planner::new(PRELUDE);
        let a = one(&mut p, D, 1, Shape { textures: &t, ..shape(1, TITLE_DIRECT) }, 0);
        one(&mut p, D, 2, shape(2, TITLE_DIRECT), 0);
        let s = p.plan(&calls, 3, &Shape { textures: &t, side: SIDE_FIRST, ..shape(3, TITLE_COMPUTE) }, 0, &Passed::default());
        assert_eq!(
            s.ops,
            vec![
                Op::SideWaitsHost(a.end.value, Why::Texture),
                Op::RunSide(0..1),
                Op::SignalSide(1),
                Op::ComputeWaitsSide(1, Why::Side),
                Op::Run(1..2, C),
                Op::SignalCompute(1),
                Op::SignalHost(3),
            ]
        );
        assert_eq!(s.end.engine, C);
        assert_eq!(s.parts, vec![Part { engine: C, at: 1, behind: 1 }], "behind direct part 1, not 2");
        assert_eq!(p.counts[N_SIDE_LEAD], 1);
        // Behind it: the compute queue needs no wait for value 1 again.
        let b = one(&mut p, C, 4, Shape { textures: &t, ..shape(4, TITLE_COMPUTE) }, 0);
        assert!(waits(&b).is_empty());
        // Without the switch: on the direct queue, the compute part behind all of it.
        let mut q = Planner::default();
        one(&mut q, D, 1, Shape { textures: &t, ..shape(1, TITLE_DIRECT) }, 0);
        one(&mut q, D, 2, shape(2, TITLE_DIRECT), 0);
        let s = q.plan(&calls, 3, &Shape { textures: &t, side: SIDE_FIRST, ..shape(3, TITLE_COMPUTE) }, 0, &Passed::default());
        assert_eq!(waits(&s), vec![Op::ComputeWaitsMark(1, Why::Part)]);
        assert_eq!(s.parts[1], Part { engine: C, at: 1, behind: 3 });
    }

    /// I1': the prelude stays on the direct queue where something asks the
    /// compute part to wait for all of it: work of the layer's own there
    /// since, of its own, a submission of ours, a part before it on the
    /// direct queue.
    #[test]
    fn a_prelude_stays_on_the_direct_queue_behind_layer_work() {
        let calls = [(0..1, D), (1..2, C)];
        let ran_side = |p: &Planned| p.ops.iter().any(|op| matches!(op, Op::RunSide(_)));
        let mut p = Planner::new(PRELUDE);
        p.layer_send();
        let a = p.plan(&calls, 1, &Shape { side: SIDE_FIRST, ..shape(1, TITLE_COMPUTE) }, 0, &Passed::default());
        assert!(!ran_side(&a));
        let b = p.plan(&calls, 2, &Shape { side: SIDE_FIRST, ..card(2, TITLE_COMPUTE) }, 0, &Passed::default());
        assert!(!ran_side(&b), "work of its own");
        let c = p.plan(&calls, 3, &Shape { side: SIDE_FIRST, ..shape(3, None) }, 0, &Passed::default());
        assert!(!ran_side(&c), "ours");
        one(&mut p, C, 4, shape(4, TITLE_COMPUTE), 0);
        let d = p.plan(
            &[(0..1, D), (1..2, C), (2..3, D), (3..4, C)],
            5,
            &Shape { side: &[false, false, true, false], ..shape(5, TITLE_COMPUTE) },
            0,
            &Passed::default(),
        );
        assert!(!ran_side(&d), "behind a direct part of its own");
        let e = p.plan(&calls, 6, &Shape { side: SIDE_FIRST, ..shape(6, TITLE_COMPUTE) }, 0, &Passed::default());
        assert!(ran_side(&e), "with nothing in the way");
    }

    /// I1': a prelude between two compute parts of a submission waits for
    /// the part before it.
    #[test]
    fn a_prelude_between_compute_parts_waits_for_the_one_before() {
        let mut p = Planner::new(PRELUDE);
        let s = p.plan(
            &[(0..1, D), (1..2, C), (2..3, D), (3..4, C)],
            1,
            &Shape { side: &[true, false, true, false], ..shape(1, TITLE_COMPUTE) },
            0,
            &Passed::default(),
        );
        assert_eq!(
            s.ops,
            vec![
                Op::RunSide(0..1),
                Op::SignalSide(1),
                Op::ComputeWaitsSide(1, Why::Side),
                Op::Run(1..2, C),
                Op::SignalCompute(1),
                Op::SideWaitsCompute(1, Why::Part),
                Op::RunSide(2..3),
                Op::SignalSide(2),
                Op::ComputeWaitsSide(2, Why::Side),
                Op::Run(3..4, C),
                Op::SignalCompute(2),
                Op::SignalHost(1),
            ]
        );
        assert_eq!(p.counts[N_SIDE_RUNS], 2);
    }

    /// I3': a direct submission whose only work of the layer's own is card
    /// copies waits for the latest compute flight with work of the layer's
    /// own not landed, not for one without; any other work waits for all.
    #[test]
    fn card_copies_wait_only_for_compute_flights_with_layer_work() {
        let mut p = Planner::new(LAYER);
        one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        let b = one(&mut p, D, 2, card(2, TITLE_DIRECT), 0);
        assert!(waits(&b).is_empty() && b.narrowed);
        assert_eq!((p.counts[N_DIRECT_NARROWED], p.counts[N_DIRECT_SKIPPED]), (1, 1));
        // A compute submission with card copies waits for all of the direct queue (its own rule).
        let x = one(&mut p, C, 3, card(3, TITLE_COMPUTE), 0);
        assert_eq!(waits(&x), vec![Op::ComputeWaitsMark(1, Why::Layer)]);
        let y = one(&mut p, D, 4, card(4, TITLE_DIRECT), 0);
        assert_eq!(waits(&y), vec![Op::DirectWaits(x.end.value, Why::Layer)]);
        // A compute part with no layer work after it: no wait.
        let z = one(&mut p, C, 5, shape(5, TITLE_COMPUTE), 0);
        assert!(waits(&z).is_empty());
        assert_eq!(p.counts[N_COMPUTE_NARROWED], 1);
        // Landed: nothing.
        let w = one(&mut p, D, 6, card(6, TITLE_DIRECT), 3);
        assert!(waits(&w).is_empty());
        // Uploads as well: everything.
        let u = one(&mut p, D, 7, Shape { layer: true, kinds: K_CARD | K_UPLOADS, ..shape(7, TITLE_DIRECT) }, 3);
        assert_eq!(waits(&u), vec![Op::DirectWaits(z.end.value, Why::Layer)]);
        assert!(!u.narrowed);
        let v = one(&mut p, C, 8, shape(8, TITLE_COMPUTE), 3);
        assert_eq!(waits(&v), vec![Op::ComputeWaitsMark(2, Why::Layer)]);
        // Without the switch the first one waits for all.
        let mut q = Planner::default();
        let a = one(&mut q, C, 1, shape(1, TITLE_COMPUTE), 0);
        let b = one(&mut q, D, 2, card(2, TITLE_DIRECT), 0);
        assert_eq!(waits(&b), vec![Op::DirectWaits(a.end.value, Why::Layer)]);
    }

    /// I3': a card sync waits for the latest compute flight with work of
    /// the layer's own; the next compute part waits for the mark behind the
    /// sync, not for what the direct queue was given after it.
    #[test]
    fn card_syncs_and_their_marks() {
        let mut p = Planner::new(LAYER);
        one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
        assert_eq!(p.layer_send_as(SendKind::CardSync, 0), None, "no compute flight with layer work");
        assert_eq!((p.counts[N_SYNC_NARROWED], p.counts[N_SYNC_SKIPPED]), (1, 1));
        let m = p.sync_sent();
        one(&mut p, D, 2, shape(2, TITLE_DIRECT), 0);
        let b = one(&mut p, C, 3, shape(3, TITLE_COMPUTE), 0);
        assert_eq!(waits(&b), vec![Op::ComputeWaitsMark(m, Why::Sync)]);
        assert_eq!(b.parts[0].behind, 0, "not behind direct submission 2");
        // Other sends: everything, both ways.
        assert_eq!(p.layer_send_as(SendKind::Other, 0), Some((b.end.value, Why::Send)));
        let c = one(&mut p, C, 4, shape(4, TITLE_COMPUTE), 0);
        assert_eq!(waits(&c), vec![Op::ComputeWaitsMark(m + 1, Why::Layer)]);
        // A compute flight with layer work: the sync waits for it.
        let d = one(&mut p, C, 5, card(5, TITLE_COMPUTE), 0);
        assert_eq!(p.layer_send_as(SendKind::CardSync, 0), Some((d.end.value, Why::Sync)));
        // Without the switch a card sync is any send.
        let mut q = Planner::default();
        let e = one(&mut q, C, 1, shape(1, TITLE_COMPUTE), 0);
        assert_eq!(q.layer_send_as(SendKind::CardSync, 0), Some((e.end.value, Why::Send)));
        let f = one(&mut q, C, 2, shape(2, TITLE_COMPUTE), 0);
        assert_eq!(waits(&f), vec![Op::ComputeWaitsMark(1, Why::Layer)]);
    }

    /// I1' with I3': a prelude on the side queue after a card sync: the side
    /// queue waits for the sync's mark.
    #[test]
    fn the_side_queue_waits_for_a_card_syncs_mark() {
        let mut p = Planner::new(BOTH);
        p.layer_send_as(SendKind::CardSync, 0);
        let m = p.sync_sent();
        one(&mut p, D, 1, shape(1, TITLE_DIRECT), 0);
        let s = p.plan(&[(0..1, D), (1..2, C)], 2, &Shape { side: SIDE_FIRST, ..shape(2, TITLE_COMPUTE) }, 0, &Passed::default());
        assert_eq!(waits(&s), vec![Op::SideWaitsMark(m, Why::Sync), Op::ComputeWaitsSide(1, Why::Side)]);
        assert_eq!(s.parts, vec![Part { engine: C, at: 1, behind: 0 }]);
    }

    /// `=check` with I3': a narrowed submission that may run beside card
    /// work on the compute queue is counted.
    #[test]
    fn the_check_counts_narrowed_card_copies_beside_card_work() {
        let writes = Arc::new(Touches { textures: vec![], writes: vec![(0, 16)], reads: vec![], picked: false, names: String::new() });
        let none = Arc::new(Touches { textures: vec![], writes: vec![], reads: vec![], picked: false, names: String::new() });
        let mut p = Planner::new(LAYER);
        let mut check = Check::default();
        let a = one(&mut p, C, 1, card(1, TITLE_COMPUTE), 0);
        check.add(Seen { number: 1, value: 1, parts: a.parts, touches: writes.clone(), narrowed: false, layer: true }, 0);
        let b = one(&mut p, D, 2, card(2, TITLE_DIRECT), 0);
        check.add(Seen { number: 2, value: 2, parts: b.parts, touches: none.clone(), narrowed: b.narrowed, layer: true }, 0);
        assert_eq!(check.counts[4], 0, "ordered behind 1");
        // One that left the wait out is counted.
        let forged = vec![Part { engine: D, at: 9, behind: 0 }];
        check.add(Seen { number: 3, value: 3, parts: forged, touches: none, narrowed: true, layer: true }, 0);
        assert_eq!(check.counts[4], 1);
    }

    /// The check: flights whose parts no wait orders, and what they share.
    #[test]
    fn the_check_finds_what_flights_running_at_once_share() {
        let touches = |textures: Vec<usize>, writes: Vec<(usize, usize)>, reads: Vec<(usize, usize)>| {
            Arc::new(Touches { textures, writes, reads, picked: false, names: String::new() })
        };
        let mut p = Planner::default();
        let mut check = Check::default();
        let mut add = |p: &mut Planner, number, engine, t: Arc<Touches>, s: Shape| {
            let planned = one(p, engine, number, Shape { number, ..s }, 0);
            check.add(Seen { number, value: number, parts: planned.parts, touches: t, narrowed: planned.narrowed, layer: s.layer }, 0);
        };
        // Compute 1 writes 0x100..0x200; direct 2 reads 0x180..0x190 with no wait between them.
        add(&mut p, 1, C, touches(vec![], vec![(0x100, 0x200)], vec![]), shape(1, TITLE_COMPUTE));
        add(&mut p, 2, D, touches(vec![], vec![], vec![(0x180, 0x190)]), shape(2, TITLE_DIRECT));
        // Direct 3 names texture 5, which compute 1 does not: nothing.
        add(&mut p, 3, D, touches(vec![5], vec![], vec![]), Shape { textures: &[5], ..shape(3, TITLE_DIRECT) });
        // Compute 4 names texture 5 too: the planner orders it behind 3.
        add(&mut p, 4, C, touches(vec![5], vec![], vec![]), Shape { textures: &[5], ..shape(4, TITLE_COMPUTE) });
        assert_eq!(check.counts[1], 0, "the texture is ordered");
        assert_eq!(check.counts[2], 1, "the memory is not");
        assert!(check.counts[0] >= 2);
        assert_eq!(hazard(&touches(vec![1, 3], vec![], vec![]), &touches(vec![2, 3], vec![], vec![])), Some(Hazard::Texture(3)));
        assert_eq!(hazard(&touches(vec![], vec![], vec![(0, 10)]), &touches(vec![], vec![], vec![(5, 6)])), None, "two reads");
    }

    #[test]
    fn parts_ordered_by_a_wait_are_not_looked_at() {
        let a = [Part { engine: C, at: 3, behind: 0 }];
        assert!(unordered(&a, &[Part { engine: D, at: 9, behind: 2 }]));
        assert!(!unordered(&a, &[Part { engine: D, at: 9, behind: 3 }]));
        assert!(!unordered(&a, &[Part { engine: C, at: 4, behind: 0 }]), "the same queue");
    }

    #[test]
    fn busy_time_and_time_beside_the_other_queue() {
        assert_eq!(busy(Vec::new(), Vec::new()), (0.0, 0.0, 0.0));
        let (compute, beside, direct) = busy(vec![(0.0, 2.0), (1.0, 3.0), (5.0, 6.0)], vec![(2.5, 5.5), (0.0, 0.5)]);
        assert!((compute - 4.0).abs() < 1e-9);
        assert!((beside - 1.5).abs() < 1e-9, "{beside}");
        assert!((direct - 3.5).abs() < 1e-9);
    }

    // I3'' (`DARNER_Q2_RANGES=1`).

    /// A direct submission whose layer work is `kinds`, with `uploads`.
    fn layer(number: u64, title: Option<u32>, kinds: u8, uploads: &'static [usize]) -> Shape<'static> {
        Shape { layer: true, kinds, uploads, ..shape(number, title) }
    }

    /// Uploads, steps on the card and card copies of a title direct
    /// submission wait for no compute flight that shares nothing with them;
    /// without the switch for all of the compute queue.
    #[test]
    fn ranged_layer_work_waits_only_for_what_it_shares() {
        let kinds = K_UPLOADS | K_STEPS;
        let mut p = Planner::with_ranges(Narrow::default(), true);
        one(&mut p, C, 1, Shape { textures: &[9], ..shape(1, TITLE_COMPUTE) }, 0);
        let a = one(&mut p, D, 2, layer(2, TITLE_DIRECT, kinds, &[7]), 0);
        assert!(waits(&a).is_empty());
        assert_eq!((p.rcounts[N_RANGED], p.rcounts[N_RANGED_FREE]), (1, 1));
        let mut q = Planner::default();
        let c = one(&mut q, C, 1, Shape { textures: &[9], ..shape(1, TITLE_COMPUTE) }, 0);
        let b = one(&mut q, D, 2, layer(2, TITLE_DIRECT, kinds, &[7]), 0);
        assert_eq!(waits(&b), vec![Op::DirectWaits(c.end.value, Why::Layer)]);
    }

    /// An upload of a texture a compute flight in the air names waits for
    /// it; a later compute part naming it waits for the upload (I4).
    #[test]
    fn an_upload_of_a_texture_a_flight_names_waits_for_it() {
        let mut p = Planner::with_ranges(Narrow::default(), true);
        let c = one(&mut p, C, 1, Shape { textures: &[7], ..shape(1, TITLE_COMPUTE) }, 0);
        let a = one(&mut p, D, 2, layer(2, TITLE_DIRECT, K_UPLOADS, &[7]), 0);
        assert_eq!(waits(&a), vec![Op::DirectWaits(c.end.value, Why::Texture)]);
        assert_eq!(p.rcounts[N_RANGED_WAITED], 1);
        let d = one(&mut p, C, 3, Shape { textures: &[7], ..shape(3, TITLE_COMPUTE) }, 0);
        assert_eq!(waits(&d), vec![Op::ComputeWaitsHost(2, Why::Texture)]);
        // Uploads alone: a compute part naming other textures waits for nothing.
        one(&mut p, D, 4, layer(4, TITLE_DIRECT, K_UPLOADS, &[8]), 0);
        let e = one(&mut p, C, 5, Shape { textures: &[6], ..shape(5, TITLE_COMPUTE) }, 0);
        assert!(waits(&e).is_empty());
    }

    /// Card copies among the work keep the wait of I3' for the latest
    /// compute flight with work of the layer's own; steps on the card make
    /// the next compute part wait for all of the direct queue.
    #[test]
    fn ranged_card_copies_and_steps_keep_their_waits() {
        let mut p = Planner::with_ranges(Narrow::default(), true);
        let c = one(&mut p, C, 1, Shape { layer: true, kinds: K_CARD, ..shape(1, TITLE_COMPUTE) }, 0);
        one(&mut p, C, 2, shape(2, TITLE_COMPUTE), 0);
        let a = one(&mut p, D, 3, layer(3, TITLE_DIRECT, K_CARD | K_UPLOADS, &[]), 0);
        assert_eq!(waits(&a), vec![Op::DirectWaits(c.end.value, Why::Layer)]);
        let b = one(&mut p, D, 4, layer(4, TITLE_DIRECT, K_STEPS, &[]), 0);
        assert!(waits(&b).is_empty());
        let d = one(&mut p, C, 5, shape(5, TITLE_COMPUTE), 0);
        assert_eq!(waits(&d), vec![Op::ComputeWaitsMark(1, Why::Layer)]);
    }

    /// Not ranged: a title compute submission's layer work, other kinds,
    /// ours: all of the compute queue as before.
    #[test]
    fn other_layer_work_still_waits_for_all() {
        for s in [
            layer(2, TITLE_COMPUTE, K_STEPS, &[]),
            layer(2, TITLE_DIRECT, K_STEPS | K_BESIDE, &[]),
            layer(2, TITLE_DIRECT, K_OWNED, &[]),
            Shape { kinds: K_OURS, ..layer(2, None, 0, &[]) },
        ] {
            let mut p = Planner::with_ranges(Narrow::default(), true);
            let c = one(&mut p, C, 1, shape(1, TITLE_COMPUTE), 0);
            let a = one(&mut p, D, 2, s, 0);
            assert_eq!(waits(&a).len(), 1, "{s:?}");
            assert!(matches!(waits(&a)[0], Op::DirectWaits(v, _) if v == c.end.value));
        }
    }

    // S4 (`DARNER_STRETCH_QUEUE`).

    fn direct_mark(full: bool, textures: &[usize]) -> CallMarks {
        CallMarks { stretch: false, full, textures: textures.to_vec() }
    }

    fn stretch_mark(full: bool, textures: &[usize]) -> CallMarks {
        CallMarks { stretch: true, full, textures: textures.to_vec() }
    }

    const D_S_D: [(std::ops::Range<usize>, Engine); 3] = [(0..1, D), (1..2, C), (2..3, D)];

    /// A direct call behind a stretch that shares nothing with it runs
    /// beside it; the submission's end waits for it.
    #[test]
    fn direct_work_runs_beside_a_stretch_up_to_the_end() {
        let marks = [direct_mark(false, &[1]), stretch_mark(false, &[2]), direct_mark(false, &[3])];
        let mut p = Planner::with_ranges(Narrow::default(), true);
        let s = p.plan(&D_S_D, 1, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(
            s.ops,
            vec![
                Op::Run(0..1, D),
                Op::Mark(1),
                Op::ComputeWaitsMark(1, Why::Part),
                Op::Run(1..2, C),
                Op::SignalCompute(1),
                Op::Run(2..3, D),
                Op::DirectWaits(1, Why::Stretch),
                Op::SignalHost(1),
            ]
        );
        assert_eq!(s.end.engine, D, "joined: the host fence covers the stretch");
        assert_eq!(stretch_pairs(&s.ops, &marks), (1, 0));
    }

    /// A stretch with a full barrier after its work, a direct call with one,
    /// a texture both name: the direct call waits for the stretch.
    #[test]
    fn a_direct_call_waits_for_a_stretch_it_may_depend_on() {
        for (stretch, direct) in [
            (stretch_mark(true, &[2]), direct_mark(false, &[3])),
            (stretch_mark(false, &[2]), direct_mark(true, &[3])),
            (stretch_mark(false, &[2, 5]), direct_mark(false, &[3, 5])),
        ] {
            let marks = [direct_mark(false, &[]), stretch.clone(), direct.clone()];
            let mut p = Planner::with_ranges(Narrow::default(), true);
            let s = p.plan(&D_S_D, 1, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
            let at = s.ops.iter().position(|op| *op == Op::Run(2..3, D)).unwrap();
            assert_eq!(s.ops[at - 1], Op::DirectWaits(1, Why::Stretch), "{stretch:?} {direct:?}");
            assert_eq!(stretch_pairs(&s.ops, &marks), (0, 0));
        }
    }

    /// Only the latest stretch a call depends on is waited for (the compute
    /// queue runs in order); a later free stretch stays beside.
    #[test]
    fn a_split_stretch_leaves_its_free_part_beside() {
        let calls = [(0..1, D), (1..2, C), (2..3, C), (3..4, D)];
        let marks = [direct_mark(false, &[]), stretch_mark(true, &[2]), stretch_mark(false, &[4]), direct_mark(false, &[3])];
        let mut p = Planner::with_ranges(Narrow::default(), true);
        let s = p.plan(&calls, 1, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        let at = s.ops.iter().position(|op| *op == Op::Run(3..4, D)).unwrap();
        assert_eq!(s.ops[at - 1], Op::DirectWaits(1, Why::Stretch));
        assert_eq!(stretch_pairs(&s.ops, &marks), (1, 0), "beside the second part");
        assert!(s.ops.ends_with(&[Op::DirectWaits(2, Why::Stretch), Op::SignalHost(1)]));
    }

    /// A submission ending on a stretch ends on the direct queue behind it
    /// (the title's next submission to its queue comes after all of it); one
    /// heading with a stretch has it behind all the direct work before.
    #[test]
    fn a_submissions_stretches_end_and_begin_in_the_title_order() {
        let marks = [direct_mark(false, &[]), stretch_mark(false, &[2])];
        let mut p = Planner::with_ranges(Narrow::default(), true);
        let s = p.plan(&D_S_D[..2], 7, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(s.end.engine, D);
        assert!(s.ops.ends_with(&[Op::SignalCompute(1), Op::DirectWaits(1, Why::Stretch), Op::SignalHost(7)]));
        assert!(p.book.is_empty());
        let first = [stretch_mark(false, &[2]), direct_mark(false, &[3])];
        let mut q = Planner::with_ranges(Narrow::default(), true);
        one(&mut q, D, 1, shape(1, TITLE_DIRECT), 0);
        let t = q.plan(&[(0..1, C), (1..2, D)], 2, &Shape { stretch: &first, ..shape(2, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(t.ops[..2], [Op::Mark(1), Op::ComputeWaitsMark(1, Why::Part)]);
        assert_eq!(stretch_pairs(&t.ops, &first), (1, 0));
    }

    /// A planner as with `DARNER_FRAME_BESIDE=1` (R1).
    fn beside_planner() -> Planner {
        Planner { beside: true, ..Planner::with_ranges(Narrow::default(), true) }
    }

    /// R1: a submission whose last call is a stretch ends on the compute
    /// queue, its signal the end, with no join of the direct queue; it lands
    /// by the compute fence (I5).
    #[test]
    fn lighting_ends_on_compute_without_a_join() {
        let marks = [direct_mark(false, &[]), stretch_mark(true, &[2])];
        let mut p = beside_planner();
        let s = p.plan(&D_S_D[..2], 7, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(
            s.ops,
            vec![Op::Run(0..1, D), Op::Mark(1), Op::ComputeWaitsMark(1, Why::Part), Op::Run(1..2, C), Op::SignalCompute(1), Op::SignalHost(7)]
        );
        assert_eq!(s.end, End { engine: C, value: 1, at: 1 });
        assert_eq!(p.seq_at(7), 1);
        assert_eq!(p.prefix(7, 0), 6, "not landed before the compute fence");
        assert_eq!(p.prefix(7, 1), 7);
    }

    /// R1: the next direct call, of a later submission, waits on the card
    /// for the end of the one before; once only.
    #[test]
    fn next_direct_call_of_the_frame_waits_for_open_stretches() {
        let marks = [direct_mark(false, &[]), stretch_mark(false, &[2])];
        let mut p = beside_planner();
        p.plan(&D_S_D[..2], 7, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        let t = p.plan(&[(0..1, D)], 8, &shape(2, TITLE_DIRECT), 0, &Passed::default());
        assert_eq!(t.ops, vec![Op::DirectWaits(1, Why::Stretch), Op::Run(0..1, D), Op::SignalHost(8)]);
        let u = p.plan(&[(0..1, D)], 9, &shape(3, TITLE_DIRECT), 0, &Passed::default());
        assert_eq!(u.ops, vec![Op::Run(0..1, D), Op::SignalHost(9)]);
    }

    /// Chaining: stretches of consecutive submissions with no direct work
    /// between follow each other on the compute queue with no wait; a direct
    /// call after them waits for the one before its own submission and runs
    /// beside its own free stretch (S4); every wait is for a value signalled
    /// before it.
    #[test]
    fn consecutive_stretches_chain_on_the_compute_queue() {
        let mut p = beside_planner();
        let a = [direct_mark(false, &[]), stretch_mark(false, &[2])];
        p.plan(&D_S_D[..2], 7, &Shape { stretch: &a, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        let b = [stretch_mark(false, &[4])];
        let s = p.plan(&[(0..1, C)], 8, &Shape { stretch: &b, ..shape(2, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(s.ops, vec![Op::Run(0..1, C), Op::SignalCompute(2), Op::SignalHost(8)]);
        let c = [stretch_mark(false, &[5]), direct_mark(false, &[3])];
        let t = p.plan(&[(0..1, C), (1..2, D)], 9, &Shape { stretch: &c, ..shape(3, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(
            t.ops,
            vec![
                Op::Run(0..1, C),
                Op::SignalCompute(3),
                Op::DirectWaits(2, Why::Stretch),
                Op::Run(1..2, D),
                Op::DirectWaits(3, Why::Stretch),
                Op::SignalHost(9),
            ]
        );
        assert_eq!(t.end.engine, D, "its last call direct: joined at the end as before");
        assert_eq!(p.seq_at(8), 2);
    }

    /// A list cut into direct, compute and direct pieces plans as without
    /// `DARNER_FRAME_BESIDE`: its last call is direct.
    #[test]
    fn a_direct_stretch_direct_cut_plans_as_before() {
        let marks = [direct_mark(false, &[1]), stretch_mark(false, &[2]), direct_mark(false, &[3])];
        let mut p = Planner::with_ranges(Narrow::default(), true);
        let mut q = beside_planner();
        let s = p.plan(&D_S_D, 1, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        let t = q.plan(&D_S_D, 1, &Shape { stretch: &marks, ..shape(1, TITLE_DIRECT) }, 0, &Passed::default());
        assert_eq!(s.ops, t.ops);
        assert_eq!(s.end, t.end);
    }

    /// The calls as the stretches see them, and the cuts they need.
    #[test]
    fn calls_are_marked_and_cut_for_the_stretches() {
        let run = |raw, kind, full, textures: &[usize]| RunMarks { raw, kind, full, textures: textures.to_vec(), programs: Vec::new(), ties: None };
        // prelude(10), run 10 (direct), run 20 (stretch, full), run 30
        // (stretch), prelude(40), run 40 (direct, full barrier), compare 99.
        let raws = [1, 10, 20, 30, 2, 40, 99];
        let engines = [D, D, C, C, D, D, D];
        let runs =
            [run(10, 0, false, &[1]), run(20, 2, false, &[2]), run(30, 1, false, &[3]), run(40, 0, true, &[4])];
        let cuts = stretch_cuts(&engines, &raws, &runs, &[]);
        assert_eq!(cuts, vec![3, 6]);
        let calls = calls(&engines, &cuts);
        assert_eq!(calls, vec![(0..2, D), (2..3, C), (3..4, C), (4..6, D), (6..7, D)]);
        let marks = call_marks(&calls, &raws, &runs);
        assert_eq!(marks[0], direct_mark(false, &[1]));
        assert_eq!(marks[1], stretch_mark(true, &[2]));
        assert_eq!(marks[2], stretch_mark(false, &[3]));
        assert_eq!(marks[3], direct_mark(true, &[4]));
        assert_eq!(marks[4], direct_mark(true, &[]), "work of the layer's own: full");
    }
}
