//! The mesh pre-pass's runs (`DARNER_MESH_PREPASS=1` or `=auto`, `crate::mesh_prepass`): a
//! list's mesh draws, direct and indirect, are held back, each with the binding the title gave
//! it, with the state the title sets straight onto the list between them, until the run ends;
//! then every taken draw's compute twin is recorded, one barrier, and every held draw and
//! setting in the title's order: a taken draw with its thin mesh program, any other as the
//! title gave it.
//!
//! What a run holds: mesh draws (`DispatchMesh`), mesh executions of one record with no count
//! whose record is clamped in a batch (`crate::indirect::batch`: its place is the execution's
//! own for the whole recording, and the clamp writes its twin's dispatch beside it), and the
//! viewports, scissors, topology, blend factor, stencil reference and depth bounds
//! ([`SetState`]). Calls that only change what the next draw binds (pipeline, heaps, root
//! constants, tables and views, buffers, the sample mask) record nothing: each held draw keeps
//! what it had of them ([`Held`]).
//!
//! When a run ends (`crate::mesh_prepass::End`): before anything else of the title's is
//! recorded into the list. Every title call that records goes through
//! `crate::list::host_list`, which records the run first (a dispatch, a draw that is not a mesh
//! draw, a barrier, a copy, a clear, a query, the list's close or reset), as do render targets
//! (`crate::list`'s `with_set_state`: their descriptors are read when they are set) and an
//! indirect execution a run does not hold. Our own work recorded while a run is held (the
//! argument clamps of later executions, their waits) is compute that writes nothing a held draw
//! reads: it goes ahead of the held draws.
//!
//! Order (the invariants): the held draws and settings are recorded in the title's order. The
//! twins go ahead of the draws before them in the run: a twin reads what its draw reads (the
//! title's buffers and tables, its clamped arguments) and writes only the run's records, and
//! the draws it passes are graphics work, which writes render targets and depth, never the
//! buffers or textures the mesh programs read (the title cannot read what it renders in the
//! same pass without a barrier, which ends the run). An indirect draw's twin reads the groups
//! the clamp bounded (its own place's second half), so no record is read before it is clamped;
//! the one barrier after the twins comes before any thin draw reads a record.
//!
//! What a held draw reads: its twin and its draw are bound at the run's end from the binding it
//! had, so the descriptors, constants and title memory they read are as they are then, not at
//! the draw. Nothing that records came between (it would have ended the run), and on the
//! console the card reads them when the list runs, later still: the title cannot change them
//! before that and keep its own picture (as `crate::indirect::merge` holds executions).
//!
//! The records: one buffer a recording ([`Records`], from the card's scratch pool, given back
//! once the list has run), which its runs take in turn; a run after one that read it moves it
//! back to unordered access first, which waits for that run's thin draws (the runs are on one
//! queue, but nothing else orders a write after their reads).
//!
//! shortcut: under `DARNER_TABLEFILL` a table's fill version is the list's latest, not the
//! draw's, so no draw is held.

use super::*;
use crate::mesh_prepass::{Admit, End, Not, Plan};

/// Whether an indirect execution of `signature` (kind, stride, records; with a count buffer if
/// `counted`) may join a list's run: a mesh execution of one record with no count.
pub(super) fn holdable((kind, _, max): (u32, u32, u32), counted: bool) -> bool {
    const MESH: u32 = 10;
    kind == MESH && max == 1 && !counted
}

/// What a held draw draws.
pub(super) enum Draw {
    /// `DispatchMesh` of these groups.
    Direct([u32; 3]),
    /// An execution of the clamped record at `at` of `args` (a batch's buffer of the list's).
    Indirect { args: ID3D12Resource, at: u64 },
}

/// A taken draw's twin and thin pipelines and its records: their base in the run's buffer and
/// the groups that have one.
struct Taken {
    prepass: crate::pipeline::HostPrepass,
    base: u32,
    slots: u32,
}

/// A draw held back: what the title had bound for it, what it draws, and the pipelines and
/// records of its twin if the run takes it.
pub(super) struct Held {
    pipeline: usize,
    sample_mask: Option<u64>,
    heaps: [usize; 2],
    graphics: Vec<Root>,
    draw: Draw,
    taken: Option<Taken>,
    /// `DARNER_MESH_PREPASS=auto`: drawn as it is between two timestamps
    /// (`crate::cardmeter::Kind::Probe`), for its program's key.
    probe: Option<u32>,
}

/// State the title sets straight onto the list that a run holds in its place among its draws.
pub(crate) enum SetState {
    Topology(u32),
    Viewports(Vec<D3D12_VIEWPORT>),
    Scissors(Vec<RECT>),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    DepthBounds(f32, f32),
}

impl SetState {
    /// Set on `list` as the title's call would have.
    pub(crate) fn apply(self, list: &HostList, s: &mut State) {
        match self {
            SetState::Topology(t) => s.set_topology(list, t),
            SetState::Viewports(v) => s.set_viewports(list, &v),
            SetState::Scissors(r) => s.set_scissors(list, &r),
            SetState::BlendFactor(f) => s.set_blend_factor(list, f.as_ref()),
            SetState::StencilRef(r) => s.set_stencil_ref(list, r),
            SetState::DepthBounds(min, max) => s.set_depth_bounds(list, min, max),
        }
    }
}

/// What a run holds, in the title's order.
enum Item {
    Draw(Held),
    Set(SetState),
}

/// A list's run.
pub(super) struct Run {
    /// The host list it is recorded into (its address and recording).
    list: (usize, u64),
    plan: Plan,
    items: Vec<Item>,
    held: crate::mesh_prepass::Held,
}

impl Run {
    fn new(list: (usize, u64)) -> Run {
        Run { list, plan: Plan::default(), items: Vec::new(), held: Default::default() }
    }
}

/// A recording's buffer of records ([`State::records_for`]).
pub(crate) struct Records {
    /// The host list and recording it is of.
    list: (usize, u64),
    buffer: ID3D12Resource,
    gpu: u64,
    bytes: u64,
    /// A run left it readable: the next moves it back to unordered access first.
    read: bool,
}

/// The title's binding a run's draw restores, and the one the run's end gives back.
struct Binding {
    pipeline: usize,
    sample_mask: Option<u64>,
    heaps: [usize; 2],
}

/// What a held draw got at its run's end.
#[derive(Clone, Copy, PartialEq)]
enum Twin {
    Written,
    Skipped,
    None,
}

/// The host list `list` as a run's key.
fn here(list: &HostList) -> (usize, u64) {
    (std::ptr::from_ref(list) as usize, list.recording())
}

impl State {
    /// Whether the list holds a run back.
    pub(crate) fn mesh_run_held(&self) -> bool {
        self.mesh_run.is_some()
    }

    /// The list's run, held in `list`'s recording and with room for one more item: a run of
    /// another recording, or a full one, is recorded first.
    fn run_here(&mut self, list: &HostList) -> &mut Run {
        let here = here(list);
        if self.mesh_run.as_ref().is_some_and(|run| run.list != here) {
            // (Every call that leaves a recording records the run first: not met.)
            once!("a mesh pre-pass run outlived its recording: recorded into the next");
            self.flush_mesh_run(list, End::Recorded);
        }
        if self.mesh_run.as_ref().is_some_and(|run| run.items.len() >= crate::mesh_prepass::RUN_HELD) {
            self.flush_mesh_run(list, End::Cap);
        }
        self.mesh_run.get_or_insert_with(|| Run::new(here))
    }

    /// `set` held in the list's run, if one is held; else given back to be set now (a full run
    /// is recorded first).
    pub(crate) fn mesh_hold_set(&mut self, list: &HostList, set: SetState) -> Result<(), SetState> {
        if self.mesh_run.as_ref().is_some_and(|run| run.items.len() >= crate::mesh_prepass::RUN_HELD || run.list != here(list)) {
            self.flush_mesh_run(list, End::Cap);
        }
        let Some(run) = self.mesh_run.as_mut() else {
            return Err(set);
        };
        run.items.push(Item::Set(set));
        run.held.sets += 1;
        Ok(())
    }

    /// Whether the pre-pass takes a draw of the bound pipeline of `with_records` groups with
    /// records (a direct draw's groups, an indirect draw's slot); `grid`: its groups fit a
    /// dispatch. Where its records fit no more in the list's run, the run is recorded and a new
    /// one takes them.
    fn mesh_take(&mut self, list: &HostList, with_records: u32, grid: bool) -> Option<Taken> {
        let pipeline = self.pipeline as This;
        if !crate::pipeline::prepass_taken(pipeline) {
            return None;
        }
        let not = if mesh_test() != 0 || !mesh_kept(self.pipeline) {
            Some(Not::Test)
        } else if sample_mask_on() && self.pixel_mask().is_some() {
            Some(Not::Masked)
        } else if !grid {
            Some(Not::Grid)
        } else {
            None
        };
        let prepass = match not {
            Some(not) => Err(not),
            None => crate::pipeline::host_prepass(pipeline).ok_or(Not::Unmade),
        };
        let prepass = match prepass {
            Ok(prepass) => prepass,
            Err(not) => {
                crate::mesh_prepass::not_taken(not);
                return None;
            }
        };
        let (room, cap) = (crate::mesh_prepass::run_bytes(), crate::mesh_prepass::RUN_DRAWS);
        let rb = prepass.record_bytes;
        let admitted = match self.run_here(list).plan.admit(with_records, rb, room, cap) {
            Admit::Ends(end) => {
                self.flush_mesh_run(list, end);
                self.run_here(list).plan.admit(with_records, rb, room, cap)
            }
            other => other,
        };
        match admitted {
            Admit::At(base) => Some(Taken { prepass, base, slots: with_records }),
            // (A new run takes what fits a run: not met.)
            Admit::Ends(_) => {
                crate::mesh_prepass::not_taken(Not::TooBig);
                None
            }
            Admit::Never(not) => {
                crate::mesh_prepass::not_taken(not);
                None
            }
        }
    }

    /// `draw` held in the list's run, taken or as it is.
    fn hold(&mut self, list: &HostList, draw: Draw, taken: Option<Taken>) {
        let probe = match taken {
            Some(_) => None,
            None => crate::pipeline::prepass_probe(self.pipeline as This),
        };
        let held = Held {
            pipeline: self.pipeline,
            sample_mask: self.sample_mask,
            heaps: self.heaps,
            graphics: self.graphics.clone(),
            draw,
            taken,
            probe,
        };
        let run = self.run_here(list);
        match (&held.taken, &held.draw) {
            (Some(_), Draw::Direct(_)) => run.held.direct += 1,
            (Some(_), Draw::Indirect { .. }) => run.held.indirect += 1,
            (None, _) => run.held.plain += 1,
        }
        run.items.push(Item::Draw(held));
    }

    /// Whether the mesh draw of `groups` is held back in the list's run (taken or as it is);
    /// false for a draw to record as the title gave it now, after the run, which was recorded.
    pub(super) fn mesh_join(&mut self, list: &HostList, groups: [u32; 3]) -> bool {
        if crate::tablefill::active() {
            if crate::pipeline::prepass_taken(self.pipeline as This) {
                crate::mesh_prepass::not_taken(Not::Tables);
            }
            self.flush_mesh_run(list, End::Mesh);
            return false;
        }
        self.run_here(list);
        let grid = groups[1] == 1
            && groups[2] == 1
            && (1..=D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION).contains(&groups[0]);
        let taken = self.mesh_take(list, groups[0], grid);
        // (It may write the arguments a window holds clamped, as any mesh draw.)
        self.window = None;
        self.hold(list, Draw::Direct(groups), taken);
        true
    }

    /// Whether the mesh execution of the clamped record at `at` of `args` (a batch's place,
    /// `crate::indirect::batch`) is held back in the list's run; false for one to record now,
    /// after the run (the caller records the run).
    pub(super) fn mesh_hold_indirect(&mut self, list: &HostList, args: &ID3D12Resource, at: u64) -> bool {
        if crate::tablefill::active() {
            if crate::pipeline::prepass_taken(self.pipeline as This) {
                crate::mesh_prepass::not_taken(Not::Tables);
            }
            return false;
        }
        // An execution `crate::indirect::merge` holds back is the title's earlier: first.
        list.flush_indirect();
        self.run_here(list);
        let taken = self.mesh_take(list, crate::mesh_prepass::slot(), true);
        self.hold(list, Draw::Indirect { args: args.clone(), at }, taken);
        true
    }

    /// The recording's buffer for a run of `bytes` of records: the one it has if it holds them,
    /// else a new one (the old one stays the list's until it has run). With its GPU address and
    /// whether a run before left it readable.
    fn records_for(&mut self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64, bool)> {
        let here = here(list);
        if let Some(r) = &self.mesh_records
            && r.list == here
            && r.bytes >= bytes
        {
            return Some((r.buffer.clone(), r.gpu, r.read));
        }
        let size = crate::mesh_prepass::buffer_bytes(bytes);
        // Common when taken (the twins' writes promote it), given back once the list has run.
        let buffer = list.copy_scratch(size)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        self.mesh_records = Some(Records { list: here, buffer: buffer.clone(), gpu, bytes: size, read: false });
        Some((buffer, gpu, false))
    }

    /// Records the list's run, if one is held: every taken draw's twin, one barrier, then every
    /// held draw and setting in the title's order (a taken draw with its thin program, any other
    /// as the title gave it). A run of fewer taken draws than `DARNER_MESH_PREPASS_RUN_MIN`
    /// records no twins. The title's binding is as it was afterwards.
    pub(crate) fn flush_mesh_run(&mut self, list: &HostList, end: End) {
        let Some(run) = self.mesh_run.take() else {
            return;
        };
        if run.items.is_empty() {
            return;
        }
        let now = self.binding();
        let twins = crate::mesh_prepass::twins_wanted(run.plan.draws, crate::mesh_prepass::run_min());
        let records = if twins { self.records_for(list, run.plan.bytes) } else { None };
        if twins && records.is_none() {
            crate::mesh_prepass::not_taken(Not::Buffer);
        }
        crate::mesh_prepass::ended(end, run.held, run.plan.bytes, records.is_some());
        let mut got = vec![Twin::None; run.items.len()];
        if let Some((buffer, gpu, read)) = &records {
            self.twins(list, &run.items, (buffer, *gpu, *read), &mut got);
        }
        // `DARNER_MESH_CENSUS=1`: this run's taken draws, if it is one the census samples.
        let mut samples = (got.contains(&Twin::Written) && crate::mesh_prepass::census_due()).then(Vec::new);
        for (item, twin) in run.items.into_iter().zip(got) {
            let d = match item {
                Item::Set(set) => {
                    set.apply(list, self);
                    continue;
                }
                Item::Draw(d) => d,
            };
            self.restore(&Binding { pipeline: d.pipeline, sample_mask: d.sample_mask, heaps: d.heaps });
            let pipeline = d.pipeline;
            self.graphics = d.graphics;
            match (twin, &records, d.taken.as_ref().and_then(|t| Some((t, t.prepass.pipelines()?)))) {
                (Twin::Written, Some((_, gpu, _)), Some((t, (thin, _)))) => {
                    self.prepass_bind = Some((*gpu, t.base, t.slots));
                    self.thin_draw(list, &d.draw, thin);
                    if let Some(samples) = &mut samples
                        && let Some(program) = crate::pipeline::mesh_program(pipeline as This)
                    {
                        let indirect = matches!(d.draw, Draw::Indirect { .. });
                        let args = match &d.draw {
                            Draw::Indirect { args, at } => Some((args.clone(), *at)),
                            Draw::Direct(_) => None,
                        };
                        samples.push((crate::mesh_prepass::Sample { program, base: t.base, slots: t.slots, indirect }, args));
                    }
                }
                (Twin::Skipped, ..) => {}
                (_, records, taken) => {
                    if records.is_some() && taken.is_some() {
                        crate::mesh_prepass::not_taken(Not::Bind);
                    }
                    self.prepass_bind = None;
                    self.plain_draw(list, &d.draw, d.probe);
                }
            }
        }
        self.prepass_bind = None;
        if let (Some(samples), Some((buffer, ..))) = (samples, &records)
            && !samples.is_empty()
        {
            census_copy(list, buffer, samples);
        }
        self.restore(&now.0);
        self.graphics = now.1;
    }

    /// The twins of a run's taken draws into its records' buffer (`buffer`, `gpu`; `read`: a
    /// run before left it readable), and the one barrier after them; what each draw got in
    /// `got`.
    fn twins(&mut self, list: &HostList, items: &[Item], (buffer, gpu, read): (&ID3D12Resource, u64, bool), got: &mut [Twin]) {
        const DISPATCH: u32 = 2;
        let mut writable = !read;
        // The twins bind each draw's graphics roots on the compute side.
        let compute = std::mem::take(&mut self.compute);
        for (item, got) in items.iter().zip(got.iter_mut()) {
            let Item::Draw(d) = item else {
                continue;
            };
            let Some(t) = &d.taken else {
                continue;
            };
            let Some((_, p)) = t.prepass.pipelines() else {
                continue;
            };
            self.restore(&Binding { pipeline: d.pipeline, sample_mask: d.sample_mask, heaps: d.heaps });
            if crate::gpuskip::skip_pipeline(self.pipeline as This, false) {
                *got = Twin::Skipped;
                continue;
            }
            self.compute.clone_from(&d.graphics);
            self.prepass_bind = Some((gpu, t.base, t.slots));
            // Our barriers for it wait for it (`DARNER_BARRIER_BATCH`).
            let _queue = crate::barstat::queue_here();
            if !self.bind(list, p, true) {
                continue;
            }
            if !writable {
                // The run before read it: its thin draws first.
                // SAFETY: an open list; the list holds the buffer, which that run left readable.
                unsafe {
                    crate::barstat::rb(
                        &list.list,
                        &[crate::host::transition(
                            buffer,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )],
                    )
                };
                writable = true;
            }
            match &d.draw {
                Draw::Direct(groups) => {
                    crate::barstat::work(&list.list, crate::barstat::Work::Dispatch);
                    // SAFETY: an open list with the twin's pipeline and binding set; a group count
                    // within a dispatch's (`mesh_join`).
                    unsafe { list.list.Dispatch(groups[0], 1, 1) };
                }
                Draw::Indirect { args, at } => {
                    let Some(signature) = host_signature(DISPATCH, 12) else {
                        continue;
                    };
                    crate::barstat::work(&list.list, crate::barstat::Work::Dispatch);
                    // SAFETY: an open list with the twin's pipeline and binding set; the batch's
                    // buffer is the list's and readable as arguments since its clamp, which wrote
                    // the twin's dispatch (at most the slot's groups) at its place's second half.
                    unsafe {
                        list.list.ExecuteIndirect(signature, 1, args, at + u64::from(crate::indirect::batch::TWIN_AT), None, 0)
                    };
                }
            }
            *got = Twin::Written;
            crate::mesh_prepass::twin_dispatched(matches!(d.draw, Draw::Indirect { .. }));
        }
        self.compute = compute;
        // The compute side holds the twins' root signature and arguments, not the title's: the
        // next dispatch sets its own.
        self.host_roots[1] = 0;
        self.host_pipeline = 0;
        self.root_args.clear_compute();
        if got.contains(&Twin::Written) {
            // The one barrier: the twins' writes, before any thin draw reads them.
            // SAFETY: an open list; the list holds the buffer (`copy_scratch`), which the twins
            // left in unordered access.
            unsafe {
                crate::barstat::rb(
                    &list.list,
                    &[crate::host::transition(
                        buffer,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )],
                )
            };
            if let Some(r) = &mut self.mesh_records {
                r.read = true;
            }
        } else if writable && read {
            // (moved to unordered access for a twin that then did not run)
            if let Some(r) = &mut self.mesh_records {
                r.read = false;
            }
        }
    }

    /// The title's binding now: what [`State::restore`] gives back, and its graphics roots.
    fn binding(&self) -> (Binding, Vec<Root>) {
        (
            Binding { pipeline: self.pipeline, sample_mask: self.sample_mask, heaps: self.heaps },
            self.graphics.clone(),
        )
    }

    /// The title's pipeline, sample mask and heaps as `b` has them (the graphics roots are the
    /// caller's to set).
    fn restore(&mut self, b: &Binding) {
        self.pipeline = b.pipeline;
        self.sample_mask = b.sample_mask;
        if self.heaps != b.heaps {
            self.heaps = b.heaps;
            self.heap_memo = Default::default();
        }
    }

    /// A held draw as the title gave it, its binding restored; `probe`: between two timestamps
    /// for `=auto` (`crate::mesh_prepass::probe_read`).
    fn plain_draw(&mut self, list: &HostList, draw: &Draw, probe: Option<u32>) {
        let span = probe.map(|key| {
            let groups = match draw {
                Draw::Direct(g) => g[0].saturating_mul(g[1]).saturating_mul(g[2]),
                Draw::Indirect { .. } => 0,
            };
            crate::cardmeter::begin(&list.list, crate::cardmeter::Kind::Probe(key, groups))
        });
        match draw {
            Draw::Direct(groups) => self.dispatch_mesh_plain(list, *groups),
            Draw::Indirect { args, at } => self.indirect_mesh(list, args, *at, None),
        }
        if let Some(span) = span {
            crate::cardmeter::end(&list.list, span);
        }
    }

    /// A held draw with the thin pipeline `thin`, its binding restored, as
    /// [`State::dispatch_mesh_plain`] (or the title's execution) draws with the title's.
    fn thin_draw(&mut self, list: &HostList, draw: &Draw, thin: &HostPipeline) {
        let groups = match draw {
            Draw::Direct(groups) => groups[0],
            Draw::Indirect { args, at } => return self.indirect_mesh(list, args, *at, Some(thin)),
        };
        // Our barriers for the draw wait for it (`DARNER_BARRIER_BATCH`).
        let _queue = crate::barstat::queue_here();
        let ran = self.prepare_pipeline(list, thin, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    crate::barstat::work(&list.list, crate::barstat::Work::Other);
                    // SAFETY: an open list with the thin pipeline and its binding set; a group
                    // count within a dispatch's.
                    unsafe { l6.DispatchMesh(groups, 1, 1) };
                    self.drew(Some(thin));
                    self.finish_depth_writes(list);
                    crate::tally::add(&DRAWN, 1);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            list.taint_queries();
            not_run(self.pipeline as This);
        }
    }

    /// A held mesh execution of the clamped record at `at` of `args`, with `thin` in its mesh
    /// program's place or the title's pipeline (`None`), as `State::execute_indirect` records
    /// one it does not hold.
    fn indirect_mesh(&mut self, list: &HostList, args: &ID3D12Resource, at: u64, thin: Option<&HostPipeline>) {
        const MESH: u32 = 10;
        // (`DARNER_ROOT_ARG_SKIP`: around an execution, the host list's arguments are not known.)
        self.root_args.clear();
        // Our barriers for it wait for it (`DARNER_BARRIER_BATCH`).
        let _queue = crate::barstat::queue_here();
        let ran = host_signature(MESH, 12).is_some_and(|signature| {
            let prepared = match thin {
                Some(thin) => self.prepare_pipeline(list, thin, false, true),
                None => self.prepare_for(list, false, true),
            };
            if !prepared {
                return false;
            }
            self.mesh_scissor(list, true);
            crate::barstat::work(&list.list, crate::barstat::Work::Other);
            // SAFETY: an open list with everything set; the batch's buffer is the list's and
            // readable as arguments since its clamp; the signature is cached.
            unsafe { list.list.ExecuteIndirect(signature, 1, args, at, None, 0) };
            self.mesh_scissor(list, false);
            match thin {
                Some(thin) => self.drew(Some(thin)),
                None => self.drew(crate::pipeline::host_pipeline(self.pipeline as This)),
            }
            self.finish_depth_writes(list);
            crate::tally::add(&DRAWN, 1);
            true
        });
        if !ran {
            list.taint_queries();
            not_run(self.pipeline as This);
        }
        self.root_args.clear();
    }
}

/// `DARNER_MESH_CENSUS=1`: after a sampled run's draws, its taken draws' group 0 headers from
/// the records' buffer (left readable by the run), and an indirect draw's clamped record from
/// its batch's buffer, to a read-back of [`crate::mesh_prepass::SAMPLE_BYTES`] a draw, read
/// when its list has long run (`crate::mesh_prepass::census_taken`). The buffers are moved to
/// be copied from and back, which waits for the draws: only in the census, one run in many.
fn census_copy(list: &HostList, buffer: &ID3D12Resource, samples: Vec<(crate::mesh_prepass::Sample, Option<(ID3D12Resource, u64)>)>) {
    use crate::mesh_prepass::SAMPLE_BYTES;
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(back) = host.read_back_buffer(samples.len() as u64 * SAMPLE_BYTES) else {
        return;
    };
    list.keep(&back);
    let (read, args, source) = (
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // Each batch buffer once.
    let mut batches: Vec<&ID3D12Resource> = Vec::new();
    for (_, a) in &samples {
        if let Some((a, _)) = a
            && !batches.iter().any(|b| b.as_raw() == a.as_raw())
        {
            batches.push(a);
        }
    }
    let there: Vec<D3D12_RESOURCE_BARRIER> = std::iter::once(crate::host::transition(buffer, read, source))
        .chain(batches.iter().map(|b| crate::host::transition(b, args, source)))
        .collect();
    let back_again: Vec<D3D12_RESOURCE_BARRIER> = std::iter::once(crate::host::transition(buffer, source, read))
        .chain(batches.iter().map(|b| crate::host::transition(b, source, args)))
        .collect();
    // SAFETY: an open list; the list holds every buffer; the records' buffer is in the state
    // the run's barrier left it in, the batches' readable as arguments since their clamps, the
    // read-back in the copy destination's.
    unsafe {
        crate::barstat::rb(&list.list, &there);
        crate::barstat::work(&list.list, crate::barstat::Work::Other);
        for (i, (s, a)) in samples.iter().enumerate() {
            let to = i as u64 * SAMPLE_BYTES;
            list.list.CopyBufferRegion(&back, to, buffer, u64::from(s.base), 16);
            if let Some((a, at)) = a {
                list.list.CopyBufferRegion(&back, to + 16, a, *at, 12);
            }
        }
        crate::barstat::rb(&list.list, &back_again);
    }
    crate::mesh_prepass::census_taken(back, samples.into_iter().map(|(s, _)| s).collect());
}
