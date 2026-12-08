//! `DARNER_MESH_PREPASS=1` (`emit/mesh_prepass.rs`): a mesh program lowered as its compute
//! twin. The body is the mesh program's, instruction for instruction, up to its outputs: where
//! the mesh program sets its counts, writes a vertex or primitive row or emits a primitive's
//! indices, the twin stores the same dwords to its group's record in the root UAV
//! `u<SLOT_MESH_PREPASS>` ([`Layout`]), and its header the mark and the console's own output
//! request. Its thin mesh program is the mesh program lowered again as the "dual" ([`as_dual`]):
//! after its prologue (counts declared, primitives culled), a group with a marked record
//! copies it to the outputs (`mesh_prepass::copy_record`) and returns, any other runs the
//! program's own work.
//!
//! Only a program with no group memory of its own or of the translation's is taken: its lanes
//! share nothing, so every lane's outputs are its own work and a compute group computes them
//! as the mesh group did. (Its barriers are then those of the console's allocation request,
//! which the mesh lowering leaves out too: `no_barrier`.)

use super::*;
use crate::emit::mesh_prepass::{Layout, Record, copy_record};
use crate::emit::shader::{SLOT_MESH_PREPASS, USER_MESH_PREPASS_BASE, USER_MESH_PREPASS_SLOTS};

thread_local! {
    /// The mesh program lowered on this thread is lowered as its compute twin ([`as_twin`]).
    static TWIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The mesh program lowered on this thread is lowered as the dual thin program of the
    /// twin of this layout ([`as_dual`]).
    static DUAL: std::cell::Cell<Option<Layout>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` (a lowering on this thread) with mesh programs lowered as their compute twins.
pub(in crate::emit) fn as_twin<R>(f: impl FnOnce() -> R) -> R {
    let was = TWIN.replace(true);
    let r = f();
    TWIN.set(was);
    r
}

/// Runs `f` (a lowering on this thread) with mesh programs lowered as the dual thin program of
/// the twin whose records are laid out as `layout`: the program itself, with the copy of a
/// group's record in front of its work.
pub(in crate::emit) fn as_dual<R>(layout: Layout, f: impl FnOnce() -> R) -> R {
    let was = DUAL.replace(Some(layout));
    let r = f();
    DUAL.set(was);
    r
}

/// What a program the pre-pass does not take stops with: every reason starts with it.
pub(in crate::emit) const NOT_TAKEN: Why = "the mesh pre-pass does not take it";
const NOT_MESH: Why = "the mesh pre-pass does not take it: not a mesh program";
const GROUP_MEMORY: Why = "the mesh pre-pass does not take it: group memory";
const EXACT_COUNTS: Why = "the mesh pre-pass does not take it: exact counts (DARNER_MESH_COUNTS)";
const ADDED_MEMORY: Why = "the mesh pre-pass does not take it: group memory of the translation";
const DUAL_LAYOUT: Why = "the mesh pre-pass does not take it: the thin program's records are not its twin's";
const NO_COPY: Why = "the mesh pre-pass does not take it: the thin program has no place for its copy";

/// Whether `what` (an `Unsupported` reason) says the pre-pass does not take the program.
pub(in crate::emit) fn not_taken(what: &str) -> bool {
    what.starts_with(NOT_TAKEN)
}

/// A program that is not a mesh program, while its twin was asked for.
pub(in crate::emit) fn not_a_mesh() -> ShaderError {
    ShaderError::Unsupported { offset: 0, what: NOT_MESH }
}

/// The records' layout of a mesh program as `Lower::new_with` made `s`.
fn layout_of(s: &Shader) -> Option<Layout> {
    let mesh = s.mesh?;
    Some(Layout {
        lanes: s.threads?[0],
        vertex_rows: s.outputs.len() as u32,
        prim_rows: s.prims.len() as u32,
        prim_slots: mesh.max_primitives,
    })
}

/// The twin being lowered: where its records lie.
pub(crate) struct Twin {
    layout: Layout,
    /// The root UAV's handle, the group's record's first byte and the draw's base, made in the
    /// entry block.
    record: Option<(V, V, V)>,
}

impl Twin {
    /// For a mesh program lowered inside [`as_twin`] (`s` as `Lower::new_with` made it).
    pub(super) fn wanted(s: &Shader) -> Option<Self> {
        if !TWIN.get() {
            return None;
        }
        Some(Twin { layout: layout_of(s)?, record: None })
    }
}

/// What the thin mesh program of a twin is made of: the twin's records.
pub(crate) struct Thin {
    pub layout: Layout,
}

/// The dual thin program being lowered ([`as_dual`]).
pub(crate) struct Dual {
    layout: Layout,
    /// Whether this lowering's program lays its records out as the twin did.
    same: bool,
    /// The copy's first block and where it reads, once the prologue branched to it.
    copy: Option<(usize, Record)>,
}

impl Dual {
    /// For a mesh program lowered inside [`as_dual`] (`s` as `Lower::new_with` made it).
    pub(super) fn wanted(s: &Shader) -> Option<Self> {
        let layout = DUAL.get()?;
        let own = layout_of(s)?;
        Some(Dual { layout, same: own == layout, copy: None })
    }
}

impl<'a> Lower<'a> {
    /// Before the prologue: whether the program is one the pre-pass takes.
    pub(super) fn twin_takes(&self) -> Result<(), Why> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return Err(NOT_MESH);
        };
        if ms.lds_bytes != 0 {
            return Err(GROUP_MEMORY);
        }
        if self.mesh_counts.is_some() {
            return Err(EXACT_COUNTS);
        }
        Ok(())
    }

    fn twin_layout(&self) -> Layout {
        self.prepass.as_ref().expect("the twin").layout
    }

    /// The root UAV, the byte of the group's record (the host's base plus the group times the
    /// record's bytes) and the base.
    fn twin_record(&mut self) -> (V, V, V) {
        if let Some(r) = self.prepass.as_ref().and_then(|t| t.record) {
            return r;
        }
        let bytes = self.twin_layout().record_bytes();
        let h = self.s.root_uav_handle(SLOT_MESH_PREPASS);
        let base = self.host_word(RootType::Other(USER_MESH_PREPASS_BASE), 0, bytes);
        let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
            unreachable!()
        };
        let e = self.s.entry;
        let k = self.s.m.i32(bytes);
        let first = self.s.m.bin(e, Bin::Mul, group, k);
        let at = self.s.m.bin(e, Bin::Add, base, first);
        self.prepass.as_mut().expect("the twin").record = Some((h, at, base));
        (h, at, base)
    }

    /// The record's byte `offset + index * stride`.
    fn twin_at(&mut self, offset: u32, index: V, stride: u32) -> V {
        let (_, record, _) = self.twin_record();
        let c = self.cur;
        let (k, o) = (self.s.m.i32(stride), self.s.m.i32(offset));
        let i = self.s.m.bin(c, Bin::Mul, index, k);
        let at = self.s.m.bin(c, Bin::Add, record, o);
        self.s.m.bin(c, Bin::Add, at, i)
    }

    /// Stores `words` (one to four `i32`) at `byte` of the records.
    fn twin_store(&mut self, byte: V, words: &[V]) {
        let (h, ..) = self.twin_record();
        let iu = self.s.m.undef(self.s.t.i32);
        let mut args = vec![h, byte, iu];
        args.extend(words);
        args.resize(7, iu);
        args.push(self.s.m.i8((1u8 << words.len()) - 1));
        args.push(self.s.m.i32(4));
        let void = self.s.t.void;
        self.s.op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    }

    /// The mesh program's counts (`setMeshOutputCounts`): the group's first lane writes them to
    /// the record's header, and the mark (the base with bit 0 set) its thin program looks for.
    pub(super) fn twin_counts(&mut self, vertices: V, primitives: V) {
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        let first = self.s.m.cmp(self.cur, pred::EQ, flat, z);
        let at = self.begin_guarded(Some(first));
        let (_, record, base) = self.twin_record();
        self.twin_store(record, &[vertices, primitives]);
        let c = self.cur;
        let (one, twelve) = (self.s.m.i32(1), self.s.m.i32(12));
        let mark = self.s.m.bin(c, Bin::Or, base, one);
        let at_mark = self.s.m.bin(c, Bin::Add, record, twelve);
        self.twin_store(at_mark, &[mark]);
        self.end_guarded(at, &[]);
    }

    /// The console's output request (`s_sendmsg` GS_ALLOC_REQ, m0: vertices in bits 0-11,
    /// primitives from bit 12): the header's third dword, with bit 31 set, for the host's
    /// meshlet census (`DARNER_MESH_CENSUS=1`). Every lane that sends it stores the same word.
    /// Nothing where m0 is not known.
    pub(super) fn twin_request(&mut self, inst: &Inst) -> Result<(), Why> {
        let Some(m0) = inst.read(Reg::S(crate::ir::M0)) else {
            return Ok(());
        };
        let Ok(m0) = self.i32_of(m0) else {
            return Ok(());
        };
        let (_, record, _) = self.twin_record();
        let c = self.cur;
        let (eight, set) = (self.s.m.i32(8), self.s.m.i32(1 << 31));
        let word = self.s.m.bin(c, Bin::Or, m0, set);
        let at = self.s.m.bin(c, Bin::Add, record, eight);
        self.twin_store(at, &[word]);
        Ok(())
    }

    /// Primitive `prim`'s indices (`emitIndices`), packed ([`Self::twin_pack`]).
    pub(super) fn twin_indices(&mut self, prim: V, packed: V) {
        let at = self.twin_at(self.twin_layout().indices(0), prim, 4);
        self.twin_store(at, &[packed]);
    }

    /// Three vertex indices in one dword, [`Layout::INDEX_BITS`] bits each from bit 0 up (they
    /// are below 512).
    pub(super) fn twin_pack(&mut self, indices: &[V]) -> V {
        let c = self.cur;
        let mut packed = indices[0];
        for (k, &i) in indices.iter().enumerate().skip(1) {
            let shift = self.s.m.i32(Layout::INDEX_BITS * k as u32);
            let i = self.s.m.bin(c, Bin::Shl, i, shift);
            packed = self.s.m.bin(c, Bin::Or, packed, i);
        }
        packed
    }

    /// Channel `col` of output element `id` (`storeVertexOutput`, `storePrimitiveOutput`) of
    /// the lane's own vertex or primitive, as its bits.
    pub(super) fn twin_output(&mut self, primitive: bool, id: u32, col: u8, bits: V) {
        let l = self.twin_layout();
        let row = if primitive { l.prim_row(id, 0) } else { l.vertex_row(id, 0) };
        let flat = self.mesh_thread();
        let at = self.twin_at(row + 4 * u32::from(col), flat, Layout::ROW_BYTES);
        self.twin_store(at, &[bits]);
    }

    /// After the lowering: the twin made a compute program (no signatures, no mesh state), and
    /// what its thin mesh program is made of.
    pub(super) fn twin_finish(&mut self) -> Result<Thin, Why> {
        if self.s.lds_dwords != 0 {
            return Err(ADDED_MEMORY);
        }
        let layout = self.twin_layout();
        // (the prologue wrote the counts: the record's base is asked for)
        if !self.user_reads.values().any(|u| u.root == RootType::Other(USER_MESH_PREPASS_BASE)) {
            return Err(NOT_TAKEN);
        }
        self.s.mesh.take().ok_or(NOT_MESH)?;
        self.s.inputs.clear();
        self.s.outputs.clear();
        self.s.prims.clear();
        Ok(Thin { layout })
    }

    /// The dual thin program ([`as_dual`]), at the end of the mesh prologue (its counts declared,
    /// every primitive culled): a group below the draw's slots
    /// ([`USER_MESH_PREPASS_SLOTS`]) whose record carries its twin's mark goes to the copy
    /// ([`Lower::dual_finish`] fills it), any other on to the program's work. Both tests are of
    /// the group alike (its number, its record), so every lane of a group goes one way; the
    /// record is read only below the slots, inside the run's buffer.
    pub(super) fn dual_branch(&mut self) -> Result<(), Why> {
        let Some(dual) = self.dual.as_ref() else {
            return Ok(());
        };
        if !dual.same {
            return Err(DUAL_LAYOUT);
        }
        let l = dual.layout;
        let bytes = l.record_bytes();
        let base = self.host_word(RootType::Other(USER_MESH_PREPASS_BASE), 0, bytes);
        let slots = self.host_word(RootType::Other(USER_MESH_PREPASS_SLOTS), 0, 0);
        let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
            unreachable!()
        };
        let flat = self.mesh_thread();
        let h = self.s.root_srv_handle(SLOT_MESH_PREPASS);
        let c = self.cur;
        let (k, one, twelve) = (self.s.m.i32(bytes), self.s.m.i32(1), self.s.m.i32(12));
        let first = self.s.m.bin(c, Bin::Mul, group, k);
        let record = self.s.m.bin(c, Bin::Add, base, first);
        let mark = self.s.m.bin(c, Bin::Or, base, one);
        let inside = self.s.m.cmp(c, pred::IULT, group, slots);
        let (check, copy, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(inside, check, join));
        // The header's mark (its fourth dword).
        let at = self.s.m.bin(check, Bin::Add, record, twelve);
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let (iu, mask, align) = (self.s.m.undef(i32t), self.s.m.i8(1), self.s.m.i32(4));
        let word = self.s.op(check, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, at, iu, mask, align]);
        let word = self.s.m.extract(check, word, 0);
        let word = self.s.m.cast(check, Cast::Bitcast, word, i32t);
        let marked = self.s.m.cmp(check, pred::EQ, word, mark);
        self.s.m.terminate(check, Term::CondBr(marked, copy, join));
        self.cur = join;
        let dual = self.dual.as_mut().expect("the dual");
        dual.copy = Some((copy, Record { h, record, flat, layout: l }));
        Ok(())
    }

    /// After the dual's lowering: its copy block, the record to the outputs the program's own
    /// work writes (its signatures as that left them, before they are linked), then a return.
    /// The counts are the ones the prologue declared, the declared maxima, which are what its
    /// twin wrote.
    pub(super) fn dual_finish(&mut self) -> Result<(), Why> {
        let Some(dual) = self.dual.as_mut() else {
            return Ok(());
        };
        let (copy, at) = dual.copy.take().ok_or(NO_COPY)?;
        let mesh = self.s.mesh.ok_or(NOT_MESH)?;
        let (v, p) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
        let (outputs, prims) = (self.s.outputs.clone(), self.s.prims.clone());
        let end = copy_record(&mut self.s, copy, &at, (&outputs, &prims), (v, p));
        self.s.m.terminate(end, Term::Ret);
        Ok(())
    }
}
