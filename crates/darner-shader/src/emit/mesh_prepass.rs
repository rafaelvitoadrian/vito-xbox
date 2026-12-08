//! The mesh pre-pass (`DARNER_MESH_PREPASS=1` or `=auto`, off by default): a mesh program that
//! is a console vertex program wrapped as one (`_Wrapped`: one vertex and one primitive a lane,
//! no group memory) is translated as two programs, a compute twin that runs its whole body and
//! stores its outputs to a record per group, and a thin mesh program that copies that record
//! to its outputs where there is one, and otherwise does the program's own work.
//!
//! Why (study `mesh-study-20261207`, RTX 5080): the game's heaviest mesh programs
//! (`MS_VS_TransformTerrainNormalTint` `df4b2c7798c14c90`, `MSNC_VS_PropFoliageSkinDeferred`
//! `89a622617919c92a`, `MS_VS_CascadeShadows_drawTexture` `fee9ff4dc2e5a1ff`) are 128 lanes
//! of 4,000-6,000 console instructions on about 255 host registers. The mesh stage keeps about
//! one group per SM in flight (its output memory), and a group lives 40-73 us: about 3 ms of
//! card time with the cores 4-5 % busy. A compute program keeps the cores full; the thin mesh
//! program lives a few loads long.
//!
//! What the host binds (`darner-gpu`'s `mesh_prepass.rs` and `draw/prepass.rs` schedule them):
//!
//! * the twin ([`translate_mesh_prepass_twin`], keyed by the host apart from the program) is a
//!   compute program with the mesh program's own bindings plus the root UAV
//!   `u<SLOT_MESH_PREPASS>` (raw, [`ROOT_CBV_SPACE`]), dispatched with the mesh draw's group
//!   count in x (the console numbers mesh groups in x only), before the draw;
//! * the thin program ([`translate_mesh_prepass_thin`], keyed apart too; the mesh program's
//!   place in the pipeline) is the mesh program itself with a copy in front of its work (the
//!   "dual" thin program, `lower/prepass.rs`): after the counts it declares, a group below the
//!   user-data dword [`RootType::Other`]`(`[`USER_MESH_PREPASS_SLOTS`](super::shader::USER_MESH_PREPASS_SLOTS)`)`
//!   whose record's header carries the twin's mark reads its record through the root SRV
//!   `t<SLOT_MESH_PREPASS>` over the same bytes, copies it to its outputs ([`copy_record`]) and
//!   returns; any other group runs the program's own work. So an indirect draw's group past
//!   its slot of records (the host gives each a fixed number, [`USER_MESH_PREPASS_SLOTS`](super::shader::USER_MESH_PREPASS_SLOTS))
//!   draws exactly as without the pre-pass, with no second draw. Its registers are the
//!   program's (the copy is never the larger part); on an RTX 5080 a thin program that keeps
//!   the whole work behind a branch no group takes cost nothing more than the copy alone
//!   (`phaseb-study-20261207`);
//! * both read the user-data dword of [`RootType::Other`]`(`[`USER_MESH_PREPASS_BASE`]`)`:
//!   the byte offset of the draw's group 0's record, a multiple of 16; that entry's `dword`
//!   is the bytes of a group's record ([`record_bytes`]), so the host sizes the buffer as
//!   groups times that. Group `g`'s record starts at base + `g` * record bytes.
//!
//! A record ([`Layout`], all offsets from its start): a header of 16 bytes (dword 0 the vertex
//! count, dword 1 the primitive count the group declares, dword 2 the console's own request
//! (`GS_ALLOC_REQ`'s m0: vertices in bits 0-11, primitives from bit 12) with bit 31 set, where
//! the program sent one (the host's meshlet census reads it), dword 3 the mark, the record's
//! base with bit 0 set), then the vertex rows, row-major so that the lanes' 16-byte rows of one
//! output lie side by side, then the primitive rows, then one dword a primitive of its three
//! vertex indices ([`Layout::INDEX_BITS`] bits each; a culled primitive is three zeros).
//!
//! The mark guards the copy against a record the twin did not write (the host binds the twin
//! and the thin draw of a draw together, so it is never met); it does not tell a record of an
//! earlier run at the same place from this run's.
//!
//! The counts are the declared maxima, as the mesh program declares them today (its lowering
//! culls every primitive first, then each lane writes its own): the console's own request
//! (`GS_ALLOC_REQ`) is tracked only under `DARNER_MESH_COUNTS=exact`, which needs group
//! memory, and such a program is not taken.

use super::HostShader;
use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::lower::prepass;
use super::shader::{Shader, USER_MESH_PREPASS_BASE};
use crate::dxbc::Container;
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

thread_local! {
    /// The program of the two a translation on this thread gives: the twin
    /// ([`translate_mesh_prepass_twin`]), the thin one ([`with_mesh_prepass_thin`]), or the
    /// mesh program as it is (`None`).
    static ASKED: std::cell::Cell<Option<Role>> = const { std::cell::Cell::new(None) };
}

/// `DARNER_MESH_PREPASS=1` or `=auto` (off by default): the host runs the mesh draws of the
/// programs it picks as their twins and thin programs (`=auto`: picked by their measured group
/// lifetime, the host's `mesh_prepass.rs`). No translation reads it: [`translate`] gives the
/// mesh program as it is whatever it says, the twin and the thin program are asked for by name
/// ([`translate_mesh_prepass_twin`], [`translate_mesh_prepass_thin`]) and the shader cache keys
/// them apart, so a draw the host does not take (one whose twin is not made yet) still has the
/// mesh program to run.
pub fn mesh_prepass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_MESH_PREPASS").is_some_and(|v| v == "1" || v == "auto"))
}

/// Where the outputs of one group lie in its record. See the module notes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Lanes of a group (the vertex rows' slots).
    pub lanes: u32,
    /// Vertex output elements (one row of 16 bytes each, a lane's channels as dwords).
    pub vertex_rows: u32,
    /// Primitive output elements.
    pub prim_rows: u32,
    /// Primitive slots: the declared maximum the program culls up to.
    pub prim_slots: u32,
}

impl Layout {
    /// The header: vertex count, primitive count, two dwords unused.
    pub const HEADER_BYTES: u32 = 16;
    /// One output row of one vertex or primitive: four dwords.
    pub const ROW_BYTES: u32 = 16;
    /// Bits of each vertex index in a primitive's dword.
    pub const INDEX_BITS: u32 = 10;

    /// Byte of output element `row` of vertex `vertex`.
    pub fn vertex_row(&self, row: u32, vertex: u32) -> u32 {
        Self::HEADER_BYTES + (row * self.lanes + vertex) * Self::ROW_BYTES
    }

    /// Byte of primitive output element `row` of primitive `prim`.
    pub fn prim_row(&self, row: u32, prim: u32) -> u32 {
        self.vertex_row(self.vertex_rows, 0) + (row * self.prim_slots + prim) * Self::ROW_BYTES
    }

    /// Byte of primitive `prim`'s indices.
    pub fn indices(&self, prim: u32) -> u32 {
        self.prim_row(self.prim_rows, 0) + 4 * prim
    }

    /// Bytes of a group's record (a multiple of 16, so every record starts on 16 bytes).
    pub fn record_bytes(&self) -> u32 {
        self.indices(self.prim_slots).next_multiple_of(16)
    }
}

/// The bytes of a group's record a translated twin or thin program asks for, from its
/// user-data entry; `None` for every other program.
pub fn record_bytes(shader: &HostShader) -> Option<u32> {
    shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(USER_MESH_PREPASS_BASE))
        .map(|u| u.dword)
}

/// The compute twin of the mesh program in `container`; `None` when the pre-pass does not take
/// it (group memory, exact counts, not a mesh program). Whatever `DARNER_MESH_PREPASS` says.
pub fn translate_mesh_prepass_twin(container: &[u8]) -> Result<Option<HostShader>, ShaderError> {
    twin(|| super::translate(container))
}

/// [`translate_mesh_prepass_twin`] with the earlier stages already run, as [`super::emit`].
pub fn emit_mesh_prepass_twin(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<Option<HostShader>, ShaderError> {
    if native.stage != HwStage::Ms {
        return Ok(None);
    }
    twin(|| super::emit(c, native, p, st, io, res))
}

/// The thin mesh program of the mesh program in `container`; `None` when the pre-pass does not
/// take it. Whatever `DARNER_MESH_PREPASS` says.
pub fn translate_mesh_prepass_thin(container: &[u8]) -> Result<Option<HostShader>, ShaderError> {
    let shader = with_mesh_prepass_thin(|| super::translate(container))?;
    Ok(record_bytes(&shader).is_some().then_some(shader))
}

/// [`translate_mesh_prepass_thin`] with the earlier stages already run, as [`super::emit`].
pub fn emit_mesh_prepass_thin(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<Option<HostShader>, ShaderError> {
    if native.stage != HwStage::Ms {
        return Ok(None);
    }
    let shader = with_mesh_prepass_thin(|| super::emit(c, native, p, st, io, res))?;
    Ok(record_bytes(&shader).is_some().then_some(shader))
}

/// Runs `f`, which translates on this thread ([`super::translate`], [`super::link_mesh`]), with
/// a mesh program the pre-pass takes given as its thin program; one it does not take is given
/// as it is ([`record_bytes`] tells them apart).
pub fn with_mesh_prepass_thin<R>(f: impl FnOnce() -> R) -> R {
    asked(Role::Thin, f)
}

fn twin(f: impl FnOnce() -> Result<HostShader, ShaderError>) -> Result<Option<HostShader>, ShaderError> {
    match asked(Role::Twin, f) {
        Ok(shader) => Ok(Some(shader)),
        Err(ShaderError::Unsupported { what, .. }) if prepass::not_taken(what) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `f` with `role` asked on this thread ([`ASKED`]), the caller's restored after.
fn asked<R>(role: Role, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Role>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ASKED.set(self.0);
        }
    }
    let _restore = Restore(ASKED.replace(Some(role)));
    f()
}

/// Which of the two `emit` makes of the program it lowers: the one asked for on this thread,
/// neither (`None`) otherwise.
pub(super) fn role() -> Option<Role> {
    ASKED.get()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Twin,
    Thin,
}

/// Where the thin program's copy reads ([`copy_record`]): the root SRV's handle, the group's
/// record's first byte, the lane's number in the group, and the record's layout.
pub(super) struct Record {
    pub h: V,
    pub record: V,
    pub flat: V,
    pub layout: Layout,
}

/// The group's record copied to the program's outputs (`outputs`, `prims`: its signatures with
/// the channels its own work writes), from block `e` on: the lane's vertex if it is below `v`,
/// and the lane's primitives n, n + lanes, ... below `p` with their indices. The counts were
/// declared before (the dual program's own `setMeshOutputCounts`, which dominates both its
/// paths). The block it ends in, unterminated.
pub(super) fn copy_record(
    s: &mut Shader,
    e: usize,
    at: &Record,
    (outputs, prims): (&[SigElement], &[SigElement]),
    (v, p): (V, V),
) -> usize {
    let (l, record, h, flat) = (at.layout, at.record, at.h, at.flat);
    let (i32t, void, res) = (s.t.i32, s.t.void, s.t.res_ret);
    // `n` dwords at `record + offset + index * stride`.
    let load = |s: &mut Shader, b: usize, offset: u32, index: Option<(V, u32)>, n: u8, align: u32| -> V {
        let o = s.m.i32(offset);
        let mut at = s.m.bin(b, Bin::Add, record, o);
        if let Some((i, stride)) = index {
            let k = s.m.i32(stride);
            let i = s.m.bin(b, Bin::Mul, i, k);
            at = s.m.bin(b, Bin::Add, at, i);
        }
        let (iu, mask, align) = (s.m.undef(i32t), s.m.i8((1u8 << n) - 1), s.m.i32(align));
        s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, at, iu, mask, align])
    };
    let int = |s: &mut Shader, b: usize, f: V| s.m.cast(b, Cast::Bitcast, f, i32t);
    // Each output row the program writes, from a lane's row in the record: `index` the lane's
    // vertex or primitive, `b` the block.
    let rows = |s: &mut Shader, b: usize, primitive: bool, index: V| {
        let els = if primitive { prims } else { outputs };
        for (id, el) in els.iter().enumerate() {
            if el.usage == 0 {
                continue;
            }
            let id = id as u32;
            let offset = if primitive { l.prim_row(id, 0) } else { l.vertex_row(id, 0) };
            let n = (8 - el.usage.leading_zeros()) as u8;
            let row = load(s, b, offset, Some((index, Layout::ROW_BYTES)), n, 16);
            for col in (0..n).filter(|c| el.usage >> c & 1 != 0) {
                let x = s.m.extract(b, row, u32::from(col));
                let (suffix, x) = if el.comp == 9 { (".f32", x) } else { (".i32", int(s, b, x)) };
                let (name, opcode) = if primitive {
                    ("storePrimitiveOutput", 172)
                } else {
                    ("storeVertexOutput", 171)
                };
                let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), x, index];
                s.op(b, &format!("{name}{suffix}"), Attr::NoUnwind, void, opcode, &args);
            }
        }
    };
    // The lane's vertex.
    let inside = s.m.cmp(e, pred::IULT, flat, v);
    let (then, mut join) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(e, Term::CondBr(inside, then, join));
    rows(s, then, false, flat);
    s.m.terminate(then, Term::Br(join));
    // The lane's primitives: n, n + lanes, ... below the count.
    for pass in 0..l.prim_slots.div_ceil(l.lanes.max(1)) {
        let b = join;
        let index = if pass == 0 {
            flat
        } else {
            let past = s.m.i32(pass * l.lanes);
            s.m.bin(b, Bin::Add, flat, past)
        };
        let inside = s.m.cmp(b, pred::IULT, index, p);
        let then = s.m.new_block();
        join = s.m.new_block();
        s.m.terminate(b, Term::CondBr(inside, then, join));
        let word = load(s, then, l.indices(0), Some((index, 4)), 1, 4);
        let word = s.m.extract(then, word, 0);
        let word = int(s, then, word);
        let mut args = vec![index];
        for k in 0..3 {
            let (shift, mask) = (s.m.i32(Layout::INDEX_BITS * k), s.m.i32((1 << Layout::INDEX_BITS) - 1));
            let i = s.m.bin(then, Bin::LShr, word, shift);
            args.push(s.m.bin(then, Bin::And, i, mask));
        }
        s.op(then, "emitIndices", Attr::NoUnwind, void, 169, &args);
        rows(s, then, true, index);
        s.m.terminate(then, Term::Br(join));
    }
    join
}

#[cfg(test)]
mod tests;
