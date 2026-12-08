//! The mesh pre-pass: which programs it takes, what its two programs call, the record's layout.

use super::*;
use crate::dxbc::FourCC;
use crate::emit::container::{self, SigElement};
use crate::emit::shader::{
    SLOT_HIT_POOL, SLOT_MEET, SLOT_MESH_PREPASS, SLOT_TABLE_CBV_MAX, SLOT_TLAS_MAX, USER_HIT_POSITIONS,
    USER_MESH_PREPASS_SLOTS,
};
use crate::native::{MeshIo, StageIo};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;

/// A wrapped vertex program of one wave of 32 lanes: the lane's number in `v0` and in
/// `v1..=v4`, its primitive (indices `v0`, 0, 0) and its position `v1..=v4` exported, with a
/// barrier around them when `barrier` (as the console compiler puts around its allocation
/// request) and `lds_bytes` of group memory declared.
fn program(lds_bytes: u32, barrier: bool) -> NativeProgram {
    // v_mbcnt_lo_u32_b32 v0, -1, 0
    let mut words = vec![0xD765_0000, 193 | 128 << 9];
    // v_mov_b32 v1..=v4, v0
    words.extend((1..=4u32).map(|n| 0x7E00_0300 | n << 17));
    if barrier {
        words.push(S_BARRIER);
    }
    // exp prim v0 done; exp pos0 v1, v2, v3, v4 done
    words.extend([0xF800_0941, 0x0000_0000, 0xF800_08CF, 0x0403_0201]);
    if barrier {
        words.push(S_BARRIER);
    }
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The container around it: an output signature of `SV_Position` alone.
fn holding() -> Vec<u8> {
    let position = SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let osg1 = container::signature(&[position], false);
    crate::dxbc::build(&[(FourCC::OSG1, &osg1)])
}

/// Which way the program is translated.
#[derive(Clone, Copy)]
enum Way {
    /// `emit`: the mesh program as it is.
    Off,
    /// `emit` asked for the thin program ([`with_mesh_prepass_thin`]): the thin program where
    /// the pre-pass takes it.
    On,
    /// The twin ([`emit_mesh_prepass_twin`]).
    Twin,
}

/// `native` translated `way`, with the names of what it emitted.
fn translated(native: &NativeProgram, way: Way) -> (Option<HostShader>, Vec<String>) {
    let bytes = holding();
    let c = Container::parse(&bytes).expect("container");
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let (shader, names) = crate::emit::shader::recording(|| match way {
        Way::Twin => emit_mesh_prepass_twin(&c, native, &p, &st, &io, &res).expect("twin"),
        Way::Off => Some(super::super::emit(&c, native, &p, &st, &io, &res).expect("emit")),
        Way::On => Some(with_mesh_prepass_thin(|| super::super::emit(&c, native, &p, &st, &io, &res)).expect("emit")),
    });
    // (Not the programs with group memory: they declare group memory no instruction of theirs
    // uses, which the validator refuses in any translation, the pre-pass's or not.)
    if let Some(s) = shader.as_ref().filter(|_| matches!(&native.io, StageIo::Ms(ms) if ms.lds_bytes == 0)) {
        validate(&s.dxil);
    }
    (shader, names)
}

/// Where `dxil.dll` is: the container validates.
fn validate(dxil: &[u8]) {
    #[cfg(windows)]
    if let Ok(mut v) = crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref()) {
        let mut copy = dxil.to_vec();
        v.validate(&mut copy).unwrap_or_else(|e| panic!("DXIL validation failed: {e}"));
    }
}

fn calls(names: &[String], what: &str) -> usize {
    names.iter().filter(|n| n.starts_with(what)).count()
}

const MESH_OPS: [&str; 4] = ["setMeshOutputCounts", "emitIndices", "storeVertexOutput", "storePrimitiveOutput"];

#[test]
fn a_wrapped_vertex_program_becomes_a_twin_and_a_thin_mesh_program() {
    for barrier in [false, true] {
        let native = program(0, barrier);
        let (plain, plain_calls) = translated(&native, Way::Off);
        let plain = plain.expect("plain");
        assert_eq!(plain.stage, HwStage::Ms);
        assert_eq!(record_bytes(&plain), None);
        assert_eq!(calls(&plain_calls, "storeVertexOutput"), 4, "{plain_calls:?}");

        let (twin, twin_calls) = translated(&native, Way::Twin);
        let twin = twin.expect("the pre-pass takes it");
        assert_eq!(twin.stage, HwStage::Cs);
        assert!(twin.root_uavs.contains(&SLOT_MESH_PREPASS), "{:?}", twin.root_uavs);
        for op in MESH_OPS {
            assert_eq!(calls(&twin_calls, op), 0, "the twin calls {op}: {twin_calls:?}");
        }
        // The counts, the mark, the culled primitive, its own primitive, four position channels.
        assert_eq!(calls(&twin_calls, "rawBufferStore.i32"), 8, "{twin_calls:?}");
        assert_eq!(calls(&twin_calls, "barrier"), 0, "{twin_calls:?}");

        // The dual thin program: the program itself, and the copy in front of its work.
        let (thin, thin_calls) = translated(&native, Way::On);
        let thin = thin.expect("thin");
        assert_eq!(thin.stage, HwStage::Ms);
        assert!(thin.root_srvs.contains(&SLOT_MESH_PREPASS), "{:?}", thin.root_srvs);
        assert!(!thin.root_uavs.contains(&SLOT_MESH_PREPASS));
        assert_eq!(calls(&thin_calls, "setMeshOutputCounts"), 1, "one, before both ways");
        for (op, more) in [("emitIndices", 1), ("storeVertexOutput.f32", 4), ("storePrimitiveOutput", 0)] {
            assert_eq!(calls(&thin_calls, op), calls(&plain_calls, op) + more, "{op}: {thin_calls:?}");
        }
        // (the mark, the position's row, the primitive's indices)
        let loads = calls(&thin_calls, "rawBufferLoad.f32") - calls(&plain_calls, "rawBufferLoad.f32");
        assert_eq!(loads, 3, "{thin_calls:?}");

        // Both read the record's base with the same size; the thin program its slots too.
        let layout = Layout { lanes: 32, vertex_rows: 1, prim_rows: 0, prim_slots: 32 };
        let word = |s: &HostShader, code: u32| {
            s.user_data.iter().find(|u| u.root == RootType::Other(code)).map(|u| (u.index, u.dword))
        };
        assert_eq!(word(&twin, USER_MESH_PREPASS_BASE), Some((0, layout.record_bytes())));
        assert_eq!(word(&thin, USER_MESH_PREPASS_BASE).map(|w| w.1), Some(layout.record_bytes()));
        assert!(word(&thin, USER_MESH_PREPASS_SLOTS).is_some());
        assert_eq!(word(&twin, USER_MESH_PREPASS_SLOTS), None);
        assert_eq!(record_bytes(&thin), Some(layout.record_bytes()));
        assert_eq!(record_bytes(&thin), record_bytes(&twin));
    }
}

/// The three programs the study measured, from a folder of the title's containers
/// (`DARNER_MESH_PREPASS_SAMPLES=<folder of <hash>.mesh.cdxil>`; nothing without it): each has a
/// twin and a dual thin program that validate and agree on the record, and the program as it
/// is translates as before around them.
#[test]
fn the_measured_programs_have_a_twin_and_a_dual() {
    let Some(folder) = std::env::var_os("DARNER_MESH_PREPASS_SAMPLES") else {
        return;
    };
    for hash in ["df4b2c7798c14c90", "89a622617919c92a", "fee9ff4dc2e5a1ff"] {
        let path = std::path::Path::new(&folder).join(format!("{hash}.mesh.cdxil"));
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("{hash}: no {}", path.display());
            continue;
        };
        let plain = crate::emit::translate(&bytes).expect("the program translates");
        let twin = translate_mesh_prepass_twin(&bytes).expect("twin").unwrap_or_else(|| panic!("{hash}: no twin"));
        let thin = translate_mesh_prepass_thin(&bytes).expect("thin").unwrap_or_else(|| panic!("{hash}: no thin"));
        validate(&twin.dxil);
        validate(&thin.dxil);
        assert_eq!(twin.stage, HwStage::Cs);
        assert_eq!(thin.stage, HwStage::Ms);
        assert!(record_bytes(&twin).is_some() && record_bytes(&twin) == record_bytes(&thin), "{hash}");
        assert!(thin.user_data.iter().any(|u| u.root == RootType::Other(USER_MESH_PREPASS_SLOTS)));
        // (asked for in between, the program as it is is the same)
        assert_eq!(crate::emit::translate(&bytes).expect("again").dxil, plain.dxil, "{hash}");
        eprintln!(
            "{hash}: record {} bytes, program {} bytes, twin {}, dual {}",
            record_bytes(&thin).unwrap_or(0),
            plain.dxil.len(),
            twin.dxil.len(),
            thin.dxil.len()
        );
    }
}

/// The twin stores the console's output request to its record's header (the host's census),
/// with bit 31 set; the program as it is stores nothing for it.
#[test]
fn the_twin_keeps_the_output_request() {
    // s_mov_b32 m0, 0x5040 (64 vertices, 5 primitives); s_sendmsg GS_ALLOC_REQ
    let request = [0xBEFC_03FFu32, 0x0000_5040, 0xBF90_0009];
    let mut native = program(0, false);
    let mut code: Vec<u8> = request.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.extend(&native.code);
    native.code = code;
    let (_, plain_twin) = translated(&program(0, false), Way::Twin);
    let (twin, twin_calls) = translated(&native, Way::Twin);
    assert!(twin.is_some());
    assert_eq!(
        calls(&twin_calls, "rawBufferStore.i32"),
        calls(&plain_twin, "rawBufferStore.i32") + 1,
        "{twin_calls:?}"
    );
    let (_, plain_calls) = translated(&native, Way::Off);
    assert_eq!(calls(&plain_calls, "rawBufferStore"), 0, "{plain_calls:?}");
}

/// A program with group memory (here with the barriers that order it) shares data between its
/// lanes: the pre-pass does not take it, and asked for its thin program it is translated as it
/// is.
#[test]
fn a_program_with_group_memory_is_not_taken() {
    for barrier in [false, true] {
        let native = program(16, barrier);
        let (twin, _) = translated(&native, Way::Twin);
        assert!(twin.is_none(), "barrier {barrier}");
        let (off, _) = translated(&native, Way::Off);
        let (on, _) = translated(&native, Way::On);
        assert_eq!(on, off, "barrier {barrier}");
    }
}

/// Only a mesh program has a twin.
#[test]
fn a_compute_program_has_no_twin() {
    let words = [0xD765_0000u32, 193 | 128 << 9, S_ENDPGM];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let bytes = holding();
    let c = Container::parse(&bytes).expect("container");
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    assert!(emit_mesh_prepass_twin(&c, &native, &p, &st, &io, &res).expect("twin").is_none());
    // (and through `emit`: asked for a twin, a compute program is not taken)
    let twin = twin(|| super::super::emit(&c, &native, &p, &st, &io, &res)).expect("twin");
    assert!(twin.is_none());
    // (nor has it a thin program: asked for one, it is translated as it is)
    let as_is = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    let thin = emit_mesh_prepass_thin(&c, &native, &p, &st, &io, &res).expect("thin");
    assert!(thin.is_none());
    assert_eq!(with_mesh_prepass_thin(|| super::super::emit(&c, &native, &p, &st, &io, &res)).expect("emit"), as_is);
}

#[test]
fn the_switch_is_off_unless_set() {
    if std::env::var_os("DARNER_MESH_PREPASS").is_none() {
        assert!(!mesh_prepass());
    }
}

/// The record: the header, the vertex rows row by row with the lanes side by side, the
/// primitive rows, the indices; every record on 16 bytes.
#[test]
fn the_record_layout() {
    let l = Layout { lanes: 128, vertex_rows: 7, prim_rows: 1, prim_slots: 128 };
    assert_eq!(Layout::HEADER_BYTES, 16);
    assert_eq!(Layout::ROW_BYTES, 16);
    assert_eq!(l.vertex_row(0, 0), 16);
    assert_eq!(l.vertex_row(0, 1), 32, "lanes side by side");
    assert_eq!(l.vertex_row(1, 0), 16 + 128 * 16);
    assert_eq!(l.prim_row(0, 0), 16 + 7 * 128 * 16);
    assert_eq!(l.prim_row(0, 5), l.prim_row(0, 0) + 5 * 16);
    assert_eq!(l.indices(0), 16 + 8 * 128 * 16);
    assert_eq!(l.record_bytes(), 16 + 8 * 128 * 16 + 128 * 4);
    assert_eq!(l.record_bytes() % 16, 0);
    // Rows start on 16 bytes (the thin program's loads say so).
    assert_eq!(l.vertex_row(3, 77) % 16, 0);
    assert_eq!(l.prim_row(0, 77) % 16, 0);
    // A record not a multiple of 16 is rounded up.
    let odd = Layout { lanes: 32, vertex_rows: 1, prim_rows: 0, prim_slots: 3 };
    assert_eq!(odd.indices(3), 16 + 32 * 16 + 12);
    assert_eq!(odd.record_bytes(), 16 + 32 * 16 + 16);
    // Three indices below 512 (9 bits) fit one dword with their culled form (zeros).
    assert!(3 * Layout::INDEX_BITS <= 32 && (1 << Layout::INDEX_BITS) > 511);
}

/// The record's root view and base dword are no one else's.
#[test]
fn the_bindings_are_free() {
    assert!(SLOT_MESH_PREPASS > SLOT_TLAS_MAX && SLOT_MESH_PREPASS > SLOT_TABLE_CBV_MAX);
    assert!(SLOT_MESH_PREPASS < SLOT_MEET && SLOT_MESH_PREPASS < SLOT_HIT_POOL);
    assert!(SLOT_MESH_PREPASS < crate::emit::SLOT_PAIR_MISSES);
    assert_eq!(USER_MESH_PREPASS_BASE, USER_HIT_POSITIONS + 1);
    assert_eq!(USER_MESH_PREPASS_SLOTS, USER_MESH_PREPASS_BASE + 1);
}
