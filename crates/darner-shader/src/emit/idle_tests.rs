//! Nearly idle compute dispatches of the title (trace `ngfx-20261207b`): the particle updates
//! taken out of the folded form (`DARNER_UNFOLD_FIRST`, `unfold_first`) and the host's view
//! metadata read once and out of loops (`DARNER_META_HOIST`, `bitcode::opt::meta_hoist`). The
//! programs are read from `DARNER_EXACT64_SHADERS` (a folder of `<hash>.compute.cdxil`
//! containers, as the lane-exact model's tests have it); without it these tests return early.

use std::collections::HashMap;

use super::bitcode::opt::TEST_META_HOIST;
use super::lower;

/// `CS_UpdateParticles`, `CS_UpdateAttachMeshParticles`, `CS_UpdateSkinnedAttachMeshParticles`.
const PARTICLES: [&str; 3] = ["660814153af43185", "44094a03d6d521c5", "90fe2f65e9e589b5"];
/// `CS_UpdatePosePosition`, whose group ran about 190 us in the trace.
const POSE: &str = "d3e44e754b3eb6aa";

fn container(hash: &str) -> Option<Vec<u8>> {
    let dir = std::env::var_os("DARNER_EXACT64_SHADERS")?;
    std::fs::read(std::path::Path::new(&dir).join(format!("{hash}.compute.cdxil"))).ok()
}

fn census(dxil: &[u8]) -> HashMap<&'static str, u32> {
    super::bitcode::census::take(dxil)
        .map(|c| super::bitcode::census::KINDS.iter().copied().zip(c.counts).collect())
        .unwrap_or_default()
}

/// The translation of `bytes` for a host of 32-lane waves with the two switches as given, and
/// its counts (taken at once: [`census`] forgets the modules written before).
fn translate(bytes: &[u8], unfold: bool, meta: bool) -> Result<(super::HostShader, HashMap<&'static str, u32>), crate::ShaderError> {
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let u = super::TEST_UNFOLD_FIRST.replace(Some(unfold));
    let m = TEST_META_HOIST.replace(Some(meta));
    let r = super::bitcode::census::counting(|| super::translate(bytes)).map(|s| {
        let c = census(&s.dxil);
        (s, c)
    });
    TEST_META_HOIST.set(m);
    super::TEST_UNFOLD_FIRST.set(u);
    lower::TEST_HOST_WAVE.set(wave);
    r
}

fn validate(name: &str, dxil: &[u8]) {
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        let mut dxil = dxil.to_vec();
        v.validate(&mut dxil).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

fn pick(m: &HashMap<&'static str, u32>, k: &str) -> u32 {
    m.get(k).copied().unwrap_or(0)
}

/// Each particle update translates folded without the switch (no group barrier, one host
/// wave a group) and in the wave-wide branches with it (group barriers, less code), valid
/// both ways.
#[test]
fn particle_updates_leave_the_folded_form() {
    let mut seen = 0;
    for hash in PARTICLES {
        let Some(bytes) = container(hash) else { continue };
        let (off, a) = translate(&bytes, false, false).expect("translates folded");
        let (on, b) = translate(&bytes, true, false).expect("translates wave-wide");
        eprintln!(
            "{hash}: total {} -> {}, barrier {} -> {}, lds_load {} -> {}",
            pick(&a, "total"),
            pick(&b, "total"),
            pick(&a, "barrier"),
            pick(&b, "barrier"),
            pick(&a, "lds_load"),
            pick(&b, "lds_load")
        );
        assert_eq!(pick(&a, "barrier"), 0, "{hash}: folded, no barrier");
        assert!(pick(&b, "barrier") > 0, "{hash}: wave-wide, its halves meet");
        assert!(pick(&b, "total") < pick(&a, "total"), "{hash}: less code than folded");
        validate(&format!("{hash} folded"), &off.dxil);
        validate(&format!("{hash} wave-wide"), &on.dxil);
        seen += 1;
    }
    eprintln!("{seen} of {} programs found", PARTICLES.len());
}

/// The pose update reads its view metadata fewer times with `DARNER_META_HOIST` and stays
/// valid.
#[test]
fn pose_update_reads_its_metadata_once() {
    let Some(bytes) = container(POSE) else {
        eprintln!("{POSE} not found; not run");
        return;
    };
    let (_, a) = translate(&bytes, false, false).expect("translates");
    let (on, b) = translate(&bytes, false, true).expect("translates hoisted");
    eprintln!(
        "{POSE}: buffer_load {} -> {}, total {} -> {}",
        pick(&a, "buffer_load"),
        pick(&b, "buffer_load"),
        pick(&a, "total"),
        pick(&b, "total")
    );
    assert!(pick(&b, "buffer_load") < pick(&a, "buffer_load"), "fewer reads");
    validate("pose, hoisted", &on.dxil);
}

/// The first 64 compute programs of the folder: with `DARNER_UNFOLD_FIRST` on, those it does
/// not name translate to the same bytes; with `DARNER_META_HOIST` on every one that translated
/// still does, and validates.
#[test]
fn other_programs_keep_their_translation() {
    let Some(dir) = std::env::var_os("DARNER_EXACT64_SHADERS") else { return };
    let Ok(entries) = std::fs::read_dir(&dir) else { return };
    let mut paths: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let s = p.to_string_lossy();
            s.ends_with(".compute.cdxil") && !PARTICLES.iter().any(|h| s.contains(h))
        })
        .collect();
    paths.sort();
    let (mut same, mut hoisted) = (0, 0);
    for path in paths.iter().take(64) {
        let bytes = std::fs::read(path).unwrap();
        let name = path.display().to_string();
        let base = translate(&bytes, false, false).map(|s| s.0.dxil);
        let unfold = translate(&bytes, true, false).map(|s| s.0.dxil);
        match (&base, &unfold) {
            (Ok(a), Ok(b)) => assert!(a == b, "{name}: translations differ"),
            (a, b) => assert_eq!(a.is_ok(), b.is_ok(), "{name}"),
        }
        same += 1;
        if base.is_ok() {
            let (meta, _) = translate(&bytes, false, true).unwrap_or_else(|e| panic!("{name}: hoisted: {e}"));
            validate(&format!("{name} hoisted"), &meta.dxil);
            hoisted += 1;
        }
    }
    eprintln!("{same} other programs the same with the particle rule; {hoisted} valid hoisted");
}
