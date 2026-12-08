//! `CS_ShadowTileBalanceRTCost`'s tile loop bounded by its array
//! (`DARNER_TILE_BALANCE_CLAMP`, `tile_balance.rs`). The program itself is
//! read from `DARNER_EXACT64_SHADERS` (a folder of `<hash>.compute.cdxil`
//! containers, as the lane-exact model's tests have it); without it those
//! tests return early.

use super::tile_balance::{self, LAST_INDEX};
use crate::dxbc::{Container, FourCC};
use crate::gfx10;
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::oracle64::{self, Dispatch, Poison, TEXELS, World, mix};

const HASH: &str = "7b2c3c1db2298f44";
/// `s_mov_b64 s[56:57], exec`: once a round of the tile loop, after the entry is read.
const ROUND: usize = 0x14f4;
/// Worlds a model test runs (about one in sixteen reaches the tile loop: the program's switch
/// bit and its screen bounds come from the world).
const WORLDS: u64 = 1024;

/// The program's container and its compute program, if the folder has it.
fn program() -> Option<(Vec<u8>, NativeProgram)> {
    let dir = std::env::var_os("DARNER_EXACT64_SHADERS")?;
    let bytes = std::fs::read(std::path::Path::new(&dir).join(format!("{HASH}.compute.cdxil"))).ok()?;
    let c = Container::parse(&bytes).ok()?;
    let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    let native = crate::native_programs(part.data).ok()?.into_iter().find(|p| p.stage == HwStage::Cs)?;
    Some((bytes, native))
}

/// The two places the rule writes, as instructions.
fn names_at(code: &[u8]) -> (Option<&'static str>, Option<&'static str>) {
    let insts = gfx10::decode(code).unwrap();
    let at = |offset| insts.iter().find(|i| i.offset == offset).and_then(gfx10::Instruction::name);
    (at(0x114c), at(0x116c))
}

#[test]
fn only_the_program_is_bounded() {
    // a compute program of the size with the words in place, but another container
    let mut code: Vec<u8> = (0..11_648 / 4).flat_map(|i| if i == 11_648 / 4 - 1 { 0xbf81_0000u32 } else { 0xbf80_0000 }.to_le_bytes()).collect();
    code[0x114c..0x1150].copy_from_slice(&0x7d88_3b1cu32.to_le_bytes());
    code[0x116c..0x1170].copy_from_slice(&0x7e54_0320u32.to_le_bytes());
    let mut native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 80,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [8, 6, 1] }),
        code: code.clone(),
    };
    assert!(!tile_balance::with_clamp(true, || tile_balance::apply(b"another container", &mut native)));
    assert_eq!(native.code, code);
    // the words it writes: the bound, then the entry test in the spare place
    tile_balance::clamp(&mut native.code);
    assert_eq!(names_at(&native.code), (Some("v_min_u32"), Some("v_cmp_gt_u32")));
    assert_eq!(native.code[0x116c..0x1170], code[0x114c..0x1150]);

    let Some((container, mut native)) = program() else { return };
    let before = native.code.clone();
    assert_eq!(names_at(&before), (Some("v_cmp_gt_u32"), Some("v_mov_b32")));
    assert!(!tile_balance::with_clamp(false, || tile_balance::apply(&container, &mut native)));
    assert_eq!(native.code, before);
    assert!(tile_balance::with_clamp(true, || tile_balance::apply(&container, &mut native)));
    assert_eq!(names_at(&native.code), (Some("v_min_u32"), Some("v_cmp_gt_u32")));
    let changed: Vec<usize> = (0..before.len()).step_by(4).filter(|&i| before[i..i + 4] != native.code[i..i + 4]).collect();
    assert_eq!(changed, [0x114c, 0x116c]);
}

/// Slice 0 of the volume: a packed range per texel (all ones: none), with ends up to
/// `LAST_INDEX` when `valid`, else ends up to 65,534 now and then; slices 1-12: a few bits.
fn texel(seed: u64, [x, y, z]: [u32; 3], valid: bool) -> u32 {
    let h = mix(seed ^ mix(u64::from(x) | u64::from(y) << 16 | u64::from(z) << 32));
    if z > 0 {
        return (0..h & 3).fold(0, |m, k| m | 1 << (h >> (8 + 5 * k) & 31));
    }
    if h & 7 == 0 {
        return u32::MAX;
    }
    let lo = (h >> 8) % 12;
    let hi = if valid || h >> 40 & 3 != 0 { lo + (h >> 16) % (12 - lo) } else { 12 + (h >> 16) % 0xfff3 };
    (hi << 16 | lo) as u32
}

fn valid(seed: u64, at: [u32; 3]) -> u32 {
    texel(seed, at, true)
}

fn invalid(seed: u64, at: [u32; 3]) -> u32 {
    texel(seed, at, false)
}

/// One group of `native` on world `seed` with the volume `texels`: the run (or why it did
/// not end) and the rounds of the tile loop it went (as many as the model notes: 64 at most).
fn run(native: &NativeProgram, seed: u64, texels: fn(u64, [u32; 3]) -> u32, budget: u64) -> (Result<oracle64::Run, String>, usize) {
    let StageIo::Cs(cs) = &native.io else { unreachable!() };
    let world = World { seed: mix(seed) & !1 | seed & 1 };
    let user: Vec<u32> = (0..u64::from(cs.user_sgprs())).map(|i| world.value(0x5E9, i)).collect();
    let d = Dispatch { group: [(seed % 7) as u32, (seed / 7 % 5) as u32, 0], user };
    let poison = Poison { watch: vec![ROUND], ..Poison::default() };
    let before = TEXELS.replace(Some(texels));
    let r = oracle64::run_with(native, world, &d, budget, Some(&poison));
    TEXELS.set(before);
    let rounds = r.as_ref().map_or(0, |r| r.watched.len());
    (r, rounds)
}

/// Ranges the console's array holds: the program bounded and as the console has it leave
/// the same memory, word for word, in every world, the tile loop run in many of them.
#[test]
fn valid_ranges_run_as_on_the_console() {
    let Some((container, native)) = program() else { return };
    let mut bounded = native.clone();
    assert!(tile_balance::with_clamp(true, || tile_balance::apply(&container, &mut bounded)));
    let (mut looped, mut rounds_most) = (0, 0);
    for seed in 0..WORLDS {
        let (a, rounds) = run(&native, seed, valid, 4_000_000);
        let a = a.unwrap_or_else(|e| panic!("console, seed {seed}: {e}"));
        let (b, rounds_b) = run(&bounded, seed, valid, 4_000_000);
        let b = b.unwrap_or_else(|e| panic!("bounded, seed {seed}: {e}"));
        assert_eq!(a.memory, b.memory, "seed {seed}: memory differs");
        assert_eq!((a.steps, rounds), (b.steps, rounds_b), "seed {seed}");
        assert!(rounds <= (LAST_INDEX + 1) as usize, "seed {seed}: {rounds} rounds of valid ranges");
        looped += usize::from(rounds > 0);
        rounds_most = rounds_most.max(rounds);
    }
    eprintln!("{looped} of {WORLDS} worlds went round the tile loop, at most {rounds_most} rounds");
    assert!(looped >= 32, "only {looped} worlds went round the tile loop");
}

/// Ranges past the array: the console's code goes round far past 12 rounds (or past the
/// model's budget) in some worlds, the bounded program never, and it ends and writes.
#[test]
fn invalid_ranges_end_within_twelve_rounds() {
    let Some((container, native)) = program() else { return };
    let mut bounded = native.clone();
    assert!(tile_balance::with_clamp(true, || tile_balance::apply(&container, &mut bounded)));
    let (mut runaway, mut looped) = (0, 0);
    for seed in 0..WORLDS {
        let (b, rounds) = run(&bounded, seed, invalid, 4_000_000);
        let b = b.unwrap_or_else(|e| panic!("bounded, seed {seed}: {e}"));
        assert!(rounds <= (LAST_INDEX + 1) as usize, "seed {seed}: {rounds} rounds");
        looped += usize::from(rounds > 0);
        let (a, rounds_a) = run(&native, seed, invalid, 400_000);
        if a.is_err() || rounds_a > rounds {
            runaway += 1;
            // the bounded run wrote what the console's would have had it ended: something
            assert!(!b.memory.words.is_empty(), "seed {seed}: the bounded run wrote nothing");
        }
    }
    eprintln!("{looped} of {WORLDS} worlds went round the tile loop; {runaway} went further unbounded");
    assert!(runaway >= 16, "only {runaway} worlds ran away without the rule");
}

/// The program translates with the rule on and off, to different DXIL, valid both ways.
#[test]
fn translates_with_and_without_the_rule() {
    let Some((container, _)) = program() else { return };
    let on = tile_balance::with_clamp(true, || super::translate(&container)).expect("translates bounded");
    let off = tile_balance::with_clamp(false, || super::translate(&container)).expect("translates as it was");
    assert_ne!(on.dxil, off.dxil);
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        for (name, shader) in [("on", &on), ("off", &off)] {
            let mut dxil = shader.dxil.clone();
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}

/// Every other compute program of the folder translates to the same bytes with the rule on
/// and off (the first 64 by name).
#[test]
fn other_programs_translate_the_same() {
    let Some(dir) = std::env::var_os("DARNER_EXACT64_SHADERS") else { return };
    let Ok(entries) = std::fs::read_dir(&dir) else { return };
    let mut paths: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.to_string_lossy().ends_with(".compute.cdxil") && !p.to_string_lossy().contains(HASH))
        .collect();
    paths.sort();
    let mut same = 0;
    for path in paths.iter().take(64) {
        let bytes = std::fs::read(path).unwrap();
        let on = tile_balance::with_clamp(true, || super::translate(&bytes)).map(|s| s.dxil);
        let off = tile_balance::with_clamp(false, || super::translate(&bytes)).map(|s| s.dxil);
        match (on, off) {
            (Ok(a), Ok(b)) => assert!(a == b, "{}: translations differ", path.display()),
            (a, b) => assert_eq!(a.is_ok(), b.is_ok(), "{}", path.display()),
        }
        same += 1;
    }
    eprintln!("{same} other programs the same");
}
