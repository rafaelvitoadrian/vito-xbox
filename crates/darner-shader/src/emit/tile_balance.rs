//! `CS_ShadowTileBalanceRTCost` (`7b2c3c1db2298f44`, game build 1.0.2.1) with
//! its tile loop bounded as the console's array bounds it
//! (`DARNER_TILE_BALANCE_CLAMP`, on unless `=0`).
//!
//! The program (wave64, 8 x 6 threads, no LDS) first fills a 12-entry
//! register array, `v11..v22`, with slices 1 to 12 of a 3D texture (entry i
//! is the OR of four texels of slice i + 1, `v_movreld_b32` at 0xcb8 and
//! after), then reads a range from slice 0 (four texels, each a packed
//! hi16/lo16: `lo` the least low half, `hi` the greatest high half of those
//! not all ones) and goes round `for i in lo..=hi` reading entry i
//! (`v_movrels_b32 v56, v11` at 0x14e4) and walking its bits. The loop
//! counter is the array index itself, so on data the console's array can
//! hold the loop runs at most 12 rounds, i = 0..=11. On the PC some lanes
//! read ranges far past that (up to 65,535) and went round until the
//! compute stage's loop cap: 0.4-0.9 ms of card time a frame with about
//! 8 warps looping, and a lane the cap stops leaves without writing (larp
//! saw 16 x 16 tile "staircases" that grew over a run at a cap of 1,024, see
//! `PROGRAM_LOOP_LIMITS_BY_DEFAULT`).
//!
//! The rule makes the range's end `min(hi, 11)` before the loop's entry test:
//!
//! ```text
//! 0x114c  v_cmp_gt_u32 vcc, v28, v29   ->  v_min_u32 v29, 11, v29
//! 0x116c  v_mov_b32 v42, v32           ->  v_cmp_gt_u32 vcc, v28, v29
//! ```
//!
//! The compare moves down 8 instructions into the place of a move that
//! changes nothing (v42 was set to v32's 0 at 0x112c and is not written
//! between); VCC is not written between the two places and is read first by
//! the `s_or_b64` at 0x1170, v29 is not read between. The all-ones test of
//! the packed range (0x1134-0x113c) still sees `hi` as read. So for every
//! range with `hi <= 11` the program is the console's to the bit; for any
//! other, the lanes go round at most 12 times (none if `lo > 11`) and leave
//! the loop by its own test, writing their results as every lane does.
//!
//! The console code is patched before translation, as `postfx` does, and
//! only where the program is exactly this one: the words in both places and
//! the BLAKE3 hash the log names it by.

use crate::native::{HwStage, NativeProgram};

/// The hash a run's log names the program by (the start of the BLAKE3 hash of its container).
const PROGRAM: &str = "7b2c3c1db2298f44";
/// Its code's size.
const CODE_BYTES: usize = 11_648;
/// The loop's entry test, `v_cmp_gt_u32 vcc, v28, v29` (`lo > hi`: no round).
const ENTRY_TEST: usize = 0x114c;
const ENTRY_TEST_WORD: u32 = 0x7d88_3b1c;
/// `v_mov_b32 v42, v32`, which writes the 0 v42 already holds.
const SPARE: usize = 0x116c;
const SPARE_WORD: u32 = 0x7e54_0320;
/// `v_min_u32 v29, 11, v29` (VOP2 0x13, the inline constant 11 as source 0).
const CLAMP_WORD: u32 = 0x263a_3a8b;
/// The last index of the console's array.
pub(crate) const LAST_INDEX: u32 = 11;
// (the bound's source 0 is the inline constant of that index: 128 + n)
const _: () = assert!(CLAMP_WORD & 0x1ff == 128 + LAST_INDEX);

#[cfg(test)]
thread_local! {
    /// The tests' way to translate with the rule on or off whatever the switch says.
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the rule on or off, for the tests.
#[cfg(test)]
pub(crate) fn with_clamp<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = FORCED.replace(Some(on));
    let r = f();
    FORCED.set(before);
    r
}

/// `DARNER_TILE_BALANCE_CLAMP`: on unless set to `0`.
fn clamp_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_TILE_BALANCE_CLAMP").is_none_or(|v| v != "0"))
}

fn word(code: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(code[at..at + 4].try_into().unwrap())
}

/// Bounds the tile loop of `native` if the rule is on and `container` is the program; whether
/// it did.
pub(super) fn apply(container: &[u8], native: &mut NativeProgram) -> bool {
    let found = clamp_on()
        && native.stage == HwStage::Cs
        && native.wave64
        && native.code.len() == CODE_BYTES
        && word(&native.code, ENTRY_TEST) == ENTRY_TEST_WORD
        && word(&native.code, SPARE) == SPARE_WORD
        && blake3::hash(container).to_hex()[..16] == *PROGRAM;
    if found {
        clamp(&mut native.code);
    }
    found
}

/// The two words of the rule, on code already checked to be the program's.
pub(crate) fn clamp(code: &mut [u8]) {
    code[ENTRY_TEST..ENTRY_TEST + 4].copy_from_slice(&CLAMP_WORD.to_le_bytes());
    code[SPARE..SPARE + 4].copy_from_slice(&ENTRY_TEST_WORD.to_le_bytes());
}
