//! Skipping the title's intro movies (the settings' `skip_intro_movies`,
//! `DARNER_SKIP_BINK`). Ported from Darner's `darner-hle/src/modules/bink.rs`
//! (written by C-GDev, the idea from ivall and contributors in PR #1053).
//!
//! The title's own Bink DLL stays loaded and opens every movie as before,
//! but a movie that is skipped is put on its last frame before its first
//! one is shown and no frame of it is decoded, so the title's own
//! end-of-movie check ends it at once. Off unless asked for: on (`1`)
//! skips the movies that do not loop (logos, intros), `DARNER_SKIP_BINK=all`
//! those that loop too (menu backgrounds, which then stay dark). Either way
//! only until the world is first shown (`darner_gpu::capture::world_since`):
//! movies in play (missions' cutscenes) always play, as skipping one
//! crashed the title's script at +0x3de5030.
//!
//! Only the exports a player loop calls on an open movie are wrapped; they
//! all take the movie first and at most three integer or pointer arguments,
//! so a wrapper passes all four argument registers on unchanged. Opening,
//! frame buffers, sound and the decoding threads go straight to the DLL,
//! except that a skipped movie is paused (`BinkPause`, if the title
//! imports it), which stops its sound. A structure that does not read as
//! the known movie header (another Bink version) is not skipped.
//! `BinkCopyToBuffer` and `BinkCopyToBufferRect` take more than four
//! arguments: they are wrapped with eleven slots ([`Copy`]), and a skipped
//! movie's frame is not copied.
//!
//! Imports bound by the loader are wrapped ([`SkipMovies`], `apps/darner`
//! `run.rs`): those of the executable and its DLLs at startup, and those of
//! DLLs the title loads later. Bink exports looked up with `GetProcAddress`
//! in a title image are wrapped too (`modules::kernel`). They are wrapped
//! whether or not movies are skipped: the switch is read from the settings
//! (`crate::startup`) at the first movie, after the settings file is read.
//! Only the first Bink DLL's export address can be wrapped; a second one is
//! reported and left alone.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;

use darner_loader::{ImportResolver, Provenance, Resolution};
use darner_pe::ImportSymbol;

use crate::startup::{self, Startup};

/// Which movies are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off,
    /// Movies that play once.
    NotLooping,
    All,
}

/// [`MODE`] before the first movie decided it.
const UNDECIDED: u8 = u8::MAX;

/// The mode the settings ask for: on is the movies that play once,
/// `DARNER_SKIP_BINK=all` all of them.
fn mode_asked(on: bool, variable: Option<&str>) -> Mode {
    match (on, variable.map(str::trim)) {
        (false, _) => Mode::Off,
        (true, Some(v)) if v.eq_ignore_ascii_case("all") => Mode::All,
        (true, _) => Mode::NotLooping,
    }
}

/// The start of the player's movie structure (`HBINK` points at it).
#[repr(C)]
#[allow(dead_code)] // the layout; not every field is read
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame shown now, from 1.
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);

/// `open_flags`: the movie starts over after its last frame.
const WILL_LOOP: u32 = 0x80;

/// The wrapped exports, in the order of [`WRAPPERS`] then [`COPIES`].
const NAMES: [&str; 12] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
    "BinkPause",
    "BinkCopyToBuffer",
    "BinkCopyToBufferRect",
];
const CLOSE: usize = 0;
/// `BinkPause(movie, pause)`: a skipped movie is paused, so its sound stops.
const PAUSE: usize = 9;

type Export = extern "system" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 10] = [
    close,
    wait,
    should_skip,
    do_frame,
    do_frame_async,
    do_frame_async_multi,
    do_frame_async_wait,
    next_frame,
    goto,
    pause,
];
/// The copies of a frame to the title's memory, wrapped with eleven
/// argument slots ([`Copy`]).
const COPIES: [Copy; 2] = [copy_to_buffer, copy_to_buffer_rect];

/// The DLL's own address of each wrapped export (0 until bound).
static ORIGINALS: [AtomicUsize; 12] = [const { AtomicUsize::new(0) }; 12];
/// The [`Mode`], or [`UNDECIDED`] until the first movie.
static MODE: AtomicU8 = AtomicU8::new(UNDECIDED);
/// Open movies seen so far, and whether each is skipped.
static MOVIES: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);

/// The mode, decided from the settings the first time.
fn mode() -> u8 {
    let mode = MODE.load(Ordering::Relaxed);
    if mode != UNDECIDED {
        return mode;
    }
    let variable = std::env::var("DARNER_SKIP_BINK").ok();
    let asked = mode_asked(startup::wanted(Startup::SkipIntroMovies), variable.as_deref());
    let bound = ORIGINALS.iter().any(|o| o.load(Ordering::Acquire) != 0);
    match asked {
        Mode::Off => {}
        _ if bound => {
            tracing::info!(?asked, "Bink movies before the world are skipped");
            startup::report(Startup::SkipIntroMovies, "movies before the world are skipped");
        }
        _ => startup::report(Startup::SkipIntroMovies, "no Bink import was bound: nothing skipped"),
    }
    let _ = MODE.compare_exchange(UNDECIDED, asked as u8, Ordering::Relaxed, Ordering::Relaxed);
    MODE.load(Ordering::Relaxed)
}

/// The address an import of `dll!name` found at `address` is bound to: a
/// wrapper for a wrapped Bink export (whether or not movies are skipped).
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    wrap_with(None, dll, name, address)
}

/// [`wrap`]; `mode` fixes the mode (the tests).
fn wrap_with(mode: Option<Mode>, dll: &str, name: &str, address: usize) -> usize {
    let is_bink = dll
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case("bink"));
    if !is_bink || address == 0 {
        return address;
    }
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    let ours = match WRAPPERS.get(i) {
        Some(&w) => w as usize,
        None => COPIES[i - WRAPPERS.len()] as usize,
    };
    // Already ours (a lookup of an export bound before).
    if address == ours {
        return address;
    }
    // One Bink DLL: the wrappers call the first one's exports.
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    if let Some(mode) = mode {
        MODE.store(mode as u8, Ordering::Relaxed);
    }
    ours
}

/// Calls the DLL's own export `i`.
fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

fn movies() -> std::sync::MutexGuard<'static, Option<HashMap<usize, bool>>> {
    MOVIES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the start of a movie structure reads as `Movie` does: a size a
/// movie has, a frame count and a frame rate. Another Bink version's header
/// would not, and is then not written to.
fn plausible(m: &Movie) -> bool {
    (1..=16_384).contains(&m.width)
        && (1..=16_384).contains(&m.height)
        && (1..=10_000_000).contains(&m.frames)
        && m.frame_rate > 0
        && m.frame_rate_div > 0
}

/// Whether `movie` is skipped, deciding it the first time; a skipped movie
/// is (kept) on its last frame, and paused when first skipped (its sound
/// comes from the DLL's own thread, which frame skipping does not stop).
fn skipped(movie: *mut Movie) -> bool {
    if movie.is_null() {
        return false;
    }
    let mode = mode();
    let mut first = false;
    let skip = {
        let mut movies = movies();
        let movies = movies.get_or_insert_with(HashMap::new);
        *movies.entry(movie as usize).or_insert_with(|| {
            // SAFETY: the title passes the handle the DLL opened; it points at
            // the movie structure, which starts with `Movie`.
            let m = unsafe { &*movie };
            let looping = m.open_flags & WILL_LOOP != 0;
            if !plausible(m) {
                tracing::warn!(
                    width = m.width,
                    height = m.height,
                    frames = m.frames,
                    "a Bink movie whose structure is not the one known here (another Bink version?): not skipped"
                );
                return false;
            }
            // Only before the world is first shown (logos, intros, menus): a mission's movie
            // in play is waited for by its script, which read a null object at +0x3de5030
            // when the movie ended at once.
            let in_world = darner_gpu::capture::world_since().is_some();
            let skip = mode != Mode::Off as u8 && (!looping || mode == Mode::All as u8) && !in_world;
            tracing::info!(width = m.width, height = m.height, frames = m.frames, looping, in_world, skip, "Bink movie");
            first = skip;
            skip
        })
    };
    if first && ORIGINALS[PAUSE].load(Ordering::Acquire) != 0 {
        // Not under our lock: the DLL may call back into the player.
        forward(PAUSE, movie, 1, 0, 0);
    }
    if skip {
        // SAFETY: as above; the title reads these fields, the DLL does not
        // run for this movie any more (except to close it).
        unsafe {
            let frames = (*movie).frames;
            (*movie).frame_num = frames;
            (*movie).last_frame_num = frames;
        }
    }
    skip
}

extern "system" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if let Some(movies) = movies().as_mut() {
        movies.remove(&(movie as usize));
    }
    forward(CLOSE, movie, a, b, c)
}

/// Generates the wrapper of export `$i` (in [`NAMES`]): it answers
/// `$skipped` for a skipped movie and calls the DLL for any other.
macro_rules! wrapper {
    ($name:ident, $i:literal, $skipped:expr) => {
        extern "system" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
            if skipped(movie) {
                return $skipped;
            }
            forward($i, movie, a, b, c)
        }
    };
}

// No waiting for the frame's time; nothing to skip; decoding done at once
// (a started asynchronous decode is reported started and finished); no
// advancing or seeking off the last frame.
wrapper!(wait, 1, 0);
wrapper!(should_skip, 2, 0);
wrapper!(do_frame, 3, 0);
wrapper!(do_frame_async, 4, 1);
wrapper!(do_frame_async_multi, 5, 1);
wrapper!(do_frame_async_wait, 6, 1);
wrapper!(next_frame, 7, 0);
wrapper!(goto, 8, 0);

/// `BinkCopyToBuffer(movie, dest, pitch, height, x, y, flags)` and
/// `BinkCopyToBufferRect(movie, dest, pitch, height, x, y, src x, src y,
/// width, height, flags)`, taken with eleven argument slots: the longest,
/// so either goes through whole. A callee reads only the arguments it has
/// and the caller frees the stack (the x64 convention), so slots beyond a
/// call's are never a problem.
type Copy = extern "system" fn(*mut Movie, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize;

/// A frame of a skipped movie is never decoded: none is copied to the
/// title's memory (which keeps what it held, not the frame buffers' leftovers),
/// and the copy says it went well.
macro_rules! copy_wrapper {
    ($name:ident, $i:literal) => {
        #[allow(clippy::too_many_arguments)]
        extern "system" fn $name(
            movie: *mut Movie,
            a: usize,
            b: usize,
            c: usize,
            d: usize,
            e: usize,
            f: usize,
            g: usize,
            h: usize,
            i: usize,
            j: usize,
        ) -> usize {
            if skipped(movie) {
                return 0;
            }
            let address = ORIGINALS[$i].load(Ordering::Acquire);
            // SAFETY: bound once its original is stored; see `Copy`.
            let original: Copy = unsafe { std::mem::transmute::<usize, Copy>(address) };
            original(movie, a, b, c, d, e, f, g, h, i, j)
        }
    };
}
copy_wrapper!(copy_to_buffer, 10);
copy_wrapper!(copy_to_buffer_rect, 11);

/// `BinkPause(movie, pause)`: a skipped movie stays paused (the title may
/// resume it when its first frame would show); others go to the DLL.
extern "system" fn pause(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if skipped(movie) {
        return forward(PAUSE, movie, 1, b, c);
    }
    forward(PAUSE, movie, a, b, c)
}

/// Resolves through `inner`, binding the title's Bink exports to the
/// wrappers above.
pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_values() {
        assert_eq!(mode_asked(false, Some("all")), Mode::Off);
        assert_eq!(mode_asked(true, None), Mode::NotLooping);
        assert_eq!(mode_asked(true, Some("1")), Mode::NotLooping);
        assert_eq!(mode_asked(true, Some(" ALL ")), Mode::All);
    }

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static CLOSED: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn dll_wait(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        7
    }
    extern "system" fn dll_next(movie: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the test's own movie.
        unsafe { (*movie).frame_num += 1 };
        0
    }
    extern "system" fn dll_close(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CLOSED.fetch_add(1, Ordering::Relaxed);
        0
    }

    fn movie(frames: u32, open_flags: u32) -> Box<Movie> {
        Box::new(Movie {
            width: 1920,
            height: 1080,
            frames,
            frame_num: 1,
            last_frame_num: 0,
            frame_rate: 30,
            frame_rate_div: 1,
            read_error: 0,
            open_flags,
        })
    }

    // The wrappers' state is global, so all of it in one test.
    #[test]
    fn skips_movies_and_passes_the_rest_through() {
        let bind = |mode, dll: &str, name: &str, f: Export| -> Export {
            let address = wrap_with(Some(mode), dll, name, f as usize);
            // SAFETY: either `f` or a wrapper of the same type.
            unsafe { std::mem::transmute::<usize, Export>(address) }
        };
        let dll = "Bink2Scarlett.dll";
        // Other DLLs and exports that are not wrapped stay as they are.
        assert_eq!(wrap_with(Some(Mode::Off), "game.dll", "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Some(Mode::Off), dll, "BinkGetRects", 0x1000), 0x1000);
        assert_eq!(wrap_with(Some(Mode::Off), dll, "BinkWait", 0), 0);

        let wait = bind(Mode::Off, dll, "BinkWait", dll_wait);
        let next = bind(Mode::NotLooping, dll, "BinkNextFrame", dll_next);
        let close = bind(Mode::NotLooping, dll, "BinkClose", dll_close);
        let do_async = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncMulti", dll_wait);
        bind(Mode::NotLooping, dll, "BinkWait", dll_wait);
        assert_ne!(wait as usize, dll_wait as *const () as usize);
        // A lookup of the wrapper itself gives it back.
        assert_eq!(wrap_with(None, dll, "BinkWait", wait as usize), wait as usize);
        // A second Bink DLL keeps its own exports.
        assert_eq!(wrap_with(Some(Mode::NotLooping), "bink2other.dll", "BinkWait", 0x2000), 0x2000);

        // A movie that plays once is on its last frame at its first wait.
        let mut intro = movie(300, 0);
        let intro_ptr: *mut Movie = &mut *intro;
        assert_eq!(wait(intro_ptr, 0, 0, 0), 0);
        assert_eq!((intro.frame_num, intro.last_frame_num), (300, 300));
        assert_eq!(do_async(intro_ptr, 0, 0, 0), 1);
        assert_eq!(next(intro_ptr, 0, 0, 0), 0);
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);

        // A looping one plays.
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 7);
        next(menu_ptr, 0, 0, 0);
        assert_eq!(menu.frame_num, 2);

        close(intro_ptr, 0, 0, 0);
        close(menu_ptr, 0, 0, 0);
        assert_eq!(CLOSED.load(Ordering::Relaxed), 2);
    }
}
