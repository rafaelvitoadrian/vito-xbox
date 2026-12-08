//! The card's own maximum and minimum of floats, asked once at the start for
//! `DARNER_NATIVE_MAX_MIN=auto` (`darner_shader::emit::native_max_min`).
//!
//! The console's `v_max_f32` and `v_min_f32` order -0 below +0 (RDNA2 ISA);
//! DXIL's FMax and FMin leave the order of two zeros to the host, so the
//! translator adds a test of both operands' bits and a select to every one of
//! them (`emit/lower/minmax.rs`). An RTX 5080 orders the zeros as the console
//! does with FMax and FMin alone (2026-12-07, the card test
//! `the_cards_maximum_and_minimum_order_the_zeros_as_the_console`), and
//! `DARNER_NATIVE_MAX_MIN=1` leaves the test out (-17.5 % ALU together with
//! the other exact near-native forms). Other cards and drivers need not: WARP's
//! maximum of two zeros depends on the order of its operands (`minmax.rs`,
//! `med3_clamp`). `auto` takes the native form only where this probe saw the
//! card order them so; the answer is in the shader cache's key
//! (`darner_shader::emit::host_settings`), so a cache made on one card is not
//! served on another that answers otherwise.
//!
//! The probe is a compute program compiled by DXC (`-Gis`: no fast-math
//! flags, as the translator writes none) that stores FMax and FMin of every
//! pair of [`VALUES`], read from a buffer so the compiler cannot fold them.
//! What it stores is compared with the console's results where those do not
//! depend on the host ([`console`]): two zeros (the order in question), and
//! two plain numbers (to show the program ran). Pairs with a denormal or a
//! NaN, or one zero, are the card's own in both forms of the translation (the
//! test is false for them), and are not compared. Any failure (no DXC, no
//! device, a refused pipeline, the card not done within 10 s) answers no.
//! Run only when the switch is `auto` or `1` (the latter only to say so); it
//! runs before the first translation, from the cache key's `build`.

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use darner_shader::emit::NativeMaxMin;

/// The floats every pair is made of (bits): both zeros, the smallest and
/// largest denormals of both signs, the smallest normal, ±1, the largest
/// finite numbers, both infinities, quiet NaNs of both signs and a signalling
/// one.
const VALUES: [u32; 16] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x007F_FFFF,
    0x807F_FFFF,
    0x0080_0000,
    0x3F80_0000,
    0xBF80_0000,
    0x7F7F_FFFF,
    0xFF7F_FFFF,
    0x7F80_0000,
    0xFF80_0000,
    0x7FC0_0000,
    0xFFC0_0000,
    0x7F80_0001,
];

/// Pair `i * N + j` is (`values[i]`, `values[j]`); it stores FMax's bits, then FMin's.
const BODY: &str = r#"
ByteAddressBuffer values : register(t0);
RWByteAddressBuffer stored : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= N * N) {
        return;
    }
    float a = asfloat(values.Load(id.x / N * 4));
    float b = asfloat(values.Load(id.x % N * 4));
    stored.Store2(id.x * 8, uint2(asuint(max(a, b)), asuint(min(a, b))));
}
"#;

/// Asks the card once, if `DARNER_NATIVE_MAX_MIN` is `auto` or `1`, and tells
/// the translator the answer (`darner_shader::emit::set_native_max_min_probed`).
/// Called before any shader is translated.
pub(crate) fn probe() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let asked = darner_shader::emit::native_max_min_asked();
        if asked == NativeMaxMin::Off {
            return;
        }
        let answer = match crate::host::host() {
            Some(host) => run(&host.device).and_then(|stored| agree(&VALUES, &stored).map_err(|m| m.to_string())),
            None => Err("no host device".to_owned()),
        };
        darner_shader::emit::set_native_max_min_probed(answer.is_ok());
        let yes = if answer.is_ok() { "yes" } else { "no" };
        let why = answer.err().unwrap_or_default();
        match asked {
            NativeMaxMin::Auto => {
                let form = if darner_shader::emit::native_max_min() { "takes the native form" } else { "keeps the emulation" };
                tracing::info!(%why, "card min/max order the zeros as the console: {yes} (DARNER_NATIVE_MAX_MIN=auto {form})");
            }
            NativeMaxMin::On if yes == "no" => {
                tracing::warn!(%why, "card min/max order the zeros as the console: no (DARNER_NATIVE_MAX_MIN=1 takes the native form anyway: a zero may come out with the other sign)");
            }
            _ => tracing::info!("card min/max order the zeros as the console: yes (DARNER_NATIVE_MAX_MIN=1 takes the native form)"),
        }
    });
}

/// A pair whose stored bits are not the console's.
#[derive(Debug, PartialEq, Eq)]
struct Mismatch {
    max: bool,
    a: u32,
    b: u32,
    got: u32,
    want: u32,
}

impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { max, a, b, got, want } = self;
        let op = if *max { "max" } else { "min" };
        write!(f, "{op}({a:#010x}, {b:#010x}) stored {got:#010x}, the console's is {want:#010x}")
    }
}

/// What the console stores for the maximum (`max`) or minimum of the floats
/// with bits `a` and `b`, where that does not depend on the host: of two zeros
/// +0 for the maximum unless both are -0, -0 for the minimum unless neither is
/// (the order `emit/lower/minmax.rs` writes out); of two numbers that are
/// neither zeros, denormals nor NaNs, the greater or lesser. `None` for the
/// rest: there the translation takes the card's own FMax and FMin whether or
/// not the switch is on.
fn console(max: bool, a: u32, b: u32) -> Option<u32> {
    let zero = |x: u32| x & 0x7FFF_FFFF == 0;
    if zero(a) && zero(b) {
        return Some(if max { a & b } else { a | b });
    }
    // (normal or infinite: the exponent is not 0, and no NaN)
    let plain = |x: u32| x & 0x7F80_0000 != 0 && x & 0x7FFF_FFFF <= 0x7F80_0000;
    if !(plain(a) && plain(b)) {
        return None;
    }
    let a_first = f32::from_bits(a) >= f32::from_bits(b);
    Some(if a_first == max { a } else { b })
}

/// Whether `stored` (FMax's and FMin's bits of every pair of `values`, pair
/// `i * n + j` being (`values[i]`, `values[j]`)) agrees with the console
/// wherever [`console`] decides; the first pair that does not, if any. Pure,
/// for testing.
fn agree(values: &[u32], stored: &[[u32; 2]]) -> Result<(), Mismatch> {
    let n = values.len();
    if stored.len() != n * n {
        // (nothing stored: no pair can agree; reported as the first zero pair)
        return Err(Mismatch { max: true, a: 0, b: 0x8000_0000, got: u32::MAX, want: 0 });
    }
    for (i, &a) in values.iter().enumerate() {
        for (j, &b) in values.iter().enumerate() {
            let [max, min] = stored[i * n + j];
            for (is_max, got) in [(true, max), (false, min)] {
                if let Some(want) = console(is_max, a, b)
                    && got != want
                {
                    return Err(Mismatch { max: is_max, a, b, got, want });
                }
            }
        }
    }
    Ok(())
}

fn buffer_desc(bytes: u64, uav: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    }
}

fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    bytes: u64,
    uav: bool,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, String> {
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation with a valid description.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes, uav),
            state,
            None,
            &mut out,
        )
    }
    .map_err(|e| format!("a buffer: {e}"))?;
    out.ok_or_else(|| "a buffer: none made".to_owned())
}

/// Runs the probe on `device` with a compute queue of its own: FMax's and
/// FMin's bits of every pair of [`VALUES`].
fn run(device: &ID3D12Device) -> Result<Vec<[u32; 2]>, String> {
    let n = VALUES.len();
    let source = format!("#define N {n}\n{BODY}");
    let code = crate::hlsl::dxc_compile_with("min/max probe", &source, "main", "cs_6_0", &["-Gis"])
        .map_err(|e| format!("DXC: {e}"))?;
    let out_bytes = (n * n * 8) as u64;
    let failed = |what: &'static str| move |e: windows::core::Error| format!("{what}: {e}");
    // SAFETY: objects of our own on a live device; the list records only them,
    // and the CPU reads the read-back buffer after the queue's fence says the
    // list ran. On a timeout every object is leaked, never released in use.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).map_err(failed("the root signature"))?;
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .map_err(failed("the pipeline"))?;
        let values = buffer(device, D3D12_HEAP_TYPE_UPLOAD, (n * 4) as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut mapped = std::ptr::null_mut();
        values.Map(0, None, Some(&mut mapped)).map_err(failed("mapping the values"))?;
        std::ptr::copy_nonoverlapping(VALUES.as_ptr(), mapped.cast::<u32>(), n);
        values.Unmap(0, None);
        let out = buffer(device, D3D12_HEAP_TYPE_DEFAULT, out_bytes, true, D3D12_RESOURCE_STATE_COMMON)?;
        let back = buffer(device, D3D12_HEAP_TYPE_READBACK, out_bytes, false, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .map_err(failed("a compute queue"))?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).map_err(failed("an allocator"))?;
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)
            .map_err(failed("a list"))?;
        list.SetComputeRootSignature(&root);
        list.SetComputeRootShaderResourceView(0, values.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
        list.ResourceBarrier(&[crate::host::transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.Dispatch((n * n).div_ceil(64) as u32, 1, 1);
        list.ResourceBarrier(&[crate::host::transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&back, 0, &out, 0, out_bytes);
        list.Close().map_err(failed("closing the list"))?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(failed("a fence"))?;
        let event = CreateEventW(None, false, false, None).map_err(failed("an event"))?;
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().map_err(failed("the list"))?)]);
        let waited = queue
            .Signal(&fence, 1)
            .and_then(|()| fence.SetEventOnCompletion(1, event))
            .map(|()| WaitForSingleObject(event, 10_000).0 == 0);
        if !matches!(waited, Ok(true)) || fence.GetCompletedValue() < 1 {
            // (still running, or not known: nothing it uses may be released)
            std::mem::forget((root, pso, values, out, back, queue, allocator, list, fence));
            return Err("the card did not finish it within 10 s".to_owned());
        }
        let _ = CloseHandle(event);
        device.GetDeviceRemovedReason().map_err(failed("the device was removed"))?;
        let mut read = std::ptr::null_mut();
        back.Map(0, None, Some(&mut read)).map_err(failed("mapping the results"))?;
        let words = std::slice::from_raw_parts(read.cast::<u32>(), n * n * 2);
        let stored = words.chunks_exact(2).map(|w| [w[0], w[1]]).collect();
        back.Unmap(0, None);
        Ok(stored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card's FMax or FMin of `a` and `b`: a NaN skipped, denormals
    /// flushed when `flush` (the operand's own bits kept), and of two zeros
    /// the console's order when `ordered`, the first operand when not.
    fn card(max: bool, a: u32, b: u32, ordered: bool, flush: bool) -> u32 {
        let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
        let zero = |x: u32| x & 0x7FFF_FFFF == 0;
        if nan(a) {
            return b;
        }
        if nan(b) {
            return a;
        }
        if zero(a) && zero(b) {
            return if ordered { console(max, a, b).unwrap() } else { a };
        }
        let value = |x: u32| if flush && x & 0x7F80_0000 == 0 { 0.0 } else { f32::from_bits(x) };
        let (fa, fb) = (value(a), value(b));
        if fa == fb {
            return a;
        }
        if (fa > fb) == max { a } else { b }
    }

    fn stored(ordered: bool, flush: bool) -> Vec<[u32; 2]> {
        let mut out = Vec::new();
        for &a in &VALUES {
            for &b in &VALUES {
                out.push([card(true, a, b, ordered, flush), card(false, a, b, ordered, flush)]);
            }
        }
        out
    }

    /// Of two zeros: the maximum is -0 only of two -0, the minimum +0 only of two +0.
    #[test]
    fn the_console_orders_minus_zero_below_plus_zero() {
        let (p, m) = (0x0000_0000, 0x8000_0000);
        for (a, b, max, min) in [(p, p, p, p), (p, m, p, m), (m, p, p, m), (m, m, m, m)] {
            assert_eq!(console(true, a, b), Some(max), "max({a:#x}, {b:#x})");
            assert_eq!(console(false, a, b), Some(min), "min({a:#x}, {b:#x})");
        }
        assert_eq!(console(true, 0xBF80_0000, 0x7F80_0000), Some(0x7F80_0000));
        assert_eq!(console(false, 0xBF80_0000, 0x7F80_0000), Some(0xBF80_0000));
        // a denormal, a NaN or one zero: the card's own in both forms
        for (a, b) in [(1, 0), (0x7FC0_0000, 0x3F80_0000), (0, 0x3F80_0000), (0x8000_0001, 0x8000_0000)] {
            assert_eq!(console(true, a, b), None);
            assert_eq!(console(false, a, b), None);
        }
    }

    /// A card that orders the zeros passes, whatever it makes of denormals and NaNs.
    #[test]
    fn a_card_that_orders_the_zeros_passes() {
        assert_eq!(agree(&VALUES, &stored(true, false)), Ok(()));
        assert_eq!(agree(&VALUES, &stored(true, true)), Ok(()));
    }

    /// A card that gives either zero (here the first operand) fails, on a pair of zeros.
    #[test]
    fn a_card_that_gives_either_zero_fails() {
        let miss = agree(&VALUES, &stored(false, false)).unwrap_err();
        assert_eq!(miss.a & 0x7FFF_FFFF, 0);
        assert_eq!(miss.b & 0x7FFF_FFFF, 0);
        assert_ne!(miss.got, miss.want);
        assert!(miss.to_string().contains("the console's is"));
    }

    /// The probe runs on the card when there is one and DXC is found, and the plain numbers
    /// come out as the console's (what the zeros do is the card's: printed, not asserted).
    #[test]
    fn the_probe_runs_on_the_card() {
        let Some(host) = crate::host::host() else { return };
        let stored = match run(&host.device) {
            Ok(stored) => stored,
            Err(e) if e.starts_with("DXC") => return,
            Err(e) => panic!("the probe failed: {e}"),
        };
        assert_eq!(stored.len(), VALUES.len() * VALUES.len());
        let answer = agree(&VALUES, &stored);
        eprintln!("card min/max order the zeros as the console: {answer:?}");
        if let Err(miss) = answer {
            assert_eq!(miss.a & 0x7FFF_FFFF | miss.b & 0x7FFF_FFFF, 0, "a plain pair differs: {miss}");
        }
    }

    /// A probe that stored nothing, or nothing it computed, fails.
    #[test]
    fn a_probe_that_did_not_run_fails() {
        assert!(agree(&VALUES, &[]).is_err());
        assert!(agree(&VALUES, &vec![[0, 0]; VALUES.len() * VALUES.len()]).is_err());
        // A maximum taken for a minimum: the plain numbers show it.
        let swapped: Vec<[u32; 2]> = stored(true, false).iter().map(|&[x, n]| [n, x]).collect();
        assert!(agree(&VALUES, &swapped).is_err());
    }
}
