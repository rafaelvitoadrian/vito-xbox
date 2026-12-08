//! Does the card run two D3D12 queues at the same time, or take turns
//! between them? Three streams of work, each recorded once into its own
//! lists: G, mesh draws of the game's shape (the pipeline of
//! `mesh_bench::bench_mesh_game_shape`, case A: 128-lane groups of about
//! 59 us, nine attributes, two groups a draw, here into one RGBA16F target
//! and a D32 depth buffer of its own; latency-bound, few shader cores
//! busy); C, compute that fills the card (2560x1440 in 8x8 groups, sixteen
//! texture loads, arithmetic and one store a thread, 16 dispatches to 16
//! distinct textures, no barriers; C3 is the same with 48); S, 400 small
//! dispatches of 64 groups with an unordered-access barrier after each.
//! Each is sized by a calibration loop (G and C to about 4 ms alone, C3 to
//! about 12, S to about 3), then timed alone, in one list, and on two
//! queues (direct + compute, direct + direct) at the three priority cases.
//! The wall time runs from the first `ExecuteCommandLists` until every
//! fence is seen signalled (polled); a stream's start and end are its
//! list's timestamps mapped to the CPU clock through the queue's
//! `GetClockCalibration`, its end the moment its fence is seen. `overlap`
//! is `(sum - wall) / (sum - max)` of the alone times: 1 = fully at once,
//! 0 = taking turns.
//!
//! Ignored by default; run it with
//! `cargo test -p darner-gpu --release --lib queue_bench -- --ignored --nocapture`.
//! It needs no title files. `DARNER_TEST_DEBUG_LAYER=1` turns the D3D12
//! debug layer on (the test then fails on any error it reports; its
//! times mean nothing); `DARNER_QUEUE_BENCH_OUT=<file>` also writes the
//! printed lines there; `DARNER_ADAPTER` picks the card. Set `DARNER_DXC`
//! to the folder holding `dxcompiler.dll` and `dxil.dll` if the compiler
//! is not found.

use super::mesh_bench::{
    GAME_CALIBRATE, GAME_SIDE, GAME_SPACING, GAME_TARGET_US, buffer_desc, committed, dxc, make_pso4, median,
    source4,
};
use super::*;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC,
};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

/// The compute streams' picture, the dispatches of C and C3, S's
/// dispatches and the side of its one texture, and the chunks of the
/// interleaved one-list case.
const WIDTH: u32 = 2560;
const HEIGHT: u32 = 1440;
const C_DISPATCHES: u32 = 16;
const C3_DISPATCHES: u32 = 48;
const S_DISPATCHES: u32 = 400;
const S_SIDE: u32 = 64;
const CHUNKS: u32 = 16;
/// Alone times aimed at (ms): G, C (C3 is three of it), S.
const G_MS: f64 = 4.0;
const C_MS: f64 = 4.0;
const S_MS: f64 = 3.0;
/// Groups of each G draw (as the game-shape benchmark's case A), and the
/// draws timed first when sizing G.
const G_GROUPS: u32 = 2;
const G_PROBE: u32 = 512;
const WARMUPS: usize = 3;
const RUNS: usize = 15;
const CAL_RUNS: usize = 7;
const LATENCY_RUNS: usize = 21;

/// Descriptors of the shader-visible heap: the input texture's SRV and
/// UAV, then the outputs of C and C3, then S's texture, then a null SRV
/// (what the shaders that read no texture have in their SRV table).
const D_INPUT_SRV: u64 = 0;
const D_INPUT_UAV: u64 = 1;
const D_OUT: u64 = 2;
const D_CELL: u64 = D_OUT + C3_DISPATCHES as u64;
const D_NULL_SRV: u64 = D_CELL + 1;

const RS_C: &str = "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))";

const LIGHT: &str = r#"
#define RS "@RS@"
cbuffer K : register(b0) { uint alu; uint salt; uint w; uint h; };
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void light(uint3 id : SV_DispatchThreadID) {
    float4 a = float4(0, 0, 0, 0), b = a;
    [unroll] for (uint k = 0; k < 16; k++) {
        int2 o = int2((int)(k & 3u) * 6 - 9, (int)(k >> 2) * 6 - 9);
        int2 p = clamp(int2(id.xy) + o, int2(0, 0), int2(w - 1, h - 1));
        float4 v = src.Load(int3(p, 0));
        if (k & 1u) a = mad(a, 0.75, v); else b = mad(b, 0.8, v * v);
    }
    float x = a.x + (float)salt * 0.000001, y = b.y + 0.5;
    [loop] for (uint i = 0; i < alu; i++) {
        x = mad(x, 1.0001, 0.0001 * (float)(i & 7u));
        y = mad(y, 0.9999, x * 0.0001);
    }
    dst[id.xy] = float4(frac(x), frac(y), a.z, b.w);
}
[RootSignature(RS)] [numthreads(8, 8, 1)]
void fill(uint3 id : SV_DispatchThreadID) {
    uint s = id.x * 0x9E3779B1u ^ id.y * 0x85EBCA6Bu ^ salt;
    s ^= s >> 15; s *= 0x2C1B3C6Du; s ^= s >> 12;
    dst[id.xy] = float4((s & 255) / 255.0, ((s >> 8) & 255) / 255.0, ((s >> 16) & 255) / 255.0, 1);
}
"#;

const SERIAL: &str = r#"
#define RS "@RS@"
cbuffer K : register(b0) { uint alu; uint salt; uint w; uint h; };
RWTexture2D<float> cell : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void serial(uint3 id : SV_DispatchThreadID) {
    float x = cell[id.xy] + (float)salt;
    [loop] for (uint i = 0; i < alu; i++) x = mad(x, 0.9999, 0.0001 * (float)(i & 7u));
    cell[id.xy] = frac(x);
}
"#;

/// A queue, its fence and the last value signalled, and its timestamp
/// frequency.
struct Qu {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    freq: f64,
}

/// A list recorded once and run many times, with the readback of its two
/// timestamps (query slots `slot` and `slot + 1`).
struct Lst {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList6,
    back: ID3D12Resource,
    slot: u32,
}

/// One G stream's own target, depth buffer and root buffers.
struct Side {
    _color: ID3D12Resource,
    _depth: ID3D12Resource,
    _cbv: ID3D12Resource,
    _srv: ID3D12Resource,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    cbv_gpu: u64,
    srv_gpu: u64,
}

/// Everything the streams bind.
struct Kit {
    mesh_root: ID3D12RootSignature,
    comp_root: ID3D12RootSignature,
    mesh: ID3D12PipelineState,
    light: ID3D12PipelineState,
    serial: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u64,
    sides: Vec<Side>,
    stamps: ID3D12QueryHeap,
}

impl Kit {
    fn table(&self, i: u64) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a plain query on a live heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() };
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start.ptr + i * self.step }
    }

    /// Draws `d0..d1` of G into side `side`'s target, with a chain of `n`.
    fn g(&self, l: &ID3D12GraphicsCommandList6, side: usize, n: u32, d0: u32, d1: u32, groups: u32) {
        let s = &self.sides[side];
        // SAFETY: recording into an open direct list; everything bound
        // outlives every run of it.
        unsafe {
            l.OMSetRenderTargets(1, Some(&s.rtv), false, Some(&s.dsv));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                Width: GAME_SIDE as f32,
                Height: GAME_SIDE as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            l.RSSetScissorRects(&[RECT { left: 0, top: 0, right: GAME_SIDE as i32, bottom: GAME_SIDE as i32 }]);
            l.SetGraphicsRootSignature(&self.mesh_root);
            l.SetPipelineState(&self.mesh);
            l.SetGraphicsRoot32BitConstant(0, d0 * groups, 0);
            l.SetGraphicsRoot32BitConstant(0, n, 1);
            l.SetGraphicsRoot32BitConstant(0, 0, 2);
            l.SetGraphicsRoot32BitConstant(0, GAME_SPACING.to_bits(), 3);
            l.SetGraphicsRootConstantBufferView(1, s.cbv_gpu);
            l.SetGraphicsRootShaderResourceView(2, s.srv_gpu);
            for d in d0..d1 {
                l.SetGraphicsRoot32BitConstant(0, d * groups, 0);
                l.DispatchMesh(groups, 1, 1);
            }
        }
    }

    /// C's dispatches `from..to`, each to its own output, no barriers.
    fn c(&self, l: &ID3D12GraphicsCommandList6, alu: u32, from: u32, to: u32) {
        // SAFETY: as in `g`.
        unsafe {
            l.SetComputeRootSignature(&self.comp_root);
            l.SetPipelineState(&self.light);
            l.SetComputeRoot32BitConstants(0, 4, [alu, 0, WIDTH, HEIGHT].as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, self.table(D_INPUT_SRV));
            for i in from..to {
                l.SetComputeRoot32BitConstant(0, i, 1);
                l.SetComputeRootDescriptorTable(2, self.table(D_OUT + u64::from(i)));
                l.Dispatch(WIDTH / 8, HEIGHT / 8, 1);
            }
        }
    }

    /// S: `count` dispatches of 8x8 groups on one texture, each followed by
    /// an unordered-access barrier.
    fn s(&self, l: &ID3D12GraphicsCommandList6, alu: u32, count: u32) {
        // SAFETY: as in `g`.
        unsafe {
            l.SetComputeRootSignature(&self.comp_root);
            l.SetPipelineState(&self.serial);
            l.SetComputeRoot32BitConstants(0, 4, [alu, 0, S_SIDE, S_SIDE].as_ptr().cast(), 0);
            // Never read by S; set because the root signature has it.
            l.SetComputeRootDescriptorTable(1, self.table(D_NULL_SRV));
            l.SetComputeRootDescriptorTable(2, self.table(D_CELL));
            for i in 0..count {
                l.SetComputeRoot32BitConstant(0, i, 1);
                l.Dispatch(S_SIDE / 8, S_SIDE / 8, 1);
                l.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
            }
        }
    }
}

impl Lst {
    /// Resets the list (its last run done) and stamps its start.
    fn open(&self, kit: &Kit) {
        // SAFETY: the list's last run has been waited for.
        unsafe {
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            self.list.SetDescriptorHeaps(&[Some(kit.heap.clone())]);
            self.list.EndQuery(&kit.stamps, D3D12_QUERY_TYPE_TIMESTAMP, self.slot);
        }
    }

    /// Stamps its end, resolves both stamps and closes it.
    fn close(&self, kit: &Kit) {
        // SAFETY: recording into an open list.
        unsafe {
            self.list.EndQuery(&kit.stamps, D3D12_QUERY_TYPE_TIMESTAMP, self.slot + 1);
            self.list.ResolveQueryData(&kit.stamps, D3D12_QUERY_TYPE_TIMESTAMP, self.slot, 2, &self.back, 0);
            self.list.Close().unwrap();
        }
    }
}

fn qpc() -> i64 {
    let mut t = 0i64;
    // SAFETY: writes one integer.
    unsafe { QueryPerformanceCounter(&mut t) };
    t
}

/// One run: each part's list on its queue, back to back, then the fences
/// polled. The wall ms, and for each part its start and end ms (from the
/// first submission; end = fence seen) and its own card ms (stamps).
fn submit(queues: &mut [Qu], lists: &[Lst], parts: &[(usize, usize)], qf: f64) -> (f64, Vec<[f64; 3]>) {
    // SAFETY: plain submissions of closed lists whose last runs are done;
    // the readbacks are mapped after their fences.
    unsafe {
        let cal: Vec<(u64, u64)> = parts
            .iter()
            .map(|&(q, _)| {
                let (mut g, mut c) = (0u64, 0u64);
                queues[q].queue.GetClockCalibration(&mut g, &mut c).unwrap();
                (g, c)
            })
            .collect();
        let t0 = qpc();
        for &(q, l) in parts {
            let qu = &mut queues[q];
            qu.queue.ExecuteCommandLists(&[Some(lists[l].list.cast::<ID3D12CommandList>().unwrap())]);
            qu.value += 1;
            qu.queue.Signal(&qu.fence, qu.value).unwrap();
        }
        let mut done = vec![0i64; parts.len()];
        let deadline = t0 + (qf * 10.0) as i64;
        while done.contains(&0) {
            for (k, &(q, _)) in parts.iter().enumerate() {
                if done[k] == 0 && queues[q].fence.GetCompletedValue() >= queues[q].value {
                    done[k] = qpc();
                }
            }
            if qpc() > deadline {
                panic!("a run took over 10 s: device lost or hung");
            }
            std::hint::spin_loop();
        }
        let ms = |t: f64| t / qf * 1e3;
        let wall = ms((*done.iter().max().unwrap() - t0) as f64);
        let mut out = Vec::new();
        for (k, &(q, l)) in parts.iter().enumerate() {
            let back = &lists[l].back;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let t = std::slice::from_raw_parts(data.cast::<u64>(), 2);
            let (b, e) = (t[0], t[1]);
            back.Unmap(0, None);
            let f = queues[q].freq;
            let (g0, c0) = cal[k];
            let start = (c0 as f64 - t0 as f64 + (b as i128 - g0 as i128) as f64 * qf / f) / qf * 1e3;
            let gpu = e.saturating_sub(b) as f64 / f * 1e3;
            out.push([start, ms((done[k] - t0) as f64), gpu]);
        }
        (wall, out)
    }
}

/// The debug layer's errors since the last call.
fn errors(info: &Option<ID3D12InfoQueue>) -> Vec<String> {
    let Some(q) = info else { return Vec::new() };
    let mut out = Vec::new();
    // SAFETY: each message read into a buffer of its size.
    unsafe {
        for i in 0..q.GetNumStoredMessages() {
            let mut size = 0;
            if q.GetMessage(i, None, &mut size).is_err() || size == 0 {
                continue;
            }
            let mut buffer = vec![0u64; size.div_ceil(8)];
            let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(m), &mut size).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                let text = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength);
                out.push(format!("id {}: {}", (*m).ID.0, String::from_utf8_lossy(text).trim_end_matches('\0')));
            }
        }
        q.ClearStoredMessages();
    }
    out
}

/// Solves `time(a) = target` for `a >= 0`, `time` near linear in `a`:
/// `a = 0` and `probe` first, then one secant step if the first guess
/// missed by more than 10 %. The `a` and its time.
fn solve(time: &mut impl FnMut(u32) -> f64, target: f64, probe: u32) -> (u32, f64) {
    let t0 = time(0);
    if t0 >= target {
        return (0, t0);
    }
    let t1 = time(probe);
    let slope = (t1 - t0) / f64::from(probe);
    if slope <= 0.0 {
        return (probe, t1);
    }
    let a = ((target - t0) / slope).round().max(1.0) as u32;
    let t = time(a);
    if (t / target - 1.0).abs() <= 0.10 {
        return (a, t);
    }
    let slope = (t - t0) / f64::from(a);
    if slope <= 0.0 {
        return (a, t);
    }
    let a = ((target - t0) / slope).round().max(1.0) as u32;
    (a, time(a))
}

/// One arrangement: its name, the (queue, list) parts submitted in order,
/// the label of each part, and the alone arrangements its sum is made of.
struct Arr {
    name: String,
    parts: Vec<(usize, usize)>,
    labels: Vec<&'static str>,
    alone: Vec<usize>,
}

#[test]
#[ignore = "benchmark; see the module notes"]
fn bench_two_queues() {
    let mut lines: Vec<String> = Vec::new();
    macro_rules! say {
        ($($t:tt)*) => {{
            let s = format!($($t)*);
            eprintln!("{s}");
            lines.push(s);
        }};
    }
    let Some((adapter, adapter_name, _)) = darner_shader::emit::host::hardware_adapter() else {
        eprintln!("no adapter");
        return;
    };
    let layer = std::env::var_os("DARNER_TEST_DEBUG_LAYER").is_some_and(|v| v == "1");
    // SAFETY: plain D3D12 object creation and recording with valid
    // descriptions; every object outlives the lists recorded and run below,
    // and each run is waited for before its list or allocator is reset.
    unsafe {
        if layer {
            let mut debug: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut debug) {
                Ok(()) => debug.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => eprintln!("no debug layer: {e}"),
            }
        }
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let device2: ID3D12Device2 = device.cast().expect("ID3D12Device2");
        let info = if layer { device.cast::<ID3D12InfoQueue>().ok() } else { None };
        if let Some(q) = &info {
            let _ = q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, false);
            let _ = q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, false);
            q.ClearStoredMessages();
        }
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        let mesh_ok = device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, (&raw mut options).cast(), size_of_val(&options) as u32)
            .is_ok()
            && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
        if !mesh_ok {
            eprintln!("no mesh shader support");
            return;
        }
        let driver = darner_shader::emit::host::adapter_driver() as u64;
        say!(
            "queue bench: {adapter_name}, driver {}.{}.{}.{}, compute {WIDTH}x{HEIGHT}, mesh targets {GAME_SIDE}x{GAME_SIDE}; \
             debug layer {}; median of {RUNS} runs after {WARMUPS} warm-ups, arrangements interleaved",
            driver >> 48,
            (driver >> 32) & 0xFFFF,
            (driver >> 16) & 0xFFFF,
            driver & 0xFFFF,
            if layer { "ON (times mean nothing)" } else { "off" },
        );

        // Queues: 0 direct A, 1 direct B, 2 compute, 3 compute high,
        // 4 direct A high, 5 direct B high.
        let (qa, qb, qc, qch, qah, qbh) = (0usize, 1, 2, 3, 4, 5);
        let mut queues: Vec<Qu> = [
            (D3D12_COMMAND_LIST_TYPE_DIRECT, false),
            (D3D12_COMMAND_LIST_TYPE_DIRECT, false),
            (D3D12_COMMAND_LIST_TYPE_COMPUTE, false),
            (D3D12_COMMAND_LIST_TYPE_COMPUTE, true),
            (D3D12_COMMAND_LIST_TYPE_DIRECT, true),
            (D3D12_COMMAND_LIST_TYPE_DIRECT, true),
        ]
        .iter()
        .map(|&(kind, high)| {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: kind,
                    Priority: if high {
                        D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
                    } else {
                        D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0
                    },
                    ..Default::default()
                })
                .unwrap();
            let freq = queue.GetTimestampFrequency().unwrap() as f64;
            Qu { queue, fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), value: 0, freq }
        })
        .collect();
        let mut qf = 0i64;
        QueryPerformanceFrequency(&mut qf);
        let qf = qf as f64;

        // Shaders.
        let mesh_text = source4(false, 1, 128);
        let ms = dxc(&mesh_text, "ms", "ms_6_5").unwrap();
        let ps = dxc(&mesh_text, "ps", "ps_6_5").unwrap();
        let light_cs = dxc(&LIGHT.replace("@RS@", RS_C), "light", "cs_6_0").unwrap();
        let fill_cs = dxc(&LIGHT.replace("@RS@", RS_C), "fill", "cs_6_0").unwrap();
        let serial_cs = dxc(&SERIAL.replace("@RS@", RS_C), "serial", "cs_6_0").unwrap();
        let mesh_root: ID3D12RootSignature = device.CreateRootSignature(0, &ms).unwrap();
        let comp_root: ID3D12RootSignature = device.CreateRootSignature(0, &light_cs).unwrap();
        let mesh = make_pso4(&device2, &mesh_root, &ms, &ps, 1, true).unwrap();
        let compute = |code: &[u8]| -> ID3D12PipelineState {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&comp_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc).unwrap()
        };
        let (light, fill, serial) = (compute(&light_cs), compute(&fill_cs), compute(&serial_cs));

        // Textures, all created in their final states (the input is filled
        // once below, then read only).
        let tex = |w: u32, h: u32, format: DXGI_FORMAT, flags, state| {
            committed(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(w),
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: flags,
                    ..Default::default()
                },
                state,
            )
        };
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let input = tex(WIDTH, HEIGHT, DXGI_FORMAT_R8G8B8A8_UNORM, uav, ua);
        let outputs: Vec<ID3D12Resource> =
            (0..C3_DISPATCHES).map(|_| tex(WIDTH, HEIGHT, DXGI_FORMAT_R8G8B8A8_UNORM, uav, ua)).collect();
        let cell = tex(S_SIDE, S_SIDE, DXGI_FORMAT_R32_FLOAT, uav, ua);
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: (D_NULL_SRV + 1) as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .unwrap();
        let step = u64::from(device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV));
        let cpu = |i: u64| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (i * step) as usize,
        };
        device.CreateShaderResourceView(&input, None, cpu(D_INPUT_SRV));
        device.CreateUnorderedAccessView(&input, None::<&ID3D12Resource>, None, cpu(D_INPUT_UAV));
        for (i, o) in outputs.iter().enumerate() {
            device.CreateUnorderedAccessView(o, None::<&ID3D12Resource>, None, cpu(D_OUT + i as u64));
        }
        device.CreateUnorderedAccessView(&cell, None::<&ID3D12Resource>, None, cpu(D_CELL));
        device.CreateShaderResourceView(
            None::<&ID3D12Resource>,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            }),
            cpu(D_NULL_SRV),
        );

        // The two G streams' targets.
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 2,
                ..Default::default()
            })
            .unwrap();
        let dsvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: 2,
                ..Default::default()
            })
            .unwrap();
        let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let dsv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let sides: Vec<Side> = (0..2)
            .map(|k| {
                let color = tex(
                    GAME_SIDE,
                    GAME_SIDE,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                );
                let depth = tex(
                    GAME_SIDE,
                    GAME_SIDE,
                    DXGI_FORMAT_D32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
                let rtv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtvs.GetCPUDescriptorHandleForHeapStart().ptr + k * rtv_step };
                let dsv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsvs.GetCPUDescriptorHandleForHeapStart().ptr + k * dsv_step };
                device.CreateRenderTargetView(&color, None, rtv);
                device.CreateDepthStencilView(&depth, None, dsv);
                let small = || committed(&device, D3D12_HEAP_TYPE_DEFAULT, &buffer_desc(8192), D3D12_RESOURCE_STATE_GENERIC_READ);
                let (cbv, srv) = (small(), small());
                let (cbv_gpu, srv_gpu) = (cbv.GetGPUVirtualAddress(), srv.GetGPUVirtualAddress());
                Side { _color: color, _depth: depth, _cbv: cbv, _srv: srv, rtv, dsv, cbv_gpu, srv_gpu }
            })
            .collect();

        // Lists: 0 G, 1 G', 2 C, 3 C3, 4 S (direct), 5 C, 6 C3, 7 S
        // (compute), 8 G then C, 9 G and C interleaved, 10 scratch.
        let kinds = [
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            // 11 G then S, 12 G and S interleaved, 13 G and C interleaved
            // with a barrier after each chunk of C.
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            // 14 to 17: G and S interleaved in 4, 80 and 400 chunks, and G with
            // 80 single dispatches of S (the rest of S after it).
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
        ];
        let (l_g, l_g2, l_cd, l_c3d, l_sd, l_cc, l_c3c, l_sc, l_gc, l_gci, l_cal) = (0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        let (l_gs, l_gsi, l_gcb) = (11usize, 12, 13);
        let (l_gs4, l_gs80, l_gs400, l_gs80one) = (14usize, 15, 16, 17);
        let stamps: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 2 * kinds.len() as u32,
                        NodeMask: 0,
                    },
                    &mut q,
                )
                .unwrap();
            q.unwrap()
        };
        let lists: Vec<Lst> = kinds
            .iter()
            .enumerate()
            .map(|(i, &kind)| {
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
                let list: ID3D12GraphicsCommandList6 = device.CreateCommandList(0, kind, &alloc, None).unwrap();
                list.Close().unwrap();
                let back = committed(&device, D3D12_HEAP_TYPE_READBACK, &buffer_desc(16), D3D12_RESOURCE_STATE_COPY_DEST);
                Lst { alloc, list, back, slot: 2 * i as u32 }
            })
            .collect();
        let kit = Kit { mesh_root, comp_root, mesh, light, serial, heap, step, sides, stamps };

        // Fill the input once, then leave it readable.
        {
            let l = &lists[l_cal];
            l.open(&kit);
            l.list.SetComputeRootSignature(&kit.comp_root);
            l.list.SetPipelineState(&fill);
            l.list.SetComputeRoot32BitConstants(0, 4, [0u32, 0x1234_5678, WIDTH, HEIGHT].as_ptr().cast(), 0);
            l.list.SetComputeRootDescriptorTable(1, kit.table(D_NULL_SRV));
            l.list.SetComputeRootDescriptorTable(2, kit.table(D_INPUT_UAV));
            l.list.Dispatch(WIDTH / 8, HEIGHT / 8, 1);
            l.list.ResourceBarrier(&[transition(&input, ua, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            l.close(&kit);
            submit(&mut queues, &lists, &[(qa, l_cal)], qf);
        }

        // Calibration, on direct queue A: the card ms of the scratch list as
        // `rec` records it (median after two warm-ups).
        let mut cal = |rec: &dyn Fn(&ID3D12GraphicsCommandList6), runs: usize| -> f64 {
            let l = &lists[l_cal];
            l.open(&kit);
            rec(&l.list);
            l.close(&kit);
            let mut v = Vec::new();
            for rep in 0..2 + runs {
                let (_, p) = submit(&mut queues, &lists, &[(qa, l_cal)], qf);
                if rep >= 2 {
                    v.push(p[0][2]);
                }
            }
            median(&mut v)
        };
        // The chain: one draw of one group to about 59 us, as the game-shape
        // benchmark does.
        let mut latency = |n: u32| cal(&|l| kit.g(l, 0, n, 0, 1, 1), LATENCY_RUNS) * 1e3;
        let l1 = latency(GAME_CALIBRATE);
        let mut n = ((f64::from(GAME_CALIBRATE) * GAME_TARGET_US / l1).round() as u32).max(1);
        let mut lat = latency(n);
        if (lat / GAME_TARGET_US - 1.0).abs() > 0.10 && n != GAME_CALIBRATE {
            let slope = (lat - l1) / (f64::from(n) - f64::from(GAME_CALIBRATE));
            if slope > 0.0 {
                n = (f64::from(GAME_CALIBRATE) + (GAME_TARGET_US - l1) / slope).round().max(1.0) as u32;
                lat = latency(n);
            }
        }
        drop(latency);
        // G's draws: a multiple of the chunks, scaled to about 4 ms.
        let g_time = |cal: &mut dyn FnMut(&dyn Fn(&ID3D12GraphicsCommandList6), usize) -> f64, draws: u32| {
            cal(&|l| kit.g(l, 0, n, 0, draws, G_GROUPS), CAL_RUNS)
        };
        let probe = g_time(&mut cal, G_PROBE);
        let round_draws = |d: f64| ((d / f64::from(CHUNKS)).round().max(1.0) as u32) * CHUNKS;
        let mut draws = round_draws(f64::from(G_PROBE) * G_MS / probe);
        let mut g_ms = g_time(&mut cal, draws);
        if (g_ms / G_MS - 1.0).abs() > 0.10 {
            draws = round_draws(f64::from(draws) * G_MS / g_ms);
            g_ms = g_time(&mut cal, draws);
        }
        say!(
            "calibration: G chain N={n} (one group {lat:.1} us), {draws} draws x {G_GROUPS} groups = {g_ms:.3} ms \
             ({G_PROBE} draws {probe:.3} ms)"
        );
        let (c_alu, c_ms) = solve(&mut |a| cal(&|l| kit.c(l, a, 0, C_DISPATCHES), CAL_RUNS), C_MS, 256);
        let c3_ms = cal(&|l| kit.c(l, c_alu, 0, C3_DISPATCHES), CAL_RUNS);
        say!(
            "calibration: C {C_DISPATCHES} dispatches of {}x{} groups, 16 loads + {c_alu} ALU steps = {c_ms:.3} ms; \
             C3 {C3_DISPATCHES} dispatches = {c3_ms:.3} ms",
            WIDTH / 8,
            HEIGHT / 8
        );
        let (s_alu, s_ms) = solve(&mut |a| cal(&|l| kit.s(l, a, S_DISPATCHES), CAL_RUNS), S_MS, 256);
        say!(
            "calibration: S {S_DISPATCHES} dispatches of {} groups + UAV barrier, {s_alu} ALU steps = {s_ms:.3} ms",
            (S_SIDE / 8) * (S_SIDE / 8)
        );
        say!(
            "timestamp frequency: direct {:.0} Hz, compute {:.0} Hz",
            queues[qa].freq,
            queues[qc].freq
        );

        // The final lists, recorded once.
        let record = |i: usize, rec: &dyn Fn(&ID3D12GraphicsCommandList6)| {
            lists[i].open(&kit);
            rec(&lists[i].list);
            lists[i].close(&kit);
        };
        record(l_g, &|l| kit.g(l, 0, n, 0, draws, G_GROUPS));
        record(l_g2, &|l| kit.g(l, 1, n, 0, draws, G_GROUPS));
        for (dl, cl, count) in [(l_cd, l_cc, C_DISPATCHES), (l_c3d, l_c3c, C3_DISPATCHES)] {
            record(dl, &|l| kit.c(l, c_alu, 0, count));
            record(cl, &|l| kit.c(l, c_alu, 0, count));
        }
        record(l_sd, &|l| kit.s(l, s_alu, S_DISPATCHES));
        record(l_sc, &|l| kit.s(l, s_alu, S_DISPATCHES));
        record(l_gc, &|l| {
            kit.g(l, 0, n, 0, draws, G_GROUPS);
            kit.c(l, c_alu, 0, C_DISPATCHES);
        });
        record(l_gci, &|l| {
            let (gs, cs) = (draws / CHUNKS, C_DISPATCHES / CHUNKS);
            for k in 0..CHUNKS {
                kit.g(l, 0, n, k * gs, (k + 1) * gs, G_GROUPS);
                kit.c(l, c_alu, k * cs, (k + 1) * cs);
            }
        });
        record(l_gs, &|l| {
            kit.g(l, 0, n, 0, draws, G_GROUPS);
            kit.s(l, s_alu, S_DISPATCHES);
        });
        record(l_gsi, &|l| {
            let (gs, ss) = (draws / CHUNKS, S_DISPATCHES / CHUNKS);
            for k in 0..CHUNKS {
                kit.g(l, 0, n, k * gs, (k + 1) * gs, G_GROUPS);
                kit.s(l, s_alu, ss);
            }
        });
        for (li, chunks, each) in [(l_gs4, 4u32, S_DISPATCHES / 4), (l_gs80, 80, S_DISPATCHES / 80), (l_gs400, 400, 1), (l_gs80one, 80, 1)] {
            record(li, &|l| {
                let gs = draws / chunks;
                for k in 0..chunks {
                    let end = if k + 1 == chunks { draws } else { (k + 1) * gs };
                    kit.g(l, 0, n, k * gs, end, G_GROUPS);
                    kit.s(l, s_alu, each);
                }
                if chunks * each < S_DISPATCHES {
                    kit.s(l, s_alu, S_DISPATCHES - chunks * each);
                }
            });
        }
        record(l_gcb, &|l| {
            let (gs, cs) = (draws / CHUNKS, C_DISPATCHES / CHUNKS);
            for k in 0..CHUNKS {
                kit.g(l, 0, n, k * gs, (k + 1) * gs, G_GROUPS);
                kit.c(l, c_alu, k * cs, (k + 1) * cs);
                // SAFETY: recording into an open list.
                unsafe {
                    l.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                }
            }
        });

        // The arrangements: alone first (their indices are what the sums
        // name), then one queue, then two.
        let arr = |name: String, parts: Vec<(usize, usize)>, labels: Vec<&'static str>, alone: Vec<usize>| Arr {
            name,
            parts,
            labels,
            alone,
        };
        let (a_g, a_g2, a_c, a_c3, a_s) = (0usize, 1, 2, 3, 4);
        let mut arrs = vec![
            arr("1 alone G".into(), vec![(qa, l_g)], vec!["G"], vec![]),
            arr("1 alone G'".into(), vec![(qa, l_g2)], vec!["G'"], vec![]),
            arr("1 alone C".into(), vec![(qa, l_cd)], vec!["C"], vec![]),
            arr("1 alone C3".into(), vec![(qa, l_c3d)], vec!["C3"], vec![]),
            arr("1 alone S".into(), vec![(qa, l_sd)], vec!["S"], vec![]),
            arr("2 one list: G then C".into(), vec![(qa, l_gc)], vec!["G+C"], vec![a_g, a_c]),
            arr("2 one list: G/C in 16 chunks".into(), vec![(qa, l_gci)], vec!["G/C"], vec![a_g, a_c]),
            arr("2 one list: G/C in 16 chunks, a barrier after each C".into(), vec![(qa, l_gcb)], vec!["G/C|"], vec![a_g, a_c]),
            arr("2 one list: G then S".into(), vec![(qa, l_gs)], vec!["G+S"], vec![a_g, a_s]),
            arr("2 one list: G/S in 16 chunks".into(), vec![(qa, l_gsi)], vec!["G/S"], vec![a_g, a_s]),
            arr("2 one list: G/S in 4 chunks".into(), vec![(qa, l_gs4)], vec!["G/S4"], vec![a_g, a_s]),
            arr("2 one list: G/S in 80 chunks".into(), vec![(qa, l_gs80)], vec!["G/S80"], vec![a_g, a_s]),
            arr("2 one list: G/S in 400 chunks".into(), vec![(qa, l_gs400)], vec!["G/S400"], vec![a_g, a_s]),
            arr("2 one list: G with 80 single S between, 320 S after".into(), vec![(qa, l_gs80one)], vec!["G.S80"], vec![a_g, a_s]),
        ];
        let others = [("C", l_cd, l_cc, a_c), ("C3", l_c3d, l_c3c, a_c3), ("S", l_sd, l_sc, a_s)];
        for (prio, gq, cq) in [("normal", qa, qc), ("compute high", qa, qch), ("direct high", qah, qc)] {
            for &(label, _, cl, alone) in &others {
                arrs.push(arr(format!("3 G direct + {label} compute, {prio}"), vec![(gq, l_g), (cq, cl)], vec!["G", label], vec![a_g, alone]));
            }
        }
        for (prio, gq, bq) in [("normal", qa, qb), ("B high", qa, qbh), ("A high", qah, qb)] {
            for &(label, dl, _, alone) in &others {
                arrs.push(arr(format!("4 G direct A + {label} direct B, {prio}"), vec![(gq, l_g), (bq, dl)], vec!["G", label], vec![a_g, alone]));
            }
        }
        arrs.push(arr("5 G direct A + G' direct B".into(), vec![(qa, l_g), (qb, l_g2)], vec!["G", "G'"], vec![a_g, a_g2]));

        let mut walls: Vec<Vec<f64>> = vec![Vec::new(); arrs.len()];
        let mut parts: Vec<Vec<[Vec<f64>; 3]>> =
            arrs.iter().map(|a| vec![[Vec::new(), Vec::new(), Vec::new()]; a.parts.len()]).collect();
        for rep in 0..WARMUPS + RUNS {
            for (j, a) in arrs.iter().enumerate() {
                let (wall, p) = submit(&mut queues, &lists, &a.parts, qf);
                if rep >= WARMUPS {
                    walls[j].push(wall);
                    for (k, v) in p.iter().enumerate() {
                        for m in 0..3 {
                            parts[j][k][m].push(v[m]);
                        }
                    }
                }
            }
        }
        let wall_med: Vec<f64> = walls.iter_mut().map(|w| median(w)).collect();
        say!(
            "per stream: start..end ms from the first submission (end = its fence seen), card = its own list's \
             stamps; sum, max of the alone walls; overlap = (sum - wall) / (sum - max)"
        );
        for (j, a) in arrs.iter().enumerate() {
            let w = &walls[j];
            let (lo, hi) = (w.iter().copied().fold(f64::MAX, f64::min), w.iter().copied().fold(0.0, f64::max));
            let mut line = format!("{:<42} wall {:7.3} ({:7.3} .. {:7.3})", a.name, wall_med[j], lo, hi);
            for (k, label) in a.labels.iter().enumerate() {
                let [s, e, g] = &mut parts[j][k];
                line += &format!(
                    "  | {label:<3} {:6.3}..{:6.3} card {:6.3}",
                    median(s),
                    median(e),
                    median(g)
                );
            }
            if !a.alone.is_empty() {
                let sum: f64 = a.alone.iter().map(|&i| wall_med[i]).sum();
                let max = a.alone.iter().map(|&i| wall_med[i]).fold(0.0, f64::max);
                let overlap = (sum - wall_med[j]) / (sum - max);
                line += &format!("  | sum {sum:7.3} max {max:7.3} overlap {overlap:5.2}");
            }
            say!("{line}");
        }

        let removed = device.GetDeviceRemovedReason();
        let errs = errors(&info);
        say!(
            "device: {}; debug layer errors: {}",
            if removed.is_ok() { "fine".to_owned() } else { format!("removed {removed:?}") },
            if layer { errs.len().to_string() } else { "layer off".to_owned() }
        );
        for e in errs.iter().take(20) {
            say!("  {e}");
        }
        if let Some(path) = std::env::var_os("DARNER_QUEUE_BENCH_OUT") {
            let mut text = lines.join("\n");
            text.push('\n');
            std::fs::write(&path, text).unwrap();
        }
        assert!(removed.is_ok(), "device removed");
        assert!(errs.is_empty(), "debug layer errors");
    }
}
