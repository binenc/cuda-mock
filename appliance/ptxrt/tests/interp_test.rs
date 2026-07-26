//! Interpreter tests: real nvcc-generated PTX fixtures (vector add, shared
//! reductions, warp collectives, local memory, device-function calls) plus
//! hand-written PTX for targeted coverage.

use ptxrt::interp::{launch, pack_params, LaunchCfg};
use ptxrt::ptx::{parse_module, Module};
use std::ffi::c_void;

const VECTOR_ADD_PTX: &str = include_str!("fixtures/vector_add.ptx");
const RECON_PTX: &str = include_str!("fixtures/recon.ptx");
const RECON3_PTX: &str = include_str!("fixtures/recon3.ptx");
const RECON4_PTX: &str = include_str!("fixtures/recon4.ptx");
const FATBIN_COMPRESSED: &[u8] = include_bytes!("fixtures/fatbin_compressed.bin");

fn run(
    m: &Module,
    kname: &str,
    cfg: &LaunchCfg,
    args: &[*const c_void],
    sym_names: &[&str],
    sym_addrs: &[u64],
) -> Result<(), String> {
    let k = m.kernels.get(kname).unwrap_or_else(|| panic!("kernel {kname}"));
    let params = unsafe { pack_params(k, args.as_ptr()) }?;
    launch(m, k, cfg, &params, sym_names, sym_addrs)
}

fn cfg1(grid: u32, block: u32) -> LaunchCfg {
    LaunchCfg { grid: [grid, 1, 1], block: [block, 1, 1], dyn_shared: 0 }
}

#[test]
fn vector_add_real_nvcc_ptx() {
    let m = parse_module(VECTOR_ADD_PTX).expect("parse");
    let n: i32 = 1000;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 2.0 * i as f32).collect();
    let mut c: Vec<f32> = vec![0.0; n as usize];
    let (pa, pb, pc) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    let args: [*const c_void; 4] = [
        &pa as *const _ as *const c_void,
        &pb as *const _ as *const c_void,
        &pc as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    run(&m, "_Z9vectorAddPKfS0_Pfi", &cfg1(4, 256), &args, &[], &[]).expect("launch");
    for i in 0..n as usize {
        assert_eq!(c[i], 3.0 * i as f32, "c[{}]", i);
    }
}

#[test]
fn shared_memory_reduction_real_ptx() {
    let m = parse_module(RECON_PTX).expect("parse");
    let n: i32 = 32 * 256;
    let input: Vec<f32> = (0..n).map(|i| 1.0 + (i % 3) as f32).collect();
    let want: f32 = input.iter().sum();
    let mut out: f32 = 0.0;
    let (pin, pout) = (input.as_ptr(), &mut out as *mut f32);
    let args: [*const c_void; 3] = [
        &pin as *const _ as *const c_void,
        &pout as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    run(&m, "_Z10reduce_sumPKfPfi", &cfg1(32, 256), &args, &[], &[]).expect("launch");
    assert!((out - want).abs() < 1.0, "got {}, want {}", out, want);
}

#[test]
fn dynamic_shared_reduction_real_ptx() {
    let m = parse_module(RECON_PTX).expect("parse");
    let n: i32 = 16 * 128;
    let input: Vec<i32> = (0..n).map(|i| i % 5).collect();
    let want: i32 = input.iter().sum();
    let mut out: i32 = 0;
    let (pin, pout) = (input.as_ptr(), &mut out as *mut i32);
    let args: [*const c_void; 3] = [
        &pin as *const _ as *const c_void,
        &pout as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    let cfg = LaunchCfg { grid: [16, 1, 1], block: [128, 1, 1], dyn_shared: 128 * 4 };
    run(&m, "_Z10dyn_reducePKiPii", &cfg, &args, &[], &[]).expect("launch");
    assert_eq!(out, want);
}

#[test]
fn constant_symbol_real_ptx() {
    let m = parse_module(RECON_PTX).expect("parse");
    let coef: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let mut out = [0.0f32; 4];
    let pout = out.as_mut_ptr();
    let args: [*const c_void; 1] = [&pout as *const _ as *const c_void];
    run(
        &m,
        "_Z10apply_coefPf",
        &cfg1(1, 4),
        &args,
        &["coef"],
        &[coef.as_ptr() as u64],
    )
    .expect("launch");
    for i in 0..4 {
        assert_eq!(out[i], coef[i] * 2.0, "out[{}]", i);
    }
}

#[test]
fn constant_symbol_missing_is_refused() {
    let m = parse_module(RECON_PTX).expect("parse");
    let mut out = [0.0f32; 4];
    let pout = out.as_mut_ptr();
    let args: [*const c_void; 1] = [&pout as *const _ as *const c_void];
    let err = run(&m, "_Z10apply_coefPf", &cfg1(1, 4), &args, &[], &[]).unwrap_err();
    assert!(err.contains("coef"), "err: {}", err);
}

#[test]
fn warp_shuffle_reduction_real_ptx() {
    let m = parse_module(RECON3_PTX).expect("parse");
    let n: i32 = 8 * 256;
    let input: Vec<f32> = (0..n).map(|i| 1.0 + (i % 4) as f32).collect();
    let want: f32 = input.iter().sum();
    let mut out: f32 = 0.0;
    let (pin, pout) = (input.as_ptr(), &mut out as *mut f32);
    let args: [*const c_void; 3] = [
        &pin as *const _ as *const c_void,
        &pout as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    run(&m, "_Z11warp_reducePKfPfi", &cfg1(8, 256), &args, &[], &[]).expect("launch");
    assert!((out - want).abs() < 1.0, "got {}, want {}", out, want);
}

#[test]
fn votes_and_shuffles_real_ptx() {
    let m = parse_module(RECON3_PTX).expect("parse");
    let mut out = [0u32; 64];
    let pout = out.as_mut_ptr();
    let args: [*const c_void; 1] = [&pout as *const _ as *const c_void];
    run(&m, "_Z5votesPj", &cfg1(1, 32), &args, &[], &[]).expect("launch");
    assert_eq!(out[0], 0xAAAA_AAAA);
    assert_eq!(out[1], 1);
    assert_eq!(out[2], 1);
    assert_eq!(out[3], 0xFFFF_FFFF);
    for lane in 0..32u32 {
        let up = if lane == 0 { 0 } else { lane - 1 };
        let xr = lane ^ 1;
        let bc = 4 * 3;
        assert_eq!(out[32 + lane as usize], up * 10000 + xr * 100 + bc, "lane {}", lane);
    }
}

#[test]
fn local_memory_real_ptx() {
    let m = parse_module(RECON3_PTX).expect("parse");
    let n: i32 = 500;
    let sel: Vec<i32> = (0..n).map(|i| (i * 7) % 16).collect();
    let mut out = vec![0i32; n as usize];
    let (pout, psel) = (out.as_mut_ptr(), sel.as_ptr());
    let args: [*const c_void; 3] = [
        &pout as *const _ as *const c_void,
        &psel as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    run(&m, "_Z11local_arrayPiPKii", &cfg1(4, 128), &args, &[], &[]).expect("launch");
    for i in 0..n as usize {
        let s = (sel[i] & 15) as i32;
        assert_eq!(out[i], i as i32 + s * s, "out[{}]", i);
    }
}

// Device-function calls: real nvcc PTX with __noinline__ callees, including
// one with internal control flow (collatz loop).
#[test]
fn device_function_calls_real_ptx() {
    let m = parse_module(RECON4_PTX).expect("parse");
    assert!(m.funcs.contains_key("_Z9scale_addfff"), "func parsed");
    assert!(m.funcs.contains_key("_Z11collatz_leni"), "func parsed");

    fn collatz_len(mut n: i32) -> i32 {
        let mut steps = 0;
        while n != 1 && steps < 1000 {
            n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
            steps += 1;
        }
        steps
    }

    let n: i32 = 700;
    let input: Vec<f32> = (0..n).map(|i| (i % 9) as f32).collect();
    let mut out = vec![0.0f32; n as usize];
    let mut steps = vec![0i32; n as usize];
    let (pout, pin, pst) = (out.as_mut_ptr(), input.as_ptr(), steps.as_mut_ptr());
    let args: [*const c_void; 4] = [
        &pout as *const _ as *const c_void,
        &pin as *const _ as *const c_void,
        &pst as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    run(&m, "_Z6callerPfPKfPii", &cfg1(3, 256), &args, &[], &[]).expect("launch");
    for i in 0..n as usize {
        assert_eq!(out[i], input[i] * 2.0 + 1.0, "scale_add out[{}]", i);
        assert_eq!(steps[i], collatz_len(i as i32 + 1), "collatz steps[{}]", i);
    }
}

// match.sync and redux.sync via hand-written PTX (nvcc only emits these for
// sm_70+/sm_80+ targets).
#[test]
fn match_and_redux_sync() {
    let ptx = r#"
.version 8.4
.target sm_80
.address_size 64
.visible .entry mr(
    .param .u64 mr_param_0
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [mr_param_0];
    cvta.to.global.u64 %rd1, %rd1;
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 3;
    mov.u32 %r3, -1;
    match.any.sync.b32 %r4, %r2, %r3;
    redux.sync.add.s32 %r5, %r2, %r3;
    redux.sync.max.s32 %r6, %r1, %r3;
    mul.wide.u32 %rd2, %r1, 12;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r4;
    st.global.u32 [%rd3+4], %r5;
    st.global.u32 [%rd3+8], %r6;
    ret;
}
"#;
    let m = parse_module(ptx).expect("parse");
    let mut out = [0u32; 32 * 3];
    let pout = out.as_mut_ptr();
    let args: [*const c_void; 1] = [&pout as *const _ as *const c_void];
    run(&m, "mr", &cfg1(1, 32), &args, &[], &[]).expect("launch");
    for lane in 0..32usize {
        let group = (lane & 3) as u32;
        let expect_match: u32 = (0..32).filter(|l| l & 3 == group as usize).map(|l| 1u32 << l).sum();
        assert_eq!(out[lane * 3], expect_match, "match lane {}", lane);
        assert_eq!(out[lane * 3 + 1], (0..32u32).map(|l| l & 3).sum::<u32>(), "redux add");
        assert_eq!(out[lane * 3 + 2], 31, "redux max");
    }
}

#[test]
fn lz4_compressed_fatbin_end_to_end() {
    let text = unsafe { ptxrt::fatbin::extract_ptx(FATBIN_COMPRESSED.as_ptr()) }
        .expect("decompress + extract");
    let m = parse_module(&text).expect("parse decompressed PTX");
    let n: i32 = 4 * 128;
    let input: Vec<f32> = (0..n).map(|_| 2.0f32).collect();
    let mut out: f32 = 0.0;
    let (pin, pout) = (input.as_ptr(), &mut out as *mut f32);
    let args: [*const c_void; 3] = [
        &pin as *const _ as *const c_void,
        &pout as *const _ as *const c_void,
        &n as *const _ as *const c_void,
    ];
    run(&m, "_Z11warp_reducePKfPfi", &cfg1(4, 128), &args, &[], &[]).expect("launch");
    assert_eq!(out, 2.0 * n as f32);
}

#[test]
fn fatbin_wrapper_and_container_roundtrip() {
    let ptx_src = "
.version 8.4
.target sm_52
.address_size 64
.visible .entry noop() { ret; }
";
    let ptx = ptx_src.as_bytes();
    let mut payload = ptx.to_vec();
    while payload.len() % 8 != 0 {
        payload.push(0);
    }
    let entry_header = 0x58usize;
    let mut entry = vec![0u8; entry_header];
    entry[0..2].copy_from_slice(&1u16.to_le_bytes());
    entry[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
    entry[4..8].copy_from_slice(&(entry_header as u32).to_le_bytes());
    entry[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    entry[0x28..0x2c].copy_from_slice(&0x11u32.to_le_bytes());
    entry.extend_from_slice(&payload);

    let mut fatbin = vec![0u8; 16];
    fatbin[0..4].copy_from_slice(&0xBA55_ED50u32.to_le_bytes());
    fatbin[4..6].copy_from_slice(&1u16.to_le_bytes());
    fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
    fatbin[8..16].copy_from_slice(&(entry.len() as u64).to_le_bytes());
    fatbin.extend_from_slice(&entry);

    let text = unsafe { ptxrt::fatbin::extract_ptx(fatbin.as_ptr()) }.expect("extract");
    let m = parse_module(&text).expect("parse extracted");
    assert!(m.kernels.contains_key("noop"));
}

#[test]
fn module_globals_reported() {
    let m = parse_module(RECON_PTX).expect("parse");
    assert!(m.globals.iter().any(|(n, sz)| n == "coef" && *sz == 16));
}
