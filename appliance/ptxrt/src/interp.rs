//! PTX interpreter: executes a parsed Kernel over a launch grid.
//!
//! Registers are u64 bit-buckets; every operation reads/writes them according
//! to its stated PTX type. Device pointers are host pointers (the mock runtime
//! backs cudaMalloc with host memory), so ld.global/st.global are direct.
//!
//! Each thread carries a stack of call frames (registers, params, locals per
//! frame), so device functions — including recursion and functions containing
//! barriers — execute. Within a block, threads run cooperatively on one OS
//! thread: each runs until it parks at bar.sync / a warp collective, or
//! returns; the block advances once every live thread has arrived (Volta
//! semantics — a returned thread counts as arrived). Blocks are independent
//! and run in parallel across CPU cores. Shared memory is a per-block byte
//! buffer; because a block's threads are serialized, shared access needs no
//! locking.

use crate::ptx::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

pub struct LaunchCfg {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dyn_shared: u32,
}

const FUEL_PER_THREAD: u64 = 500_000_000;
const MAX_FRAMES: usize = 256;

/// Launch-blocking validation: the entry and everything it can call must be
/// interpretable.
pub fn check_supported(m: &Module, k: &Kernel) -> Result<(), String> {
    fn walk<'a>(m: &'a Module, k: &'a Kernel, seen: &mut Vec<*const Kernel>) -> Result<(), String> {
        if seen.contains(&(k as *const Kernel)) {
            return Ok(());
        }
        seen.push(k);
        if let Some(u) = &k.unsupported {
            return Err(format!(
                "kernel/function '{}' {}; not yet supported by the PTX interpreter",
                k.name, u
            ));
        }
        for callee in &k.callees {
            match m.funcs.get(callee).or_else(|| m.kernels.get(callee)) {
                Some(c) => walk(m, c, seen)?,
                None => {
                    return Err(format!(
                        "'{}' calls '{}', which is not defined in this module",
                        k.name, callee
                    ))
                }
            }
        }
        Ok(())
    }
    walk(m, k, &mut Vec::new())
}

/// Resolve a function's symbol references: shared vars become offsets into the
/// block shared window; module-scope vars are looked up by name in the
/// launch-time symbol table (host shadow addresses). Local depots are
/// per-frame (placeholder 0 here).
pub fn resolve_symbols(k: &Kernel, names: &[&str], addrs: &[u64]) -> Result<Vec<u64>, String> {
    k.symbols
        .iter()
        .map(|s| match s {
            SymKind::SharedOff(o) => Ok(*o),
            SymKind::SharedDyn => Ok(k.shared_static_size),
            SymKind::Local(_) => Ok(0),
            SymKind::Global(name) => names
                .iter()
                .position(|n| n == name)
                .map(|i| addrs[i])
                .ok_or_else(|| {
                    format!(
                        "'{}' references symbol '{}' with no registered address \
                         (was cudaMemcpyToSymbol / cuModuleGetGlobal done?)",
                        k.name, name
                    )
                }),
        })
        .collect()
}

/// # Safety
/// `args` must contain one valid pointer per kernel parameter.
pub unsafe fn pack_params(
    k: &Kernel,
    args: *const *const std::ffi::c_void,
) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; k.param_bytes.max(1)];
    for (i, p) in k.params.iter().enumerate() {
        let src = *args.add(i);
        if src.is_null() {
            return Err(format!("kernel '{}': argument {} is null", k.name, i));
        }
        std::ptr::copy_nonoverlapping(src as *const u8, buf.as_mut_ptr().add(p.offset), p.size);
    }
    Ok(buf)
}

pub fn launch(
    m: &Module,
    k: &Kernel,
    cfg: &LaunchCfg,
    param: &[u8],
    sym_names: &[&str],
    sym_addrs: &[u64],
) -> Result<(), String> {
    check_supported(m, k)?;
    // Fail fast on unresolvable symbols anywhere in the call graph.
    resolve_symbols(k, sym_names, sym_addrs)?;
    let nblocks = cfg.grid[0] as u64 * cfg.grid[1] as u64 * cfg.grid[2] as u64;
    let nthr = cfg.block[0] as u64 * cfg.block[1] as u64 * cfg.block[2] as u64;
    if nblocks == 0 || nthr == 0 {
        return Ok(());
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(4)
        .min(nblocks);
    let error: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for w in 0..workers {
            let error = &error;
            scope.spawn(move || {
                let mut blk = w;
                while blk < nblocks {
                    if error.lock().unwrap().is_some() {
                        return;
                    }
                    let ctaid = [
                        (blk % cfg.grid[0] as u64) as u32,
                        (blk / cfg.grid[0] as u64 % cfg.grid[1] as u64) as u32,
                        (blk / (cfg.grid[0] as u64 * cfg.grid[1] as u64)) as u32,
                    ];
                    if let Err(e) = run_block(m, k, cfg, param, sym_names, sym_addrs, ctaid) {
                        *error.lock().unwrap() = Some(e);
                        return;
                    }
                    blk += workers;
                }
            });
        }
    });

    match error.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

struct Frame<'a> {
    k: &'a Kernel,
    pc: usize,
    regs: Vec<u64>,
    preds: Vec<bool>,
    param: Vec<u8>,
    local: Vec<u8>,
    symbols: Vec<u64>,
    /// (destination address in caller scratch, offset in this frame's param
    /// space, length) — the return value copy performed on `ret`.
    ret_copy: Option<(u64, usize, usize)>,
}

impl<'a> Frame<'a> {
    fn new(
        k: &'a Kernel,
        param: Vec<u8>,
        sym_names: &[&str],
        sym_addrs: &[u64],
        ret_copy: Option<(u64, usize, usize)>,
    ) -> Result<Frame<'a>, String> {
        Ok(Frame {
            k,
            pc: 0,
            regs: vec![0u64; k.nregs],
            preds: vec![false; k.npregs],
            param,
            local: vec![0u8; k.local_size as usize],
            symbols: resolve_symbols(k, sym_names, sym_addrs)?,
            ret_copy,
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Park {
    Ready,
    Barrier,
    /// Parked AT a warp-collective instruction (top frame's pc points at it).
    Warp,
}

struct ThreadState<'a> {
    frames: Vec<Frame<'a>>,
    done: bool,
    park: Park,
    fuel: u64,
    tid: [u32; 3],
    linear: u64,
}

impl<'a> ThreadState<'a> {
    fn top(&self) -> &Frame<'a> {
        self.frames.last().unwrap()
    }
    fn top_mut(&mut self) -> &mut Frame<'a> {
        self.frames.last_mut().unwrap()
    }
}

/// Evaluate a simple (register/immediate/predicate) operand against a parked
/// thread's top frame — used by the warp-collective resolver.
fn tv(ts: &ThreadState, op: &Operand) -> Result<u64, String> {
    let f = ts.top();
    match op {
        Operand::Reg(i) => Ok(f.regs[*i as usize]),
        Operand::Imm(v) => Ok(*v),
        Operand::Pred(i) => Ok(f.preds[*i as usize] as u64),
        Operand::NotPred(i) => Ok(!f.preds[*i as usize] as u64),
        _ => Err("unsupported operand in warp collective".into()),
    }
}

fn write_dst(ts: &mut ThreadState, op: &Operand, bits: u64) -> Result<(), String> {
    let f = ts.top_mut();
    match op {
        Operand::Reg(i) => {
            f.regs[*i as usize] = bits;
            Ok(())
        }
        Operand::Pred(i) => {
            f.preds[*i as usize] = bits != 0;
            Ok(())
        }
        _ => Err("warp collective destination is not a register".into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_block<'a>(
    m: &'a Module,
    k: &'a Kernel,
    cfg: &LaunchCfg,
    param: &[u8],
    sym_names: &[&str],
    sym_addrs: &[u64],
    ctaid: [u32; 3],
) -> Result<(), String> {
    let nthr = (cfg.block[0] as u64 * cfg.block[1] as u64 * cfg.block[2] as u64) as usize;
    let shared_len = (k.shared_static_size + cfg.dyn_shared as u64) as usize;
    let mut shared = vec![0u8; shared_len];

    let mut ts: Vec<ThreadState<'a>> = (0..nthr)
        .map(|t| {
            Ok(ThreadState {
                frames: vec![Frame::new(k, param.to_vec(), sym_names, sym_addrs, None)?],
                done: false,
                park: Park::Ready,
                fuel: FUEL_PER_THREAD,
                tid: [
                    (t as u64 % cfg.block[0] as u64) as u32,
                    (t as u64 / cfg.block[0] as u64 % cfg.block[1] as u64) as u32,
                    (t as u64 / (cfg.block[0] as u64 * cfg.block[1] as u64)) as u32,
                ],
                linear: t as u64,
            })
        })
        .collect::<Result<_, String>>()?;

    loop {
        let mut progressed = false;
        for t in 0..nthr {
            if ts[t].done || ts[t].park != Park::Ready {
                continue;
            }
            let w = t / 32;
            let warp_live = warp_live_mask(&ts, w, nthr);
            let mut ex = Exec {
                m,
                sym_names,
                sym_addrs,
                ctaid,
                block: cfg.block,
                grid: cfg.grid,
                shared: &mut shared,
                warp_live,
                ts: &mut ts[t],
            };
            ex.run_slice()?;
            progressed = true;
        }

        progressed |= resolve_warp_ops(&mut ts, nthr)?;

        let still_live = ts.iter().filter(|t| !t.done).count();
        if still_live == 0 {
            break;
        }
        let at_barrier = ts.iter().filter(|t| !t.done && t.park == Park::Barrier).count();
        if at_barrier == still_live {
            for t in ts.iter_mut() {
                if t.park == Park::Barrier {
                    t.park = Park::Ready;
                }
            }
            progressed = true;
        }

        if !progressed {
            let at_warp = ts.iter().filter(|t| !t.done && t.park == Park::Warp).count();
            return Err(format!(
                "kernel '{}': deadlock — {} live threads ({} at bar.sync, {} at warp \
                 collectives) cannot all rendezvous (divergent sync?)",
                k.name, still_live, at_barrier, at_warp
            ));
        }
    }
    Ok(())
}

fn warp_live_mask(ts: &[ThreadState], warp: usize, nthr: usize) -> u32 {
    let mut mask = 0u32;
    let base = warp * 32;
    for lane in 0..32usize {
        let t = base + lane;
        if t < nthr && !ts[t].done {
            mask |= 1 << lane;
        }
    }
    mask
}

/// Resolve any warp-collective groups whose participants have all arrived.
/// Threads park AT the collective; a group is (warp, function, pc). Volta
/// semantics: exited lanes named in the mask are excused.
fn resolve_warp_ops(ts: &mut [ThreadState], nthr: usize) -> Result<bool, String> {
    let nwarps = (nthr + 31) / 32;
    let mut resolved_any = false;

    for w in 0..nwarps {
        let base = w * 32;
        let lanes = (nthr - base).min(32);
        let valid: u32 = if lanes == 32 { u32::MAX } else { (1u32 << lanes) - 1 };

        // Distinct (function, pc) groups at which threads of this warp parked.
        let mut groups: Vec<(*const Kernel, usize)> = Vec::new();
        for lane in 0..lanes {
            let t = &ts[base + lane];
            if !t.done && t.park == Park::Warp {
                let key = (t.top().k as *const Kernel, t.top().pc);
                if !groups.contains(&key) {
                    groups.push(key);
                }
            }
        }

        for (kptr, pc) in groups {
            let kref: &Kernel = unsafe { &*kptr };
            let inst = &kref.insts[pc];
            let mask_op_idx = match inst.op {
                OpKind::Shfl(_) => 4,
                OpKind::Vote(_) => 2,
                OpKind::MatchOp(_) => 2,
                OpKind::Redux(_) => 2,
                _ => continue,
            };

            let parked_here = |t: &ThreadState| {
                !t.done
                    && t.park == Park::Warp
                    && t.top().k as *const Kernel == kptr
                    && t.top().pc == pc
            };

            let mut members: u32 = 0;
            for lane in 0..lanes {
                if parked_here(&ts[base + lane]) {
                    members |= 1 << lane;
                }
            }
            let first = base + members.trailing_zeros() as usize;
            let mask = tv(&ts[first], &inst.ops[mask_op_idx])? as u32;
            let needed = mask & valid;

            let mut ready = true;
            for lane in 0..lanes {
                if needed >> lane & 1 == 1 {
                    let t = &ts[base + lane];
                    if !t.done && !parked_here(t) {
                        ready = false;
                        break;
                    }
                }
            }
            if !ready {
                continue;
            }
            let deposited = members;

            struct Out {
                t: usize,
                value: Option<u64>,
                pval: Option<bool>,
            }
            let mut outs: Vec<Out> = Vec::new();

            match inst.op {
                OpKind::Shfl(mode) => {
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 0 {
                            continue;
                        }
                        let t = base + lane;
                        let bval = (tv(&ts[t], &inst.ops[2])? & 31) as i32;
                        let cfull = tv(&ts[t], &inst.ops[3])? as u32;
                        let cval = (cfull & 31) as i32;
                        let segmask = ((cfull >> 8) & 31) as i32;
                        let l = lane as i32;
                        let max_lane = (l & segmask) | (cval & !segmask);
                        let min_lane = l & segmask;
                        let (j, pval) = match mode {
                            ShflMode::Up => {
                                let j = l - bval;
                                (j, j >= min_lane)
                            }
                            ShflMode::Down => {
                                let j = l + bval;
                                (j, j <= max_lane)
                            }
                            ShflMode::Bfly => {
                                let j = l ^ bval;
                                (j, j <= max_lane)
                            }
                            ShflMode::Idx => {
                                let j = min_lane | (bval & !segmask);
                                (j, j <= max_lane)
                            }
                        };
                        let src_lane = if pval { j } else { l };
                        let value = if (0..32).contains(&src_lane)
                            && deposited >> src_lane & 1 == 1
                        {
                            tv(&ts[base + src_lane as usize], &inst.ops[1])?
                        } else {
                            tv(&ts[t], &inst.ops[1])?
                        };
                        outs.push(Out { t, value: Some(value), pval: Some(pval) });
                    }
                }
                OpKind::Vote(kind) => {
                    let mut truth: u32 = 0;
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 1 && tv(&ts[base + lane], &inst.ops[1])? != 0 {
                            truth |= 1 << lane;
                        }
                    }
                    let present = deposited & needed;
                    let truth_in = truth & needed;
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 0 {
                            continue;
                        }
                        let value = match kind {
                            VoteKind::Ballot => truth_in as u64,
                            VoteKind::Any => (truth_in != 0) as u64,
                            VoteKind::All => (present != 0 && truth_in == present) as u64,
                            VoteKind::Uni => (truth_in == present || truth_in == 0) as u64,
                        };
                        outs.push(Out { t: base + lane, value: Some(value), pval: None });
                    }
                }
                OpKind::MatchOp(all) => {
                    let mut values = [0u64; 32];
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 1 {
                            values[lane] = tv(&ts[base + lane], &inst.ops[1])?;
                        }
                    }
                    let present = deposited & needed;
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 0 {
                            continue;
                        }
                        if all {
                            let mut equal = true;
                            for l2 in 0..lanes {
                                if present >> l2 & 1 == 1 && values[l2] != values[lane] {
                                    equal = false;
                                    break;
                                }
                            }
                            outs.push(Out {
                                t: base + lane,
                                value: Some(if equal { present as u64 } else { 0 }),
                                pval: Some(equal),
                            });
                        } else {
                            let mut same = 0u32;
                            for l2 in 0..lanes {
                                if present >> l2 & 1 == 1 && values[l2] == values[lane] {
                                    same |= 1 << l2;
                                }
                            }
                            outs.push(Out { t: base + lane, value: Some(same as u64), pval: None });
                        }
                    }
                }
                OpKind::Redux(aop) => {
                    let ty = inst.ty;
                    let mut acc: Option<u64> = None;
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 1 && needed >> lane & 1 == 1 {
                            let v = tv(&ts[base + lane], &inst.ops[1])?;
                            acc = Some(match acc {
                                None => v,
                                Some(a) => apply_rmw(aop, ty, a, v, 0),
                            });
                        }
                    }
                    let result = acc.unwrap_or(0);
                    for lane in 0..lanes {
                        if deposited >> lane & 1 == 1 {
                            outs.push(Out { t: base + lane, value: Some(result), pval: None });
                        }
                    }
                }
                _ => unreachable!(),
            }

            for o in outs {
                let dst = inst.ops[0].clone();
                let (vd, pd) = match &dst {
                    Operand::Vec(parts) if parts.len() == 2 => {
                        (parts[0].clone(), Some(parts[1].clone()))
                    }
                    other => (other.clone(), None),
                };
                if let Some(v) = o.value {
                    write_dst(&mut ts[o.t], &vd, v)?;
                }
                if let (Some(p), Some(pop)) = (o.pval, pd) {
                    write_dst(&mut ts[o.t], &pop, p as u64)?;
                }
                let st = &mut ts[o.t];
                st.top_mut().pc = pc + 1;
                st.park = Park::Ready;
            }
            resolved_any = true;
        }
    }
    Ok(resolved_any)
}

struct Exec<'a, 'b> {
    m: &'a Module,
    sym_names: &'b [&'b str],
    sym_addrs: &'b [u64],
    ctaid: [u32; 3],
    block: [u32; 3],
    grid: [u32; 3],
    shared: &'b mut [u8],
    warp_live: u32,
    ts: &'b mut ThreadState<'a>,
}

#[inline]
fn f32b(bits: u64) -> f32 {
    f32::from_bits(bits as u32)
}
#[inline]
fn f64b(bits: u64) -> f64 {
    f64::from_bits(bits)
}
#[inline]
fn bf32(v: f32) -> u64 {
    v.to_bits() as u64
}
#[inline]
fn bf64(v: f64) -> u64 {
    v.to_bits()
}

impl<'a, 'b> Exec<'a, 'b> {
    fn sreg(&self, s: Sreg) -> u64 {
        match s {
            Sreg::Tid(a) => self.ts.tid[a] as u64,
            Sreg::Ntid(a) => self.block[a] as u64,
            Sreg::Ctaid(a) => self.ctaid[a] as u64,
            Sreg::Nctaid(a) => self.grid[a] as u64,
            Sreg::LaneId => self.ts.linear % 32,
            Sreg::WarpId => self.ts.linear / 32,
        }
    }

    fn symbol_value(&self, i: u32) -> u64 {
        let f = self.ts.top();
        match &f.k.symbols[i as usize] {
            SymKind::Local(off) => f.local.as_ptr() as u64 + off,
            _ => f.symbols[i as usize],
        }
    }

    fn val(&self, op: &Operand) -> Result<u64, String> {
        let f = self.ts.top();
        Ok(match op {
            Operand::Reg(i) => f.regs[*i as usize],
            Operand::Imm(v) => *v,
            Operand::Special(s) => self.sreg(*s),
            Operand::Pred(i) => f.preds[*i as usize] as u64,
            Operand::NotPred(i) => !f.preds[*i as usize] as u64,
            Operand::Symbol(i) => self.symbol_value(*i),
            Operand::ParamAddr(i) => {
                let p = &f.k.params[*i as usize];
                f.param.as_ptr() as u64 + p.offset as u64
            }
            _ => return Err("unexpected operand kind for value read".into()),
        })
    }

    fn set_reg(&mut self, op: &Operand, bits: u64) -> Result<(), String> {
        let f = self.ts.top_mut();
        match op {
            Operand::Reg(i) => {
                f.regs[*i as usize] = bits;
                Ok(())
            }
            Operand::Pred(i) => {
                f.preds[*i as usize] = bits != 0;
                Ok(())
            }
            _ => Err("destination is not a register".into()),
        }
    }

    fn norm(ty: Ty, bits: u64) -> u64 {
        match ty.size() {
            1 => bits & 0xff,
            2 => bits & 0xffff,
            4 => bits & 0xffff_ffff,
            _ => bits,
        }
    }

    fn addr_raw(&self, op: &Operand) -> Result<u64, String> {
        let f = self.ts.top();
        match op {
            Operand::Mem(MemBase::Reg(r), off) => {
                Ok((f.regs[*r as usize] as i64).wrapping_add(*off) as u64)
            }
            Operand::Mem(MemBase::Symbol(i), off) => {
                Ok((self.symbol_value(*i) as i64).wrapping_add(*off) as u64)
            }
            Operand::Mem(MemBase::Param(pi), off) => {
                let p = &f.k.params[*pi as usize];
                Ok(f.param.as_ptr() as u64 + p.offset as u64 + *off as u64)
            }
            _ => Err("operand is not an address".into()),
        }
    }

    fn host_addr(&self, space: Space, op: &Operand) -> Result<u64, String> {
        let raw = self.addr_raw(op)?;
        match space {
            Space::Shared => {
                let off = raw as usize;
                if off > self.shared.len() {
                    return Err(format!(
                        "shared address {} out of range (block shared = {} bytes)",
                        off,
                        self.shared.len()
                    ));
                }
                Ok(self.shared.as_ptr() as u64 + raw)
            }
            _ => Ok(raw),
        }
    }

    unsafe fn load(&self, ty: Ty, addr: u64) -> u64 {
        let p = addr as *const u8;
        match ty {
            Ty::B8 | Ty::U8 => (p as *const u8).read_unaligned() as u64,
            Ty::S8 => (p as *const i8).read_unaligned() as i64 as u64,
            Ty::B16 | Ty::U16 | Ty::F16 => (p as *const u16).read_unaligned() as u64,
            Ty::S16 => (p as *const i16).read_unaligned() as i64 as u64,
            Ty::B32 | Ty::U32 | Ty::F32 => (p as *const u32).read_unaligned() as u64,
            Ty::S32 => (p as *const i32).read_unaligned() as i64 as u64,
            _ => (p as *const u64).read_unaligned(),
        }
    }

    unsafe fn store(&self, ty: Ty, addr: u64, bits: u64) {
        let p = addr as *mut u8;
        match ty.size() {
            1 => (p as *mut u8).write_unaligned(bits as u8),
            2 => (p as *mut u16).write_unaligned(bits as u16),
            4 => (p as *mut u32).write_unaligned(bits as u32),
            _ => (p as *mut u64).write_unaligned(bits),
        }
    }

    fn ld_param(&self, ty: Ty, op: &Operand) -> Result<u64, String> {
        let f = self.ts.top();
        match op {
            Operand::Mem(MemBase::Param(pi), off) => {
                let p = &f.k.params[*pi as usize];
                let start = p.offset + *off as usize;
                let sz = ty.size();
                if start + sz > f.param.len() {
                    return Err(format!("ld.param out of range for '{}'", p.name));
                }
                let mut raw = [0u8; 8];
                raw[..sz].copy_from_slice(&f.param[start..start + sz]);
                let bits = u64::from_le_bytes(raw);
                Ok(match ty {
                    Ty::S8 => bits as u8 as i8 as i64 as u64,
                    Ty::S16 => bits as u16 as i16 as i64 as u64,
                    Ty::S32 => bits as u32 as i32 as i64 as u64,
                    _ => bits,
                })
            }
            _ => {
                // Call-scratch / pointer-relative param access.
                let a = self.addr_raw(op)?;
                Ok(unsafe { self.load(ty, a) })
            }
        }
    }

    fn binary_int_float(&self, ty: Ty, a: u64, c: u64, op: OpKind) -> Result<u64, String> {
        Ok(match ty {
            Ty::F32 => {
                let (x, y) = (f32b(a), f32b(c));
                bf32(match op {
                    OpKind::Add => x + y,
                    OpKind::Sub => x - y,
                    OpKind::Mul => x * y,
                    OpKind::Div => x / y,
                    OpKind::Min => x.min(y),
                    OpKind::Max => x.max(y),
                    OpKind::Rem => x % y,
                    _ => return Err("bad float op".into()),
                })
            }
            Ty::F64 => {
                let (x, y) = (f64b(a), f64b(c));
                bf64(match op {
                    OpKind::Add => x + y,
                    OpKind::Sub => x - y,
                    OpKind::Mul => x * y,
                    OpKind::Div => x / y,
                    OpKind::Min => x.min(y),
                    OpKind::Max => x.max(y),
                    OpKind::Rem => x % y,
                    _ => return Err("bad float op".into()),
                })
            }
            _ => {
                let signed = ty.signed();
                let w64 = ty.size() == 8;
                let (xi, yi) = if signed {
                    if w64 {
                        (a as i64 as i128, c as i64 as i128)
                    } else {
                        (a as u32 as i32 as i128, c as u32 as i32 as i128)
                    }
                } else if w64 {
                    (a as i128, c as i128)
                } else {
                    (a as u32 as i128, c as u32 as i128)
                };
                let r: i128 = match op {
                    OpKind::Add => xi.wrapping_add(yi),
                    OpKind::Sub => xi.wrapping_sub(yi),
                    OpKind::Mul => xi.wrapping_mul(yi),
                    OpKind::Div => {
                        if yi == 0 {
                            0
                        } else {
                            xi.wrapping_div(yi)
                        }
                    }
                    OpKind::Rem => {
                        if yi == 0 {
                            0
                        } else {
                            xi.wrapping_rem(yi)
                        }
                    }
                    OpKind::Min => xi.min(yi),
                    OpKind::Max => xi.max(yi),
                    _ => return Err("bad int op".into()),
                };
                Self::norm(ty, r as u64)
            }
        })
    }

    fn compare(&self, ty: Ty, cmp: Cmp, unordered: bool, a: u64, c: u64) -> bool {
        if ty.float() {
            let (x, y) = if ty == Ty::F64 {
                (f64b(a), f64b(c))
            } else {
                (f32b(a) as f64, f32b(c) as f64)
            };
            let nan = x.is_nan() || y.is_nan();
            let base = match cmp {
                Cmp::Eq => x == y,
                Cmp::Ne => x != y,
                Cmp::Lt => x < y,
                Cmp::Le => x <= y,
                Cmp::Gt => x > y,
                Cmp::Ge => x >= y,
                Cmp::Num => return !nan,
                Cmp::Nan => return nan,
            };
            if nan {
                unordered || cmp == Cmp::Ne
            } else {
                base
            }
        } else {
            let signed = ty.signed();
            let w64 = ty.size() == 8;
            let (x, y): (i128, i128) = if signed {
                if w64 {
                    (a as i64 as i128, c as i64 as i128)
                } else {
                    (a as u32 as i32 as i128, c as u32 as i32 as i128)
                }
            } else if w64 {
                (a as i128, c as i128)
            } else {
                (a as u32 as i128, c as u32 as i128)
            };
            match cmp {
                Cmp::Eq => x == y,
                Cmp::Ne => x != y,
                Cmp::Lt => x < y,
                Cmp::Le => x <= y,
                Cmp::Gt => x > y,
                Cmp::Ge => x >= y,
                Cmp::Num => true,
                Cmp::Nan => false,
            }
        }
    }

    fn cvt(&self, dst: Ty, src: Ty, rnd: Rnd, bits: u64) -> u64 {
        enum V {
            I(i128),
            F(f64),
        }
        let v = if src.float() {
            V::F(if src == Ty::F64 {
                f64b(bits)
            } else {
                f32b(bits) as f64
            })
        } else if src.signed() {
            V::I(match src.size() {
                1 => bits as u8 as i8 as i128,
                2 => bits as u16 as i16 as i128,
                4 => bits as u32 as i32 as i128,
                _ => bits as i64 as i128,
            })
        } else {
            V::I(Self::norm(src, bits) as i128)
        };
        match (v, dst.float()) {
            (V::I(i), true) => {
                if dst == Ty::F64 {
                    bf64(i as f64)
                } else {
                    bf32(i as f32)
                }
            }
            (V::F(f), true) => {
                if dst == Ty::F64 {
                    bf64(f)
                } else {
                    bf32(f as f32)
                }
            }
            (V::F(f), false) => {
                let r = match rnd {
                    Rnd::Rz | Rnd::None => f.trunc(),
                    Rnd::Rn => f.round_ties_even(),
                    Rnd::Rm => f.floor(),
                    Rnd::Rp => f.ceil(),
                };
                let i = if dst.signed() {
                    r as i64 as u64
                } else {
                    r as u64
                };
                Self::norm(dst, i)
            }
            (V::I(i), false) => Self::norm(dst, i as u64),
        }
    }

    fn shared_rmw(&mut self, aop: AtomOp, ty: Ty, addr: u64, val: u64, val2: u64) -> u64 {
        let old = unsafe { self.load(ty, addr) };
        let new = apply_rmw(aop, ty, old, val, val2);
        unsafe { self.store(ty, addr, new) };
        old
    }

    fn exec_call(&mut self, ops: &[Operand]) -> Result<(), String> {
        if self.ts.frames.len() >= MAX_FRAMES {
            return Err(format!(
                "call stack overflow ({} frames) in '{}'",
                MAX_FRAMES,
                self.ts.top().k.name
            ));
        }
        // Operand roles: optional Vec(ret) BEFORE Callee, Callee, optional
        // Vec(args) AFTER Callee.
        let mut callee_name: Option<&str> = None;
        let mut ret_op: Option<&Operand> = None;
        let mut arg_ops: &[Operand] = &[];
        for (i, op) in ops.iter().enumerate() {
            match op {
                Operand::Callee(ci) => {
                    callee_name = Some(&self.ts.top().k.callees[*ci as usize]);
                    if i > 0 {
                        if let Operand::Vec(rv) = &ops[0] {
                            ret_op = rv.first();
                        }
                    }
                    if let Some(Operand::Vec(av)) = ops.get(i + 1) {
                        arg_ops = av;
                    }
                    break;
                }
                _ => continue,
            }
        }
        let fname = callee_name.ok_or("call without callee")?;
        let callee: &'a Kernel = self
            .m
            .funcs
            .get(fname)
            .or_else(|| self.m.kernels.get(fname))
            .ok_or_else(|| format!("call to undefined function '{}'", fname))?;

        // Marshal arguments: copy each caller scratch buffer into the callee's
        // param space at its declared offset.
        let mut pbuf = vec![0u8; callee.param_bytes.max(1)];
        let nargs = arg_ops.len();
        let nparams = callee.params.len() - callee.ret_param.map(|_| 1).unwrap_or(0);
        if nargs != nparams {
            return Err(format!(
                "call to '{}' passes {} args, function declares {}",
                fname, nargs, nparams
            ));
        }
        for (ai, aop) in arg_ops.iter().enumerate() {
            let src = self.val(aop)?; // scratch address in caller local space
            let p = &callee.params[ai];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src as *const u8,
                    pbuf.as_mut_ptr().add(p.offset),
                    p.size,
                );
            }
        }

        let ret_copy = match (ret_op, callee.ret_param) {
            (Some(r), Some(ri)) => {
                let dst = self.val(r)?; // caller scratch address
                let rp = &callee.params[ri];
                Some((dst, rp.offset, rp.size))
            }
            _ => None,
        };

        self.ts.top_mut().pc += 1; // resume after the call on return
        let frame = Frame::new(callee, pbuf, self.sym_names, self.sym_addrs, ret_copy)?;
        self.ts.frames.push(frame);
        Ok(())
    }

    fn run_slice(&mut self) -> Result<(), String> {
        loop {
            let k: &'a Kernel = self.ts.top().k;
            let pc = self.ts.top().pc;
            if pc >= k.insts.len() {
                if !self.pop_frame()? {
                    return Ok(());
                }
                continue;
            }
            self.ts.fuel -= 1;
            if self.ts.fuel == 0 {
                return Err(format!(
                    "kernel '{}': instruction budget exhausted (runaway loop?)",
                    k.name
                ));
            }
            let inst = &k.insts[pc];
            if let Some((p, neg)) = inst.pred {
                if self.ts.top().preds[p as usize] == neg {
                    self.ts.top_mut().pc += 1;
                    continue;
                }
            }
            let op = inst.op;
            let ty = inst.ty;
            let ops = inst.ops.clone();
            let (ty2, rnd, wide, hi) = (inst.ty2, inst.rnd, inst.wide, inst.hi);

            match op {
                OpKind::Mov => {
                    let v = self.val(&ops[1])?;
                    self.set_reg(&ops[0], v)?;
                }
                OpKind::Ld(space) => match space {
                    Space::Param => {
                        let v = self.ld_param(ty, &ops[1])?;
                        self.set_reg(&ops[0], v)?;
                    }
                    _ => {
                        let base = self.host_addr(space, &ops[1])?;
                        match &ops[0] {
                            Operand::Vec(elems) => {
                                for (idx, e) in elems.iter().enumerate() {
                                    let v =
                                        unsafe { self.load(ty, base + (idx * ty.size()) as u64) };
                                    self.set_reg(e, v)?;
                                }
                            }
                            d => {
                                let v = unsafe { self.load(ty, base) };
                                self.set_reg(d, v)?;
                            }
                        }
                    }
                },
                OpKind::St(space) => {
                    let base = self.host_addr(space, &ops[0])?;
                    match &ops[1] {
                        Operand::Vec(elems) => {
                            for (idx, e) in elems.iter().enumerate() {
                                let v = self.val(e)?;
                                unsafe { self.store(ty, base + (idx * ty.size()) as u64, v) };
                            }
                        }
                        src => {
                            let v = self.val(src)?;
                            unsafe { self.store(ty, base, v) };
                        }
                    }
                }
                OpKind::And | OpKind::Or | OpKind::Xor if ty == Ty::Pred => {
                    let a = self.val(&ops[1])? != 0;
                    let c = self.val(&ops[2])? != 0;
                    let r = match op {
                        OpKind::And => a && c,
                        OpKind::Or => a || c,
                        _ => a ^ c,
                    };
                    self.set_reg(&ops[0], r as u64)?;
                }
                OpKind::Not if ty == Ty::Pred => {
                    let a = self.val(&ops[1])? != 0;
                    self.set_reg(&ops[0], (!a) as u64)?;
                }
                OpKind::Add | OpKind::Sub | OpKind::Div | OpKind::Rem | OpKind::Min
                | OpKind::Max => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let r = self.binary_int_float(ty, a, c, op)?;
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Mul => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let r = if ty.float() {
                        self.binary_int_float(ty, a, c, OpKind::Mul)?
                    } else if wide {
                        if ty.signed() {
                            ((a as u32 as i32 as i64).wrapping_mul(c as u32 as i32 as i64)) as u64
                        } else {
                            (a as u32 as u64).wrapping_mul(c as u32 as u64)
                        }
                    } else if hi {
                        if ty.signed() {
                            (((a as u32 as i32 as i64).wrapping_mul(c as u32 as i32 as i64) >> 32)
                                as u32) as u64
                        } else {
                            (((a as u32 as u64).wrapping_mul(c as u32 as u64) >> 32) as u32) as u64
                        }
                    } else {
                        self.binary_int_float(ty, a, c, OpKind::Mul)?
                    };
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Mad => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let d = self.val(&ops[3])?;
                    let r = if ty.float() {
                        if ty == Ty::F64 {
                            bf64(f64b(a) * f64b(c) + f64b(d))
                        } else {
                            bf32(f32b(a) * f32b(c) + f32b(d))
                        }
                    } else if wide {
                        if ty.signed() {
                            ((a as u32 as i32 as i64)
                                .wrapping_mul(c as u32 as i32 as i64)
                                .wrapping_add(d as i64)) as u64
                        } else {
                            (a as u32 as u64).wrapping_mul(c as u32 as u64).wrapping_add(d)
                        }
                    } else {
                        let prod = self.binary_int_float(ty, a, c, OpKind::Mul)?;
                        self.binary_int_float(ty, prod, d, OpKind::Add)?
                    };
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Fma => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let d = self.val(&ops[3])?;
                    let r = if ty == Ty::F64 {
                        bf64(f64b(a).mul_add(f64b(c), f64b(d)))
                    } else {
                        bf32(f32b(a).mul_add(f32b(c), f32b(d)))
                    };
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Neg => {
                    let a = self.val(&ops[1])?;
                    let r = match ty {
                        Ty::F32 => bf32(-f32b(a)),
                        Ty::F64 => bf64(-f64b(a)),
                        t if t.size() == 8 => (a as i64).wrapping_neg() as u64,
                        t => Self::norm(t, (a as u32 as i32).wrapping_neg() as u32 as u64),
                    };
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Abs => {
                    let a = self.val(&ops[1])?;
                    let r = match ty {
                        Ty::F32 => bf32(f32b(a).abs()),
                        Ty::F64 => bf64(f64b(a).abs()),
                        t if t.size() == 8 => (a as i64).wrapping_abs() as u64,
                        t => Self::norm(t, (a as u32 as i32).wrapping_abs() as u32 as u64),
                    };
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::And | OpKind::Or | OpKind::Xor => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let r = match op {
                        OpKind::And => a & c,
                        OpKind::Or => a | c,
                        _ => a ^ c,
                    };
                    self.set_reg(&ops[0], Self::norm(ty, r))?;
                }
                OpKind::Not => {
                    let a = self.val(&ops[1])?;
                    self.set_reg(&ops[0], Self::norm(ty, !a))?;
                }
                OpKind::Shl => {
                    let a = self.val(&ops[1])?;
                    let amt = self.val(&ops[2])? as u32;
                    let width = (ty.size() * 8) as u32;
                    let r = if amt >= width { 0 } else { a << amt };
                    self.set_reg(&ops[0], Self::norm(ty, r))?;
                }
                OpKind::Shr => {
                    let a = self.val(&ops[1])?;
                    let amt = self.val(&ops[2])? as u32;
                    let width = (ty.size() * 8) as u32;
                    let r = if ty.signed() {
                        let x = if width == 64 {
                            a as i64
                        } else {
                            a as u32 as i32 as i64
                        };
                        (x >> amt.min(width - 1)) as u64
                    } else if amt >= width {
                        0
                    } else {
                        Self::norm(ty, a) >> amt
                    };
                    self.set_reg(&ops[0], Self::norm(ty, r))?;
                }
                OpKind::Setp(cmp, unordered, boolop) => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let mut r = self.compare(ty, cmp, unordered, a, c);
                    if boolop != BoolOp::None {
                        let extra = self.val(ops.last().unwrap())? != 0;
                        r = match boolop {
                            BoolOp::And => r && extra,
                            BoolOp::Or => r || extra,
                            BoolOp::Xor => r ^ extra,
                            BoolOp::None => r,
                        };
                    }
                    self.set_reg(&ops[0], r as u64)?;
                }
                OpKind::Selp => {
                    let a = self.val(&ops[1])?;
                    let c = self.val(&ops[2])?;
                    let p = self.val(&ops[3])? != 0;
                    self.set_reg(&ops[0], if p { a } else { c })?;
                }
                OpKind::Cvt => {
                    let src = self.val(&ops[1])?;
                    let from = if ty2 == Ty::None { ty } else { ty2 };
                    let r = self.cvt(ty, from, rnd, src);
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Sqrt | OpKind::Rsqrt | OpKind::Ex2 | OpKind::Lg2 | OpKind::Sin
                | OpKind::Cos => {
                    let a = self.val(&ops[1])?;
                    let r = if ty == Ty::F64 {
                        let x = f64b(a);
                        bf64(match op {
                            OpKind::Sqrt => x.sqrt(),
                            OpKind::Rsqrt => 1.0 / x.sqrt(),
                            OpKind::Ex2 => x.exp2(),
                            OpKind::Lg2 => x.log2(),
                            OpKind::Sin => x.sin(),
                            _ => x.cos(),
                        })
                    } else {
                        let x = f32b(a);
                        bf32(match op {
                            OpKind::Sqrt => x.sqrt(),
                            OpKind::Rsqrt => 1.0 / x.sqrt(),
                            OpKind::Ex2 => x.exp2(),
                            OpKind::Lg2 => x.log2(),
                            OpKind::Sin => x.sin(),
                            _ => x.cos(),
                        })
                    };
                    self.set_reg(&ops[0], r)?;
                }
                OpKind::Atom(aop, space) => {
                    let v = self.val(&ops[2])?;
                    let v2 = if ops.len() > 3 { self.val(&ops[3])? } else { 0 };
                    let old = if space == Space::Shared {
                        let addr = self.host_addr(Space::Shared, &ops[1])?;
                        self.shared_rmw(aop, ty, addr, v, v2)
                    } else {
                        let addr = self.addr_raw(&ops[1])?;
                        unsafe { atomic_rmw(aop, ty, addr, v, v2)? }
                    };
                    self.set_reg(&ops[0], old)?;
                }
                OpKind::Red(aop, space) => {
                    let v = self.val(&ops[1])?;
                    if space == Space::Shared {
                        let addr = self.host_addr(Space::Shared, &ops[0])?;
                        self.shared_rmw(aop, ty, addr, v, 0);
                    } else {
                        let addr = self.addr_raw(&ops[0])?;
                        unsafe { atomic_rmw(aop, ty, addr, v, 0)? };
                    }
                }
                OpKind::Bra => {
                    if let Operand::Label(target) = ops[0] {
                        self.ts.top_mut().pc = target as usize;
                        continue;
                    }
                    return Err("bra without resolved label".into());
                }
                OpKind::Call => {
                    self.exec_call(&ops)?;
                    continue; // execute callee from its first instruction
                }
                OpKind::Ret => {
                    if !self.pop_frame()? {
                        return Ok(());
                    }
                    continue;
                }
                OpKind::Bar => {
                    self.ts.top_mut().pc += 1;
                    self.ts.park = Park::Barrier;
                    return Ok(());
                }
                OpKind::Shfl(_) | OpKind::Vote(_) | OpKind::MatchOp(_) | OpKind::Redux(_) => {
                    self.ts.park = Park::Warp;
                    return Ok(());
                }
                OpKind::ActiveMask => {
                    let v = self.warp_live as u64;
                    self.set_reg(&ops[0], v)?;
                }
                OpKind::Nop => {}
            }
            self.ts.top_mut().pc += 1;
        }
    }

    /// Pop the top frame after `ret`. Returns false when the entry frame
    /// finished (thread done).
    fn pop_frame(&mut self) -> Result<bool, String> {
        if self.ts.frames.len() == 1 {
            self.ts.done = true;
            return Ok(false);
        }
        let f = self.ts.frames.pop().unwrap();
        if let Some((dst, off, len)) = f.ret_copy {
            unsafe {
                std::ptr::copy_nonoverlapping(f.param.as_ptr().add(off), dst as *mut u8, len);
            }
        }
        Ok(true)
    }
}

pub(crate) fn apply_rmw(aop: AtomOp, ty: Ty, old: u64, val: u64, val2: u64) -> u64 {
    match (aop, ty) {
        (AtomOp::Add, Ty::F32) => bf32(f32b(old) + f32b(val)) & 0xffff_ffff,
        (AtomOp::Add, Ty::F64) => bf64(f64b(old) + f64b(val)),
        (AtomOp::Add, _) => Exec::norm(ty, old.wrapping_add(val)),
        (AtomOp::And, _) => Exec::norm(ty, old & val),
        (AtomOp::Or, _) => Exec::norm(ty, old | val),
        (AtomOp::Xor, _) => Exec::norm(ty, old ^ val),
        (AtomOp::Exch, _) => Exec::norm(ty, val),
        (AtomOp::Cas, _) => {
            if Exec::norm(ty, old) == Exec::norm(ty, val) {
                Exec::norm(ty, val2)
            } else {
                Exec::norm(ty, old)
            }
        }
        (AtomOp::Min, t) if t.float() => {
            if t == Ty::F64 {
                bf64(f64b(old).min(f64b(val)))
            } else {
                bf32(f32b(old).min(f32b(val))) & 0xffff_ffff
            }
        }
        (AtomOp::Max, t) if t.float() => {
            if t == Ty::F64 {
                bf64(f64b(old).max(f64b(val)))
            } else {
                bf32(f32b(old).max(f32b(val))) & 0xffff_ffff
            }
        }
        (AtomOp::Min, t) if t.signed() => {
            let (o, v) = if t.size() == 8 {
                (old as i64 as i128, val as i64 as i128)
            } else {
                (old as u32 as i32 as i128, val as u32 as i32 as i128)
            };
            Exec::norm(ty, o.min(v) as u64)
        }
        (AtomOp::Max, t) if t.signed() => {
            let (o, v) = if t.size() == 8 {
                (old as i64 as i128, val as i64 as i128)
            } else {
                (old as u32 as i32 as i128, val as u32 as i32 as i128)
            };
            Exec::norm(ty, o.max(v) as u64)
        }
        (AtomOp::Min, _) => Exec::norm(ty, Exec::norm(ty, old).min(Exec::norm(ty, val))),
        (AtomOp::Max, _) => Exec::norm(ty, Exec::norm(ty, old).max(Exec::norm(ty, val))),
    }
}

/// Atomic RMW on real (global) host memory, shared across block worker threads.
unsafe fn atomic_rmw(aop: AtomOp, ty: Ty, addr: u64, val: u64, val2: u64) -> Result<u64, String> {
    match ty.size() {
        4 => {
            let a = AtomicU32::from_ptr(addr as *mut u32);
            let mut old = a.load(Ordering::Relaxed);
            loop {
                let new = apply_rmw(aop, ty, old as u64, val, val2) as u32;
                match a.compare_exchange_weak(old, new, Ordering::SeqCst, Ordering::Relaxed) {
                    Ok(_) => return Ok(old as u64),
                    Err(cur) => old = cur,
                }
            }
        }
        8 => {
            let a = AtomicU64::from_ptr(addr as *mut u64);
            let mut old = a.load(Ordering::Relaxed);
            loop {
                let new = apply_rmw(aop, ty, old, val, val2);
                match a.compare_exchange_weak(old, new, Ordering::SeqCst, Ordering::Relaxed) {
                    Ok(_) => return Ok(old),
                    Err(cur) => old = cur,
                }
            }
        }
        _ => Err(format!("atomic on unsupported type {:?}", ty)),
    }
}
