//! PTX text parser: turns nvcc-generated PTX into an executable Module.
//!
//! Covers the instruction subset emitted for ordinary compute kernels
//! (arithmetic, memory, branches, predicates, atomics, conversions, barriers,
//! shared memory, __constant__/__device__ symbols). Kernels using local
//! memory, warp-shuffle/vote collectives, or device-function calls are parsed
//! but flagged, and refused at launch with a clear message.

use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ty {
    B8,
    S8,
    U8,
    B16,
    S16,
    U16,
    B32,
    S32,
    U32,
    B64,
    S64,
    U64,
    F16,
    F32,
    F64,
    Pred,
    None,
}

impl Ty {
    pub fn size(self) -> usize {
        match self {
            Ty::B8 | Ty::S8 | Ty::U8 => 1,
            Ty::B16 | Ty::S16 | Ty::U16 | Ty::F16 => 2,
            Ty::B32 | Ty::S32 | Ty::U32 | Ty::F32 => 4,
            Ty::B64 | Ty::S64 | Ty::U64 | Ty::F64 => 8,
            Ty::Pred | Ty::None => 0,
        }
    }
    pub fn signed(self) -> bool {
        matches!(self, Ty::S8 | Ty::S16 | Ty::S32 | Ty::S64)
    }
    pub fn float(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64)
    }
    fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "b8" => Ty::B8,
            "s8" => Ty::S8,
            "u8" => Ty::U8,
            "b16" => Ty::B16,
            "s16" => Ty::S16,
            "u16" => Ty::U16,
            "b32" => Ty::B32,
            "s32" => Ty::S32,
            "u32" => Ty::U32,
            "b64" => Ty::B64,
            "s64" => Ty::S64,
            "u64" => Ty::U64,
            "f16" => Ty::F16,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            "pred" => Ty::Pred,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sreg {
    Tid(usize),
    Ntid(usize),
    Ctaid(usize),
    Nctaid(usize),
    LaneId,
    WarpId,
}

/// How a referenced symbol resolves to an address value.
#[derive(Clone, Debug)]
pub enum SymKind {
    /// Static shared variable: byte offset into the block's shared window.
    SharedOff(u64),
    /// The single dynamic (`extern __shared__`) variable: offset = end of the
    /// static shared region (i.e. `shared_static_size`), resolved at launch.
    SharedDyn,
    /// Module-scope `__constant__`/`__device__` var: real host address, looked
    /// up by name in the launch-time symbol table.
    Global(String),
    /// Per-thread local depot (stack arrays / spills): byte offset into the
    /// thread's local buffer, resolved per thread at execution.
    Local(u64),
}

#[derive(Clone, Debug)]
pub enum MemBase {
    Reg(u32),
    Param(u32),
    Symbol(u32),
}

#[derive(Clone, Debug)]
pub enum Operand {
    Reg(u32),
    Pred(u32),
    NotPred(u32),
    Imm(u64),
    Special(Sreg),
    Label(u32),
    Mem(MemBase, i64),
    ParamAddr(u32),
    Symbol(u32),
    /// Callee name index (into Kernel::callees) for `call`.
    Callee(u32),
    Vec(Vec<Operand>),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Num,
    Nan,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rnd {
    None,
    Rn,
    Rz,
    Rm,
    Rp,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum AtomOp {
    Add,
    Min,
    Max,
    Exch,
    Cas,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Space {
    Param,
    Global,
    Shared,
    Local,
    Const,
    Generic,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum BoolOp {
    None,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ShflMode {
    Up,
    Down,
    Bfly,
    Idx,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum VoteKind {
    Ballot,
    Any,
    All,
    Uni,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum OpKind {
    Mov,
    Ld(Space),
    St(Space),
    Add,
    Sub,
    Mul,
    Mad,
    Div,
    Rem,
    Fma,
    Min,
    Max,
    Neg,
    Abs,
    And,
    Or,
    Xor,
    Not,
    Shl,
    Shr,
    Setp(Cmp, bool, BoolOp),
    Selp,
    Cvt,
    Bra,
    Ret,
    Bar,
    Sqrt,
    Rsqrt,
    Ex2,
    Lg2,
    Sin,
    Cos,
    Atom(AtomOp, Space),
    Red(AtomOp, Space),
    Shfl(ShflMode),
    Vote(VoteKind),
    MatchOp(bool), // true = match.all, false = match.any
    Redux(AtomOp),
    ActiveMask,
    Call,
    Nop,
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub pred: Option<(u32, bool)>,
    pub op: OpKind,
    pub ty: Ty,
    pub ty2: Ty,
    pub rnd: Rnd,
    pub wide: bool,
    pub hi: bool,
    pub ops: Vec<Operand>,
    pub text: String,
}

pub struct Param {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

pub struct Kernel {
    pub name: String,
    pub params: Vec<Param>,
    pub param_bytes: usize,
    pub nregs: usize,
    pub npregs: usize,
    pub insts: Vec<Inst>,
    /// Symbols referenced by the kernel, indexed by Operand::Symbol / MemBase::Symbol.
    pub symbols: Vec<SymKind>,
    /// Size of the static shared region (dynamic shared starts here).
    pub shared_static_size: u64,
    /// Per-thread local memory (stack arrays / spills / call-arg scratch).
    pub local_size: u64,
    pub uses_dyn_shared: bool,
    /// For .func: index into `params` of the return-value param, if any.
    pub ret_param: Option<usize>,
    /// Callee names referenced by `call` instructions.
    pub callees: Vec<String>,
    /// Set when a genuinely unsupported feature is present; refused at launch.
    pub unsupported: Option<String>,
}

pub struct Module {
    pub kernels: HashMap<String, Kernel>,
    /// Device functions (callable from kernels and each other).
    pub funcs: HashMap<String, Kernel>,
    /// Module-scope .global/.const variables and their byte sizes.
    pub globals: Vec<(String, u64)>,
}

// ---- tokenizer ---------------------------------------------------------------

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '%' | '.' | '<' | '>')
}

fn tokenize(src: &str) -> Vec<&str> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    let n = bytes.len();
    while i < n {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == '/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
        } else if c == '/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else if is_word_char(c) {
            let start = i;
            while i < n && is_word_char(bytes[i] as char) {
                i += 1;
            }
            toks.push(&src[start..i]);
        } else {
            toks.push(&src[i..i + 1]);
            i += 1;
        }
    }
    toks
}

// ---- module symbol collection ------------------------------------------------

#[derive(Default)]
struct ModuleSyms {
    /// Names of module-scope .const/.global variables (real host addresses).
    globals: HashSet<String>,
    /// The single extern .shared (dynamic shared) variable name, if any.
    extern_shared: Option<String>,
}

fn align_up(x: u64, a: u64) -> u64 {
    if a == 0 {
        x
    } else {
        (x + a - 1) / a * a
    }
}

// ---- parser --------------------------------------------------------------------

struct SharedDecl {
    offset: u64,
}

struct KernelBuilder<'a> {
    regs: HashMap<String, u32>,
    preds: HashMap<String, u32>,
    param_index: HashMap<String, u32>,
    module: &'a ModuleSyms,
    static_shared: HashMap<String, SharedDecl>,
    shared_cursor: u64,
    locals: HashMap<String, SharedDecl>,
    local_cursor: u64,
    symbols: Vec<SymKind>,
    sym_index: HashMap<String, u32>,
    callees: Vec<String>,
    uses_dyn_shared: bool,
    unsupported: Option<String>,
}

impl<'a> KernelBuilder<'a> {
    fn reg(&mut self, name: &str) -> u32 {
        let next = self.regs.len() as u32;
        *self.regs.entry(name.to_string()).or_insert(next)
    }
    fn pred(&mut self, name: &str) -> u32 {
        let next = self.preds.len() as u32;
        *self.preds.entry(name.to_string()).or_insert(next)
    }
    fn declare_shared(&mut self, name: &str, align: u64, size: u64) {
        self.shared_cursor = align_up(self.shared_cursor, align.max(1));
        self.static_shared
            .insert(name.to_string(), SharedDecl { offset: self.shared_cursor });
        self.shared_cursor += size;
    }
    fn declare_local(&mut self, name: &str, align: u64, size: u64) {
        self.local_cursor = align_up(self.local_cursor, align.max(1));
        self.locals
            .insert(name.to_string(), SharedDecl { offset: self.local_cursor });
        self.local_cursor += size;
    }
    /// Resolve a referenced symbol name to an Operand::Symbol index.
    fn symbol(&mut self, name: &str) -> Option<u32> {
        if let Some(&i) = self.sym_index.get(name) {
            return Some(i);
        }
        let kind = if let Some(sd) = self.static_shared.get(name) {
            SymKind::SharedOff(sd.offset)
        } else if let Some(ld) = self.locals.get(name) {
            SymKind::Local(ld.offset)
        } else if self.module.extern_shared.as_deref() == Some(name) {
            self.uses_dyn_shared = true;
            SymKind::SharedDyn
        } else if self.module.globals.contains(name) {
            SymKind::Global(name.to_string())
        } else {
            return None;
        };
        let idx = self.symbols.len() as u32;
        self.symbols.push(kind);
        self.sym_index.insert(name.to_string(), idx);
        Some(idx)
    }
}

fn parse_special(name: &str) -> Option<Sreg> {
    let (base, comp) = match name.rfind('.') {
        Some(dot) => (&name[..dot], &name[dot + 1..]),
        None => (name, ""),
    };
    let axis = match comp {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        _ => 3,
    };
    match base {
        "%tid" if axis < 3 => Some(Sreg::Tid(axis)),
        "%ntid" if axis < 3 => Some(Sreg::Ntid(axis)),
        "%ctaid" if axis < 3 => Some(Sreg::Ctaid(axis)),
        "%nctaid" if axis < 3 => Some(Sreg::Nctaid(axis)),
        "%laneid" => Some(Sreg::LaneId),
        "%warpid" => Some(Sreg::WarpId),
        _ => None,
    }
}

fn parse_int(tok: &str) -> Option<u64> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return u64::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = tok.strip_prefix("0f").or_else(|| tok.strip_prefix("0F")) {
        return u32::from_str_radix(hex, 16).ok().map(|b| b as u64);
    }
    if let Some(hex) = tok.strip_prefix("0d").or_else(|| tok.strip_prefix("0D")) {
        if hex.len() == 16 {
            return u64::from_str_radix(hex, 16).ok();
        }
    }
    if let Ok(v) = tok.parse::<i64>() {
        return Some(v as u64);
    }
    None
}

/// Read a `.const`/`.global`/`.shared` variable declaration name and byte size
/// starting at the directive token. Returns (name, size, align, next_index).
fn parse_var_decl(toks: &[&str], start: usize) -> Option<(String, u64, u64, usize)> {
    let mut i = start + 1; // skip the space directive
    let mut align = 0u64;
    if toks.get(i) == Some(&".align") {
        align = toks.get(i + 1)?.parse().ok()?;
        i += 2;
    }
    // element type (e.g. .b8, .f32)
    let elem = Ty::parse(toks.get(i)?.trim_start_matches('.'))?;
    i += 1;
    let name = toks.get(i)?.to_string();
    i += 1;
    let mut count = 1u64;
    if toks.get(i) == Some(&"[") {
        // may be [] (extern, unsized) or [N]
        if toks.get(i + 1) == Some(&"]") {
            count = 0;
            i += 2;
        } else {
            count = toks.get(i + 1)?.parse().ok()?;
            i += 3;
        }
    }
    Some((name, elem.size() as u64 * count, align, i))
}

fn skip_to(toks: &[&str], mut i: usize, stop: &str) -> usize {
    while i < toks.len() && toks[i] != stop {
        i += 1;
    }
    i + 1
}

pub fn parse_module(src: &str) -> Result<Module, String> {
    let toks = tokenize(src);

    // Pass 1: collect module-scope symbols (names and sizes).
    let mut msyms = ModuleSyms::default();
    let mut globals: Vec<(String, u64)> = Vec::new();
    {
        let mut i = 0;
        while i < toks.len() {
            match toks[i] {
                ".const" | ".global" => {
                    if let Some((name, size, _, next)) = parse_var_decl(&toks, i) {
                        msyms.globals.insert(name.clone());
                        globals.push((name, size));
                        i = next;
                    } else {
                        i = skip_to(&toks, i, ";");
                    }
                }
                ".extern" if toks.get(i + 1) == Some(&".shared") => {
                    if let Some((name, _, _, next)) = parse_var_decl(&toks, i + 1) {
                        msyms.extern_shared = Some(name);
                        i = next;
                    } else {
                        i = skip_to(&toks, i, ";");
                    }
                }
                "{" => {
                    // Skip kernel/function bodies during this pass.
                    let mut depth = 1;
                    i += 1;
                    while i < toks.len() && depth > 0 {
                        match toks[i] {
                            "{" => depth += 1,
                            "}" => depth -= 1,
                            _ => {}
                        }
                        i += 1;
                    }
                }
                _ => i += 1,
            }
        }
    }

    // Pass 2: parse kernels and device functions.
    let mut kernels = HashMap::new();
    let mut funcs = HashMap::new();
    let mut i = 0;
    while i < toks.len() {
        match toks[i] {
            ".entry" => {
                let (kernel, next) = parse_entry(&toks, i, &msyms, false)?;
                kernels.insert(kernel.name.clone(), kernel);
                i = next;
            }
            ".func" => {
                // Declaration (ends with ';' before any '{') or definition.
                let mut j = i + 1;
                let mut has_body = false;
                while j < toks.len() {
                    if toks[j] == "{" {
                        has_body = true;
                        break;
                    }
                    if toks[j] == ";" {
                        break;
                    }
                    j += 1;
                }
                if has_body {
                    let (func, next) = parse_entry(&toks, i, &msyms, true)?;
                    funcs.insert(func.name.clone(), func);
                    i = next;
                } else {
                    i = j + 1;
                }
            }
            _ => i += 1,
        }
    }
    Ok(Module {
        kernels,
        funcs,
        globals,
    })
}

fn parse_entry(
    toks: &[&str],
    start: usize,
    msyms: &ModuleSyms,
    is_func: bool,
) -> Result<(Kernel, usize), String> {
    let mut i = start + 1;

    // .func may declare a return param before the name:
    //   .func (.param .b32 func_retval0) NAME (...)
    let mut ret_decl: Option<(String, usize, usize)> = None; // name, size, align
    if is_func && toks.get(i) == Some(&"(") {
        i += 1; // (
        if toks.get(i) == Some(&".param") {
            i += 1;
            let mut align = 0usize;
            if toks.get(i) == Some(&".align") {
                align = toks[i + 1].parse().map_err(|_| "bad ret .align")?;
                i += 2;
            }
            let ty = Ty::parse(toks[i].trim_start_matches('.'))
                .ok_or_else(|| format!("bad return param type '{}'", toks[i]))?;
            i += 1;
            let rname = toks[i].to_string();
            i += 1;
            let mut size = ty.size();
            if toks.get(i) == Some(&"[") {
                let count: usize = toks[i + 1].parse().map_err(|_| "bad ret array size")?;
                size = ty.size() * count;
                i += 3;
            }
            ret_decl = Some((rname, size, align));
        }
        while i < toks.len() && toks[i] != ")" {
            i += 1;
        }
        i += 1; // )
    }

    let name = toks
        .get(i)
        .ok_or_else(|| "unexpected EOF after .entry/.func".to_string())?
        .to_string();
    i += 1;

    let mut b = KernelBuilder {
        regs: HashMap::new(),
        preds: HashMap::new(),
        param_index: HashMap::new(),
        module: msyms,
        static_shared: HashMap::new(),
        shared_cursor: 0,
        locals: HashMap::new(),
        local_cursor: 0,
        symbols: Vec::new(),
        sym_index: HashMap::new(),
        callees: Vec::new(),
        uses_dyn_shared: false,
        unsupported: None,
    };
    let mut params: Vec<Param> = Vec::new();
    let mut param_bytes = 0usize;

    if toks.get(i) == Some(&"(") {
        i += 1;
        while toks.get(i) != Some(&")") {
            if toks[i] == "," {
                i += 1;
                continue;
            }
            if toks[i] != ".param" {
                return Err(format!("kernel {}: expected .param, got '{}'", name, toks[i]));
            }
            i += 1;
            let mut align = 0usize;
            if toks.get(i) == Some(&".align") {
                align = toks[i + 1].parse().map_err(|_| "bad .align")?;
                i += 2;
            }
            let ty = Ty::parse(toks[i].trim_start_matches('.'))
                .ok_or_else(|| format!("kernel {}: bad param type '{}'", name, toks[i]))?;
            i += 1;
            let pname = toks[i].to_string();
            i += 1;
            let mut size = ty.size();
            if toks.get(i) == Some(&"[") {
                let count: usize = toks[i + 1].parse().map_err(|_| "bad param array size")?;
                size = ty.size() * count;
                i += 3;
            }
            let al = if align > 0 { align } else { size.max(1).min(8) };
            param_bytes = (param_bytes + al - 1) / al * al;
            b.param_index.insert(pname.clone(), params.len() as u32);
            params.push(Param {
                name: pname,
                offset: param_bytes,
                size,
            });
            param_bytes += size;
        }
        i += 1;
    }

    // The return param lives at the end of the param space; the callee writes
    // it via `st.param [func_retval0]`, the caller copies it back after ret.
    let mut ret_param = None;
    if let Some((rname, size, align)) = ret_decl {
        let al = if align > 0 { align } else { size.max(1).min(8) };
        param_bytes = (param_bytes + al - 1) / al * al;
        b.param_index.insert(rname.clone(), params.len() as u32);
        ret_param = Some(params.len());
        params.push(Param {
            name: rname,
            offset: param_bytes,
            size,
        });
        param_bytes += size;
    }

    while i < toks.len() && toks[i] != "{" {
        i += 1;
    }
    if toks.get(i) != Some(&"{") {
        return Err(format!("kernel {}: missing body", name));
    }
    i += 1;

    let mut insts: Vec<Inst> = Vec::new();
    let mut labels: HashMap<String, u32> = HashMap::new();
    let mut pending_labels: Vec<(usize, String)> = Vec::new();
    let mut depth = 1;

    while i < toks.len() && depth > 0 {
        let t = toks[i];
        match t {
            "{" => {
                depth += 1;
                i += 1;
            }
            "}" => {
                depth -= 1;
                i += 1;
            }
            ";" => i += 1,
            ".shared" => {
                if let Some((sname, size, align, next)) = parse_var_decl(toks, i) {
                    b.declare_shared(&sname, align, size);
                    i = next;
                } else {
                    i = skip_to(toks, i, ";");
                }
            }
            ".local" => {
                if let Some((lname, size, align, next)) = parse_var_decl(toks, i) {
                    b.declare_local(&lname, align, size);
                    i = next;
                } else {
                    i = skip_to(toks, i, ";");
                }
            }
            ".param" => {
                // Call-site argument scratch (`.param .b32 param0;` inside a
                // callseq block): per-thread storage, same as a local.
                if let Some((pname, size, align, next)) = parse_var_decl(toks, i) {
                    b.declare_local(&pname, align.max(size.min(8)), size);
                    i = next;
                } else {
                    i = skip_to(toks, i, ";");
                }
            }
            _ if t.starts_with('.') => {
                i = skip_to(toks, i, ";");
            }
            _ if toks.get(i + 1) == Some(&":") => {
                labels.insert(t.to_string(), insts.len() as u32);
                i += 2;
            }
            _ => {
                let mut pred = None;
                let mut j = i;
                if toks[j] == "@" {
                    j += 1;
                    let mut neg = false;
                    if toks[j] == "!" {
                        neg = true;
                        j += 1;
                    }
                    pred = Some((b.pred(toks[j]), neg));
                    j += 1;
                }
                let mnemonic = toks[j];
                j += 1;
                let opstart = j;
                while j < toks.len() && toks[j] != ";" {
                    j += 1;
                }
                let optoks = &toks[opstart..j];
                let text = format!("{} {}", mnemonic, optoks.join(" "));
                match decode_inst(mnemonic, optoks, pred, &mut b, &mut pending_labels, insts.len()) {
                    Ok(Some(mut inst)) => {
                        inst.text = text;
                        insts.push(inst);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        // Unsupported instruction: remember it, but keep parsing
                        // so we can still refuse cleanly at launch.
                        b.unsupported.get_or_insert(format!("{} (in '{}')", e, text));
                    }
                }
                i = j + 1;
            }
        }
    }

    for (idx, label) in pending_labels {
        let target = *labels
            .get(&label)
            .ok_or_else(|| format!("kernel {}: unknown label {}", name, label))?;
        for op in &mut insts[idx].ops {
            if let Operand::Label(u32::MAX) = op {
                *op = Operand::Label(target);
            }
        }
    }

    let shared_static_size = align_up(b.shared_cursor, 16);
    let local_size = align_up(b.local_cursor, 16);
    Ok((
        Kernel {
            name,
            params,
            param_bytes,
            nregs: b.regs.len(),
            npregs: b.preds.len(),
            insts,
            symbols: b.symbols,
            shared_static_size,
            local_size,
            uses_dyn_shared: b.uses_dyn_shared,
            ret_param,
            callees: b.callees,
            unsupported: b.unsupported,
        },
        i,
    ))
}

fn decode_inst(
    mnemonic: &str,
    optoks: &[&str],
    pred: Option<(u32, bool)>,
    b: &mut KernelBuilder,
    pending_labels: &mut Vec<(usize, String)>,
    inst_index: usize,
) -> Result<Option<Inst>, String> {
    let parts: Vec<&str> = mnemonic.split('.').collect();
    let head = parts[0];

    let mut tys: Vec<Ty> = Vec::new();
    let mut space = Space::Generic;
    let mut rnd = Rnd::None;
    let mut wide = false;
    let mut hi = false;
    let mut cmp: Option<Cmp> = None;
    let mut unordered = false;
    let mut boolop = BoolOp::None;
    let mut atom_op: Option<AtomOp> = None;
    let mut shfl_mode: Option<ShflMode> = None;
    let mut vote_kind: Option<VoteKind> = None;
    let mut match_all = false;

    for part in &parts[1..] {
        if let Some(t) = Ty::parse(part) {
            tys.push(t);
            continue;
        }
        match *part {
            "param" => space = Space::Param,
            "global" => space = Space::Global,
            "shared" => space = Space::Shared,
            "local" => space = Space::Local,
            "const" => space = Space::Const,
            "up" if head == "shfl" => shfl_mode = Some(ShflMode::Up),
            "down" if head == "shfl" => shfl_mode = Some(ShflMode::Down),
            "bfly" if head == "shfl" => shfl_mode = Some(ShflMode::Bfly),
            "idx" if head == "shfl" => shfl_mode = Some(ShflMode::Idx),
            "ballot" if head == "vote" => vote_kind = Some(VoteKind::Ballot),
            "any" if head == "vote" => vote_kind = Some(VoteKind::Any),
            "all" if head == "vote" => vote_kind = Some(VoteKind::All),
            "uni" if head == "vote" => vote_kind = Some(VoteKind::Uni),
            "any" if head == "match" => match_all = false,
            "all" if head == "match" => match_all = true,
            "to" | "gen" | "uni" | "nc" | "volatile" | "relaxed" | "acquire" | "release"
            | "acq_rel" | "gpu" | "cta" | "sys" | "aligned" | "ftz" | "sat" | "approx"
            | "full" | "L2" | "L1" | "ca" | "cg" | "cs" | "lu" | "cv" | "wb" | "wt"
            | "sync" => {}
            "rn" | "rni" => rnd = Rnd::Rn,
            "rz" | "rzi" => rnd = Rnd::Rz,
            "rm" | "rmi" => rnd = Rnd::Rm,
            "rp" | "rpi" => rnd = Rnd::Rp,
            "wide" => wide = true,
            "hi" => {
                if head == "setp" && cmp.is_none() {
                    cmp = Some(Cmp::Gt);
                } else {
                    hi = true;
                }
            }
            "lo" => {
                if head == "setp" && cmp.is_none() {
                    cmp = Some(Cmp::Lt);
                }
            }
            "v2" | "v4" => {}
            "eq" => cmp = Some(Cmp::Eq),
            "ne" => cmp = Some(Cmp::Ne),
            "lt" => cmp = Some(Cmp::Lt),
            "le" => cmp = Some(Cmp::Le),
            "gt" => cmp = Some(Cmp::Gt),
            "ge" => cmp = Some(Cmp::Ge),
            "ls" => cmp = Some(Cmp::Le),
            "hs" => cmp = Some(Cmp::Ge),
            "equ" => {
                cmp = Some(Cmp::Eq);
                unordered = true;
            }
            "neu" => {
                cmp = Some(Cmp::Ne);
                unordered = true;
            }
            "ltu" => {
                cmp = Some(Cmp::Lt);
                unordered = true;
            }
            "leu" => {
                cmp = Some(Cmp::Le);
                unordered = true;
            }
            "gtu" => {
                cmp = Some(Cmp::Gt);
                unordered = true;
            }
            "geu" => {
                cmp = Some(Cmp::Ge);
                unordered = true;
            }
            "num" => cmp = Some(Cmp::Num),
            "nan" => cmp = Some(Cmp::Nan),
            "and" if head == "setp" => boolop = BoolOp::And,
            "or" if head == "setp" => boolop = BoolOp::Or,
            "xor" if head == "setp" => boolop = BoolOp::Xor,
            "and" => atom_op = Some(AtomOp::And),
            "or" => atom_op = Some(AtomOp::Or),
            "xor" => atom_op = Some(AtomOp::Xor),
            "add" => atom_op = Some(AtomOp::Add),
            "min" => atom_op = Some(AtomOp::Min),
            "max" => atom_op = Some(AtomOp::Max),
            "exch" => atom_op = Some(AtomOp::Exch),
            "cas" => atom_op = Some(AtomOp::Cas),
            _ => return Err(format!("unsupported modifier '.{}'", part)),
        }
    }

    let ty = tys.first().copied().unwrap_or(Ty::None);
    let ty2 = tys.get(1).copied().unwrap_or(Ty::None);

    let op = match head {
        "mov" => OpKind::Mov,
        "ld" | "ldu" => OpKind::Ld(space),
        "st" => OpKind::St(space),
        "cvta" => OpKind::Mov,
        "add" => OpKind::Add,
        "sub" => OpKind::Sub,
        "mul" => OpKind::Mul,
        "mad" => OpKind::Mad,
        "div" => OpKind::Div,
        "rem" => OpKind::Rem,
        "fma" => OpKind::Fma,
        "min" => OpKind::Min,
        "max" => OpKind::Max,
        "neg" => OpKind::Neg,
        "abs" => OpKind::Abs,
        "and" => OpKind::And,
        "or" => OpKind::Or,
        "xor" => OpKind::Xor,
        "not" => OpKind::Not,
        "shl" => OpKind::Shl,
        "shr" => OpKind::Shr,
        "setp" => OpKind::Setp(
            cmp.ok_or_else(|| "setp without comparison".to_string())?,
            unordered,
            boolop,
        ),
        "selp" => OpKind::Selp,
        "cvt" => OpKind::Cvt,
        "bra" => OpKind::Bra,
        "ret" | "exit" => OpKind::Ret,
        "bar" | "barrier" => OpKind::Bar,
        "sqrt" => OpKind::Sqrt,
        "rsqrt" => OpKind::Rsqrt,
        "ex2" => OpKind::Ex2,
        "lg2" => OpKind::Lg2,
        "sin" => OpKind::Sin,
        "cos" => OpKind::Cos,
        "atom" => OpKind::Atom(atom_op.ok_or_else(|| "atom without op".to_string())?, space),
        "red" => OpKind::Red(atom_op.ok_or_else(|| "red without op".to_string())?, space),
        "shfl" => OpKind::Shfl(shfl_mode.ok_or_else(|| "shfl without mode".to_string())?),
        "vote" => OpKind::Vote(vote_kind.ok_or_else(|| "vote without kind".to_string())?),
        "match" => OpKind::MatchOp(match_all),
        "redux" => OpKind::Redux(atom_op.ok_or_else(|| "redux without op".to_string())?),
        "activemask" => OpKind::ActiveMask,
        "call" => OpKind::Call,
        "membar" | "fence" | "prefetch" | "prefetchu" | "nop" => OpKind::Nop,
        "trap" => return Err("trap instruction not supported".into()),
        _ => return Err(format!("unsupported instruction '{}'", head)),
    };

    let mut groups: Vec<Vec<&str>> = vec![Vec::new()];
    let mut d = 0i32;
    for t in optoks {
        match *t {
            "[" | "{" | "(" => {
                d += 1;
                groups.last_mut().unwrap().push(t);
            }
            "]" | "}" | ")" => {
                d -= 1;
                groups.last_mut().unwrap().push(t);
            }
            "," if d == 0 => groups.push(Vec::new()),
            _ => groups.last_mut().unwrap().push(t),
        }
    }
    if groups.last().map(|g| g.is_empty()).unwrap_or(false) {
        groups.pop();
    }

    let mut ops = Vec::new();
    for g in &groups {
        ops.push(parse_operand(g, b, op, pending_labels, inst_index)?);
    }

    Ok(Some(Inst {
        pred,
        op,
        ty,
        ty2,
        rnd,
        wide,
        hi,
        ops,
        text: String::new(),
    }))
}

fn parse_operand(
    toks: &[&str],
    b: &mut KernelBuilder,
    op: OpKind,
    pending_labels: &mut Vec<(usize, String)>,
    inst_index: usize,
) -> Result<Operand, String> {
    if toks.is_empty() {
        return Err("empty operand".into());
    }
    // Dual destination `d|p` (shfl.sync writes a value and a predicate).
    if let Some(bar) = toks.iter().position(|t| *t == "|") {
        let left = parse_operand(&toks[..bar], b, op, pending_labels, inst_index)?;
        let right = parse_operand(&toks[bar + 1..], b, op, pending_labels, inst_index)?;
        return Ok(Operand::Vec(vec![left, right]));
    }
    // Negated predicate source `!%p`.
    if toks[0] == "!" && toks.len() == 2 && toks[1].starts_with("%p") {
        if let Operand::Pred(i) = parse_operand(&toks[1..], b, op, pending_labels, inst_index)? {
            return Ok(Operand::NotPred(i));
        }
    }
    match toks[0] {
        "[" => {
            let inner = &toks[1..toks.len() - 1];
            if inner.is_empty() {
                return Err("empty address".into());
            }
            let base_tok = inner[0];
            let mut offset = 0i64;
            if inner.len() > 1 {
                let mut sign = 1i64;
                let mut k = 1;
                while k < inner.len() {
                    match inner[k] {
                        "+" => {}
                        "-" => sign = -sign,
                        num => {
                            offset = sign
                                * num
                                    .parse::<i64>()
                                    .map_err(|_| format!("bad address offset '{}'", num))?;
                        }
                    }
                    k += 1;
                }
            }
            let base = if base_tok.starts_with('%') {
                MemBase::Reg(b.reg(base_tok))
            } else if let Some(&pi) = b.param_index.get(base_tok) {
                MemBase::Param(pi)
            } else if let Some(si) = b.symbol(base_tok) {
                MemBase::Symbol(si)
            } else {
                return Err(format!("unknown address symbol '{}'", base_tok));
            };
            Ok(Operand::Mem(base, offset))
        }
        "{" | "(" => {
            let inner = &toks[1..toks.len() - 1];
            let mut elems = Vec::new();
            for part in inner.split(|t| *t == ",") {
                if part.is_empty() {
                    continue;
                }
                elems.push(parse_operand(part, b, op, pending_labels, inst_index)?);
            }
            Ok(Operand::Vec(elems))
        }
        "-" => {
            let v = parse_int(toks.get(1).ok_or("dangling minus")?)
                .ok_or_else(|| format!("bad immediate '-{}'", toks[1]))?;
            Ok(Operand::Imm((v as i64).wrapping_neg() as u64))
        }
        t if t.starts_with('%') => {
            if let Some(s) = parse_special(t) {
                return Ok(Operand::Special(s));
            }
            let body = &t[1..];
            if body.starts_with('p')
                && body.len() > 1
                && body[1..].chars().all(|c| c.is_ascii_digit())
            {
                return Ok(Operand::Pred(b.pred(t)));
            }
            Ok(Operand::Reg(b.reg(t)))
        }
        "WARP_SZ" => Ok(Operand::Imm(32)),
        t => {
            if let Some(v) = parse_int(t) {
                return Ok(Operand::Imm(v));
            }
            if matches!(op, OpKind::Bra) {
                pending_labels.push((inst_index, t.to_string()));
                return Ok(Operand::Label(u32::MAX));
            }
            if let Some(&pi) = b.param_index.get(t) {
                return Ok(Operand::ParamAddr(pi));
            }
            if let Some(si) = b.symbol(t) {
                return Ok(Operand::Symbol(si));
            }
            if matches!(op, OpKind::Call) {
                let idx = b.callees.len() as u32;
                b.callees.push(t.to_string());
                return Ok(Operand::Callee(idx));
            }
            Err(format!("cannot parse operand '{}'", t))
        }
    }
}
