//! ptxrt — C ABI for the cuda-mock appliance.
//!
//! The mock libcudart.so.12 calls these to turn recorded kernel launches into
//! executed ones. All entry points catch panics and report errors through the
//! caller-supplied buffer; they never unwind across the FFI boundary.

pub mod fatbin;
pub mod interp;
pub mod ptx;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub struct PtxModule {
    module: ptx::Module,
    /// NUL-terminated copies of module-scope variable names for the C API.
    global_names: Vec<CString>,
}

fn wrap_module(module: ptx::Module) -> PtxModule {
    let global_names = module
        .globals
        .iter()
        .map(|(n, _)| CString::new(n.as_str()).unwrap_or_default())
        .collect();
    PtxModule {
        module,
        global_names,
    }
}

fn set_err(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

/// # Safety
/// `blob` must point at a fatbinary (or `__fatBinC_Wrapper_t`) registered in
/// this process.
#[no_mangle]
pub unsafe extern "C" fn ptxrt_module_from_fatbin(
    blob: *const c_void,
    err: *mut c_char,
    errlen: usize,
) -> *mut PtxModule {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let text = fatbin::extract_ptx(blob as *const u8)?;
        let module = ptx::parse_module(&text)?;
        if module.kernels.is_empty() {
            return Err("PTX contains no kernels".to_string());
        }
        Ok(wrap_module(module))
    }));
    match result {
        Ok(Ok(m)) => Box::into_raw(Box::new(m)),
        Ok(Err(e)) => {
            set_err(err, errlen, &e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err(err, errlen, "panic while parsing fatbinary/PTX");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `text` must be a NUL-terminated PTX string.
#[no_mangle]
pub unsafe extern "C" fn ptxrt_module_from_ptx(
    text: *const c_char,
    err: *mut c_char,
    errlen: usize,
) -> *mut PtxModule {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let s = CStr::from_ptr(text).to_string_lossy();
        let module = ptx::parse_module(&s)?;
        Ok::<_, String>(wrap_module(module))
    }));
    match result {
        Ok(Ok(m)) => Box::into_raw(Box::new(m)),
        Ok(Err(e)) => {
            set_err(err, errlen, &e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err(err, errlen, "panic while parsing PTX");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `m` must come from a ptxrt_module_from_* call (or be null).
#[no_mangle]
pub unsafe extern "C" fn ptxrt_module_free(m: *mut PtxModule) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

pub const PTXRT_OK: c_int = 0;
pub const PTXRT_KERNEL_NOT_FOUND: c_int = 1;
pub const PTXRT_UNSUPPORTED: c_int = 2;
pub const PTXRT_ERROR: c_int = 3;

/// Execute `name` over the given grid. `args` follows cudaLaunchKernel: an
/// array with one pointer per kernel parameter value. `sym_names`/`sym_addrs`
/// (length `nsyms`) map module-scope `__constant__`/`__device__` symbol names
/// to their host shadow addresses, so the kernel can read them.
///
/// # Safety
/// `m`/`name`/`args` must be valid; pointer arguments inside `args` must point
/// at memory of the sizes the kernel's PTX declares. `sym_names[i]` must be a
/// NUL-terminated string valid for the call.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ptxrt_launch(
    m: *mut PtxModule,
    name: *const c_char,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shmem: u32,
    args: *const *const c_void,
    sym_names: *const *const c_char,
    sym_addrs: *const u64,
    nsyms: usize,
    err: *mut c_char,
    errlen: usize,
) -> c_int {
    if m.is_null() || name.is_null() {
        set_err(err, errlen, "null module or kernel name");
        return PTXRT_ERROR;
    }
    let module = &(*m).module;
    let kname = CStr::from_ptr(name).to_string_lossy();
    let kernel = match module.kernels.get(kname.as_ref()) {
        Some(k) => k,
        None => {
            set_err(err, errlen, &format!("kernel '{}' not found in PTX", kname));
            return PTXRT_KERNEL_NOT_FOUND;
        }
    };
    if let Err(e) = interp::check_supported(module, kernel) {
        set_err(err, errlen, &e);
        return PTXRT_UNSUPPORTED;
    }
    if args.is_null() && !kernel.params.is_empty() {
        set_err(err, errlen, "null args for a kernel with parameters");
        return PTXRT_ERROR;
    }
    // Collect the symbol table (borrowed for the duration of the call).
    let mut names: Vec<&str> = Vec::with_capacity(nsyms);
    let mut addrs: Vec<u64> = Vec::with_capacity(nsyms);
    if !sym_names.is_null() && !sym_addrs.is_null() {
        for i in 0..nsyms {
            let np = *sym_names.add(i);
            if np.is_null() {
                continue;
            }
            match CStr::from_ptr(np).to_str() {
                Ok(s) => {
                    names.push(s);
                    addrs.push(*sym_addrs.add(i));
                }
                Err(_) => continue,
            }
        }
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        let params = interp::pack_params(kernel, args)?;
        let cfg = interp::LaunchCfg {
            grid: [gx, gy, gz],
            block: [bx, by, bz],
            dyn_shared: shmem,
        };
        interp::launch(module, kernel, &cfg, &params, &names, &addrs)
    }));
    match result {
        Ok(Ok(())) => PTXRT_OK,
        Ok(Err(e)) => {
            // Unresolved symbols / unsupported features are refusals, not
            // execution failures.
            let code = if e.contains("not yet supported") || e.contains("no registered address") {
                PTXRT_UNSUPPORTED
            } else {
                PTXRT_ERROR
            };
            set_err(err, errlen, &e);
            code
        }
        Err(_) => {
            set_err(err, errlen, "panic during kernel execution");
            PTXRT_ERROR
        }
    }
}

/// Number of module-scope .global/.const variables in the module.
///
/// # Safety
/// `m` must come from a ptxrt_module_from_* call.
#[no_mangle]
pub unsafe extern "C" fn ptxrt_module_num_globals(m: *mut PtxModule) -> usize {
    if m.is_null() {
        return 0;
    }
    (*m).module.globals.len()
}

/// Fetch the i-th module-scope variable's name (NUL-terminated, owned by the
/// module) and byte size. Returns 0 on success.
///
/// # Safety
/// `m` valid; `i < ptxrt_module_num_globals(m)`; out pointers valid.
#[no_mangle]
pub unsafe extern "C" fn ptxrt_module_global(
    m: *mut PtxModule,
    i: usize,
    name_out: *mut *const c_char,
    size_out: *mut u64,
) -> c_int {
    if m.is_null() || name_out.is_null() || size_out.is_null() {
        return PTXRT_ERROR;
    }
    let module = &*m;
    if i >= module.global_names.len() {
        return PTXRT_ERROR;
    }
    *name_out = module.global_names[i].as_ptr();
    *size_out = module.module.globals[i].1;
    PTXRT_OK
}
