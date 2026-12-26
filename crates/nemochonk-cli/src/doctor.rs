use nemochonk_engine::{ffi::init_device, loader::NchonkHeader};
use std::{io::Read, path::Path, time::Instant};
#[cfg(windows)]
pub(crate) mod win {
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(p: *mut u64) -> i32;
        fn GetDiskFreeSpaceExW(p: *const u16, a: *mut u64, b: *mut u64, c: *mut u64) -> i32;
        fn GetModuleHandleW(p: *const u16) -> isize;
        fn GetProcAddress(h: isize, n: *const u8) -> *const ();
        fn GetCurrentProcess() -> isize;
        fn CloseHandle(h: isize) -> i32;
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(h: isize, a: u32, t: *mut isize) -> i32;
        fn LookupPrivilegeValueW(sys: *const u16, name: *const u16, luid: *mut u64) -> i32;
        fn GetTokenInformation(t: isize, class: u32, p: *mut u32, len: u32, n: *mut u32) -> i32;
    }
    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }
    pub fn info() -> (u64, u64, u64, i32, &'static str) {
        unsafe {
            let mut m = [0u64; 8];
            m[0] = 64;
            GlobalMemoryStatusEx(m.as_mut_ptr());
            let mut disk = 0;
            GetDiskFreeSpaceExW(
                wide("C:\\").as_ptr(),
                &mut disk,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let mut version = 0;
            let dll = GetModuleHandleW(wide("amdhip64_7.dll").as_ptr());
            if dll != 0 {
                let p = GetProcAddress(dll, b"hipRuntimeGetVersion\0".as_ptr());
                if !p.is_null() {
                    let get: unsafe extern "C" fn(*mut i32) -> i32 = std::mem::transmute(p);
                    if get(&mut version) != 0 {
                        version = 0
                    }
                }
            }
            let mut token = 0;
            let mut state = "unknown";
            if OpenProcessToken(GetCurrentProcess(), 8, &mut token) != 0 {
                let mut id = 0;
                let mut data = [0u32; 1024];
                let mut len = 0;
                if LookupPrivilegeValueW(
                    std::ptr::null(),
                    wide("SeIncreaseQuotaPrivilege").as_ptr(),
                    &mut id,
                ) != 0
                    && GetTokenInformation(token, 3, data.as_mut_ptr(), 4096, &mut len) != 0
                {
                    state = "absent";
                    for privs in data[1..].chunks_exact(3).take(data[0] as usize) {
                        if privs[0] as u64 | ((privs[1] as u64) << 32) == id {
                            state = if privs[2] & 2 != 0 {
                                "enabled"
                            } else {
                                "disabled"
                            };
                        }
                    }
                }
                CloseHandle(token);
            }
            (m[1], m[2], disk, version, state)
        }
    }
}
pub fn run(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let t = Instant::now();
    let mut failed = false;
    let mut row = |name: &str, status: &str, detail: String| {
        println!("{status:4}  {name:16} {detail}");
        failed |= status == "FAIL";
    };
    const GIB: f64 = 1073741824.0;
    match init_device() {
        Ok((name, bytes, _)) => {
            let free_str = nemochonk_engine::ffi::mem_get_info()
                .map(|(f, _)| format!(", {:.2} GiB free", f as f64 / GIB))
                .unwrap_or_default();
            row(
                "GPU",
                if bytes >= 18_600_000_000 {
                    "PASS"
                } else {
                    "WARN"
                },
                format!("{name}, {:.2} GiB VRAM{free_str}", bytes as f64 / GIB),
            );
        }
        Err(e) => row("GPU", "FAIL", e.to_string()),
    }
    let worker_cpus = nemochonk_engine::cpu_pool::detect_worker_cpus();
    row(
        "CPU affinity",
        "PASS",
        format!("GPU=core 0, workers={worker_cpus:?}"),
    );
    let cpu = is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("f16c");
    row(
        "AVX512 + F16C",
        if cpu { "PASS" } else { "FAIL" },
        format!("F/BW/VNNI/F16C available={cpu}"),
    );
    let header = (|| -> Option<NchonkHeader> {
        let mut f = std::fs::File::open(path).ok()?;
        let mut b = [0; NchonkHeader::SIZE];
        f.read_exact(&mut b).ok()?;
        let h = NchonkHeader::from_bytes(&b)?;
        (crate::inspect::valid(&h, f.metadata().ok()?.len()) && h.cold_layout <= 2).then_some(h)
    })();
    match header {
        Some(h) => row(
            "Pack header",
            "PASS",
            format!(
                "v{} layout={} hot={} cold={} bank={} B",
                h.version,
                h.cold_layout,
                h.hot_per_layer,
                h.cold_per_layer,
                h.cold_bank_bytes()
            ),
        ),
        None => row(
            "Pack header",
            "FAIL",
            format!("unreadable or invalid {}", path.display()),
        ),
    }
    #[cfg(windows)]
    {
        let (total, free, disk, ver, state) = win::info();
        row(
            "HIP runtime",
            if ver > 0 { "PASS" } else { "FAIL" },
            format!("amdhip64_7.dll, runtime={ver}"),
        );
        row(
            "Physical RAM",
            if free >= header.map_or(1, |h| h.cold_bank_bytes() as u64) {
                "PASS"
            } else {
                "WARN"
            },
            format!(
                "{:.2} GiB free / {:.2} GiB",
                free as f64 / GIB,
                total as f64 / GIB
            ),
        );
        row(
            "C: repack",
            if disk >= 42_949_672_960 { "PASS" } else { "WARN" },
            format!("{:.2} GiB free", disk as f64 / GIB),
        );
        row(
            "VirtualLock",
            if state == "enabled" { "PASS" } else { "WARN" },
            format!("SeIncreaseQuotaPrivilege={state}, full lock untested"),
        );
        if state != "enabled" {
            println!("      For a larger working set try an elevated shell and verify the actual lock at load.");
        }
    }
    println!(
        "[measured] doctor_ms={:.2}",
        t.elapsed().as_secs_f64() * 1000.
    );
    if failed {
        return Err("doctor detected incompatibility".into());
    }
    Ok(())
}
