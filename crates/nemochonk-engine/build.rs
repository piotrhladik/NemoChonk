use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_hipcc() -> PathBuf {
    if let Ok(hip_path) = env::var("HIP_PATH") {
        let exe = if cfg!(windows) { "hipcc.exe" } else { "hipcc" };
        let cand = PathBuf::from(&hip_path).join("bin").join(exe);
        if cand.exists() {
            return cand;
        }
    }
    #[cfg(windows)]
    {
        for ver in ["7.1", "6.4", "6.2", "6.1", "5.7"] {
            let cand = PathBuf::from(format!(r"C:\Program Files\AMD\ROCm\{ver}\bin\hipcc.exe"));
            if cand.exists() {
                return cand;
            }
        }
        PathBuf::from("hipcc.exe")
    }
    #[cfg(not(windows))]
    {
        let cand = PathBuf::from("/opt/rocm/bin/hipcc");
        if cand.exists() {
            return cand;
        }
        PathBuf::from("hipcc")
    }
}

fn find_rocm_bin() -> Option<PathBuf> {
    if let Ok(hip_path) = env::var("HIP_PATH") {
        let p = PathBuf::from(hip_path).join("bin");
        if p.exists() {
            return Some(p);
        }
    }
    #[cfg(windows)]
    {
        for ver in ["7.1", "6.4", "6.2", "6.1", "5.7"] {
            let p = PathBuf::from(format!(r"C:\Program Files\AMD\ROCm\{ver}\bin"));
            if p.exists() {
                return Some(p);
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        let p = PathBuf::from("/opt/rocm/lib");
        if p.exists() {
            Some(p)
        } else {
            None
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let profile_dir = out_dir.ancestors().nth(3).unwrap().to_path_buf();

    let hip_src = manifest_dir.join("hip").join("engine_kernels.hip");
    let hip_hdr = manifest_dir.join("hip").join("engine_kernels.h");
    println!("cargo:rerun-if-changed={}", hip_src.display());
    println!("cargo:rerun-if-changed=hip/hybrid.hip");
    println!("cargo:rerun-if-changed=hip/stream_prefill.hip");
    println!("cargo:rerun-if-changed=hip/window_dense.hip");
    println!("cargo:rerun-if-changed=hip/pair_prefill.hip");
    println!("cargo:rerun-if-changed={}", hip_hdr.display());
    println!("cargo:rerun-if-env-changed=NCE_OFFLOAD_ARCHES");
    println!("cargo:rerun-if-env-changed=HIP_PLATFORM");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");

    let tmp_dir = out_dir.join("hip_tmp");
    fs::create_dir_all(&tmp_dir).unwrap();

    let hipcc = find_hipcc();
    let lib_filename = if cfg!(windows) {
        "nc_engine_kernels.dll"
    } else {
        "libnc_engine_kernels.so"
    };
    let dll_path = out_dir.join(lib_filename);
    let lib_path = out_dir.join("nc_engine_kernels.lib");

    let is_nvidia = env::var("HIP_PLATFORM")
        .map(|v| v.eq_ignore_ascii_case("nvidia"))
        .unwrap_or(false);
    let mut cmd = Command::new(&hipcc);
    cmd.arg("-O3");
    if is_nvidia {
        let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
        cmd.arg(format!("--gpu-architecture={cuda_arch}"))
            .arg("-D__HIP_PLATFORM_NVIDIA__");
    } else {
        let arches = env::var("NCE_OFFLOAD_ARCHES").unwrap_or_else(|_| "gfx1100".to_string());
        for arch in arches.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            cmd.arg(format!("--offload-arch={arch}"));
        }
    }
    cmd.arg("-std=c++17")
        .arg("-DNC_ENG_BUILD_DLL")
        .arg("-shared");
    if !cfg!(windows) {
        cmd.arg("-fPIC");
    }
    cmd.arg(&hip_src).arg("-o").arg(&dll_path);
    if cfg!(windows) {
        cmd.arg(format!("-Wl,/implib:{}", lib_path.display()));
    }
    cmd.env("TMP", &tmp_dir)
        .env("TEMP", &tmp_dir)
        .env("TMPDIR", &tmp_dir);

    let status = cmd.status().expect("failed to execute hipcc");
    assert!(status.success(), "hipcc failed for engine_kernels.hip");

    let _ = fs::copy(&dll_path, profile_dir.join(lib_filename));
    let _ = fs::copy(&dll_path, profile_dir.join("deps").join(lib_filename));
    if cfg!(windows) {
        if let Some(bin_dir) = find_rocm_bin() {
            for dll in ["amdhip64_7.dll", "amd_comgr_3.dll"] {
                let src = bin_dir.join(dll);
                if src.exists() {
                    let dst = profile_dir.join(dll);
                    if !dst.exists() {
                        let _ = fs::copy(&src, &dst);
                    }
                    let deps_dst = profile_dir.join("deps").join(dll);
                    if Path::new(&profile_dir.join("deps")).exists() && !deps_dst.exists() {
                        let _ = fs::copy(&src, &deps_dst);
                    }
                }
            }
        }
    } else if let Some(lib_dir) = find_rocm_bin() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=nc_engine_kernels");
}
