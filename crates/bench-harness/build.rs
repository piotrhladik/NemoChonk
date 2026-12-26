use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=hip/kernels.hip");
    println!("cargo:rerun-if-changed=hip/kernels.h");

    let hip_path = env::var("HIP_PATH")
        .unwrap_or_else(|_| r"C:\Program Files\AMD\ROCm\7.1\".to_string());
    let hip_root = PathBuf::from(&hip_path);
    let hipcc = hip_root.join("bin").join("hipcc.exe");
    let hip_lib = hip_root.join("lib");

    assert!(
        hipcc.exists(),
        "hipcc.exe not found at {}",
        hipcc.display()
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let dll_path = out_dir.join("nc_hip_kernels.dll");
    let lib_path = out_dir.join("nc_hip_kernels.lib");
    let src_path = PathBuf::from("hip").join("kernels.hip");

    let hip_tmp = out_dir.join("hip_tmp");
    let _ = std::fs::create_dir_all(&hip_tmp);

    let status = Command::new(&hipcc)
        .env("TMP", &hip_tmp)
        .env("TEMP", &hip_tmp)
        .env("TMPDIR", &hip_tmp)
        .args([
            "-O3",
            "--offload-arch=gfx1100",
            "-std=c++17",
            "-DNC_HIP_BUILD_DLL",
            "-shared",
            "-Xlinker",
        ])
        .arg(format!("/IMPLIB:{}", lib_path.display()))
        .arg(&src_path)
        .arg("-o")
        .arg(&dll_path)
        .status()
        .expect("failed to invoke hipcc.exe");

    assert!(status.success(), "hipcc DLL build failed: {status}");

    if let Some(target_dir) = out_dir.ancestors().nth(3) {
        let _ = std::fs::copy(&dll_path, target_dir.join("nc_hip_kernels.dll"));
        let deps_dir = target_dir.join("deps");
        if deps_dir.exists() {
            let _ = std::fs::copy(&dll_path, deps_dir.join("nc_hip_kernels.dll"));
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=nc_hip_kernels");
    println!("cargo:rustc-link-search=native={}", hip_lib.display());
}
