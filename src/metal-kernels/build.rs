use std::path::PathBuf;
use std::process::Command;
use std::{env, str};
const METAL_SOURCES: [&str; 29] = [
    "copy_blocks",
    "pagedattention",
    "reshape_and_cache",
    "prefill_paged_attn",
    "mask",
    "update_scales",
    "fused_rope",
    "fp8_matmul",
    "fp8_moe_gemm",
    "wna16_moe_gemm",
    "gdn",
    "qwen4",
    "dflash",
    "gguf_mm8",
    "gguf_rows",
    "vocab_topk",
    "sampling",
    "moe_gemm",
    "moe_gguf",
    "mxfp4",
    "nvfp4",
    "gptoss_swiglu",
    "flash_attention",
    "mlx_nvfp4_utils",
    "silu_and_mul",
    "cast_transpose",
    "norm",
    "neutrino2",
    "deepseek41",
];

enum Platform {
    MacOS,
    Ios,
}

impl Platform {
    fn sdk(&self) -> &str {
        match self {
            Platform::MacOS => "macosx",
            Platform::Ios => "iphoneos",
        }
    }
}

fn compile(platform: Platform) -> Result<(), String> {
    let current_dir = env::current_dir().expect("Failed to get current directory");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").map_err(|_| "OUT_DIR not set")?);
    let working_directory = out_dir.to_string_lossy().to_string();
    let sources = current_dir.join("src");

    // Compile metal to air
    let mut compile_air_cmd = Command::new("xcrun");
    compile_air_cmd
        .arg("--sdk")
        .arg(platform.sdk())
        .arg("metal")
        .arg(format!("-working-directory={working_directory}"))
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-O3")
        .arg("-c")
        .arg("-w");
    for metal_file in METAL_SOURCES {
        compile_air_cmd.arg(sources.join(format!("{metal_file}.metal")));
    }
    let status = compile_air_cmd
        .status()
        .expect("Failed to compile Metal sources");
    assert!(status.success(), "Compiling metal -> air failed: {status}");

    // Compile air to metallib
    let lib_name = match platform {
        Platform::MacOS => "paged_attention.metallib",
        Platform::Ios => "paged_attention_ios.metallib",
    };
    let metallib = out_dir.join(lib_name);
    let mut compile_metallib_cmd = Command::new("xcrun");
    compile_metallib_cmd.arg("metal").arg("-o").arg(&metallib);

    for metal_file in METAL_SOURCES {
        compile_metallib_cmd.arg(out_dir.join(format!("{metal_file}.air")));
    }
    // compile_metallib_cmd.arg(out_dir.join("metal_dtype.air"));

    let mut child = compile_metallib_cmd
        .spawn()
        .expect("Failed to compile air -> metallib");

    match child.try_wait() {
        Ok(Some(status)) => {
            if !status.success() {
                panic!("Compiling air -> metallib failed. Exit with status: {status}")
            }
        }
        Ok(None) => {
            let status = child
                .wait()
                .expect("Compiling air -> metallib failed while waiting for result");
            if !status.success() {
                panic!("Compiling air -> metallib failed. Exit with status: {status}")
            }
        }
        Err(e) => panic!("Compiling air -> metallib failed: {e:?}"),
    }

    Ok(())
}

// Share the Metal codebooks with the Arm CPU kernels. Rust checks each
// table length at compile time, including when a codebook changes.
fn generate_iq_tables() {
    let source = include_str!("src/gguf_utils.metal");
    let mut tables = String::new();
    for (name, ty, n) in [
        ("ksigns_iq2xs", "u8", 128),
        ("iq2xxs_grid", "u64", 256),
        ("iq2xs_grid", "u64", 512),
        ("iq2s_grid", "u64", 1024),
        ("iq3xxs_grid", "u32", 256),
        ("iq3s_grid", "u32", 512),
    ] {
        let (_, rest) = source
            .split_once(&format!(" {name}[{n}] = {{"))
            .expect(name);
        let (values, _) = rest.split_once('}').expect(name);
        let values = values.replace("ULL", "").replace('U', "");
        let name = name.to_ascii_uppercase();
        tables.push_str(&format!("static {name}: [{ty}; {n}] = [{values}];\n"));
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("iq_tables.rs"), tables).unwrap();
}

fn main() -> Result<(), String> {
    for src in METAL_SOURCES {
        println!("cargo::rerun-if-changed=src/{src}.metal");
    }
    println!("cargo::rerun-if-changed=src/metal_dtype.metal");
    println!("cargo::rerun-if-changed=src/gguf_utils.metal");
    println!("cargo::rerun-if-changed=build.rs");

    generate_iq_tables();
    compile(Platform::MacOS)?;
    compile(Platform::Ios)?;

    Ok(())
}
