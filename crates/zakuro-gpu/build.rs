//! builds the second panel's lease code (drm_lease/, C on dslease) on ARM Linux w/ the Vulkan presenter,
//! when pkg-config finds wayland-client and libdrm, w/o them the second display isn't offered

use std::path::{Path, PathBuf};
use std::process::Command;

const PACKAGES: [&str; 2] = ["wayland-client", "libdrm"];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(drm_lease)");
    // just for ARM handhelds, on any other Linux zakuro would need two more libraries only to start
    let target = |what: &str| std::env::var(format!("CARGO_CFG_TARGET_{what}")).unwrap_or_default();
    let handheld = target("OS") == "linux" && target("ARCH") == "aarch64";
    if !handheld || std::env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    let folder = Path::new("drm_lease");
    println!("cargo:rerun-if-changed=drm_lease");
    let (mut include_dirs, libs) = match packages() {
        Ok(found) => found,
        Err(missing) => {
            println!("cargo:warning=the second display is left out, {missing}");
            return;
        }
    };
    let dslease = folder.join("dslease");
    include_dirs.extend([dslease.join("include"), dslease.join("protocol")]);
    let mut build = cc::Build::new();
    build.std("gnu11").warnings(false).includes(&include_dirs);
    build.file(folder.join("drm_lease.c")).file(dslease.join("protocol/drm-lease-v1-protocol.c"));
    for source in ["dsl_kms.c", "dsl_lease.c", "dsl_rotate.c", "dsl_touch.c", "dsl_touch_thread.c"] {
        build.file(dslease.join("src").join(source));
    }
    build.compile("drm_lease");
    for lib in libs {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-cfg=drm_lease");
}

/// the include folders and libraries wayland-client's and libdrm's pkg-config files name
fn packages() -> Result<(Vec<PathBuf>, Vec<String>), String> {
    let mut dirs = Vec::new();
    let mut libs = Vec::new();
    for package in PACKAGES {
        let output = Command::new("pkg-config")
            .args(["--cflags-only-I", "--libs-only-l", package])
            .output()
            .map_err(|error| format!("pkg-config could not run: {error}"))?;
        if !output.status.success() {
            return Err(format!("pkg-config finds no {package}"));
        }
        for flag in String::from_utf8_lossy(&output.stdout).split_whitespace() {
            if let Some(dir) = flag.strip_prefix("-I") {
                dirs.push(PathBuf::from(dir));
            } else if let Some(lib) = flag.strip_prefix("-l") {
                libs.push(lib.to_owned());
            }
        }
    }
    Ok((dirs, libs))
}
