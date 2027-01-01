use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=ocakd.manifest");
    // Windows' segment heap for `ocakd`: with the default heap, MiniCPM-o's voice gets slower with every reply.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("ocakd.manifest");
        println!("cargo:rustc-link-arg-bin=ocakd=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-bin=ocakd=/MANIFESTINPUT:{}", manifest.display());
    }
}
