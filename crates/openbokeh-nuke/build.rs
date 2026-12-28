//! Compiles the Nuke side of the node. Without `NUKE_SOURCE_PATH` only the C interface is built, which is
//! enough to test the renderer outside Nuke.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=NUKE_SOURCE_PATH");
    println!("cargo:rerun-if-changed=cpp");
    let Ok(nuke) = std::env::var("NUKE_SOURCE_PATH") else {
        return;
    };
    let nuke = PathBuf::from(nuke);
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let mac = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    let mut build = cc::Build::new();
    if !mac {
        // Foundry's own compiler for Linux: newer Clang versions refuse a line in the headers of Nuke 15.0.
        build.compiler("g++");
    }
    build
        .cpp(true)
        .std("c++17")
        .include("cpp")
        .flag("-isystem")
        .flag(nuke.join("include"))
        .define("GLEW_NO_GLU", None)
        .define("_USE_MATH_DEFINES", None)
        .file("cpp/node.cpp")
        .cargo_metadata(false)
        .compile("openbokeh_node");
    println!("cargo:rustc-link-search=native={}", out.display());
    // Nuke finds the node through a static initialiser that nothing refers to, so keep the whole archive.
    println!("cargo:rustc-link-lib=static:+whole-archive=openbokeh_node");
    println!("cargo:rustc-link-search=native={}", nuke.display());
    println!("cargo:rustc-link-lib=dylib=DDImage");
    // The C++ library that Nuke itself uses on this system.
    println!("cargo:rustc-link-lib=dylib={}", if mac { "c++" } else { "stdc++" });
    if mac {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/openBokeh.dylib");
    }
}
