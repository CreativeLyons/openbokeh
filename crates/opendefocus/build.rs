//! Translates the WGSL shaders to C++ for rendering on a CPU, so both devices run the same source.
//!
//! naga writes the shaders as Metal code, which is close to C++. A few text edits and `src/runners/cpu/shim.h` cover
//! the rest. Each entry point becomes a function that runs a row of workgroups.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a failed step has to stop the build"
)]
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use naga::back::{PipelineConstants, msl, pipeline_constants::process_overrides};
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use regex::{Captures, Regex};

/// Slots for each bind group: binding `b` of group `g` is number `g * GROUP_SLOTS + b`. Matches `kernels.rs`.
const GROUP_SLOTS: u32 = 20;
/// Slot for the sizes that naga reads array lengths from. Above every binding of the shaders.
const SIZES_SLOT: u8 = 60;
/// Entry points without variants, by shader file.
const PLAIN_KERNELS: [(&str, &[&str]); 8] = [
    ("adaptive_classifier", &["classify", "propagate"]),
    (
        "adaptive_prepare",
        &[
            "initialize",
            "jump_flood",
            "compose_layers",
            "compose_beside",
            "scout_spans",
            "split_pixels",
        ],
    ),
    (
        "adaptive_pyramid",
        &["reduce_layers", "pack_layers", "spread_even"],
    ),
    (
        "adaptive_integral_tree",
        &["build_tree_level", "build_rise_level"],
    ),
    ("adaptive_preview", &["main"]),
    (
        "adaptive_post",
        &["downsample", "upsample_accumulate", "composite", "aberrate"],
    ),
    ("adaptive_convolution", &["adaptive_stream_compact"]),
    ("dot_grid", &["dot_grid"]),
];
/// Constants that select a gather variant, in the bit order of `variant_key` in `kernels.rs`. The lens flags are left
/// out: without `LENS_SPECIALIZED` the shader reads them from the uniform, and there are too many combinations.
const VARIANT_CONSTANTS: [&str; 4] = [
    "PLAIN_CIRCLE",
    "FUSED_CAPPED_CIRCLE",
    "ECLIPSED",
    "STREAMED",
];

/// One function to compile.
struct Kernel {
    /// Shader file without its extension.
    file: &'static str,
    /// Entry point.
    entry: &'static str,
    /// Bits of the `VARIANT_CONSTANTS` that are on.
    key: u8,
}

impl Kernel {
    /// Whether neighbouring pixels walk the trees together.
    fn has_packets(&self) -> bool {
        ["adaptive_far_occlusion", "adaptive_convolution_high"].contains(&self.entry)
    }

    /// Whether it gathers every second pixel first; see sparse.h. What the far pass of an eclipsed gather leaves is no
    /// picture that could be blended.
    fn gathers_sparsely(&self) -> bool {
        self.has_packets() && self.key & 4 == 0
    }

    /// Whether it guesses what lies behind every second pixel first; see sparse_fill.h.
    fn fills_sparsely(&self) -> bool {
        self.entry == "compose_layers"
    }

    /// Whether the sources of a disc with lens effects can write their shapes for it; see spans.h.
    fn has_spans(&self) -> bool {
        self.has_packets() && self.key == 0
    }

    /// Whether it runs in two steps, every second pixel first.
    fn is_sparse(&self) -> bool {
        self.gathers_sparsely() || self.fills_sparsely()
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/kernel/shaders");
    println!("cargo:rerun-if-changed=src/runners/cpu/shim.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/image_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/colour_texels.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/coma_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/lens.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/lens_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/channel_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/potential_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/bin_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/plain_bin_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/bins.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/alike_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/occupied_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/local_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/fill_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/flood.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/strip_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/blend_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/scout_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/plane_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/line_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/survey_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/scrap_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/fused_bins.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/fused_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/fused_lens_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/hidden_packets.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/veil.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/spans.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/lens_table.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/merge_sources.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/spans_near.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/spans_far.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/sparse.h");
    println!("cargo:rerun-if-changed=src/runners/cpu/sparse_fill.h");
    let set = |name: &str| std::env::var(name).unwrap_or_default();
    if std::env::var_os("CARGO_FEATURE_CPU").is_none() || set("CARGO_CFG_TARGET_ARCH") == "wasm32" {
        return;
    }
    let out = PathBuf::from(set("OUT_DIR"));
    let mut kernels = Vec::new();
    for (file, entries) in PLAIN_KERNELS {
        kernels.extend(entries.iter().map(|entry| Kernel {
            file,
            entry,
            key: 0,
        }));
    }
    let gathers: [(&str, &[u8]); 4] = [
        ("adaptive_convolution_high", &[0, 1, 3, 4, 5, 7]),
        ("adaptive_far_occlusion", &[0, 1, 3, 4, 5, 7]),
        ("adaptive_convolution_sampled", &[0, 1, 3, 4, 5, 7]),
        ("adaptive_convolution_stream_high", &[8, 12]),
    ];
    for (entry, keys) in gathers {
        kernels.extend(keys.iter().map(|&key| Kernel {
            file: "adaptive_convolution",
            entry,
            key,
        }));
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .include("src/runners/cpu")
        .opt_level(3)
        .debug(false)
        .warnings(false)
        .flag("-w")
        .flag("-fno-math-errno")
        .flag("-fno-trapping-math")
        // Round a * b before adding c. In one step, values that are equal on a GPU can differ by a hair here, which
        // flips choices between them; every processor also gives the same picture this way. It costs about 2%.
        .flag("-ffp-contract=off")
        .flag("-fno-strict-aliasing");
    // Processors from about 2013 on, which is also what Nuke 16 needs on Intel and AMD.
    match (
        set("CARGO_CFG_TARGET_ARCH").as_str(),
        set("CARGO_CFG_TARGET_OS").as_str(),
    ) {
        ("aarch64", "macos") => build.flag("-mcpu=apple-m1"),
        ("x86_64", _) => build
            .flag("-mavx2")
            .flag("-mfma")
            .flag("-mf16c")
            .flag("-mpopcnt"),
        _ => &mut build,
    };

    let mut table = String::from("unsafe extern \"C\" {\n");
    let mut rows = String::new();
    let mut sources = Vec::new();
    for (index, kernel) in kernels.iter().enumerate() {
        let name = format!("openbokeh_kernel_{index}");
        let spans = if kernel.has_spans() {
            writeln!(
                table,
                "    fn {name}_spans(bindings: *const Binding, from: u32, to: u32, y: u32, z: u32);\n    fn {name}_knows(bindings: *const Binding, worth: bool) -> bool;\n    fn {name}_open(bindings: *const Binding);\n    fn {name}_close(bindings: *const Binding);"
            )
            .expect("text");
            format!("Some(Spans {{ run: {name}_spans, knows: {name}_knows, open: {name}_open, close: {name}_close }})")
        } else {
            "None".to_string()
        };
        sources.push((
            format!("{}_{}", kernel.entry, kernel.key),
            translate(kernel, &name),
        ));
        let steps = if kernel.is_sparse() {
            vec![format!("{name}_first"), format!("{name}_rest")]
        } else {
            vec![name]
        };
        for step in &steps {
            writeln!(
                table,
                "    fn {step}(bindings: *const Binding, from: u32, to: u32, y: u32, z: u32);"
            )
            .expect("text");
        }
        writeln!(
            rows,
            "    Kernel {{ entry: \"{}\", key: {}, steps: &[{}], spans: {spans} }},",
            kernel.entry,
            kernel.key,
            steps.join(", ")
        )
        .expect("text");
    }
    write!(table, "}}\n/// Every compiled entry point and variant.\nstatic KERNELS: &[Kernel] = &[\n{rows}];\n").expect("text");
    write_if_changed(&out.join("kernels.rs"), &table);
    compile(&build, &sources, &out);
}

/// Compiles the C++ `sources` (name and text) into the library `openbokeh_cpu`. An object whose source, headers and
/// compiler are the same as before is used again: the large gather kernels take half a minute, and most changes are in
/// another shader. The objects are kept in `out`, or in the folder that `OPENBOKEH_KERNEL_CACHE` names, which any number
/// of builds may share.
fn compile(build: &cc::Build, sources: &[(String, String)], out: &Path) {
    let shared = std::env::var_os("OPENBOKEH_KERNEL_CACHE").map(PathBuf::from);
    let kept = shared.clone().unwrap_or_else(|| out.join("kernels"));
    std::fs::create_dir_all(&kept).expect("the folder for the objects is writable");
    let compiler = compiler_identity(build);
    let objects: Vec<PathBuf> = sources
        .iter()
        .map(|(name, text)| kept.join(format!("{name}-{}.o", object_key(text, &compiler))))
        .collect();
    let missing: Vec<usize> = (0..sources.len())
        .filter(|&index| !objects[index].exists())
        .collect();
    // One compiler for each core that cargo leaves to this script: `cc` by itself runs one after another.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|jobs| jobs.parse().ok())
        .unwrap_or(1);
    std::thread::scope(|scope| {
        for _ in 0..missing.len().min(jobs) {
            scope.spawn(|| {
                while let Some(&index) =
                    missing.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    let (name, text) = &sources[index];
                    let path = out.join(format!("{name}.cpp"));
                    write_if_changed(&path, text);
                    let made = build.clone().file(path).compile_intermediates();
                    // Renamed in one step, so a build beside this one never sees half a file.
                    let part = kept.join(format!("{name}.{}.part", std::process::id()));
                    std::fs::copy(&made[0], &part).expect("the object can be copied");
                    std::fs::rename(&part, &objects[index]).expect("the object can be renamed");
                }
            });
        }
    });
    if shared.is_none() {
        for entry in std::fs::read_dir(&kept)
            .expect("the folder exists")
            .flatten()
        {
            if !objects.contains(&entry.path()) {
                // An object that no kernel uses any more. If it stays, it only takes space.
                std::fs::remove_file(entry.path()).ok();
            }
        }
    }
    let mut library = build.clone();
    for object in &objects {
        library.object(object);
    }
    library.compile("openbokeh_cpu");
}

/// Returns everything about the compiler that changes what it writes: its version, its flags and the system headers.
fn compiler_identity(build: &cc::Build) -> String {
    let compiler = build.get_compiler();
    let version = compiler
        .to_command()
        .arg("--version")
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
        .unwrap_or_default();
    let sdk =
        ["SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "TARGET"].map(|name| std::env::var(name).ok());
    format!(
        "{:?} {:?} {version} {sdk:?}",
        compiler.path(),
        compiler.args()
    )
}

/// Returns the name an object is kept under: a hash of its C++ `text`, of every header of this crate that it includes,
/// directly or through another one, and of the `compiler`.
fn object_key(text: &str, compiler: &str) -> String {
    let include = Regex::new("#include \"([^\"]+)\"").expect("pattern is valid");
    let mut headers: Vec<String> = Vec::new();
    let mut open = vec![text.to_string()];
    let mut all = format!("{compiler}\n{text}");
    while let Some(source) = open.pop() {
        for found in include.captures_iter(&source) {
            let header = found[1].to_string();
            if headers.contains(&header) {
                continue;
            }
            let content = std::fs::read_to_string(format!("src/runners/cpu/{header}"))
                .expect("an included header is in src/runners/cpu");
            write!(all, "\n{header}\n{content}").expect("text");
            headers.push(header);
            open.push(content);
        }
    }
    // FNV-1a over 128 bits: the same on every computer and in every version of Rust, unlike the hash of the standard library.
    let hash = all
        .bytes()
        .fold(0x6c62272e07bb014262b821756295c58d_u128, |hash, byte| {
            (hash ^ u128::from(byte)).wrapping_mul(0x0000000001000000000000000000013b)
        });
    format!("{hash:032x}")
}

/// Returns the number that a kernel knows a binding by.
fn slot_of(binding: naga::ResourceBinding) -> u32 {
    assert!(binding.binding < GROUP_SLOTS, "GROUP_SLOTS is too small");
    binding.group * GROUP_SLOTS + binding.binding
}

/// Writes `text` unless the file already holds it.
fn write_if_changed(path: &Path, text: &str) {
    if std::fs::read_to_string(path).ok().as_deref() != Some(text) {
        std::fs::write(path, text).expect("OUT_DIR is writable");
    }
}

/// Returns the C++ of one entry point, with a function `name` that runs a row of its workgroups.
fn translate(kernel: &Kernel, name: &str) -> String {
    let read = |file: &str| {
        std::fs::read_to_string(format!("src/kernel/shaders/{file}.wgsl")).expect("shader exists")
    };
    let mut source = read(kernel.file);
    if kernel.file == "adaptive_convolution" {
        source += &read("adaptive_image_tile");
    }
    if kernel.file == "dot_grid" {
        source = read("adaptive_convolution") + &read("adaptive_image_tile") + &source;
    }
    let module = naga::front::wgsl::parse_str(&source).expect("shader parses");
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("shader is valid");
    let constants: PipelineConstants = VARIANT_CONSTANTS
        .iter()
        .enumerate()
        .filter(|_| !module.overrides.is_empty())
        .map(|(bit, constant)| ((*constant).to_string(), f64::from(kernel.key >> bit & 1)))
        .collect();
    let stage = (naga::ShaderStage::Compute, kernel.entry);
    let (module, info) =
        process_overrides(&module, &info, Some(stage), &constants).expect("constants apply");

    let mut resources = msl::EntryPointResources {
        sizes_buffer: Some(SIZES_SLOT),
        ..Default::default()
    };
    for (_, global) in module.global_variables.iter() {
        if let Some(binding) = global.binding {
            let slot = Some(slot_of(binding) as u8);
            let mut target = msl::BindTarget {
                mutable: true,
                ..Default::default()
            };
            match module.types[global.ty].inner {
                naga::TypeInner::Image { .. } => target.texture = slot,
                naga::TypeInner::Sampler { .. } => {
                    target.sampler = slot.map(msl::BindSamplerTarget::Resource);
                }
                _ => target.buffer = slot,
            }
            resources.resources.insert(binding, target);
        }
    }
    // The checks wgpu asks for on a GPU, so a read outside a buffer gives zero there and here.
    let checked = BoundsCheckPolicy::ReadZeroSkipWrite;
    let options = msl::Options {
        lang_version: (2, 4),
        per_entry_point_map: [(kernel.entry.to_string(), resources)].into(),
        fake_missing_bindings: false,
        bounds_check_policies: BoundsCheckPolicies {
            index: checked,
            buffer: checked,
            image_load: checked,
            binding_array: BoundsCheckPolicy::Unchecked,
        },
        force_loop_bounding: false,
        ..Default::default()
    };
    let pipeline = msl::PipelineOptions {
        entry_point: Some((stage.0, stage.1.to_string())),
        ..Default::default()
    };
    let (metal, _) =
        msl::write_string(&module, &info, &options, &pipeline).expect("shader translates");
    // Neighbouring pixels walk the trees together; see packets.h, image_packets.h, lens_packets.h,
    // occupied_packets.h, local_packets.h, fill_packets.h and hidden_packets.h.
    let packets = kernel.has_packets();
    let call = wrapper(&metal, &module, kernel, name);
    let mut text = as_cpp(&metal);
    if packets {
        text = if kernel.key & 1 != 0 {
            let text = with_packets(&text, &module, &["circle_tree"], &["packets.h"]);
            if kernel.entry == "adaptive_far_occlusion" {
                text
            } else {
                let text = with_packed(&text, "metal::float2 near_alike", "alike_packets.h");
                with_packed(&text, "void near_disc_bins", "plain_bin_packets.h")
            }
        } else {
            let headers = ["lens.h", "image_packets.h", "lens_packets.h"];
            let text = with_packets(&text, &module, &["circle_tree", "image_tree"], &headers);
            let text = with_packets(&text, &module, &["disk_tree"], &["channel_packets.h"]);
            // The far occlusion has no foreground to normalise.
            if kernel.entry == "adaptive_far_occlusion" {
                text
            } else {
                let text = with_packets(
                    &text,
                    &module,
                    &["potential_tree"],
                    &["potential_packets.h"],
                );
                let text = with_packed(&text, "bool occupied_within", "occupied_packets.h");
                let text = with_packed(&text, "metal::float2 near_alike", "alike_packets.h");
                let text = with_packed(&text, "void near_disc_bins", "bin_packets.h");
                with_packed(&text, "LocalIntegral integrate_local", "local_packets.h")
            }
        };
        if kernel.entry == "adaptive_far_occlusion" {
            text = with_fill_packets(&text, kernel.key & 1 != 0);
        }
        if kernel.has_spans() {
            let side = if kernel.entry == "adaptive_far_occlusion" { "far" } else { "near" };
            write!(text, "\n#include \"merge_sources.h\"\n#include \"spans.h\"\n#include \"lens_table.h\"\n#include \"spans_{side}.h\"\n").expect("text");
        }
    }
    // What lies behind the foreground, with each seed, strip and scout worked out only where it counts.
    if kernel.entry == "compose_layers" {
        text = with_packed(&text, "metal::float4 strip_color", "strip_packets.h");
        text = with_packed(
            &text,
            "Continuation blended_continuation",
            "blend_packets.h",
        );
        text = with_packed(&text, "metal::float4 line_steps", "line_packets.h");
        text = with_packed(&text, "float seen_behind_edge", "survey_packets.h");
        text = with_packed(&text, "float scrap_blur", "scrap_packets.h");
    }
    if ["compose_layers", "scout_spans"].contains(&kernel.entry) {
        text = with_packed(&text, "SpanPlane span_plane", "plane_packets.h");
    }
    if ["compose_layers", "compose_beside"].contains(&kernel.entry) {
        text = with_packed(&text, "float scouted", "scout_packets.h");
    }
    format!(
        "// {}.wgsl, {}, variant {}. Written by build.rs.\n#include \"shim.h\"\nnamespace {{\n{text}\n}}\n{call}",
        kernel.file, kernel.entry, kernel.key,
    )
}

/// Returns the C++ `text` with `headers` after the functions `walks`, whose place they take.
fn with_packets(text: &str, module: &naga::Module, walks: &[&str], headers: &[&str]) -> String {
    let mut text = text.to_string();
    let mut end = 0;
    for walk in walks {
        let signature = format!("LensIntegral {walk}(");
        let start = text.find(&signature).expect("the shader has the walk");
        text.replace_range(
            start..start + signature.len(),
            &format!("LensIntegral {walk}_one("),
        );
        end = end.max(start + text[start..].find("\n}\n").expect("function ends") + 3);
    }
    let mut sizes = String::new();
    for (handle, global) in module.global_variables.iter() {
        let name = global.name.as_deref().unwrap_or_default();
        if ["near_nodes", "far_nodes"].contains(&name) {
            writeln!(
                sizes,
                "#define BYTES_{name}(sizes) (sizes).size{}",
                handle.index()
            )
            .expect("text");
        }
    }
    for header in headers {
        writeln!(sizes, "#include \"{header}\"").expect("text");
    }
    text.insert_str(end, &sizes);
    text
}

/// Returns the C++ `text` with `header` after the function that starts with `signature`, whose place it takes.
fn with_packed(text: &str, signature: &str, header: &str) -> String {
    let mut text = text.to_string();
    let start = text
        .find(&format!("{signature}("))
        .expect("the shader has the function");
    text.insert_str(start + signature.len(), "_one");
    let end = start + text[start..].find("\n}\n").expect("function ends") + 3;
    text.insert_str(end, &format!("#include \"{header}\"\n"));
    text
}

/// Returns the C++ `text` with `fill_packets.h` and `hidden_packets.h` after the function `far_fill`, whose place they
/// take, as well as those of `far_occlusion_from_fill` and `far_walk`. Kernels of `plain` discs have their own walk.
fn with_fill_packets(text: &str, plain: bool) -> String {
    let mut text = text.to_string();
    let mut rename = |function: &str| {
        let start = text.find(function).expect("the shader has the function") + function.len() - 1;
        text.insert_str(start, "_one");
        start
    };
    rename("FarOcclusion far_occlusion_from_fill(");
    rename("FarWalk far_walk(");
    let start = rename(" far_fill(");
    let end = start + text[start..].find("\n}\n").expect("function ends") + 3;
    let plain = if plain { "#define PLAIN_PACKETS\n" } else { "" };
    text.insert_str(
        end,
        &format!("{plain}#include \"fill_packets.h\"\n#include \"hidden_packets.h\"\n"),
    );
    text
}

/// Turns naga's Metal code into C++ that `shim.h` can compile.
fn as_cpp(metal: &str) -> String {
    let edits = [
        (r"#include .*\n", ""),
        (r"\[\[.*?\]\]", ""),
        (r"metal::(bool[234])\(", "metal::mkb<metal::$1>("),
        (
            r"metal::((?:float|int|uint)[234])\(",
            "metal::mk<metal::$1>(",
        ),
        (
            r"static_cast<(metal::\w+|float|int|uint|bool)>\(",
            "metal::cv<$1>(",
        ),
        (r"as_type<([\w:]+)>\(", "metal::as<$1>("),
        // An array whose length is only known when it is bound.
        (
            r"typedef ([\w:]+) (\w+)\[1\];",
            "struct $2 { AI $1 &operator[](size_t i) const { return (($1 *)this)[i]; } };",
        ),
    ];
    let mut text = metal.to_string();
    for (pattern, with) in edits {
        text = Regex::new(pattern)
            .expect("pattern is valid")
            .replace_all(&text, with)
            .into_owned();
    }
    // Metal reads 1.0 as a float, C++ as a double.
    let number = Regex::new(r"(^|[^\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)([^\w.]|$)")
        .expect("pattern is valid");
    // Numbers next to each other share the character between them, so go twice.
    for _ in 0..2 {
        text = number
            .replace_all(&text, |m: &Captures<'_>| {
                format!("{}{}f{}", &m[1], &m[2], &m[3])
            })
            .into_owned();
    }
    text
}

/// Returns the argument for the shader's variable `input`, by the names that naga gives. It numbers a name that it uses twice.
fn input_of<'a>(by_name: &'a std::collections::HashMap<String, String>, input: &str) -> &'a str {
    by_name
        .iter()
        .find(|(name, _)| {
            name.trim_end_matches(|c: char| c.is_ascii_digit())
                .trim_end_matches('_')
                == input
        })
        .unwrap_or_else(|| panic!("no input {input}"))
        .1
}

/// Returns the C function that runs workgroups `from` to `to` of row `y`, `z` with the bindings by number, or the two
/// functions of a kernel that works out every second pixel first. A kernel with packets collects the pixels of the next
/// rows of invocations for packets.h first.
fn wrapper(metal: &str, module: &naga::Module, kernel: &Kernel, name: &str) -> String {
    let entry = kernel.entry;
    let point = module
        .entry_points
        .iter()
        .find(|point| point.name == entry)
        .expect("entry point exists");
    let [sx, sy, sz] = point.workgroup_size;
    let start = metal
        .find("kernel void ")
        .expect("naga writes an entry point");
    let signature = &metal[start..];
    let signature = &signature[..signature.find(") {").expect("signature ends")];
    let (function, parameters) = signature["kernel void ".len()..]
        .split_once('(')
        .expect("signature has parameters");
    let parameter =
        Regex::new(r"(?s)^(.*?)(\w+)\s*\[\[(\w+)(?:\((\d+)\))?\]\]$").expect("pattern is valid");
    let mut arguments = Vec::new();
    let mut by_name = std::collections::HashMap::new();
    for text in parameters.split("\n, ") {
        let parts = parameter
            .captures(text.trim())
            .unwrap_or_else(|| panic!("unknown parameter {text} of {entry}"));
        let kind = parts[1].trim();
        let slot = parts.get(4).map_or("", |slot| slot.as_str());
        arguments.push(match &parts[3] {
            "thread_position_in_grid" => {
                format!("metal::uint3{{x * {sx} + i, y * {sy} + j, z * {sz} + k}}")
            }
            "threadgroup_position_in_grid" => "metal::uint3{x, y, z}".to_string(),
            "thread_index_in_threadgroup" => format!("(k * {sy} + j) * {sx} + i"),
            "buffer" if slot == SIZES_SLOT.to_string() => "sizes".to_string(),
            "buffer" => format!("*({} *)b[{slot}].data", kind.trim_end_matches('&').trim()),
            "texture" => format!("{{b[{slot}].image}}"),
            "sampler" => format!("{{b[{slot}].blend_mips}}"),
            other => panic!("unknown input {other} of {entry}"),
        });
        by_name.insert(parts[2].to_string(), arguments[arguments.len() - 1].clone());
    }
    // naga numbers the sizes by variable, not by binding.
    let mut sizes = String::new();
    if let Some(at) = metal.find("struct _mslBufferSizes {") {
        let fields = &metal[at..];
        let fields = &fields[..fields.find('}').expect("struct ends")];
        for (handle, global) in module.global_variables.iter() {
            if fields.contains(&format!("uint size{};", handle.index())) {
                let binding = slot_of(global.binding.expect("sized buffers are bound"));
                write!(
                    sizes,
                    " sizes.size{} = uint(b[{binding}].size);",
                    handle.index()
                )
                .expect("text");
            }
        }
        sizes = format!("  _mslBufferSizes sizes{{}};{sizes}\n");
    }
    let gather = if kernel.has_packets() {
        let [settings, tile_classes, lens] =
            ["settings", "tile_classes", "lens"].map(|input| &by_name[input]);
        format!(
            "\n      if (j % packets::ROWS == 0) {{\n        packets::packet.clear();\n        \
             for (uint32_t row = j; row < j + packets::ROWS; row++) for (uint32_t i = 0; i < {sx}; i++) {{\n          \
             const metal::uint3 at = exact_position(metal::uint2{{x * {sx} + i, y * {sy} + row}}, {settings}, {tile_classes}, sizes);\n          \
             if (at.z && at.x < ({settings}).frame.x && at.y < ({settings}).frame.y && output_requested(at.xy, {settings}, {tile_classes}, {lens}, sizes)) packets::packet.add(at.xy);\n        }}\n      }}\n     "
        )
    } else {
        String::new()
    };
    let head = |step: &str| {
        format!(
            "extern \"C\" void {name}{step}(const metal::Binding *b, uint32_t from, uint32_t to, uint32_t y, uint32_t z) {{\n{sizes}"
        )
    };
    if kernel.fills_sparsely() {
        // The same call for one pixel.
        let one = arguments.join(", ").replace(
            &format!("metal::uint3{{x * {sx} + i, y * {sy} + j, z * {sz} + k}}"),
            "metal::uint3{at.x, at.y, 0u}",
        );
        let [params, prepared, source, coc, seeds] =
            ["params", "prepared", "source", "coc", "seeds_out"]
                .map(|input| input_of(&by_name, input));
        let step = |step: &str| {
            format!(
                "{}  const auto &params = {params};
  const sparse_fill::Frame frame{{(float *)&{prepared}, (const float *)&{source}, (const float *)&{coc}, (uint *)&{seeds}, params.width, params.height, params.foreground_positive != 0u, params.measured != 0u}};
  for (uint32_t x = from; x < to; x++) sparse_fill::{step}(frame, metal::uint2{{x * {sx}, y * {sy}}}, [&](metal::uint2 at) {{ {function}({one}); }});
}}
",
                head(&format!("_{step}"))
            )
        };
        return format!(
            "#include \"sparse_fill.h\"\n{}{}",
            step("first"),
            step("rest")
        );
    }
    if entry == "jump_flood" {
        let input = |input: &str| input_of(&by_name, input);
        // The shader's own functions for one seed, with what they read besides.
        let call = |function: &str, own: &str| {
            let at = metal
                .find(&format!(" {function}("))
                .expect("the shader has the function");
            let parameters = &metal[at..];
            let parameters = &parameters
                [parameters.find('(').expect("open") + 1..parameters.find("\n)").expect("closed")];
            let given = own.split(", ").count();
            let rest: Vec<&str> = parameters
                .split(',')
                .skip(given)
                .map(
                    |parameter| match parameter.trim().rsplit(' ').next().expect("name") {
                        "_buffer_sizes" => "sizes",
                        name => input(
                            name.trim_end_matches(|c: char| c.is_ascii_digit())
                                .trim_end_matches('_'),
                        ),
                    },
                )
                .collect();
            format!("{function}({own}, {})", rest.join(", "))
        };
        let [params, coc, seeds_in, seeds_out] =
            ["params", "coc", "seeds_in", "seeds_out"].map(input);
        return format!(
            "#include \"flood.h\"
{}  const auto &params = {params};
  const flood::Frame frame{{(const uint *)&{seeds_in}, (uint *)&{seeds_out}, (const float *)&{coc}, int(params.width), int(params.height), int(params.jump_step)}};
  const auto far = [&](metal::uint back, metal::int2 seed, metal::int2 at) {{ return {}; }};
  const auto focused = [&](metal::uint back, metal::int2 seed, metal::int2 at) {{ return {}; }};
  const auto blur = [&](metal::uint back, metal::int2 seed) {{ return {}; }};
  const auto whole = [&](metal::int2 seed) {{ return {}; }};
  for (uint32_t row = y * {sy}; row < metal::min((y + 1) * {sy}, params.height); row++)
    for (uint32_t x = from * {sx}; x < metal::min(to * {sx}, params.width); x += flood::LANES) flood::eight(frame, int(x), int(row), far, focused, blur, whole);
}}
",
            head(""),
            call("far_distance2_", "back, seed, at"),
            call("focused_distances2_", "back, seed, at"),
            call("focused_coc", "back, seed"),
            call("is_whole_seed", "metal::uint(seed.y) * params.width + metal::uint(seed.x)"),
        );
    }
    let group = format!(
        "for (uint32_t k = 0; k < {sz}; k++) for (uint32_t j = 0; j < {sy}; j++) {{{gather} \
         for (uint32_t i = 0; i < {sx}; i++)\n      {function}({});\n    }}\n",
        arguments.join(", ")
    );
    if !kernel.is_sparse() {
        return format!(
            "{}  for (uint32_t x = from; x < to; x++)\n    {group}}}\n",
            head("")
        );
    }
    // The same call for one pixel. `local` is 0 only to mark the workgroup as done.
    let one = arguments
        .join(", ")
        .replace(
            &format!("metal::uint3{{x * {sx} + i, y * {sy} + j, z * {sz} + k}}"),
            "metal::uint3{at.x, at.y, 0u}",
        )
        .replace(&format!("(k * {sy} + j) * {sx} + i"), "local");
    let [settings, tile_classes, lens, output, near, far] = [
        "settings",
        "tile_classes",
        "lens",
        "output",
        "near_metadata",
        "far_metadata",
    ]
    .map(|input| &by_name[input]);
    let shared = format!(
        "  const auto &settings = {settings};
  sparse::Frame frame{{(float *)&{output}, settings.frame.xy, {{metal::texture2d<float>{near}.i, metal::texture2d<float>{far}.i}}, {{}}}};
  if ((lens_flags({lens}) & 8u) != 0u && (non_uniform_flags({lens}) & 0x10u) != 0u) {{
    const metal::float2 aspect = pixel_aspect_scale({lens});
    frame.squeeze.warp = ASTIGMATIC_WARP * metal::abs(({lens}).astigmatism_amount); frame.squeeze.exponent = 1.0f / ({lens}).astigmatism_gamma; frame.squeeze.aspect = metal::max(aspect.x, aspect.y);
    frame.squeeze.center = metal::float2{{({lens}).center.x - float(({lens}).full_region.x), ({lens}).center.y - float(({lens}).full_region.y)}};
    frame.squeeze.share = 1.0f / screen_normalizer({lens});
  }}
  const auto requested = [&](metal::uint2 at) {{ return output_requested(at, settings, {tile_classes}, {lens}, sizes); }};
  // Coma draws thin bright lines, and barn doors cut a hard edge across every blur, so they are gathered pixel by pixel.
  const bool cut = (lens_flags({lens}) & 8u) != 0u && (non_uniform_flags({lens}) & 0x420u) != 0u;
  const auto in_one_go = [&](metal::uint2 base) {{
    if (cut) return true;
    // Also a tile of which only every second pixel is asked for.
    const metal::uint3 at = exact_position(base + metal::uint2{{1u, 1u}}, settings, {tile_classes}, sizes);
    return settings.radius.x <= 0.0f || !at.z || at.x != base.x + 1u || at.y != base.y + 1u || sparse::in_one_go(frame, base);
  }};
"
    );
    let mut spans = String::new();
    if kernel.has_spans() {
        let [near_color, far_color] = ["near_color", "far_color"].map(|input| &by_name[input]);
        let bare = |input: &str| input.trim_matches(['{', '}']).to_string();
        let metadata = format!("spans::FRONT ? {} : {}", bare(near), bare(far));
        let layer = format!(
            "spans::FRONT ? {} : {}, {metadata}",
            bare(near_color),
            bare(far_color)
        );
        spans = format!(
            "extern \"C\" bool {name}_knows(const metal::Binding *b, bool worth) {{ return spans::known({settings}, {lens}, {layer}) && (!worth || spans::worth({settings}, {lens})); }}
extern \"C\" void {name}_open(const metal::Binding *b) {{ spans::open(b, {settings}, {lens}, {layer}); }}
extern \"C\" void {name}_close(const metal::Binding *b) {{ spans::close(b); }}
{}  const auto &settings = {settings};
  const auto &lens = {lens};
  spans::start(b);
  const spans::Side side(spans::FRONT ? 1.0f : -1.0f, settings, lens);
  if (!spans::frame_now) return;
  spans::fill<spans::FRONT>(*spans::frame_now, side, int(y * {sy}), settings, {layer});
  for (uint32_t x = from; x < to; x++) {{
    packets::packet.clear();
    for (uint32_t j = 0; j < {sy}; j++) for (uint32_t i = 0; i < {sx}; i++) {{
      const metal::uint3 at = exact_position(metal::uint2{{x * {sx} + i, y * {sy} + j}}, settings, {tile_classes}, sizes);
      if (at.z && at.x < settings.frame.x && at.y < settings.frame.y && output_requested(at.xy, settings, {tile_classes}, lens, sizes)) packets::packet.add(at.xy);
    }}
    if (packets::packet.count) spans::hand_over(side, settings.frame.xy, {near_color}, {far_color}, {near}, {far});
    for (int k = 0; k < packets::packet.count; k++) {{ const metal::uint2 at = packets::packet.at[k]; const uint local = 1; {function}({one}); }}
    const metal::uint2 at = settings.frame.xy; const uint local = 0; {function}({one});
  }}
  spans::stop();
}}
",
            head("_spans")
        );
    }
    format!(
        "#include \"sparse.h\"
{spans}{}{shared}  for (uint32_t x = from; x < to; x++) {{
    const metal::uint2 base{{x * {sx}, y * {sy}}};
    if (!in_one_go(base)) {{ sparse::first(frame, base, requested, [&](metal::uint2 at) {{ const uint local = 1; {function}({one}); }}); continue; }}
    {group}  }}
}}
{}{shared}  static thread_local sparse::Rest rest; rest.count = 0;
  uint32_t x = from;
  const auto gather = [&](metal::uint2 at) {{ const uint local = 1; {function}({one}); }};
  for (; x < to; x++) {{
    const metal::uint2 base{{x * {sx}, y * {sy}}};
    if (in_one_go(base)) continue;
    rest.add(frame, base, requested, gather);
    const metal::uint2 at = frame.size; const uint local = 0; {function}({one});
  }}
  rest.flush(frame, gather, true);
}}
",
        head("_first"),
        head("_rest"),
    )
}
