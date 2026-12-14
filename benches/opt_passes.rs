//! What do the optimisation passes buy? Each pass alone, all together, and
//! compare-and-branch fusion, measured on the VM.
//!
//! The question is "is this faster than not doing it", so every variant is
//! compared with `none`. Variants:
//!
//! * `none`            no IR passes, no fusion
//! * `const_fold`      constant folding/propagation only
//! * `copy_prop`       copy propagation only
//! * `dce`             dead-code elimination only
//! * `simplify_cfg`    CFG simplification only
//! * `all_passes`      the four IR passes, no fusion
//! * `fusion`          compare-and-branch fusion only (a codegen peephole)
//! * `everything`      the default pipeline
//!
//! A pass that does not help is a result, not a failure: the numbers are
//! reported either way. The `constants` program is a synthetic best case for
//! constant folding and is labelled as such.
//!
//! The group `compile_time` separately measures what the passes cost to run.
//!
//! Run with `cargo bench --bench opt_passes`.

mod common;

use common::*;
use criterion::{criterion_group, criterion_main, Criterion};
use emberlang::codegen::CodegenConfig;
use emberlang::driver::{compile as driver_compile, CompileOptions};
use emberlang::opt::OptConfig;
use std::time::Duration;

fn variants() -> Vec<(&'static str, CompileOptions)> {
    let none = OptConfig::none();
    let no_fuse = CodegenConfig {
        fuse_compare_branch: false,
    };
    let fuse = CodegenConfig {
        fuse_compare_branch: true,
    };
    vec![
        (
            "none",
            CompileOptions {
                opt: none,
                codegen: no_fuse,
            },
        ),
        (
            "const_fold",
            CompileOptions {
                opt: OptConfig {
                    const_fold: true,
                    ..none
                },
                codegen: no_fuse,
            },
        ),
        (
            "copy_prop",
            CompileOptions {
                opt: OptConfig {
                    copy_prop: true,
                    ..none
                },
                codegen: no_fuse,
            },
        ),
        (
            "dce",
            CompileOptions {
                opt: OptConfig { dce: true, ..none },
                codegen: no_fuse,
            },
        ),
        (
            "simplify_cfg",
            CompileOptions {
                opt: OptConfig {
                    simplify_cfg: true,
                    ..none
                },
                codegen: no_fuse,
            },
        ),
        (
            "all_passes",
            CompileOptions {
                opt: OptConfig::all(),
                codegen: no_fuse,
            },
        ),
        (
            "fusion",
            CompileOptions {
                opt: none,
                codegen: fuse,
            },
        ),
        (
            "everything",
            CompileOptions {
                opt: OptConfig::all(),
                codegen: fuse,
            },
        ),
    ]
}

fn bench_execution(c: &mut Criterion) {
    for b in PROGRAMS {
        assert_backends_agree(b);
        let mut g = c.benchmark_group(format!("opt/{}", b.name));
        g.sample_size(10)
            .warm_up_time(Duration::from_millis(400))
            .measurement_time(Duration::from_secs(3));
        for (name, opts) in variants() {
            let chunk = compile(b.src, opts);
            g.bench_function(name, |bn| bn.iter(|| run_vm(&chunk)));
        }
        g.finish();
    }
}

/// Compile-time cost of the passes: parse and check are shared, so this times
/// the whole `compile()` with and without them.
fn bench_compile_time(c: &mut Criterion) {
    let mut g = c.benchmark_group("compile_time");
    g.sample_size(30).measurement_time(Duration::from_secs(3));
    // The largest benchmark programs concatenated would redefine names, so
    // time each one.
    for b in PROGRAMS {
        g.bench_function(format!("{}/passes_off", b.name), |bn| {
            bn.iter(|| driver_compile(b.src, CompileOptions::unoptimized()).is_ok())
        });
        g.bench_function(format!("{}/passes_on", b.name), |bn| {
            bn.iter(|| driver_compile(b.src, CompileOptions::default()).is_ok())
        });
    }
    g.finish();
}

criterion_group!(benches, bench_execution, bench_compile_time);
criterion_main!(benches);
