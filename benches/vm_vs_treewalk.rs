//! Register VM vs tree-walking interpreter, on the same programs.
//!
//! Both back ends run the *same type-checked AST* with the *same semantics*
//! (see `src/interp.rs`), and before anything is timed `assert_backends_agree`
//! checks they print the same answer. Compilation (parse, check, lower, optimise,
//! codegen) is excluded: this measures execution, which is the only thing that
//! differs. VM setup (cloning the chunk, allocating the constant pool) *is*
//! inside the timed region, so a VM that was fast only by doing its work in
//! setup would not look good here.
//!
//! Run with `cargo bench --bench vm_vs_treewalk`.

mod common;

use common::*;
use criterion::{criterion_group, criterion_main, Criterion};
use emberlang::driver::CompileOptions;
use std::time::Duration;

fn bench(c: &mut Criterion) {
    for b in PROGRAMS {
        assert_backends_agree(b);
        let chunk = compile(b.src, CompileOptions::default());
        let ast = parse_program(b.src);

        let mut g = c.benchmark_group(format!("vm_vs_treewalk/{}", b.name));
        g.sample_size(10)
            .warm_up_time(Duration::from_millis(500))
            .measurement_time(Duration::from_secs(4));
        g.bench_function("register_vm", |bn| bn.iter(|| run_vm(&chunk)));
        g.bench_function("tree_walk", |bn| bn.iter(|| run_tree(&ast)));
        g.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
