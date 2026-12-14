//! Shared benchmark fixtures.

#![allow(dead_code)]

use emberlang::bytecode::Chunk;
use emberlang::driver::{self, Backend, CompileOptions};
use emberlang::interp::Interp;
use emberlang::vm::{Vm, VmConfig};
use emberlang::{ast::Program, parser};

pub struct Bench {
    pub name: &'static str,
    pub src: &'static str,
    /// A synthetic best case for one optimisation, kept out of the headline
    /// "typical programs" numbers and reported separately.
    pub synthetic: bool,
}

pub const PROGRAMS: &[Bench] = &[
    Bench {
        name: "fib",
        src: include_str!("../programs/fib.ember"),
        synthetic: false,
    },
    Bench {
        name: "loop",
        src: include_str!("../programs/loop.ember"),
        synthetic: false,
    },
    Bench {
        name: "closures",
        src: include_str!("../programs/closures.ember"),
        synthetic: false,
    },
    Bench {
        name: "alloc",
        src: include_str!("../programs/alloc.ember"),
        synthetic: false,
    },
    Bench {
        name: "sieve",
        src: include_str!("../programs/sieve.ember"),
        synthetic: false,
    },
    Bench {
        name: "float",
        src: include_str!("../programs/float.ember"),
        synthetic: false,
    },
    Bench {
        name: "constants",
        src: include_str!("../programs/constants.ember"),
        synthetic: true,
    },
];

pub fn compile(src: &str, opts: CompileOptions) -> Chunk {
    match driver::compile(src, opts) {
        Ok(c) => c.chunk,
        Err(_) => panic!("benchmark program failed to compile"),
    }
}

pub fn parse_program(src: &str) -> Program {
    let (p, errs) = parser::parse(src);
    assert!(errs.is_empty());
    p
}

/// Run a compiled chunk on a fresh VM, discarding output.
pub fn run_vm(chunk: &Chunk) {
    let mut vm = Vm::new(
        chunk.clone(),
        Box::new(std::io::sink()),
        VmConfig::default(),
    );
    vm.run().expect("benchmark program failed at runtime");
}

/// Run on a fresh tree-walking interpreter, discarding output.
pub fn run_tree(program: &Program) {
    let mut it = Interp::new(Box::new(std::io::sink()), VmConfig::default());
    it.run(program)
        .expect("benchmark program failed at runtime");
}

/// A benchmark that measures the wrong thing is worse than none, so before
/// timing anything, check every back end and configuration prints the same
/// answer for the program.
pub fn assert_backends_agree(b: &Bench) {
    let reference = driver::run_program(
        b.src,
        Backend::Vm,
        CompileOptions::default(),
        VmConfig::default(),
    );
    assert!(
        reference.failure.is_none(),
        "{}: {:?}",
        b.name,
        reference.failure
    );
    for (label, backend, opts) in [
        ("tree-walk", Backend::TreeWalk, CompileOptions::default()),
        ("vm unoptimised", Backend::Vm, CompileOptions::unoptimized()),
    ] {
        let o = driver::run_program(b.src, backend, opts, VmConfig::default());
        assert_eq!(o.output, reference.output, "{}: {label} disagrees", b.name);
        assert!(o.failure.is_none(), "{}: {label}: {:?}", b.name, o.failure);
    }
}
