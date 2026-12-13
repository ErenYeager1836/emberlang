//! The compile-and-run pipeline, in one place.
//!
//! The CLI, the REPL, the integration tests and the benchmarks all go through
//! here, so they cannot drift apart on what "compile this source" means.

use crate::codegen::{self, CodegenConfig, CodegenError};
use crate::diag::{self, Diagnostic};
use crate::gc::GcStats;
use crate::ir;
use crate::opt::{self, OptConfig, OptStats};
use crate::span::SourceMap;
use crate::vm::{Vm, VmConfig};
use crate::{bytecode::Chunk, infer, interp, lower, parser};
use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Default)]
pub struct CompileOptions {
    pub opt: OptConfig,
    pub codegen: CodegenConfig,
}

impl CompileOptions {
    /// Every optimisation off, including compare-and-branch fusion.
    pub fn unoptimized() -> Self {
        CompileOptions {
            opt: OptConfig::none(),
            codegen: CodegenConfig {
                fuse_compare_branch: false,
            },
        }
    }
}

pub struct Compiled {
    pub chunk: Chunk,
    /// The IR as handed to codegen (after optimisation).
    pub ir: ir::Program,
    pub opt_stats: OptStats,
}

#[derive(Debug)]
pub enum CompileError {
    /// Lex, parse or type errors, with spans.
    Diagnostics(Vec<Diagnostic>),
    Codegen(CodegenError),
}

impl CompileError {
    /// Render for a terminal, with source snippets and carets.
    pub fn render(&self, sm: &SourceMap) -> String {
        match self {
            CompileError::Diagnostics(ds) => diag::render_all(ds, sm),
            CompileError::Codegen(e) => format!("error[codegen]: {e}\n"),
        }
    }
}

pub fn compile(src: &str, opts: CompileOptions) -> Result<Compiled, CompileError> {
    let (program, errs) = parser::parse(src);
    if !errs.is_empty() {
        return Err(CompileError::Diagnostics(errs));
    }
    infer::check(&program).map_err(CompileError::Diagnostics)?;
    let mut ir = lower::lower(&program);
    let opt_stats = opt::optimize(&mut ir, opts.opt);
    let chunk = codegen::generate(&ir, opts.codegen).map_err(CompileError::Codegen)?;
    Ok(Compiled {
        chunk,
        ir,
        opt_stats,
    })
}

/// A `Write` that appends to a shared buffer, so a test can read back what a
/// program printed after the VM has taken ownership of the writer.
#[derive(Clone, Default)]
pub struct SharedBuf(Rc<RefCell<Vec<u8>>>);

impl SharedBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn contents(&self) -> String {
        String::from_utf8_lossy(&self.0.borrow()).into_owned()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Bytecode compiler + register VM.
    Vm,
    /// Tree-walking interpreter over the AST (the benchmark baseline).
    TreeWalk,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FailureKind {
    Compile,
    Runtime,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub kind: FailureKind,
    /// For runtime errors, just the message (no trace), so backends compare
    /// equal; for compile errors, the rendered diagnostics.
    pub message: String,
}

/// Everything observable about running a program.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub output: String,
    pub failure: Option<Failure>,
    /// Collector statistics at exit.
    pub gc: GcStats,
}

impl Outcome {
    pub fn ok(&self) -> bool {
        self.failure.is_none()
    }
}

/// Compile and run `src`, capturing output. Never panics on a bad program.
pub fn run_program(src: &str, backend: Backend, opts: CompileOptions, vm_cfg: VmConfig) -> Outcome {
    let buf = SharedBuf::new();
    match backend {
        Backend::Vm => {
            let compiled = match compile(src, opts) {
                Ok(c) => c,
                Err(e) => return compile_failure(src, &e),
            };
            let mut vm = Vm::new(compiled.chunk, Box::new(buf.clone()), vm_cfg);
            let res = vm.run();
            Outcome {
                output: buf.contents(),
                failure: res.err().map(|e| Failure {
                    kind: FailureKind::Runtime,
                    message: e.message,
                }),
                gc: vm.heap().stats(),
            }
        }
        Backend::TreeWalk => {
            // The interpreter recurses on the Rust stack, so give it a large
            // one. (Only the thread's address space is reserved; pages are
            // committed as used.)
            let src = src.to_owned();
            let handle = std::thread::Builder::new()
                .stack_size(512 << 20)
                .spawn(move || run_treewalk(&src, vm_cfg))
                .expect("failed to spawn the interpreter thread");
            match handle.join() {
                Ok(outcome) => outcome,
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    }
}

/// Parse, type-check and interpret `src` on the current thread.
fn run_treewalk(src: &str, vm_cfg: VmConfig) -> Outcome {
    let buf = SharedBuf::new();
    let (program, errs) = parser::parse(src);
    let errs = if errs.is_empty() {
        match infer::check(&program) {
            Ok(_) => Vec::new(),
            Err(e) => e,
        }
    } else {
        errs
    };
    if !errs.is_empty() {
        return compile_failure(src, &CompileError::Diagnostics(errs));
    }
    let mut it = interp::Interp::new(Box::new(buf.clone()), vm_cfg);
    let res = it.run(&program);
    Outcome {
        output: buf.contents(),
        failure: res.err().map(|e| Failure {
            kind: FailureKind::Runtime,
            message: e.message,
        }),
        gc: it.heap().stats(),
    }
}

fn compile_failure(src: &str, e: &CompileError) -> Outcome {
    let sm = SourceMap::new("<input>", src);
    Outcome {
        output: String::new(),
        failure: Some(Failure {
            kind: FailureKind::Compile,
            message: e.render(&sm),
        }),
        gc: GcStats::default(),
    }
}

/// Convenience for tests: run on the VM with default settings and return the
/// printed output, or the failure message.
pub fn run_vm(src: &str) -> Result<String, String> {
    let o = run_program(
        src,
        Backend::Vm,
        CompileOptions::default(),
        VmConfig::default(),
    );
    match o.failure {
        None => Ok(o.output),
        Some(f) => Err(f.message),
    }
}
