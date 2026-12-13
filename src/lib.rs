//! emberlang: a small statically-typed language with Hindley-Milner type
//! inference, an optimising IR, and a register-based bytecode VM with a
//! mark-sweep garbage collector.
//!
//! The whole implementation is safe Rust -- see the crate-level
//! `forbid(unsafe_code)` below. The garbage collector achieves that by being
//! *handle-based*: heap references are indices into a slot table rather than
//! raw pointers, so collection cannot produce a dangling pointer by
//! construction (a stale handle resolves to an empty slot, which is a
//! detectable bug rather than undefined behaviour).
//!
//! # Pipeline
//!
//! ```text
//! source
//!   -> lexer    tokens with byte spans
//!   -> parser   AST  (recursive descent + precedence climbing)
//!   -> infer    typed AST (Algorithm W with union-find and levels)
//!   -> lower    IR   (three-address, basic blocks, virtual registers)
//!   -> opt      IR   (constant folding/propagation, DCE, block pruning)
//!   -> regalloc physical register assignment (linear scan over live intervals)
//!   -> codegen  bytecode chunk
//!   -> vm       execution
//! ```
//!
//! `interp` is an alternative back end that walks the AST directly; it exists
//! as the baseline the register VM is benchmarked against.

#![forbid(unsafe_code)]

pub mod ast;
pub mod diag;
pub mod lexer;
pub mod span;

pub mod bytecode;
pub mod codegen;
pub mod driver;
pub mod gc;
pub mod infer;
pub mod interp;
pub mod ir;
pub mod lower;
pub mod ops;
pub mod opt;
pub mod parser;
pub mod regalloc;
pub mod repl;
pub mod types;
pub mod vm;
