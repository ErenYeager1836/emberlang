//! Bytecode: the instruction set of the register VM.
//!
//! # Encoding
//!
//! An [`Op`] is a Rust enum of at most 8 bytes: a one-byte tag plus up to
//! three 16-bit register operands, or one register and a 32-bit immediate.
//! This is not a packed bit-field encoding like Lua's 32-bit words -- it is a
//! decoded-form instruction array, trading some density for dispatch that is a
//! single `match` with no shifting and masking. A test pins `size_of::<Op>()`
//! at 8 so an accidental field addition cannot silently double the code size.
//!
//! # Frames and registers
//!
//! Every function activation owns a window of the VM's single register stack.
//! Registers are numbered from 0 within the window. A function's registers are
//! laid out as:
//!
//! ```text
//!   r0 .. r(nparams-1)   parameters (filled by the caller)
//!   ..  r(K-1)           general registers chosen by the register allocator
//!   K .. K+W             call / array-literal window (W = widest use)
//! ```
//!
//! # Calling convention
//!
//! `Call { dst, callee, start, nargs }` expects the arguments already in
//! consecutive registers `start .. start+nargs`, which the compiler places in
//! the window above `K`. The callee's frame *begins at* `start`, so its
//! parameters are those same registers: arguments are passed with **zero
//! copying**. This is the same trick Lua uses. `Ret` writes the result to
//! register `dst` of the caller.
//!
//! # Jumps
//!
//! Offsets are relative to the instruction *after* the jump. The fused
//! compare-and-branch forms carry a 16-bit offset to stay within 8 bytes;
//! codegen fails with a clear error rather than emit a wrapped offset.

use std::fmt::Write as _;

pub type Reg = u16;

/// Where a closure template reads one captured value from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapSrc {
    /// A register of the creating function.
    Reg(Reg),
    /// An upvalue of the creating closure.
    Upval(u16),
    /// The creating closure itself.
    SelfClosure,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClosureTemplate {
    pub func: u32,
    pub caps: Vec<CapSrc>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    // ---- loads and moves ------------------------------------------------
    /// `dst = constants[k]` (strings, floats, ints that do not fit in 32 bits)
    LoadK {
        dst: Reg,
        k: u32,
    },
    /// `dst = imm`
    LoadInt {
        dst: Reg,
        imm: i32,
    },
    LoadBool {
        dst: Reg,
        val: bool,
    },
    LoadUnit {
        dst: Reg,
    },
    Move {
        dst: Reg,
        src: Reg,
    },

    // ---- integer arithmetic (wrapping; Div/Mod trap on zero) -------------
    Add {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Sub {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Mul {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Div {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Mod {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Neg {
        dst: Reg,
        src: Reg,
    },

    // ---- float arithmetic ------------------------------------------------
    FAdd {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    FSub {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    FMul {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    FDiv {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    FNeg {
        dst: Reg,
        src: Reg,
    },

    /// String concatenation; allocates.
    Concat {
        dst: Reg,
        a: Reg,
        b: Reg,
    },

    // ---- comparison (polymorphic, dispatched on the runtime tag) ---------
    Eq {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Ne {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Lt {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Le {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Gt {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Ge {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    Not {
        dst: Reg,
        src: Reg,
    },

    // ---- control flow ----------------------------------------------------
    Jmp {
        off: i32,
    },
    JmpIf {
        cond: Reg,
        off: i32,
    },
    JmpIfNot {
        cond: Reg,
        off: i32,
    },
    /// Fused compare-and-branch: jump if `a < b`.
    JmpLt {
        a: Reg,
        b: Reg,
        off: i16,
    },
    JmpNotLt {
        a: Reg,
        b: Reg,
        off: i16,
    },
    JmpLe {
        a: Reg,
        b: Reg,
        off: i16,
    },
    JmpNotLe {
        a: Reg,
        b: Reg,
        off: i16,
    },
    JmpEq {
        a: Reg,
        b: Reg,
        off: i16,
    },
    JmpNotEq {
        a: Reg,
        b: Reg,
        off: i16,
    },

    // ---- arrays ----------------------------------------------------------
    /// `dst = [r(start) .. r(start+n-1)]`; allocates.
    NewArray {
        dst: Reg,
        start: Reg,
        n: u16,
    },
    /// `dst = arr[idx]`, trapping when out of bounds.
    ArrGet {
        dst: Reg,
        arr: Reg,
        idx: Reg,
    },
    ArrSet {
        arr: Reg,
        idx: Reg,
        val: Reg,
    },

    // ---- functions -------------------------------------------------------
    /// `dst = closure(templates[tmpl])`; allocates.
    Closure {
        dst: Reg,
        tmpl: u32,
    },
    Call {
        dst: Reg,
        callee: Reg,
        start: Reg,
        nargs: u8,
    },
    Ret {
        src: Reg,
    },
    RetUnit,
    GetUpval {
        dst: Reg,
        idx: u16,
    },
    SetUpval {
        idx: u16,
        src: Reg,
    },
    /// `dst` = the currently executing closure.
    GetSelf {
        dst: Reg,
    },
    GetGlobal {
        dst: Reg,
        idx: u32,
    },
    SetGlobal {
        idx: u32,
        src: Reg,
    },

    // ---- builtins (no frame) ---------------------------------------------
    Print {
        src: Reg,
    },
    Len {
        dst: Reg,
        src: Reg,
    },
    Push {
        arr: Reg,
        val: Reg,
    },
    ArrayNew {
        dst: Reg,
        n: Reg,
        val: Reg,
    },
    StrInt {
        dst: Reg,
        src: Reg,
    },
    StrFloat {
        dst: Reg,
        src: Reg,
    },
    ToFloat {
        dst: Reg,
        src: Reg,
    },
    ToInt {
        dst: Reg,
        src: Reg,
    },
}

impl Op {
    /// Instruction mnemonic, used by the disassembler and the README table.
    pub fn name(&self) -> &'static str {
        match self {
            Op::LoadK { .. } => "LOADK",
            Op::LoadInt { .. } => "LOADI",
            Op::LoadBool { .. } => "LOADB",
            Op::LoadUnit { .. } => "LOADU",
            Op::Move { .. } => "MOVE",
            Op::Add { .. } => "ADD",
            Op::Sub { .. } => "SUB",
            Op::Mul { .. } => "MUL",
            Op::Div { .. } => "DIV",
            Op::Mod { .. } => "MOD",
            Op::Neg { .. } => "NEG",
            Op::FAdd { .. } => "FADD",
            Op::FSub { .. } => "FSUB",
            Op::FMul { .. } => "FMUL",
            Op::FDiv { .. } => "FDIV",
            Op::FNeg { .. } => "FNEG",
            Op::Concat { .. } => "CONCAT",
            Op::Eq { .. } => "EQ",
            Op::Ne { .. } => "NE",
            Op::Lt { .. } => "LT",
            Op::Le { .. } => "LE",
            Op::Gt { .. } => "GT",
            Op::Ge { .. } => "GE",
            Op::Not { .. } => "NOT",
            Op::Jmp { .. } => "JMP",
            Op::JmpIf { .. } => "JMPIF",
            Op::JmpIfNot { .. } => "JMPIFNOT",
            Op::JmpLt { .. } => "JMPLT",
            Op::JmpNotLt { .. } => "JMPNLT",
            Op::JmpLe { .. } => "JMPLE",
            Op::JmpNotLe { .. } => "JMPNLE",
            Op::JmpEq { .. } => "JMPEQ",
            Op::JmpNotEq { .. } => "JMPNEQ",
            Op::NewArray { .. } => "NEWARR",
            Op::ArrGet { .. } => "ARRGET",
            Op::ArrSet { .. } => "ARRSET",
            Op::Closure { .. } => "CLOSURE",
            Op::Call { .. } => "CALL",
            Op::Ret { .. } => "RET",
            Op::RetUnit => "RETU",
            Op::GetUpval { .. } => "GETUP",
            Op::SetUpval { .. } => "SETUP",
            Op::GetSelf { .. } => "GETSELF",
            Op::GetGlobal { .. } => "GETG",
            Op::SetGlobal { .. } => "SETG",
            Op::Print { .. } => "PRINT",
            Op::Len { .. } => "LEN",
            Op::Push { .. } => "PUSH",
            Op::ArrayNew { .. } => "ARRNEW",
            Op::StrInt { .. } => "STRINT",
            Op::StrFloat { .. } => "STRFLT",
            Op::ToFloat { .. } => "TOFLT",
            Op::ToInt { .. } => "TOINT",
        }
    }

    /// One-line operand rendering, e.g. `r3 r1 r2`.
    pub fn operands(&self) -> String {
        match *self {
            Op::LoadK { dst, k } => format!("r{dst} k{k}"),
            Op::LoadInt { dst, imm } => format!("r{dst} {imm}"),
            Op::LoadBool { dst, val } => format!("r{dst} {val}"),
            Op::LoadUnit { dst } | Op::GetSelf { dst } => format!("r{dst}"),
            Op::Move { dst, src }
            | Op::Neg { dst, src }
            | Op::FNeg { dst, src }
            | Op::Not { dst, src }
            | Op::Len { dst, src }
            | Op::StrInt { dst, src }
            | Op::StrFloat { dst, src }
            | Op::ToFloat { dst, src }
            | Op::ToInt { dst, src } => format!("r{dst} r{src}"),
            Op::Add { dst, a, b }
            | Op::Sub { dst, a, b }
            | Op::Mul { dst, a, b }
            | Op::Div { dst, a, b }
            | Op::Mod { dst, a, b }
            | Op::FAdd { dst, a, b }
            | Op::FSub { dst, a, b }
            | Op::FMul { dst, a, b }
            | Op::FDiv { dst, a, b }
            | Op::Concat { dst, a, b }
            | Op::Eq { dst, a, b }
            | Op::Ne { dst, a, b }
            | Op::Lt { dst, a, b }
            | Op::Le { dst, a, b }
            | Op::Gt { dst, a, b }
            | Op::Ge { dst, a, b } => format!("r{dst} r{a} r{b}"),
            Op::Jmp { off } => format!("{off:+}"),
            Op::JmpIf { cond, off } | Op::JmpIfNot { cond, off } => format!("r{cond} {off:+}"),
            Op::JmpLt { a, b, off }
            | Op::JmpNotLt { a, b, off }
            | Op::JmpLe { a, b, off }
            | Op::JmpNotLe { a, b, off }
            | Op::JmpEq { a, b, off }
            | Op::JmpNotEq { a, b, off } => format!("r{a} r{b} {off:+}"),
            Op::NewArray { dst, start, n } => format!("r{dst} r{start}..+{n}"),
            Op::ArrGet { dst, arr, idx } => format!("r{dst} r{arr}[r{idx}]"),
            Op::ArrSet { arr, idx, val } => format!("r{arr}[r{idx}] r{val}"),
            Op::Closure { dst, tmpl } => format!("r{dst} t{tmpl}"),
            Op::Call {
                dst,
                callee,
                start,
                nargs,
            } => {
                format!("r{dst} r{callee} args=r{start}..+{nargs}")
            }
            Op::Ret { src } | Op::Print { src } => format!("r{src}"),
            Op::RetUnit => String::new(),
            Op::GetUpval { dst, idx } => format!("r{dst} up{idx}"),
            Op::SetUpval { idx, src } => format!("up{idx} r{src}"),
            Op::GetGlobal { dst, idx } => format!("r{dst} g{idx}"),
            Op::SetGlobal { idx, src } => format!("g{idx} r{src}"),
            Op::Push { arr, val } => format!("r{arr} r{val}"),
            Op::ArrayNew { dst, n, val } => format!("r{dst} n=r{n} r{val}"),
        }
    }
}

/// A compile-time constant in the pool.
#[derive(Clone, Debug, PartialEq)]
pub enum PoolConst {
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone, Debug)]
pub struct FuncProto {
    pub name: String,
    pub n_params: usize,
    pub n_upvals: usize,
    /// Registers a frame needs: allocator registers plus the call window.
    pub frame_size: usize,
    /// Registers chosen by the allocator, i.e. where the window starts.
    pub n_regs: usize,
    pub code: Vec<Op>,
    pub closures: Vec<ClosureTemplate>,
}

#[derive(Clone, Debug)]
pub struct Chunk {
    pub funcs: Vec<FuncProto>,
    pub consts: Vec<PoolConst>,
    pub entry: usize,
    pub n_globals: usize,
    pub global_names: Vec<String>,
}

impl Chunk {
    pub fn code_size(&self) -> usize {
        self.funcs.iter().map(|f| f.code.len()).sum()
    }

    /// Human-readable listing of every function.
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        for (i, f) in self.funcs.iter().enumerate() {
            let _ = writeln!(
                out,
                "== fn {} #{i} (params {}, upvals {}, regs {}, frame {}){} ==",
                f.name,
                f.n_params,
                f.n_upvals,
                f.n_regs,
                f.frame_size,
                if i == self.entry { " [entry]" } else { "" }
            );
            for (pc, op) in f.code.iter().enumerate() {
                let ops = op.operands();
                let target = jump_target(pc, op)
                    .map(|t| format!("   ; -> {t:04}"))
                    .unwrap_or_default();
                let _ = writeln!(out, "{pc:04}  {:<9} {ops}{target}", op.name());
            }
            for (t, c) in f.closures.iter().enumerate() {
                let caps: Vec<String> = c
                    .caps
                    .iter()
                    .map(|c| match c {
                        CapSrc::Reg(r) => format!("r{r}"),
                        CapSrc::Upval(u) => format!("up{u}"),
                        CapSrc::SelfClosure => "self".to_string(),
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "      t{t}: fn #{} captures [{}]",
                    c.func,
                    caps.join(", ")
                );
            }
        }
        for (k, c) in self.consts.iter().enumerate() {
            let _ = writeln!(out, "k{k} = {c:?}");
        }
        out
    }
}

/// Absolute target of a jump at `pc`, if `op` is one.
pub fn jump_target(pc: usize, op: &Op) -> Option<usize> {
    let off: i64 = match *op {
        Op::Jmp { off } | Op::JmpIf { off, .. } | Op::JmpIfNot { off, .. } => off as i64,
        Op::JmpLt { off, .. }
        | Op::JmpNotLt { off, .. }
        | Op::JmpLe { off, .. }
        | Op::JmpNotLe { off, .. }
        | Op::JmpEq { off, .. }
        | Op::JmpNotEq { off, .. } => off as i64,
        _ => return None,
    };
    Some((pc as i64 + 1 + off) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instructions_are_eight_bytes() {
        assert_eq!(std::mem::size_of::<Op>(), 8);
    }

    #[test]
    fn jump_offsets_are_relative_to_the_next_instruction() {
        assert_eq!(jump_target(10, &Op::Jmp { off: 0 }), Some(11));
        assert_eq!(jump_target(10, &Op::Jmp { off: -1 }), Some(10));
        assert_eq!(jump_target(10, &Op::JmpIf { cond: 0, off: 5 }), Some(16));
        assert_eq!(
            jump_target(
                3,
                &Op::JmpLt {
                    a: 0,
                    b: 1,
                    off: -4
                }
            ),
            Some(0)
        );
        assert_eq!(jump_target(3, &Op::Move { dst: 0, src: 1 }), None);
    }

    #[test]
    fn every_op_has_a_distinct_mnemonic() {
        // A sample covering each *variant*; duplicate mnemonics would make the
        // README's instruction table ambiguous.
        let ops = [
            Op::LoadK { dst: 0, k: 0 },
            Op::LoadInt { dst: 0, imm: 0 },
            Op::LoadBool { dst: 0, val: true },
            Op::LoadUnit { dst: 0 },
            Op::Move { dst: 0, src: 0 },
            Op::Add { dst: 0, a: 0, b: 0 },
            Op::Sub { dst: 0, a: 0, b: 0 },
            Op::Mul { dst: 0, a: 0, b: 0 },
            Op::Div { dst: 0, a: 0, b: 0 },
            Op::Mod { dst: 0, a: 0, b: 0 },
            Op::Neg { dst: 0, src: 0 },
            Op::FAdd { dst: 0, a: 0, b: 0 },
            Op::FSub { dst: 0, a: 0, b: 0 },
            Op::FMul { dst: 0, a: 0, b: 0 },
            Op::FDiv { dst: 0, a: 0, b: 0 },
            Op::FNeg { dst: 0, src: 0 },
            Op::Concat { dst: 0, a: 0, b: 0 },
            Op::Eq { dst: 0, a: 0, b: 0 },
            Op::Ne { dst: 0, a: 0, b: 0 },
            Op::Lt { dst: 0, a: 0, b: 0 },
            Op::Le { dst: 0, a: 0, b: 0 },
            Op::Gt { dst: 0, a: 0, b: 0 },
            Op::Ge { dst: 0, a: 0, b: 0 },
            Op::Not { dst: 0, src: 0 },
            Op::Jmp { off: 0 },
            Op::JmpIf { cond: 0, off: 0 },
            Op::JmpIfNot { cond: 0, off: 0 },
            Op::JmpLt { a: 0, b: 0, off: 0 },
            Op::JmpNotLt { a: 0, b: 0, off: 0 },
            Op::JmpLe { a: 0, b: 0, off: 0 },
            Op::JmpNotLe { a: 0, b: 0, off: 0 },
            Op::JmpEq { a: 0, b: 0, off: 0 },
            Op::JmpNotEq { a: 0, b: 0, off: 0 },
            Op::NewArray {
                dst: 0,
                start: 0,
                n: 0,
            },
            Op::ArrGet {
                dst: 0,
                arr: 0,
                idx: 0,
            },
            Op::ArrSet {
                arr: 0,
                idx: 0,
                val: 0,
            },
            Op::Closure { dst: 0, tmpl: 0 },
            Op::Call {
                dst: 0,
                callee: 0,
                start: 0,
                nargs: 0,
            },
            Op::Ret { src: 0 },
            Op::RetUnit,
            Op::GetUpval { dst: 0, idx: 0 },
            Op::SetUpval { idx: 0, src: 0 },
            Op::GetSelf { dst: 0 },
            Op::GetGlobal { dst: 0, idx: 0 },
            Op::SetGlobal { idx: 0, src: 0 },
            Op::Print { src: 0 },
            Op::Len { dst: 0, src: 0 },
            Op::Push { arr: 0, val: 0 },
            Op::ArrayNew {
                dst: 0,
                n: 0,
                val: 0,
            },
            Op::StrInt { dst: 0, src: 0 },
            Op::StrFloat { dst: 0, src: 0 },
            Op::ToFloat { dst: 0, src: 0 },
            Op::ToInt { dst: 0, src: 0 },
        ];
        let mut names: Vec<&str> = ops.iter().map(|o| o.name()).collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n, "duplicate mnemonic");
        assert_eq!(n, 53, "update this count and the README table together");
    }

    #[test]
    fn operands_render() {
        assert_eq!(Op::Add { dst: 3, a: 1, b: 2 }.operands(), "r3 r1 r2");
        assert_eq!(Op::Jmp { off: -3 }.operands(), "-3");
        assert_eq!(Op::Jmp { off: 3 }.operands(), "+3");
        assert_eq!(
            Op::Call {
                dst: 0,
                callee: 1,
                start: 4,
                nargs: 2
            }
            .operands(),
            "r0 r1 args=r4..+2"
        );
    }
}
