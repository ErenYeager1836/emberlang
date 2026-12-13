//! Intermediate representation: three-address code over basic blocks.
//!
//! The AST is lowered to this before any optimisation or register allocation.
//! The shape is deliberately conventional:
//!
//! * **Three-address.** Every instruction reads virtual registers and writes
//!   at most one. Nested expressions are flattened into a sequence of temps,
//!   which is what makes constant folding and dead-code elimination simple
//!   local rewrites rather than tree surgery.
//! * **Basic blocks with explicit terminators.** All control flow -- `if`,
//!   `while`, `&&`/`||` short-circuiting, `return` -- becomes [`Term::Jump`],
//!   [`Term::Branch`] or [`Term::Ret`]. No structured control flow survives,
//!   so the optimiser only has to reason about a CFG.
//! * **Unbounded virtual registers.** Lowering allocates a fresh vreg per
//!   temporary without worrying about reuse; `regalloc` maps them onto a small
//!   set of physical registers afterwards.
//!
//! Note what the IR does *not* carry: types. Because emberlang does not
//! overload its operators (`+` is int, `+.` is float, `++` is string), the
//! operator alone determines the instruction, so no type information has to
//! survive type checking. Polymorphism is handled entirely by runtime tags.
//!
//! The IR is **not** in SSA form. A source-level variable is one vreg written
//! many times, which keeps lowering straightforward; the cost is that constant
//! propagation has to prove a definition reaches a use, which `opt` does with
//! a dominator tree.

use crate::ast::{BinOp, UnOp};
use std::fmt::Write as _;

pub type VReg = u32;
pub type BlockId = u32;
pub type FuncId = u32;

/// A compile-time constant.
#[derive(Clone, Debug, PartialEq)]
pub enum Const {
    Unit,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

impl Const {
    pub fn type_name(&self) -> &'static str {
        match self {
            Const::Unit => "()",
            Const::Int(_) => "int",
            Const::Float(_) => "float",
            Const::Bool(_) => "bool",
            Const::Str(_) => "string",
        }
    }

    fn render(&self) -> String {
        match self {
            Const::Unit => "()".to_string(),
            Const::Int(n) => n.to_string(),
            Const::Float(x) => crate::gc::format_float(*x),
            Const::Bool(b) => b.to_string(),
            Const::Str(s) => format!("{s:?}"),
        }
    }
}

/// Where a closure's captured value is read from when the closure is created.
///
/// Lua's design: a capture either comes from a local of the enclosing
/// function, or is itself an upvalue of the enclosing function -- which is how
/// capture works through more than one level of nesting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureSrc {
    Local(VReg),
    Upval(u16),
    /// The closure currently executing. Used so a nested `fn` can refer to
    /// itself without capturing its own (not yet initialised) variable slot.
    SelfClosure,
}

/// A built-in function. These are distinct instructions rather than ordinary
/// calls so the VM can run them without building a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Builtin {
    Print,
    Len,
    Push,
    ArrayNew,
    StrInt,
    StrFloat,
    ToFloat,
    ToInt,
}

impl Builtin {
    pub fn from_name(name: &str) -> Option<Builtin> {
        Some(match name {
            "print" => Builtin::Print,
            "len" => Builtin::Len,
            "push" => Builtin::Push,
            "array_new" => Builtin::ArrayNew,
            "str_int" => Builtin::StrInt,
            "str_float" => Builtin::StrFloat,
            "to_float" => Builtin::ToFloat,
            "to_int" => Builtin::ToInt,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Builtin::Print => "print",
            Builtin::Len => "len",
            Builtin::Push => "push",
            Builtin::ArrayNew => "array_new",
            Builtin::StrInt => "str_int",
            Builtin::StrFloat => "str_float",
            Builtin::ToFloat => "to_float",
            Builtin::ToInt => "to_int",
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Builtin::Push | Builtin::ArrayNew => 2,
            _ => 1,
        }
    }

    /// Does this builtin do something beyond computing its result?
    /// Side-effect freedom is what licenses DCE to delete it.
    pub fn has_side_effects(self) -> bool {
        matches!(self, Builtin::Print | Builtin::Push)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Instr {
    Const {
        dst: VReg,
        val: Const,
    },
    Move {
        dst: VReg,
        src: VReg,
    },
    Unary {
        dst: VReg,
        op: UnOp,
        src: VReg,
    },
    Bin {
        dst: VReg,
        op: BinOp,
        lhs: VReg,
        rhs: VReg,
    },
    NewArray {
        dst: VReg,
        elems: Vec<VReg>,
    },
    ArrGet {
        dst: VReg,
        arr: VReg,
        idx: VReg,
    },
    ArrSet {
        arr: VReg,
        idx: VReg,
        val: VReg,
    },
    MakeClosure {
        dst: VReg,
        func: FuncId,
        captures: Vec<CaptureSrc>,
    },
    Call {
        dst: VReg,
        callee: VReg,
        args: Vec<VReg>,
    },
    CallBuiltin {
        dst: VReg,
        builtin: Builtin,
        args: Vec<VReg>,
    },
    GetUpval {
        dst: VReg,
        idx: u16,
    },
    /// Load the currently executing closure (for local recursion).
    GetSelf {
        dst: VReg,
    },
    SetUpval {
        idx: u16,
        src: VReg,
    },
    GetGlobal {
        dst: VReg,
        idx: u32,
    },
    SetGlobal {
        idx: u32,
        src: VReg,
    },
}

impl Instr {
    /// The vreg this instruction defines, if any.
    pub fn dst(&self) -> Option<VReg> {
        match self {
            Instr::Const { dst, .. }
            | Instr::Move { dst, .. }
            | Instr::Unary { dst, .. }
            | Instr::Bin { dst, .. }
            | Instr::NewArray { dst, .. }
            | Instr::ArrGet { dst, .. }
            | Instr::MakeClosure { dst, .. }
            | Instr::Call { dst, .. }
            | Instr::CallBuiltin { dst, .. }
            | Instr::GetUpval { dst, .. }
            | Instr::GetSelf { dst }
            | Instr::GetGlobal { dst, .. } => Some(*dst),
            Instr::ArrSet { .. } | Instr::SetUpval { .. } | Instr::SetGlobal { .. } => None,
        }
    }

    /// Every vreg this instruction reads.
    pub fn uses(&self) -> Vec<VReg> {
        match self {
            Instr::Const { .. }
            | Instr::GetUpval { .. }
            | Instr::GetSelf { .. }
            | Instr::GetGlobal { .. } => Vec::new(),
            Instr::Move { src, .. } | Instr::Unary { src, .. } => vec![*src],
            Instr::SetUpval { src, .. } | Instr::SetGlobal { src, .. } => vec![*src],
            Instr::Bin { lhs, rhs, .. } => vec![*lhs, *rhs],
            Instr::NewArray { elems, .. } => elems.clone(),
            Instr::ArrGet { arr, idx, .. } => vec![*arr, *idx],
            Instr::ArrSet { arr, idx, val } => vec![*arr, *idx, *val],
            // An upvalue capture reads the enclosing closure, not a vreg, so
            // it must not count as a vreg use.
            Instr::MakeClosure { captures, .. } => captures
                .iter()
                .filter_map(|c| match c {
                    CaptureSrc::Local(v) => Some(*v),
                    CaptureSrc::Upval(_) | CaptureSrc::SelfClosure => None,
                })
                .collect(),
            Instr::Call { callee, args, .. } => {
                let mut v = vec![*callee];
                v.extend(args.iter().copied());
                v
            }
            Instr::CallBuiltin { args, .. } => args.clone(),
        }
    }

    /// Rewrite every *use* of `from` to `to`. Destinations are untouched.
    pub fn rename_uses(&mut self, from: VReg, to: VReg) {
        fn swap(v: &mut VReg, from: VReg, to: VReg) {
            if *v == from {
                *v = to;
            }
        }
        match self {
            Instr::Const { .. }
            | Instr::GetUpval { .. }
            | Instr::GetSelf { .. }
            | Instr::GetGlobal { .. } => {}
            Instr::Move { src, .. } | Instr::Unary { src, .. } => swap(src, from, to),
            Instr::SetUpval { src, .. } | Instr::SetGlobal { src, .. } => swap(src, from, to),
            Instr::Bin { lhs, rhs, .. } => {
                swap(lhs, from, to);
                swap(rhs, from, to);
            }
            Instr::NewArray { elems, .. } => {
                elems.iter_mut().for_each(|v| swap(v, from, to));
            }
            Instr::ArrGet { arr, idx, .. } => {
                swap(arr, from, to);
                swap(idx, from, to);
            }
            Instr::ArrSet { arr, idx, val } => {
                swap(arr, from, to);
                swap(idx, from, to);
                swap(val, from, to);
            }
            Instr::MakeClosure { captures, .. } => {
                for c in captures.iter_mut() {
                    if let CaptureSrc::Local(v) = c {
                        swap(v, from, to);
                    }
                }
            }
            Instr::Call { callee, args, .. } => {
                swap(callee, from, to);
                args.iter_mut().for_each(|v| swap(v, from, to));
            }
            Instr::CallBuiltin { args, .. } => {
                args.iter_mut().for_each(|v| swap(v, from, to));
            }
        }
    }

    /// Can this instruction be deleted when its result is unused?
    ///
    /// Anything that writes through a reference, mutates captured or global
    /// state, calls an unknown function, or performs I/O must stay.
    pub fn is_pure(&self) -> bool {
        match self {
            Instr::Const { .. }
            | Instr::Move { .. }
            | Instr::Unary { .. }
            | Instr::Bin { .. }
            | Instr::NewArray { .. }
            | Instr::ArrGet { .. }
            | Instr::MakeClosure { .. }
            | Instr::GetUpval { .. }
            | Instr::GetSelf { .. }
            | Instr::GetGlobal { .. } => true,
            Instr::CallBuiltin { builtin, .. } => !builtin.has_side_effects(),
            // A call can do anything.
            Instr::Call { .. } => false,
            Instr::ArrSet { .. } | Instr::SetUpval { .. } | Instr::SetGlobal { .. } => false,
        }
    }

    /// Can this instruction raise a runtime error even though it is pure?
    ///
    /// Dead-code elimination only removes instructions that are pure *and*
    /// cannot trap, so an optimised program reports exactly the runtime errors
    /// the unoptimised one does. (Constant folding is the opposite case: it
    /// folds only when the result is well defined.)
    pub fn can_trap(&self) -> bool {
        match self {
            Instr::Bin { op, .. } => matches!(op, BinOp::Div | BinOp::Mod) || op.is_comparison(),
            Instr::ArrGet { .. } => true,
            Instr::CallBuiltin { builtin, .. } => matches!(builtin, Builtin::ArrayNew),
            _ => false,
        }
    }

    /// May DCE delete this instruction when its result is unused?
    pub fn is_removable(&self) -> bool {
        self.is_pure() && !self.can_trap()
    }

    fn render(&self) -> String {
        let list = |vs: &[VReg]| {
            vs.iter()
                .map(|v| format!("v{v}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            Instr::Const { dst, val } => format!("v{dst} = const {}", val.render()),
            Instr::Move { dst, src } => format!("v{dst} = move v{src}"),
            Instr::Unary { dst, op, src } => format!("v{dst} = {} v{src}", unop_name(*op)),
            Instr::Bin { dst, op, lhs, rhs } => {
                format!("v{dst} = {} v{lhs}, v{rhs}", binop_name(*op))
            }
            Instr::NewArray { dst, elems } => format!("v{dst} = newarray [{}]", list(elems)),
            Instr::ArrGet { dst, arr, idx } => format!("v{dst} = arrget v{arr}[v{idx}]"),
            Instr::ArrSet { arr, idx, val } => format!("arrset v{arr}[v{idx}] = v{val}"),
            Instr::MakeClosure {
                dst,
                func,
                captures,
            } => {
                let cs = captures
                    .iter()
                    .map(|c| match c {
                        CaptureSrc::Local(v) => format!("local v{v}"),
                        CaptureSrc::Upval(i) => format!("upval {i}"),
                        CaptureSrc::SelfClosure => "self".to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("v{dst} = closure f{func} [{cs}]")
            }
            Instr::Call { dst, callee, args } => format!("v{dst} = call v{callee}({})", list(args)),
            Instr::CallBuiltin { dst, builtin, args } => {
                format!("v{dst} = {}({})", builtin.name(), list(args))
            }
            Instr::GetUpval { dst, idx } => format!("v{dst} = getupval {idx}"),
            Instr::GetSelf { dst } => format!("v{dst} = getself"),
            Instr::SetUpval { idx, src } => format!("setupval {idx} = v{src}"),
            Instr::GetGlobal { dst, idx } => format!("v{dst} = getglobal {idx}"),
            Instr::SetGlobal { idx, src } => format!("setglobal {idx} = v{src}"),
        }
    }
}

pub fn unop_name(op: UnOp) -> &'static str {
    match op {
        UnOp::Neg => "neg",
        UnOp::FNeg => "fneg",
        UnOp::Not => "not",
    }
}

pub fn binop_name(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "add",
        BinOp::Sub => "sub",
        BinOp::Mul => "mul",
        BinOp::Div => "div",
        BinOp::Mod => "mod",
        BinOp::FAdd => "fadd",
        BinOp::FSub => "fsub",
        BinOp::FMul => "fmul",
        BinOp::FDiv => "fdiv",
        BinOp::Concat => "concat",
        BinOp::Eq => "eq",
        BinOp::Ne => "ne",
        BinOp::Lt => "lt",
        BinOp::Le => "le",
        BinOp::Gt => "gt",
        BinOp::Ge => "ge",
    }
}

/// How a block ends. Every block has exactly one terminator.
#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    Jump(BlockId),
    Branch {
        cond: VReg,
        then_blk: BlockId,
        else_blk: BlockId,
    },
    Ret(Option<VReg>),
}

impl Term {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Term::Jump(b) => vec![*b],
            Term::Branch {
                then_blk, else_blk, ..
            } => {
                if then_blk == else_blk {
                    vec![*then_blk]
                } else {
                    vec![*then_blk, *else_blk]
                }
            }
            Term::Ret(_) => Vec::new(),
        }
    }

    pub fn uses(&self) -> Vec<VReg> {
        match self {
            Term::Jump(_) | Term::Ret(None) => Vec::new(),
            Term::Branch { cond, .. } => vec![*cond],
            Term::Ret(Some(v)) => vec![*v],
        }
    }

    pub fn rename_uses(&mut self, from: VReg, to: VReg) {
        match self {
            Term::Jump(_) | Term::Ret(None) => {}
            Term::Branch { cond, .. } => {
                if *cond == from {
                    *cond = to;
                }
            }
            Term::Ret(Some(v)) => {
                if *v == from {
                    *v = to;
                }
            }
        }
    }

    /// Replace every reference to block `from` with `to`.
    pub fn retarget(&mut self, from: BlockId, to: BlockId) {
        match self {
            Term::Jump(b) => {
                if *b == from {
                    *b = to;
                }
            }
            Term::Branch {
                then_blk, else_blk, ..
            } => {
                if *then_blk == from {
                    *then_blk = to;
                }
                if *else_blk == from {
                    *else_blk = to;
                }
            }
            Term::Ret(_) => {}
        }
    }

    fn render(&self) -> String {
        match self {
            Term::Jump(b) => format!("jump bb{b}"),
            Term::Branch {
                cond,
                then_blk,
                else_blk,
            } => {
                format!("branch v{cond} ? bb{then_blk} : bb{else_blk}")
            }
            Term::Ret(Some(v)) => format!("ret v{v}"),
            Term::Ret(None) => "ret".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub id: BlockId,
    pub instrs: Vec<Instr>,
    pub term: Term,
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub n_params: usize,
    pub n_upvals: usize,
    /// Count of virtual registers used. Vregs `0..n_params` are the parameters.
    pub n_vregs: usize,
    pub blocks: Vec<Block>,
}

impl Function {
    /// The entry block is always the first in `blocks`; the optimiser is
    /// careful to preserve that.
    pub fn entry_id(&self) -> BlockId {
        self.blocks[0].id
    }

    pub fn block(&self, id: BlockId) -> &Block {
        self.blocks
            .iter()
            .find(|b| b.id == id)
            .expect("block id present")
    }

    pub fn block_index(&self, id: BlockId) -> Option<usize> {
        self.blocks.iter().position(|b| b.id == id)
    }

    pub fn instr_count(&self) -> usize {
        self.blocks.iter().map(|b| b.instrs.len()).sum()
    }
}

#[derive(Clone, Debug)]
pub struct Program {
    pub funcs: Vec<Function>,
    /// Index of the synthetic function holding top-level code.
    pub entry: FuncId,
    /// Number of global slots that top-level `let` bindings occupy.
    pub n_globals: usize,
    /// Global slot names, parallel to the slot indices, for disassembly.
    pub global_names: Vec<String>,
}

impl Program {
    pub fn instr_count(&self) -> usize {
        self.funcs.iter().map(|f| f.instr_count()).sum()
    }

    pub fn block_count(&self) -> usize {
        self.funcs.iter().map(|f| f.blocks.len()).sum()
    }

    /// Render the whole program as text. This is the optimiser's test
    /// interface: a pass is asserted by diffing the IR before and after.
    pub fn render(&self) -> String {
        let mut out = String::new();
        for (i, f) in self.funcs.iter().enumerate() {
            let _ = writeln!(
                out,
                "fn {} #{i} (params: {}, upvals: {}, vregs: {}){}:",
                f.name,
                f.n_params,
                f.n_upvals,
                f.n_vregs,
                if i as FuncId == self.entry {
                    " [entry]"
                } else {
                    ""
                }
            );
            for b in &f.blocks {
                let _ = writeln!(out, "  bb{}:", b.id);
                for instr in &b.instrs {
                    let _ = writeln!(out, "    {}", instr.render());
                }
                let _ = writeln!(out, "    {}", b.term.render());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dst_and_uses_agree_with_the_instruction_shape() {
        let i = Instr::Bin {
            dst: 3,
            op: BinOp::Add,
            lhs: 1,
            rhs: 2,
        };
        assert_eq!(i.dst(), Some(3));
        assert_eq!(i.uses(), vec![1, 2]);

        let i = Instr::ArrSet {
            arr: 1,
            idx: 2,
            val: 3,
        };
        assert_eq!(i.dst(), None);
        assert_eq!(i.uses(), vec![1, 2, 3]);

        let i = Instr::Const {
            dst: 0,
            val: Const::Int(1),
        };
        assert_eq!(i.dst(), Some(0));
        assert!(i.uses().is_empty());
    }

    #[test]
    fn closure_captures_only_report_local_sources_as_uses() {
        // An upvalue capture reads the enclosing closure, not a vreg. Counting
        // it as a use would make DCE keep a dead register alive.
        let i = Instr::MakeClosure {
            dst: 5,
            func: 1,
            captures: vec![
                CaptureSrc::Local(2),
                CaptureSrc::Upval(0),
                CaptureSrc::Local(3),
            ],
        };
        assert_eq!(i.uses(), vec![2, 3]);
    }

    #[test]
    fn renaming_uses_leaves_destinations_alone() {
        let mut i = Instr::Bin {
            dst: 1,
            op: BinOp::Add,
            lhs: 1,
            rhs: 2,
        };
        i.rename_uses(1, 9);
        assert_eq!(
            i,
            Instr::Bin {
                dst: 1,
                op: BinOp::Add,
                lhs: 9,
                rhs: 2
            }
        );
    }

    #[test]
    fn renaming_covers_every_operand_position() {
        let mut i = Instr::Call {
            dst: 0,
            callee: 1,
            args: vec![1, 2, 1],
        };
        i.rename_uses(1, 7);
        assert_eq!(
            i,
            Instr::Call {
                dst: 0,
                callee: 7,
                args: vec![7, 2, 7]
            }
        );

        let mut i = Instr::MakeClosure {
            dst: 0,
            func: 0,
            captures: vec![CaptureSrc::Local(1), CaptureSrc::Upval(1)],
        };
        i.rename_uses(1, 7);
        assert_eq!(
            i,
            Instr::MakeClosure {
                dst: 0,
                func: 0,
                captures: vec![CaptureSrc::Local(7), CaptureSrc::Upval(1)]
            }
        );

        let mut i = Instr::ArrSet {
            arr: 1,
            idx: 1,
            val: 1,
        };
        i.rename_uses(1, 4);
        assert_eq!(
            i,
            Instr::ArrSet {
                arr: 4,
                idx: 4,
                val: 4
            }
        );
    }

    /// Every instruction variant must be covered by `dst`, `uses` and
    /// `rename_uses` consistently: renaming a vreg must remove it from `uses`.
    #[test]
    fn rename_uses_is_consistent_with_uses_for_every_variant() {
        let variants = vec![
            Instr::Const {
                dst: 0,
                val: Const::Unit,
            },
            Instr::Move { dst: 0, src: 1 },
            Instr::Unary {
                dst: 0,
                op: UnOp::Neg,
                src: 1,
            },
            Instr::Bin {
                dst: 0,
                op: BinOp::Add,
                lhs: 1,
                rhs: 1,
            },
            Instr::NewArray {
                dst: 0,
                elems: vec![1, 1],
            },
            Instr::ArrGet {
                dst: 0,
                arr: 1,
                idx: 1,
            },
            Instr::ArrSet {
                arr: 1,
                idx: 1,
                val: 1,
            },
            Instr::MakeClosure {
                dst: 0,
                func: 0,
                captures: vec![CaptureSrc::Local(1)],
            },
            Instr::Call {
                dst: 0,
                callee: 1,
                args: vec![1],
            },
            Instr::CallBuiltin {
                dst: 0,
                builtin: Builtin::Len,
                args: vec![1],
            },
            Instr::GetUpval { dst: 0, idx: 0 },
            Instr::GetSelf { dst: 0 },
            Instr::SetUpval { idx: 0, src: 1 },
            Instr::GetGlobal { dst: 0, idx: 0 },
            Instr::SetGlobal { idx: 0, src: 1 },
        ];
        for mut i in variants {
            let before = i.uses();
            i.rename_uses(1, 99);
            let after = i.uses();
            assert!(!after.contains(&1), "{i:?} still uses v1 after rename");
            assert_eq!(
                after.iter().filter(|&&v| v == 99).count(),
                before.iter().filter(|&&v| v == 1).count(),
                "{i:?} renamed the wrong number of operands"
            );
        }
    }

    #[test]
    fn purity_classification_protects_side_effects() {
        assert!(Instr::Const {
            dst: 0,
            val: Const::Unit
        }
        .is_pure());
        assert!(Instr::Bin {
            dst: 0,
            op: BinOp::Add,
            lhs: 1,
            rhs: 2
        }
        .is_pure());
        assert!(!Instr::ArrSet {
            arr: 0,
            idx: 1,
            val: 2
        }
        .is_pure());
        assert!(!Instr::Call {
            dst: 0,
            callee: 1,
            args: vec![]
        }
        .is_pure());
        assert!(!Instr::SetGlobal { idx: 0, src: 1 }.is_pure());
        assert!(!Instr::SetUpval { idx: 0, src: 1 }.is_pure());
        // `len` is pure; `print` and `push` are not.
        assert!(Instr::CallBuiltin {
            dst: 0,
            builtin: Builtin::Len,
            args: vec![1]
        }
        .is_pure());
        assert!(!Instr::CallBuiltin {
            dst: 0,
            builtin: Builtin::Print,
            args: vec![1]
        }
        .is_pure());
        assert!(!Instr::CallBuiltin {
            dst: 0,
            builtin: Builtin::Push,
            args: vec![1, 2]
        }
        .is_pure());
    }

    #[test]
    fn terminator_successors() {
        assert_eq!(Term::Jump(3).successors(), vec![3]);
        assert_eq!(
            Term::Branch {
                cond: 0,
                then_blk: 1,
                else_blk: 2
            }
            .successors(),
            vec![1, 2]
        );
        // A branch whose arms coincide has one successor, which matters for
        // edge counting in the optimiser.
        assert_eq!(
            Term::Branch {
                cond: 0,
                then_blk: 1,
                else_blk: 1
            }
            .successors(),
            vec![1]
        );
        assert!(Term::Ret(None).successors().is_empty());
        assert!(Term::Ret(Some(0)).successors().is_empty());
    }

    #[test]
    fn terminator_retargeting() {
        let mut t = Term::Jump(1);
        t.retarget(1, 5);
        assert_eq!(t, Term::Jump(5));

        let mut t = Term::Branch {
            cond: 0,
            then_blk: 1,
            else_blk: 2,
        };
        t.retarget(2, 7);
        assert_eq!(
            t,
            Term::Branch {
                cond: 0,
                then_blk: 1,
                else_blk: 7
            }
        );

        // Both arms pointing at the retargeted block move together.
        let mut t = Term::Branch {
            cond: 0,
            then_blk: 3,
            else_blk: 3,
        };
        t.retarget(3, 8);
        assert_eq!(
            t,
            Term::Branch {
                cond: 0,
                then_blk: 8,
                else_blk: 8
            }
        );

        let mut t = Term::Ret(Some(0));
        t.retarget(0, 9);
        assert_eq!(t, Term::Ret(Some(0)), "ret has no block operands");
    }

    #[test]
    fn builtin_names_round_trip_against_the_typechecker_environment() {
        // The builtin table and the type environment must not drift apart.
        for name in crate::infer::Checker::builtin_names() {
            let b = Builtin::from_name(name).unwrap_or_else(|| panic!("{name} missing from IR"));
            assert_eq!(b.name(), *name);
        }
        assert!(Builtin::from_name("nope").is_none());
    }

    #[test]
    fn rendering_is_readable() {
        let f = Function {
            name: "main".into(),
            n_params: 0,
            n_upvals: 0,
            n_vregs: 3,
            blocks: vec![Block {
                id: 0,
                instrs: vec![
                    Instr::Const {
                        dst: 0,
                        val: Const::Int(1),
                    },
                    Instr::Const {
                        dst: 1,
                        val: Const::Int(2),
                    },
                    Instr::Bin {
                        dst: 2,
                        op: BinOp::Add,
                        lhs: 0,
                        rhs: 1,
                    },
                ],
                term: Term::Ret(Some(2)),
            }],
        };
        let p = Program {
            funcs: vec![f],
            entry: 0,
            n_globals: 0,
            global_names: vec![],
        };
        let text = p.render();
        assert!(
            text.contains("fn main #0 (params: 0, upvals: 0, vregs: 3) [entry]:"),
            "{text}"
        );
        assert!(text.contains("v0 = const 1"), "{text}");
        assert!(text.contains("v2 = add v0, v1"), "{text}");
        assert!(text.contains("ret v2"), "{text}");
        assert_eq!(p.instr_count(), 3);
        assert_eq!(p.block_count(), 1);
    }

    #[test]
    fn constants_render_unambiguously() {
        assert_eq!(Const::Int(1).render(), "1");
        // A float keeps its decimal point so it cannot be mistaken for an int.
        assert_eq!(Const::Float(1.0).render(), "1.0");
        assert_eq!(Const::Str("a\nb".into()).render(), "\"a\\nb\"");
        assert_eq!(Const::Unit.render(), "()");
        assert_eq!(Const::Bool(true).render(), "true");
        assert_eq!(Const::Float(1.0).type_name(), "float");
    }
}
