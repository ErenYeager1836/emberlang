//! Code generation: allocated IR to bytecode.
//!
//! For each function this runs the register allocator, lays the blocks out in
//! order, and emits one [`Op`] per IR instruction, with these refinements:
//!
//! * **Fall-through.** A jump to the very next block is not emitted, and a
//!   conditional branch emits a single conditional jump when one of its
//!   targets is the next block.
//! * **Compare-and-branch fusion.** `t = a < b; branch t` becomes one
//!   `JmpLt`/`JmpNotLt` when `t` is used nowhere else. That removes both the
//!   boolean materialisation and a dispatch, and is the single most valuable
//!   peephole for loops and recursion (`if n < 2`, `while i < n`).
//!   `a > b` is `b < a` and `a >= b` is `b <= a`; swapping operands cannot
//!   change behaviour because comparison has no side effects and ordering a
//!   NaN is an error either way.
//! * **Move elision.** `move r, r`, which coalescing in the allocator
//!   produces, is not emitted.
//! * **Call windows.** Arguments and array-literal elements are copied into a
//!   window just above the allocator's registers, so the callee's frame can
//!   start there with zero further copying (see `bytecode`).
//! * **Small immediates.** Integers that fit in 32 bits become `LoadInt`; the
//!   rest go through the constant pool, which deduplicates (floats by bit
//!   pattern).

use crate::ast::{BinOp, UnOp};
use crate::bytecode::{CapSrc, Chunk, ClosureTemplate, FuncProto, Op, PoolConst, Reg};
use crate::ir::{self, Builtin, CaptureSrc, Const, Instr, Term, VReg};
use crate::regalloc::{self, AllocError, Allocation};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodegenConfig {
    /// Fuse compare+branch into one instruction. Exposed so the benchmarks can
    /// measure what the fusion buys.
    pub fuse_compare_branch: bool,
}

impl Default for CodegenConfig {
    fn default() -> Self {
        CodegenConfig {
            fuse_compare_branch: true,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum CodegenError {
    TooManyRegisters { func: String },
    TooManyArguments { func: String, n: usize },
    JumpTooFar { func: String },
    TooManyConstants,
}

impl std::fmt::Display for CodegenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodegenError::TooManyRegisters { func } => {
                write!(f, "function `{func}` needs more registers than the VM can address")
            }
            CodegenError::TooManyArguments { func, n } => {
                write!(f, "function `{func}` makes a call with {n} arguments (maximum 255)")
            }
            CodegenError::JumpTooFar { func } => write!(
                f,
                "function `{func}` is too large: a conditional jump spans more than 32767 instructions"
            ),
            CodegenError::TooManyConstants => write!(f, "too many constants"),
        }
    }
}

impl std::error::Error for CodegenError {}

pub fn generate(p: &ir::Program, cfg: CodegenConfig) -> Result<Chunk, CodegenError> {
    let mut pool = Pool::default();
    let mut funcs = Vec::with_capacity(p.funcs.len());
    for f in &p.funcs {
        funcs.push(gen_function(f, cfg, &mut pool)?);
    }
    Ok(Chunk {
        funcs,
        consts: pool.items,
        entry: p.entry as usize,
        n_globals: p.n_globals,
        global_names: p.global_names.clone(),
    })
}

#[derive(Default)]
struct Pool {
    items: Vec<PoolConst>,
    index: HashMap<PoolKey, u32>,
}

#[derive(Hash, PartialEq, Eq)]
enum PoolKey {
    Int(i64),
    Float(u64),
    Str(String),
}

impl Pool {
    fn intern(&mut self, c: PoolConst) -> Result<u32, CodegenError> {
        let key = match &c {
            PoolConst::Int(n) => PoolKey::Int(*n),
            PoolConst::Float(x) => PoolKey::Float(x.to_bits()),
            PoolConst::Str(s) => PoolKey::Str(s.clone()),
        };
        if let Some(&i) = self.index.get(&key) {
            return Ok(i);
        }
        let i = u32::try_from(self.items.len()).map_err(|_| CodegenError::TooManyConstants)?;
        self.items.push(c);
        self.index.insert(key, i);
        Ok(i)
    }
}

/// A conditional jump to be patched once block positions are known.
struct Fixup {
    at: usize,
    target: ir::BlockId,
}

struct Emitter<'a> {
    name: &'a str,
    alloc: &'a Allocation,
    code: Vec<Op>,
    closures: Vec<ClosureTemplate>,
    /// First register above the allocator's: start of the call window.
    window: usize,
    /// Widest window actually used.
    window_used: usize,
    fixups: Vec<Fixup>,
    /// How many times each virtual register is read anywhere in the function.
    uses: &'a [usize],
}

impl Emitter<'_> {
    fn r(&self, v: VReg) -> Reg {
        self.alloc.reg_of[v as usize]
    }

    fn push(&mut self, op: Op) {
        self.code.push(op);
    }

    fn need_window(&mut self, n: usize) -> Result<(), CodegenError> {
        self.window_used = self.window_used.max(n);
        if self.window + n > u16::MAX as usize {
            return Err(CodegenError::TooManyRegisters {
                func: self.name.to_string(),
            });
        }
        Ok(())
    }

    /// Copy `vs` into the window and return its start register.
    fn stage(&mut self, vs: &[VReg]) -> Result<Reg, CodegenError> {
        self.need_window(vs.len())?;
        for (i, v) in vs.iter().enumerate() {
            let dst = (self.window + i) as Reg;
            let src = self.r(*v);
            if dst != src {
                self.push(Op::Move { dst, src });
            }
        }
        Ok(self.window as Reg)
    }

    fn jump_to(&mut self, target: ir::BlockId) {
        self.fixups.push(Fixup {
            at: self.code.len(),
            target,
        });
        self.code.push(Op::Jmp { off: 0 });
    }
}

fn gen_function(
    f: &ir::Function,
    cfg: CodegenConfig,
    pool: &mut Pool,
) -> Result<FuncProto, CodegenError> {
    let alloc = regalloc::allocate(f).map_err(|e| match e {
        AllocError::TooManyRegisters => CodegenError::TooManyRegisters {
            func: f.name.clone(),
        },
    })?;

    // Use counts, to know when a comparison feeds only its branch.
    let mut uses = vec![0usize; f.n_vregs];
    for b in &f.blocks {
        for i in &b.instrs {
            for u in i.uses() {
                uses[u as usize] += 1;
            }
        }
        for u in b.term.uses() {
            uses[u as usize] += 1;
        }
    }

    let mut em = Emitter {
        name: &f.name,
        alloc: &alloc,
        code: Vec::new(),
        closures: Vec::new(),
        window: alloc.n_regs,
        window_used: 0,
        fixups: Vec::new(),
        uses: &uses,
    };
    let mut block_pc: HashMap<ir::BlockId, usize> = HashMap::new();
    // Each fixup is `(index of op, target block, relative-jump width)`.
    let mut conditional_fixups: Vec<(usize, ir::BlockId)> = Vec::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        block_pc.insert(b.id, em.code.len());
        let next = f.blocks.get(bi + 1).map(|n| n.id);

        // Decide whether the last instruction can fuse into the branch.
        let mut body: &[Instr] = &b.instrs;
        let mut fused: Option<(BinOp, VReg, VReg)> = None;
        if cfg.fuse_compare_branch {
            if let Term::Branch { cond, .. } = &b.term {
                if let Some(Instr::Bin { dst, op, lhs, rhs }) = b.instrs.last() {
                    if dst == cond
                        && uses[*cond as usize] == 1
                        && matches!(
                            op,
                            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
                        )
                    {
                        fused = Some((*op, *lhs, *rhs));
                        body = &b.instrs[..b.instrs.len() - 1];
                    }
                }
            }
        }

        for i in body {
            gen_instr(&mut em, i, pool, f)?;
        }

        match &b.term {
            Term::Ret(Some(v)) => {
                let src = em.r(*v);
                em.push(Op::Ret { src });
            }
            Term::Ret(None) => em.push(Op::RetUnit),
            Term::Jump(t) => {
                if Some(*t) != next {
                    em.jump_to(*t);
                }
            }
            Term::Branch {
                cond,
                then_blk,
                else_blk,
            } => {
                // Which sense to jump on, given which successor falls through.
                let (jump_target, jump_when_true) = if Some(*then_blk) == next {
                    (*else_blk, false)
                } else {
                    (*then_blk, true)
                };
                let emit_cond = |em: &mut Emitter, cf: &mut Vec<(usize, ir::BlockId)>| {
                    cf.push((em.code.len(), jump_target));
                    match fused {
                        Some((op, a, b)) => {
                            let (a, b) = (em.r(a), em.r(b));
                            em.push(fused_op(op, a, b, jump_when_true));
                        }
                        None => {
                            let cond = em.r(*cond);
                            em.push(if jump_when_true {
                                Op::JmpIf { cond, off: 0 }
                            } else {
                                Op::JmpIfNot { cond, off: 0 }
                            });
                        }
                    }
                };
                emit_cond(&mut em, &mut conditional_fixups);
                // Neither successor was the next block: jump explicitly to the
                // one the conditional did not take.
                if Some(*then_blk) != next && Some(*else_blk) != next {
                    em.jump_to(*else_blk);
                }
            }
        }
    }

    // Patch every jump now that block positions are known.
    let jump_err = || CodegenError::JumpTooFar {
        func: f.name.clone(),
    };
    for fx in &em.fixups {
        let target = block_pc[&fx.target] as i64;
        let off = target - (fx.at as i64 + 1);
        let off32 = i32::try_from(off).map_err(|_| jump_err())?;
        em.code[fx.at] = Op::Jmp { off: off32 };
    }
    for (at, tgt) in &conditional_fixups {
        let target = block_pc[tgt] as i64;
        let off = target - (*at as i64 + 1);
        em.code[*at] = match em.code[*at] {
            Op::JmpIf { cond, .. } => Op::JmpIf {
                cond,
                off: i32::try_from(off).map_err(|_| jump_err())?,
            },
            Op::JmpIfNot { cond, .. } => Op::JmpIfNot {
                cond,
                off: i32::try_from(off).map_err(|_| jump_err())?,
            },
            other => {
                let o = i16::try_from(off).map_err(|_| jump_err())?;
                with_offset(other, o)
            }
        };
    }

    Ok(FuncProto {
        name: f.name.clone(),
        n_params: f.n_params,
        n_upvals: f.n_upvals,
        frame_size: em.window + em.window_used,
        n_regs: em.window,
        code: em.code,
        closures: em.closures,
    })
}

/// The fused compare-and-branch for `op`, jumping when the comparison's truth
/// equals `when_true`.
fn fused_op(op: BinOp, a: Reg, b: Reg, when_true: bool) -> Op {
    // Gt/Ge are Lt/Le with swapped operands.
    let (op, a, b) = match op {
        BinOp::Gt => (BinOp::Lt, b, a),
        BinOp::Ge => (BinOp::Le, b, a),
        o => (o, a, b),
    };
    match (op, when_true) {
        (BinOp::Lt, true) => Op::JmpLt { a, b, off: 0 },
        (BinOp::Lt, false) => Op::JmpNotLt { a, b, off: 0 },
        (BinOp::Le, true) => Op::JmpLe { a, b, off: 0 },
        (BinOp::Le, false) => Op::JmpNotLe { a, b, off: 0 },
        (BinOp::Eq, true) | (BinOp::Ne, false) => Op::JmpEq { a, b, off: 0 },
        (BinOp::Eq, false) | (BinOp::Ne, true) => Op::JmpNotEq { a, b, off: 0 },
        _ => unreachable!("only comparisons are fused"),
    }
}

fn with_offset(op: Op, off: i16) -> Op {
    match op {
        Op::JmpLt { a, b, .. } => Op::JmpLt { a, b, off },
        Op::JmpNotLt { a, b, .. } => Op::JmpNotLt { a, b, off },
        Op::JmpLe { a, b, .. } => Op::JmpLe { a, b, off },
        Op::JmpNotLe { a, b, .. } => Op::JmpNotLe { a, b, off },
        Op::JmpEq { a, b, .. } => Op::JmpEq { a, b, off },
        Op::JmpNotEq { a, b, .. } => Op::JmpNotEq { a, b, off },
        other => unreachable!("{other:?} is not a fused jump"),
    }
}

fn gen_instr(
    em: &mut Emitter,
    i: &Instr,
    pool: &mut Pool,
    f: &ir::Function,
) -> Result<(), CodegenError> {
    match i {
        Instr::Const { dst, val } => {
            let dst = em.r(*dst);
            let op = match val {
                Const::Unit => Op::LoadUnit { dst },
                Const::Bool(b) => Op::LoadBool { dst, val: *b },
                Const::Int(n) => match i32::try_from(*n) {
                    Ok(imm) => Op::LoadInt { dst, imm },
                    Err(_) => Op::LoadK {
                        dst,
                        k: pool.intern(PoolConst::Int(*n))?,
                    },
                },
                Const::Float(x) => Op::LoadK {
                    dst,
                    k: pool.intern(PoolConst::Float(*x))?,
                },
                Const::Str(s) => Op::LoadK {
                    dst,
                    k: pool.intern(PoolConst::Str(s.clone()))?,
                },
            };
            em.push(op);
        }
        Instr::Move { dst, src } => {
            let (dst, src) = (em.r(*dst), em.r(*src));
            if dst != src {
                em.push(Op::Move { dst, src });
            }
        }
        Instr::Unary { dst, op, src } => {
            let (dst, src) = (em.r(*dst), em.r(*src));
            em.push(match op {
                UnOp::Neg => Op::Neg { dst, src },
                UnOp::FNeg => Op::FNeg { dst, src },
                UnOp::Not => Op::Not { dst, src },
            });
        }
        Instr::Bin { dst, op, lhs, rhs } => {
            let (dst, a, b) = (em.r(*dst), em.r(*lhs), em.r(*rhs));
            em.push(match op {
                BinOp::Add => Op::Add { dst, a, b },
                BinOp::Sub => Op::Sub { dst, a, b },
                BinOp::Mul => Op::Mul { dst, a, b },
                BinOp::Div => Op::Div { dst, a, b },
                BinOp::Mod => Op::Mod { dst, a, b },
                BinOp::FAdd => Op::FAdd { dst, a, b },
                BinOp::FSub => Op::FSub { dst, a, b },
                BinOp::FMul => Op::FMul { dst, a, b },
                BinOp::FDiv => Op::FDiv { dst, a, b },
                BinOp::Concat => Op::Concat { dst, a, b },
                BinOp::Eq => Op::Eq { dst, a, b },
                BinOp::Ne => Op::Ne { dst, a, b },
                BinOp::Lt => Op::Lt { dst, a, b },
                BinOp::Le => Op::Le { dst, a, b },
                BinOp::Gt => Op::Gt { dst, a, b },
                BinOp::Ge => Op::Ge { dst, a, b },
            });
        }
        Instr::NewArray { dst, elems } => {
            let start = em.stage(elems)?;
            let dst = em.r(*dst);
            em.push(Op::NewArray {
                dst,
                start,
                n: elems.len() as u16,
            });
        }
        Instr::ArrGet { dst, arr, idx } => {
            let (dst, arr, idx) = (em.r(*dst), em.r(*arr), em.r(*idx));
            em.push(Op::ArrGet { dst, arr, idx });
        }
        Instr::ArrSet { arr, idx, val } => {
            let (arr, idx, val) = (em.r(*arr), em.r(*idx), em.r(*val));
            em.push(Op::ArrSet { arr, idx, val });
        }
        Instr::MakeClosure {
            dst,
            func,
            captures,
        } => {
            let caps = captures
                .iter()
                .map(|c| match c {
                    CaptureSrc::Local(v) => CapSrc::Reg(em.r(*v)),
                    CaptureSrc::Upval(u) => CapSrc::Upval(*u),
                    CaptureSrc::SelfClosure => CapSrc::SelfClosure,
                })
                .collect();
            let tmpl = em.closures.len() as u32;
            em.closures.push(ClosureTemplate { func: *func, caps });
            let dst = em.r(*dst);
            em.push(Op::Closure { dst, tmpl });
        }
        Instr::Call { dst, callee, args } => {
            if args.len() > u8::MAX as usize {
                return Err(CodegenError::TooManyArguments {
                    func: f.name.clone(),
                    n: args.len(),
                });
            }
            let start = em.stage(args)?;
            // Keep the window at least one wide so a zero-argument call still
            // has a well-defined frame start inside the frame.
            em.need_window(args.len().max(1))?;
            let (dst, callee) = (em.r(*dst), em.r(*callee));
            em.push(Op::Call {
                dst,
                callee,
                start,
                nargs: args.len() as u8,
            });
        }
        Instr::CallBuiltin { dst, builtin, args } => {
            let d = em.r(*dst);
            let a = |k: usize| em.r(args[k]);
            let op = match builtin {
                Builtin::Print => Op::Print { src: a(0) },
                Builtin::Len => Op::Len { dst: d, src: a(0) },
                Builtin::Push => Op::Push {
                    arr: a(0),
                    val: a(1),
                },
                Builtin::ArrayNew => Op::ArrayNew {
                    dst: d,
                    n: a(0),
                    val: a(1),
                },
                Builtin::StrInt => Op::StrInt { dst: d, src: a(0) },
                Builtin::StrFloat => Op::StrFloat { dst: d, src: a(0) },
                Builtin::ToFloat => Op::ToFloat { dst: d, src: a(0) },
                Builtin::ToInt => Op::ToInt { dst: d, src: a(0) },
            };
            em.push(op);
            // `print` and `push` evaluate to `()`. The VM instruction has no
            // destination, so the unit value is materialised only when
            // something actually reads it -- almost never, since both are
            // normally called for effect.
            if matches!(builtin, Builtin::Print | Builtin::Push) && em.uses[*dst as usize] > 0 {
                em.push(Op::LoadUnit { dst: d });
            }
        }
        Instr::GetUpval { dst, idx } => {
            let dst = em.r(*dst);
            em.push(Op::GetUpval { dst, idx: *idx });
        }
        Instr::SetUpval { idx, src } => {
            let src = em.r(*src);
            em.push(Op::SetUpval { idx: *idx, src });
        }
        Instr::GetSelf { dst } => {
            let dst = em.r(*dst);
            em.push(Op::GetSelf { dst });
        }
        Instr::GetGlobal { dst, idx } => {
            let dst = em.r(*dst);
            em.push(Op::GetGlobal { dst, idx: *idx });
        }
        Instr::SetGlobal { idx, src } => {
            let src = em.r(*src);
            em.push(Op::SetGlobal { idx: *idx, src });
        }
    }
    Ok(())
}
