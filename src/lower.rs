//! Lowering: AST to IR.
//!
//! This pass does three jobs at once.
//!
//! 1. **Flattening.** Nested expressions become a linear sequence of
//!    three-address instructions over fresh virtual registers, and structured
//!    control flow (`if`, `while`, `&&`, `||`, `return`) becomes a CFG of
//!    basic blocks with explicit terminators.
//!
//! 2. **Name resolution.** Every variable reference is classified as a local
//!    (a vreg in the current function), an upvalue (captured from an enclosing
//!    function), a global (a top-level `let`), or a builtin. The type checker
//!    has already proved every name resolves, so a failure here is an internal
//!    compiler error rather than a user-facing one.
//!
//! 3. **Closure conversion.** A lambda becomes a separate [`ir::Function`]
//!    plus a [`ir::Instr::MakeClosure`] that copies the captured values in.
//!    Capture lists are resolved Lua-style: a capture is either a local of the
//!    immediately enclosing function or an upvalue of it, which is what makes
//!    capture work through more than one level of nesting.
//!
//! # Closures capture by value
//!
//! The captured values are copied into the closure when the closure is
//! created. Writing a captured variable inside the closure updates the
//! closure's own copy; it does not write back to the enclosing frame, and two
//! closures made from the same scope do not share captured state. This is a
//! deliberate simplification -- it avoids boxed upvalue cells entirely -- and
//! the tree-walking interpreter implements the same rule so the two back ends
//! agree. See "What this is not" in the README.
//!
//! # Globals
//!
//! A `let` written directly at file scope becomes a global slot rather than a
//! local of the entry function. That is what lets a top-level function refer
//! to itself and to its siblings without capturing anything.

use crate::ast::{self, Block, Expr, ExprKind, LogicOp, Param, Stmt, StmtKind};
use crate::ir::{self, Builtin, CaptureSrc, Const, FuncId, Instr, Term, VReg};
use std::collections::HashMap;

/// Lower a type-checked program to IR.
///
/// # Panics
///
/// Panics if a name does not resolve. That is unreachable for a program that
/// has passed `infer::check`, and lowering an unchecked program is a misuse of
/// the API rather than a supported input.
pub fn lower(program: &ast::Program) -> ir::Program {
    Lowerer::new().lower_more(program)
}

/// Where a resolved name lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Local(VReg),
    Upval(u16),
    /// The closure currently executing (a nested `fn` naming itself).
    SelfClosure,
    Global(u32),
    Builtin(Builtin),
}

/// A block under construction. The terminator is filled in later, and
/// `sealed` records whether it already has one -- emitting a `return` inside
/// an `if` branch seals the block early, and the branch's own `jump` to the
/// join point must not overwrite it.
struct BlockBuilder {
    id: ir::BlockId,
    instrs: Vec<Instr>,
    term: Option<Term>,
}

struct FnBuilder {
    name: String,
    n_params: usize,
    next_vreg: VReg,
    blocks: Vec<BlockBuilder>,
    cur: usize,
    scopes: Vec<HashMap<String, VReg>>,
    /// Captured variables in capture order; the index is the upvalue index.
    upvals: Vec<(String, CaptureSrc)>,
    /// For a function declared with a local `fn name(..)`: its own name. A
    /// reference to it resolves to the running closure rather than to the
    /// enclosing variable slot, which holds nothing yet when the closure is
    /// created (capture is by value).
    self_name: Option<String>,
}

impl FnBuilder {
    fn new(name: String, params: &[Param]) -> Self {
        let mut scope = HashMap::new();
        for (i, p) in params.iter().enumerate() {
            scope.insert(p.name.name.clone(), i as VReg);
        }
        FnBuilder {
            name,
            n_params: params.len(),
            next_vreg: params.len() as VReg,
            blocks: vec![BlockBuilder {
                id: 0,
                instrs: Vec::new(),
                term: None,
            }],
            cur: 0,
            scopes: vec![scope],
            upvals: Vec::new(),
            self_name: None,
        }
    }

    fn new_vreg(&mut self) -> VReg {
        let v = self.next_vreg;
        self.next_vreg += 1;
        v
    }

    fn emit(&mut self, i: Instr) {
        // Instructions after a terminator are unreachable; dropping them here
        // keeps the invariant "a block's terminator is its last instruction".
        if self.blocks[self.cur].term.is_none() {
            self.blocks[self.cur].instrs.push(i);
        }
    }

    fn new_block(&mut self) -> ir::BlockId {
        let id = self.blocks.len() as ir::BlockId;
        self.blocks.push(BlockBuilder {
            id,
            instrs: Vec::new(),
            term: None,
        });
        id
    }

    fn switch_to(&mut self, id: ir::BlockId) {
        self.cur = self
            .blocks
            .iter()
            .position(|b| b.id == id)
            .expect("block exists");
    }

    /// Give the current block a terminator, unless it already has one.
    fn seal(&mut self, t: Term) {
        if self.blocks[self.cur].term.is_none() {
            self.blocks[self.cur].term = Some(t);
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn define_local(&mut self, name: &str) -> VReg {
        let v = self.new_vreg();
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name.to_string(), v);
        v
    }

    fn lookup_local(&self, name: &str) -> Option<VReg> {
        self.scopes.iter().rev().find_map(|s| s.get(name)).copied()
    }

    fn lookup_upval(&self, name: &str) -> Option<u16> {
        self.upvals
            .iter()
            .position(|(n, _)| n == name)
            .map(|i| i as u16)
    }

    fn add_upval(&mut self, name: &str, src: CaptureSrc) -> u16 {
        if let Some(i) = self.lookup_upval(name) {
            return i;
        }
        self.upvals.push((name.to_string(), src));
        (self.upvals.len() - 1) as u16
    }

    fn finish(self) -> ir::Function {
        let blocks = self
            .blocks
            .into_iter()
            .map(|b| ir::Block {
                id: b.id,
                instrs: b.instrs,
                // An unsealed block is unreachable (it follows a `return`).
                // Giving it a plain `ret` keeps the IR well formed; the
                // optimiser's block pruning removes it.
                term: b.term.unwrap_or(Term::Ret(None)),
            })
            .collect();
        ir::Function {
            name: self.name,
            n_params: self.n_params,
            n_upvals: self.upvals.len(),
            n_vregs: self.next_vreg as usize,
            blocks,
        }
    }
}

/// Lowering state that can outlive one program, so the REPL can lower each
/// input into the same function table (closures already in the heap refer to
/// functions by index and must stay valid).
pub struct Lowerer {
    /// Completed functions, indexed by [`FuncId`]. `None` while a function is
    /// still being built, so nested lambdas can reserve their id first.
    funcs: Vec<Option<ir::Function>>,
    /// Functions currently being built, innermost last.
    stack: Vec<FnBuilder>,
    /// Which `funcs` slot each active builder will occupy.
    stack_ids: Vec<FuncId>,
    globals: HashMap<String, u32>,
    global_names: Vec<String>,
    /// Wrapper functions synthesised for builtins used as first-class values,
    /// so `map(str_int, xs)` works. Built at most once per builtin.
    builtin_wrappers: HashMap<Builtin, FuncId>,
    lambda_counter: usize,
}

impl Default for Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl Lowerer {
    pub fn new() -> Self {
        Lowerer {
            funcs: Vec::new(),
            stack: Vec::new(),
            stack_ids: Vec::new(),
            globals: HashMap::new(),
            global_names: Vec::new(),
            builtin_wrappers: HashMap::new(),
            lambda_counter: 0,
        }
    }

    fn f(&mut self) -> &mut FnBuilder {
        self.stack.last_mut().expect("a function is being built")
    }

    fn reserve_func(&mut self) -> FuncId {
        self.funcs.push(None);
        (self.funcs.len() - 1) as FuncId
    }

    /// Lower one more program into the accumulated function table and return
    /// the *whole* table, with `entry` set to this program's top-level code.
    pub fn lower_more(&mut self, program: &ast::Program) -> ir::Program {
        let entry = self.reserve_func();
        self.stack.push(FnBuilder::new("main".to_string(), &[]));
        self.stack_ids.push(entry);

        for stmt in &program.stmts {
            self.stmt(stmt, /*file_scope=*/ true);
        }

        self.f().seal(Term::Ret(None));
        let built = self.stack.pop().expect("entry builder").finish();
        self.stack_ids.pop();
        self.funcs[entry as usize] = Some(built);

        // Clone, do not drain: the table must survive into the next input,
        // because closures already in the heap name functions by index.
        ir::Program {
            funcs: self
                .funcs
                .iter()
                .map(|f| f.clone().expect("function built"))
                .collect(),
            entry,
            n_globals: self.global_names.len(),
            global_names: self.global_names.clone(),
        }
    }

    /// Create a fresh global slot for `name` and make it the one that later
    /// references resolve to.
    ///
    /// Every top-level `let` gets its *own* slot even when it reuses a name.
    /// Sharing one slot per name would let a later redeclaration silently
    /// change what an earlier-defined function sees -- possibly at a different
    /// type, which the type checker never accounted for.
    fn declare_global(&mut self, name: &str) -> u32 {
        let i = self.global_names.len() as u32;
        self.globals.insert(name.to_string(), i);
        self.global_names.push(name.to_string());
        i
    }

    // ---- name resolution -------------------------------------------------

    fn resolve(&mut self, name: &str) -> Place {
        let top = self.stack.len() - 1;
        if let Some(v) = self.stack[top].lookup_local(name) {
            return Place::Local(v);
        }
        if let Some(i) = self.stack[top].lookup_upval(name) {
            return Place::Upval(i);
        }
        if self.stack[top].self_name.as_deref() == Some(name) {
            return Place::SelfClosure;
        }
        if let Some(src) = self.resolve_upvalue(top, name) {
            let i = self.stack[top].add_upval(name, src);
            return Place::Upval(i);
        }
        if let Some(&g) = self.globals.get(name) {
            return Place::Global(g);
        }
        if let Some(b) = Builtin::from_name(name) {
            return Place::Builtin(b);
        }
        unreachable!(
            "unresolved name `{name}` reached lowering; the type checker should have rejected it"
        )
    }

    /// Find `name` in the functions enclosing `level`, threading an upvalue
    /// through every intermediate function on the way.
    ///
    /// Returns how *the function at `level`* should obtain the value: either
    /// directly from a local of its parent, or from an upvalue the parent was
    /// made to capture in turn.
    fn resolve_upvalue(&mut self, level: usize, name: &str) -> Option<CaptureSrc> {
        if level == 0 {
            return None;
        }
        let parent = level - 1;
        if let Some(v) = self.stack[parent].lookup_local(name) {
            return Some(CaptureSrc::Local(v));
        }
        if let Some(i) = self.stack[parent].lookup_upval(name) {
            return Some(CaptureSrc::Upval(i));
        }
        if self.stack[parent].self_name.as_deref() == Some(name) {
            return Some(CaptureSrc::SelfClosure);
        }
        // Not in the parent either: make the parent capture it, then capture
        // the parent's new upvalue.
        let src = self.resolve_upvalue(parent, name)?;
        let i = self.stack[parent].add_upval(name, src);
        Some(CaptureSrc::Upval(i))
    }

    // ---- statements ------------------------------------------------------

    fn stmt(&mut self, stmt: &Stmt, file_scope: bool) {
        match &stmt.kind {
            StmtKind::Let {
                name,
                init,
                recursive,
                ..
            } => {
                // Scoping rule: in `let x = e;` the `x` on the right still
                // means any *outer* `x`, so the initialiser is lowered before
                // the new binding exists. Only a recursive `fn` is visible to
                // its own body.
                let lambda_init = match &init.kind {
                    ExprKind::Lambda { params, body, .. } => Some((params, body)),
                    _ => None,
                };
                if file_scope {
                    // A top-level `fn` calls itself through its global, which
                    // therefore has to exist before the body is lowered.
                    let early = if *recursive {
                        Some(self.declare_global(&name.name))
                    } else {
                        None
                    };
                    let v = match lambda_init {
                        Some((params, body)) => self.lambda(params, body, None, Some(&name.name)),
                        None => self.expr(init),
                    };
                    let g = early.unwrap_or_else(|| self.declare_global(&name.name));
                    self.f().emit(Instr::SetGlobal { idx: g, src: v });
                } else {
                    let v = match lambda_init {
                        Some((params, body)) if *recursive => {
                            self.lambda(params, body, Some(name.name.clone()), Some(&name.name))
                        }
                        Some((params, body)) => self.lambda(params, body, None, Some(&name.name)),
                        None => self.expr(init),
                    };
                    let slot = self.f().define_local(&name.name);
                    self.f().emit(Instr::Move { dst: slot, src: v });
                }
            }

            StmtKind::Assign { name, value } => {
                let v = self.expr(value);
                match self.resolve(&name.name) {
                    Place::Local(slot) => self.f().emit(Instr::Move { dst: slot, src: v }),
                    Place::Upval(i) => self.f().emit(Instr::SetUpval { idx: i, src: v }),
                    Place::Global(g) => self.f().emit(Instr::SetGlobal { idx: g, src: v }),
                    Place::Builtin(_) | Place::SelfClosure => {
                        unreachable!("assignment to a builtin or `fn` should have been rejected")
                    }
                }
            }

            StmtKind::SetIndex {
                array,
                index,
                value,
            } => {
                let a = self.expr(array);
                let i = self.expr(index);
                let v = self.expr(value);
                self.f().emit(Instr::ArrSet {
                    arr: a,
                    idx: i,
                    val: v,
                });
            }

            StmtKind::While { cond, body } => {
                let cond_bb = self.f().new_block();
                let body_bb = self.f().new_block();
                let exit_bb = self.f().new_block();

                self.f().seal(Term::Jump(cond_bb));
                self.f().switch_to(cond_bb);
                let c = self.expr(cond);
                self.f().seal(Term::Branch {
                    cond: c,
                    then_blk: body_bb,
                    else_blk: exit_bb,
                });

                self.f().switch_to(body_bb);
                self.block_value(body);
                self.f().seal(Term::Jump(cond_bb));

                self.f().switch_to(exit_bb);
            }

            StmtKind::Return(value) => {
                let t = match value {
                    Some(e) => {
                        let v = self.expr(e);
                        Term::Ret(Some(v))
                    }
                    None => Term::Ret(None),
                };
                self.f().seal(t);
                // Anything after a `return` is unreachable, but lowering has
                // to put it somewhere well formed.
                let dead = self.f().new_block();
                self.f().switch_to(dead);
            }

            StmtKind::Expr(e) => {
                self.expr(e);
            }
        }
    }

    /// Lower a block and return the vreg holding its value.
    fn block_value(&mut self, b: &Block) -> VReg {
        self.f().push_scope();
        for s in &b.stmts {
            self.stmt(s, /*file_scope=*/ false);
        }
        let v = match &b.tail {
            Some(e) => self.expr(e),
            None => {
                let v = self.f().new_vreg();
                self.f().emit(Instr::Const {
                    dst: v,
                    val: Const::Unit,
                });
                v
            }
        };
        self.f().pop_scope();
        v
    }

    // ---- expressions -----------------------------------------------------

    fn constant(&mut self, c: Const) -> VReg {
        let v = self.f().new_vreg();
        self.f().emit(Instr::Const { dst: v, val: c });
        v
    }

    fn expr(&mut self, e: &Expr) -> VReg {
        match &e.kind {
            ExprKind::Int(n) => self.constant(Const::Int(*n)),
            ExprKind::Float(x) => self.constant(Const::Float(*x)),
            ExprKind::Bool(b) => self.constant(Const::Bool(*b)),
            ExprKind::Str(s) => self.constant(Const::Str(s.clone())),
            ExprKind::Unit => self.constant(Const::Unit),

            ExprKind::Var(name) => match self.resolve(name) {
                Place::Local(v) => v,
                Place::Upval(i) => {
                    let dst = self.f().new_vreg();
                    self.f().emit(Instr::GetUpval { dst, idx: i });
                    dst
                }
                Place::Global(g) => {
                    let dst = self.f().new_vreg();
                    self.f().emit(Instr::GetGlobal { dst, idx: g });
                    dst
                }
                Place::SelfClosure => {
                    let dst = self.f().new_vreg();
                    self.f().emit(Instr::GetSelf { dst });
                    dst
                }
                // A builtin used as a value needs a real closure.
                Place::Builtin(b) => {
                    let func = self.builtin_wrapper(b);
                    let dst = self.f().new_vreg();
                    self.f().emit(Instr::MakeClosure {
                        dst,
                        func,
                        captures: Vec::new(),
                    });
                    dst
                }
            },

            ExprKind::Array(items) => {
                let elems: Vec<VReg> = items.iter().map(|i| self.expr(i)).collect();
                let dst = self.f().new_vreg();
                self.f().emit(Instr::NewArray { dst, elems });
                dst
            }

            ExprKind::Index { array, index } => {
                let arr = self.expr(array);
                let idx = self.expr(index);
                let dst = self.f().new_vreg();
                self.f().emit(Instr::ArrGet { dst, arr, idx });
                dst
            }

            ExprKind::Unary { op, operand } => {
                let src = self.expr(operand);
                let dst = self.f().new_vreg();
                self.f().emit(Instr::Unary { dst, op: *op, src });
                dst
            }

            ExprKind::Binary { op, lhs, rhs, .. } => {
                let l = self.expr(lhs);
                let r = self.expr(rhs);
                let dst = self.f().new_vreg();
                self.f().emit(Instr::Bin {
                    dst,
                    op: *op,
                    lhs: l,
                    rhs: r,
                });
                dst
            }

            // `&&` and `||` short-circuit, so they lower to control flow
            // rather than to an instruction.
            ExprKind::Logical { op, lhs, rhs } => {
                let dst = self.f().new_vreg();
                let l = self.expr(lhs);
                self.f().emit(Instr::Move { dst, src: l });

                let rhs_bb = self.f().new_block();
                let join_bb = self.f().new_block();
                let term = match op {
                    // `a && b`: evaluate `b` only when `a` is true.
                    LogicOp::And => Term::Branch {
                        cond: dst,
                        then_blk: rhs_bb,
                        else_blk: join_bb,
                    },
                    // `a || b`: evaluate `b` only when `a` is false.
                    LogicOp::Or => Term::Branch {
                        cond: dst,
                        then_blk: join_bb,
                        else_blk: rhs_bb,
                    },
                };
                self.f().seal(term);

                self.f().switch_to(rhs_bb);
                let r = self.expr(rhs);
                self.f().emit(Instr::Move { dst, src: r });
                self.f().seal(Term::Jump(join_bb));

                self.f().switch_to(join_bb);
                dst
            }

            ExprKind::Call { callee, args } => self.call(callee, args),

            ExprKind::Lambda { params, body, .. } => self.lambda(params, body, None, None),

            ExprKind::If {
                cond,
                then_block,
                else_block,
            } => {
                let dst = self.f().new_vreg();
                let c = self.expr(cond);
                let then_bb = self.f().new_block();
                let else_bb = self.f().new_block();
                let join_bb = self.f().new_block();
                self.f().seal(Term::Branch {
                    cond: c,
                    then_blk: then_bb,
                    else_blk: else_bb,
                });

                self.f().switch_to(then_bb);
                let tv = self.block_value(then_block);
                self.f().emit(Instr::Move { dst, src: tv });
                self.f().seal(Term::Jump(join_bb));

                self.f().switch_to(else_bb);
                match else_block {
                    Some(b) => {
                        let ev = self.block_value(b);
                        self.f().emit(Instr::Move { dst, src: ev });
                    }
                    None => {
                        self.f().emit(Instr::Const {
                            dst,
                            val: Const::Unit,
                        });
                    }
                }
                self.f().seal(Term::Jump(join_bb));

                self.f().switch_to(join_bb);
                dst
            }

            ExprKind::Block(b) => self.block_value(b),
        }
    }

    fn call(&mut self, callee: &Expr, args: &[Expr]) -> VReg {
        // A direct call to a builtin becomes a dedicated instruction: no
        // closure is allocated and the VM needs no frame.
        if let ExprKind::Var(name) = &callee.kind {
            if let Place::Builtin(b) = self.resolve(name) {
                let argv: Vec<VReg> = args.iter().map(|a| self.expr(a)).collect();
                let dst = self.f().new_vreg();
                self.f().emit(Instr::CallBuiltin {
                    dst,
                    builtin: b,
                    args: argv,
                });
                return dst;
            }
        }
        let c = self.expr(callee);
        let argv: Vec<VReg> = args.iter().map(|a| self.expr(a)).collect();
        let dst = self.f().new_vreg();
        self.f().emit(Instr::Call {
            dst,
            callee: c,
            args: argv,
        });
        dst
    }

    /// `display` names the function in dumps and stack traces; `self_name` is
    /// set only for a local recursive `fn`, which refers to itself by that
    /// name (see `Place::SelfClosure`).
    fn lambda(
        &mut self,
        params: &[Param],
        body: &Block,
        self_name: Option<String>,
        display: Option<&str>,
    ) -> VReg {
        self.lambda_counter += 1;
        let name = match display {
            Some(n) => n.to_string(),
            None => format!("lambda{}", self.lambda_counter),
        };
        let id = self.reserve_func();

        let mut fb = FnBuilder::new(name, params);
        fb.self_name = self_name;
        self.stack.push(fb);
        self.stack_ids.push(id);

        let v = self.block_value(body);
        self.f().seal(Term::Ret(Some(v)));

        let builder = self.stack.pop().expect("lambda builder");
        self.stack_ids.pop();
        let captures: Vec<CaptureSrc> = builder.upvals.iter().map(|(_, s)| *s).collect();
        self.funcs[id as usize] = Some(builder.finish());

        let dst = self.f().new_vreg();
        self.f().emit(Instr::MakeClosure {
            dst,
            func: id,
            captures,
        });
        dst
    }

    /// Synthesise `fn(a, b) { builtin(a, b) }` so a builtin can be passed
    /// around as a value. Cached, so each builtin gets at most one wrapper.
    fn builtin_wrapper(&mut self, b: Builtin) -> FuncId {
        if let Some(&id) = self.builtin_wrappers.get(&b) {
            return id;
        }
        let id = self.reserve_func();
        let arity = b.arity();
        let args: Vec<VReg> = (0..arity as VReg).collect();
        let func = ir::Function {
            name: format!("builtin:{}", b.name()),
            n_params: arity,
            n_upvals: 0,
            n_vregs: arity + 1,
            blocks: vec![ir::Block {
                id: 0,
                instrs: vec![Instr::CallBuiltin {
                    dst: arity as VReg,
                    builtin: b,
                    args,
                }],
                term: Term::Ret(Some(arity as VReg)),
            }],
        };
        self.funcs[id as usize] = Some(func);
        self.builtin_wrappers.insert(b, id);
        id
    }
}

/// Convenience: source text straight to IR, for tests and the `--dump ir` flag.
/// Returns `Err` with rendered diagnostics if the program does not compile.
pub fn lower_source(src: &str) -> Result<ir::Program, Vec<crate::diag::Diagnostic>> {
    let (program, errs) = crate::parser::parse(src);
    if !errs.is_empty() {
        return Err(errs);
    }
    crate::infer::check(&program)?;
    Ok(lower(&program))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ir_of(src: &str) -> ir::Program {
        lower_source(src).unwrap_or_else(|e| {
            panic!(
                "failed to compile {src:?}: {:?}",
                e.iter().map(|d| d.message.clone()).collect::<Vec<_>>()
            )
        })
    }

    fn is_user_fn(f: &&ir::Function) -> bool {
        f.name != "main" && !f.name.starts_with("builtin:")
    }

    fn text_of(src: &str) -> String {
        ir_of(src).render()
    }

    /// The body of the entry function, instructions only.
    fn entry_body(src: &str) -> Vec<String> {
        let p = ir_of(src);
        let f = &p.funcs[p.entry as usize];
        f.blocks
            .iter()
            .flat_map(|b| {
                std::iter::once(format!("bb{}:", b.id))
                    .chain(b.instrs.iter().map(|i| {
                        // Re-render through the public printer.
                        let one = ir::Program {
                            funcs: vec![ir::Function {
                                name: "x".into(),
                                n_params: 0,
                                n_upvals: 0,
                                n_vregs: 0,
                                blocks: vec![ir::Block {
                                    id: 0,
                                    instrs: vec![i.clone()],
                                    term: Term::Ret(None),
                                }],
                            }],
                            entry: 0,
                            n_globals: 0,
                            global_names: vec![],
                        };
                        one.render()
                            .lines()
                            .nth(2)
                            .unwrap_or_default()
                            .trim()
                            .to_string()
                    }))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    // ---- flattening ------------------------------------------------------

    #[test]
    fn nested_arithmetic_flattens_to_three_address_code() {
        let body = entry_body("let x = 1 + 2 * 3;");
        assert_eq!(
            body,
            vec![
                "bb0:",
                "v0 = const 1",
                "v1 = const 2",
                "v2 = const 3",
                "v3 = mul v1, v2",
                "v4 = add v0, v3",
                "setglobal 0 = v4",
            ]
        );
    }

    #[test]
    fn each_operator_gets_its_own_instruction_with_no_type_info() {
        // The point of not overloading operators: the opcode is determined by
        // the token alone.
        assert!(text_of("let x = 1 + 1;").contains("add"));
        assert!(text_of("let x = 1.0 +. 1.0;").contains("fadd"));
        assert!(text_of(r#"let x = "a" ++ "b";"#).contains("concat"));
        assert!(text_of("let x = 1 < 2;").contains("lt"));
        assert!(text_of("let x = -1;").contains("neg"));
        assert!(text_of("let x = -.1.0;").contains("fneg"));
        assert!(text_of("let x = !true;").contains("not"));
    }

    #[test]
    fn arrays_and_indexing() {
        let body = entry_body("let a = [1, 2]; let b = a[0];");
        assert!(
            body.iter().any(|l| l == "v2 = newarray [v0, v1]"),
            "{body:?}"
        );
        assert!(body.iter().any(|l| l.contains("arrget")), "{body:?}");
    }

    #[test]
    fn indexed_assignment_emits_arrset() {
        let t = text_of("let a = [1]; a[0] = 2;");
        assert!(t.contains("arrset"), "{t}");
    }

    // ---- control flow ----------------------------------------------------

    #[test]
    fn if_expression_becomes_a_diamond_with_a_result_register() {
        let body = entry_body("let x = if true { 1 } else { 2 };");
        let joined = body.join("\n");
        let p = ir_of("let x = if true { 1 } else { 2 };");
        assert!(
            p.funcs[0]
                .blocks
                .iter()
                .any(|b| matches!(b.term, Term::Branch { .. })),
            "{}",
            p.render()
        );
        // Both arms move into the same destination register.
        let moves: Vec<&String> = body.iter().filter(|l| l.starts_with("v0 = move")).collect();
        assert_eq!(
            moves.len(),
            2,
            "both arms must write the result reg: {joined}"
        );
        // Four blocks: entry, then, else, join.
        assert_eq!(
            body.iter().filter(|l| l.ends_with(':')).count(),
            4,
            "{joined}"
        );
    }

    #[test]
    fn if_without_else_defaults_the_result_to_unit() {
        let body = entry_body("if true { print(1); }");
        let joined = body.join("\n");
        assert!(joined.contains("const ()"), "{joined}");
    }

    #[test]
    fn while_loop_has_a_condition_block_that_is_branched_back_to() {
        let p = ir_of("let i = 0; while i < 3 { i = i + 1; }");
        let f = &p.funcs[p.entry as usize];
        // The body block must jump back to the condition block, not forward.
        let cond_blk = f
            .blocks
            .iter()
            .find(|b| matches!(b.term, Term::Branch { .. }))
            .expect("a branch block");
        let back_edges = f
            .blocks
            .iter()
            .filter(|b| b.term == Term::Jump(cond_blk.id))
            .count();
        assert!(
            back_edges >= 1,
            "no back edge to the loop condition\n{}",
            p.render()
        );
    }

    #[test]
    fn short_circuit_and_only_evaluates_the_right_side_conditionally() {
        let p = ir_of("fn f(a, b) { a && b } print(f(true, false));");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        // The entry block branches; the right operand lives in a later block.
        assert!(
            matches!(lambda.blocks[0].term, Term::Branch { .. }),
            "{}",
            p.render()
        );
        // `then` is the rhs block for `&&`.
        if let Term::Branch {
            cond,
            then_blk,
            else_blk,
        } = lambda.blocks[0].term
        {
            assert_ne!(then_blk, else_blk);
            // The condition is the same register the result ends up in.
            assert_eq!(cond, 2, "{}", p.render());
        }
    }

    #[test]
    fn short_circuit_or_branches_the_other_way_round() {
        let p = ir_of("fn f(a, b) { a || b } print(f(true, false));");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        let and_p = ir_of("fn f(a, b) { a && b } print(f(true, false));");
        let and_lambda = and_p.funcs.iter().find(is_user_fn).unwrap();
        // `||` and `&&` differ precisely in which arm is the rhs block.
        if let (
            Term::Branch {
                then_blk: or_then,
                else_blk: or_else,
                ..
            },
            Term::Branch {
                then_blk: and_then,
                else_blk: and_else,
                ..
            },
        ) = (&lambda.blocks[0].term, &and_lambda.blocks[0].term)
        {
            assert_eq!((or_then, or_else), (and_else, and_then));
        } else {
            panic!("expected branches");
        }
    }

    #[test]
    fn return_seals_the_block_and_later_code_is_dropped() {
        let p = ir_of("fn f() { return 1; } print(f());");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        assert!(
            lambda
                .blocks
                .iter()
                .any(|b| matches!(b.term, Term::Ret(Some(_)))),
            "{}",
            p.render()
        );
    }

    #[test]
    fn a_return_inside_an_if_branch_is_not_overwritten_by_the_join_jump() {
        // The branch that returns must keep its `ret`; only the other arm
        // jumps to the join block.
        let p = ir_of("fn f(c) { if c { return 1; } 2 } print(f(true));");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        let rets = lambda
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Term::Ret(Some(_))))
            .count();
        assert!(
            rets >= 2,
            "expected an early return and a tail return:\n{}",
            p.render()
        );
    }

    // ---- scoping, globals, closures --------------------------------------

    #[test]
    fn top_level_lets_become_globals() {
        let p = ir_of("let a = 1; let b = 2;");
        assert_eq!(p.n_globals, 2);
        assert_eq!(p.global_names, vec!["a".to_string(), "b".to_string()]);
        assert!(p.render().contains("setglobal 0"), "{}", p.render());
        assert!(p.render().contains("setglobal 1"), "{}", p.render());
    }

    #[test]
    fn a_top_level_function_reads_earlier_globals_via_getglobal() {
        // emberlang has no forward references (the checker rejects them), so
        // a function can only see globals declared above it -- but it must
        // read them through the global table, not capture them.
        let p = ir_of(
            "let base = 10;
             fn add_base(n) { n + base }
             print(add_base(3));",
        );
        let text = p.render();
        assert!(text.contains("getglobal 0"), "{text}");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        assert_eq!(lambda.n_upvals, 0, "a global must not be captured\n{text}");
    }

    #[test]
    fn a_recursive_top_level_function_calls_itself_through_its_global() {
        let p = ir_of("fn f(n) { if n == 0 { 0 } else { f(n - 1) } } print(f(3));");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        assert_eq!(lambda.n_upvals, 0, "{}", p.render());
        assert!(p.render().contains("getglobal 0"), "{}", p.render());
    }

    #[test]
    fn locals_inside_a_function_are_vregs_not_globals() {
        let p = ir_of("fn f() { let x = 1; x } print(f());");
        let lambda = p.funcs.iter().find(is_user_fn).unwrap();
        let text = p.render();
        assert!(lambda.n_vregs >= 1);
        // No global traffic inside the lambda.
        let lambda_text: String = text
            .lines()
            .skip_while(|l| !l.contains(&format!("fn {}", lambda.name)))
            .take_while(|l| !l.starts_with("fn ") || l.contains(&format!("fn {}", lambda.name)))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!lambda_text.contains("setglobal"), "{lambda_text}");
    }

    #[test]
    fn a_closure_captures_an_enclosing_local() {
        let p = ir_of("fn adder(n) { fn(x) { x + n } } print(adder(1)(2));");
        let text = p.render();
        // The outer lambda makes a closure capturing its parameter v0.
        assert!(text.contains("closure f"), "{text}");
        assert!(text.contains("[local v0]"), "{text}");
        // The inner lambda reads it as upvalue 0.
        assert!(text.contains("getupval 0"), "{text}");
        let inner = p.funcs.iter().find(|f| f.n_upvals == 1).unwrap();
        assert_eq!(inner.n_upvals, 1);
    }

    #[test]
    fn capture_threads_through_two_levels_of_nesting() {
        // `n` is a local of `a`, an upvalue of the middle lambda, and an
        // upvalue of the innermost one. The middle lambda must be made to
        // capture it even though it never mentions it itself.
        let p = ir_of(
            "fn a(n) { fn(x) { fn(y) { n + x + y } } }
             print(a(1)(2)(3));",
        );
        let text = p.render();
        assert!(text.contains("[local v0]"), "{text}");
        // Somewhere a closure captures an upvalue of its parent.
        assert!(
            text.contains("upval 0]") || text.contains("upval 0,"),
            "{text}"
        );
        let threaded = p.funcs.iter().filter(|f| f.n_upvals > 0).count();
        assert!(threaded >= 2, "capture did not thread through:\n{text}");
    }

    #[test]
    fn writing_a_captured_variable_uses_setupval() {
        let p = ir_of(
            "fn counter(start) { let n = start; fn(step) { n = n + step; n } }
             let c = counter(0);
             print(c(1));",
        );
        let text = p.render();
        assert!(text.contains("setupval 0"), "{text}");
        assert!(text.contains("getupval 0"), "{text}");
    }

    // ---- builtins --------------------------------------------------------

    #[test]
    fn a_direct_builtin_call_is_a_dedicated_instruction() {
        let t = text_of("print(1);");
        assert!(t.contains("print(v0)"), "{t}");
        assert!(!t.contains("closure"), "no closure should be needed: {t}");
    }

    #[test]
    fn a_builtin_used_as_a_value_gets_a_wrapper_closure() {
        // `map(str_int, xs)` needs `str_int` as a first-class value.
        let p = ir_of(
            r#"
            fn apply(f, x) { f(x) }
            print(apply(str_int, 1));
            "#,
        );
        let text = p.render();
        let wrapper = p
            .funcs
            .iter()
            .find(|f| f.name == "builtin:str_int")
            .unwrap_or_else(|| panic!("no wrapper synthesised:\n{text}"));
        assert_eq!(wrapper.n_params, 1);
        assert!(text.contains("closure f"), "{text}");
    }

    #[test]
    fn builtin_wrappers_are_created_at_most_once() {
        let p = ir_of(
            r#"
            fn apply(f, x) { f(x) }
            print(apply(str_int, 1));
            print(apply(str_int, 2));
            print(apply(str_int, 3));
            "#,
        );
        let n = p
            .funcs
            .iter()
            .filter(|f| f.name == "builtin:str_int")
            .count();
        assert_eq!(n, 1, "{}", p.render());
    }

    #[test]
    fn two_argument_builtins_get_the_right_arity() {
        assert_eq!(Builtin::Push.arity(), 2);
        assert_eq!(Builtin::ArrayNew.arity(), 2);
        assert_eq!(Builtin::Print.arity(), 1);
        let p = ir_of("let a = [1]; push(a, 2); print(a);");
        assert!(p.render().contains("push(v"), "{}", p.render());
    }

    // ---- well-formedness -------------------------------------------------

    /// Structural invariants that the optimiser and register allocator rely on.
    fn check_well_formed(p: &ir::Program) {
        for (fi, f) in p.funcs.iter().enumerate() {
            assert!(!f.blocks.is_empty(), "fn #{fi} has no blocks");
            assert_eq!(f.blocks[0].id, f.entry_id());
            let ids: Vec<ir::BlockId> = f.blocks.iter().map(|b| b.id).collect();
            // Block ids are unique.
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), ids.len(), "fn #{fi} has duplicate block ids");
            for b in &f.blocks {
                // Every successor exists.
                for s in b.term.successors() {
                    assert!(
                        ids.contains(&s),
                        "fn #{fi} bb{} jumps to missing bb{s}",
                        b.id
                    );
                }
                // Every vreg mentioned is in range.
                for i in &b.instrs {
                    for v in i.uses().into_iter().chain(i.dst()) {
                        assert!(
                            (v as usize) < f.n_vregs,
                            "fn #{fi} bb{} uses v{v} but n_vregs is {}",
                            b.id,
                            f.n_vregs
                        );
                    }
                }
                for v in b.term.uses() {
                    assert!((v as usize) < f.n_vregs, "fn #{fi} terminator uses v{v}");
                }
            }
            // Every closure target exists and the capture count matches.
            for b in &f.blocks {
                for i in &b.instrs {
                    if let Instr::MakeClosure { func, captures, .. } = i {
                        let target = p
                            .funcs
                            .get(*func as usize)
                            .unwrap_or_else(|| panic!("fn #{fi} closes over missing f{func}"));
                        assert_eq!(
                            target.n_upvals,
                            captures.len(),
                            "f{func} expects {} upvalues but {} are captured",
                            target.n_upvals,
                            captures.len()
                        );
                    }
                    if let Instr::CallBuiltin { builtin, args, .. } = i {
                        assert_eq!(builtin.arity(), args.len(), "{} arity", builtin.name());
                    }
                    if let Instr::GetUpval { idx, .. } | Instr::SetUpval { idx, .. } = i {
                        assert!(
                            (*idx as usize) < f.n_upvals,
                            "fn #{fi} reads upvalue {idx} of {}",
                            f.n_upvals
                        );
                    }
                    if let Instr::GetGlobal { idx, .. } | Instr::SetGlobal { idx, .. } = i {
                        assert!((*idx as usize) < p.n_globals, "global {idx} out of range");
                    }
                }
            }
        }
        assert!((p.entry as usize) < p.funcs.len());
    }

    #[test]
    fn lowered_programs_are_well_formed() {
        let programs = [
            "",
            "let x = 1;",
            "print(1 + 2 * 3);",
            "let a = [1, 2, 3]; a[0] = 9; print(a);",
            "fn f(x) { x } print(f(1));",
            "fn fib(n) { if n < 2 { n } else { fib(n-1) + fib(n-2) } } print(fib(10));",
            "let i = 0; while i < 10 { i = i + 1; } print(i);",
            "fn adder(n) { fn(x) { x + n } } print(adder(1)(2));",
            "fn a(n) { fn(x) { fn(y) { n + x + y } } } print(a(1)(2)(3));",
            "fn counter(s) { let n = s; fn(k) { n = n + k; n } } let c = counter(0); print(c(1));",
            "print(true && false); print(true || false);",
            "fn f(c) { if c { return 1; } 2 } print(f(true));",
            "fn apply(f, x) { f(x) } print(apply(str_int, 1));",
            "let a = array_new(3, 0); push(a, 4); print(len(a));",
            "print(to_float(1) /. 2.0); print(to_int(1.5));",
            "let x = { let y = 1; y + 1 }; print(x);",
            "fn f() { } f();",
        ];
        for src in programs {
            let p = ir_of(src);
            check_well_formed(&p);
        }
    }

    #[test]
    fn a_large_realistic_program_lowers_and_is_well_formed() {
        let p = ir_of(
            r#"
            fn map(f, xs) {
                let out = array_new(0, f(xs[0]));
                let i = 0;
                while i < len(xs) { push(out, f(xs[i])); i = i + 1; }
                out
            }
            fn sum(xs) {
                let total = 0;
                let i = 0;
                while i < len(xs) { total = total + xs[i]; i = i + 1; }
                total
            }
            fn fib(n) { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }
            let xs = [1, 2, 3, 4, 5];
            print(sum(map(fn(x) { x * 2 }, xs)));
            print(fib(12));
            print(str_int(fib(10)) ++ " done");
            "#,
        );
        check_well_formed(&p);
        assert!(p.funcs.len() >= 4, "{}", p.render());
        assert!(p.instr_count() > 30);
    }

    #[test]
    fn an_empty_program_lowers_to_a_single_returning_block() {
        let p = ir_of("");
        assert_eq!(p.funcs.len(), 1);
        assert_eq!(p.funcs[0].blocks.len(), 1);
        assert_eq!(p.funcs[0].blocks[0].term, Term::Ret(None));
        assert_eq!(p.n_globals, 0);
    }

    #[test]
    fn a_local_recursive_fn_refers_to_itself_via_getself_not_a_stale_capture() {
        // With capture-by-value, capturing `go`'s own slot would copy it
        // *before* it is initialised. The function must instead load the
        // running closure.
        let p = ir_of(
            "fn outer(n) {
                fn go(i) { if i == 0 { 0 } else { i + go(i - 1) } }
                go(n)
             }
             print(outer(5));",
        );
        let go = p.funcs.iter().find(|f| f.name == "go").expect("go lowered");
        assert_eq!(
            go.n_upvals,
            0,
            "self-reference must not be a capture\n{}",
            p.render()
        );
        assert!(p.render().contains("getself"), "{}", p.render());
        check_well_formed(&p);
    }

    #[test]
    fn a_lambda_nested_in_a_local_fn_captures_the_self_closure() {
        let p = ir_of(
            "fn outer(n) {
                fn go(i) { let k = fn(j) { go(j) }; if i == 0 { 0 } else { k(i - 1) } }
                go(n)
             }
             print(outer(3));",
        );
        assert!(p.render().contains("[self]"), "{}", p.render());
        check_well_formed(&p);
    }
}
