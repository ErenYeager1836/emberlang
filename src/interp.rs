//! A tree-walking interpreter over the AST: the benchmark baseline.
//!
//! It exists so the register VM's speedup is measured against something real.
//! To make that comparison honest it implements *exactly the same language*:
//!
//! * operators come from the same [`crate::ops`] module the VM and the
//!   constant folder use;
//! * closures capture by value and mutate their own copy, with the captured
//!   variables living in the closure object so writes persist across calls
//!   (the VM's `SetUpval`);
//! * a local `fn` refers to itself via the running closure, not via a stale
//!   capture;
//! * it uses the same garbage-collected heap, so allocation-heavy programs
//!   pay for collection in both back ends.
//!
//! The differential tests (`tests/differential.rs`) run a large corpus through
//! both back ends and require identical output and identical error messages.
//!
//! # How it is (and is not) slow
//!
//! It is a straightforward interpreter, not a strawman: variables are kept in
//! a per-call `Vec` of `(name, value)` pairs searched innermost-first,
//! scopes are truncation marks (no per-block allocation), names are borrowed
//! `&str` from the AST (no per-call string allocation), and closure free
//! variables are computed once per lambda and cached. What it pays for is what
//! tree-walkers pay for: re-dispatching on every AST node, resolving every
//! variable *by name at runtime*, and walking pointers through a boxed tree.
//! Resolving variables to slots ahead of time would close part of the gap and
//! is listed in the README as a comparison this baseline does not make.
//!
//! # Rooting
//!
//! Unlike the VM, the interpreter holds intermediate values in Rust locals
//! while evaluating siblings (`f(a(), b())` has `a()`'s result live while
//! `b()` runs). Every such value is pushed onto `temps`, which the collector
//! scans, and popped when its operation is finished. A missed push would be a
//! use-after-collect, which the heap reports as a stale-handle dereference; the
//! tests run the whole corpus under GC stress and assert there are none.
//!
//! # Recursion
//!
//! Calls recurse on the Rust stack, so depth is capped (see
//! [`MAX_CALL_DEPTH`]) and callers that want deep recursion should run on a
//! large stack. This is a baseline limitation; the VM has no such limit.

use crate::ast::*;
use crate::gc::{format_float, GcRef, Heap, Obj, Value};
use crate::ir::Builtin;
use crate::ops;
use crate::vm::{RuntimeError, VmConfig};
use std::collections::HashMap;
use std::io::Write;
use std::rc::Rc;

/// Deepest emberlang call chain the interpreter will attempt.
pub const MAX_CALL_DEPTH: usize = 5_000;

/// Closure `func` ids with this bit set denote a builtin, not a lambda.
const BUILTIN_BIT: u32 = 1 << 31;

const ALL_BUILTINS: [Builtin; 8] = [
    Builtin::Print,
    Builtin::Len,
    Builtin::Push,
    Builtin::ArrayNew,
    Builtin::StrInt,
    Builtin::StrFloat,
    Builtin::ToFloat,
    Builtin::ToInt,
];

enum Flow {
    Return(Value),
    Error(RuntimeError),
}

type R<T> = Result<T, Flow>;

fn rt<T>(msg: impl Into<String>) -> R<T> {
    Err(Flow::Error(RuntimeError {
        message: msg.into(),
        trace: Vec::new(),
    }))
}

struct LambdaDef<'p> {
    params: &'p [Param],
    body: &'p Block,
    /// Free variables that resolve to a local of the creating scope, in
    /// capture order. Everything else (globals, builtins) is looked up at
    /// runtime.
    captured: Vec<&'p str>,
    /// Set for a local `fn`: the name under which it sees itself.
    self_name: Option<&'p str>,
}

struct CallFrame<'p> {
    vars: Vec<(&'p str, Value)>,
    closure: Option<GcRef>,
    def: Option<Rc<LambdaDef<'p>>>,
}

pub struct Interp<'p> {
    heap: Heap,
    out: Box<dyn Write>,
    max_depth: usize,
    globals: HashMap<&'p str, Value>,
    frames: Vec<CallFrame<'p>>,
    temps: Vec<Value>,
    lambdas: Vec<Rc<LambdaDef<'p>>>,
    lambda_ids: HashMap<usize, u32>,
    builtin_values: HashMap<usize, Value>,
    /// String literals, allocated once per literal site (like the VM's
    /// constant pool) rather than on every evaluation.
    str_consts: HashMap<usize, Value>,
}

impl<'p> Interp<'p> {
    pub fn new(out: Box<dyn Write>, cfg: VmConfig) -> Self {
        let mut heap = Heap::new();
        heap.set_stress(cfg.gc_stress);
        Interp {
            heap,
            out,
            max_depth: cfg.max_frames.min(MAX_CALL_DEPTH),
            globals: HashMap::new(),
            frames: Vec::new(),
            temps: Vec::new(),
            lambdas: Vec::new(),
            lambda_ids: HashMap::new(),
            builtin_values: HashMap::new(),
            str_consts: HashMap::new(),
        }
    }

    pub fn heap(&self) -> &Heap {
        &self.heap
    }

    pub fn run(&mut self, program: &'p Program) -> Result<(), RuntimeError> {
        self.frames.clear();
        self.frames.push(CallFrame {
            vars: Vec::new(),
            closure: None,
            def: None,
        });
        for s in &program.stmts {
            match self.exec_stmt(s, true) {
                Ok(()) => {}
                Err(Flow::Error(e)) => return Err(e),
                Err(Flow::Return(_)) => unreachable!("the type checker rejects top-level return"),
            }
        }
        Ok(())
    }

    // ---- garbage collection ----------------------------------------------

    fn maybe_gc(&mut self) {
        if !self.heap.should_collect() {
            return;
        }
        let mut roots: Vec<Value> = Vec::new();
        for f in &self.frames {
            roots.extend(f.vars.iter().map(|(_, v)| *v));
            if let Some(c) = f.closure {
                roots.push(Value::Obj(c));
            }
        }
        roots.extend(self.globals.values().copied());
        roots.extend_from_slice(&self.temps);
        roots.extend(self.builtin_values.values().copied());
        roots.extend(self.str_consts.values().copied());
        self.heap.collect(&roots);
    }

    // ---- variables ---------------------------------------------------------

    fn frame(&self) -> &CallFrame<'p> {
        self.frames.last().expect("a frame is always active")
    }

    /// Resolve `name` among the current function's locals, its captured
    /// variables, and its own name -- but not globals.
    fn read_local(&self, name: &str) -> Option<Value> {
        let f = self.frame();
        if let Some((_, v)) = f.vars.iter().rev().find(|(n, _)| *n == name) {
            return Some(*v);
        }
        let def = f.def.as_ref()?;
        let closure = f.closure?;
        if let Some(i) = def.captured.iter().position(|c| *c == name) {
            return match self.heap.get(closure)? {
                Obj::Closure { captures, .. } => captures.get(i).copied(),
                _ => None,
            };
        }
        if def.self_name == Some(name) {
            return Some(Value::Obj(closure));
        }
        None
    }

    fn lookup(&mut self, name: &str) -> R<Value> {
        if let Some(v) = self.read_local(name) {
            return Ok(v);
        }
        if let Some(v) = self.globals.get(name) {
            return Ok(*v);
        }
        if let Some(b) = Builtin::from_name(name) {
            return Ok(self.builtin_value(b));
        }
        rt(format!("internal error: unbound variable `{name}`"))
    }

    fn is_bound(&self, name: &str) -> bool {
        self.read_local(name).is_some() || self.globals.contains_key(name)
    }

    fn assign(&mut self, name: &str, v: Value) -> R<()> {
        let f = self.frames.last_mut().expect("frame");
        if let Some((_, slot)) = f.vars.iter_mut().rev().find(|(n, _)| *n == name) {
            *slot = v;
            return Ok(());
        }
        if let (Some(def), Some(closure)) = (f.def.clone(), f.closure) {
            if let Some(i) = def.captured.iter().position(|c| *c == name) {
                if let Some(Obj::Closure { captures, .. }) = self.heap.get_mut(closure) {
                    captures[i] = v;
                    return Ok(());
                }
            }
        }
        if let Some(slot) = self.globals.get_mut(name) {
            *slot = v;
            return Ok(());
        }
        rt(format!("internal error: assignment to unbound `{name}`"))
    }

    fn builtin_value(&mut self, b: Builtin) -> Value {
        let id = ALL_BUILTINS
            .iter()
            .position(|x| *x == b)
            .expect("known builtin");
        if let Some(v) = self.builtin_values.get(&id) {
            return *v;
        }
        self.maybe_gc();
        let v = self.heap.alloc_closure(BUILTIN_BIT | id as u32, Vec::new());
        self.builtin_values.insert(id, v);
        v
    }

    // ---- statements --------------------------------------------------------

    fn exec_stmt(&mut self, s: &'p Stmt, file_scope: bool) -> R<()> {
        match &s.kind {
            StmtKind::Let {
                name,
                init,
                recursive,
                ..
            } => {
                let v = match &init.kind {
                    ExprKind::Lambda { params, body, .. } => {
                        let self_name = if *recursive && !file_scope {
                            Some(name.name.as_str())
                        } else {
                            None
                        };
                        self.make_closure(init, params, body, self_name)?
                    }
                    _ => self.eval(init)?,
                };
                if file_scope {
                    self.globals.insert(name.name.as_str(), v);
                } else {
                    self.frames
                        .last_mut()
                        .expect("frame")
                        .vars
                        .push((name.name.as_str(), v));
                }
                Ok(())
            }
            StmtKind::Assign { name, value } => {
                let v = self.eval(value)?;
                self.assign(&name.name, v)
            }
            StmtKind::SetIndex {
                array,
                index,
                value,
            } => {
                let a = self.eval(array)?;
                self.temps.push(a);
                let i = self.eval(index)?;
                self.temps.push(i);
                let v = self.eval(value)?;
                self.temps.push(v);
                let res = self.array_set(a, i, v);
                self.temps.truncate(self.temps.len() - 3);
                res
            }
            StmtKind::While { cond, body } => {
                loop {
                    match self.eval(cond)? {
                        Value::Bool(true) => {}
                        Value::Bool(false) => break,
                        v => return rt(format!("type error: condition is {}", v.tag())),
                    }
                    self.eval_block(body)?;
                }
                Ok(())
            }
            StmtKind::Return(value) => {
                let v = match value {
                    Some(e) => self.eval(e)?,
                    None => Value::Unit,
                };
                Err(Flow::Return(v))
            }
            StmtKind::Expr(e) => {
                self.eval(e)?;
                Ok(())
            }
        }
    }

    fn eval_block(&mut self, b: &'p Block) -> R<Value> {
        let mark = self.frame().vars.len();
        for s in &b.stmts {
            self.exec_stmt(s, false)?;
        }
        let v = match &b.tail {
            Some(e) => self.eval(e)?,
            None => Value::Unit,
        };
        self.frames.last_mut().expect("frame").vars.truncate(mark);
        Ok(v)
    }

    // ---- expressions -------------------------------------------------------

    fn eval(&mut self, e: &'p Expr) -> R<Value> {
        match &e.kind {
            ExprKind::Int(n) => Ok(Value::Int(*n)),
            ExprKind::Float(x) => Ok(Value::Float(*x)),
            ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            ExprKind::Unit => Ok(Value::Unit),
            ExprKind::Str(s) => {
                let key = e as *const Expr as usize;
                if let Some(v) = self.str_consts.get(&key) {
                    return Ok(*v);
                }
                self.maybe_gc();
                let v = self.heap.alloc_str(s.clone());
                self.str_consts.insert(key, v);
                Ok(v)
            }
            ExprKind::Var(name) => self.lookup(name),

            ExprKind::Array(items) => {
                let start = self.temps.len();
                for item in items {
                    let v = self.eval(item)?;
                    self.temps.push(v);
                }
                self.maybe_gc();
                let vals = self.temps[start..].to_vec();
                self.temps.truncate(start);
                Ok(self.heap.alloc_array(vals))
            }

            ExprKind::Index { array, index } => {
                let a = self.eval(array)?;
                self.temps.push(a);
                let i = self.eval(index)?;
                self.temps.pop();
                self.array_get(a, i)
            }

            ExprKind::Unary { op, operand } => {
                let v = self.eval(operand)?;
                match (op, v) {
                    (UnOp::Neg, Value::Int(x)) => Ok(Value::Int(x.wrapping_neg())),
                    (UnOp::FNeg, Value::Float(x)) => Ok(Value::Float(-x)),
                    (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
                    (_, v) => rt(format!(
                        "type error: `{}` applied to {}",
                        op.spelling(),
                        v.tag()
                    )),
                }
            }

            ExprKind::Binary { op, lhs, rhs, .. } => {
                let l = self.eval(lhs)?;
                self.temps.push(l);
                let r = self.eval(rhs)?;
                self.temps.push(r);
                let res = self.binop(*op, l, r);
                self.temps.truncate(self.temps.len() - 2);
                res
            }

            ExprKind::Logical { op, lhs, rhs } => {
                let l = match self.eval(lhs)? {
                    Value::Bool(b) => b,
                    v => return rt(format!("type error: operand is {}", v.tag())),
                };
                match (op, l) {
                    (LogicOp::And, false) => Ok(Value::Bool(false)),
                    (LogicOp::Or, true) => Ok(Value::Bool(true)),
                    _ => self.eval(rhs),
                }
            }

            ExprKind::Call { callee, args } => self.eval_call(callee, args),

            ExprKind::Lambda { params, body, .. } => self.make_closure(e, params, body, None),

            ExprKind::If {
                cond,
                then_block,
                else_block,
            } => match self.eval(cond)? {
                Value::Bool(true) => self.eval_block(then_block),
                Value::Bool(false) => match else_block {
                    Some(b) => self.eval_block(b),
                    None => Ok(Value::Unit),
                },
                v => rt(format!("type error: condition is {}", v.tag())),
            },

            ExprKind::Block(b) => self.eval_block(b),
        }
    }

    fn binop(&mut self, op: BinOp, l: Value, r: Value) -> R<Value> {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => match (l, r) {
                (Value::Int(x), Value::Int(y)) => match ops::int_op(op, x, y) {
                    Ok(v) => Ok(Value::Int(v)),
                    Err(e) => rt(e.message()),
                },
                (x, y) => rt(format!(
                    "type error: integer operation on {} and {}",
                    x.tag(),
                    y.tag()
                )),
            },
            BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv => match (l, r) {
                (Value::Float(x), Value::Float(y)) => Ok(Value::Float(ops::float_op(op, x, y))),
                (x, y) => rt(format!(
                    "type error: float operation on {} and {}",
                    x.tag(),
                    y.tag()
                )),
            },
            BinOp::Concat => {
                self.maybe_gc();
                let joined = match (self.heap.as_str(l), self.heap.as_str(r)) {
                    (Some(x), Some(y)) => format!("{x}{y}"),
                    _ => return rt("internal error: `++` on a non-string"),
                };
                Ok(self.heap.alloc_str(joined))
            }
            BinOp::Eq | BinOp::Ne => match self.heap.values_equal(l, r) {
                Ok(eq) => Ok(Value::Bool(eq == (op == BinOp::Eq))),
                Err(e) => rt(e.message()),
            },
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => match self.heap.compare(l, r) {
                Ok(ord) => Ok(Value::Bool(ops::apply_ordering(op, ord))),
                Err(e) => rt(e.message()),
            },
        }
    }

    fn array_get(&self, a: Value, i: Value) -> R<Value> {
        let i = match i {
            Value::Int(i) => i,
            v => return rt(format!("type error: array index is {}", v.tag())),
        };
        match self.heap.as_array(a) {
            Some(items) => match usize::try_from(i).ok().and_then(|u| items.get(u)) {
                Some(v) => Ok(*v),
                None => rt(format!(
                    "array index out of bounds: index {i}, length {}",
                    items.len()
                )),
            },
            None => rt("internal error: indexing a non-array"),
        }
    }

    fn array_set(&mut self, a: Value, i: Value, v: Value) -> R<()> {
        let i = match i {
            Value::Int(i) => i,
            t => return rt(format!("type error: array index is {}", t.tag())),
        };
        match self.heap.as_array_mut(a) {
            Some(items) => {
                let len = items.len();
                match usize::try_from(i).ok().and_then(|u| items.get_mut(u)) {
                    Some(slot) => {
                        *slot = v;
                        Ok(())
                    }
                    None => rt(format!(
                        "array index out of bounds: index {i}, length {len}"
                    )),
                }
            }
            None => rt("internal error: indexing a non-array"),
        }
    }

    // ---- calls and closures ------------------------------------------------

    fn eval_call(&mut self, callee: &'p Expr, args: &'p [Expr]) -> R<Value> {
        let start = self.temps.len();
        // A direct call to a builtin that nothing shadows needs no closure.
        if let ExprKind::Var(name) = &callee.kind {
            if !self.is_bound(name) {
                if let Some(b) = Builtin::from_name(name) {
                    for a in args {
                        let v = self.eval(a)?;
                        self.temps.push(v);
                    }
                    let r = self.call_builtin(b, start);
                    self.temps.truncate(start);
                    return r;
                }
            }
        }
        let c = self.eval(callee)?;
        self.temps.push(c);
        for a in args {
            let v = self.eval(a)?;
            self.temps.push(v);
        }
        let r = self.call_value(c, start + 1);
        self.temps.truncate(start);
        r
    }

    fn call_value(&mut self, callee: Value, argstart: usize) -> R<Value> {
        let cref = match callee {
            Value::Obj(c) => c,
            v => return rt(format!("type error: cannot call {}", v.tag())),
        };
        let func = match self.heap.get(cref) {
            Some(Obj::Closure { func, .. }) => *func,
            _ => return rt("type error: callee is not a function"),
        };
        if func & BUILTIN_BIT != 0 {
            return self.call_builtin(ALL_BUILTINS[(func & !BUILTIN_BIT) as usize], argstart);
        }
        let def = Rc::clone(&self.lambdas[func as usize]);
        if self.frames.len() >= self.max_depth {
            return rt(format!(
                "stack overflow: call depth exceeds {}",
                self.max_depth
            ));
        }
        let mut vars = Vec::with_capacity(def.params.len() + 4);
        for (i, p) in def.params.iter().enumerate() {
            vars.push((p.name.name.as_str(), self.temps[argstart + i]));
        }
        let body = def.body;
        self.frames.push(CallFrame {
            vars,
            closure: Some(cref),
            def: Some(def),
        });
        let tmark = self.temps.len();
        let res = self.eval_block(body);
        self.temps.truncate(tmark);
        self.frames.pop();
        match res {
            Ok(v) | Err(Flow::Return(v)) => Ok(v),
            Err(e) => Err(e),
        }
    }

    fn make_closure(
        &mut self,
        e: &'p Expr,
        params: &'p [Param],
        body: &'p Block,
        self_name: Option<&'p str>,
    ) -> R<Value> {
        let key = e as *const Expr as usize;
        let id = match self.lambda_ids.get(&key) {
            Some(&id) => id,
            None => {
                // First creation of this lambda: decide, once, which of its
                // free variables are locals of the creating scope.
                let captured: Vec<&'p str> = free_vars(params, body)
                    .into_iter()
                    .filter(|n| Some(*n) != self_name)
                    .filter(|n| self.read_local(n).is_some())
                    .collect();
                let id = self.lambdas.len() as u32;
                self.lambdas.push(Rc::new(LambdaDef {
                    params,
                    body,
                    captured,
                    self_name,
                }));
                self.lambda_ids.insert(key, id);
                id
            }
        };
        let def = Rc::clone(&self.lambdas[id as usize]);
        self.maybe_gc();
        let mut caps = Vec::with_capacity(def.captured.len());
        for n in &def.captured {
            match self.read_local(n) {
                Some(v) => caps.push(v),
                None => return rt(format!("internal error: lost captured variable `{n}`")),
            }
        }
        Ok(self.heap.alloc_closure(id, caps))
    }

    fn call_builtin(&mut self, b: Builtin, argstart: usize) -> R<Value> {
        let a0 = self.temps.get(argstart).copied().unwrap_or(Value::Unit);
        let a1 = self.temps.get(argstart + 1).copied().unwrap_or(Value::Unit);
        match b {
            Builtin::Print => {
                let text = self.heap.format(a0);
                if let Err(e) = writeln!(self.out, "{text}") {
                    return rt(format!("failed to write output: {e}"));
                }
                Ok(Value::Unit)
            }
            Builtin::Len => match self.heap.as_array(a0) {
                Some(items) => Ok(Value::Int(items.len() as i64)),
                None => rt("internal error: `len` of a non-array"),
            },
            Builtin::Push => match self.heap.as_array_mut(a0) {
                Some(items) => {
                    items.push(a1);
                    Ok(Value::Unit)
                }
                None => rt("internal error: `push` onto a non-array"),
            },
            Builtin::ArrayNew => {
                let len = match a0 {
                    Value::Int(n) if n < 0 => return rt(format!("array_new: negative length {n}")),
                    Value::Int(n) if n as u64 > VmConfig::default().max_array_len as u64 => {
                        return rt(format!(
                            "array_new: length {n} exceeds the limit of {}",
                            VmConfig::default().max_array_len
                        ))
                    }
                    Value::Int(n) => n as usize,
                    v => return rt(format!("type error: array_new length is {}", v.tag())),
                };
                self.maybe_gc();
                Ok(self.heap.alloc_array(vec![a1; len]))
            }
            Builtin::StrInt => match a0 {
                Value::Int(n) => {
                    self.maybe_gc();
                    Ok(self.heap.alloc_str(n.to_string()))
                }
                v => rt(format!("type error: str_int of {}", v.tag())),
            },
            Builtin::StrFloat => match a0 {
                Value::Float(x) => {
                    self.maybe_gc();
                    Ok(self.heap.alloc_str(format_float(x)))
                }
                v => rt(format!("type error: str_float of {}", v.tag())),
            },
            Builtin::ToFloat => match a0 {
                Value::Int(n) => Ok(Value::Float(n as f64)),
                v => rt(format!("type error: to_float of {}", v.tag())),
            },
            Builtin::ToInt => match a0 {
                Value::Float(x) => Ok(Value::Int(x as i64)),
                v => rt(format!("type error: to_int of {}", v.tag())),
            },
        }
    }
}

// ---- free-variable analysis -------------------------------------------------

/// Names a lambda refers to that it does not itself bind (parameters, `let`s,
/// and the free names of lambdas nested inside it that those do not bind).
fn free_vars<'p>(params: &'p [Param], body: &'p Block) -> Vec<&'p str> {
    let mut bound: Vec<&'p str> = params.iter().map(|p| p.name.name.as_str()).collect();
    let mut free = Vec::new();
    fv_block(body, &mut bound, &mut free);
    free
}

fn note<'p>(name: &'p str, bound: &[&'p str], free: &mut Vec<&'p str>) {
    if !bound.contains(&name) && !free.contains(&name) {
        free.push(name);
    }
}

fn fv_block<'p>(b: &'p Block, bound: &mut Vec<&'p str>, free: &mut Vec<&'p str>) {
    let mark = bound.len();
    for s in &b.stmts {
        fv_stmt(s, bound, free);
    }
    if let Some(t) = &b.tail {
        fv_expr(t, bound, free);
    }
    bound.truncate(mark);
}

fn fv_stmt<'p>(s: &'p Stmt, bound: &mut Vec<&'p str>, free: &mut Vec<&'p str>) {
    match &s.kind {
        StmtKind::Let {
            name,
            init,
            recursive,
            ..
        } => {
            if *recursive {
                bound.push(name.name.as_str());
                fv_expr(init, bound, free);
            } else {
                fv_expr(init, bound, free);
                bound.push(name.name.as_str());
            }
        }
        StmtKind::Assign { name, value } => {
            note(name.name.as_str(), bound, free);
            fv_expr(value, bound, free);
        }
        StmtKind::SetIndex {
            array,
            index,
            value,
        } => {
            fv_expr(array, bound, free);
            fv_expr(index, bound, free);
            fv_expr(value, bound, free);
        }
        StmtKind::While { cond, body } => {
            fv_expr(cond, bound, free);
            fv_block(body, bound, free);
        }
        StmtKind::Return(Some(e)) | StmtKind::Expr(e) => fv_expr(e, bound, free),
        StmtKind::Return(None) => {}
    }
}

fn fv_expr<'p>(e: &'p Expr, bound: &mut Vec<&'p str>, free: &mut Vec<&'p str>) {
    match &e.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Unit => {}
        ExprKind::Var(n) => note(n.as_str(), bound, free),
        ExprKind::Array(items) => items.iter().for_each(|i| fv_expr(i, bound, free)),
        ExprKind::Index { array, index } => {
            fv_expr(array, bound, free);
            fv_expr(index, bound, free);
        }
        ExprKind::Unary { operand, .. } => fv_expr(operand, bound, free),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            fv_expr(lhs, bound, free);
            fv_expr(rhs, bound, free);
        }
        ExprKind::Call { callee, args } => {
            fv_expr(callee, bound, free);
            args.iter().for_each(|a| fv_expr(a, bound, free));
        }
        ExprKind::Lambda { params, body, .. } => {
            let mark = bound.len();
            bound.extend(params.iter().map(|p| p.name.name.as_str()));
            fv_block(body, bound, free);
            bound.truncate(mark);
        }
        ExprKind::If {
            cond,
            then_block,
            else_block,
        } => {
            fv_expr(cond, bound, free);
            fv_block(then_block, bound, free);
            if let Some(b) = else_block {
                fv_block(b, bound, free);
            }
        }
        ExprKind::Block(b) => fv_block(b, bound, free),
    }
}
