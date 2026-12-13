//! The register-based bytecode VM.
//!
//! One loop, one `match` per instruction, no recursion: Rust's stack depth
//! does not grow with the program's call depth because emberlang calls are
//! frames on an explicit [`Frame`] stack over a single register file.
//!
//! # Rooting
//!
//! Garbage collection runs only at allocating instructions (`NewArray`,
//! `Closure`, `Concat`, `ArrayNew`, `StrInt`, `StrFloat`), and always
//! *before* the instruction reads its operands or creates its result. At that
//! moment every live value is in a register, a global, the constant pool, or
//! a frame's closure -- there are no temporaries held in Rust locals -- so the
//! root set is simply those four things. That discipline is what makes the
//! collector safe without a shadow stack; the test-suite verifies it by
//! running programs with `gc_stress` (a collection before *every* allocation)
//! and asserting identical output and zero stale-handle dereferences.
//!
//! Registers above the current frame are not roots, and a callee's frame is
//! cleared on entry (except its arguments), so a dead frame's leftovers cannot
//! retain garbage past its return.

use crate::ast::BinOp;
use crate::bytecode::{CapSrc, Chunk, Op, PoolConst};
use crate::gc::{format_float, GcRef, Heap, Obj, Value};
use crate::ops;
use std::cmp::Ordering;
use std::fmt;
use std::io::Write;
use std::rc::Rc;

#[derive(Clone, Copy, Debug)]
pub struct VmConfig {
    /// Maximum call depth.
    pub max_frames: usize,
    /// Maximum register-file size, in values.
    pub max_stack_slots: usize,
    /// Longest array `array_new`/`push` will build.
    pub max_array_len: usize,
    /// Collect before every allocation. For tests only; very slow.
    pub gc_stress: bool,
}

impl Default for VmConfig {
    fn default() -> Self {
        VmConfig {
            max_frames: 100_000,
            max_stack_slots: 8 * 1024 * 1024,
            max_array_len: 1 << 27,
            gc_stress: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeError {
    pub message: String,
    /// Innermost call first.
    pub trace: Vec<String>,
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "runtime error: {}", self.message)?;
        for line in &self.trace {
            write!(f, "\n  {line}")?;
        }
        Ok(())
    }
}

impl std::error::Error for RuntimeError {}

struct Frame {
    proto: usize,
    /// Index of the next instruction to run when this frame resumes.
    pc: usize,
    base: usize,
    /// Register of the *caller's* frame that receives the return value.
    ret_dst: u16,
    closure: Option<GcRef>,
}

pub struct Vm {
    heap: Heap,
    chunk: Rc<Chunk>,
    const_vals: Vec<Value>,
    globals: Vec<Value>,
    regs: Vec<Value>,
    frames: Vec<Frame>,
    out: Box<dyn Write>,
    cfg: VmConfig,
}

impl Vm {
    pub fn new(chunk: Chunk, out: Box<dyn Write>, cfg: VmConfig) -> Vm {
        let mut heap = Heap::new();
        heap.set_stress(cfg.gc_stress);
        let const_vals = chunk
            .consts
            .iter()
            .map(|c| match c {
                PoolConst::Int(n) => Value::Int(*n),
                PoolConst::Float(x) => Value::Float(*x),
                // String constants are allocated once and rooted for the
                // program's lifetime, so `LoadK` never allocates.
                PoolConst::Str(s) => heap.alloc_str(s.clone()),
            })
            .collect();
        let globals = vec![Value::Unit; chunk.n_globals];
        Vm {
            heap,
            chunk: Rc::new(chunk),
            const_vals,
            globals,
            regs: Vec::new(),
            frames: Vec::new(),
            out,
            cfg,
        }
    }

    pub fn heap(&self) -> &Heap {
        &self.heap
    }

    /// Replace the program with an extension of it, keeping the heap and every
    /// global.
    ///
    /// For the REPL: each input is compiled into the *same* function table
    /// (closures already in the heap name functions by index), so the new
    /// chunk's functions and constant pool must begin with the old ones.
    /// Panics if they do not, since continuing would silently run the wrong
    /// code.
    pub fn load_chunk(&mut self, chunk: Chunk) {
        assert!(
            chunk.funcs.len() >= self.chunk.funcs.len()
                && chunk.consts.len() >= self.chunk.consts.len()
                && chunk.consts[..self.chunk.consts.len()]
                    .iter()
                    .zip(self.chunk.consts.iter())
                    .all(|(a, b)| pool_const_identical(a, b)),
            "load_chunk: new chunk does not extend the old one"
        );
        for c in &chunk.consts[self.const_vals.len()..] {
            let v = match c {
                PoolConst::Int(n) => Value::Int(*n),
                PoolConst::Float(x) => Value::Float(*x),
                PoolConst::Str(s) => self.heap.alloc_str(s.clone()),
            };
            self.const_vals.push(v);
        }
        self.globals.resize(chunk.n_globals, Value::Unit);
        self.chunk = Rc::new(chunk);
    }

    pub fn heap_mut(&mut self) -> &mut Heap {
        &mut self.heap
    }

    /// Current value of a top-level binding, for the REPL and tests.
    pub fn global(&self, name: &str) -> Option<Value> {
        // The latest binding of the name (the REPL may have redefined it).
        let i = self.chunk.global_names.iter().rposition(|n| n == name)?;
        self.globals.get(i).copied()
    }

    /// Run the program's entry function to completion.
    pub fn run(&mut self) -> Result<(), RuntimeError> {
        let entry = self.chunk.entry;
        let size = self.chunk.funcs[entry].frame_size;
        if self.regs.len() < size {
            self.regs.resize(size, Value::Unit);
        }
        self.frames.clear();
        self.frames.push(Frame {
            proto: entry,
            pc: 0,
            base: 0,
            ret_dst: 0,
            closure: None,
        });
        self.execute()
    }

    fn execute(&mut self) -> Result<(), RuntimeError> {
        let chunk = Rc::clone(&self.chunk);
        let Vm {
            heap,
            const_vals,
            globals,
            regs,
            frames,
            out,
            cfg,
            ..
        } = self;
        let cfg = *cfg;

        let top = frames.last().expect("a frame is pushed before execute");
        let mut cur = top.proto;
        let mut base = top.base;
        let mut pc = top.pc;
        let mut closure = top.closure;
        let mut code: &[Op] = &chunk.funcs[cur].code;

        macro_rules! r {
            ($x:expr) => {
                regs[base + $x as usize]
            };
        }
        macro_rules! throw {
            ($($arg:tt)*) => {{
                frames.last_mut().expect("frame").pc = pc;
                return Err(make_error(&chunk, frames, format!($($arg)*)));
            }};
        }
        macro_rules! maybe_gc {
            () => {
                if heap.should_collect() {
                    let top_slot = base + chunk.funcs[cur].frame_size;
                    collect_garbage(heap, &regs[..top_slot], frames, globals, const_vals);
                }
            };
        }
        macro_rules! int_arith {
            ($dst:expr, $a:expr, $b:expr, $f:expr) => {
                match (r!($a), r!($b)) {
                    (Value::Int(x), Value::Int(y)) => r!($dst) = Value::Int($f(x, y)),
                    (x, y) => throw!(
                        "type error: integer operation on {} and {}",
                        x.tag(),
                        y.tag()
                    ),
                }
            };
        }
        macro_rules! int_div {
            ($dst:expr, $a:expr, $b:expr, $op:expr) => {
                match (r!($a), r!($b)) {
                    (Value::Int(x), Value::Int(y)) => match ops::int_op($op, x, y) {
                        Ok(v) => r!($dst) = Value::Int(v),
                        Err(e) => throw!("{}", e.message()),
                    },
                    (x, y) => throw!(
                        "type error: integer operation on {} and {}",
                        x.tag(),
                        y.tag()
                    ),
                }
            };
        }
        macro_rules! float_arith {
            ($dst:expr, $a:expr, $b:expr, $op:expr) => {
                match (r!($a), r!($b)) {
                    (Value::Float(x), Value::Float(y)) => {
                        r!($dst) = Value::Float(ops::float_op($op, x, y))
                    }
                    (x, y) => throw!("type error: float operation on {} and {}", x.tag(), y.tag()),
                }
            };
        }
        macro_rules! cmp {
            ($f:ident, $a:expr, $b:expr) => {
                match $f(heap, r!($a), r!($b)) {
                    Ok(v) => v,
                    Err(m) => throw!("{}", m),
                }
            };
        }
        macro_rules! jump {
            ($off:expr) => {
                pc = (pc as i64 + $off as i64) as usize
            };
        }

        loop {
            let op = code[pc];
            pc += 1;
            match op {
                Op::LoadK { dst, k } => r!(dst) = const_vals[k as usize],
                Op::LoadInt { dst, imm } => r!(dst) = Value::Int(imm as i64),
                Op::LoadBool { dst, val } => r!(dst) = Value::Bool(val),
                Op::LoadUnit { dst } => r!(dst) = Value::Unit,
                Op::Move { dst, src } => r!(dst) = r!(src),

                Op::Add { dst, a, b } => int_arith!(dst, a, b, i64::wrapping_add),
                Op::Sub { dst, a, b } => int_arith!(dst, a, b, i64::wrapping_sub),
                Op::Mul { dst, a, b } => int_arith!(dst, a, b, i64::wrapping_mul),
                Op::Div { dst, a, b } => int_div!(dst, a, b, BinOp::Div),
                Op::Mod { dst, a, b } => int_div!(dst, a, b, BinOp::Mod),
                Op::Neg { dst, src } => match r!(src) {
                    Value::Int(x) => r!(dst) = Value::Int(x.wrapping_neg()),
                    v => throw!("type error: cannot negate {}", v.tag()),
                },

                Op::FAdd { dst, a, b } => float_arith!(dst, a, b, BinOp::FAdd),
                Op::FSub { dst, a, b } => float_arith!(dst, a, b, BinOp::FSub),
                Op::FMul { dst, a, b } => float_arith!(dst, a, b, BinOp::FMul),
                Op::FDiv { dst, a, b } => float_arith!(dst, a, b, BinOp::FDiv),
                Op::FNeg { dst, src } => match r!(src) {
                    Value::Float(x) => r!(dst) = Value::Float(-x),
                    v => throw!("type error: cannot negate {}", v.tag()),
                },

                Op::Concat { dst, a, b } => {
                    maybe_gc!();
                    let joined = match (heap.as_str(r!(a)), heap.as_str(r!(b))) {
                        (Some(x), Some(y)) => {
                            let mut s = String::with_capacity(x.len() + y.len());
                            s.push_str(x);
                            s.push_str(y);
                            s
                        }
                        _ => throw!("internal error: `++` on a non-string"),
                    };
                    r!(dst) = heap.alloc_str(joined);
                }

                Op::Eq { dst, a, b } => r!(dst) = Value::Bool(cmp!(eq, a, b)),
                Op::Ne { dst, a, b } => r!(dst) = Value::Bool(!cmp!(eq, a, b)),
                Op::Lt { dst, a, b } => r!(dst) = Value::Bool(cmp!(lt, a, b)),
                Op::Le { dst, a, b } => r!(dst) = Value::Bool(cmp!(le, a, b)),
                // `a > b` is `b < a`: same truth value, same errors.
                Op::Gt { dst, a, b } => r!(dst) = Value::Bool(cmp!(lt, b, a)),
                Op::Ge { dst, a, b } => r!(dst) = Value::Bool(cmp!(le, b, a)),
                Op::Not { dst, src } => match r!(src) {
                    Value::Bool(x) => r!(dst) = Value::Bool(!x),
                    v => throw!("type error: `!` applied to {}", v.tag()),
                },

                Op::Jmp { off } => jump!(off),
                Op::JmpIf { cond, off } => match r!(cond) {
                    Value::Bool(true) => jump!(off),
                    Value::Bool(false) => {}
                    v => throw!("type error: condition is {}", v.tag()),
                },
                Op::JmpIfNot { cond, off } => match r!(cond) {
                    Value::Bool(false) => jump!(off),
                    Value::Bool(true) => {}
                    v => throw!("type error: condition is {}", v.tag()),
                },
                Op::JmpLt { a, b, off } => {
                    if cmp!(lt, a, b) {
                        jump!(off)
                    }
                }
                Op::JmpNotLt { a, b, off } => {
                    if !cmp!(lt, a, b) {
                        jump!(off)
                    }
                }
                Op::JmpLe { a, b, off } => {
                    if cmp!(le, a, b) {
                        jump!(off)
                    }
                }
                Op::JmpNotLe { a, b, off } => {
                    if !cmp!(le, a, b) {
                        jump!(off)
                    }
                }
                Op::JmpEq { a, b, off } => {
                    if cmp!(eq, a, b) {
                        jump!(off)
                    }
                }
                Op::JmpNotEq { a, b, off } => {
                    if !cmp!(eq, a, b) {
                        jump!(off)
                    }
                }

                Op::NewArray { dst, start, n } => {
                    maybe_gc!();
                    let s = base + start as usize;
                    let items = regs[s..s + n as usize].to_vec();
                    r!(dst) = heap.alloc_array(items);
                }
                Op::ArrGet { dst, arr, idx } => {
                    let i = match r!(idx) {
                        Value::Int(i) => i,
                        v => throw!("type error: array index is {}", v.tag()),
                    };
                    let v = match heap.as_array(r!(arr)) {
                        Some(items) => match usize::try_from(i).ok().and_then(|u| items.get(u)) {
                            Some(v) => *v,
                            None => throw!(
                                "array index out of bounds: index {i}, length {}",
                                items.len()
                            ),
                        },
                        None => throw!("internal error: indexing a non-array"),
                    };
                    r!(dst) = v;
                }
                Op::ArrSet { arr, idx, val } => {
                    let i = match r!(idx) {
                        Value::Int(i) => i,
                        v => throw!("type error: array index is {}", v.tag()),
                    };
                    let v = r!(val);
                    match heap.as_array_mut(r!(arr)) {
                        Some(items) => {
                            let len = items.len();
                            match usize::try_from(i).ok().and_then(|u| items.get_mut(u)) {
                                Some(slot) => *slot = v,
                                None => {
                                    throw!("array index out of bounds: index {i}, length {len}")
                                }
                            }
                        }
                        None => throw!("internal error: indexing a non-array"),
                    }
                }

                Op::Closure { dst, tmpl } => {
                    maybe_gc!();
                    let t = &chunk.funcs[cur].closures[tmpl as usize];
                    let mut caps = Vec::with_capacity(t.caps.len());
                    for c in &t.caps {
                        caps.push(match *c {
                            CapSrc::Reg(reg) => r!(reg),
                            CapSrc::Upval(i) => match upval(heap, closure, i) {
                                Some(v) => v,
                                None => throw!("internal error: bad upvalue {i}"),
                            },
                            CapSrc::SelfClosure => match closure {
                                Some(c) => Value::Obj(c),
                                None => throw!("internal error: no closure to capture"),
                            },
                        });
                    }
                    r!(dst) = heap.alloc_closure(t.func, caps);
                }
                Op::Call {
                    dst,
                    callee,
                    start,
                    nargs,
                } => {
                    let callee_ref = match r!(callee) {
                        Value::Obj(c) => c,
                        v => throw!("type error: cannot call {}", v.tag()),
                    };
                    let func = match heap.get(callee_ref) {
                        Some(Obj::Closure { func, .. }) => *func as usize,
                        _ => throw!("type error: callee is not a function"),
                    };
                    let proto = &chunk.funcs[func];
                    if proto.n_params != nargs as usize {
                        throw!(
                            "internal error: `{}` takes {} arguments, got {}",
                            proto.name,
                            proto.n_params,
                            nargs
                        );
                    }
                    if frames.len() >= cfg.max_frames {
                        throw!("stack overflow: call depth exceeds {}", cfg.max_frames);
                    }
                    let new_base = base + start as usize;
                    let new_end = new_base + proto.frame_size;
                    if new_end > cfg.max_stack_slots {
                        throw!(
                            "stack overflow: register stack exceeds {} slots",
                            cfg.max_stack_slots
                        );
                    }
                    if regs.len() < new_end {
                        regs.resize(new_end, Value::Unit);
                    }
                    // The arguments already sit at the start of the new
                    // frame (zero-copy); clear everything after them.
                    regs[new_base + nargs as usize..new_end].fill(Value::Unit);

                    frames.last_mut().expect("frame").pc = pc;
                    frames.push(Frame {
                        proto: func,
                        pc: 0,
                        base: new_base,
                        ret_dst: dst,
                        closure: Some(callee_ref),
                    });
                    cur = func;
                    base = new_base;
                    pc = 0;
                    closure = Some(callee_ref);
                    code = &proto.code;
                }
                Op::Ret { src } => {
                    let v = r!(src);
                    let done = frames.pop().expect("frame");
                    let Some(caller) = frames.last() else {
                        return Ok(());
                    };
                    cur = caller.proto;
                    base = caller.base;
                    pc = caller.pc;
                    closure = caller.closure;
                    code = &chunk.funcs[cur].code;
                    r!(done.ret_dst) = v;
                }
                Op::RetUnit => {
                    let done = frames.pop().expect("frame");
                    let Some(caller) = frames.last() else {
                        return Ok(());
                    };
                    cur = caller.proto;
                    base = caller.base;
                    pc = caller.pc;
                    closure = caller.closure;
                    code = &chunk.funcs[cur].code;
                    r!(done.ret_dst) = Value::Unit;
                }
                Op::GetUpval { dst, idx } => match upval(heap, closure, idx) {
                    Some(v) => r!(dst) = v,
                    None => throw!("internal error: bad upvalue {idx}"),
                },
                Op::SetUpval { idx, src } => {
                    let v = r!(src);
                    let ok = match closure.and_then(|c| heap.get_mut(c)) {
                        Some(Obj::Closure { captures, .. }) => match captures.get_mut(idx as usize)
                        {
                            Some(slot) => {
                                *slot = v;
                                true
                            }
                            None => false,
                        },
                        _ => false,
                    };
                    if !ok {
                        throw!("internal error: bad upvalue {idx}");
                    }
                }
                Op::GetSelf { dst } => match closure {
                    Some(c) => r!(dst) = Value::Obj(c),
                    None => throw!("internal error: no running closure"),
                },
                Op::GetGlobal { dst, idx } => r!(dst) = globals[idx as usize],
                Op::SetGlobal { idx, src } => globals[idx as usize] = r!(src),

                Op::Print { src } => {
                    let text = heap.format(r!(src));
                    if let Err(e) = writeln!(out, "{text}") {
                        throw!("failed to write output: {e}");
                    }
                }
                Op::Len { dst, src } => match heap.as_array(r!(src)) {
                    Some(items) => r!(dst) = Value::Int(items.len() as i64),
                    None => throw!("internal error: `len` of a non-array"),
                },
                Op::Push { arr, val } => {
                    let v = r!(val);
                    match heap.as_array_mut(r!(arr)) {
                        Some(items) => {
                            if items.len() >= cfg.max_array_len {
                                throw!("array too large (limit {} elements)", cfg.max_array_len);
                            }
                            items.push(v);
                        }
                        None => throw!("internal error: `push` onto a non-array"),
                    }
                }
                Op::ArrayNew { dst, n, val } => {
                    maybe_gc!();
                    let len = match r!(n) {
                        Value::Int(n) if n < 0 => throw!("array_new: negative length {n}"),
                        Value::Int(n) if n as u64 > cfg.max_array_len as u64 => {
                            throw!(
                                "array_new: length {n} exceeds the limit of {}",
                                cfg.max_array_len
                            )
                        }
                        Value::Int(n) => n as usize,
                        v => throw!("type error: array_new length is {}", v.tag()),
                    };
                    let fill = r!(val);
                    r!(dst) = heap.alloc_array(vec![fill; len]);
                }
                Op::StrInt { dst, src } => match r!(src) {
                    Value::Int(n) => {
                        maybe_gc!();
                        r!(dst) = heap.alloc_str(n.to_string());
                    }
                    v => throw!("type error: str_int of {}", v.tag()),
                },
                Op::StrFloat { dst, src } => match r!(src) {
                    Value::Float(x) => {
                        maybe_gc!();
                        r!(dst) = heap.alloc_str(format_float(x));
                    }
                    v => throw!("type error: str_float of {}", v.tag()),
                },
                Op::ToFloat { dst, src } => match r!(src) {
                    Value::Int(n) => r!(dst) = Value::Float(n as f64),
                    v => throw!("type error: to_float of {}", v.tag()),
                },
                // `as` saturates and maps NaN to 0, which is the documented
                // behaviour of `to_int`.
                Op::ToInt { dst, src } => match r!(src) {
                    Value::Float(x) => r!(dst) = Value::Int(x as i64),
                    v => throw!("type error: to_int of {}", v.tag()),
                },
            }
        }
    }
}

/// Bit-exact pool comparison: a NaN constant must equal itself here, which
/// `==` on `f64` would deny.
fn pool_const_identical(a: &PoolConst, b: &PoolConst) -> bool {
    match (a, b) {
        (PoolConst::Float(x), PoolConst::Float(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

fn upval(heap: &Heap, closure: Option<GcRef>, idx: u16) -> Option<Value> {
    match heap.get(closure?)? {
        Obj::Closure { captures, .. } => captures.get(idx as usize).copied(),
        _ => None,
    }
}

fn make_error(chunk: &Chunk, frames: &[Frame], message: String) -> RuntimeError {
    let trace = frames
        .iter()
        .rev()
        .map(|f| {
            format!(
                "in {} (instruction {})",
                chunk.funcs[f.proto].name,
                f.pc.saturating_sub(1)
            )
        })
        .collect();
    RuntimeError { message, trace }
}

/// Run a collection with the VM's complete root set.
fn collect_garbage(
    heap: &mut Heap,
    live_regs: &[Value],
    frames: &[Frame],
    globals: &[Value],
    consts: &[Value],
) {
    let mut roots: Vec<Value> =
        Vec::with_capacity(live_regs.len() + globals.len() + consts.len() + frames.len());
    roots.extend_from_slice(live_regs);
    roots.extend_from_slice(globals);
    roots.extend_from_slice(consts);
    // A running closure may no longer be referenced from any register (the
    // caller can overwrite its own copy), but it must outlive its activation.
    roots.extend(frames.iter().filter_map(|f| f.closure).map(Value::Obj));
    heap.collect(&roots);
}

#[inline(always)]
fn eq(heap: &Heap, a: Value, b: Value) -> Result<bool, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x == y),
        (Value::Bool(x), Value::Bool(y)) => Ok(x == y),
        (Value::Float(x), Value::Float(y)) => Ok(x == y),
        _ => heap.values_equal(a, b).map_err(|e| e.message()),
    }
}

#[inline(always)]
fn lt(heap: &Heap, a: Value, b: Value) -> Result<bool, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x < y),
        (Value::Float(x), Value::Float(y)) if !x.is_nan() && !y.is_nan() => Ok(x < y),
        _ => heap
            .compare(a, b)
            .map(|o| o == Ordering::Less)
            .map_err(|e| e.message()),
    }
}

#[inline(always)]
fn le(heap: &Heap, a: Value, b: Value) -> Result<bool, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x <= y),
        (Value::Float(x), Value::Float(y)) if !x.is_nan() && !y.is_nan() => Ok(x <= y),
        _ => heap
            .compare(a, b)
            .map(|o| o != Ordering::Greater)
            .map_err(|e| e.message()),
    }
}
