//! Mark-sweep garbage collector.
//!
//! # Why this needs no `unsafe`
//!
//! The heap is **handle-based**. A reference to a heap object is a [`GcRef`] --
//! an index into a slot table plus a generation counter -- not a pointer.
//! Collection therefore cannot create a dangling pointer by construction: a
//! handle to a reclaimed object resolves to either an empty slot or a slot
//! whose generation has moved on, and [`Heap::get`] returns `None`. That turns
//! what would be undefined behaviour in a pointer-based collector into a
//! detectable, testable condition, which is what lets the whole crate keep
//! `#![forbid(unsafe_code)]`.
//!
//! The cost is one bounds check and one generation comparison per
//! dereference, plus 8 bytes per handle instead of 8 for a raw pointer. The
//! benchmarks in the README are measured with that cost included.
//!
//! # The collector
//!
//! Stop-the-world mark-sweep:
//!
//! 1. **Mark.** Starting from the roots the mutator hands in, reachable
//!    objects are marked. The traversal uses an explicit worklist, not
//!    recursion, so a deeply nested or long chained structure cannot overflow
//!    the stack.
//! 2. **Sweep.** Every unmarked occupied slot is freed: its generation is
//!    bumped (invalidating outstanding handles) and its index is pushed onto a
//!    free list for reuse.
//!
//! Because reachability is computed from the roots rather than by counting
//! references, **cycles are collected**. `let a = [0]; a[0] = a;` drops to
//! zero reachable objects once `a` leaves the root set, and the test suite
//! asserts exactly that.
//!
//! Collection is triggered by a growing threshold on live object count: after
//! a collection the next one is scheduled at `live * GROWTH_FACTOR`, floored
//! at [`MIN_THRESHOLD`]. This is the standard heuristic and keeps the
//! collector from thrashing on a program with a large stable live set.

use std::collections::HashMap;

/// A handle to a heap object.
///
/// `gen` makes stale handles detectable: freeing a slot bumps its generation,
/// so a handle held across a collection no longer matches and resolves to
/// `None` instead of silently aliasing whatever object reused the slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GcRef {
    idx: u32,
    gen: u32,
}

impl GcRef {
    pub fn index(self) -> u32 {
        self.idx
    }

    pub fn generation(self) -> u32 {
        self.gen
    }
}

/// A runtime value.
///
/// `Copy` and 16 bytes: cheap to shuffle between VM registers, which is the
/// common case in a register machine. Everything heap-allocated goes behind
/// [`Value::Obj`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Unit,
    Int(i64),
    Float(f64),
    Bool(bool),
    Obj(GcRef),
}

impl Value {
    pub fn as_obj(self) -> Option<GcRef> {
        match self {
            Value::Obj(r) => Some(r),
            _ => None,
        }
    }

    /// Name of the value's runtime tag, for error messages.
    pub fn tag(self) -> &'static str {
        match self {
            Value::Unit => "()",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Bool(_) => "bool",
            Value::Obj(_) => "object",
        }
    }
}

/// A heap-allocated object.
#[derive(Clone, Debug)]
pub enum Obj {
    Str(String),
    Array(Vec<Value>),
    /// A closure: a function index plus the values it captured.
    ///
    /// emberlang closures **capture by value** -- see the README. The captured
    /// values are copied in at closure-creation time and are mutable within
    /// the closure, but are not shared with the enclosing frame or with
    /// sibling closures.
    Closure {
        func: u32,
        captures: Vec<Value>,
    },
    /// A lexical environment frame. Used only by the tree-walking interpreter
    /// in `interp`; the bytecode VM resolves variables at compile time and has
    /// no need for one.
    Env {
        vars: HashMap<String, Value>,
        parent: Option<GcRef>,
    },
}

impl Obj {
    /// Rough retained size in bytes, used to report heap pressure. Not exact
    /// -- it ignores allocator overhead -- but consistent, which is all the
    /// statistics need.
    fn size_of(&self) -> usize {
        let base = std::mem::size_of::<Obj>();
        base + match self {
            Obj::Str(s) => s.capacity(),
            Obj::Array(v) => v.capacity() * std::mem::size_of::<Value>(),
            Obj::Closure { captures, .. } => captures.capacity() * std::mem::size_of::<Value>(),
            Obj::Env { vars, .. } => {
                vars.capacity() * (std::mem::size_of::<Value>() + std::mem::size_of::<String>())
            }
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Obj::Str(_) => "string",
            Obj::Array(_) => "array",
            Obj::Closure { .. } => "closure",
            Obj::Env { .. } => "environment",
        }
    }
}

#[derive(Debug)]
enum Slot {
    /// Free, carrying the generation the *next* occupant will have.
    Free {
        gen: u32,
    },
    Occupied {
        gen: u32,
        mark: bool,
        obj: Obj,
    },
}

/// Collector statistics. Asserted on directly by the GC tests -- "memory was
/// actually reclaimed" is only a meaningful claim if it is measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcStats {
    /// Objects allocated over the heap's lifetime.
    pub allocated: u64,
    /// Objects reclaimed over the heap's lifetime.
    pub freed: u64,
    /// Number of collections run.
    pub collections: u64,
    /// Objects currently reachable-and-occupied.
    pub live: usize,
    /// High-water mark of `live`.
    pub peak_live: usize,
    /// Approximate bytes currently retained.
    pub live_bytes: usize,
    /// High-water mark of `live_bytes`.
    pub peak_live_bytes: usize,
    /// Slots in the table (occupied + free). Shows reuse: a program that
    /// allocates a million short-lived objects should end with a small table.
    pub slots: usize,
    /// Handles that failed to resolve. Must be zero in a correct run; a
    /// non-zero value means a stale handle was dereferenced, i.e. the bug a
    /// pointer-based collector would express as a use-after-free.
    pub stale_derefs: u64,
}

/// Collect when the live count reaches this, whichever is larger.
pub const MIN_THRESHOLD: usize = 256;
/// After a collection, schedule the next at `live * GROWTH_FACTOR`.
pub const GROWTH_FACTOR: usize = 2;

pub struct Heap {
    slots: Vec<Slot>,
    free: Vec<u32>,
    threshold: usize,
    stats: GcStats,
    /// When set, every allocation triggers a collection. Used by the tests to
    /// shake out missing roots, which is otherwise the hardest GC bug to find.
    stress: bool,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    pub fn new() -> Self {
        Heap {
            slots: Vec::new(),
            free: Vec::new(),
            threshold: MIN_THRESHOLD,
            stats: GcStats::default(),
            stress: false,
        }
    }

    /// Collect on *every* allocation. Turns a missing-root bug from a rare
    /// heisenbug into a deterministic failure.
    pub fn set_stress(&mut self, on: bool) {
        self.stress = on;
    }

    pub fn stats(&self) -> GcStats {
        self.stats
    }

    pub fn live_objects(&self) -> usize {
        self.stats.live
    }

    /// Should the mutator collect at the next safe point?
    pub fn should_collect(&self) -> bool {
        self.stress || self.stats.live >= self.threshold
    }

    pub fn allocate(&mut self, obj: Obj) -> GcRef {
        let size = obj.size_of();
        let r = match self.free.pop() {
            Some(idx) => {
                let gen = match &self.slots[idx as usize] {
                    Slot::Free { gen } => *gen,
                    // A slot on the free list is Free by construction.
                    Slot::Occupied { gen, .. } => *gen,
                };
                self.slots[idx as usize] = Slot::Occupied {
                    gen,
                    mark: false,
                    obj,
                };
                GcRef { idx, gen }
            }
            None => {
                let idx = self.slots.len() as u32;
                self.slots.push(Slot::Occupied {
                    gen: 0,
                    mark: false,
                    obj,
                });
                GcRef { idx, gen: 0 }
            }
        };
        self.stats.allocated += 1;
        self.stats.live += 1;
        self.stats.live_bytes += size;
        self.stats.peak_live = self.stats.peak_live.max(self.stats.live);
        self.stats.peak_live_bytes = self.stats.peak_live_bytes.max(self.stats.live_bytes);
        self.stats.slots = self.slots.len();
        r
    }

    pub fn alloc_str(&mut self, s: impl Into<String>) -> Value {
        Value::Obj(self.allocate(Obj::Str(s.into())))
    }

    pub fn alloc_array(&mut self, v: Vec<Value>) -> Value {
        Value::Obj(self.allocate(Obj::Array(v)))
    }

    pub fn alloc_closure(&mut self, func: u32, captures: Vec<Value>) -> Value {
        Value::Obj(self.allocate(Obj::Closure { func, captures }))
    }

    /// Resolve a handle. `None` means the handle is stale -- the object was
    /// collected and the slot either sits free or has been reused by a
    /// different object.
    pub fn get(&self, r: GcRef) -> Option<&Obj> {
        match self.slots.get(r.idx as usize) {
            Some(Slot::Occupied { gen, obj, .. }) if *gen == r.gen => Some(obj),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, r: GcRef) -> Option<&mut Obj> {
        match self.slots.get_mut(r.idx as usize) {
            Some(Slot::Occupied { gen, obj, .. }) if *gen == r.gen => Some(obj),
            _ => None,
        }
    }

    /// Resolve a handle, recording a statistic if it is stale. The VM uses
    /// this so a latent rooting bug shows up in `stats().stale_derefs`
    /// instead of passing silently.
    pub fn get_checked(&mut self, r: GcRef) -> Option<&Obj> {
        let ok = matches!(
            self.slots.get(r.idx as usize),
            Some(Slot::Occupied { gen, .. }) if *gen == r.gen
        );
        if !ok {
            self.stats.stale_derefs += 1;
            return None;
        }
        self.get(r)
    }

    pub fn is_live(&self, r: GcRef) -> bool {
        self.get(r).is_some()
    }

    pub fn as_str(&self, v: Value) -> Option<&str> {
        match self.get(v.as_obj()?)? {
            Obj::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self, v: Value) -> Option<&Vec<Value>> {
        match self.get(v.as_obj()?)? {
            Obj::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self, v: Value) -> Option<&mut Vec<Value>> {
        match self.get_mut(v.as_obj()?)? {
            Obj::Array(a) => Some(a),
            _ => None,
        }
    }

    // ---- collection ------------------------------------------------------

    /// Run a full stop-the-world collection from `roots`.
    ///
    /// Every [`Value`] the mutator can still reach **must** appear in `roots`
    /// (directly or through a reachable object), or the object graph behind it
    /// is freed and its handles go stale. The VM builds its root set from all
    /// live register windows plus the globals and the constant pool; see
    /// `Vm::collect_garbage`.
    pub fn collect(&mut self, roots: &[Value]) -> GcStats {
        self.stats.collections += 1;

        // ---- mark ----
        // Explicit worklist rather than recursion: a long array chain or a
        // deep environment chain would otherwise blow the Rust stack, which
        // is exactly the kind of input a GC must survive.
        let mut work: Vec<GcRef> = Vec::new();
        for v in roots {
            if let Value::Obj(r) = v {
                work.push(*r);
            }
        }

        while let Some(r) = work.pop() {
            match self.slots.get_mut(r.idx as usize) {
                Some(Slot::Occupied { gen, mark, obj }) if *gen == r.gen => {
                    if *mark {
                        // Already visited. This is also what terminates the
                        // traversal on a cyclic graph.
                        continue;
                    }
                    *mark = true;
                    // Push children. Cloning the handles out first keeps the
                    // borrow checker happy without unsafe.
                    match obj {
                        Obj::Str(_) => {}
                        Obj::Array(items) => {
                            for v in items.iter() {
                                if let Value::Obj(c) = v {
                                    work.push(*c);
                                }
                            }
                        }
                        Obj::Closure { captures, .. } => {
                            for v in captures.iter() {
                                if let Value::Obj(c) = v {
                                    work.push(*c);
                                }
                            }
                        }
                        Obj::Env { vars, parent } => {
                            for v in vars.values() {
                                if let Value::Obj(c) = v {
                                    work.push(*c);
                                }
                            }
                            if let Some(p) = parent {
                                work.push(*p);
                            }
                        }
                    }
                }
                // Stale or free: nothing to mark.
                _ => {}
            }
        }

        // ---- sweep ----
        let mut freed = 0u64;
        let mut freed_bytes = 0usize;
        for idx in 0..self.slots.len() {
            let should_free = match &self.slots[idx] {
                Slot::Occupied { mark, .. } => !*mark,
                Slot::Free { .. } => false,
            };
            if should_free {
                if let Slot::Occupied { gen, obj, .. } = &self.slots[idx] {
                    freed_bytes += obj.size_of();
                    // Bumping the generation is what invalidates any handle
                    // still pointing here.
                    let next_gen = gen.wrapping_add(1);
                    self.slots[idx] = Slot::Free { gen: next_gen };
                    self.free.push(idx as u32);
                    freed += 1;
                }
            } else if let Slot::Occupied { mark, .. } = &mut self.slots[idx] {
                // Clear for the next cycle.
                *mark = false;
            }
        }

        self.stats.freed += freed;
        self.stats.live -= freed as usize;
        self.stats.live_bytes = self.stats.live_bytes.saturating_sub(freed_bytes);
        self.stats.slots = self.slots.len();
        self.threshold = (self.stats.live * GROWTH_FACTOR).max(MIN_THRESHOLD);
        self.stats
    }

    // ---- value operations needing heap access ----------------------------

    /// Maximum structural depth `values_equal` and `compare` will descend.
    ///
    /// Arrays are mutable and may be cyclic (`a[0] = a;`), so a naive
    /// structural comparison can loop forever. Rather than pay for a
    /// visited-set on every comparison, the depth is capped and exceeding it
    /// is a runtime error the VM surfaces to the user.
    pub const MAX_COMPARE_DEPTH: u32 = 128;

    /// Structural equality. `Err(())` means the comparison was too deep (see
    /// [`Heap::MAX_COMPARE_DEPTH`]) or involved a closure.
    pub fn values_equal(&self, a: Value, b: Value) -> Result<bool, EqError> {
        self.values_equal_at(a, b, 0)
    }

    fn values_equal_at(&self, a: Value, b: Value, depth: u32) -> Result<bool, EqError> {
        if depth > Self::MAX_COMPARE_DEPTH {
            return Err(EqError::TooDeep);
        }
        Ok(match (a, b) {
            (Value::Unit, Value::Unit) => true,
            (Value::Int(x), Value::Int(y)) => x == y,
            (Value::Float(x), Value::Float(y)) => x == y,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::Obj(x), Value::Obj(y)) => {
                // Identity short-circuit: also makes `a == a` work for a
                // cyclic array.
                if x == y {
                    return Ok(true);
                }
                match (self.get(x), self.get(y)) {
                    (Some(Obj::Str(s1)), Some(Obj::Str(s2))) => s1 == s2,
                    (Some(Obj::Array(a1)), Some(Obj::Array(a2))) => {
                        if a1.len() != a2.len() {
                            return Ok(false);
                        }
                        for (v1, v2) in a1.iter().zip(a2.iter()) {
                            if !self.values_equal_at(*v1, *v2, depth + 1)? {
                                return Ok(false);
                            }
                        }
                        true
                    }
                    (Some(Obj::Closure { .. }), Some(Obj::Closure { .. })) => {
                        return Err(EqError::Closure)
                    }
                    _ => false,
                }
            }
            _ => false,
        })
    }

    /// Structural ordering, for `<`, `<=`, `>`, `>=`. Arrays compare
    /// lexicographically; closures are unordered.
    pub fn compare(&self, a: Value, b: Value) -> Result<std::cmp::Ordering, EqError> {
        self.compare_at(a, b, 0)
    }

    fn compare_at(&self, a: Value, b: Value, depth: u32) -> Result<std::cmp::Ordering, EqError> {
        use std::cmp::Ordering;
        if depth > Self::MAX_COMPARE_DEPTH {
            return Err(EqError::TooDeep);
        }
        match (a, b) {
            (Value::Unit, Value::Unit) => Ok(Ordering::Equal),
            (Value::Int(x), Value::Int(y)) => Ok(x.cmp(&y)),
            (Value::Float(x), Value::Float(y)) => {
                x.partial_cmp(&y).ok_or(EqError::NotOrdered("NaN"))
            }
            (Value::Bool(x), Value::Bool(y)) => Ok(x.cmp(&y)),
            (Value::Obj(x), Value::Obj(y)) => match (self.get(x), self.get(y)) {
                (Some(Obj::Str(s1)), Some(Obj::Str(s2))) => Ok(s1.cmp(s2)),
                (Some(Obj::Array(a1)), Some(Obj::Array(a2))) => {
                    for (v1, v2) in a1.iter().zip(a2.iter()) {
                        match self.compare_at(*v1, *v2, depth + 1)? {
                            Ordering::Equal => continue,
                            other => return Ok(other),
                        }
                    }
                    Ok(a1.len().cmp(&a2.len()))
                }
                (Some(Obj::Closure { .. }), _) | (_, Some(Obj::Closure { .. })) => {
                    Err(EqError::NotOrdered("a function"))
                }
                _ => Err(EqError::NotOrdered("a collected object")),
            },
            // The type checker guarantees both sides have the same static
            // type, so a tag mismatch here means a stale handle resolved to a
            // different object kind.
            _ => Err(EqError::NotOrdered("mismatched runtime tags")),
        }
    }

    /// Render a value the way `print` does.
    pub fn format(&self, v: Value) -> String {
        let mut s = String::new();
        self.write_value(&mut s, v, 0);
        s
    }

    fn write_value(&self, out: &mut String, v: Value, depth: u32) {
        if depth > Self::MAX_COMPARE_DEPTH {
            out.push_str("...");
            return;
        }
        match v {
            Value::Unit => out.push_str("()"),
            Value::Int(n) => out.push_str(&n.to_string()),
            Value::Float(x) => out.push_str(&format_float(x)),
            Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
            Value::Obj(r) => match self.get(r) {
                Some(Obj::Str(s)) => out.push_str(s),
                Some(Obj::Array(items)) => {
                    out.push('[');
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.write_value(out, *item, depth + 1);
                    }
                    out.push(']');
                }
                Some(Obj::Closure { func, .. }) => {
                    out.push_str(&format!("<fn #{func}>"));
                }
                Some(Obj::Env { .. }) => out.push_str("<env>"),
                None => out.push_str("<collected>"),
            },
        }
    }
}

/// Why a comparison could not be performed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqError {
    /// Structure nested deeper than [`Heap::MAX_COMPARE_DEPTH`], which for a
    /// mutable array usually means it is cyclic.
    TooDeep,
    /// Functions have no structural equality.
    Closure,
    NotOrdered(&'static str),
}

impl EqError {
    pub fn message(self) -> String {
        match self {
            EqError::TooDeep => format!(
                "comparison nested deeper than {} levels; the value may be cyclic",
                Heap::MAX_COMPARE_DEPTH
            ),
            EqError::Closure => "cannot compare functions".to_string(),
            EqError::NotOrdered(what) => format!("cannot order {what}"),
        }
    }
}

/// Format a float so that whole values keep a visible decimal point, which
/// makes `1.0` distinguishable from `1` in output.
pub fn format_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{x:.1}")
    } else {
        let s = format!("{x}");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_and_retrieval() {
        let mut h = Heap::new();
        let s = h.alloc_str("hello");
        assert_eq!(h.as_str(s), Some("hello"));
        let a = h.alloc_array(vec![Value::Int(1), Value::Int(2)]);
        assert_eq!(h.as_array(a).unwrap().len(), 2);
        assert_eq!(h.stats().allocated, 2);
        assert_eq!(h.stats().live, 2);
    }

    #[test]
    fn unreachable_objects_are_reclaimed() {
        let mut h = Heap::new();
        for i in 0..100 {
            h.alloc_str(format!("s{i}"));
        }
        assert_eq!(h.live_objects(), 100);
        // No roots at all: everything goes.
        let stats = h.collect(&[]);
        assert_eq!(stats.live, 0, "nothing was reclaimed");
        assert_eq!(stats.freed, 100);
        assert_eq!(h.stats().live_bytes, 0);
    }

    #[test]
    fn reachable_objects_survive() {
        let mut h = Heap::new();
        let keep = h.alloc_str("keep");
        for i in 0..50 {
            h.alloc_str(format!("drop{i}"));
        }
        h.collect(&[keep]);
        assert_eq!(h.live_objects(), 1);
        assert_eq!(h.as_str(keep), Some("keep"));
    }

    #[test]
    fn transitively_reachable_objects_survive() {
        let mut h = Heap::new();
        let inner = h.alloc_str("inner");
        let middle = h.alloc_array(vec![inner]);
        let outer = h.alloc_array(vec![middle]);
        h.alloc_str("garbage");
        h.collect(&[outer]);
        assert_eq!(h.live_objects(), 3);
        assert_eq!(h.as_str(inner), Some("inner"));
    }

    #[test]
    fn closures_keep_their_captures_alive() {
        let mut h = Heap::new();
        let captured = h.alloc_str("captured");
        let c = h.alloc_closure(0, vec![captured]);
        h.alloc_str("garbage");
        h.collect(&[c]);
        assert_eq!(h.live_objects(), 2);
        assert_eq!(h.as_str(captured), Some("captured"));
    }

    #[test]
    fn environments_keep_their_parents_alive() {
        let mut h = Heap::new();
        let v = h.alloc_str("v");
        let parent = h.allocate(Obj::Env {
            vars: HashMap::new(),
            parent: None,
        });
        let child = h.allocate(Obj::Env {
            vars: [("x".to_string(), v)].into_iter().collect(),
            parent: Some(parent),
        });
        h.collect(&[Value::Obj(child)]);
        assert_eq!(h.live_objects(), 3);
        assert!(h.is_live(parent));
    }

    // ---- the headline property: cycles ----------------------------------

    #[test]
    fn a_self_referential_array_is_collected() {
        // `let a = [0]; a[0] = a;` -- reference counting would leak this
        // forever. Mark-sweep computes reachability from the roots, so it does
        // not.
        let mut h = Heap::new();
        let a = h.alloc_array(vec![Value::Unit]);
        h.as_array_mut(a).unwrap()[0] = a;
        assert_eq!(h.live_objects(), 1);

        // Still rooted: survives.
        h.collect(&[a]);
        assert_eq!(h.live_objects(), 1);

        // Unrooted: collected, despite the cycle.
        let stats = h.collect(&[]);
        assert_eq!(stats.live, 0, "the cycle leaked");
        assert_eq!(stats.freed, 1);
    }

    #[test]
    fn a_two_object_cycle_is_collected() {
        let mut h = Heap::new();
        let a = h.alloc_array(vec![Value::Unit]);
        let b = h.alloc_array(vec![a]);
        h.as_array_mut(a).unwrap()[0] = b;
        h.collect(&[a]);
        assert_eq!(h.live_objects(), 2, "both are reachable from a");
        h.collect(&[]);
        assert_eq!(h.live_objects(), 0, "the 2-cycle leaked");
    }

    #[test]
    fn a_long_cycle_through_closures_is_collected() {
        // Closure -> array -> closure, the shape a mutually recursive pair of
        // closures produces.
        let mut h = Heap::new();
        let arr = h.alloc_array(vec![Value::Unit]);
        let c = h.alloc_closure(7, vec![arr]);
        h.as_array_mut(arr).unwrap()[0] = c;
        h.collect(&[c]);
        assert_eq!(h.live_objects(), 2);
        h.collect(&[]);
        assert_eq!(h.live_objects(), 0);
    }

    #[test]
    fn a_large_cyclic_graph_is_fully_collected() {
        let mut h = Heap::new();
        // Ring of 1000 arrays, each pointing at the next.
        let refs: Vec<Value> = (0..1000)
            .map(|_| h.alloc_array(vec![Value::Unit]))
            .collect();
        for i in 0..refs.len() {
            let next = refs[(i + 1) % refs.len()];
            h.as_array_mut(refs[i]).unwrap()[0] = next;
        }
        h.collect(&[refs[0]]);
        assert_eq!(h.live_objects(), 1000, "whole ring reachable from any node");
        h.collect(&[]);
        assert_eq!(h.live_objects(), 0);
    }

    // ---- stale handles = the use-after-free analogue --------------------

    #[test]
    fn a_handle_to_a_collected_object_resolves_to_none() {
        let mut h = Heap::new();
        let s = h.alloc_str("doomed");
        let r = s.as_obj().unwrap();
        assert!(h.is_live(r));
        h.collect(&[]);
        // This is the use-after-free case. In a pointer-based collector it is
        // undefined behaviour; here it is simply None.
        assert!(!h.is_live(r));
        assert!(h.get(r).is_none());
        assert_eq!(h.as_str(s), None);
    }

    #[test]
    fn a_reused_slot_does_not_alias_a_stale_handle() {
        // The generation counter earns its keep here: without it the new
        // object would occupy the same index and the old handle would silently
        // read it.
        let mut h = Heap::new();
        let old = h.alloc_str("old").as_obj().unwrap();
        let old_idx = old.index();
        h.collect(&[]);
        let new = h.alloc_str("new").as_obj().unwrap();
        assert_eq!(new.index(), old_idx, "slot should have been reused");
        assert_ne!(new.generation(), old.generation());
        assert!(h.get(old).is_none(), "stale handle aliased the new object");
        assert!(matches!(h.get(new), Some(Obj::Str(s)) if s == "new"));
    }

    #[test]
    fn stale_dereferences_are_counted() {
        let mut h = Heap::new();
        let r = h.alloc_str("x").as_obj().unwrap();
        h.collect(&[]);
        assert_eq!(h.stats().stale_derefs, 0);
        assert!(h.get_checked(r).is_none());
        assert_eq!(h.stats().stale_derefs, 1);
    }

    // ---- slot reuse and growth ------------------------------------------

    #[test]
    fn slots_are_reused_so_the_table_does_not_grow_without_bound() {
        let mut h = Heap::new();
        for _ in 0..100 {
            for i in 0..50 {
                h.alloc_str(format!("tmp{i}"));
            }
            h.collect(&[]);
        }
        assert_eq!(h.stats().allocated, 5000);
        assert_eq!(h.stats().freed, 5000);
        assert_eq!(h.stats().live, 0);
        // 5000 allocations must not mean 5000 slots.
        assert!(
            h.stats().slots <= 50,
            "slot table grew to {}",
            h.stats().slots
        );
    }

    #[test]
    fn the_collection_threshold_grows_with_the_live_set() {
        let mut h = Heap::new();
        let mut keep = Vec::new();
        for i in 0..1000 {
            keep.push(h.alloc_str(format!("k{i}")));
        }
        h.collect(&keep);
        assert_eq!(h.live_objects(), 1000);
        // Threshold is now ~2000, so a handful of new allocations must not
        // demand another collection.
        for _ in 0..100 {
            h.alloc_str("x");
        }
        assert!(!h.should_collect());
    }

    #[test]
    fn should_collect_fires_once_the_threshold_is_passed() {
        let mut h = Heap::new();
        assert!(!h.should_collect());
        for _ in 0..MIN_THRESHOLD {
            h.alloc_str("x");
        }
        assert!(h.should_collect());
    }

    #[test]
    fn stress_mode_requests_a_collection_on_every_allocation() {
        let mut h = Heap::new();
        h.set_stress(true);
        assert!(h.should_collect());
        h.alloc_str("x");
        assert!(h.should_collect());
    }

    // ---- robustness ------------------------------------------------------

    #[test]
    fn marking_a_deep_chain_does_not_overflow_the_stack() {
        // The mark phase uses an explicit worklist; 200k links of recursion
        // would not survive.
        let mut h = Heap::new();
        let mut cur = h.alloc_array(vec![]);
        for _ in 0..200_000 {
            cur = h.alloc_array(vec![cur]);
        }
        h.collect(&[cur]);
        assert_eq!(h.live_objects(), 200_001);
        h.collect(&[]);
        assert_eq!(h.live_objects(), 0);
    }

    #[test]
    fn collecting_an_empty_heap_is_a_no_op() {
        let mut h = Heap::new();
        let s = h.collect(&[]);
        assert_eq!(s.live, 0);
        assert_eq!(s.freed, 0);
        assert_eq!(s.collections, 1);
    }

    #[test]
    fn repeated_collections_are_idempotent() {
        let mut h = Heap::new();
        let keep = h.alloc_str("keep");
        for _ in 0..3 {
            h.collect(&[keep]);
            assert_eq!(h.live_objects(), 1);
        }
        assert_eq!(h.stats().freed, 0);
    }

    #[test]
    fn marks_are_cleared_between_collections() {
        // If the mark bit were not reset, the second collection would keep
        // everything alive forever.
        let mut h = Heap::new();
        let keep = h.alloc_str("keep");
        h.collect(&[keep]);
        let garbage = h.alloc_str("garbage");
        assert!(h.is_live(garbage.as_obj().unwrap()));
        h.collect(&[keep]);
        assert!(!h.is_live(garbage.as_obj().unwrap()));
        assert_eq!(h.live_objects(), 1);
    }

    #[test]
    fn a_root_list_containing_stale_handles_is_tolerated() {
        let mut h = Heap::new();
        let gone = h.alloc_str("gone");
        h.collect(&[]);
        let fresh = h.alloc_str("fresh");
        // `gone` is stale; marking must skip it rather than panic.
        h.collect(&[gone, fresh]);
        assert_eq!(h.live_objects(), 1);
    }

    #[test]
    fn duplicated_roots_are_harmless() {
        let mut h = Heap::new();
        let a = h.alloc_str("a");
        h.collect(&[a, a, a, a]);
        assert_eq!(h.live_objects(), 1);
    }

    #[test]
    fn peak_statistics_are_tracked() {
        let mut h = Heap::new();
        for i in 0..200 {
            h.alloc_str(format!("s{i}"));
        }
        assert_eq!(h.stats().peak_live, 200);
        assert!(h.stats().peak_live_bytes > 0);
        h.collect(&[]);
        // Peaks are historical, so they do not go down.
        assert_eq!(h.stats().peak_live, 200);
        assert_eq!(h.stats().live, 0);
    }

    // ---- value operations ------------------------------------------------

    #[test]
    fn structural_equality() {
        let mut h = Heap::new();
        assert_eq!(h.values_equal(Value::Int(1), Value::Int(1)), Ok(true));
        assert_eq!(h.values_equal(Value::Int(1), Value::Int(2)), Ok(false));
        assert_eq!(h.values_equal(Value::Unit, Value::Unit), Ok(true));
        let s1 = h.alloc_str("ab");
        let s2 = h.alloc_str("ab");
        let s3 = h.alloc_str("cd");
        // Different objects, equal contents.
        assert_eq!(h.values_equal(s1, s2), Ok(true));
        assert_eq!(h.values_equal(s1, s3), Ok(false));
        let a1 = h.alloc_array(vec![Value::Int(1), s1]);
        let a2 = h.alloc_array(vec![Value::Int(1), s2]);
        assert_eq!(h.values_equal(a1, a2), Ok(true));
    }

    #[test]
    fn arrays_of_different_lengths_are_unequal() {
        let mut h = Heap::new();
        let a = h.alloc_array(vec![Value::Int(1)]);
        let b = h.alloc_array(vec![Value::Int(1), Value::Int(2)]);
        assert_eq!(h.values_equal(a, b), Ok(false));
    }

    #[test]
    fn a_cyclic_array_equals_itself_by_identity() {
        let mut h = Heap::new();
        let a = h.alloc_array(vec![Value::Unit]);
        h.as_array_mut(a).unwrap()[0] = a;
        assert_eq!(h.values_equal(a, a), Ok(true));
    }

    #[test]
    fn comparing_two_distinct_cycles_reports_too_deep_rather_than_hanging() {
        let mut h = Heap::new();
        let a = h.alloc_array(vec![Value::Unit]);
        h.as_array_mut(a).unwrap()[0] = a;
        let b = h.alloc_array(vec![Value::Unit]);
        h.as_array_mut(b).unwrap()[0] = b;
        assert_eq!(h.values_equal(a, b), Err(EqError::TooDeep));
    }

    #[test]
    fn closures_cannot_be_compared() {
        let mut h = Heap::new();
        let c1 = h.alloc_closure(0, vec![]);
        let c2 = h.alloc_closure(0, vec![]);
        assert_eq!(h.values_equal(c1, c2), Err(EqError::Closure));
        assert!(h.compare(c1, c2).is_err());
    }

    #[test]
    fn ordering() {
        use std::cmp::Ordering;
        let mut h = Heap::new();
        assert_eq!(h.compare(Value::Int(1), Value::Int(2)), Ok(Ordering::Less));
        assert_eq!(
            h.compare(Value::Float(2.0), Value::Float(1.0)),
            Ok(Ordering::Greater)
        );
        assert_eq!(
            h.compare(Value::Bool(false), Value::Bool(true)),
            Ok(Ordering::Less)
        );
        let s1 = h.alloc_str("abc");
        let s2 = h.alloc_str("abd");
        assert_eq!(h.compare(s1, s2), Ok(Ordering::Less));
        // Arrays compare lexicographically, shorter-prefix first.
        let a1 = h.alloc_array(vec![Value::Int(1), Value::Int(2)]);
        let a2 = h.alloc_array(vec![Value::Int(1), Value::Int(3)]);
        let a3 = h.alloc_array(vec![Value::Int(1)]);
        assert_eq!(h.compare(a1, a2), Ok(Ordering::Less));
        assert_eq!(h.compare(a1, a3), Ok(Ordering::Greater));
    }

    #[test]
    fn nan_is_not_ordered() {
        let h = Heap::new();
        assert!(h
            .compare(Value::Float(f64::NAN), Value::Float(1.0))
            .is_err());
        // ...but equality is still well defined (and false).
        assert_eq!(
            h.values_equal(Value::Float(f64::NAN), Value::Float(f64::NAN)),
            Ok(false)
        );
    }

    #[test]
    fn formatting_matches_the_language_syntax() {
        let mut h = Heap::new();
        assert_eq!(h.format(Value::Unit), "()");
        assert_eq!(h.format(Value::Int(-7)), "-7");
        assert_eq!(h.format(Value::Bool(true)), "true");
        // Floats keep a decimal point so they are distinguishable from ints.
        assert_eq!(h.format(Value::Float(1.0)), "1.0");
        assert_eq!(h.format(Value::Float(1.5)), "1.5");
        assert_eq!(h.format(Value::Float(f64::NAN)), "nan");
        assert_eq!(h.format(Value::Float(f64::INFINITY)), "inf");
        let s = h.alloc_str("hi");
        assert_eq!(h.format(s), "hi");
        let a = h.alloc_array(vec![Value::Int(1), s, Value::Float(2.0)]);
        assert_eq!(h.format(a), "[1, hi, 2.0]");
        let empty = h.alloc_array(vec![]);
        assert_eq!(h.format(empty), "[]");
    }

    #[test]
    fn formatting_a_cycle_terminates() {
        let mut h = Heap::new();
        let a = h.alloc_array(vec![Value::Unit]);
        h.as_array_mut(a).unwrap()[0] = a;
        let s = h.format(a);
        assert!(
            s.ends_with("...]".trim_end_matches(']')) || s.contains("..."),
            "{s}"
        );
    }

    #[test]
    fn formatting_a_collected_object_says_so() {
        let mut h = Heap::new();
        let s = h.alloc_str("x");
        h.collect(&[]);
        assert_eq!(h.format(s), "<collected>");
    }

    #[test]
    fn value_tags_are_named() {
        assert_eq!(Value::Int(1).tag(), "int");
        assert_eq!(Value::Unit.tag(), "()");
        assert_eq!(Obj::Str(String::new()).kind(), "string");
        assert_eq!(Obj::Array(vec![]).kind(), "array");
    }

    #[test]
    fn float_formatting_edge_cases() {
        assert_eq!(format_float(0.0), "0.0");
        assert_eq!(format_float(-0.5), "-0.5");
        assert_eq!(format_float(1e20), "100000000000000000000");
        assert_eq!(format_float(f64::NEG_INFINITY), "-inf");
    }
}
