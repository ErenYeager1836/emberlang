//! IR optimisation passes.
//!
//! Four passes, each independently switchable via [`OptConfig`] so the
//! benchmarks can measure what every one buys (or fails to buy):
//!
//! 1. **Constant folding and propagation** (`const_fold`). A forward dataflow
//!    analysis over the CFG with a three-level lattice per virtual register
//!    (`Top` = not yet seen, `Const(c)`, `Bottom` = varying). It is
//!    *conditional* (in the style of SCCP): a branch on a known constant only
//!    propagates along the edge actually taken, so code guarded by `if false`
//!    does not pollute the analysis. Instructions whose result is a known
//!    constant are rewritten to `Const`, and branches on known conditions
//!    become jumps. Folding never changes behaviour: an operation that would
//!    fail at runtime (`1 / 0`, ordering a NaN) is left alone.
//!
//! 2. **Copy propagation** (`copy_prop`). Block-local: after `a = move b`,
//!    later uses of `a` read `b` directly until either is redefined.
//!
//! 3. **Dead-code elimination** (`dce`). Global backward liveness; deletes an
//!    instruction whose result is unused if it is pure *and cannot trap*
//!    ([`Instr::is_removable`]). So `let x = a[10];` survives even when `x` is
//!    never read: the optimised program raises exactly the runtime errors the
//!    unoptimised one does.
//!
//! 4. **CFG simplification** (`simplify_cfg`). Removes unreachable blocks,
//!    threads jumps through empty blocks, collapses branches with equal
//!    targets, and merges a block into its sole predecessor.
//!
//! The passes run to a fixed point (bounded), because each enables the others:
//! folding creates dead constants, DCE empties blocks, CFG simplification
//! merges them, merging exposes more block-local copies.
//!
//! The IR is not SSA, but virtual registers cannot alias (closures capture by
//! value, copying at creation), so register-level dataflow is sound without a
//! points-to analysis. Memory is never reasoned about: array reads, global
//! reads and calls are all treated as opaque.

use crate::ir::{Block, BlockId, Const, Function, Instr, Program, Term, VReg};
use crate::ops::{const_identical, fold_binary, fold_unary};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptConfig {
    pub const_fold: bool,
    pub copy_prop: bool,
    pub dce: bool,
    pub simplify_cfg: bool,
}

impl OptConfig {
    pub const fn all() -> Self {
        OptConfig {
            const_fold: true,
            copy_prop: true,
            dce: true,
            simplify_cfg: true,
        }
    }

    pub const fn none() -> Self {
        OptConfig {
            const_fold: false,
            copy_prop: false,
            dce: false,
            simplify_cfg: false,
        }
    }
}

impl Default for OptConfig {
    fn default() -> Self {
        Self::all()
    }
}

/// What the optimiser did, for the CLI's `--stats` and the benchmark report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptStats {
    pub instrs_before: usize,
    pub instrs_after: usize,
    pub blocks_before: usize,
    pub blocks_after: usize,
    pub folded: usize,
    pub branches_folded: usize,
    pub copies_propagated: usize,
    pub dead_removed: usize,
    pub blocks_removed: usize,
    pub rounds: usize,
}

/// Maximum fixed-point rounds per function. Each round strictly shrinks or
/// simplifies the program, so this is only a guard against a pass bug.
const MAX_ROUNDS: usize = 16;

/// Optimise every function in place.
pub fn optimize(p: &mut Program, cfg: OptConfig) -> OptStats {
    let mut st = OptStats {
        instrs_before: p.instr_count(),
        blocks_before: p.block_count(),
        ..OptStats::default()
    };
    for f in &mut p.funcs {
        optimize_function(f, cfg, &mut st);
    }
    st.instrs_after = p.instr_count();
    st.blocks_after = p.block_count();
    st
}

fn optimize_function(f: &mut Function, cfg: OptConfig, st: &mut OptStats) {
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        st.rounds += 1;
        if cfg.const_fold {
            changed |= const_fold(f, st);
        }
        if cfg.copy_prop {
            changed |= copy_prop(f, st);
        }
        if cfg.dce {
            changed |= dce(f, st);
        }
        if cfg.simplify_cfg {
            changed |= simplify_cfg(f, st);
        }
        if !changed {
            break;
        }
    }
}

// ===========================================================================
// 1. Constant folding / propagation
// ===========================================================================

#[derive(Clone, Debug)]
enum Lat {
    /// Not reached yet / undefined.
    Top,
    Const(Const),
    /// Varies, or is unknown.
    Bottom,
}

fn meet(a: &Lat, b: &Lat) -> Lat {
    match (a, b) {
        (Lat::Top, x) | (x, Lat::Top) => x.clone(),
        (Lat::Bottom, _) | (_, Lat::Bottom) => Lat::Bottom,
        (Lat::Const(x), Lat::Const(y)) => {
            if const_identical(x, y) {
                Lat::Const(x.clone())
            } else {
                Lat::Bottom
            }
        }
    }
}

fn lat_changed(old: &Lat, new: &Lat) -> bool {
    match (old, new) {
        (Lat::Top, Lat::Top) | (Lat::Bottom, Lat::Bottom) => false,
        (Lat::Const(a), Lat::Const(b)) => !const_identical(a, b),
        _ => true,
    }
}

type State = Vec<Lat>;

/// The lattice value an instruction assigns to its destination.
fn transfer(i: &Instr, st: &State) -> Option<(VReg, Lat)> {
    let dst = i.dst()?;
    let v = match i {
        Instr::Const { val, .. } => Lat::Const(val.clone()),
        Instr::Move { src, .. } => st[*src as usize].clone(),
        Instr::Unary { op, src, .. } => match &st[*src as usize] {
            Lat::Const(c) => fold_unary(*op, c).map_or(Lat::Bottom, Lat::Const),
            Lat::Top => Lat::Top,
            Lat::Bottom => Lat::Bottom,
        },
        Instr::Bin { op, lhs, rhs, .. } => match (&st[*lhs as usize], &st[*rhs as usize]) {
            (Lat::Const(a), Lat::Const(b)) => {
                fold_binary(*op, a, b).map_or(Lat::Bottom, Lat::Const)
            }
            (Lat::Bottom, _) | (_, Lat::Bottom) => Lat::Bottom,
            _ => Lat::Top,
        },
        _ => Lat::Bottom,
    };
    Some((dst, v))
}

fn const_fold(f: &mut Function, stats: &mut OptStats) -> bool {
    let n = f.blocks.len();
    let idx_of: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Entry state: parameters vary, everything else is undefined.
    let mut entry: State = vec![Lat::Top; f.n_vregs];
    for slot in entry.iter_mut().take(f.n_params) {
        *slot = Lat::Bottom;
    }
    let mut ins: Vec<Option<State>> = vec![None; n];
    ins[0] = Some(entry);
    let mut work: Vec<usize> = vec![0];
    let mut guard = 0usize;

    while let Some(bi) = work.pop() {
        guard += 1;
        if guard > 100_000 + 64 * n {
            // The lattice has finite height so this cannot happen; bail out
            // conservatively rather than spin if a bug ever makes it so.
            return false;
        }
        let mut state = ins[bi].clone().expect("queued block has a state");
        for i in &f.blocks[bi].instrs {
            if let Some((d, v)) = transfer(i, &state) {
                state[d as usize] = v;
            }
        }
        let succs: Vec<BlockId> = match &f.blocks[bi].term {
            Term::Branch {
                cond,
                then_blk,
                else_blk,
            } => match &state[*cond as usize] {
                Lat::Const(Const::Bool(true)) => vec![*then_blk],
                Lat::Const(Const::Bool(false)) => vec![*else_blk],
                Lat::Top => vec![],
                _ => vec![*then_blk, *else_blk],
            },
            t => t.successors(),
        };
        for s in succs {
            let si = idx_of[&s];
            let changed = match &mut ins[si] {
                None => {
                    ins[si] = Some(state.clone());
                    true
                }
                Some(existing) => {
                    let mut ch = false;
                    for (e, n) in existing.iter_mut().zip(state.iter()) {
                        let m = meet(e, n);
                        if lat_changed(e, &m) {
                            *e = m;
                            ch = true;
                        }
                    }
                    ch
                }
            };
            if changed {
                work.push(si);
            }
        }
    }

    // Rewrite using the fixed point.
    let mut changed = false;
    for (bi, block) in f.blocks.iter_mut().enumerate() {
        let Some(in_state) = &ins[bi] else { continue };
        let mut state = in_state.clone();
        for i in block.instrs.iter_mut() {
            let res = transfer(i, &state);
            if let Some((d, v)) = res {
                if !matches!(i, Instr::Const { .. }) {
                    if let Lat::Const(c) = &v {
                        if matches!(
                            i,
                            Instr::Move { .. } | Instr::Unary { .. } | Instr::Bin { .. }
                        ) {
                            *i = Instr::Const {
                                dst: d,
                                val: c.clone(),
                            };
                            stats.folded += 1;
                            changed = true;
                        }
                    }
                }
                state[d as usize] = v;
            }
        }
        if let Term::Branch {
            cond,
            then_blk,
            else_blk,
        } = &block.term
        {
            if let Lat::Const(Const::Bool(b)) = &state[*cond as usize] {
                block.term = Term::Jump(if *b { *then_blk } else { *else_blk });
                stats.branches_folded += 1;
                changed = true;
            }
        }
    }
    changed
}

// ===========================================================================
// 2. Copy propagation (block-local)
// ===========================================================================

fn copy_prop(f: &mut Function, stats: &mut OptStats) -> bool {
    let mut changed = false;
    for block in &mut f.blocks {
        // (copy, original): reads of `copy` may read `original` instead.
        let mut pairs: Vec<(VReg, VReg)> = Vec::new();
        let mut out: Vec<Instr> = Vec::with_capacity(block.instrs.len());
        for mut i in std::mem::take(&mut block.instrs) {
            let mut seen: Vec<VReg> = Vec::new();
            for u in i.uses() {
                if seen.contains(&u) {
                    continue;
                }
                seen.push(u);
                if let Some(&(_, orig)) = pairs.iter().find(|(c, _)| *c == u) {
                    i.rename_uses(u, orig);
                    stats.copies_propagated += 1;
                    changed = true;
                }
            }
            // A self-move is a no-op.
            if let Instr::Move { dst, src } = &i {
                if dst == src {
                    changed = true;
                    continue;
                }
            }
            if let Some(d) = i.dst() {
                pairs.retain(|(c, o)| *c != d && *o != d);
                if let Instr::Move { dst, src } = &i {
                    pairs.push((*dst, *src));
                }
            }
            out.push(i);
        }
        block.instrs = out;
        for u in block.term.uses() {
            if let Some(&(_, orig)) = pairs.iter().find(|(c, _)| *c == u) {
                block.term.rename_uses(u, orig);
                stats.copies_propagated += 1;
                changed = true;
            }
        }
    }
    changed
}

// ===========================================================================
// 3. Dead-code elimination
// ===========================================================================

fn dce(f: &mut Function, stats: &mut OptStats) -> bool {
    let n = f.blocks.len();
    let nv = f.n_vregs;
    let idx_of: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // live_out per block, by backward fixed point.
    let mut live_out: Vec<Vec<bool>> = vec![vec![false; nv]; n];
    let mut live_in: Vec<Vec<bool>> = vec![vec![false; nv]; n];
    let mut dirty = true;
    while dirty {
        dirty = false;
        for bi in (0..n).rev() {
            let b = &f.blocks[bi];
            let mut out = vec![false; nv];
            for s in b.term.successors() {
                for (o, i) in out.iter_mut().zip(live_in[idx_of[&s]].iter()) {
                    *o |= *i;
                }
            }
            let mut live = out.clone();
            for u in b.term.uses() {
                live[u as usize] = true;
            }
            for i in b.instrs.iter().rev() {
                if let Some(d) = i.dst() {
                    live[d as usize] = false;
                }
                for u in i.uses() {
                    live[u as usize] = true;
                }
            }
            if out != live_out[bi] || live != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = live;
                dirty = true;
            }
        }
    }

    let mut changed = false;
    for bi in 0..n {
        let mut live = live_out[bi].clone();
        for u in f.blocks[bi].term.uses() {
            live[u as usize] = true;
        }
        let instrs = std::mem::take(&mut f.blocks[bi].instrs);
        let mut kept: Vec<Instr> = Vec::with_capacity(instrs.len());
        for i in instrs.into_iter().rev() {
            if let Some(d) = i.dst() {
                if !live[d as usize] && i.is_removable() {
                    stats.dead_removed += 1;
                    changed = true;
                    continue;
                }
                live[d as usize] = false;
            }
            for u in i.uses() {
                live[u as usize] = true;
            }
            kept.push(i);
        }
        kept.reverse();
        f.blocks[bi].instrs = kept;
    }
    changed
}

// ===========================================================================
// 4. CFG simplification
// ===========================================================================

fn simplify_cfg(f: &mut Function, stats: &mut OptStats) -> bool {
    let mut changed = false;

    // (a) A branch with identical arms is a jump.
    for b in &mut f.blocks {
        if let Term::Branch {
            then_blk, else_blk, ..
        } = b.term
        {
            if then_blk == else_blk {
                b.term = Term::Jump(then_blk);
                changed = true;
            }
        }
    }

    // (b) Thread jumps through empty blocks.
    let entry = f.blocks[0].id;
    let forward: HashMap<BlockId, BlockId> = f
        .blocks
        .iter()
        .filter(|b| b.id != entry && b.instrs.is_empty())
        .filter_map(|b| match b.term {
            Term::Jump(t) if t != b.id => Some((b.id, t)),
            _ => None,
        })
        .collect();
    if !forward.is_empty() {
        let resolve = |mut id: BlockId| {
            // Bounded, so a cycle of empty blocks (an empty infinite loop)
            // terminates instead of spinning.
            for _ in 0..forward.len() + 1 {
                match forward.get(&id) {
                    Some(&n) => id = n,
                    None => break,
                }
            }
            id
        };
        for b in &mut f.blocks {
            let targets = b.term.successors();
            for t in targets {
                let r = resolve(t);
                if r != t {
                    b.term.retarget(t, r);
                    changed = true;
                }
            }
        }
    }

    // (c) Drop unreachable blocks.
    let reachable = reachable_blocks(f);
    let before = f.blocks.len();
    f.blocks.retain(|b| reachable.contains(&b.id));
    if f.blocks.len() != before {
        stats.blocks_removed += before - f.blocks.len();
        changed = true;
    }

    // (d) Merge a block into its sole predecessor.
    loop {
        let mut preds: HashMap<BlockId, usize> = HashMap::new();
        for b in &f.blocks {
            for s in b.term.successors() {
                *preds.entry(s).or_insert(0) += 1;
            }
        }
        let entry = f.blocks[0].id;
        let mut merged = false;
        for ai in 0..f.blocks.len() {
            if let Term::Jump(bid) = f.blocks[ai].term {
                if bid != f.blocks[ai].id && bid != entry && preds.get(&bid) == Some(&1) {
                    let bi = f
                        .blocks
                        .iter()
                        .position(|b| b.id == bid)
                        .expect("target exists");
                    let removed: Block = f.blocks.remove(bi);
                    let ai = if bi < ai { ai - 1 } else { ai };
                    f.blocks[ai].instrs.extend(removed.instrs);
                    f.blocks[ai].term = removed.term;
                    stats.blocks_removed += 1;
                    changed = true;
                    merged = true;
                    break;
                }
            }
        }
        if !merged {
            break;
        }
    }
    changed
}

fn reachable_blocks(f: &Function) -> HashSet<BlockId> {
    let mut seen = HashSet::new();
    let mut stack = vec![f.blocks[0].id];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(b) = f.blocks.iter().find(|b| b.id == id) {
            stack.extend(b.term.successors());
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::lower_source;

    fn compile(src: &str, cfg: OptConfig) -> (Program, OptStats) {
        let mut p = lower_source(src).unwrap_or_else(|e| {
            panic!(
                "{src:?}: {:?}",
                e.iter().map(|d| d.message.clone()).collect::<Vec<_>>()
            )
        });
        let st = optimize(&mut p, cfg);
        (p, st)
    }

    fn opt(src: &str) -> Program {
        compile(src, OptConfig::all()).0
    }

    /// The IR text of the function called `name`, blocks and all.
    fn func_text(p: &Program, name: &str) -> String {
        let f = p
            .funcs
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no fn {name}"));
        let one = Program {
            funcs: vec![f.clone()],
            entry: 0,
            n_globals: 0,
            global_names: vec![],
        };
        one.render()
            .lines()
            .skip(1)
            .map(|l| l.trim().to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn entry_text(p: &Program) -> String {
        func_text(p, "main")
    }

    // ---- constant folding -----------------------------------------------

    #[test]
    fn arithmetic_on_constants_folds_to_a_single_constant() {
        let p = opt("let x = 1 + 2 * 3;");
        assert_eq!(entry_text(&p), "bb0:\nv4 = const 7\nsetglobal 0 = v4\nret");
    }

    #[test]
    fn folding_without_dce_leaves_the_dead_operands_behind() {
        // Folding alone only rewrites; DCE is what deletes the leftovers.
        let cfg = OptConfig {
            const_fold: true,
            ..OptConfig::none()
        };
        let (p, _) = compile("let x = 1 + 2 * 3;", cfg);
        let t = entry_text(&p);
        assert!(t.contains("v4 = const 7"), "{t}");
        assert!(t.contains("v1 = const 2"), "{t}");
    }

    #[test]
    fn folds_every_scalar_type() {
        assert!(entry_text(&opt("let x = 1.5 +. 2.0;")).contains("const 3.5"));
        assert!(entry_text(&opt(r#"let x = "ab" ++ "cd";"#)).contains("const \"abcd\""));
        assert!(entry_text(&opt("let x = 3 < 4;")).contains("const true"));
        assert!(entry_text(&opt("let x = !(1 == 2);")).contains("const true"));
        assert!(entry_text(&opt("let x = -(3);")).contains("const -3"));
        assert!(entry_text(&opt("let x = -.2.5;")).contains("const -2.5"));
    }

    #[test]
    fn folded_integer_arithmetic_wraps_like_the_runtime() {
        let p = opt("let x = 9223372036854775807 + 1;");
        assert!(
            entry_text(&p).contains(&format!("const {}", i64::MIN)),
            "{}",
            entry_text(&p)
        );
    }

    #[test]
    fn operations_that_would_fail_at_runtime_are_not_folded() {
        // Folding `1 / 0` would turn a runtime error into a compile-time
        // panic or silently into a value.
        let t = entry_text(&opt("let x = 1 / 0;"));
        assert!(t.contains("div"), "{t}");
        let t = entry_text(&opt("let x = 1 % 0;"));
        assert!(t.contains("mod"), "{t}");
        // Ordering a NaN is a runtime error as well.
        let t = entry_text(&opt("let x = (0.0 /. 0.0) < 1.0;"));
        assert!(t.contains("lt"), "{t}");
    }

    #[test]
    fn nan_equality_folds_to_the_ieee_answer() {
        // (Inside a function: top-level `let`s are globals and are never
        // propagated, since any call may rebind them.)
        let t = func_text(
            &opt("fn f() { let n = 0.0 /. 0.0; n == n } print(f());"),
            "f",
        );
        assert!(t.contains("const false"), "{t}");
        assert!(!t.contains("eq"), "{t}");
    }

    #[test]
    fn constants_propagate_through_locals_and_blocks() {
        let p =
            opt("fn f() { let a = 2; let b = a * 3; if true { b + 1 } else { 0 } } print(f());");
        let t = func_text(&p, "f");
        assert_eq!(t, "bb0:\nv5 = const 7\nret v5", "{t}");
    }

    #[test]
    fn a_variable_assigned_in_a_loop_is_not_treated_as_constant() {
        // `i` is 0 on entry but not on the back edge. Treating it as
        // constant would be the classic unsound-propagation bug.
        let p = opt("fn f(n) { let i = 0; while i < n { i = i + 1; } i } print(f(3));");
        let t = func_text(&p, "f");
        assert!(t.contains("add"), "the increment was folded away:\n{t}");
        assert!(t.contains("lt"), "the loop test was folded away:\n{t}");
        assert!(!t.ends_with("ret v0") || t.contains("add"), "{t}");
    }

    #[test]
    fn a_variable_set_differently_on_two_paths_is_not_constant() {
        let p = opt("fn f(c) { let x = 1; if c { x = 2; } x + 1 } print(f(true));");
        assert!(func_text(&p, "f").contains("add"), "{}", func_text(&p, "f"));
    }

    #[test]
    fn a_variable_set_identically_on_two_paths_is_constant() {
        let p = opt("fn f(c) { let x = 1; if c { x = 5; } else { x = 5; } x + 1 } print(f(true));");
        let t = func_text(&p, "f");
        assert!(t.contains("const 6"), "{t}");
        assert!(!t.contains("add"), "{t}");
    }

    #[test]
    fn signed_zero_constants_are_not_merged() {
        // 0.0 == -0.0, but 1.0 / 0.0 and 1.0 / -0.0 differ; merging them
        // would be wrong.
        let p = opt("fn f(c) { let z = 0.0; if c { z = -.0.0; } 1.0 /. z } print(f(true));");
        assert!(
            func_text(&p, "f").contains("fdiv"),
            "{}",
            func_text(&p, "f")
        );
    }

    // ---- branch folding --------------------------------------------------

    #[test]
    fn a_branch_on_a_constant_becomes_a_jump_and_the_dead_arm_disappears() {
        let p = opt("fn f() { if true { 1 } else { 2 } } print(f());");
        let t = func_text(&p, "f");
        assert_eq!(t, "bb0:\nv0 = const 1\nret v0", "{t}");
    }

    #[test]
    fn a_constant_false_loop_is_removed() {
        let p = opt("fn f() { let n = 0; while false { n = n + 1; } n } print(f());");
        let t = func_text(&p, "f");
        assert!(!t.contains("add"), "{t}");
        assert!(!t.contains("branch"), "{t}");
    }

    #[test]
    fn the_analysis_is_conditional_so_dead_code_does_not_pollute_it() {
        // The `x = 99` arm is unreachable. A non-conditional analysis would
        // merge 1 with 99 and give up; the conditional one keeps x == 1.
        let p = opt("fn f() { let x = 1; if false { x = 99; } x + 1 } print(f());");
        assert!(
            func_text(&p, "f").contains("const 2"),
            "{}",
            func_text(&p, "f")
        );
    }

    // ---- dead-code elimination ------------------------------------------

    #[test]
    fn unused_pure_computations_are_deleted() {
        let p = opt("fn f(a, b) { let unused = a * b + 1; a } print(f(1, 2));");
        assert_eq!(func_text(&p, "f"), "bb0:\nret v0");
    }

    #[test]
    fn side_effects_are_never_deleted() {
        let p =
            opt("fn f(a) { print(a); let arr = [1]; arr[0] = a; push(arr, 2); 0 } print(f(1));");
        let t = func_text(&p, "f");
        assert!(t.contains("print("), "{t}");
        assert!(t.contains("arrset"), "{t}");
        assert!(t.contains("push("), "{t}");
    }

    #[test]
    fn calls_are_never_deleted_even_if_the_result_is_unused() {
        let p = opt("fn g() { print(1); 0 } fn f() { g(); 0 } print(f());");
        assert!(
            func_text(&p, "f").contains("call"),
            "{}",
            func_text(&p, "f")
        );
    }

    #[test]
    fn instructions_that_can_trap_are_kept_so_errors_are_preserved() {
        // `x` is unused, but `a[10]` may be out of bounds and `a / b` may
        // divide by zero. Deleting them would silently swallow the error.
        let t = func_text(&opt("fn f(a) { let x = a[10]; 0 } print(f([1]));"), "f");
        assert!(t.contains("arrget"), "{t}");
        let t = func_text(&opt("fn f(a, b) { let x = a / b; 0 } print(f(1, 0));"), "f");
        assert!(t.contains("div"), "{t}");
        let t = func_text(
            &opt("fn f(n) { let x = array_new(n, 0); 0 } print(f(-1));"),
            "f",
        );
        assert!(t.contains("array_new"), "{t}");
    }

    #[test]
    fn a_value_used_only_on_one_path_is_kept() {
        let p = opt("fn f(c, a) { let t = a + 1; if c { t } else { 0 } } print(f(true, 1));");
        assert!(func_text(&p, "f").contains("add"), "{}", func_text(&p, "f"));
    }

    #[test]
    fn dead_stores_in_a_loop_are_removed_but_live_ones_are_not() {
        let p = opt("fn f(n) { let i = 0; let s = 0; let dead = 0;
               while i < n { dead = i * 2; s = s + i; i = i + 1; } s } print(f(3));");
        let t = func_text(&p, "f");
        assert!(!t.contains("mul"), "dead store survived:\n{t}");
        assert!(t.contains("add"), "{t}");
    }

    // ---- copy propagation ------------------------------------------------

    #[test]
    fn copies_are_propagated_within_a_block() {
        let p = opt("fn f(a) { let b = a; let c = b; c + 1 } print(f(1));");
        let t = func_text(&p, "f");
        assert!(t.contains("add v0, v"), "{t}");
        assert!(!t.contains("move"), "{t}");
    }

    #[test]
    fn a_copy_is_not_propagated_past_a_redefinition_of_its_source() {
        // b = a; a = a + 1; use b  -- b must still see the OLD a.
        let p = opt("fn f(a) { let b = a; a = a + 1; b * 10 + a } print(f(1));");
        let t = func_text(&p, "f");
        // `b` has to survive as a separate register from the updated `a`.
        assert!(t.contains("mul"), "{t}");
        let cfg = OptConfig::none();
        let (reference, _) = compile(
            "fn f(a) { let b = a; a = a + 1; b * 10 + a } print(f(1));",
            cfg,
        );
        assert!(reference.instr_count() >= p.instr_count());
    }

    #[test]
    fn a_copy_is_not_propagated_past_a_redefinition_of_the_copy() {
        let p = opt("fn f(a, z) { let b = a; b = z; b + 1 } print(f(1, 2));");
        let t = func_text(&p, "f");
        // b + 1 must read z (v1), never a (v0).
        assert!(t.contains("add v1,"), "{t}");
    }

    // ---- CFG simplification ---------------------------------------------

    #[test]
    fn code_after_a_return_is_removed() {
        let p = opt("fn f() { return 1; print(2); 3 } print(f());");
        let t = func_text(&p, "f");
        assert!(!t.contains("print"), "{t}");
    }

    #[test]
    fn straight_line_blocks_are_merged() {
        let p = opt("fn f(c) { if c { print(1); } print(2); 0 } print(f(true));");
        // Fewer blocks than lowering produced.
        let (raw, _) = compile(
            "fn f(c) { if c { print(1); } print(2); 0 } print(f(true));",
            OptConfig::none(),
        );
        assert!(p.block_count() < raw.block_count());
    }

    #[test]
    fn an_empty_infinite_loop_does_not_hang_the_optimiser() {
        let (p, _) = compile("fn f() { while true { } 0 } print(1);", OptConfig::all());
        assert!(!p.funcs.is_empty());
    }

    #[test]
    fn the_entry_block_stays_first() {
        let p = opt("fn f(n) { let i = 0; while i < n { i = i + 1; } i } print(f(3));");
        for f in &p.funcs {
            // Entry is whatever block 0 is; every other block must be
            // reachable from it, which `simplify_cfg` guarantees.
            let reach = reachable_blocks(f);
            assert_eq!(reach.len(), f.blocks.len(), "{}", p.render());
        }
    }

    // ---- whole-pass properties -------------------------------------------

    #[test]
    fn optimising_is_idempotent() {
        let srcs = [
            "let x = 1 + 2;",
            "fn f(n) { let i = 0; let s = 0; while i < n { s = s + i * 2; i = i + 1; } s } print(f(5));",
            "fn g(c) { if c { 1 } else { 2 } } print(g(true));",
            "fn fib(n) { if n < 2 { n } else { fib(n-1) + fib(n-2) } } print(fib(5));",
        ];
        for src in srcs {
            let (mut p, _) = compile(src, OptConfig::all());
            let once = p.render();
            optimize(&mut p, OptConfig::all());
            assert_eq!(once, p.render(), "not idempotent for {src}");
        }
    }

    #[test]
    fn optimising_never_grows_the_program() {
        let srcs = [
            "let x = 1 + 2;",
            "fn fib(n) { if n < 2 { n } else { fib(n-1) + fib(n-2) } } print(fib(5));",
            "let a = [1,2,3]; let i = 0; while i < 3 { print(a[i]); i = i + 1; }",
        ];
        for src in srcs {
            let (_, st) = compile(src, OptConfig::all());
            assert!(st.instrs_after <= st.instrs_before, "{src}: {st:?}");
            assert!(st.blocks_after <= st.blocks_before, "{src}: {st:?}");
        }
    }

    #[test]
    fn with_everything_disabled_the_ir_is_untouched() {
        let src = "fn f(n) { let x = 1 + 2; x * n } print(f(4));";
        let (p, st) = compile(src, OptConfig::none());
        let reference = lower_source(src).unwrap();
        assert_eq!(p.render(), reference.render());
        assert_eq!(st.instrs_before, st.instrs_after);
        assert_eq!(st.folded + st.dead_removed + st.copies_propagated, 0);
    }

    #[test]
    fn stats_report_what_was_done() {
        let (_, st) = compile("let x = 1 + 2 * 3;", OptConfig::all());
        assert!(st.folded >= 2, "{st:?}");
        assert!(st.dead_removed >= 3, "{st:?}");
        assert!(st.instrs_after < st.instrs_before, "{st:?}");
    }
}
