//! Register allocation: linear scan over live intervals.
//!
//! Lowering hands out virtual registers freely -- one per temporary -- so a
//! function can use hundreds. A register VM wants each frame to be as small as
//! possible (frames are zeroed and scanned by the GC), so this pass maps
//! virtual registers onto a small set of physical ones, reusing a register as
//! soon as its previous occupant is dead. This is the Poletto & Sarkar linear
//! scan algorithm:
//!
//! 1. Number every instruction in layout order. An instruction at index `n`
//!    *reads* at position `2n` and *writes* at `2n + 1`. Splitting the two is
//!    what lets `v2 = add v0, v1` reuse the register of an operand that dies
//!    there: the operand's interval ends at `2n`, the result's begins at
//!    `2n + 1`.
//! 2. Run block-level liveness (backward dataflow) so that values live across
//!    block boundaries -- loop-carried variables, `if` results -- are covered.
//! 3. Collapse each virtual register to one interval `[first, last]` covering
//!    every position where it is defined, used, or live across a block edge.
//!    One interval per register (no holes, no splitting) is the simplification
//!    that makes this *linear* scan: it can waste a register inside a hole but
//!    is never wrong.
//! 4. Scan intervals in start order, keeping an active set. When an interval
//!    starts, free the registers of any that have ended, then take the lowest
//!    free register -- preferring the source's register when the instruction
//!    is a `move`, which usually turns the move into a no-op (coalescing).
//!
//! There is **no spilling**. If more virtual registers are simultaneously live
//! than the VM has registers, compilation fails with an error (see
//! `codegen`). With 16-bit register numbers that needs tens of thousands of
//! live variables, which no program a person writes reaches, and it keeps the
//! allocator small enough to be obviously correct. This is documented as a
//! limitation.
//!
//! Parameters are pre-coloured: parameter `i` lives in physical register `i`,
//! because the calling convention places arguments there.

use crate::ir::{BlockId, Function, Instr, VReg};
use std::collections::HashMap;

/// One virtual register's live range, in instruction positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interval {
    pub vreg: VReg,
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug)]
pub struct Allocation {
    /// Physical register of each virtual register. `NO_REG` if the vreg is
    /// never defined or used (it occupies nothing).
    pub reg_of: Vec<u16>,
    /// Number of physical registers used; the frame's base size.
    pub n_regs: usize,
    pub intervals: Vec<Interval>,
}

pub const NO_REG: u16 = u16::MAX;

#[derive(Debug, PartialEq, Eq)]
pub enum AllocError {
    /// More physical registers needed than the 16-bit encoding can address.
    TooManyRegisters,
}

/// Block-level liveness: for each block (by index), the set of virtual
/// registers live on entry and on exit.
pub fn liveness(f: &Function) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let n = f.blocks.len();
    let nv = f.n_vregs;
    let idx_of: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut live_in = vec![vec![false; nv]; n];
    let mut live_out = vec![vec![false; nv]; n];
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
    (live_in, live_out)
}

/// Compute one live interval per virtual register that is ever mentioned.
pub fn build_intervals(f: &Function) -> Vec<Interval> {
    let nv = f.n_vregs;
    let (live_in, live_out) = liveness(f);
    let mut lo = vec![u32::MAX; nv];
    let mut hi = vec![0u32; nv];
    let mut seen = vec![false; nv];
    let mut touch = |v: VReg, pos: u32| {
        let v = v as usize;
        seen[v] = true;
        lo[v] = lo[v].min(pos);
        hi[v] = hi[v].max(pos);
    };

    // Parameters are defined on entry, before any instruction.
    for p in 0..f.n_params as VReg {
        touch(p, 0);
    }

    let mut n: u32 = 0;
    for (bi, b) in f.blocks.iter().enumerate() {
        let block_start = 2 * n;
        for i in &b.instrs {
            for u in i.uses() {
                touch(u, 2 * n);
            }
            if let Some(d) = i.dst() {
                touch(d, 2 * n + 1);
            }
            n += 1;
        }
        // The terminator is the block's last instruction.
        for u in b.term.uses() {
            touch(u, 2 * n);
        }
        let block_end = 2 * n + 1;
        n += 1;

        for v in 0..nv {
            if live_in[bi][v] {
                touch(v as VReg, block_start);
            }
            if live_out[bi][v] {
                touch(v as VReg, block_end);
            }
        }
    }

    (0..nv)
        .filter(|&v| seen[v])
        .map(|v| Interval {
            vreg: v as VReg,
            start: lo[v],
            end: hi[v],
        })
        .collect()
}

/// For each vreg defined by a `move`, the vreg it copies. Used as a hint so
/// the destination prefers the source's physical register.
fn move_hints(f: &Function) -> HashMap<VReg, VReg> {
    let mut h = HashMap::new();
    for b in &f.blocks {
        for i in &b.instrs {
            if let Instr::Move { dst, src } = i {
                h.entry(*dst).or_insert(*src);
            }
        }
    }
    h
}

pub fn allocate(f: &Function) -> Result<Allocation, AllocError> {
    let mut intervals = build_intervals(f);
    intervals.sort_by_key(|iv| (iv.start, iv.vreg));
    let hints = move_hints(f);

    let mut reg_of = vec![NO_REG; f.n_vregs];
    // `owner[r]` is the interval currently holding physical register `r`.
    let mut owner: Vec<Option<Interval>> = Vec::new();
    let mut max_reg = f.n_params;

    // Pre-colour the parameters.
    for (p, slot) in reg_of.iter_mut().enumerate().take(f.n_params) {
        *slot = p as u16;
    }

    for iv in &intervals {
        // Free every register whose occupant ended before this one starts.
        for slot in owner.iter_mut() {
            if let Some(o) = slot {
                if o.end < iv.start {
                    *slot = None;
                }
            }
        }

        let reg = if (iv.vreg as usize) < f.n_params {
            iv.vreg as usize
        } else {
            let hinted = hints
                .get(&iv.vreg)
                .map(|s| reg_of[*s as usize])
                .filter(|&r| r != NO_REG)
                .map(|r| r as usize)
                .filter(|&r| owner.get(r).map(|o| o.is_none()).unwrap_or(true));
            match hinted {
                Some(r) => r,
                None => (0..)
                    .find(|&r| owner.get(r).map(|o| o.is_none()).unwrap_or(true))
                    .expect("an unbounded range has a free register"),
            }
        };

        if reg >= NO_REG as usize {
            return Err(AllocError::TooManyRegisters);
        }
        if owner.len() <= reg {
            owner.resize(reg + 1, None);
        }
        owner[reg] = Some(*iv);
        reg_of[iv.vreg as usize] = reg as u16;
        max_reg = max_reg.max(reg + 1);
    }

    Ok(Allocation {
        reg_of,
        n_regs: max_reg,
        intervals,
    })
}

/// Independent validity check, used by tests (and available to debug builds).
///
/// Rather than trusting the intervals, this recomputes liveness at every
/// instruction boundary and requires that (a) all registers live at the same
/// point are assigned distinct physical registers, and (b) a definition does
/// not overwrite any *other* value that is still live afterwards.
pub fn check_allocation(f: &Function, a: &Allocation) -> Result<(), String> {
    let (_, live_out) = liveness(f);
    let reg = |v: VReg| a.reg_of[v as usize];

    let distinct = |live: &[bool], what: &str| -> Result<(), String> {
        let mut owner: HashMap<u16, VReg> = HashMap::new();
        for (v, &l) in live.iter().enumerate() {
            if !l {
                continue;
            }
            let r = reg(v as VReg);
            if r == NO_REG {
                return Err(format!("v{v} is live at {what} but has no register"));
            }
            if let Some(&other) = owner.get(&r) {
                return Err(format!(
                    "v{other} and v{v} share r{r} while both live at {what}"
                ));
            }
            owner.insert(r, v as VReg);
        }
        Ok(())
    };

    for (bi, b) in f.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        for u in b.term.uses() {
            live[u as usize] = true;
        }
        distinct(&live, &format!("bb{} terminator", b.id))?;
        for (k, i) in b.instrs.iter().enumerate().rev() {
            // `live` is the set live *after* instruction k.
            if let Some(d) = i.dst() {
                for (v, &l) in live.iter().enumerate() {
                    if l && v as VReg != d && reg(v as VReg) == reg(d) {
                        return Err(format!(
                            "bb{} instr {k}: defining v{d} clobbers live v{v} in r{}",
                            b.id,
                            reg(d)
                        ));
                    }
                }
                live[d as usize] = false;
            }
            for u in i.uses() {
                live[u as usize] = true;
            }
            distinct(&live, &format!("bb{} before instr {k}", b.id))?;
        }
    }
    // Parameters are live on entry and pinned to their index.
    for (p, &r) in a.reg_of.iter().enumerate().take(f.n_params) {
        if r != p as u16 {
            return Err(format!("param v{p} is in r{r}, not r{p}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::lower_source;
    use crate::opt::{optimize, OptConfig};

    fn funcs(src: &str, optimised: bool) -> crate::ir::Program {
        let mut p = lower_source(src).expect("compiles");
        if optimised {
            optimize(&mut p, OptConfig::all());
        }
        p
    }

    fn alloc_of(p: &crate::ir::Program, name: &str) -> (Function, Allocation) {
        let f = p
            .funcs
            .iter()
            .find(|f| f.name == name)
            .expect("function exists")
            .clone();
        let a = allocate(&f).expect("allocates");
        (f, a)
    }

    #[test]
    fn parameters_are_pinned_to_their_index() {
        let p = funcs("fn f(a, b, c) { c } print(f(1, 2, 3));", true);
        let (_, a) = alloc_of(&p, "f");
        assert_eq!(&a.reg_of[..3], &[0, 1, 2]);
    }

    #[test]
    fn registers_are_reused_once_a_value_is_dead() {
        // A chain of 20 dependent additions needs only a handful of registers
        // even though lowering created ~40 virtual ones.
        let mut body = String::from("a");
        for i in 1..=20 {
            body.push_str(&format!(" + {i}"));
        }
        let p = funcs(&format!("fn f(a) {{ {body} }} print(f(1));"), false);
        let (f, a) = alloc_of(&p, "f");
        assert!(f.n_vregs >= 40, "{}", f.n_vregs);
        assert!(
            a.n_regs <= 4,
            "chain used {} registers for {} vregs",
            a.n_regs,
            f.n_vregs
        );
        check_allocation(&f, &a).unwrap();
    }

    #[test]
    fn a_dying_operand_shares_a_register_with_the_result() {
        // `v1 = add v0, k` where v0 dies here: result may take v0's register.
        let p = funcs("fn f(a) { a + 1 } print(f(1));", true);
        let (f, a) = alloc_of(&p, "f");
        check_allocation(&f, &a).unwrap();
        assert!(a.n_regs <= 2, "{}", a.n_regs);
    }

    #[test]
    fn live_values_never_share_a_register() {
        // `a` and `b` are both live across the whole expression.
        let p = funcs("fn f(a, b) { (a + b) * (a - b) } print(f(5, 3));", true);
        let (f, al) = alloc_of(&p, "f");
        assert_ne!(al.reg_of[0], al.reg_of[1]);
        check_allocation(&f, &al).unwrap();
    }

    #[test]
    fn loop_carried_variables_keep_their_register_for_the_whole_loop() {
        let p = funcs(
            "fn f(n) { let i = 0; let s = 0; while i < n { s = s + i; i = i + 1; } s } print(f(4));",
            true,
        );
        let (f, a) = alloc_of(&p, "f");
        check_allocation(&f, &a).unwrap();
    }

    #[test]
    fn a_move_destination_is_coalesced_with_its_dying_source() {
        // After copy propagation the join register of an `if` is written by
        // moves; at least one of them should become `move r, r`.
        let p = funcs(
            "fn f(c, a, b) { if c { a + 1 } else { b + 2 } } print(f(true, 1, 2));",
            true,
        );
        let (f, a) = alloc_of(&p, "f");
        check_allocation(&f, &a).unwrap();
        let coalesced = f.blocks.iter().flat_map(|b| b.instrs.iter()).any(|i| {
            matches!(i, Instr::Move { dst, src } if a.reg_of[*dst as usize] == a.reg_of[*src as usize])
        });
        assert!(coalesced, "no move was coalesced:\n{}", p.render());
    }

    #[test]
    fn an_unused_definition_still_gets_a_register_that_is_valid() {
        // Unoptimised, so the dead definition is still there.
        let p = funcs("fn f(a) { let dead = a * 2; a } print(f(1));", false);
        let (f, a) = alloc_of(&p, "f");
        check_allocation(&f, &a).unwrap();
    }

    #[test]
    fn intervals_cover_definition_and_last_use() {
        let p = funcs(
            "fn f(a) { let x = a + 1; let y = x * 2; y } print(f(1));",
            false,
        );
        let f = p.funcs.iter().find(|f| f.name == "f").unwrap();
        let ivs = build_intervals(f);
        for iv in &ivs {
            assert!(iv.start <= iv.end, "{iv:?}");
        }
        // Every mentioned vreg has exactly one interval.
        let mut seen = std::collections::HashSet::new();
        for iv in &ivs {
            assert!(seen.insert(iv.vreg), "duplicate interval for v{}", iv.vreg);
        }
    }

    #[test]
    fn every_function_of_a_large_corpus_allocates_validly_with_and_without_opt() {
        let corpus = [
            "fn fib(n) { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } } print(fib(10));",
            "fn sum(xs) { let t = 0; let i = 0; while i < len(xs) { t = t + xs[i]; i = i + 1; } t } print(sum([1,2,3]));",
            "fn adder(n) { fn(x) { x + n } } print(adder(1)(2));",
            "fn a(n) { fn(x) { fn(y) { n + x + y } } } print(a(1)(2)(3));",
            "fn f(c, d) { (c && d) || (!c && !d) } print(f(true, false));",
            "fn counter(s) { let n = s; fn(k) { n = n + k; n } } let c = counter(0); print(c(1)); print(c(2));",
            "fn f(a, b, c, d, e) { let x = a + b; let y = c + d; let z = x * y; z + e } print(f(1,2,3,4,5));",
            "fn g(n) { let i = 0; let r = [0]; while i < n { if i % 2 == 0 { push(r, i); } i = i + 1; } r } print(g(7));",
            "let a = [3,1,2]; let i = 0; while i < 3 { a[i] = a[i] * 2; i = i + 1; } print(a);",
            "fn f(n) { if n == 0 { return 0; } let k = n - 1; return f(k) + 1; } print(f(5));",
        ];
        for src in corpus {
            for optimised in [false, true] {
                let p = funcs(src, optimised);
                for f in &p.funcs {
                    let a = allocate(f).expect("allocates");
                    check_allocation(f, &a).unwrap_or_else(|e| {
                        panic!("{src} (opt={optimised}) fn {}: {e}\n{}", f.name, p.render())
                    });
                    assert!(a.n_regs <= f.n_vregs.max(f.n_params));
                }
            }
        }
    }

    #[test]
    fn the_checker_rejects_a_deliberately_bad_allocation() {
        // Guard against a checker that accepts everything: put two
        // simultaneously live values in one register.
        let p = funcs("fn f(a, b) { a + b } print(f(1, 2));", false);
        let (f, mut a) = alloc_of(&p, "f");
        a.reg_of[1] = a.reg_of[0];
        assert!(check_allocation(&f, &a).is_err());
    }
}
