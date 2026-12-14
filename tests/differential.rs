//! Differential property tests.
//!
//! Random *well-typed* programs are generated and run through independent
//! implementations of the language; any disagreement is a bug in one of them.
//!
//! * optimised VM vs unoptimised VM: tests the optimiser (constant folding,
//!   copy propagation, DCE, CFG simplification) and compare-and-branch fusion;
//! * VM vs tree-walking interpreter: tests codegen, register allocation and
//!   the VM against an implementation that shares only the parser and type
//!   checker with them;
//! * GC stress vs normal: tests rooting.
//!
//! "Agree" means identical printed output *and* identical failure message, so
//! a program that divides by zero must divide by zero everywhere, after
//! printing the same prefix. The generators are deliberately willing to
//! produce such programs.
//!
//! Programs are generated as source text, typed by construction, so every
//! case reaches the back ends rather than being rejected by the checker.

use emberlang::driver::{run_program, Backend, CompileOptions, Outcome};
use emberlang::vm::VmConfig;
use proptest::prelude::*;

fn run(src: &str, backend: Backend, opts: CompileOptions, stress: bool) -> Outcome {
    let cfg = VmConfig {
        gc_stress: stress,
        ..VmConfig::default()
    };
    run_program(src, backend, opts, cfg)
}

/// Compare everything observable except the heap statistics, which
/// legitimately differ between back ends.
fn same(a: &Outcome, b: &Outcome) -> Result<(), String> {
    if a.output != b.output {
        return Err(format!(
            "output differs:\n--- a ---\n{}\n--- b ---\n{}",
            a.output, b.output
        ));
    }
    if a.failure != b.failure {
        return Err(format!(
            "failure differs: {:?} vs {:?}",
            a.failure, b.failure
        ));
    }
    Ok(())
}

/// Run `src` on every back end and require agreement.
fn agree(src: &str) -> Result<(), TestCaseError> {
    let reference = run(src, Backend::Vm, CompileOptions::unoptimized(), false);
    prop_assert_eq!(reference.gc.stale_derefs, 0);
    // A generator bug (ill-typed program) would be a silent loss of coverage.
    if let Some(f) = &reference.failure {
        prop_assert!(
            f.kind == emberlang::driver::FailureKind::Runtime,
            "generated an invalid program: {}\n{}",
            f.message,
            src
        );
    }
    let others = [
        (
            "vm-optimised",
            run(src, Backend::Vm, CompileOptions::default(), false),
        ),
        (
            "vm-gc-stress",
            run(src, Backend::Vm, CompileOptions::default(), true),
        ),
        (
            "treewalk",
            run(src, Backend::TreeWalk, CompileOptions::default(), false),
        ),
    ];
    for (name, o) in &others {
        if let Err(why) = same(&reference, o) {
            return Err(TestCaseError::fail(format!(
                "[{name}] {why}\nprogram:\n{src}"
            )));
        }
        prop_assert_eq!(o.gc.stale_derefs, 0, "[{}] stale deref in:\n{}", name, src);
    }
    Ok(())
}

// ---- expression generators ----------------------------------------------------

fn int_lit() -> BoxedStrategy<String> {
    prop_oneof![
        6 => (0i64..20).prop_map(|n| n.to_string()),
        2 => (-5i64..0).prop_map(|n| format!("({n})")),
        1 => Just("9223372036854775807".to_string()),
        1 => Just("(0 - 9223372036854775807)".to_string()),
        1 => Just("0".to_string()),
    ]
    .boxed()
}

/// An `int` expression over the given variables.
fn int_expr(vars: &'static [&'static str], depth: u32) -> BoxedStrategy<String> {
    let leaf: BoxedStrategy<String> = if vars.is_empty() {
        int_lit()
    } else {
        prop_oneof![
            2 => int_lit(),
            3 => prop::sample::select(vars.to_vec()).prop_map(String::from),
        ]
        .boxed()
    };
    if depth == 0 {
        return leaf;
    }
    let sub = int_expr(vars, depth - 1);
    let boolean = bool_expr(vars, depth - 1);
    prop_oneof![
        3 => leaf,
        5 => (prop::sample::select(vec!["+", "-", "*"]), sub.clone(), sub.clone())
            .prop_map(|(op, a, b)| format!("({a} {op} {b})")),
        // Mostly-safe division, occasionally raw (so zero divisors still occur).
        2 => (prop::sample::select(vec!["/", "%"]), sub.clone(), sub.clone())
            .prop_map(|(op, a, b)| format!("({a} {op} ({b} * {b} + 1))")),
        1 => (prop::sample::select(vec!["/", "%"]), sub.clone(), sub.clone())
            .prop_map(|(op, a, b)| format!("({a} {op} {b})")),
        1 => sub.clone().prop_map(|a| format!("(-{a})")),
        2 => (boolean, sub.clone(), sub.clone())
            .prop_map(|(c, t, e)| format!("(if {c} {{ {t} }} else {{ {e} }})")),
        // String equality, via the allocator.
        1 => (sub.clone(), sub)
            .prop_map(|(a, b)| format!("(if str_int({a}) == str_int({b}) {{ 1 }} else {{ 0 }})")),
    ]
    .boxed()
}

fn bool_expr(vars: &'static [&'static str], depth: u32) -> BoxedStrategy<String> {
    let ints = int_expr(vars, depth.saturating_sub(1));
    let cmp = (
        prop::sample::select(vec!["<", "<=", ">", ">=", "==", "!="]),
        ints.clone(),
        ints,
    )
        .prop_map(|(op, a, b)| format!("({a} {op} {b})"));
    if depth == 0 {
        return prop_oneof![Just("true".to_string()), Just("false".to_string()), cmp].boxed();
    }
    let sub = bool_expr(vars, depth - 1);
    prop_oneof![
        4 => cmp,
        2 => (prop::sample::select(vec!["&&", "||"]), sub.clone(), sub.clone())
            .prop_map(|(op, a, b)| format!("({a} {op} {b})")),
        1 => sub.prop_map(|a| format!("(!{a})")),
    ]
    .boxed()
}

fn float_expr(depth: u32) -> BoxedStrategy<String> {
    let leaf = prop_oneof![
        3 => (0u32..40).prop_map(|n| format!("{}.{}", n / 4, (n % 4) * 25)),
        1 => Just("0.0".to_string()),
        1 => Just("(-.1.5)".to_string()),
        2 => Just("to_float(a)".to_string()),
    ];
    if depth == 0 {
        return leaf.boxed();
    }
    let sub = float_expr(depth - 1);
    prop_oneof![
        2 => leaf,
        5 => (prop::sample::select(vec!["+.", "-.", "*.", "/."]), sub.clone(), sub.clone())
            .prop_map(|(op, a, b)| format!("({a} {op} {b})")),
        1 => sub.prop_map(|a| format!("(-.{a})")),
    ]
    .boxed()
}

// ---- statement generators -----------------------------------------------------------

/// A statement list that mutates the local `c`, possibly with loops.
fn stmts(depth: u32) -> BoxedStrategy<String> {
    const V: &[&str] = &["a", "b", "c"];
    const VI: &[&str] = &["a", "b", "c", "i"];
    let assign = int_expr(V, 2).prop_map(|e| format!("c = {e};"));
    let branch = (bool_expr(V, 1), int_expr(V, 1), int_expr(V, 1))
        .prop_map(|(cond, t, e)| format!("if {cond} {{ c = {t}; }} else {{ c = {e}; }}"));
    let looped = (1i64..6, int_expr(VI, 2))
        .prop_map(|(n, e)| format!("let i = 0; while i < {n} {{ c = c + {e}; i = i + 1; }}"));
    let early = (bool_expr(V, 1), int_expr(V, 1))
        .prop_map(|(cond, e)| format!("if {cond} {{ return {e}; }}"));
    let one = prop_oneof![4 => assign, 2 => branch, 2 => looped, 1 => early];
    if depth == 0 {
        return one.boxed();
    }
    prop::collection::vec(stmts(depth - 1), 1..4)
        .prop_map(|v| v.join("\n    "))
        .boxed()
}

fn arg() -> impl Strategy<Value = i64> {
    prop_oneof![8 => -20i64..20, 1 => Just(i64::MAX), 1 => Just(i64::MIN + 1)]
}

fn show(n: i64) -> String {
    if n < 0 {
        format!("(0 - {})", n.unsigned_abs())
    } else {
        n.to_string()
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, max_shrink_iters: 500, ..ProptestConfig::default() })]

    /// Straight-line and looping integer code: the bread and butter of the
    /// constant folder, copy propagation and the register allocator.
    #[test]
    fn integer_programs_agree_on_every_backend(
        c0 in int_expr(&["a", "b"], 3),
        body in stmts(2),
        last in int_expr(&["a", "b", "c"], 3),
        x in arg(),
        y in arg(),
    ) {
        let src = format!(
            "fn f(a, b) {{\n    let c = {c0};\n    {body}\n    c + {last}\n}}\nprint(f({}, {}));\n",
            show(x), show(y)
        );
        agree(&src)?;
    }

    /// Expressions over *constants only*, so the folder rewrites nearly all of
    /// it. This is the pass most able to be wrong about arithmetic, so it gets
    /// its own focused property, with several prints so an error mid-way is
    /// observable.
    #[test]
    fn constant_expressions_fold_to_the_same_answers(
        e1 in int_expr(&[], 4),
        e2 in int_expr(&[], 4),
        b1 in bool_expr(&[], 3),
    ) {
        let src = format!("print({e1});\nprint({b1});\nprint({e2});\n");
        agree(&src)?;
    }

    #[test]
    fn float_programs_agree(
        e in float_expr(4),
        f in float_expr(3),
        a in -50i64..50,
    ) {
        let src = format!(
            "fn g(a) {{ let x = {e}; let y = {f}; print(x); print(x < y); print(to_int(y)); x +. y }}\nprint(g({}));\n",
            show(a)
        );
        // Ordering a NaN is a runtime error everywhere; `agree` requires the
        // error to be the same everywhere too.
        agree(&src)?;
    }

    /// Closures, arrays and strings under heavy allocation: this is the
    /// property that exercises the collector's root set (GC-stress runs a
    /// collection before every allocation).
    #[test]
    fn allocating_programs_agree_under_gc_stress(
        e1 in int_expr(&["a", "k"], 2),
        e2 in int_expr(&[], 2),
        n in 1usize..8,
        a in -10i64..10,
    ) {
        let src = format!(
            "fn make(k) {{ fn(a) {{ {e1} }} }}\n\
             fn run(a) {{\n\
                 let fs = array_new(0, make(0));\n\
                 let acc = [a];\n\
                 let i = 0;\n\
                 while i < {n} {{\n\
                     push(fs, make(i));\n\
                     push(acc, fs[i](a) + {e2});\n\
                     let s = str_int(i) ++ \"-\" ++ str_int(acc[i]);\n\
                     if s == \"never\" {{ print(s); }}\n\
                     i = i + 1;\n\
                 }}\n\
                 print(acc); print(len(fs)); acc[len(acc) - 1]\n\
             }}\n\
             print(run({a}));\n",
        );
        agree(&src)?;
    }
}

/// A fixed regression corpus of programs that once, or could plausibly,
/// differ between back ends. Kept as plain tests so a failure names itself.
#[test]
fn known_tricky_programs_agree() {
    let programs = [
        // i64::MIN / -1 wraps rather than trapping.
        "print((0 - 9223372036854775807 - 1) / (0 - 1)); print((0 - 9223372036854775807 - 1) % (0 - 1));",
        // Negative zero through a function.
        "fn z(x) { 1.0 /. x } print(z(0.0)); print(z(-.0.0));",
        // Constant branch with a side effect in the dead arm.
        "fn f() { if false { print(\"dead\"); 1 } else { 2 } } print(f());",
        // A loop-carried constant that must not be folded.
        "fn f(n) { let i = 0; while i < n { i = i + 1; } i } print(f(7));",
        // Copy then redefinition of the source.
        "fn f(a) { let b = a; a = a + 1; b * 10 + a } print(f(4));",
        // Same constant on both paths, then arithmetic.
        "fn f(c) { let x = 1; if c { x = 5; } else { x = 5; } x + 1 } print(f(true)); print(f(false));",
        // Dead computation that can trap must still trap.
        "fn f(a) { let unused = 10 / a; 0 } print(f(0));",
        // An array read that is never used must still be bounds-checked.
        "fn f(a) { let unused = a[9]; 0 } print(f([1]));",
        // Short circuit hides a trap.
        "fn f(a) { a != 0 && 10 / a > 1 } print(f(0)); print(f(2));",
        // Ordering a NaN folded vs run.
        "print((0.0 /. 0.0) < 1.0);",
        // Equality on NaN is false, even folded.
        "fn f() { let n = 0.0 /. 0.0; n == n } print(f());",
        // A function that returns from inside a nested loop.
        "fn f() { let i = 0; while i < 10 { let j = 0; while j < 10 { if i * j == 42 { return i * 100 + j; } j = j + 1; } i = i + 1; } 0 } print(f());",
        // Deep non-tail recursion.
        "fn d(n) { if n == 0 { 0 } else { 1 + d(n - 1) } } print(d(2000));",
        // Many arguments.
        "fn f(a, b, c, d, e, f2, g, h) { a + b * c - d / e + f2 * g - h } print(f(1, 2, 3, 4, 5, 6, 7, 8));",
        // A closure that outlives its creator and mutates its state.
        "fn mk() { let n = 0; fn() { n = n + 1; n } } let c = mk(); let d = mk(); print(c()); print(c()); print(d()); print(c());",
    ];
    for src in programs {
        let reference = run(src, Backend::Vm, CompileOptions::unoptimized(), false);
        for (name, o) in [
            (
                "vm-optimised",
                run(src, Backend::Vm, CompileOptions::default(), false),
            ),
            (
                "vm-gc-stress",
                run(src, Backend::Vm, CompileOptions::default(), true),
            ),
            (
                "treewalk",
                run(src, Backend::TreeWalk, CompileOptions::default(), false),
            ),
        ] {
            if let Err(why) = same(&reference, &o) {
                panic!("[{name}] {why}\nprogram:\n{src}");
            }
        }
    }
}
