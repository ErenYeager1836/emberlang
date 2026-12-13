//! End-to-end tests: real programs, asserted output.
//!
//! Every program is run through *six* configurations and all must agree with
//! the hand-computed expected output:
//!
//! | config            | what it exercises                                   |
//! |-------------------|-----------------------------------------------------|
//! | `vm`              | the default pipeline: all passes + branch fusion    |
//! | `vm-unoptimised`  | no IR passes, no fusion                             |
//! | `vm-passes-only`  | IR passes, no fusion                                |
//! | `vm-fusion-only`  | fusion, no IR passes                                |
//! | `vm-gc-stress`    | a collection before *every* allocation              |
//! | `treewalk`        | the independent AST interpreter                     |
//!
//! Agreement between the optimised and unoptimised VM is the optimiser's
//! correctness test; agreement with the tree-walker, which shares nothing with
//! the compiler beyond the parser and checker, is the VM's. GC-stress catches
//! a missing root, and each run also asserts the heap saw zero stale-handle
//! dereferences.

use emberlang::codegen::CodegenConfig;
use emberlang::driver::{run_program, Backend, CompileOptions, FailureKind, Outcome};
use emberlang::opt::OptConfig;
use emberlang::vm::VmConfig;

struct Config {
    name: &'static str,
    backend: Backend,
    opts: CompileOptions,
    stress: bool,
}

fn configs() -> Vec<Config> {
    let full = CompileOptions::default();
    vec![
        Config {
            name: "vm",
            backend: Backend::Vm,
            opts: full,
            stress: false,
        },
        Config {
            name: "vm-unoptimised",
            backend: Backend::Vm,
            opts: CompileOptions::unoptimized(),
            stress: false,
        },
        Config {
            name: "vm-passes-only",
            backend: Backend::Vm,
            opts: CompileOptions {
                opt: OptConfig::all(),
                codegen: CodegenConfig {
                    fuse_compare_branch: false,
                },
            },
            stress: false,
        },
        Config {
            name: "vm-fusion-only",
            backend: Backend::Vm,
            opts: CompileOptions {
                opt: OptConfig::none(),
                codegen: CodegenConfig {
                    fuse_compare_branch: true,
                },
            },
            stress: false,
        },
        Config {
            name: "vm-gc-stress",
            backend: Backend::Vm,
            opts: full,
            stress: true,
        },
        Config {
            name: "treewalk",
            backend: Backend::TreeWalk,
            opts: full,
            stress: false,
        },
    ]
}

fn run(c: &Config, src: &str) -> Outcome {
    let cfg = VmConfig {
        gc_stress: c.stress,
        ..VmConfig::default()
    };
    run_program(src, c.backend, c.opts, cfg)
}

/// Run `src` in every configuration and require `expected` output and success.
fn ok(src: &str, expected: &str) {
    for c in configs() {
        let o = run(&c, src);
        assert!(
            o.failure.is_none(),
            "[{}] unexpected failure {:?}\n{src}",
            c.name,
            o.failure
        );
        assert_eq!(o.output, expected, "[{}] wrong output for:\n{src}", c.name);
        assert_eq!(
            o.gc.stale_derefs, 0,
            "[{}] dereferenced a collected object\n{src}",
            c.name
        );
    }
}

/// Run `src` and require a *runtime* failure containing `msg`, after printing
/// exactly `before`.
fn fails(src: &str, before: &str, msg: &str) {
    for c in configs() {
        let o = run(&c, src);
        let f = o
            .failure
            .unwrap_or_else(|| panic!("[{}] expected a failure for:\n{src}", c.name));
        assert_eq!(f.kind, FailureKind::Runtime, "[{}] {}", c.name, f.message);
        assert!(
            f.message.contains(msg),
            "[{}] message {:?} lacks {msg:?}",
            c.name,
            f.message
        );
        assert_eq!(
            o.output, before,
            "[{}] output before the error differs",
            c.name
        );
    }
}

// ---- arithmetic and primitives ---------------------------------------------

#[test]
fn integer_arithmetic_and_precedence() {
    ok(
        "print(1 + 2 * 3); print((1 + 2) * 3); print(10 - 4 - 3);",
        "7\n9\n3\n",
    );
}

#[test]
fn integer_division_truncates_toward_zero() {
    ok(
        "print(10 / 3); print(-7 / 2); print(-7 % 2); print(7 % -2); print(7 % 2);",
        "3\n-3\n-1\n1\n1\n",
    );
}

#[test]
fn integer_arithmetic_wraps() {
    ok(
        "print(9223372036854775807 + 1); print(-9223372036854775807 - 2);",
        "-9223372036854775808\n9223372036854775807\n",
    );
}

#[test]
fn float_arithmetic_and_conversion() {
    ok(
        "print(1.5 +. 2.25); print(10.0 /. 4.0); print(to_float(3)); print(to_int(2.9)); print(-.1.5);",
        "3.75\n2.5\n3.0\n2\n-1.5\n",
    );
}

#[test]
fn float_division_by_zero_is_ieee() {
    ok(
        "print(1.0 /. 0.0); print(-.1.0 /. 0.0); print(0.0 /. 0.0);",
        "inf\n-inf\nnan\n",
    );
}

#[test]
fn string_operations() {
    ok(
        r#"print("a" ++ "b"); print(str_int(42) ++ "!"); print(str_float(1.5)); print("tab\there");"#,
        "ab\n42!\n1.5\ntab\there\n",
    );
}

#[test]
fn comparison_is_polymorphic_and_structural() {
    ok(
        r#"print(1 < 2); print(2 <= 1); print("a" < "b"); print(1.0 == 1.0);
           print([1, 2] == [1, 2]); print([1, 2] < [1, 3]); print(true != false); print(() == ());"#,
        "true\nfalse\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\n",
    );
}

#[test]
fn logical_operators_short_circuit() {
    ok(
        r#"fn boom() { print("boom"); true }
           print(false && boom()); print(true || boom()); print(true && boom()); print(false || boom());"#,
        "false\ntrue\nboom\ntrue\nboom\ntrue\n",
    );
}

// ---- control flow ------------------------------------------------------------

#[test]
fn recursion() {
    ok(
        "fn fib(n) { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } } print(fib(20)); print(fib(0));",
        "6765\n0\n",
    );
}

#[test]
fn while_loops_and_assignment() {
    ok(
        "fn sum_to(n) { let i = 1; let t = 0; while i <= n { t = t + i; i = i + 1; } t } print(sum_to(100));",
        "5050\n",
    );
}

#[test]
fn collatz_mutates_a_parameter() {
    ok(
        "fn steps(n) { let c = 0; while n != 1 { if n % 2 == 0 { n = n / 2; } else { n = 3 * n + 1; } c = c + 1; } c }
         print(steps(27));",
        "111\n",
    );
}

#[test]
fn early_return_from_inside_loops_and_branches() {
    ok(
        "fn is_prime(n) { if n < 2 { return false; } let i = 2; while i * i <= n { if n % i == 0 { return false; } i = i + 1; } true }
         fn count(limit) { let c = 0; let n = 2; while n < limit { if is_prime(n) { c = c + 1; } n = n + 1; } c }
         print(count(100)); print(is_prime(97)); print(is_prime(91));",
        "25\ntrue\nfalse\n",
    );
}

#[test]
fn return_in_every_branch() {
    ok(
        "fn sign(n) { if n < 0 { return -1; } if n == 0 { return 0; } 1 }
         print(sign(-5)); print(sign(0)); print(sign(9));",
        "-1\n0\n1\n",
    );
}

#[test]
fn else_if_chains() {
    ok(
        r#"fn grade(n) { if n >= 90 { "A" } else if n >= 80 { "B" } else if n >= 70 { "C" } else { "F" } }
           print(grade(95)); print(grade(85)); print(grade(75)); print(grade(10));"#,
        "A\nB\nC\nF\n",
    );
}

#[test]
fn blocks_are_expressions_and_scope_their_lets() {
    ok(
        "let a = 1; let b = { let a = 10; a + 1 }; print(a); print(b);
         let c = 5; { let c = 6; print(c); } print(c);",
        "1\n11\n6\n5\n",
    );
}

#[test]
fn shadowing_in_a_function_sees_the_outer_binding_on_the_right() {
    // `let x = x + 1` must read the *old* x. A lowering that defined the new
    // slot first would read an uninitialised register.
    ok(
        "fn f(x) { let x = x + 1; let x = x * 2; x } print(f(3));",
        "8\n",
    );
}

// ---- closures ----------------------------------------------------------------

#[test]
fn closures_keep_private_mutable_state() {
    ok(
        "fn counter(start) { let n = start; fn(step) { n = n + step; n } }
         let c = counter(10); print(c(1)); print(c(5));
         let d = counter(0); print(d(1)); print(c(1));",
        "11\n16\n1\n17\n",
    );
}

#[test]
fn capture_is_by_value() {
    ok(
        "fn f() { let x = 1; let g = fn() { x }; x = 2; g() } print(f());",
        "1\n",
    );
}

#[test]
fn closures_from_one_scope_do_not_share_captured_variables() {
    ok(
        "fn f() { let n = 0; let inc = fn() { n = n + 1; n }; let get = fn() { n }; inc(); inc(); get() }
         print(f());",
        "0\n",
    );
}

#[test]
fn captured_arrays_are_shared_handles() {
    // The *variable* is copied; the array it refers to is not.
    ok(
        "fn f() { let a = [1]; let g = fn() { push(a, 2); len(a) }; g(); g(); len(a) } print(f());",
        "3\n",
    );
}

#[test]
fn capture_threads_through_nested_lambdas() {
    ok(
        "fn a(n) { fn(x) { fn(y) { n + x + y } } } print(a(1)(20)(300));",
        "321\n",
    );
}

#[test]
fn closures_made_in_a_loop_each_keep_their_own_value() {
    ok(
        "fn make_all(n) {
             let out = array_new(0, fn() { 0 });
             let i = 0;
             while i < n { let k = i * 10; push(out, fn() { k }); i = i + 1; }
             out
         }
         let fs = make_all(3); print(fs[0]()); print(fs[1]()); print(fs[2]());",
        "0\n10\n20\n",
    );
}

#[test]
fn a_local_recursive_function_refers_to_itself() {
    ok(
        "fn outer(n) { fn go(i) { if i == 0 { 0 } else { i + go(i - 1) } } go(n) } print(outer(5));",
        "15\n",
    );
}

#[test]
fn a_lambda_inside_a_local_recursive_function_can_call_it() {
    ok(
        "fn outer(n) {
             fn go(i) { let step = fn(j) { go(j) }; if i == 0 { 0 } else { 1 + step(i - 1) } }
             go(n)
         }
         print(outer(4));",
        "4\n",
    );
}

#[test]
fn higher_order_functions() {
    ok(
        r#"fn twice(f, x) { f(f(x)) }
           print(twice(fn(n) { n * 2 }, 3)); print(twice(fn(s) { s ++ "!" }, "hi"));
           fn compose(f, g) { fn(x) { f(g(x)) } }
           let inc = fn(x) { x + 1 }; let dbl = fn(x) { x * 2 };
           print(compose(inc, dbl)(5)); print(compose(dbl, inc)(5));"#,
        "12\nhi!!\n11\n12\n",
    );
}

#[test]
fn polymorphic_functions_run_at_several_types() {
    ok(
        r#"let id = fn(x) { x }; print(id(1)); print(id("s")); print(id(true)); print(id([1, 2]));"#,
        "1\ns\ntrue\n[1, 2]\n",
    );
}

#[test]
fn builtins_are_first_class() {
    ok(
        r#"fn apply(f, x) { f(x) } print(apply(str_int, 5) ++ "x"); print(apply(len, [1, 2, 3]));"#,
        "5x\n3\n",
    );
}

#[test]
fn a_user_binding_can_shadow_a_builtin() {
    ok(
        "fn show(x) { let len = fn(a) { 99 }; len(x) } print(show([1])); print(len([1, 2]));",
        "99\n2\n",
    );
}

// ---- arrays ---------------------------------------------------------------------

#[test]
fn arrays_index_assign_push_len() {
    ok(
        "let a = [3, 1, 2]; a[0] = 9; push(a, 4); print(a); print(len(a)); print(a[3]);",
        "[9, 1, 2, 4]\n4\n4\n",
    );
}

#[test]
fn nested_arrays() {
    ok(
        "let m = [[1, 2], [3, 4]]; m[1][0] = 30; print(m); print(m[1][0] + m[0][1]);",
        "[[1, 2], [30, 4]]\n32\n",
    );
}

#[test]
fn bubble_sort() {
    ok(
        "fn sort(a) {
             let n = len(a); let i = 0;
             while i < n {
                 let j = 0;
                 while j < n - 1 - i {
                     if a[j] > a[j + 1] { let t = a[j]; a[j] = a[j + 1]; a[j + 1] = t; }
                     j = j + 1;
                 }
                 i = i + 1;
             }
             a
         }
         print(sort([5, 2, 9, 1, 7, 3]));",
        "[1, 2, 3, 5, 7, 9]\n",
    );
}

#[test]
fn map_over_arrays_at_two_types() {
    ok(
        "fn map(f, xs) {
             let out = array_new(0, f(xs[0])); let i = 0;
             while i < len(xs) { push(out, f(xs[i])); i = i + 1; }
             out
         }
         print(map(fn(x) { x * x }, [1, 2, 3, 4]));
         print(map(str_int, [7, 8]));",
        "[1, 4, 9, 16]\n[7, 8]\n",
    );
}

#[test]
fn string_building_in_a_loop() {
    ok(
        r#"fn repeat(s, n) { let out = ""; let i = 0; while i < n { out = out ++ s; i = i + 1; } out }
           print(repeat("ab", 3));"#,
        "ababab\n",
    );
}

// ---- runtime errors ----------------------------------------------------------------

#[test]
fn division_by_zero_is_a_runtime_error() {
    fails(
        "print(1); let z = 0; print(10 / z); print(2);",
        "1\n",
        "division by zero",
    );
    fails("let z = 0; print(10 % z);", "", "division by zero");
}

#[test]
fn array_bounds_are_checked() {
    fails(
        "let a = [1, 2, 3]; print(a[3]);",
        "",
        "array index out of bounds: index 3, length 3",
    );
    fails("let a = [1]; print(a[0 - 1]);", "", "index -1, length 1");
    fails("let a = [1]; a[5] = 0;", "", "index 5, length 1");
}

#[test]
fn array_new_rejects_a_negative_length() {
    fails("let a = array_new(0 - 1, 0);", "", "negative length -1");
}

#[test]
fn ordering_a_nan_is_an_error_but_equality_is_not() {
    fails(
        "let n = 0.0 /. 0.0; print(n == n); print(n < 1.0);",
        "false\n",
        "cannot order NaN",
    );
}

#[test]
fn distinct_closures_cannot_be_compared() {
    fails(
        "let f = fn(x) { x }; let g = fn(x) { x }; print(f == g);",
        "",
        "cannot compare functions",
    );
}

#[test]
fn output_printed_before_an_error_is_preserved() {
    fails(
        "print(1); print(2); print(1 % 0); print(3);",
        "1\n2\n",
        "division by zero",
    );
}

#[test]
fn unbounded_recursion_is_a_clean_stack_overflow_not_a_crash() {
    // Backends differ on the exact depth, so only the kind of error is pinned.
    let src = "fn f(n) { f(n + 1) + 1 } print(f(0));";
    for c in configs() {
        let o = run(&c, src);
        let f = o
            .failure
            .unwrap_or_else(|| panic!("[{}] should overflow", c.name));
        assert!(
            f.message.contains("stack overflow"),
            "[{}] {}",
            c.name,
            f.message
        );
    }
}

#[test]
fn compile_errors_are_reported_identically_by_every_configuration() {
    for src in [
        "let x = ;",
        "let x: int = true;",
        "let x = nope;",
        "let a = 1; let a = 2;",
    ] {
        let mut first: Option<String> = None;
        for c in configs() {
            let o = run(&c, src);
            let f = o
                .failure
                .unwrap_or_else(|| panic!("[{}] {src} should fail", c.name));
            assert_eq!(f.kind, FailureKind::Compile, "[{}]", c.name);
            assert!(o.output.is_empty());
            match &first {
                None => first = Some(f.message),
                Some(m) => assert_eq!(&f.message, m, "[{}] differs for {src}", c.name),
            }
        }
    }
}

// ---- garbage collection under the VM -----------------------------------------------

#[test]
fn allocation_heavy_loops_run_correctly_and_reclaim_memory() {
    let src = "fn churn(n) {
                   let i = 0; let keep = [0];
                   while i < n {
                       let junk = [i, i + 1, i + 2];
                       if i % 1000 == 0 { push(keep, junk[0]); }
                       i = i + 1;
                   }
                   len(keep)
               }
               print(churn(20000));";
    ok(src, "21\n");
    // 20 000 three-element arrays were allocated; almost none may still be live.
    let o = run(&configs()[0], src);
    assert!(o.gc.allocated >= 20_000, "{:?}", o.gc);
    assert!(o.gc.collections > 0, "no collection ran: {:?}", o.gc);
    assert!(
        o.gc.peak_live < 2_000,
        "heap was not kept small: {:?}",
        o.gc
    );
}

#[test]
fn cyclic_garbage_is_collected() {
    // An array holding a closure that captured the array: a genuine
    // reference cycle, which reference counting would leak forever. (The type
    // system forbids a directly self-containing array, but not this.)
    let src = "fn leak(n) {
                   let i = 0;
                   while i < n {
                       let dummy = fn() { 0 };
                       let a = [dummy];
                       let f = fn() { len(a) };
                       a[0] = f;
                       i = i + 1;
                   }
                   i
               }
               print(leak(30000));";
    ok(src, "30000\n");
    let o = run(&configs()[0], src);
    assert!(o.gc.allocated >= 90_000, "{:?}", o.gc);
    assert!(
        o.gc.peak_live < 3_000,
        "cycles were not reclaimed: peak {} of {} allocated",
        o.gc.peak_live,
        o.gc.allocated
    );
}

#[test]
fn long_lived_data_survives_many_collections() {
    ok(
        "fn build(n) { let out = []; let i = 0; while i < n { push(out, [i, i * 2]); i = i + 1; } out }
         fn churn(n) { let i = 0; while i < n { let t = [i]; i = i + 1; } 0 }
         let data = build(500);
         churn(20000);
         print(data[0]); print(data[499]); print(len(data));",
        "[0, 0]\n[499, 998]\n500\n",
    );
}

#[test]
fn strings_built_in_a_loop_are_collected() {
    let src = r#"fn f(n) { let i = 0; let last = ""; while i < n { last = "x" ++ str_int(i); i = i + 1; } last }
                 print(f(20000));"#;
    ok(src, "x19999\n");
    let o = run(&configs()[0], src);
    assert!(o.gc.peak_live < 1_000, "{:?}", o.gc);
}
