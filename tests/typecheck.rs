//! Type-checker tests.
//!
//! Two halves:
//!
//! * **Inference**: a program is checked and the *inferred scheme* of a
//!   top-level binding is compared against an expected string. Nothing is
//!   annotated, so these assert that inference found the type on its own --
//!   including the polymorphic ones.
//!
//! * **Rejection**: a corpus of ill-typed programs, each paired with text the
//!   diagnostic must contain. A type checker that rejects bad programs with a
//!   useless message is only half a type checker, so the expected text is a
//!   real phrase from the message rather than just "error".

use emberlang::infer;
use emberlang::parser;

/// Check `src` and return the inferred scheme of top-level binding `name`.
fn scheme_of(src: &str, name: &str) -> String {
    let (program, perrs) = parser::parse(src);
    assert!(perrs.is_empty(), "parse errors in {src:?}: {perrs:?}");
    match infer::check(&program) {
        Ok(info) => info
            .show(name)
            .unwrap_or_else(|| panic!("no top-level binding `{name}` in {src:?}")),
        Err(errs) => panic!(
            "unexpected type errors in {src:?}: {:?}",
            errs.iter().map(|e| e.message.clone()).collect::<Vec<_>>()
        ),
    }
}

/// Assert `src` type-checks cleanly.
fn accepts(src: &str) {
    let (program, perrs) = parser::parse(src);
    assert!(perrs.is_empty(), "parse errors in {src:?}: {perrs:?}");
    if let Err(errs) = infer::check(&program) {
        panic!(
            "expected {src:?} to type-check, got: {:?}",
            errs.iter().map(|e| e.message.clone()).collect::<Vec<_>>()
        );
    }
}

/// Assert `src` is rejected and that some diagnostic mentions `expected`.
fn rejects(src: &str, expected: &str) {
    let (program, perrs) = parser::parse(src);
    assert!(perrs.is_empty(), "parse errors in {src:?}: {perrs:?}");
    match infer::check(&program) {
        Ok(_) => panic!("expected {src:?} to be rejected, but it type-checked"),
        Err(errs) => {
            let all: String = errs
                .iter()
                .map(|e| {
                    let mut s = e.message.clone();
                    if let Some(c) = &e.caret_note {
                        s.push(' ');
                        s.push_str(c);
                    }
                    for n in &e.notes {
                        s.push(' ');
                        s.push_str(n);
                    }
                    for l in &e.labels {
                        s.push(' ');
                        s.push_str(&l.message);
                    }
                    s
                })
                .collect::<Vec<_>>()
                .join(" | ");
            assert!(
                all.contains(expected),
                "for {src:?}\n  expected a diagnostic containing {expected:?}\n  got: {all}"
            );
        }
    }
}

// =========================================================================
// Inference of monomorphic types
// =========================================================================

#[test]
fn literal_types() {
    assert_eq!(scheme_of("let x = 1;", "x"), "int");
    assert_eq!(scheme_of("let x = 1.5;", "x"), "float");
    assert_eq!(scheme_of("let x = true;", "x"), "bool");
    assert_eq!(scheme_of(r#"let x = "s";"#, "x"), "string");
    assert_eq!(scheme_of("let x = ();", "x"), "()");
}

#[test]
fn arithmetic_operators_are_not_overloaded() {
    assert_eq!(scheme_of("let x = 1 + 2 * 3;", "x"), "int");
    assert_eq!(scheme_of("let x = 1.0 +. 2.0;", "x"), "float");
    assert_eq!(scheme_of(r#"let x = "a" ++ "b";"#, "x"), "string");
    assert_eq!(scheme_of("let x = 7 % 2;", "x"), "int");
}

#[test]
fn comparisons_and_logic_yield_bool() {
    assert_eq!(scheme_of("let x = 1 < 2;", "x"), "bool");
    assert_eq!(scheme_of("let x = 1.0 == 2.0;", "x"), "bool");
    assert_eq!(scheme_of(r#"let x = "a" != "b";"#, "x"), "bool");
    assert_eq!(scheme_of("let x = true && false;", "x"), "bool");
    assert_eq!(scheme_of("let x = !true;", "x"), "bool");
}

#[test]
fn array_element_type_is_inferred_from_the_contents() {
    assert_eq!(scheme_of("let x = [1, 2, 3];", "x"), "[int]");
    assert_eq!(scheme_of("let x = [[1], [2]];", "x"), "[[int]]");
    assert_eq!(scheme_of("let x = [true];", "x"), "[bool]");
}

#[test]
fn indexing_yields_the_element_type() {
    assert_eq!(scheme_of("let a = [1]; let x = a[0];", "x"), "int");
    assert_eq!(scheme_of("let a = [[1.5]]; let x = a[0][0];", "x"), "float");
}

#[test]
fn an_empty_array_literal_stays_polymorphic_only_if_it_is_a_value() {
    // `[]` is *not* a syntactic value, so the value restriction gives it a
    // monotype with an unresolved element variable.
    assert_eq!(scheme_of("let x = [];", "x"), "['a]");
}

#[test]
fn blocks_and_ifs_are_expressions() {
    assert_eq!(scheme_of("let x = { 1 };", "x"), "int");
    assert_eq!(scheme_of("let x = { let y = 1; y + 1 };", "x"), "int");
    assert_eq!(scheme_of("let x = if true { 1 } else { 2 };", "x"), "int");
    // An `if` with no `else` has type ().
    assert_eq!(scheme_of("let x = if true { };", "x"), "()");
}

#[test]
fn function_types_are_inferred_from_use() {
    assert_eq!(
        scheme_of("fn add(a, b) { a + b }", "add"),
        "fn(int, int) -> int"
    );
    assert_eq!(
        scheme_of("fn is_even(n) { n % 2 == 0 }", "is_even"),
        "fn(int) -> bool"
    );
    assert_eq!(scheme_of("fn nothing() { }", "nothing"), "fn() -> ()");
    assert_eq!(
        scheme_of("fn fmt(x) { str_int(x) ++ \"!\" }", "fmt"),
        "fn(int) -> string"
    );
}

#[test]
fn recursion_is_inferred_monomorphically() {
    assert_eq!(
        scheme_of(
            "fn fib(n) { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }",
            "fib"
        ),
        "fn(int) -> int"
    );
    // Recursion is monomorphic *within* the body -- `count` is a monotype
    // there -- but the completed binding still generalises over the element
    // type it never constrained.
    assert_eq!(
        scheme_of(
            "fn count(xs, i) { if i >= len(xs) { 0 } else { 1 + count(xs, i + 1) } }",
            "count"
        ),
        "forall 'a. fn(['a], int) -> int"
    );
}

#[test]
fn return_statements_constrain_the_return_type() {
    assert_eq!(
        scheme_of("fn f(n) { if n < 0 { return 0; } n * 2 }", "f"),
        "fn(int) -> int"
    );
    // A body that always returns imposes no constraint through its tail.
    assert_eq!(
        scheme_of("fn f(n) { return n + 1; }", "f"),
        "fn(int) -> int"
    );
    assert_eq!(
        scheme_of("fn f(c) { if c { return 1; } else { return 2; } }", "f"),
        "fn(bool) -> int"
    );
    assert_eq!(scheme_of("fn f() { return; }", "f"), "fn() -> ()");
}

#[test]
fn closures_capture_and_their_types_propagate() {
    assert_eq!(
        scheme_of("let n = 10; let f = fn(x) { x + n };", "f"),
        "fn(int) -> int"
    );
    assert_eq!(
        scheme_of("fn adder(n) { fn(x) { x + n } }", "adder"),
        "fn(int) -> fn(int) -> int"
    );
}

#[test]
fn higher_order_functions() {
    assert_eq!(
        scheme_of("fn twice(f, x) { f(f(x)) }", "twice"),
        "forall 'a. fn(fn('a) -> 'a, 'a) -> 'a"
    );
    assert_eq!(
        scheme_of("fn apply(f, x) { f(x) }", "apply"),
        "forall 'a 'b. fn(fn('a) -> 'b, 'a) -> 'b"
    );
    assert_eq!(
        scheme_of("fn compose(f, g) { fn(x) { f(g(x)) } }", "compose"),
        "forall 'a 'b 'c. fn(fn('a) -> 'b, fn('c) -> 'a) -> fn('c) -> 'b"
    );
}

// =========================================================================
// Polymorphism: the headline capability
// =========================================================================

#[test]
fn identity_generalises() {
    assert_eq!(
        scheme_of("let id = fn(x) { x };", "id"),
        "forall 'a. fn('a) -> 'a"
    );
    assert_eq!(scheme_of("fn id(x) { x }", "id"), "forall 'a. fn('a) -> 'a");
}

#[test]
fn const_and_projections_generalise_independently() {
    assert_eq!(
        scheme_of("fn const_fn(a, b) { a }", "const_fn"),
        "forall 'a 'b. fn('a, 'b) -> 'a"
    );
    assert_eq!(
        scheme_of("fn snd(a, b) { b }", "snd"),
        "forall 'a 'b. fn('a, 'b) -> 'b"
    );
}

#[test]
fn a_polymorphic_binding_can_be_used_at_several_types() {
    // The whole point of let-polymorphism: one definition, two instantiations.
    accepts(
        r#"
        let id = fn(x) { x };
        let a = id(1);
        let b = id(true);
        let c = id("s");
        let d = id([1, 2]);
        "#,
    );
    assert_eq!(
        scheme_of(
            "let id = fn(x) { x }; let a = id(1); let b = id(true);",
            "a"
        ),
        "int"
    );
    assert_eq!(
        scheme_of(
            "let id = fn(x) { x }; let a = id(1); let b = id(true);",
            "b"
        ),
        "bool"
    );
}

#[test]
fn passing_a_polymorphic_value_through_a_function_loses_polymorphism() {
    // `f(id)` is an *application*, not a syntactic value, so the value
    // restriction gives `h` a monotype. This is a real cost of the
    // restriction, not an inference failure: the type is right, it is just no
    // longer generalised, so `h` can only be used at one type.
    assert_eq!(
        scheme_of(
            "let id = fn(x) { x }; let f = fn(g) { g }; let h = f(id);",
            "h"
        ),
        "fn('a) -> 'a"
    );
    rejects(
        "let id = fn(x) { x }; let f = fn(g) { g }; let h = f(id);
         let a = h(1); let b = h(true);",
        "type mismatch",
    );
    // Re-wrapping it in a lambda makes it a value again, and polymorphic.
    assert_eq!(
        scheme_of(
            "let id = fn(x) { x }; let f = fn(g) { g }; let h = fn(z) { f(id)(z) };",
            "h"
        ),
        "forall 'a. fn('a) -> 'a"
    );
}

#[test]
fn polymorphism_survives_nesting_and_higher_order_use() {
    accepts(
        r#"
        fn twice(f, x) { f(f(x)) }
        let a = twice(fn(n) { n + 1 }, 0);
        let b = twice(fn(s) { s ++ "!" }, "hi");
        "#,
    );
}

#[test]
fn array_builtins_are_polymorphic() {
    assert_eq!(scheme_of("let n = len([1, 2]);", "n"), "int");
    assert_eq!(scheme_of("let n = len([true]);", "n"), "int");
    assert_eq!(scheme_of("let a = array_new(3, 0);", "a"), "[int]");
    assert_eq!(scheme_of(r#"let a = array_new(3, "x");"#, "a"), "[string]");
    accepts("let a = [1]; push(a, 2); print(a); print(true); print(\"s\");");
}

#[test]
fn a_parameter_is_monomorphic_inside_the_body() {
    // Ordinary HM: `f` here is a monotype, so it cannot be used at two types.
    // (This is a *feature* -- rank-1 polymorphism -- and the error says so.)
    rejects(
        "fn bad(f) { let a = f(1); let b = f(true); a }",
        "type mismatch",
    );
}

#[test]
fn generalisation_does_not_capture_variables_from_the_enclosing_scope() {
    // `y` is bound to the lambda's parameter `x`, which belongs to the
    // *enclosing* level and must not be generalised. If levels were ignored,
    // `y` would wrongly become polymorphic and `g` would get too general a
    // type.
    assert_eq!(
        scheme_of("fn g(x) { let y = x; y }", "g"),
        "forall 'a. fn('a) -> 'a"
    );
    // ...and using it at a concrete type then fixes it for that call only.
    accepts("fn g(x) { let y = x; y } let a = g(1); let b = g(true);");
    // The real escape test: the inner `let` must not be generalisable to a
    // type independent of the parameter.
    rejects(
        "fn bad(x) { let y = x; let a = y + 1; let b = y ++ \"s\"; a }",
        "type mismatch",
    );
}

// =========================================================================
// The value restriction
// =========================================================================

#[test]
fn only_syntactic_values_are_generalised() {
    // A lambda is a value -> generalised.
    assert!(scheme_of("let f = fn(x) { x };", "f").starts_with("forall"));
    // A variable is a value -> generalised.
    assert!(scheme_of("let f = fn(x) { x }; let g = f;", "g").starts_with("forall"));
    // An application is not a value -> monotype, even if its type has free
    // variables. This is what keeps mutable arrays sound.
    assert!(!scheme_of("fn id(x) { x } let g = id(id);", "g").starts_with("forall"));
    // An array literal is not a value.
    assert!(!scheme_of("let xs = [];", "xs").starts_with("forall"));
}

#[test]
fn the_value_restriction_blocks_the_unsound_mutable_array_program() {
    // Without the value restriction, `xs` would get `forall 'a. ['a]` and this
    // would type-check -- then the VM would read a bool as an int.
    rejects(
        r#"
        let xs = array_new(1, 0);
        push(xs, true);
        "#,
        "type mismatch",
    );
    rejects(
        r#"
        let xs = [];
        push(xs, 1);
        push(xs, "two");
        "#,
        "type mismatch",
    );
}

// =========================================================================
// Annotations
// =========================================================================

#[test]
fn annotations_are_accepted_when_they_agree() {
    accepts("let x: int = 1;");
    accepts("let x: float = 1.0;");
    accepts("let x: [bool] = [true];");
    accepts("let f: fn(int) -> int = fn(x) { x + 1 };");
    accepts("fn f(x: int) -> int { x + 1 }");
    accepts("fn f(x: int, y: bool) -> () { }");
    accepts("let u: () = ();");
}

#[test]
fn annotations_can_introduce_type_variables() {
    accepts("let id: fn(a) -> a = fn(x) { x };");
    accepts("fn id(x: a) -> a { x }");
    accepts("fn fst(x: a, y: b) -> a { x }");
    assert_eq!(
        scheme_of("let id: fn(a) -> a = fn(x) { x };", "id"),
        "forall 'a. fn('a) -> 'a"
    );
}

#[test]
fn an_annotation_more_general_than_the_implementation_is_rejected() {
    // The classic skolem-escape check. `a` is claimed to be universal but the
    // body needs it to be `int`.
    rejects(
        "let f: fn(a) -> a = fn(x) { x + 1 };",
        "was forced to `int`",
    );
    rejects("fn f(x: a) -> a { x + 1 }", "annotation is more general");
    // Two variables claimed independent, but forced equal by the body.
    rejects(
        "fn bad(x: a, y: b) -> a { if true { x } else { y } }",
        "must be the same type",
    );
}

#[test]
fn annotation_mismatches_are_rejected() {
    rejects("let x: int = true;", "type mismatch");
    rejects("let x: [int] = [true];", "type mismatch");
    rejects("let f: fn(int) -> bool = fn(x) { x + 1 };", "type mismatch");
    rejects("fn f(x: int) -> bool { x }", "type mismatch");
}

#[test]
fn unknown_type_names_are_reported_with_the_valid_forms() {
    rejects("let x: Int = 1;", "unknown type `Int`");
    rejects("let x: Int = 1;", "a lowercase name is a type variable");
}

// =========================================================================
// Rejection corpus: programs that must NOT type-check
// =========================================================================

#[test]
fn mixing_int_and_float_arithmetic_is_rejected_and_suggests_the_float_operator() {
    rejects("let x = 1 + 1.0;", "type mismatch");
    rejects("let x = 1 + 1.0;", "for floats, use `+.`");
    rejects("let x = 1.0 + 1.0;", "`+` operates on `int`");
    rejects("let x = 1 *. 2;", "type mismatch");
}

#[test]
fn using_plus_on_strings_suggests_concat() {
    rejects(r#"let x = "a" + "b";"#, "to join strings, use `++`");
}

#[test]
fn comparing_different_types_is_rejected() {
    rejects("let x = 1 == true;", "type mismatch");
    rejects("let x = 1 < 1.0;", "compares two values of the *same* type");
    rejects(r#"let x = "a" == 1;"#, "type mismatch");
}

#[test]
fn non_bool_conditions_are_rejected() {
    rejects("let x = if 1 { } ;", "`if` condition");
    rejects("while 1 { }", "`while` condition");
    rejects("let x = 1 && true;", "type mismatch");
    rejects("let x = !1;", "type mismatch");
}

#[test]
fn if_branches_must_agree() {
    rejects("let x = if true { 1 } else { true };", "`if` branches");
    rejects(
        "let x = if true { 1 } else { true };",
        "both branches of an `if` expression must have the same type",
    );
    // An `if` with no `else` must not produce a value.
    rejects("let x = if true { 1 };", "add an `else`");
}

#[test]
fn while_body_must_not_produce_a_value() {
    rejects("while true { 1 }", "`while` body");
}

#[test]
fn unknown_variables_are_reported_with_a_suggestion() {
    rejects("let x = nope;", "cannot find `nope` in this scope");
    rejects("let count = 1; let y = coutn;", "did you mean `count`?");
    rejects("let x = printt(1);", "did you mean `print`?");
}

#[test]
fn scoping_is_respected() {
    // `y` is local to the block.
    rejects("let a = { let y = 1; y }; let b = y;", "cannot find `y`");
    // A plain `let` is not recursive, so `f` is not in scope in its own body.
    rejects("let f = fn(n) { f(n) };", "cannot find `f`");
    // A parameter is out of scope after the lambda.
    rejects("let f = fn(p) { p }; let q = p;", "cannot find `p`");
}

#[test]
fn calling_a_non_function_is_rejected() {
    rejects(
        "let x = 1; let y = x(2);",
        "cannot call a value of type `int`",
    );
    rejects("let y = true(2);", "not a function");
}

#[test]
fn wrong_argument_count_is_rejected() {
    rejects(
        "fn f(a, b) { a + b } let x = f(1);",
        "takes 2 argument(s) but 1 was supplied",
    );
    rejects(
        "fn f(a) { a } let x = f(1, 2);",
        "takes 1 argument(s) but 2 were supplied",
    );
    rejects("let x = len();", "takes 1 argument(s) but 0 were supplied");
}

#[test]
fn wrong_argument_type_is_reported_against_the_argument() {
    rejects(
        "fn f(a) { a + 1 } let x = f(true);",
        "type mismatch in argument 1",
    );
    rejects(
        "fn f(a, b) { a + b } let x = f(1, true);",
        "type mismatch in argument 2",
    );
    rejects("fn f(a) { a + 1 } let x = f(true);", "in a call to `f`");
    rejects("let x = str_int(1.0);", "type mismatch in argument 1");
    rejects("let x = to_float(1.0);", "type mismatch in argument 1");
}

#[test]
fn indexing_a_non_array_is_rejected() {
    rejects(
        "let x = 1; let y = x[0];",
        "cannot index a value of type `int`",
    );
    rejects("let a = [1]; let y = a[true];", "array index");
    rejects(r#"let s = "abc"; let y = s[0];"#, "cannot index");
}

#[test]
fn heterogeneous_arrays_are_rejected_pointing_at_the_first_element() {
    rejects("let x = [1, true];", "array element");
    rejects(
        "let x = [1, 2, \"three\"];",
        "the element type was fixed here",
    );
}

#[test]
fn indexed_assignment_is_checked() {
    rejects("let a = [1]; a[0] = true;", "assigned element");
    rejects("let a = [1]; a[true] = 1;", "array index");
    rejects("let n = 1; n[0] = 1;", "indexed assignment");
}

#[test]
fn assignment_is_checked_against_the_binding() {
    rejects("let x = 1; x = true;", "type mismatch in assignment");
    rejects("let x = 1; y = 1;", "cannot find `y`");
    rejects(
        "print = 1;",
        "cannot assign to the built-in function `print`",
    );
}

#[test]
fn assigning_to_a_polymorphic_binding_is_rejected() {
    // Allowing this would let one write the binding at one instantiation and
    // read it at another.
    rejects(
        "let id = fn(x) { x }; id = fn(y) { y + 1 };",
        "it is polymorphic",
    );
    rejects(
        "let id = fn(x) { x }; id = fn(y) { y + 1 };",
        "add a type annotation",
    );
    // With an annotation making it monomorphic, reassignment is fine.
    accepts("let id: fn(int) -> int = fn(x) { x }; id = fn(y) { y + 1 };");
}

#[test]
fn return_outside_a_function_is_rejected() {
    rejects("return 1;", "`return` outside of a function");
}

#[test]
fn inconsistent_returns_are_rejected() {
    rejects(
        "fn f(c) { if c { return 1; } else { return true; } }",
        "`return` value",
    );
    rejects("fn f() -> int { return true; }", "`return` value");
    rejects("fn f(c) { if c { return 1; } \"s\" }", "function body");
}

#[test]
fn the_occurs_check_rejects_self_application() {
    rejects("let f = fn(x) { x(x) };", "infinite type");
    rejects("let f = fn(x) { x(x) };", "a type cannot contain itself");
}

#[test]
fn the_occurs_check_rejects_an_array_containing_itself() {
    rejects("fn f(x) { push(x, x) }", "infinite type");
}

// =========================================================================
// Error recovery and diagnostic quality
// =========================================================================

#[test]
fn one_mistake_produces_one_error_not_a_cascade() {
    let (program, _) = parser::parse(
        r#"
        let a = 1 + true;
        let b = a + 1;
        let c = b + 1;
        let d = c + 1;
        "#,
    );
    let errs = infer::check(&program).unwrap_err();
    assert_eq!(
        errs.len(),
        1,
        "cascade: {:?}",
        errs.iter().map(|e| e.message.clone()).collect::<Vec<_>>()
    );
}

#[test]
fn independent_mistakes_are_all_reported() {
    let (program, _) = parser::parse(
        r#"
        let a = 1 + true;
        let b = nope;
        let c = if 1 { };
        "#,
    );
    let errs = infer::check(&program).unwrap_err();
    assert!(errs.len() >= 3, "{:?}", errs.len());
}

#[test]
fn the_error_count_is_capped() {
    let src = "let a = 1 + true;\n".repeat(200);
    let (program, _) = parser::parse(&src);
    let errs = infer::check(&program).unwrap_err();
    assert!(errs.len() <= 32, "{}", errs.len());
}

#[test]
fn type_errors_render_with_a_caret_on_the_right_line() {
    let src = "let a = 1;\nlet b = 1 + true;\n";
    let (program, _) = parser::parse(src);
    let errs = infer::check(&program).unwrap_err();
    let sm = emberlang::span::SourceMap::new("prog.ember", src);
    let text = errs[0].render(&sm);
    assert!(text.contains("error[type]"), "{text}");
    assert!(text.contains("--> prog.ember:2:13"), "{text}");
    assert!(text.contains("2 | let b = 1 + true;"), "{text}");
    assert!(text.contains("^^^^"), "{text}");
}

#[test]
fn every_type_error_has_an_in_bounds_span_and_renders() {
    let bad = [
        "let x = 1 + true;",
        "let x = nope;",
        "let f = fn(x) { x(x) };",
        "let x: int = true;",
        "fn f(a) { a } let x = f(1, 2);",
        "let x = [1, true];",
        "let a = [1]; a[0] = true;",
        "return 1;",
        "while 1 { }",
        "let x = if true { 1 } else { \"s\" };",
        "let f: fn(a) -> a = fn(x) { x + 1 };",
    ];
    for src in bad {
        let (program, _) = parser::parse(src);
        let errs = infer::check(&program).unwrap_err();
        let sm = emberlang::span::SourceMap::new("t.ember", src);
        for e in &errs {
            assert!(e.span.lo <= e.span.hi, "{src}: {:?}", e.span);
            assert!(
                e.span.hi as usize <= src.len(),
                "{src}: span {:?} past end",
                e.span
            );
            let text = e.render(&sm);
            assert!(text.starts_with("error[type]"), "{src}: {text}");
        }
    }
}

// =========================================================================
// Larger programs
// =========================================================================

#[test]
fn a_realistic_program_type_checks() {
    accepts(
        r#"
        fn fib(n) {
            if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
        }

        fn map(f, xs) {
            let out = array_new(0, f(xs[0]));
            let i = 0;
            while i < len(xs) {
                push(out, f(xs[i]));
                i = i + 1;
            }
            out
        }

        fn sum(xs) {
            let total = 0;
            let i = 0;
            while i < len(xs) {
                total = total + xs[i];
                i = i + 1;
            }
            total
        }

        fn make_counter(start) {
            let n = start;
            fn(step) { n = n + step; n }
        }

        let xs = [1, 2, 3, 4, 5];
        let doubled = map(fn(x) { x * 2 }, xs);
        print(sum(doubled));

        let c = make_counter(0);
        print(c(1));
        print(c(10));

        print(fib(10));
        print(str_int(fib(10)) ++ " done");
        print(to_float(3) /. 2.0);
        "#,
    );
}

#[test]
fn map_over_two_element_types_in_one_program() {
    // `map` must generalise over the element and result types.
    accepts(
        r#"
        fn map(f, xs) {
            let out = array_new(0, f(xs[0]));
            let i = 0;
            while i < len(xs) {
                push(out, f(xs[i]));
                i = i + 1;
            }
            out
        }
        let a = map(fn(n) { n * 2 }, [1, 2, 3]);
        let b = map(str_int, [1, 2, 3]);
        let c = map(fn(s) { s ++ "!" }, ["x", "y"]);
        "#,
    );
    assert_eq!(
        scheme_of(
            r#"
            fn map(f, xs) {
                let out = array_new(0, f(xs[0]));
                let i = 0;
                while i < len(xs) { push(out, f(xs[i])); i = i + 1; }
                out
            }
            "#,
            "map"
        ),
        "forall 'a 'b. fn(fn('a) -> 'b, ['a]) -> ['b]"
    );
}

#[test]
fn mutual_recursion_via_forward_parameters() {
    // emberlang has no mutual `fn` declarations; passing the other function in
    // is the idiom, and it must type-check.
    accepts(
        r#"
        fn is_odd_with(is_even, n) {
            if n == 0 { false } else { is_even(n - 1) }
        }
        fn is_even(n) {
            if n == 0 { true } else { is_odd_with(is_even, n - 1) }
        }
        print(is_even(10));
        "#,
    );
}

#[test]
fn fn_declarations_are_immutable() {
    // A `fn` can refer to itself without a stale copy only because the binding
    // can never change.
    rejects(
        "fn f(x) { x } f = fn(y) { y };",
        "cannot assign to the function `f`",
    );
    rejects(
        "fn f(x) { x } f = fn(y) { y };",
        "bind a closure with `let`",
    );
    // A `let`-bound closure is still reassignable when monomorphic.
    accepts("let g: fn(int) -> int = fn(x) { x }; g = fn(y) { y + 1 };");
}
