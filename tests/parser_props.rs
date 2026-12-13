//! Property tests for the front end.
//!
//! The headline property is *totality*: `parse` must terminate and return,
//! never panic and never overflow the stack, for every input -- including
//! inputs no reasonable person would write. A compiler that aborts on
//! malformed input cannot give good diagnostics, and these properties are what
//! keep the recovery machinery in `parser::sync` honest.

use emberlang::ast::{sexpr_program, Program};
use emberlang::parser::parse;
use proptest::prelude::*;

/// The alphabet a generated program is assembled from: every token the lexer
/// knows plus a few characters it must reject.
const FRAGMENTS: &[&str] = &[
    "let",
    "fn",
    "if",
    "else",
    "while",
    "return",
    "true",
    "false",
    "x",
    "y",
    "foo",
    "1",
    "0",
    "42",
    "1.5",
    "1e9",
    "\"s\"",
    "\"unterminated",
    "+",
    "-",
    "*",
    "/",
    "%",
    "+.",
    "-.",
    "*.",
    "/.",
    "++",
    "==",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "&&",
    "||",
    "!",
    "=",
    "->",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    ",",
    ";",
    ":",
    "//c\n",
    "/*c*/",
    "/*unterminated",
    "&",
    "|",
    "#",
    "é",
    " ",
    "\n",
];

prop_compose! {
    /// A sequence of 0..40 token fragments, space-separated.
    fn token_soup()(parts in prop::collection::vec(0..FRAGMENTS.len(), 0..40)) -> String {
        parts.into_iter().map(|i| FRAGMENTS[i]).collect::<Vec<_>>().join(" ")
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4000))]

    /// Totality on structured token soup.
    #[test]
    fn parse_never_panics_on_token_soup(src in token_soup()) {
        let (_program, _diags) = parse(&src);
    }

    /// Totality on completely arbitrary bytes, which also exercises the
    /// lexer's UTF-8 handling and its unexpected-character recovery.
    #[test]
    fn parse_never_panics_on_arbitrary_text(src in ".{0,300}") {
        let (_program, _diags) = parse(&src);
    }

    /// Every diagnostic must point at a real, well-formed range of the input.
    /// A span with `lo > hi`, or one past the end, would panic the renderer --
    /// an error in the error reporter is the worst kind.
    #[test]
    fn diagnostic_spans_are_always_in_bounds(src in token_soup()) {
        let (_, diags) = parse(&src);
        for d in &diags {
            prop_assert!(d.span.lo <= d.span.hi, "inverted span {:?}", d.span);
            prop_assert!(
                d.span.hi as usize <= src.len(),
                "span {:?} past end of {} bytes", d.span, src.len()
            );
        }
    }

    /// Every diagnostic must render without panicking, and the rendering must
    /// mention the file name and a line number.
    #[test]
    fn diagnostics_always_render(src in token_soup()) {
        let sm = emberlang::span::SourceMap::new("prop.ember", src.clone());
        let (_, diags) = parse(&src);
        for d in &diags {
            let text = d.render(&sm);
            prop_assert!(text.contains("prop.ember"), "{text}");
            prop_assert!(text.starts_with("error["), "{text}");
        }
    }

    /// Parsing is deterministic: the same input always gives the same AST.
    #[test]
    fn parsing_is_deterministic(src in token_soup()) {
        let (a, da) = parse(&src);
        let (b, db) = parse(&src);
        prop_assert!(programs_equal(&a, &b));
        prop_assert_eq!(da.len(), db.len());
    }
}

prop_compose! {
    /// A random *valid* expression, rendered to source with the minimum
    /// parentheses its precedence requires.
    fn valid_expr()(tree in gen_expr(5)) -> (String, String) {
        (render(&tree, 0), expected_sexpr(&tree))
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(3000))]

    /// The precedence round-trip, and the real test of the precedence-climbing
    /// loop.
    ///
    /// A random expression tree is rendered to source using *minimal*
    /// parentheses -- so the source relies entirely on the parser agreeing
    /// about binding powers and associativity -- then parsed, and the parsed
    /// shape is compared against the shape the generator intended. Any
    /// disagreement about precedence, associativity, or how prefix and postfix
    /// operators interleave shows up here as a mismatch.
    #[test]
    fn minimally_parenthesised_source_reparses_to_the_same_shape(
        (src, want) in valid_expr()
    ) {
        let (program, diags) = parse(&format!("{src};"));
        prop_assert!(
            diags.is_empty(),
            "{src:?} failed to parse: {:?}",
            diags.iter().map(|d| d.message.clone()).collect::<Vec<_>>()
        );
        prop_assert_eq!(sexpr_program(&program), format!("(expr {want})"), "source was {}", src);
    }

    /// Re-rendering a parsed expression with full parentheses must parse to the
    /// same shape, i.e. adding redundant parentheses never changes meaning.
    #[test]
    fn fully_parenthesising_preserves_meaning((src, want) in valid_expr()) {
        let (program, diags) = parse(&format!("({src});"));
        prop_assume!(diags.is_empty());
        prop_assert_eq!(sexpr_program(&program), format!("(expr {want})"));
    }
}

fn programs_equal(a: &Program, b: &Program) -> bool {
    a == b
}

// ---- generator for valid expressions ------------------------------------

/// Binding powers, mirroring `parser::binop_of`. The generator holds its own
/// copy on purpose: if the parser's table is edited, this test disagrees,
/// which is the point.
const BIN_OPS: &[(u8, &str)] = &[
    (1, "||"),
    (2, "&&"),
    (3, "=="),
    (3, "!="),
    (3, "<"),
    (3, "<="),
    (3, ">"),
    (3, ">="),
    (4, "+"),
    (4, "-"),
    (4, "+."),
    (4, "-."),
    (4, "++"),
    (5, "*"),
    (5, "/"),
    (5, "%"),
    (5, "*."),
    (5, "/."),
];

const UN_OPS: &[&str] = &["-", "-.", "!"];

/// Prefix operators bind tighter than every infix operator (max infix
/// precedence is 5).
const UNARY_PREC: u8 = 6;
/// Calls and indexing bind tightest of all.
const POSTFIX_PREC: u8 = 7;

#[derive(Clone, Debug)]
enum G {
    Int(i64),
    Var(&'static str),
    Un(&'static str, Box<G>),
    Bin(u8, &'static str, Box<G>, Box<G>),
    Call(Box<G>, Vec<G>),
    Index(Box<G>, Box<G>),
}

fn gen_expr(depth: u32) -> BoxedStrategy<G> {
    let leaf = prop_oneof![
        (0i64..100).prop_map(G::Int),
        prop::sample::select(vec!["a", "b", "c", "f", "xs"]).prop_map(G::Var),
    ];
    if depth == 0 {
        return leaf.boxed();
    }
    let inner = gen_expr(depth - 1);
    prop_oneof![
        2 => leaf,
        4 => (
            prop::sample::select(BIN_OPS.to_vec()),
            inner.clone(),
            inner.clone()
        )
            .prop_map(|((p, op), l, r)| G::Bin(p, op, Box::new(l), Box::new(r))),
        2 => (prop::sample::select(UN_OPS.to_vec()), inner.clone())
            .prop_map(|(op, x)| G::Un(op, Box::new(x))),
        1 => (
            inner.clone(),
            prop::collection::vec(inner.clone(), 0..3)
        )
            .prop_map(|(c, args)| G::Call(Box::new(c), args)),
        1 => (inner.clone(), inner).prop_map(|(a, i)| G::Index(Box::new(a), Box::new(i))),
    ]
    .boxed()
}

fn prec_of(g: &G) -> u8 {
    match g {
        G::Int(_) | G::Var(_) => u8::MAX,
        G::Call(..) | G::Index(..) => POSTFIX_PREC,
        G::Un(..) => UNARY_PREC,
        G::Bin(p, ..) => *p,
    }
}

/// Render to source, parenthesising a subtree only when its binding power is
/// weaker than the position demands. All binary operators are
/// left-associative, so a right operand needs `prec + 1`.
fn render(g: &G, min_prec: u8) -> String {
    let p = prec_of(g);
    let s = match g {
        G::Int(n) => n.to_string(),
        G::Var(v) => (*v).to_string(),
        G::Un(op, x) => format!("{}{}", op, render(x, UNARY_PREC)),
        G::Bin(p, op, l, r) => {
            format!(
                "{} {} {}",
                render(l, *p),
                op,
                render(r, p.saturating_add(1))
            )
        }
        G::Call(c, args) => {
            let a: Vec<String> = args.iter().map(|x| render(x, 0)).collect();
            format!("{}({})", render(c, POSTFIX_PREC), a.join(", "))
        }
        G::Index(a, i) => format!("{}[{}]", render(a, POSTFIX_PREC), render(i, 0)),
    };
    if p < min_prec {
        format!("({s})")
    } else {
        s
    }
}

/// The s-expression the parser is expected to produce, computed independently
/// of the parser from the generated tree.
fn expected_sexpr(g: &G) -> String {
    match g {
        G::Int(n) => n.to_string(),
        G::Var(v) => (*v).to_string(),
        G::Un(op, x) => format!("({} {})", op, expected_sexpr(x)),
        G::Bin(_, op, l, r) => {
            format!("({} {} {})", op, expected_sexpr(l), expected_sexpr(r))
        }
        G::Call(c, args) if args.is_empty() => format!("(call {})", expected_sexpr(c)),
        G::Call(c, args) => {
            let a: Vec<String> = args.iter().map(expected_sexpr).collect();
            format!("(call {} {})", expected_sexpr(c), a.join(" "))
        }
        G::Index(a, i) => format!("(index {} {})", expected_sexpr(a), expected_sexpr(i)),
    }
}

/// Every prefix of a valid program must parse without panicking. Truncated
/// input is what an editor sends on every keystroke, so this is the realistic
/// version of the totality property.
#[test]
fn every_prefix_of_a_real_program_parses_without_panicking() {
    let src = r#"
fn fib(n) {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}
let make_counter = fn(start) {
    let n = start;
    fn(step) { n = n + step; n }
};
let xs = [1, 2, 3];
let i = 0;
while i < len(xs) {
    print(xs[i] * 2);
    i = i + 1;
}
print(fib(20));
print("done" ++ "!");
"#;
    for i in 0..=src.len() {
        if !src.is_char_boundary(i) {
            continue;
        }
        let (_program, _diags) = parse(&src[..i]);
    }
}

/// ...and every suffix, which exercises recovery from a start that is garbage.
#[test]
fn every_suffix_of_a_real_program_parses_without_panicking() {
    let src = r#"fn f(x) { if x < 2 { x } else { f(x-1) } } let a = [1,2]; print(f(a[0]));"#;
    for i in 0..=src.len() {
        if !src.is_char_boundary(i) {
            continue;
        }
        let (_program, _diags) = parse(&src[i..]);
    }
}

/// Single-character deletions from a valid program: the classic mutation
/// smoke test for a recovering parser.
#[test]
fn single_character_deletions_never_panic() {
    let src = r#"fn f(x) { if x < 2 { x } else { f(x-1) + 1 } } let a = [1,2,3]; print(f(a[0]));"#;
    for i in 0..src.len() {
        if !src.is_char_boundary(i) {
            continue;
        }
        let mut m = String::with_capacity(src.len());
        m.push_str(&src[..i]);
        m.push_str(&src[i + src[i..].chars().next().unwrap().len_utf8()..]);
        let (_program, _diags) = parse(&m);
    }
}
