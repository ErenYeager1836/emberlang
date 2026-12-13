//! Abstract syntax tree.
//!
//! The AST is the shared input to two back ends: the optimising compiler
//! (`lower` -> `opt` -> `regalloc` -> `codegen` -> `vm`) and the tree-walking
//! `interp` used as a performance baseline. Keeping both on the same AST is
//! what makes the benchmark comparison honest.
//!
//! Notes on the shape of the tree:
//!
//! * There is no operator overloading. `+` is integer addition, `+.` is float
//!   addition and `++` is string concatenation, so every [`BinOp`] has exactly
//!   one type and the inferencer never needs to guess.
//! * Short-circuiting `&&`/`||` are a separate [`ExprKind::Logical`] node, not
//!   a `BinOp`, because they lower to control flow rather than to one
//!   instruction.
//! * `if` and blocks are expressions with an optional tail value.

use crate::span::Span;

/// An identifier together with where it was written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

impl Ident {
    pub fn new(name: impl Into<String>, span: Span) -> Self {
        Ident {
            name: name.into(),
            span,
        }
    }
}

/// A syntactic type annotation, as written by the programmer. This is *not* the
/// inferencer's type representation (see `crate::types::Type`) -- annotations
/// are elaborated into that during inference.
#[derive(Clone, Debug, PartialEq)]
pub enum TypeExpr {
    /// `int`, `float`, `bool`, `string`, `unit`, or a lowercase type variable.
    Name(String, Span),
    /// `[T]`
    Array(Box<TypeExpr>, Span),
    /// `fn(A, B) -> C`
    Fn(Vec<TypeExpr>, Box<TypeExpr>, Span),
}

impl TypeExpr {
    pub fn span(&self) -> Span {
        match self {
            TypeExpr::Name(_, s) | TypeExpr::Array(_, s) | TypeExpr::Fn(_, _, s) => *s,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    /// `-` on int
    Neg,
    /// `-.` on float
    FNeg,
    /// `!` on bool
    Not,
}

impl UnOp {
    pub fn spelling(self) -> &'static str {
        match self {
            UnOp::Neg => "-",
            UnOp::FNeg => "-.",
            UnOp::Not => "!",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    // int -> int -> int
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    // float -> float -> float
    FAdd,
    FSub,
    FMul,
    FDiv,
    // string -> string -> string
    Concat,
    // forall a. a -> a -> bool (structural, runtime-dispatched comparison)
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl BinOp {
    pub fn spelling(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
            BinOp::FAdd => "+.",
            BinOp::FSub => "-.",
            BinOp::FMul => "*.",
            BinOp::FDiv => "/.",
            BinOp::Concat => "++",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
        }
    }

    /// True for the six comparison operators, which are polymorphic.
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        )
    }

    /// True for `<`, `<=`, `>`, `>=`, which additionally require an ordered
    /// operand type at runtime.
    pub fn is_ordering(self) -> bool {
        matches!(self, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
}

/// A function parameter with an optional type annotation.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub name: Ident,
    pub ty: Option<TypeExpr>,
}

/// `{ stmt* tail? }` -- the optional trailing expression is the block's value.
/// With no tail the block has type `unit`.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StmtKind {
    /// `let x = e;` or `fn f(..) { .. }`.
    ///
    /// `recursive` is set for the `fn` sugar only. A recursive binding is in
    /// scope inside its own initialiser (bound monomorphically there, then
    /// generalised), whereas a plain `let` is not -- which keeps the
    /// inferencer's handling of recursion explicit rather than accidental.
    Let {
        name: Ident,
        ty: Option<TypeExpr>,
        init: Expr,
        recursive: bool,
    },
    /// `x = e;`
    Assign { name: Ident, value: Expr },
    /// `a[i] = e;`
    SetIndex {
        array: Expr,
        index: Expr,
        value: Expr,
    },
    /// `while c { .. }`
    While { cond: Expr, body: Block },
    /// `return e;` / `return;`
    Return(Option<Expr>),
    /// An expression evaluated for its effect; its value is discarded.
    Expr(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    pub fn new(kind: ExprKind, span: Span) -> Self {
        Expr { kind, span }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// `()`
    Unit,
    Var(String),
    /// `[a, b, c]`
    Array(Vec<Expr>),
    /// `a[i]`
    Index {
        array: Box<Expr>,
        index: Box<Expr>,
    },
    Unary {
        op: UnOp,
        operand: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        /// Span of the operator token, so a type error can point at the `+`
        /// rather than at the whole expression.
        op_span: Span,
    },
    /// `&&` / `||`, which short-circuit.
    Logical {
        op: LogicOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    /// `fn(x, y) { .. }` -- a closure literal.
    Lambda {
        params: Vec<Param>,
        ret: Option<TypeExpr>,
        body: Block,
    },
    /// `if c { .. } else { .. }`. With no `else`, the whole `if` has type
    /// `unit` and the then-block must too.
    If {
        cond: Box<Expr>,
        then_block: Block,
        else_block: Option<Block>,
    },
    /// A bare `{ .. }` used as an expression, introducing a scope.
    Block(Block),
}

/// A whole source file: a sequence of statements run top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub stmts: Vec<Stmt>,
}

/// Is this expression a *syntactic value*?
///
/// Used for the value restriction on generalisation: only syntactic values get
/// a polymorphic type scheme. Without this, a `let` whose initialiser allocates
/// a mutable array could be given a polymorphic element type and then be
/// written and read at two different types, which is unsound. See the
/// "Soundness" section of the README.
pub fn is_syntactic_value(e: &Expr) -> bool {
    matches!(
        e.kind,
        ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Bool(_)
            | ExprKind::Str(_)
            | ExprKind::Unit
            | ExprKind::Var(_)
            | ExprKind::Lambda { .. }
    )
}

/// Render an expression as a fully-parenthesised s-expression.
///
/// Used by the `--dump ast` CLI flag and, heavily, by the parser tests: it
/// makes precedence and associativity assertions readable one-liners instead of
/// nested struct literals.
pub fn sexpr(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Int(n) => n.to_string(),
        ExprKind::Float(x) => {
            // Always show a decimal point so floats are distinguishable.
            if x.fract() == 0.0 && x.is_finite() {
                format!("{x:.1}")
            } else {
                x.to_string()
            }
        }
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Str(s) => format!("{s:?}"),
        ExprKind::Unit => "unit".to_string(),
        ExprKind::Var(n) => n.clone(),
        ExprKind::Array(items) => format!("(array {})", join(items.iter().map(sexpr))),
        ExprKind::Index { array, index } => format!("(index {} {})", sexpr(array), sexpr(index)),
        ExprKind::Unary { op, operand } => format!("({} {})", op.spelling(), sexpr(operand)),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            format!("({} {} {})", op.spelling(), sexpr(lhs), sexpr(rhs))
        }
        ExprKind::Logical { op, lhs, rhs } => {
            let s = match op {
                LogicOp::And => "&&",
                LogicOp::Or => "||",
            };
            format!("({} {} {})", s, sexpr(lhs), sexpr(rhs))
        }
        ExprKind::Call { callee, args } => {
            if args.is_empty() {
                format!("(call {})", sexpr(callee))
            } else {
                format!("(call {} {})", sexpr(callee), join(args.iter().map(sexpr)))
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            let ps = join(params.iter().map(|p| p.name.name.clone()));
            format!("(fn [{}] {})", ps, sexpr_block(body))
        }
        ExprKind::If {
            cond,
            then_block,
            else_block,
        } => match else_block {
            Some(eb) => format!(
                "(if {} {} {})",
                sexpr(cond),
                sexpr_block(then_block),
                sexpr_block(eb)
            ),
            None => format!("(if {} {})", sexpr(cond), sexpr_block(then_block)),
        },
        ExprKind::Block(b) => sexpr_block(b),
    }
}

pub fn sexpr_block(b: &Block) -> String {
    let mut parts: Vec<String> = b.stmts.iter().map(sexpr_stmt).collect();
    if let Some(t) = &b.tail {
        parts.push(format!("(tail {})", sexpr(t)));
    }
    format!("(block {})", join(parts.into_iter()))
}

pub fn sexpr_stmt(s: &Stmt) -> String {
    match &s.kind {
        StmtKind::Let {
            name,
            init,
            recursive,
            ..
        } => {
            let kw = if *recursive { "letrec" } else { "let" };
            format!("({} {} {})", kw, name.name, sexpr(init))
        }
        StmtKind::Assign { name, value } => format!("(set {} {})", name.name, sexpr(value)),
        StmtKind::SetIndex {
            array,
            index,
            value,
        } => format!(
            "(setindex {} {} {})",
            sexpr(array),
            sexpr(index),
            sexpr(value)
        ),
        StmtKind::While { cond, body } => format!("(while {} {})", sexpr(cond), sexpr_block(body)),
        StmtKind::Return(None) => "(return)".to_string(),
        StmtKind::Return(Some(e)) => format!("(return {})", sexpr(e)),
        StmtKind::Expr(e) => format!("(expr {})", sexpr(e)),
    }
}

pub fn sexpr_program(p: &Program) -> String {
    join(p.stmts.iter().map(sexpr_stmt))
}

fn join(it: impl Iterator<Item = String>) -> String {
    it.collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(kind: ExprKind) -> Expr {
        Expr::new(kind, Span::dummy())
    }

    #[test]
    fn operator_spellings_round_trip_through_the_lexer() {
        // Every BinOp's spelling must lex back to a single token, otherwise
        // error messages would print something unparseable.
        let ops = [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::Mod,
            BinOp::FAdd,
            BinOp::FSub,
            BinOp::FMul,
            BinOp::FDiv,
            BinOp::Concat,
            BinOp::Eq,
            BinOp::Ne,
            BinOp::Lt,
            BinOp::Le,
            BinOp::Gt,
            BinOp::Ge,
        ];
        for op in ops {
            let (toks, errs) = crate::lexer::lex(op.spelling());
            assert!(errs.is_empty(), "{} failed to lex", op.spelling());
            assert_eq!(toks.len(), 2, "{} is not one token", op.spelling());
        }
        for op in [UnOp::Neg, UnOp::FNeg, UnOp::Not] {
            let (toks, errs) = crate::lexer::lex(op.spelling());
            assert!(errs.is_empty());
            assert_eq!(toks.len(), 2);
        }
    }

    #[test]
    fn comparison_classification() {
        assert!(BinOp::Eq.is_comparison() && !BinOp::Eq.is_ordering());
        assert!(BinOp::Lt.is_comparison() && BinOp::Lt.is_ordering());
        assert!(!BinOp::Add.is_comparison());
        assert!(!BinOp::Concat.is_comparison());
    }

    #[test]
    fn value_restriction_classifies_literals_and_lambdas_as_values() {
        assert!(is_syntactic_value(&e(ExprKind::Int(1))));
        assert!(is_syntactic_value(&e(ExprKind::Unit)));
        assert!(is_syntactic_value(&e(ExprKind::Var("x".into()))));
        assert!(is_syntactic_value(&e(ExprKind::Lambda {
            params: vec![],
            ret: None,
            body: Block {
                stmts: vec![],
                tail: None,
                span: Span::dummy()
            },
        })));
    }

    #[test]
    fn value_restriction_rejects_applications_and_allocations() {
        // These are exactly the cases that must not be generalised.
        assert!(!is_syntactic_value(&e(ExprKind::Array(vec![]))));
        assert!(!is_syntactic_value(&e(ExprKind::Call {
            callee: Box::new(e(ExprKind::Var("f".into()))),
            args: vec![],
        })));
        assert!(!is_syntactic_value(&e(ExprKind::If {
            cond: Box::new(e(ExprKind::Bool(true))),
            then_block: Block {
                stmts: vec![],
                tail: None,
                span: Span::dummy()
            },
            else_block: None,
        })));
    }
}
