//! Recursive-descent parser with precedence climbing for expressions.
//!
//! # Error handling
//!
//! The parser never panics and never aborts on the first error. On a syntax
//! error it records a [`Diagnostic`] with a real span, then *synchronises*:
//! tokens are skipped until something that plausibly starts a new statement
//! (`;`, `}`, or a statement keyword). That lets one run report several
//! independent syntax errors instead of one error per edit-compile cycle.
//!
//! Two invariants keep recovery from looping forever:
//!
//! 1. [`Parser::sync`] always consumes at least one token unless it is already
//!    at `Eof`.
//! 2. Every statement/block loop checks for `Eof` and breaks.
//!
//! Both are covered by the fuzz-style property test at the bottom of this file
//! and by `tests/parser_props.rs`.
//!
//! # Grammar
//!
//! See the README for the authoritative grammar; it is kept in sync with this
//! file.

use crate::ast::*;
use crate::diag::{Diagnostic, Phase};
use crate::lexer::{self, Token, TokenKind};
use crate::span::Span;

/// Stop emitting after this many syntax errors; beyond it the diagnostics are
/// almost always cascade noise.
const MAX_ERRORS: usize = 32;

/// Maximum syntactic nesting depth.
///
/// The parser is recursive descent, so nesting depth maps onto Rust stack
/// depth: unbounded input would abort the process with a stack overflow, which
/// a compiler must not do on arbitrary input. Exceeding the limit is reported
/// as a fatal diagnostic instead.
///
/// The value is measured rather than guessed. On a 2 MiB stack (Rust's default
/// for spawned threads, and what the test harness gives each test) an
/// unoptimised build survives roughly 128 levels of `(` nesting but only ~48
/// levels of `{` nesting -- a brace costs more because each level walks
/// `block -> statement -> expr` instead of just `expr`, and so bumps this
/// counter twice. A limit of 64 keeps the worst case (braces: 64 counter units
/// at 32 source levels) comfortably inside the measured envelope, while being
/// far beyond any nesting a human writes.
const MAX_DEPTH: u32 = 64;

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    errors: Vec<Diagnostic>,
    /// Current nesting depth, maintained by [`Parser::nested`].
    depth: u32,
    /// Set when an unrecoverable error (currently only exceeding
    /// [`MAX_DEPTH`]) is hit. All statement loops stop, so one pathological
    /// input yields one diagnostic instead of `MAX_ERRORS` of cascade noise.
    fatal: bool,
}

/// Parse a source string into a [`Program`].
///
/// Returns the program (possibly containing recovered/partial statements) and
/// all lex + parse diagnostics. Callers should treat a non-empty diagnostic
/// list as failure, but the partial AST is safe to inspect.
pub fn parse(src: &str) -> (Program, Vec<Diagnostic>) {
    let (tokens, mut errors) = lexer::lex(src);
    let mut p = Parser {
        tokens,
        pos: 0,
        errors: Vec::new(),
        depth: 0,
        fatal: false,
    };
    let program = p.program();
    errors.extend(p.errors);
    (program, errors)
}

/// Marker type for `?`-style bail-out inside the parser. Carrying this in a
/// `Result` rather than panicking is what makes recovery possible: the error
/// has already been recorded, the `Err` just unwinds to the nearest statement
/// boundary.
struct Bail;

type PResult<T> = Result<T, Bail>;

impl Parser {
    // ---- token access -----------------------------------------------------

    fn peek(&self) -> &TokenKind {
        // The token stream always ends with Eof, so this cannot go out of
        // bounds as long as `pos` is clamped by `advance`.
        &self.tokens[self.pos.min(self.tokens.len() - 1)].kind
    }

    fn peek_at(&self, off: usize) -> &TokenKind {
        &self.tokens[(self.pos + off).min(self.tokens.len() - 1)].kind
    }

    fn peek_span(&self) -> Span {
        self.tokens[self.pos.min(self.tokens.len() - 1)].span
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek(), TokenKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let t = self.tokens[self.pos.min(self.tokens.len() - 1)].clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        t
    }

    /// Consume the token if it matches, reporting whether it did.
    fn eat(&mut self, kind: &TokenKind) -> bool {
        if std::mem::discriminant(self.peek()) == std::mem::discriminant(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn check(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(self.peek()) == std::mem::discriminant(kind)
    }

    fn expect(&mut self, kind: TokenKind, context: &str) -> PResult<Token> {
        if self.check(&kind) {
            Ok(self.advance())
        } else {
            let found = self.peek().describe();
            let span = self.peek_span();
            self.error(
                span,
                format!("expected {}, found {}", kind.describe(), found),
            )
            .with_caret_note(format!("expected {} here", kind.describe()))
            .note(format!("while parsing {context}"))
            .emit(self);
            Err(Bail)
        }
    }

    fn error(&self, span: Span, msg: impl Into<String>) -> PendingDiag {
        PendingDiag {
            diag: Diagnostic::new(Phase::Parse, span, msg),
        }
    }

    fn push_error(&mut self, d: Diagnostic) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(d);
        }
    }

    /// Run `f` one nesting level deeper, bailing out with a diagnostic if the
    /// depth limit is reached.
    ///
    /// The depth is restored on *both* the success and the failure path. That
    /// matters because `sync()` recovers at statement granularity and keeps
    /// parsing: a leaked increment would make the limit ratchet down over the
    /// rest of the file.
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            if !self.fatal {
                let span = self.peek_span();
                self.error(span, "input nests too deeply")
                    .with_caret_note("nesting limit reached here")
                    .note(format!(
                        "the parser allows at most {MAX_DEPTH} levels of nesting"
                    ))
                    .emit(self);
            }
            self.fatal = true;
            self.depth -= 1;
            return Err(Bail);
        }
        let r = f(self);
        self.depth -= 1;
        r
    }

    /// Skip tokens to the next plausible statement boundary.
    ///
    /// Always consumes at least one token (unless at `Eof`), which is what
    /// guarantees the statement loops terminate.
    fn sync(&mut self) {
        if self.at_eof() {
            return;
        }
        // Consume the offending token first, unconditionally.
        let first = self.advance();
        if matches!(first.kind, TokenKind::Semi) {
            return;
        }
        // Bracket depth, so a `;` inside `f(a; b)` does not look like a
        // statement boundary. It is deliberately *not* consulted for `let`,
        // `while` and `return`: those keywords cannot appear in expression
        // position, so they are an unambiguous statement boundary even when
        // the brackets are unbalanced. Without that exception, input like
        // `let a = ((((...;` would leave `depth` permanently positive and
        // `sync` would swallow the entire rest of the file.
        let mut depth = 0i32;
        loop {
            match self.peek() {
                TokenKind::Eof => return,
                TokenKind::Let | TokenKind::While | TokenKind::Return => return,
                TokenKind::Semi if depth <= 0 => {
                    self.advance();
                    return;
                }
                // Stop *before* a closing brace so the enclosing block's
                // `expect(RBrace)` succeeds.
                TokenKind::RBrace if depth <= 0 => return,
                // `fn` is also an expression form, so only trust it at depth 0.
                TokenKind::Fn if depth <= 0 => return,
                TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => {
                    depth += 1;
                    self.advance();
                }
                TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => {
                    depth -= 1;
                    self.advance();
                }
                _ => {
                    self.advance();
                }
            }
        }
    }

    // ---- program and statements -------------------------------------------

    fn program(&mut self) -> Program {
        let mut stmts = Vec::new();
        while !self.at_eof() && !self.fatal {
            let before = self.pos;
            match self.statement_or_tail(/*top_level=*/ true) {
                Ok(Some(StmtOrTail::Stmt(s))) => stmts.push(*s),
                Ok(Some(StmtOrTail::Tail(e))) => {
                    // A trailing expression at file scope is just an effectful
                    // statement; there is nothing to return a value to.
                    let span = e.span;
                    stmts.push(Stmt {
                        kind: StmtKind::Expr(*e),
                        span,
                    });
                }
                Ok(None) => {}
                Err(Bail) => self.sync(),
            }
            // Belt-and-braces progress guarantee.
            if self.pos == before && !self.at_eof() {
                self.advance();
            }
        }
        Program { stmts }
    }

    fn block(&mut self) -> PResult<Block> {
        self.nested(Self::block_inner)
    }

    fn block_inner(&mut self) -> PResult<Block> {
        let open = self.expect(TokenKind::LBrace, "a block")?;
        let mut stmts = Vec::new();
        let mut tail = None;
        loop {
            if self.fatal {
                return Err(Bail);
            }
            if self.at_eof() {
                let span = self.peek_span();
                self.error(span, "unexpected end of input: unclosed block")
                    .with_caret_note("expected `}`")
                    .label(open.span, "this block is never closed")
                    .emit(self);
                return Err(Bail);
            }
            if self.check(&TokenKind::RBrace) {
                break;
            }
            let before = self.pos;
            match self.statement_or_tail(/*top_level=*/ false) {
                Ok(Some(StmtOrTail::Stmt(s))) => stmts.push(*s),
                Ok(Some(StmtOrTail::Tail(e))) => {
                    tail = Some(e);
                    break;
                }
                Ok(None) => {}
                Err(Bail) => self.sync(),
            }
            if self.pos == before && !self.at_eof() {
                self.advance();
            }
        }
        let close = self.expect(TokenKind::RBrace, "a block")?;
        Ok(Block {
            stmts,
            tail,
            span: open.span.merge(close.span),
        })
    }

    fn statement_or_tail(&mut self, top_level: bool) -> PResult<Option<StmtOrTail>> {
        let lo = self.peek_span();
        match self.peek() {
            // Stray semicolons are harmless.
            TokenKind::Semi => {
                self.advance();
                Ok(None)
            }
            TokenKind::Let => {
                let s = self.let_stmt()?;
                Ok(Some(StmtOrTail::Stmt(Box::new(s))))
            }
            // `fn name(..)` is a named (recursive) binding; `fn(..)` is a
            // lambda expression, handled by the expression path below.
            TokenKind::Fn if matches!(self.peek_at(1), TokenKind::Ident(_)) => {
                let s = self.fn_stmt()?;
                Ok(Some(StmtOrTail::Stmt(Box::new(s))))
            }
            TokenKind::While => {
                self.advance();
                let cond = self.expr()?;
                let body = self.block()?;
                let span = lo.merge(body.span);
                Ok(Some(StmtOrTail::Stmt(Box::new(Stmt {
                    kind: StmtKind::While { cond, body },
                    span,
                }))))
            }
            TokenKind::Return => {
                self.advance();
                let value = if self.check(&TokenKind::Semi) {
                    None
                } else {
                    Some(self.expr()?)
                };
                let semi = self.expect(TokenKind::Semi, "a `return` statement")?;
                Ok(Some(StmtOrTail::Stmt(Box::new(Stmt {
                    kind: StmtKind::Return(value),
                    span: lo.merge(semi.span),
                }))))
            }
            _ => self.expr_statement(top_level),
        }
    }

    /// `let x = e;` with an optional `: T` annotation.
    fn let_stmt(&mut self) -> PResult<Stmt> {
        let lo = self.peek_span();
        self.advance(); // `let`
        let name = self.ident("a `let` binding")?;
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.type_expr()?)
        } else {
            None
        };
        self.expect(TokenKind::Eq, "a `let` binding")?;
        let init = self.expr()?;
        let semi = self.expect(TokenKind::Semi, "a `let` binding")?;
        Ok(Stmt {
            kind: StmtKind::Let {
                name,
                ty,
                init,
                recursive: false,
            },
            span: lo.merge(semi.span),
        })
    }

    /// `fn name(params) -> T { body }`, desugared to a recursive `let` bound to
    /// a lambda. The `recursive` flag tells the inferencer to put `name` in
    /// scope (monomorphically) while checking the body.
    fn fn_stmt(&mut self) -> PResult<Stmt> {
        let lo = self.peek_span();
        self.advance(); // `fn`
        let name = self.ident("a function declaration")?;
        let (params, ret, body) = self.fn_rest("a function declaration")?;
        let span = lo.merge(body.span);
        let lambda = Expr::new(ExprKind::Lambda { params, ret, body }, span);
        Ok(Stmt {
            kind: StmtKind::Let {
                name,
                ty: None,
                init: lambda,
                recursive: true,
            },
            span,
        })
    }

    /// The shared `(params) -> T { .. }` tail of both `fn` forms.
    fn fn_rest(&mut self, ctx: &str) -> PResult<(Vec<Param>, Option<TypeExpr>, Block)> {
        self.expect(TokenKind::LParen, ctx)?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) {
            let name = self.ident("a parameter list")?;
            let ty = if self.eat(&TokenKind::Colon) {
                Some(self.type_expr()?)
            } else {
                None
            };
            params.push(Param { name, ty });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen, ctx)?;
        let ret = if self.eat(&TokenKind::Arrow) {
            Some(self.type_expr()?)
        } else {
            None
        };
        let body = self.block()?;
        Ok((params, ret, body))
    }

    /// An expression in statement position. Decides between:
    /// `e;` (effect), `x = e;` / `a[i] = e;` (assignment), `e` (block tail),
    /// and block-like expressions (`if`, `{}`) that need no `;`.
    fn expr_statement(&mut self, top_level: bool) -> PResult<Option<StmtOrTail>> {
        let e = self.expr()?;

        if self.check(&TokenKind::Eq) {
            let eq = self.advance();
            let value = self.expr()?;
            let semi = self.expect(TokenKind::Semi, "an assignment")?;
            let span = e.span.merge(semi.span);
            let kind = match e.kind {
                ExprKind::Var(name) => StmtKind::Assign {
                    name: Ident::new(name, e.span),
                    value,
                },
                ExprKind::Index { array, index } => StmtKind::SetIndex {
                    array: *array,
                    index: *index,
                    value,
                },
                _ => {
                    self.error(e.span, "invalid assignment target")
                        .with_caret_note("cannot assign to this expression")
                        .label(eq.span, "assignment happens here")
                        .note("only a variable `x = e;` or an element `a[i] = e;` can be assigned")
                        .emit(self);
                    return Err(Bail);
                }
            };
            return Ok(Some(StmtOrTail::Stmt(Box::new(Stmt { kind, span }))));
        }

        if self.eat(&TokenKind::Semi) {
            let span = e.span;
            return Ok(Some(StmtOrTail::Stmt(Box::new(Stmt {
                kind: StmtKind::Expr(e),
                span,
            }))));
        }

        // No semicolon. Either this is the block's tail value, or it is a
        // block-like expression used purely for effect.
        let ends_block = self.check(&TokenKind::RBrace) || (top_level && self.at_eof());
        if ends_block {
            return Ok(Some(StmtOrTail::Tail(Box::new(e))));
        }
        if is_block_like(&e) {
            let span = e.span;
            return Ok(Some(StmtOrTail::Stmt(Box::new(Stmt {
                kind: StmtKind::Expr(e),
                span,
            }))));
        }

        let span = self.peek_span();
        let found = self.peek().describe();
        self.error(span, format!("expected `;`, found {found}"))
            .with_caret_note("expected `;`")
            .label(e.span, "after this expression")
            .emit(self);
        Err(Bail)
    }

    fn ident(&mut self, ctx: &str) -> PResult<Ident> {
        if let TokenKind::Ident(name) = self.peek().clone() {
            let t = self.advance();
            Ok(Ident::new(name, t.span))
        } else {
            let found = self.peek().describe();
            let span = self.peek_span();
            self.error(span, format!("expected an identifier, found {found}"))
                .with_caret_note("expected a name here")
                .note(format!("while parsing {ctx}"))
                .emit(self);
            Err(Bail)
        }
    }

    // ---- types ------------------------------------------------------------

    /// `int` | `[T]` | `fn(A, B) -> C` | a lowercase type variable.
    fn type_expr(&mut self) -> PResult<TypeExpr> {
        self.nested(Self::type_expr_inner)
    }

    fn type_expr_inner(&mut self) -> PResult<TypeExpr> {
        let lo = self.peek_span();
        match self.peek().clone() {
            TokenKind::Ident(name) => {
                self.advance();
                Ok(TypeExpr::Name(name, lo))
            }
            TokenKind::LParen => {
                // `()` is the spelling of the unit type.
                self.advance();
                let close = self.expect(TokenKind::RParen, "the unit type `()`")?;
                Ok(TypeExpr::Name("unit".to_string(), lo.merge(close.span)))
            }
            TokenKind::LBracket => {
                self.advance();
                let inner = self.type_expr()?;
                let close = self.expect(TokenKind::RBracket, "an array type `[T]`")?;
                Ok(TypeExpr::Array(Box::new(inner), lo.merge(close.span)))
            }
            TokenKind::Fn => {
                self.advance();
                self.expect(TokenKind::LParen, "a function type")?;
                let mut params = Vec::new();
                while !self.check(&TokenKind::RParen) {
                    params.push(self.type_expr()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(TokenKind::RParen, "a function type")?;
                self.expect(TokenKind::Arrow, "a function type")?;
                let ret = self.type_expr()?;
                let span = lo.merge(ret.span());
                Ok(TypeExpr::Fn(params, Box::new(ret), span))
            }
            other => {
                let span = self.peek_span();
                self.error(span, format!("expected a type, found {}", other.describe()))
                    .with_caret_note("expected a type here")
                    .note(
                        "types are `int`, `float`, `bool`, `string`, `()`, `[T]` or `fn(..) -> T`",
                    )
                    .emit(self);
                Err(Bail)
            }
        }
    }

    // ---- expressions: precedence climbing ---------------------------------

    /// Entry point for expressions. This is the depth-guarded wrapper: every
    /// nested expression (inside parens, a call's arguments, an index, an array
    /// literal, a block tail) comes back through here, so one guard covers all
    /// of them.
    fn expr(&mut self) -> PResult<Expr> {
        self.nested(|p| p.binary_expr(0))
    }

    /// Precedence climbing. All binary operators in emberlang are
    /// left-associative, so the recursive call uses `prec + 1`.
    fn binary_expr(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.unary_expr()?;
        while let Some((prec, op)) = binop_of(self.peek()) {
            if prec < min_prec {
                break;
            }
            let op_tok = self.advance();
            let rhs = self.binary_expr(prec + 1)?;
            let span = lhs.span.merge(rhs.span);
            lhs = match op {
                Operator::Bin(b) => Expr::new(
                    ExprKind::Binary {
                        op: b,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                        op_span: op_tok.span,
                    },
                    span,
                ),
                Operator::Logic(l) => Expr::new(
                    ExprKind::Logical {
                        op: l,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    span,
                ),
            };
        }
        Ok(lhs)
    }

    fn unary_expr(&mut self) -> PResult<Expr> {
        let lo = self.peek_span();
        let op = match self.peek() {
            TokenKind::Minus => Some(UnOp::Neg),
            TokenKind::MinusDot => Some(UnOp::FNeg),
            TokenKind::Bang => Some(UnOp::Not),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            let operand = self.unary_expr()?;
            let span = lo.merge(operand.span);
            return Ok(Expr::new(
                ExprKind::Unary {
                    op,
                    operand: Box::new(operand),
                },
                span,
            ));
        }
        self.postfix_expr()
    }

    /// Calls and indexing, which bind tighter than any prefix or infix
    /// operator and chain left to right: `f(a)[0](b)`.
    fn postfix_expr(&mut self) -> PResult<Expr> {
        let mut e = self.primary_expr()?;
        loop {
            match self.peek() {
                TokenKind::LParen => {
                    self.advance();
                    let mut args = Vec::new();
                    while !self.check(&TokenKind::RParen) {
                        args.push(self.expr()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let close = self.expect(TokenKind::RParen, "a call's argument list")?;
                    let span = e.span.merge(close.span);
                    e = Expr::new(
                        ExprKind::Call {
                            callee: Box::new(e),
                            args,
                        },
                        span,
                    );
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.expr()?;
                    let close = self.expect(TokenKind::RBracket, "an index expression")?;
                    let span = e.span.merge(close.span);
                    e = Expr::new(
                        ExprKind::Index {
                            array: Box::new(e),
                            index: Box::new(index),
                        },
                        span,
                    );
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn primary_expr(&mut self) -> PResult<Expr> {
        let lo = self.peek_span();
        match self.peek().clone() {
            TokenKind::Int(n) => {
                self.advance();
                Ok(Expr::new(ExprKind::Int(n), lo))
            }
            TokenKind::Float(x) => {
                self.advance();
                Ok(Expr::new(ExprKind::Float(x), lo))
            }
            TokenKind::Str(s) => {
                self.advance();
                Ok(Expr::new(ExprKind::Str(s), lo))
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::new(ExprKind::Bool(true), lo))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::new(ExprKind::Bool(false), lo))
            }
            TokenKind::Ident(name) => {
                self.advance();
                Ok(Expr::new(ExprKind::Var(name), lo))
            }
            TokenKind::LParen => {
                self.advance();
                if self.check(&TokenKind::RParen) {
                    let close = self.advance();
                    return Ok(Expr::new(ExprKind::Unit, lo.merge(close.span)));
                }
                let inner = self.expr()?;
                let close = self.expect(TokenKind::RParen, "a parenthesised expression")?;
                // Re-span to include the parentheses so diagnostics underline
                // the whole group.
                Ok(Expr::new(inner.kind, lo.merge(close.span)))
            }
            TokenKind::LBracket => {
                self.advance();
                let mut items = Vec::new();
                while !self.check(&TokenKind::RBracket) {
                    items.push(self.expr()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let close = self.expect(TokenKind::RBracket, "an array literal")?;
                Ok(Expr::new(ExprKind::Array(items), lo.merge(close.span)))
            }
            TokenKind::Fn => {
                self.advance();
                let (params, ret, body) = self.fn_rest("a function literal")?;
                let span = lo.merge(body.span);
                Ok(Expr::new(ExprKind::Lambda { params, ret, body }, span))
            }
            TokenKind::If => self.if_expr(),
            TokenKind::LBrace => {
                let b = self.block()?;
                let span = b.span;
                Ok(Expr::new(ExprKind::Block(b), span))
            }
            other => {
                let span = self.peek_span();
                let mut d = self
                    .error(
                        span,
                        format!("expected an expression, found {}", other.describe()),
                    )
                    .with_caret_note("expected an expression here");
                if matches!(other, TokenKind::Eq) {
                    d = d.note("`=` is assignment; use `==` to compare");
                }
                d.emit(self);
                Err(Bail)
            }
        }
    }

    /// `if c { .. }`, `if c { .. } else { .. }`, `if c { .. } else if ..`.
    fn if_expr(&mut self) -> PResult<Expr> {
        let lo = self.peek_span();
        self.advance(); // `if`
        let cond = self.expr()?;
        let then_block = self.block()?;
        let mut span = lo.merge(then_block.span);
        let else_block = if self.eat(&TokenKind::Else) {
            if self.check(&TokenKind::If) {
                // `else if` -- wrap the nested `if` in a synthetic block so the
                // AST stays uniform.
                let nested = self.if_expr()?;
                let nspan = nested.span;
                span = lo.merge(nspan);
                Some(Block {
                    stmts: Vec::new(),
                    tail: Some(Box::new(nested)),
                    span: nspan,
                })
            } else {
                let b = self.block()?;
                span = lo.merge(b.span);
                Some(b)
            }
        } else {
            None
        };
        Ok(Expr::new(
            ExprKind::If {
                cond: Box::new(cond),
                then_block,
                else_block,
            },
            span,
        ))
    }
}

/// Either a statement or a block's trailing value expression.
///
/// Both payloads are boxed to keep the enum small; `Stmt` is several hundred
/// bytes and this value is returned up through every statement iteration.
enum StmtOrTail {
    Stmt(Box<Stmt>),
    Tail(Box<Expr>),
}

/// Block-like expressions can appear in statement position without a `;`.
fn is_block_like(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::If { .. } | ExprKind::Block(_))
}

enum Operator {
    Bin(BinOp),
    Logic(LogicOp),
}

/// Binding power table. Higher binds tighter. All left-associative.
///
/// ```text
/// 1  ||
/// 2  &&
/// 3  ==  !=  <  <=  >  >=
/// 4  +  -  +.  -.  ++
/// 5  *  /  %  *.  /.
/// ```
fn binop_of(k: &TokenKind) -> Option<(u8, Operator)> {
    use Operator::{Bin, Logic};
    Some(match k {
        TokenKind::PipePipe => (1, Logic(LogicOp::Or)),
        TokenKind::AmpAmp => (2, Logic(LogicOp::And)),

        TokenKind::EqEq => (3, Bin(BinOp::Eq)),
        TokenKind::BangEq => (3, Bin(BinOp::Ne)),
        TokenKind::Lt => (3, Bin(BinOp::Lt)),
        TokenKind::LtEq => (3, Bin(BinOp::Le)),
        TokenKind::Gt => (3, Bin(BinOp::Gt)),
        TokenKind::GtEq => (3, Bin(BinOp::Ge)),

        TokenKind::Plus => (4, Bin(BinOp::Add)),
        TokenKind::Minus => (4, Bin(BinOp::Sub)),
        TokenKind::PlusDot => (4, Bin(BinOp::FAdd)),
        TokenKind::MinusDot => (4, Bin(BinOp::FSub)),
        TokenKind::PlusPlus => (4, Bin(BinOp::Concat)),

        TokenKind::Star => (5, Bin(BinOp::Mul)),
        TokenKind::Slash => (5, Bin(BinOp::Div)),
        TokenKind::Percent => (5, Bin(BinOp::Mod)),
        TokenKind::StarDot => (5, Bin(BinOp::FMul)),
        TokenKind::SlashDot => (5, Bin(BinOp::FDiv)),

        _ => return None,
    })
}

/// Builder that defers pushing a diagnostic until `emit`, so `&self` methods
/// can construct one without needing `&mut self`.
struct PendingDiag {
    diag: Diagnostic,
}

impl PendingDiag {
    fn with_caret_note(mut self, n: impl Into<String>) -> Self {
        self.diag = self.diag.with_caret_note(n);
        self
    }
    fn label(mut self, span: Span, n: impl Into<String>) -> Self {
        self.diag = self.diag.with_label(span, n);
        self
    }
    fn note(mut self, n: impl Into<String>) -> Self {
        self.diag = self.diag.with_note(n);
        self
    }
    fn emit(self, p: &mut Parser) {
        p.push_error(self.diag);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse, assert no diagnostics, return the s-expression form.
    fn ok(src: &str) -> String {
        let (p, errs) = parse(src);
        assert!(
            errs.is_empty(),
            "unexpected errors for {src:?}: {:?}",
            errs.iter().map(|e| e.message.clone()).collect::<Vec<_>>()
        );
        sexpr_program(&p)
    }

    /// Parse a single expression (wrapped in a statement) and return its sexpr.
    fn expr_of(src: &str) -> String {
        let out = ok(&format!("{src};"));
        out.strip_prefix("(expr ")
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(&out)
            .to_string()
    }

    fn errs(src: &str) -> Vec<String> {
        let (_, e) = parse(src);
        e.into_iter().map(|d| d.message).collect()
    }

    // ---- precedence and associativity -----------------------------------

    #[test]
    fn multiplicative_binds_tighter_than_additive() {
        assert_eq!(expr_of("1 + 2 * 3"), "(+ 1 (* 2 3))");
        assert_eq!(expr_of("1 * 2 + 3"), "(+ (* 1 2) 3)");
        assert_eq!(expr_of("1 - 2 % 3"), "(- 1 (% 2 3))");
    }

    #[test]
    fn arithmetic_is_left_associative() {
        assert_eq!(expr_of("1 - 2 - 3"), "(- (- 1 2) 3)");
        assert_eq!(expr_of("1 / 2 / 3"), "(/ (/ 1 2) 3)");
        assert_eq!(expr_of("1 + 2 + 3 + 4"), "(+ (+ (+ 1 2) 3) 4)");
    }

    #[test]
    fn float_operators_have_the_same_shape_as_int_ones() {
        assert_eq!(expr_of("1.0 +. 2.0 *. 3.0"), "(+. 1.0 (*. 2.0 3.0))");
        assert_eq!(expr_of("1.0 -. 2.0 -. 3.0"), "(-. (-. 1.0 2.0) 3.0)");
    }

    #[test]
    fn comparison_is_looser_than_arithmetic() {
        assert_eq!(expr_of("1 + 2 < 3 * 4"), "(< (+ 1 2) (* 3 4))");
        assert_eq!(expr_of("a ++ b == c"), "(== (++ a b) c)");
    }

    #[test]
    fn logical_and_binds_tighter_than_or() {
        assert_eq!(expr_of("a || b && c"), "(|| a (&& b c))");
        assert_eq!(expr_of("a && b || c"), "(|| (&& a b) c)");
    }

    #[test]
    fn comparison_binds_tighter_than_logic() {
        assert_eq!(expr_of("a < b && c > d"), "(&& (< a b) (> c d))");
    }

    #[test]
    fn full_precedence_ladder_in_one_expression() {
        assert_eq!(
            expr_of("a || b && c == d + e * f"),
            "(|| a (&& b (== c (+ d (* e f)))))"
        );
    }

    #[test]
    fn parentheses_override_precedence() {
        assert_eq!(expr_of("(1 + 2) * 3"), "(* (+ 1 2) 3)");
    }

    #[test]
    fn unary_binds_tighter_than_binary_but_looser_than_postfix() {
        assert_eq!(expr_of("-1 + 2"), "(+ (- 1) 2)");
        assert_eq!(expr_of("-a * b"), "(* (- a) b)");
        assert_eq!(expr_of("!a && b"), "(&& (! a) b)");
        assert_eq!(expr_of("- -. 1.0"), "(- (-. 1.0))");
        // `-f(x)` negates the *result* of the call.
        assert_eq!(expr_of("-f(x)"), "(- (call f x))");
    }

    #[test]
    fn postfix_chains_left_to_right() {
        assert_eq!(expr_of("f(a)(b)"), "(call (call f a) b)");
        assert_eq!(expr_of("m[0][1]"), "(index (index m 0) 1)");
        assert_eq!(expr_of("f(a)[0](b)"), "(call (index (call f a) 0) b)");
        assert_eq!(expr_of("f()"), "(call f)");
    }

    // ---- literals and compound expressions ------------------------------

    #[test]
    fn literals() {
        assert_eq!(expr_of("42"), "42");
        assert_eq!(expr_of("1.5"), "1.5");
        assert_eq!(expr_of("true"), "true");
        assert_eq!(expr_of("false"), "false");
        assert_eq!(expr_of("()"), "unit");
        assert_eq!(expr_of(r#""hi""#), r#""hi""#);
    }

    #[test]
    fn array_literals_allow_a_trailing_comma() {
        assert_eq!(expr_of("[]"), "(array )");
        assert_eq!(expr_of("[1, 2, 3]"), "(array 1 2 3)");
        assert_eq!(expr_of("[1, 2,]"), "(array 1 2)");
    }

    #[test]
    fn call_arguments_allow_a_trailing_comma() {
        assert_eq!(expr_of("f(1, 2,)"), "(call f 1 2)");
    }

    #[test]
    fn lambda_literals() {
        assert_eq!(expr_of("fn(x) { x }"), "(fn [x] (block (tail x)))");
        assert_eq!(
            expr_of("fn(x, y) { x + y }"),
            "(fn [x y] (block (tail (+ x y))))"
        );
        assert_eq!(expr_of("fn() { }"), "(fn [] (block ))");
    }

    #[test]
    fn lambda_with_annotations_parses() {
        // Annotations do not change the sexpr shape, but must be accepted.
        assert_eq!(
            expr_of("fn(x: int, y: [bool]) -> int { x }"),
            "(fn [x y] (block (tail x)))"
        );
        assert_eq!(
            expr_of("fn(f: fn(int) -> int) -> () { }"),
            "(fn [f] (block ))"
        );
    }

    #[test]
    fn if_expression_with_and_without_else() {
        assert_eq!(
            expr_of("if a { 1 } else { 2 }"),
            "(if a (block (tail 1)) (block (tail 2)))"
        );
        assert_eq!(expr_of("if a { 1 }"), "(if a (block (tail 1)))");
    }

    #[test]
    fn else_if_chains_nest_in_a_synthetic_block() {
        assert_eq!(
            expr_of("if a { 1 } else if b { 2 } else { 3 }"),
            "(if a (block (tail 1)) (block (tail (if b (block (tail 2)) (block (tail 3))))))"
        );
    }

    // ---- statements ------------------------------------------------------

    #[test]
    fn let_bindings() {
        assert_eq!(ok("let x = 1;"), "(let x 1)");
        assert_eq!(ok("let x: int = 1;"), "(let x 1)");
        assert_eq!(ok("let f: fn(int) -> bool = g;"), "(let f g)");
    }

    #[test]
    fn fn_declaration_desugars_to_a_recursive_let() {
        assert_eq!(
            ok("fn id(x) { x }"),
            "(letrec id (fn [x] (block (tail x))))"
        );
        // ...whereas `let` bound to a lambda is *not* recursive.
        assert_eq!(
            ok("let id = fn(x) { x };"),
            "(let id (fn [x] (block (tail x))))"
        );
    }

    #[test]
    fn assignment_statements() {
        assert_eq!(ok("x = 1;"), "(set x 1)");
        assert_eq!(ok("a[i] = 1;"), "(setindex a i 1)");
        assert_eq!(ok("a[i][j] = 1;"), "(setindex (index a i) j 1)");
    }

    #[test]
    fn while_and_return() {
        assert_eq!(
            ok("while i < n { i = i + 1; }"),
            "(while (< i n) (block (set i (+ i 1))))"
        );
        assert_eq!(
            ok("fn f() { return; }"),
            "(letrec f (fn [] (block (return))))"
        );
        assert_eq!(
            ok("fn f() { return 1; }"),
            "(letrec f (fn [] (block (return 1))))"
        );
    }

    #[test]
    fn block_tail_versus_statement() {
        // With `;` the value is discarded; without, it is the block's value.
        assert_eq!(expr_of("{ 1; }"), "(block (expr 1))");
        assert_eq!(expr_of("{ 1 }"), "(block (tail 1))");
        assert_eq!(expr_of("{ let x = 1; x }"), "(block (let x 1) (tail x))");
        assert_eq!(expr_of("{ }"), "(block )");
    }

    #[test]
    fn block_like_expressions_need_no_semicolon_in_statement_position() {
        // `if` used for effect, followed by another statement.
        assert_eq!(
            ok("if a { b; } let x = 1;"),
            "(expr (if a (block (expr b)))) (let x 1)"
        );
        assert_eq!(
            ok("{ a; } { b; }"),
            "(expr (block (expr a))) (expr (block (expr b)))"
        );
    }

    #[test]
    fn stray_semicolons_are_ignored() {
        assert_eq!(ok(";;let x = 1;;"), "(let x 1)");
    }

    #[test]
    fn empty_program_parses() {
        assert_eq!(ok(""), "");
        assert_eq!(ok("  // just a comment\n"), "");
    }

    #[test]
    fn trailing_expression_at_file_scope_is_a_statement() {
        assert_eq!(ok("print(1)"), "(expr (call print 1))");
    }

    #[test]
    fn a_realistic_program_parses() {
        let src = r#"
            fn fib(n) {
                if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
            }
            let counter = fn(start) {
                let n = start;
                fn(step) { n = n + step; n }
            };
            let xs = [1, 2, 3];
            let i = 0;
            while i < len(xs) {
                print(xs[i]);
                i = i + 1;
            }
            print(fib(10));
        "#;
        let (p, errs) = parse(src);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(p.stmts.len(), 6);
    }

    // ---- diagnostics -----------------------------------------------------

    #[test]
    fn missing_semicolon_is_reported_with_a_useful_message() {
        let e = errs("let x = 1");
        assert_eq!(e.len(), 1);
        assert!(e[0].contains("expected `;`"), "{e:?}");
    }

    #[test]
    fn missing_expression_is_reported() {
        let e = errs("let x = ;");
        assert_eq!(e.len(), 1);
        assert!(e[0].contains("expected an expression"), "{e:?}");
    }

    #[test]
    fn assignment_in_expression_position_suggests_eqeq() {
        let (_, d) = parse("let x = = 1;");
        assert!(d[0].notes.iter().any(|n| n.contains("`==`")), "{:?}", d[0]);
    }

    #[test]
    fn invalid_assignment_target_is_rejected() {
        let (_, d) = parse("f(x) = 1;");
        assert!(
            d[0].message.contains("invalid assignment target"),
            "{:?}",
            d[0].message
        );
        assert!(d[0].notes.iter().any(|n| n.contains("a[i] = e;")));
    }

    #[test]
    fn unclosed_block_points_at_the_opening_brace() {
        let (_, d) = parse("fn f() { let x = 1;");
        assert!(
            d[0].message.contains("unclosed block"),
            "{:?}",
            d[0].message
        );
        assert!(!d[0].labels.is_empty());
    }

    #[test]
    fn bad_type_annotation_lists_the_valid_forms() {
        let (_, d) = parse("let x: 3 = 1;");
        assert!(
            d[0].message.contains("expected a type"),
            "{:?}",
            d[0].message
        );
        assert!(d[0].notes[0].contains("fn(..) -> T"));
    }

    #[test]
    fn recovery_reports_several_independent_errors() {
        // Three separate bad statements; all three should be reported, and the
        // good statement between them should still parse.
        let (p, d) = parse("let a = ;\nlet b = 2;\nlet = 3;\nlet d = 4;\nlet e = *;");
        assert!(d.len() >= 3, "only got {:?}", d);
        let text = sexpr_program(&p);
        assert!(text.contains("(let b 2)"), "{text}");
        assert!(text.contains("(let d 4)"), "{text}");
    }

    #[test]
    fn error_count_is_capped() {
        let src = "let = ;\n".repeat(200);
        let (_, d) = parse(&src);
        assert!(d.len() <= MAX_ERRORS, "{} errors", d.len());
    }

    #[test]
    fn lex_and_parse_errors_are_reported_together() {
        let (_, d) = parse("let x = 1 # 2;\nlet y = ;");
        let msgs: Vec<_> = d.iter().map(|x| x.message.clone()).collect();
        assert!(
            msgs.iter().any(|m| m.contains("unexpected character")),
            "{msgs:?}"
        );
        assert!(
            msgs.iter().any(|m| m.contains("expected an expression")),
            "{msgs:?}"
        );
    }

    #[test]
    fn diagnostics_carry_spans_inside_the_source() {
        let src = "let x = 1\nlet y = 2;";
        let (_, d) = parse(src);
        for diag in &d {
            assert!(
                diag.span.hi as usize <= src.len(),
                "span {:?} out of range",
                diag.span
            );
            assert!(diag.span.lo <= diag.span.hi);
        }
    }

    // ---- totality --------------------------------------------------------

    #[test]
    fn never_panics_on_truncated_prefixes_of_a_valid_program() {
        // Every prefix of a real program is fed in; the parser must terminate
        // and must not panic, however mangled the input.
        let src = r#"fn fib(n) { if n < 2 { n } else { fib(n-1) + fib(n-2) } } print(fib(10));"#;
        for i in 0..=src.len() {
            if !src.is_char_boundary(i) {
                continue;
            }
            let _ = parse(&src[..i]);
        }
    }

    #[test]
    fn never_panics_on_pathological_token_soup() {
        let fragments = [
            "", "(", ")", "{", "}", "[", "]", "let", "fn", "if", "else", "while", "return", "=",
            "==", ";", ",", ":", "->", "+", "*", "!", "1", "x", "\"s\"", "&", "#",
        ];
        // Deterministic pseudo-random soup: a small LCG over the fragment list.
        let mut state: u64 = 0x2545F4914F6CDD1D;
        for _ in 0..3000 {
            let mut src = String::new();
            let n = (state >> 33) % 12 + 1;
            for _ in 0..n {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                src.push_str(fragments[((state >> 33) as usize) % fragments.len()]);
                src.push(' ');
            }
            let _ = parse(&src);
        }
    }

    #[test]
    fn nesting_well_within_the_limit_is_accepted() {
        for (open, close) in [("(", ")"), ("[", "]")] {
            let src = format!("let x = {}1{};", open.repeat(40), close.repeat(40));
            let (_, d) = parse(&src);
            assert!(d.is_empty(), "{open} nesting: {d:?}");
        }
        let src = format!("let x = {}1{};", "{".repeat(20), "}".repeat(20));
        let (_, d) = parse(&src);
        assert!(d.is_empty(), "brace nesting: {d:?}");
    }

    #[test]
    fn pathological_nesting_yields_one_diagnostic_not_a_stack_overflow() {
        // A recursive-descent parser maps nesting onto stack depth, so
        // unbounded input must be rejected deliberately rather than aborting
        // the process. This test is the regression guard for that: before the
        // depth limit existed it killed the test runner outright.
        for open in ["(", "[", "{"] {
            let src = format!("let x = {}1;", open.repeat(50_000));
            let (_, d) = parse(&src);
            assert_eq!(
                d.len(),
                1,
                "{open} gave {:?}",
                d.iter().map(|x| x.message.clone()).collect::<Vec<_>>()
            );
            assert!(
                d[0].message.contains("nests too deeply"),
                "{:?}",
                d[0].message
            );
        }
        // Deeply nested *types* go through a separate recursion and need the
        // same guard.
        let src = format!("let x: {}int = y;", "[".repeat(50_000));
        let (_, d) = parse(&src);
        assert!(
            d.iter().any(|x| x.message.contains("nests too deeply")),
            "{d:?}"
        );
    }

    #[test]
    fn depth_is_restored_after_recovery() {
        // A rejected deep expression must not shrink the depth budget for the
        // statements after it. Parsing stops at the fatal error, so this is
        // checked the other way round: a deep-but-legal expression after a
        // *recoverable* error still parses.
        let src = format!("let a = ;\nlet b = {}2{};", "(".repeat(40), ")".repeat(40));
        let (p, _) = parse(&src);
        let text = sexpr_program(&p);
        assert!(text.contains("(let b 2)"), "{text}");
    }

    #[test]
    fn sync_does_not_swallow_the_file_when_brackets_are_unbalanced() {
        // `sync` tracks bracket depth, which an unbalanced prefix would leave
        // permanently positive. `let`/`while`/`return` are therefore treated as
        // boundaries at any depth.
        let (p, d) = parse("let a = f(1, 2;\nlet b = 2;\nlet c = 3;");
        assert!(!d.is_empty());
        let text = sexpr_program(&p);
        assert!(text.contains("(let b 2)"), "{text}");
        assert!(text.contains("(let c 3)"), "{text}");
    }
}
