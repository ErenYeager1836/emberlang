//! Type inference: Algorithm W over the AST, with let-polymorphism.
//!
//! The mechanics (union-find, levels, the occurs check) live in
//! [`crate::types`]; this module is the traversal, the environment, and the
//! diagnostics.
//!
//! # What makes this a real HM implementation
//!
//! * **Generalisation and instantiation.** A `let` right-hand side is inferred
//!   one level deeper; on the way out, variables created at that deeper level
//!   are quantified into a [`Scheme`]. Each *use* of the binding instantiates
//!   the scheme with fresh variables, which is what lets `let id = fn(x) { x };`
//!   be applied to an `int` and to a `bool` in the same program.
//!
//! * **The value restriction.** Only syntactic values (literals, variables,
//!   lambdas -- see [`crate::ast::is_syntactic_value`]) are generalised.
//!   emberlang has mutable arrays, so generalising an arbitrary expression
//!   would be unsound: `let r = [none_yet];` generalised to `forall 'a. ['a]`
//!   could be written at `int` and read at `bool`. Non-values get a monotype.
//!
//! * **Monomorphic recursion.** `fn f(..)` puts `f` in scope at a fresh
//!   *monotype* while checking its own body, then generalises. Polymorphic
//!   recursion is undecidable without annotations and is not supported.
//!
//! * **Rigid annotation variables.** A type variable written in an annotation
//!   (`fn(x: a) -> a`) is created at its binding's own level, so nothing
//!   *inside* the initialiser can generalise it, and after checking,
//!   [`Checker::check_rigid_escape`] verifies it was not forced to a concrete
//!   type and was not merged with a sibling. That is what makes
//!   `let f: fn(a) -> a = fn(x) { x + 1 };` an error rather than a silently
//!   narrowed signature.
//!
//! # Error recovery
//!
//! A failed unification reports a diagnostic and yields a *fresh type
//! variable* for the offending expression. Because a fresh variable unifies
//! with anything, the rest of the program still gets checked and one mistake
//! produces one error instead of a cascade.

use crate::ast::*;
use crate::diag::{Diagnostic, Phase};
use crate::span::Span;
use crate::types::{Scheme, Type, TypeNamer, TypeStore, TypeVarId, UnifyError};
use std::collections::HashMap;

/// Stop after this many type errors.
const MAX_ERRORS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindKind {
    Let,
    /// A `fn name(..)` declaration: immutable, so a function's reference to
    /// itself can never go stale.
    Func,
    Param,
    Builtin,
}

#[derive(Clone, Debug)]
struct Binding {
    scheme: Scheme,
    span: Span,
    kind: BindKind,
}

/// The result of a successful check.
#[derive(Debug)]
pub struct TypeInfo {
    pub store: TypeStore,
    /// Top-level bindings in declaration order, for the REPL's `:type` output
    /// and for `--dump types`.
    pub top_level: Vec<(String, Scheme)>,
}

impl TypeInfo {
    /// Render a top-level binding's scheme.
    pub fn show(&self, name: &str) -> Option<String> {
        self.top_level
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, s)| TypeNamer::new().show_scheme(&self.store, s))
    }
}

#[derive(Clone)]
pub struct Checker {
    store: TypeStore,
    scopes: Vec<HashMap<String, Binding>>,
    errors: Vec<Diagnostic>,
    /// Return type of each enclosing function, innermost last. Empty at file
    /// scope, which is how a stray `return` is detected.
    returns: Vec<Type>,
    /// Whether a file-scope name may be bound twice. Off for files; the REPL
    /// turns it on, where redefinition is the point.
    allow_redefinition: bool,
}

/// Type-check a program.
pub fn check(program: &Program) -> Result<TypeInfo, Vec<Diagnostic>> {
    let mut c = Checker::new();
    c.check_program(program)
}

impl Default for Checker {
    fn default() -> Self {
        Self::new()
    }
}

impl Checker {
    pub fn new() -> Self {
        let mut c = Checker {
            store: TypeStore::new(),
            scopes: vec![HashMap::new()],
            errors: Vec::new(),
            returns: Vec::new(),
            allow_redefinition: false,
        };
        c.install_builtins();
        c
    }

    /// The built-in environment.
    ///
    /// `print`, `len`, `push` and `array_new` are genuinely polymorphic. They
    /// are the only source of polymorphism the runtime has to cope with, and
    /// it copes because values are tagged -- see `vm`.
    fn install_builtins(&mut self) {
        // Each builtin's quantified variables are created at a deeper level so
        // `generalize` picks them up, exactly as a user-written `let` would.
        self.store.enter_level();
        let a = self.store.fresh();
        self.store.exit_level();

        let builtins: Vec<(&str, Type)> = vec![
            // forall 'a. fn('a) -> ()
            ("print", Type::func(vec![a.clone()], Type::Unit)),
            // forall 'a. fn(['a]) -> int
            ("len", Type::func(vec![Type::array(a.clone())], Type::Int)),
            // forall 'a. fn(['a], 'a) -> ()
            (
                "push",
                Type::func(vec![Type::array(a.clone()), a.clone()], Type::Unit),
            ),
            // forall 'a. fn(int, 'a) -> ['a]
            (
                "array_new",
                Type::func(vec![Type::Int, a.clone()], Type::array(a.clone())),
            ),
            ("str_int", Type::func(vec![Type::Int], Type::Str)),
            ("str_float", Type::func(vec![Type::Float], Type::Str)),
            ("to_float", Type::func(vec![Type::Int], Type::Float)),
            ("to_int", Type::func(vec![Type::Float], Type::Int)),
        ];

        for (name, ty) in builtins {
            let scheme = self.store.generalize(&ty);
            self.scopes[0].insert(
                name.to_string(),
                Binding {
                    scheme,
                    span: Span::dummy(),
                    kind: BindKind::Builtin,
                },
            );
        }
    }

    /// Check `program` against the environment built up so far, keeping every
    /// binding it introduces, and return the `name : type` of each top-level
    /// `let`.
    ///
    /// This is the REPL's entry point. On error the checker is left in an
    /// unspecified state, so a caller that wants all-or-nothing behaviour must
    /// clone first and restore on `Err` (`Checker` is `Clone` for that reason).
    pub fn check_incremental(
        &mut self,
        program: &Program,
    ) -> Result<Vec<(String, String)>, Vec<Diagnostic>> {
        self.errors.clear();
        for stmt in &program.stmts {
            self.infer_stmt(stmt);
            if self.errors.len() >= MAX_ERRORS {
                break;
            }
        }
        if !self.errors.is_empty() {
            return Err(std::mem::take(&mut self.errors));
        }
        let mut defined = Vec::new();
        for stmt in &program.stmts {
            if let StmtKind::Let { name, .. } = &stmt.kind {
                if let Some(shown) = self.show_global(&name.name) {
                    defined.push((name.name.clone(), shown));
                }
            }
        }
        Ok(defined)
    }

    /// The type scheme of a file-scope name, rendered.
    pub fn show_global(&self, name: &str) -> Option<String> {
        let b = self.scopes[0].get(name)?;
        Some(TypeNamer::new().show_scheme(&self.store, &b.scheme))
    }

    /// Permit rebinding a file-scope name (for the REPL).
    pub fn set_allow_redefinition(&mut self, on: bool) {
        self.allow_redefinition = on;
    }

    /// Names of the built-in functions, in a stable order. Shared with the
    /// lowering phase and the REPL.
    pub fn builtin_names() -> &'static [&'static str] {
        &[
            "print",
            "len",
            "push",
            "array_new",
            "str_int",
            "str_float",
            "to_float",
            "to_int",
        ]
    }

    fn check_program(&mut self, program: &Program) -> Result<TypeInfo, Vec<Diagnostic>> {
        for stmt in &program.stmts {
            self.infer_stmt(stmt);
            if self.errors.len() >= MAX_ERRORS {
                break;
            }
        }
        if self.errors.is_empty() {
            let mut top_level = Vec::new();
            for (name, b) in self.scopes[0].iter() {
                if b.kind != BindKind::Builtin {
                    top_level.push((name.clone(), b.scheme.clone()));
                }
            }
            top_level.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(TypeInfo {
                store: std::mem::take(&mut self.store),
                top_level,
            })
        } else {
            Err(std::mem::take(&mut self.errors))
        }
    }

    // ---- environment -----------------------------------------------------

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn define(&mut self, name: &str, scheme: Scheme, span: Span, kind: BindKind) {
        self.scopes
            .last_mut()
            .expect("at least one scope")
            .insert(name.to_string(), Binding { scheme, span, kind });
    }

    fn lookup(&self, name: &str) -> Option<&Binding> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    /// Every name currently visible, for "did you mean" suggestions.
    fn visible_names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = Vec::new();
        for scope in &self.scopes {
            for k in scope.keys() {
                v.push(k.as_str());
            }
        }
        v
    }

    // ---- diagnostics -----------------------------------------------------

    fn emit(&mut self, d: Diagnostic) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(d);
        }
    }

    fn err(&mut self, span: Span, msg: impl Into<String>) -> Diagnostic {
        Diagnostic::new(Phase::Type, span, msg)
    }

    /// Unify, reporting a mismatch against `span` with `role` describing what
    /// the expression was being used as. Returns whether it succeeded.
    fn unify_at(&mut self, expected: &Type, found: &Type, span: Span, role: &str) -> bool {
        match self.store.unify(expected, found) {
            Ok(()) => true,
            Err(e) => {
                let d = self.describe_unify_error(&e, expected, found, span, role);
                self.emit(d);
                false
            }
        }
    }

    fn describe_unify_error(
        &mut self,
        e: &UnifyError,
        expected: &Type,
        found: &Type,
        span: Span,
        role: &str,
    ) -> Diagnostic {
        let mut namer = TypeNamer::new();
        match e {
            UnifyError::Occurs { .. } => {
                let shown = namer.show(&self.store, found);
                Diagnostic::new(Phase::Type, span, "this expression has an infinite type")
                    .with_caret_note(format!("would have to satisfy `{shown}`"))
                    .with_note(
                        "a type cannot contain itself; this usually means a value is being \
                         applied to itself, or a recursive function is missing a base case",
                    )
            }
            UnifyError::Arity {
                expected: ae,
                found: af,
            } => Diagnostic::new(
                Phase::Type,
                span,
                format!("function takes {ae} argument(s) but {af} were supplied"),
            )
            .with_caret_note(format!("expected {ae}, found {af}")),
            UnifyError::Mismatch { .. } => {
                // Show the *whole* expected/found types, not just the clashing
                // heads: "expected fn(int) -> int, found fn(int) -> bool" is
                // far more useful than "expected int, found bool".
                let exp = namer.show(&self.store, expected);
                let fnd = namer.show(&self.store, found);
                Diagnostic::new(Phase::Type, span, format!("type mismatch in {role}"))
                    .with_caret_note(format!("expected `{exp}`, found `{fnd}`"))
            }
        }
    }

    // ---- type annotations ------------------------------------------------

    /// Elaborate a syntactic annotation into a [`Type`].
    ///
    /// Lowercase names that are not primitives become *rigid* variables
    /// created at level 0, shared across one signature via `rigids`.
    fn elaborate(&mut self, te: &TypeExpr, rigids: &mut Vec<(String, TypeVarId)>) -> Type {
        match te {
            TypeExpr::Name(name, span) => match name.as_str() {
                "int" => Type::Int,
                "float" => Type::Float,
                "bool" => Type::Bool,
                "string" => Type::Str,
                "unit" => Type::Unit,
                other => {
                    if other.starts_with(|c: char| c.is_uppercase()) {
                        let d = self
                            .err(*span, format!("unknown type `{other}`"))
                            .with_caret_note("not a known type")
                            .with_note(
                                "types are `int`, `float`, `bool`, `string`, `()`, `[T]` or \
                                 `fn(..) -> T`; a lowercase name is a type variable",
                            );
                        self.emit(d);
                        return self.store.fresh();
                    }
                    if let Some((_, id)) = rigids.iter().find(|(n, _)| n == other) {
                        return Type::Var(*id);
                    }
                    // Rigid at the current level: generalisable by the binding
                    // this annotation belongs to, but not by anything nested
                    // inside it. See the comment in `infer_let`.
                    let t = self.store.fresh_at(self.store.level());
                    if let Type::Var(id) = t {
                        rigids.push((other.to_string(), id));
                    }
                    t
                }
            },
            TypeExpr::Array(inner, _) => Type::array(self.elaborate(inner, rigids)),
            TypeExpr::Fn(params, ret, _) => {
                let ps: Vec<Type> = params.iter().map(|p| self.elaborate(p, rigids)).collect();
                let r = self.elaborate(ret, rigids);
                Type::func(ps, r)
            }
        }
    }

    /// After checking an annotated binding, verify each rigid variable is
    /// still abstract.
    ///
    /// Two ways an annotation can be a lie:
    ///
    /// 1. The implementation forced the variable to a concrete type -- the
    ///    signature claims `forall 'a` but the body only works for `int`.
    /// 2. Two distinct annotation variables were unified with each other --
    ///    the signature claims `fn('a, 'b) -> 'a` but the body requires
    ///    `'a = 'b`.
    fn check_rigid_escape(&mut self, rigids: &[(String, TypeVarId)], span: Span) {
        let mut seen: Vec<(String, Type)> = Vec::new();
        for (name, id) in rigids {
            let resolved = self.store.shallow(&Type::Var(*id));
            match &resolved {
                Type::Var(other_id) => {
                    if let Some((prev, _)) = seen
                        .iter()
                        .find(|(_, t)| matches!(t, Type::Var(o) if o == other_id))
                    {
                        let d = self
                            .err(
                                span,
                                format!(
                                    "annotation is more general than the implementation: \
                                     type variables `{prev}` and `{name}` must be the same type"
                                ),
                            )
                            .with_caret_note("these two type variables were forced to be equal")
                            .with_note(
                                "the signature promises they are independent; either make the \
                                 implementation more general or write the same variable twice",
                            );
                        self.emit(d);
                        continue;
                    }
                    seen.push((name.clone(), resolved));
                }
                concrete => {
                    let shown = TypeNamer::new().show(&self.store, concrete);
                    let d = self
                        .err(
                            span,
                            format!(
                                "annotation is more general than the implementation: \
                                 type variable `{name}` was forced to `{shown}`"
                            ),
                        )
                        .with_caret_note(format!(
                            "`{name}` is not actually generic: it is `{shown}`"
                        ))
                        .with_note(format!(
                            "either widen the implementation, or write `{shown}` in the annotation"
                        ));
                    self.emit(d);
                }
            }
        }
    }

    // ---- statements ------------------------------------------------------

    fn infer_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Let {
                name,
                ty,
                init,
                recursive,
            } => self.infer_let(name, ty.as_ref(), init, *recursive, stmt.span),

            StmtKind::Assign { name, value } => {
                let vt = self.infer_expr(value);
                let Some(b) = self.lookup(&name.name).cloned() else {
                    let d = self.unknown_variable(&name.name, name.span);
                    self.emit(d);
                    return;
                };
                if b.kind == BindKind::Builtin {
                    let d = self
                        .err(
                            name.span,
                            format!("cannot assign to the built-in function `{}`", name.name),
                        )
                        .with_caret_note("built-ins are immutable");
                    self.emit(d);
                    return;
                }
                if b.kind == BindKind::Func {
                    let d = self
                        .err(
                            name.span,
                            format!("cannot assign to the function `{}`", name.name),
                        )
                        .with_caret_note("`fn` declarations are immutable")
                        .with_label(b.span, "declared here")
                        .with_note("bind a closure with `let` if you need to reassign it");
                    self.emit(d);
                    return;
                }
                if b.scheme.is_polymorphic() {
                    // Assigning to a generalised binding would let one write it
                    // at one instantiation and read it at another.
                    let shown = TypeNamer::new().show_scheme(&self.store, &b.scheme);
                    let d = self
                        .err(
                            name.span,
                            format!("cannot assign to `{}`: it is polymorphic", name.name),
                        )
                        .with_caret_note(format!("has the polymorphic type `{shown}`"))
                        .with_label(b.span, "bound here")
                        .with_note(
                            "add a type annotation to make the binding monomorphic if you need \
                             to reassign it",
                        );
                    self.emit(d);
                    return;
                }
                self.unify_at(&b.scheme.ty, &vt, value.span, "assignment");
            }

            StmtKind::SetIndex {
                array,
                index,
                value,
            } => {
                let at = self.infer_expr(array);
                let it = self.infer_expr(index);
                let vt = self.infer_expr(value);
                let elem = self.store.fresh();
                self.unify_at(
                    &Type::array(elem.clone()),
                    &at,
                    array.span,
                    "indexed assignment",
                );
                self.unify_at(&Type::Int, &it, index.span, "array index");
                self.unify_at(&elem, &vt, value.span, "assigned element");
            }

            StmtKind::While { cond, body } => {
                let ct = self.infer_expr(cond);
                self.unify_at(&Type::Bool, &ct, cond.span, "`while` condition");
                let bt = self.infer_block(body);
                if !block_diverges(body) {
                    self.unify_at(&Type::Unit, &bt, body.span, "`while` body");
                }
            }

            StmtKind::Return(value) => {
                let vt = match value {
                    Some(e) => self.infer_expr(e),
                    None => Type::Unit,
                };
                let span = value.as_ref().map(|e| e.span).unwrap_or(stmt.span);
                match self.returns.last().cloned() {
                    Some(expected) => {
                        self.unify_at(&expected, &vt, span, "`return` value");
                    }
                    None => {
                        let d = self
                            .err(stmt.span, "`return` outside of a function")
                            .with_caret_note("nothing to return from here")
                            .with_note("file-scope statements are run for their effect");
                        self.emit(d);
                    }
                }
            }

            StmtKind::Expr(e) => {
                // The value is discarded, so any type is allowed.
                self.infer_expr(e);
            }
        }
    }

    fn infer_let(
        &mut self,
        name: &Ident,
        annotation: Option<&TypeExpr>,
        init: &Expr,
        recursive: bool,
        stmt_span: Span,
    ) {
        self.store.enter_level();

        // Elaborate the annotation *inside* the binding's level.
        //
        // This placement is what makes annotation variables behave correctly
        // in both directions. A rigid variable created at level L+1 (where L is
        // this binding's level):
        //
        //   * IS quantified when this binding generalises, since that happens
        //     at level L and L+1 > L -- so `let id: fn(a) -> a = ...` really is
        //     polymorphic at its use sites;
        //   * is NOT quantified by any `let` nested inside the initialiser,
        //     since those generalise at level L+1 or deeper.
        //
        // Creating them at level 0 instead (the obvious reading of "rigid")
        // makes the second property hold but silently breaks the first, so an
        // annotated identity function came out monomorphic.
        // File-scope bindings are unique: each gets one global slot, and a
        // second binding of the name would change what functions defined in
        // between see. Locals may shadow freely.
        if self.scopes.len() == 1 && !self.allow_redefinition {
            if let Some(prev) = self.scopes[0].get(&name.name) {
                if prev.kind != BindKind::Builtin {
                    let prev_span = prev.span;
                    let d = self
                        .err(
                            name.span,
                            format!("`{}` is already defined at file scope", name.name),
                        )
                        .with_caret_note("defined again here")
                        .with_label(prev_span, "first defined here")
                        .with_note(
                            "top-level names must be unique; pick another name, or shadow it \
                             inside a block `{ let .. }`",
                        );
                    self.emit(d);
                }
            }
        }

        let mut rigids = Vec::new();
        let declared = annotation.map(|te| self.elaborate(te, &mut rigids));

        // For a recursive binding, the name is in scope inside its own
        // initialiser at a *monotype*. Generalising it there would be
        // polymorphic recursion, which needs annotations to be decidable.
        let rec_var = if recursive {
            let v = self.store.fresh();
            self.define(
                &name.name,
                Scheme::mono(declared.clone().unwrap_or_else(|| v.clone())),
                name.span,
                BindKind::Func,
            );
            Some(v)
        } else {
            None
        };

        let mut inferred = self.infer_expr(init);

        if let Some(v) = &rec_var {
            self.unify_at(v, &inferred, init.span, format!("`{}`", name.name).as_str());
        }

        if let Some(d) = &declared {
            if self.unify_at(d, &inferred, init.span, "annotated binding") {
                // Prefer the annotation's shape when reporting later errors.
                inferred = d.clone();
            }
        }

        self.store.exit_level();

        if !rigids.is_empty() {
            self.check_rigid_escape(&rigids, stmt_span);
        }

        // The value restriction: only syntactic values are generalised.
        let scheme = if is_syntactic_value(init) {
            self.store.generalize(&inferred)
        } else {
            Scheme::mono(inferred)
        };
        let kind = if recursive {
            BindKind::Func
        } else {
            BindKind::Let
        };
        self.define(&name.name, scheme, name.span, kind);
    }

    fn infer_block(&mut self, b: &Block) -> Type {
        self.push_scope();
        for s in &b.stmts {
            self.infer_stmt(s);
        }
        let t = match &b.tail {
            Some(e) => self.infer_expr(e),
            None => Type::Unit,
        };
        self.pop_scope();
        t
    }

    // ---- expressions -----------------------------------------------------

    fn unknown_variable(&mut self, name: &str, span: Span) -> Diagnostic {
        let mut d = self
            .err(span, format!("cannot find `{name}` in this scope"))
            .with_caret_note("not found");
        if let Some(sug) = suggest(name, &self.visible_names()) {
            d = d.with_note(format!("did you mean `{sug}`?"));
        }
        d
    }

    fn infer_expr(&mut self, e: &Expr) -> Type {
        match &e.kind {
            ExprKind::Int(_) => Type::Int,
            ExprKind::Float(_) => Type::Float,
            ExprKind::Bool(_) => Type::Bool,
            ExprKind::Str(_) => Type::Str,
            ExprKind::Unit => Type::Unit,

            ExprKind::Var(name) => match self.lookup(name).cloned() {
                // Instantiation: each use gets its own copy of the scheme's
                // quantified variables.
                Some(b) => self.store.instantiate(&b.scheme),
                None => {
                    let d = self.unknown_variable(name, e.span);
                    self.emit(d);
                    self.store.fresh()
                }
            },

            ExprKind::Array(items) => {
                let elem = self.store.fresh();
                for (i, item) in items.iter().enumerate() {
                    let it = self.infer_expr(item);
                    if !self.unify_at(&elem, &it, item.span, "array element") && i > 0 {
                        // Point back at the element that fixed the type.
                        if let Some(d) = self.errors.last_mut() {
                            d.labels.push(crate::diag::Label {
                                span: items[0].span,
                                message: "the element type was fixed here".to_string(),
                            });
                        }
                    }
                }
                Type::array(elem)
            }

            ExprKind::Index { array, index } => {
                let at = self.infer_expr(array);
                let it = self.infer_expr(index);
                self.unify_at(&Type::Int, &it, index.span, "array index");
                let elem = self.store.fresh();
                match self.store.shallow(&at) {
                    Type::Array(inner) => (*inner).clone(),
                    Type::Var(_) => {
                        self.unify_at(&Type::array(elem.clone()), &at, array.span, "indexing");
                        elem
                    }
                    other => {
                        let shown = TypeNamer::new().show(&self.store, &other);
                        let d = self
                            .err(
                                array.span,
                                format!("cannot index a value of type `{shown}`"),
                            )
                            .with_caret_note("not an array")
                            .with_note("only arrays `[T]` support `a[i]`");
                        self.emit(d);
                        self.store.fresh()
                    }
                }
            }

            ExprKind::Unary { op, operand } => {
                let ot = self.infer_expr(operand);
                let want = match op {
                    UnOp::Neg => Type::Int,
                    UnOp::FNeg => Type::Float,
                    UnOp::Not => Type::Bool,
                };
                if !self.unify_at(&want, &ot, operand.span, "operand") {
                    if let Some(d) = self.errors.last_mut() {
                        d.notes
                            .push(format!("`{}` applies to `{}`", op.spelling(), want.head()));
                    }
                }
                want
            }

            ExprKind::Binary {
                op,
                lhs,
                rhs,
                op_span,
            } => self.infer_binary(*op, lhs, rhs, *op_span),

            ExprKind::Logical { lhs, rhs, .. } => {
                let lt = self.infer_expr(lhs);
                let rt = self.infer_expr(rhs);
                self.unify_at(&Type::Bool, &lt, lhs.span, "operand");
                self.unify_at(&Type::Bool, &rt, rhs.span, "operand");
                Type::Bool
            }

            ExprKind::Call { callee, args } => self.infer_call(e, callee, args),

            ExprKind::Lambda { params, ret, body } => self.infer_lambda(params, ret.as_ref(), body),

            ExprKind::If {
                cond,
                then_block,
                else_block,
            } => {
                let ct = self.infer_expr(cond);
                self.unify_at(&Type::Bool, &ct, cond.span, "`if` condition");
                let tt = self.infer_block(then_block);
                match else_block {
                    Some(eb) => {
                        let et = self.infer_block(eb);
                        // Branch divergence: a branch that always returns
                        // imposes no constraint on the `if`'s type.
                        let t_div = block_diverges(then_block);
                        let e_div = block_diverges(eb);
                        match (t_div, e_div) {
                            (true, true) => self.store.fresh(),
                            (true, false) => et,
                            (false, true) => tt,
                            (false, false) => {
                                if !self.unify_at(&tt, &et, eb.span, "`if` branches") {
                                    if let Some(d) = self.errors.last_mut() {
                                        d.labels.push(crate::diag::Label {
                                            span: then_block.span,
                                            message: "the `if` branch has the other type"
                                                .to_string(),
                                        });
                                        d.notes.push(
                                            "both branches of an `if` expression must have the \
                                             same type"
                                                .to_string(),
                                        );
                                    }
                                }
                                tt
                            }
                        }
                    }
                    None => {
                        if !block_diverges(then_block)
                            && !self.unify_at(&Type::Unit, &tt, then_block.span, "`if` branch")
                        {
                            if let Some(d) = self.errors.last_mut() {
                                d.notes.push(
                                    "an `if` with no `else` has type `()`, so its branch must \
                                     not produce a value -- add an `else`"
                                        .to_string(),
                                );
                            }
                        }
                        Type::Unit
                    }
                }
            }

            ExprKind::Block(b) => self.infer_block(b),
        }
    }

    fn infer_binary(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr, op_span: Span) -> Type {
        let lt = self.infer_expr(lhs);
        let rt = self.infer_expr(rhs);

        if op.is_comparison() {
            // Comparison is `forall 'a. fn('a, 'a) -> bool`: both sides must
            // agree, and the comparison itself is dispatched on the runtime
            // tag. See the README on polymorphic comparison.
            if !self.unify_at(&lt, &rt, rhs.span, "comparison") {
                if let Some(d) = self.errors.last_mut() {
                    d.labels.push(crate::diag::Label {
                        span: lhs.span,
                        message: "the left operand has the other type".to_string(),
                    });
                    d.notes.push(format!(
                        "`{}` compares two values of the *same* type",
                        op.spelling()
                    ));
                }
            }
            return Type::Bool;
        }

        let (operand, result) = match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                (Type::Int, Type::Int)
            }
            BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv => (Type::Float, Type::Float),
            BinOp::Concat => (Type::Str, Type::Str),
            _ => unreachable!("comparisons handled above"),
        };

        for (t, span) in [(&lt, lhs.span), (&rt, rhs.span)] {
            if !self.unify_at(&operand, t, span, "operand") {
                if let Some(d) = self.errors.last_mut() {
                    d.labels.push(crate::diag::Label {
                        span: op_span,
                        message: format!("`{}` operates on `{}`", op.spelling(), operand.head()),
                    });
                    // The single most common mistake, given the split operators.
                    if matches!(operand, Type::Int) && matches!(t, Type::Float) {
                        d.notes
                            .push(format!("for floats, use `{}.`", op.spelling()));
                    } else if matches!(operand, Type::Int) && matches!(t, Type::Str) {
                        d.notes.push("to join strings, use `++`".to_string());
                    }
                }
            }
        }
        result
    }

    fn infer_call(&mut self, call: &Expr, callee: &Expr, args: &[Expr]) -> Type {
        let ct = self.infer_expr(callee);
        let arg_info: Vec<(Type, Span)> =
            args.iter().map(|a| (self.infer_expr(a), a.span)).collect();

        match self.store.shallow(&ct) {
            Type::Fn(params, ret) => {
                if params.len() != args.len() {
                    let name = callee_name(callee);
                    let d = self
                        .err(
                            call.span,
                            format!(
                                "{} takes {} argument(s) but {} {} supplied",
                                name,
                                params.len(),
                                args.len(),
                                if args.len() == 1 { "was" } else { "were" }
                            ),
                        )
                        .with_caret_note(format!(
                            "expected {} argument(s), found {}",
                            params.len(),
                            args.len()
                        ));
                    self.emit(d);
                    return (*ret).clone();
                }
                for (i, ((at, aspan), pt)) in arg_info.iter().zip(params.iter()).enumerate() {
                    if !self.unify_at(pt, at, *aspan, &format!("argument {}", i + 1)) {
                        if let Some(d) = self.errors.last_mut() {
                            d.labels.push(crate::diag::Label {
                                span: callee.span,
                                message: format!("in a call to {}", callee_name(callee)),
                            });
                        }
                    }
                }
                (*ret).clone()
            }
            // Callee type is not yet known (e.g. a parameter being used as a
            // function); constrain it by unification instead.
            Type::Var(_) => {
                let ret = self.store.fresh();
                let want = Type::func(
                    arg_info.iter().map(|(t, _)| t.clone()).collect(),
                    ret.clone(),
                );
                self.unify_at(&want, &ct, callee.span, "callee");
                ret
            }
            other => {
                let shown = TypeNamer::new().show(&self.store, &other);
                let d = self
                    .err(
                        callee.span,
                        format!("cannot call a value of type `{shown}`"),
                    )
                    .with_caret_note("not a function")
                    .with_note("only values of a `fn(..) -> T` type can be called");
                self.emit(d);
                self.store.fresh()
            }
        }
    }

    fn infer_lambda(
        &mut self,
        params: &[Param],
        ret_annotation: Option<&TypeExpr>,
        body: &Block,
    ) -> Type {
        let mut rigids = Vec::new();
        self.push_scope();

        let mut param_types = Vec::with_capacity(params.len());
        for p in params {
            let t = match &p.ty {
                Some(te) => self.elaborate(te, &mut rigids),
                None => self.store.fresh(),
            };
            // Parameters are always monomorphic inside the body: this is
            // ordinary HM, not System F.
            self.define(
                &p.name.name,
                Scheme::mono(t.clone()),
                p.name.span,
                BindKind::Param,
            );
            param_types.push(t);
        }

        let ret = match ret_annotation {
            Some(te) => self.elaborate(te, &mut rigids),
            None => self.store.fresh(),
        };

        self.returns.push(ret.clone());
        let body_ty = self.infer_block(body);
        self.returns.pop();

        // A body that always `return`s imposes no constraint via its tail.
        if !block_diverges(body) && !self.unify_at(&ret, &body_ty, body.span, "function body") {
            if let Some(d) = self.errors.last_mut() {
                d.notes.push(
                    "a function's value is its body's trailing expression, or whatever it \
                     `return`s"
                        .to_string(),
                );
            }
        }

        self.pop_scope();

        if !rigids.is_empty() {
            self.check_rigid_escape(&rigids, body.span);
        }

        Type::func(param_types, ret)
    }
}

/// Does control flow always leave this block via `return`?
///
/// Used so that `fn f() { return 1; }` does not *also* require the block's
/// (absent) tail expression to have the return type, and so that
/// `fn f(c) { if c { return 1; } else { return 2; } }` is accepted.
///
/// The analysis is deliberately simple and syntactic:
///
/// * `return` diverges;
/// * an `if` diverges when *both* branches do (a missing `else` can fall
///   through, so it never does);
/// * a bare block diverges when its contents do;
/// * a `while` never diverges, since the condition may be false on the first
///   test;
/// * a block diverges if any statement does, or if its tail expression does --
///   missing the tail was a real bug, since the parser makes a trailing
///   `if/else` the block's tail rather than a statement.
///
/// Being conservative here only costs expressiveness, never soundness: a
/// false "does not diverge" just means one extra unification against the
/// block's value type.
fn block_diverges(b: &Block) -> bool {
    b.stmts.iter().any(stmt_diverges) || b.tail.as_deref().map(expr_diverges).unwrap_or(false)
}

fn stmt_diverges(s: &Stmt) -> bool {
    match &s.kind {
        StmtKind::Return(_) => true,
        StmtKind::Expr(e) => expr_diverges(e),
        _ => false,
    }
}

fn expr_diverges(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::If {
            then_block,
            else_block: Some(eb),
            ..
        } => block_diverges(then_block) && block_diverges(eb),
        ExprKind::Block(b) => block_diverges(b),
        _ => false,
    }
}

/// A readable description of a call's callee for error messages.
fn callee_name(callee: &Expr) -> String {
    match &callee.kind {
        ExprKind::Var(n) => format!("`{n}`"),
        _ => "this function".to_string(),
    }
}

/// Suggest the closest visible name within edit distance 2.
fn suggest<'a>(name: &str, candidates: &[&'a str]) -> Option<&'a str> {
    if name.len() < 3 {
        return None;
    }
    let mut best: Option<(usize, &str)> = None;
    for &c in candidates {
        let d = edit_distance(name, c);
        let limit = if name.len() <= 4 { 1 } else { 2 };
        if d <= limit && best.map(|(bd, _)| d < bd).unwrap_or(true) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c)
}

/// Levenshtein distance, two-row dynamic programming.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(src: &str) -> Block {
        // Parse `fn f() <src>` and pull the body out.
        let (p, errs) = crate::parser::parse(&format!("fn f() {src}"));
        assert!(errs.is_empty(), "{errs:?}");
        match &p.stmts[0].kind {
            StmtKind::Let { init, .. } => match &init.kind {
                ExprKind::Lambda { body, .. } => body.clone(),
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn divergence_analysis() {
        assert!(!blk("{ }").stmts.iter().any(stmt_diverges));
        assert!(block_diverges(&blk("{ return 1; }")));
        assert!(block_diverges(&blk("{ let x = 1; return x; }")));
        // The tail is unreachable, so this diverges too.
        assert!(block_diverges(&blk("{ return 1; 2 }")));
        // An `if` diverges only when both branches do. Note the parser makes
        // this trailing `if/else` the block's *tail*, so the analysis has to
        // look there as well as at the statements.
        assert!(block_diverges(&blk(
            "{ if c { return 1; } else { return 2; } }"
        )));
        assert!(block_diverges(&blk(
            "{ if c { return 1; } else { return 2; }; }"
        )));
        assert!(!block_diverges(&blk("{ if c { return 1; } }")));
        assert!(!block_diverges(&blk("{ if c { return 1; } else { x; } }")));
        // A `while` may run zero times, so it never diverges.
        assert!(!block_diverges(&blk("{ while c { return 1; } }")));
        // Nested bare blocks propagate.
        assert!(block_diverges(&blk("{ { return 1; } }")));
    }

    #[test]
    fn edit_distance_basics() {
        assert_eq!(edit_distance("", ""), 0);
        assert_eq!(edit_distance("abc", "abc"), 0);
        assert_eq!(edit_distance("abc", "abd"), 1);
        assert_eq!(edit_distance("abc", "ab"), 1);
        assert_eq!(edit_distance("coutn", "count"), 2);
        assert_eq!(edit_distance("", "abc"), 3);
    }

    #[test]
    fn suggestions_are_offered_only_when_close() {
        let names = ["count", "print", "length"];
        assert_eq!(suggest("coutn", &names), Some("count"));
        assert_eq!(suggest("printt", &names), Some("print"));
        // Too short to guess about.
        assert_eq!(suggest("xy", &names), None);
        // Nothing close enough.
        assert_eq!(suggest("wibble", &names), None);
        // Short names get a tighter threshold, so one edit only.
        assert_eq!(suggest("abcd", &["abcz"]), Some("abcz"));
        assert_eq!(suggest("abcd", &["azcz"]), None);
    }

    #[test]
    fn builtin_names_match_the_installed_environment() {
        let c = Checker::new();
        for name in Checker::builtin_names() {
            assert!(c.lookup(name).is_some(), "{name} not installed");
        }
        // And nothing else is a builtin.
        let installed: Vec<&String> = c.scopes[0].keys().collect();
        assert_eq!(installed.len(), Checker::builtin_names().len());
    }

    #[test]
    fn callee_names_read_well() {
        let (p, _) = crate::parser::parse("f(1); (g(1))(2);");
        let StmtKind::Expr(e) = &p.stmts[0].kind else {
            panic!()
        };
        let ExprKind::Call { callee, .. } = &e.kind else {
            panic!()
        };
        assert_eq!(callee_name(callee), "`f`");
        let StmtKind::Expr(e) = &p.stmts[1].kind else {
            panic!()
        };
        let ExprKind::Call { callee, .. } = &e.kind else {
            panic!()
        };
        assert_eq!(callee_name(callee), "this function");
    }
}
