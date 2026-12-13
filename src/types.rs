//! Types, type variables, unification and generalisation.
//!
//! This is the data layer under `infer`. It implements the standard
//! Hindley-Milner machinery:
//!
//! * **Union-find over mutable type variables.** A variable is either
//!   `Unbound` (with a level, see below) or `Bound` to another type.
//!   Unification binds variables destructively and [`TypeStore::shallow`]
//!   follows the chains, so no explicit substitution is ever built or applied.
//!
//! * **Levels (ranks) for generalisation.** Naively, generalising a `let`
//!   means scanning the whole environment for free variables, which is
//!   quadratic. Instead every unbound variable records the `let` nesting depth
//!   at which it was created. A variable is generalisable at level *L* exactly
//!   when its level is greater than *L*: a deeper level means it cannot have
//!   escaped into the enclosing environment. Unification keeps this invariant
//!   by lowering the level of every variable it binds into a shallower one
//!   (see [`TypeStore::occurs_and_adjust`]). This is Remy's level-based
//!   generalisation, as used by OCaml.
//!
//! * **The occurs check**, fused into the same traversal as the level
//!   adjustment, since both need to walk the type being bound. Without it,
//!   `fn(x) { x(x) }` would build an infinite type and later phases would
//!   loop.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;

pub type TypeVarId = u32;

/// Nesting depth of `let` bindings. Fresh variables are created at the current
/// level; generalisation quantifies those strictly deeper than the binding's.
pub type Level = u32;

/// A type. `Rc` on the recursive positions keeps `clone` cheap, which matters
/// because unification clones types constantly while following variable
/// chains.
#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    Int,
    Float,
    Bool,
    Str,
    Unit,
    Array(Rc<Type>),
    Fn(Rc<[Type]>, Rc<Type>),
    Var(TypeVarId),
}

impl Type {
    pub fn array(elem: Type) -> Type {
        Type::Array(Rc::new(elem))
    }

    pub fn func(params: Vec<Type>, ret: Type) -> Type {
        Type::Fn(params.into(), Rc::new(ret))
    }

    /// Name of the type's outermost constructor, for "expected a function,
    /// found int"-style messages.
    pub fn head(&self) -> &'static str {
        match self {
            Type::Int => "int",
            Type::Float => "float",
            Type::Bool => "bool",
            Type::Str => "string",
            Type::Unit => "unit",
            Type::Array(_) => "array",
            Type::Fn(..) => "function",
            Type::Var(_) => "type variable",
        }
    }
}

#[derive(Clone, Debug)]
enum VarState {
    Unbound { level: Level },
    Bound(Type),
}

/// A polymorphic type scheme: `forall vars. ty`.
///
/// The quantified variables still appear as `Type::Var` inside `ty`;
/// [`TypeStore::instantiate`] replaces them with fresh ones. A scheme with no
/// quantified variables is a plain monotype, which is how `let`-bound
/// non-values and function parameters are represented.
#[derive(Clone, Debug)]
pub struct Scheme {
    pub vars: Vec<TypeVarId>,
    pub ty: Type,
}

impl Scheme {
    /// A scheme quantifying nothing.
    pub fn mono(ty: Type) -> Scheme {
        Scheme {
            vars: Vec::new(),
            ty,
        }
    }

    pub fn is_polymorphic(&self) -> bool {
        !self.vars.is_empty()
    }
}

#[derive(Clone, Debug)]
pub enum UnifyError {
    /// Two different type constructors met, e.g. `int` vs `bool`.
    Mismatch { expected: Type, found: Type },
    /// Functions of different arity.
    Arity { expected: usize, found: usize },
    /// The variable being bound occurs inside the type it is bound to, which
    /// would make an infinite type.
    Occurs { var: TypeVarId, ty: Type },
}

#[derive(Clone, Debug, Default)]
pub struct TypeStore {
    vars: Vec<VarState>,
    level: Level,
}

impl TypeStore {
    pub fn new() -> Self {
        TypeStore {
            vars: Vec::new(),
            level: 0,
        }
    }

    pub fn level(&self) -> Level {
        self.level
    }

    /// Enter a `let` right-hand side. Variables created inside are candidates
    /// for generalisation when it ends.
    pub fn enter_level(&mut self) {
        self.level += 1;
    }

    pub fn exit_level(&mut self) {
        self.level = self.level.saturating_sub(1);
    }

    /// A fresh unbound variable at the current level.
    pub fn fresh(&mut self) -> Type {
        let id = self.vars.len() as TypeVarId;
        self.vars.push(VarState::Unbound { level: self.level });
        Type::Var(id)
    }

    /// A fresh unbound variable at an explicit level.
    ///
    /// Used to create *rigid* variables for explicit annotations: pinning them
    /// at level 0 means generalisation can never quantify them, so if the
    /// implementation forces one to a concrete type the escape check in
    /// `infer` can detect it.
    pub fn fresh_at(&mut self, level: Level) -> Type {
        let id = self.vars.len() as TypeVarId;
        self.vars.push(VarState::Unbound { level });
        Type::Var(id)
    }

    pub fn var_count(&self) -> usize {
        self.vars.len()
    }

    /// Follow variable bindings until reaching a constructor or an unbound
    /// variable. Only the outermost layer is resolved; nested positions stay
    /// lazy, which is what keeps unification linear-ish.
    pub fn shallow(&self, t: &Type) -> Type {
        let mut cur = t.clone();
        while let Type::Var(id) = cur {
            match &self.vars[id as usize] {
                VarState::Bound(inner) => cur = inner.clone(),
                VarState::Unbound { .. } => return Type::Var(id),
            }
        }
        cur
    }

    /// Fully resolve a type, substituting every bound variable at every depth.
    /// Used for display and for the public "what type did this get?" queries;
    /// unification deliberately does not do this.
    pub fn resolve_deep(&self, t: &Type) -> Type {
        match self.shallow(t) {
            Type::Array(e) => Type::array(self.resolve_deep(&e)),
            Type::Fn(ps, r) => Type::func(
                ps.iter().map(|p| self.resolve_deep(p)).collect(),
                self.resolve_deep(&r),
            ),
            other => other,
        }
    }

    fn var_level(&self, id: TypeVarId) -> Level {
        match &self.vars[id as usize] {
            VarState::Unbound { level } => *level,
            // Callers only ask about variables `shallow` reported as unbound.
            VarState::Bound(_) => Level::MAX,
        }
    }

    // ---- unification -----------------------------------------------------

    /// Unify two types, binding variables destructively.
    ///
    /// `expected`/`found` ordering is preserved in the error so diagnostics can
    /// say which side came from the annotation or context.
    pub fn unify(&mut self, expected: &Type, found: &Type) -> Result<(), UnifyError> {
        let a = self.shallow(expected);
        let b = self.shallow(found);
        match (&a, &b) {
            (Type::Var(x), Type::Var(y)) if x == y => Ok(()),
            (Type::Var(x), _) => self.bind(*x, &b),
            (_, Type::Var(y)) => self.bind(*y, &a),

            (Type::Int, Type::Int)
            | (Type::Float, Type::Float)
            | (Type::Bool, Type::Bool)
            | (Type::Str, Type::Str)
            | (Type::Unit, Type::Unit) => Ok(()),

            (Type::Array(x), Type::Array(y)) => self.unify(x, y),

            (Type::Fn(p1, r1), Type::Fn(p2, r2)) => {
                if p1.len() != p2.len() {
                    return Err(UnifyError::Arity {
                        expected: p1.len(),
                        found: p2.len(),
                    });
                }
                for (x, y) in p1.iter().zip(p2.iter()) {
                    self.unify(x, y)?;
                }
                self.unify(r1, r2)
            }

            _ => Err(UnifyError::Mismatch {
                expected: a,
                found: b,
            }),
        }
    }

    fn bind(&mut self, var: TypeVarId, ty: &Type) -> Result<(), UnifyError> {
        let level = self.var_level(var);
        self.occurs_and_adjust(var, level, ty)?;
        self.vars[var as usize] = VarState::Bound(ty.clone());
        Ok(())
    }

    /// One traversal doing two jobs.
    ///
    /// *Occurs check*: if `var` appears in `ty`, binding would create an
    /// infinite type (`'a = [ 'a ]`), so reject.
    ///
    /// *Level adjustment*: any variable in `ty` whose level is deeper than
    /// `level` is now reachable from a shallower variable, so it must not be
    /// generalised by the inner `let` that created it. Lowering its level to
    /// `level` records that. Skipping this step is the classic way to end up
    /// with an unsound generaliser that accepts `fn(x) { let y = x; y }` at
    /// too polymorphic a type.
    fn occurs_and_adjust(
        &mut self,
        var: TypeVarId,
        level: Level,
        ty: &Type,
    ) -> Result<(), UnifyError> {
        match self.shallow(ty) {
            Type::Var(id) => {
                if id == var {
                    return Err(UnifyError::Occurs {
                        var,
                        ty: self.resolve_deep(ty),
                    });
                }
                if self.var_level(id) > level {
                    self.vars[id as usize] = VarState::Unbound { level };
                }
                Ok(())
            }
            Type::Array(e) => self.occurs_and_adjust(var, level, &e),
            Type::Fn(ps, r) => {
                for p in ps.iter() {
                    self.occurs_and_adjust(var, level, p)?;
                }
                self.occurs_and_adjust(var, level, &r)
            }
            Type::Int | Type::Float | Type::Bool | Type::Str | Type::Unit => Ok(()),
        }
    }

    // ---- generalisation and instantiation --------------------------------

    /// Quantify every variable in `ty` whose level is deeper than the current
    /// one.
    ///
    /// Call after `exit_level`, so "the current level" is the level of the
    /// binding being generalised. A variable still at that level or shallower
    /// is reachable from the enclosing environment and must stay monomorphic.
    pub fn generalize(&self, ty: &Type) -> Scheme {
        let mut vars = Vec::new();
        self.collect_generalizable(ty, self.level, &mut vars);
        Scheme {
            vars,
            ty: ty.clone(),
        }
    }

    fn collect_generalizable(&self, ty: &Type, level: Level, out: &mut Vec<TypeVarId>) {
        match self.shallow(ty) {
            Type::Var(id) => {
                if self.var_level(id) > level && !out.contains(&id) {
                    out.push(id);
                }
            }
            Type::Array(e) => self.collect_generalizable(&e, level, out),
            Type::Fn(ps, r) => {
                for p in ps.iter() {
                    self.collect_generalizable(p, level, out);
                }
                self.collect_generalizable(&r, level, out);
            }
            _ => {}
        }
    }

    /// Replace a scheme's quantified variables with fresh ones at the current
    /// level, giving each use site its own copy. This is what makes
    /// let-polymorphism work: `let id = fn(x) { x };` used at `int` and at
    /// `bool` instantiates two independent variables.
    pub fn instantiate(&mut self, scheme: &Scheme) -> Type {
        if scheme.vars.is_empty() {
            return scheme.ty.clone();
        }
        let mut map = HashMap::with_capacity(scheme.vars.len());
        for &v in &scheme.vars {
            let fresh = self.fresh();
            map.insert(v, fresh);
        }
        self.substitute(&scheme.ty, &map)
    }

    fn substitute(&self, ty: &Type, map: &HashMap<TypeVarId, Type>) -> Type {
        match self.shallow(ty) {
            Type::Var(id) => map.get(&id).cloned().unwrap_or(Type::Var(id)),
            Type::Array(e) => Type::array(self.substitute(&e, map)),
            Type::Fn(ps, r) => Type::func(
                ps.iter().map(|p| self.substitute(p, map)).collect(),
                self.substitute(&r, map),
            ),
            other => other,
        }
    }

    /// Instantiate a scheme at a fixed level, used to introduce a *rigid*
    /// variable for an explicit annotation like `fn(x: a) -> a`. The fresh
    /// variables sit at the annotation's own level so they cannot be
    /// generalised away by an inner `let`.
    pub fn instantiate_rigid(&mut self, scheme: &Scheme, level: Level) -> Type {
        if scheme.vars.is_empty() {
            return scheme.ty.clone();
        }
        let mut map = HashMap::with_capacity(scheme.vars.len());
        for &v in &scheme.vars {
            let fresh = self.fresh_at(level);
            map.insert(v, fresh);
        }
        self.substitute(&scheme.ty, &map)
    }
}

/// Assigns stable, readable names (`'a`, `'b`, ...) to type variables.
///
/// One namer is used for a whole diagnostic so that "expected `fn('a) -> 'a`,
/// found `fn('a) -> 'b`" refers to the same `'a` on both sides.
#[derive(Default)]
pub struct TypeNamer {
    names: HashMap<TypeVarId, String>,
    next: u32,
}

impl TypeNamer {
    pub fn new() -> Self {
        Self::default()
    }

    fn name_of(&mut self, id: TypeVarId) -> String {
        if let Some(n) = self.names.get(&id) {
            return n.clone();
        }
        let n = format!("'{}", var_name(self.next));
        self.next += 1;
        self.names.insert(id, n.clone());
        n
    }

    /// Render a type, resolving variables through `store`.
    pub fn show(&mut self, store: &TypeStore, ty: &Type) -> String {
        let mut s = String::new();
        self.write(&mut s, store, ty);
        s
    }

    fn write(&mut self, out: &mut String, store: &TypeStore, ty: &Type) {
        match store.shallow(ty) {
            Type::Int => out.push_str("int"),
            Type::Float => out.push_str("float"),
            Type::Bool => out.push_str("bool"),
            Type::Str => out.push_str("string"),
            Type::Unit => out.push_str("()"),
            Type::Var(id) => {
                let n = self.name_of(id);
                out.push_str(&n);
            }
            Type::Array(e) => {
                out.push('[');
                self.write(out, store, &e);
                out.push(']');
            }
            Type::Fn(ps, r) => {
                out.push_str("fn(");
                for (i, p) in ps.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.write(out, store, p);
                }
                out.push_str(") -> ");
                self.write(out, store, &r);
            }
        }
    }

    /// Render a scheme with its `forall`, e.g. `forall 'a. fn('a) -> 'a`.
    pub fn show_scheme(&mut self, store: &TypeStore, s: &Scheme) -> String {
        if s.vars.is_empty() {
            return self.show(store, &s.ty);
        }
        let names: Vec<String> = s.vars.iter().map(|&v| self.name_of(v)).collect();
        let mut out = String::new();
        let _ = write!(out, "forall {}. ", names.join(" "));
        self.write(&mut out, store, &s.ty);
        out
    }
}

/// `0 -> a`, `25 -> z`, `26 -> a1`, ...
fn var_name(n: u32) -> String {
    let letter = (b'a' + (n % 26) as u8) as char;
    let round = n / 26;
    if round == 0 {
        letter.to_string()
    } else {
        format!("{letter}{round}")
    }
}

/// Convenience: render one type with a throwaway namer.
pub fn show(store: &TypeStore, ty: &Type) -> String {
    TypeNamer::new().show(store, ty)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s() -> TypeStore {
        TypeStore::new()
    }

    #[test]
    fn unifying_identical_primitives_succeeds() {
        let mut st = s();
        assert!(st.unify(&Type::Int, &Type::Int).is_ok());
        assert!(st.unify(&Type::Unit, &Type::Unit).is_ok());
    }

    #[test]
    fn unifying_different_primitives_reports_both_sides() {
        let mut st = s();
        match st.unify(&Type::Int, &Type::Bool) {
            Err(UnifyError::Mismatch { expected, found }) => {
                assert_eq!(expected, Type::Int);
                assert_eq!(found, Type::Bool);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_variable_binds_to_a_concrete_type() {
        let mut st = s();
        let a = st.fresh();
        st.unify(&a, &Type::Int).unwrap();
        assert_eq!(st.resolve_deep(&a), Type::Int);
    }

    #[test]
    fn binding_is_transitive_through_variable_chains() {
        let mut st = s();
        let (a, b, c) = (st.fresh(), st.fresh(), st.fresh());
        st.unify(&a, &b).unwrap();
        st.unify(&b, &c).unwrap();
        st.unify(&c, &Type::Str).unwrap();
        assert_eq!(st.resolve_deep(&a), Type::Str);
        assert_eq!(st.resolve_deep(&b), Type::Str);
    }

    #[test]
    fn unifying_a_variable_with_itself_is_a_no_op_not_a_cycle() {
        let mut st = s();
        let a = st.fresh();
        st.unify(&a, &a).unwrap();
        // Still unbound, and still printable (a cycle would hang the printer).
        assert_eq!(show(&st, &a), "'a");
    }

    #[test]
    fn structural_unification_descends_into_arrays_and_functions() {
        let mut st = s();
        let a = st.fresh();
        let b = st.fresh();
        // [ 'a ] ~ [ int ]
        st.unify(&Type::array(a.clone()), &Type::array(Type::Int))
            .unwrap();
        assert_eq!(st.resolve_deep(&a), Type::Int);
        // fn('b) -> 'b  ~  fn(bool) -> bool
        st.unify(
            &Type::func(vec![b.clone()], b.clone()),
            &Type::func(vec![Type::Bool], Type::Bool),
        )
        .unwrap();
        assert_eq!(st.resolve_deep(&b), Type::Bool);
    }

    #[test]
    fn a_shared_variable_forces_both_occurrences_to_agree() {
        let mut st = s();
        let a = st.fresh();
        // fn('a) -> 'a  ~  fn(int) -> bool  must fail: 'a cannot be both.
        let r = st.unify(
            &Type::func(vec![a.clone(), a.clone()], Type::Unit),
            &Type::func(vec![Type::Int, Type::Bool], Type::Unit),
        );
        assert!(matches!(r, Err(UnifyError::Mismatch { .. })), "{r:?}");
    }

    #[test]
    fn function_arity_mismatch_is_its_own_error() {
        let mut st = s();
        let r = st.unify(
            &Type::func(vec![Type::Int], Type::Int),
            &Type::func(vec![Type::Int, Type::Int], Type::Int),
        );
        match r {
            Err(UnifyError::Arity { expected, found }) => {
                assert_eq!((expected, found), (1, 2));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn occurs_check_rejects_a_variable_inside_an_array() {
        let mut st = s();
        let a = st.fresh();
        // 'a ~ [ 'a ]
        let r = st.unify(&a, &Type::array(a.clone()));
        assert!(matches!(r, Err(UnifyError::Occurs { .. })), "{r:?}");
    }

    #[test]
    fn occurs_check_rejects_self_application() {
        let mut st = s();
        let a = st.fresh();
        let b = st.fresh();
        // 'a ~ fn('a) -> 'b, the shape produced by `fn(x) { x(x) }`.
        let r = st.unify(&a, &Type::func(vec![a.clone()], b));
        assert!(matches!(r, Err(UnifyError::Occurs { .. })), "{r:?}");
    }

    #[test]
    fn occurs_check_looks_through_existing_bindings() {
        let mut st = s();
        let a = st.fresh();
        let b = st.fresh();
        st.unify(&b, &Type::array(a.clone())).unwrap(); // 'b = [ 'a ]
        let r = st.unify(&a, &b); // 'a ~ 'b = [ 'a ]
        assert!(matches!(r, Err(UnifyError::Occurs { .. })), "{r:?}");
    }

    // ---- levels and generalisation --------------------------------------

    #[test]
    fn a_variable_created_deeper_generalises() {
        let mut st = s();
        st.enter_level();
        let a = st.fresh();
        st.exit_level();
        let sc = st.generalize(&Type::func(vec![a.clone()], a));
        assert_eq!(sc.vars.len(), 1);
        assert!(sc.is_polymorphic());
    }

    #[test]
    fn a_variable_created_at_the_outer_level_does_not_generalise() {
        let mut st = s();
        let a = st.fresh(); // level 0
        st.enter_level();
        st.exit_level();
        let sc = st.generalize(&Type::func(vec![a.clone()], a));
        assert!(sc.vars.is_empty(), "{sc:?}");
    }

    #[test]
    fn unification_lowers_levels_so_escaped_variables_stay_monomorphic() {
        // This is the invariant that makes level-based generalisation sound.
        let mut st = s();
        let outer = st.fresh(); // level 0 -- stands for a lambda parameter
        st.enter_level(); // entering a `let` body
        let inner = st.fresh(); // level 1
                                // The inner variable is unified with the outer one, i.e. it escapes.
        st.unify(&inner, &outer).unwrap();
        st.exit_level();
        // It must now be level 0 and so must NOT be generalised.
        let sc = st.generalize(&inner);
        assert!(
            sc.vars.is_empty(),
            "escaped variable was wrongly generalised: {sc:?}"
        );
    }

    #[test]
    fn level_adjustment_reaches_nested_positions() {
        let mut st = s();
        let outer = st.fresh(); // level 0
        st.enter_level();
        let inner = st.fresh(); // level 1
                                // outer ~ [ inner ]  =>  inner must drop to level 0.
        st.unify(&outer, &Type::array(inner.clone())).unwrap();
        st.exit_level();
        assert!(st.generalize(&inner).vars.is_empty());
    }

    #[test]
    fn instantiation_gives_each_use_its_own_variables() {
        let mut st = s();
        st.enter_level();
        let a = st.fresh();
        st.exit_level();
        let id = st.generalize(&Type::func(vec![a.clone()], a));

        // First use at int.
        let t1 = st.instantiate(&id);
        st.unify(&t1, &Type::func(vec![Type::Int], Type::Int))
            .unwrap();
        // Second use at bool must still be free.
        let t2 = st.instantiate(&id);
        st.unify(&t2, &Type::func(vec![Type::Bool], Type::Bool))
            .unwrap();

        assert_eq!(st.resolve_deep(&t1), Type::func(vec![Type::Int], Type::Int));
        assert_eq!(
            st.resolve_deep(&t2),
            Type::func(vec![Type::Bool], Type::Bool)
        );
    }

    #[test]
    fn instantiating_a_monotype_scheme_shares_its_variables() {
        let mut st = s();
        let a = st.fresh();
        let sc = Scheme::mono(a.clone());
        let t = st.instantiate(&sc);
        // No quantified vars, so the same variable comes back and unifying the
        // instance constrains the original.
        st.unify(&t, &Type::Int).unwrap();
        assert_eq!(st.resolve_deep(&a), Type::Int);
    }

    #[test]
    fn rigid_instantiation_pins_variables_to_a_level() {
        let mut st = s();
        st.enter_level();
        let a = st.fresh();
        st.exit_level();
        let sc = st.generalize(&Type::func(vec![a.clone()], a));
        // Instantiated rigidly at level 0, the fresh vars must not generalise
        // even though we are currently deeper.
        st.enter_level();
        let t = st.instantiate_rigid(&sc, 0);
        st.exit_level();
        assert!(st.generalize(&t).vars.is_empty());
    }

    // ---- display ---------------------------------------------------------

    #[test]
    fn primitives_and_constructors_print_readably() {
        let st = s();
        assert_eq!(show(&st, &Type::Int), "int");
        assert_eq!(show(&st, &Type::Str), "string");
        assert_eq!(show(&st, &Type::Unit), "()");
        assert_eq!(show(&st, &Type::array(Type::Bool)), "[bool]");
        assert_eq!(
            show(&st, &Type::func(vec![Type::Int, Type::Bool], Type::Float)),
            "fn(int, bool) -> float"
        );
        assert_eq!(
            show(&st, &Type::func(vec![], Type::array(Type::Int))),
            "fn() -> [int]"
        );
    }

    #[test]
    fn variables_get_sequential_names_shared_across_one_message() {
        let mut st = s();
        let a = st.fresh();
        let b = st.fresh();
        let mut namer = TypeNamer::new();
        // Same namer, so 'a stays 'a across both renderings.
        let left = namer.show(&st, &Type::func(vec![a.clone()], a.clone()));
        let right = namer.show(&st, &Type::func(vec![a.clone()], b));
        assert_eq!(left, "fn('a) -> 'a");
        assert_eq!(right, "fn('a) -> 'b");
    }

    #[test]
    fn schemes_print_with_their_quantifier() {
        let mut st = s();
        st.enter_level();
        let a = st.fresh();
        st.exit_level();
        let sc = st.generalize(&Type::func(vec![a.clone()], a));
        let mut namer = TypeNamer::new();
        assert_eq!(namer.show_scheme(&st, &sc), "forall 'a. fn('a) -> 'a");
    }

    #[test]
    fn printing_follows_bindings() {
        let mut st = s();
        let a = st.fresh();
        st.unify(&a, &Type::array(Type::Int)).unwrap();
        assert_eq!(show(&st, &a), "[int]");
    }

    #[test]
    fn variable_names_continue_past_z() {
        assert_eq!(var_name(0), "a");
        assert_eq!(var_name(25), "z");
        assert_eq!(var_name(26), "a1");
        assert_eq!(var_name(52), "a2");
    }

    #[test]
    fn head_names_every_constructor() {
        assert_eq!(Type::Int.head(), "int");
        assert_eq!(Type::array(Type::Int).head(), "array");
        assert_eq!(Type::func(vec![], Type::Int).head(), "function");
        assert_eq!(Type::Var(0).head(), "type variable");
    }
}
