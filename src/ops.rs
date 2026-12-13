//! Scalar operator semantics, defined once.
//!
//! The constant folder (`opt`), the register VM (`vm`) and the tree-walking
//! baseline (`interp`) all evaluate emberlang's arithmetic. If each carried its
//! own idea of what `i64::MIN / -1` does, an optimised program could disagree
//! with an unoptimised one, and the two back ends could disagree with each
//! other -- which would silently invalidate the benchmark comparison. So the
//! semantics live here and everything calls them.
//!
//! Integer arithmetic is **wrapping** two's complement; there is no overflow
//! error. Division and remainder by zero are runtime errors. Floating-point
//! follows IEEE 754 (division by zero gives infinity or NaN), and ordering a
//! NaN is a runtime error, because `<` has no sensible answer for it.

use crate::ast::{BinOp, UnOp};
use crate::ir::Const;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithError {
    DivByZero,
}

impl ArithError {
    pub fn message(self) -> &'static str {
        match self {
            ArithError::DivByZero => "division by zero",
        }
    }
}

/// `+ - * / %` on `int`. Panics on any other operator (caller bug).
pub fn int_op(op: BinOp, a: i64, b: i64) -> Result<i64, ArithError> {
    match op {
        BinOp::Add => Ok(a.wrapping_add(b)),
        BinOp::Sub => Ok(a.wrapping_sub(b)),
        BinOp::Mul => Ok(a.wrapping_mul(b)),
        BinOp::Div => {
            if b == 0 {
                Err(ArithError::DivByZero)
            } else {
                Ok(a.wrapping_div(b))
            }
        }
        BinOp::Mod => {
            if b == 0 {
                Err(ArithError::DivByZero)
            } else {
                Ok(a.wrapping_rem(b))
            }
        }
        other => unreachable!("{other:?} is not an int operator"),
    }
}

/// `+. -. *. /.` on `float`.
pub fn float_op(op: BinOp, a: f64, b: f64) -> f64 {
    match op {
        BinOp::FAdd => a + b,
        BinOp::FSub => a - b,
        BinOp::FMul => a * b,
        BinOp::FDiv => a / b,
        other => unreachable!("{other:?} is not a float operator"),
    }
}

/// Apply a comparison operator to an already-computed ordering.
pub fn apply_ordering(op: BinOp, ord: Ordering) -> bool {
    match op {
        BinOp::Lt => ord == Ordering::Less,
        BinOp::Le => ord != Ordering::Greater,
        BinOp::Gt => ord == Ordering::Greater,
        BinOp::Ge => ord != Ordering::Less,
        other => unreachable!("{other:?} is not an ordering operator"),
    }
}

/// Compile-time evaluation of a binary operator on two constants.
///
/// Returns `None` when the result is not well defined at compile time -- a
/// division by zero, or ordering a NaN -- so the operation is left in the
/// program to fail at runtime exactly as it would have unoptimised.
pub fn fold_binary(op: BinOp, a: &Const, b: &Const) -> Option<Const> {
    use Const::*;
    match (op, a, b) {
        (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod, Int(x), Int(y)) => {
            int_op(op, *x, *y).ok().map(Int)
        }
        (BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv, Float(x), Float(y)) => {
            Some(Float(float_op(op, *x, *y)))
        }
        (BinOp::Concat, Str(x), Str(y)) => Some(Str(format!("{x}{y}"))),
        (BinOp::Eq, _, _) => const_eq(a, b).map(Bool),
        (BinOp::Ne, _, _) => const_eq(a, b).map(|e| Bool(!e)),
        (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, _, _) => {
            const_ord(a, b).map(|o| Bool(apply_ordering(op, o)))
        }
        _ => None,
    }
}

/// Compile-time evaluation of a unary operator.
pub fn fold_unary(op: UnOp, a: &Const) -> Option<Const> {
    match (op, a) {
        (UnOp::Neg, Const::Int(x)) => Some(Const::Int(x.wrapping_neg())),
        (UnOp::FNeg, Const::Float(x)) => Some(Const::Float(-x)),
        (UnOp::Not, Const::Bool(b)) => Some(Const::Bool(!b)),
        _ => None,
    }
}

/// Structural equality of two constants of the same type.
pub fn const_eq(a: &Const, b: &Const) -> Option<bool> {
    use Const::*;
    Some(match (a, b) {
        (Unit, Unit) => true,
        (Int(x), Int(y)) => x == y,
        // IEEE equality: NaN != NaN, matching the runtime.
        (Float(x), Float(y)) => x == y,
        (Bool(x), Bool(y)) => x == y,
        (Str(x), Str(y)) => x == y,
        _ => return None,
    })
}

/// Ordering of two constants of the same type; `None` for NaN.
pub fn const_ord(a: &Const, b: &Const) -> Option<Ordering> {
    use Const::*;
    match (a, b) {
        (Unit, Unit) => Some(Ordering::Equal),
        (Int(x), Int(y)) => Some(x.cmp(y)),
        (Float(x), Float(y)) => x.partial_cmp(y),
        (Bool(x), Bool(y)) => Some(x.cmp(y)),
        (Str(x), Str(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

/// Bit-exact equality, for the optimiser's lattice. `-0.0` and `0.0` compare
/// equal under `==` but are different constants, and merging them would change
/// `1.0 /. x`; NaN is unequal to itself under `==` but is the same constant.
pub fn const_identical(a: &Const, b: &Const) -> bool {
    match (a, b) {
        (Const::Float(x), Const::Float(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_arithmetic_wraps_instead_of_trapping() {
        assert_eq!(int_op(BinOp::Add, i64::MAX, 1), Ok(i64::MIN));
        assert_eq!(int_op(BinOp::Sub, i64::MIN, 1), Ok(i64::MAX));
        assert_eq!(int_op(BinOp::Mul, i64::MAX, 2), Ok(-2));
        // The one overflowing division.
        assert_eq!(int_op(BinOp::Div, i64::MIN, -1), Ok(i64::MIN));
        assert_eq!(int_op(BinOp::Mod, i64::MIN, -1), Ok(0));
    }

    #[test]
    fn division_truncates_toward_zero_and_remainder_follows_the_dividend() {
        assert_eq!(int_op(BinOp::Div, -7, 2), Ok(-3));
        assert_eq!(int_op(BinOp::Mod, -7, 2), Ok(-1));
        assert_eq!(int_op(BinOp::Mod, 7, -2), Ok(1));
    }

    #[test]
    fn division_by_zero_is_an_error_not_a_fold() {
        assert_eq!(int_op(BinOp::Div, 1, 0), Err(ArithError::DivByZero));
        assert_eq!(int_op(BinOp::Mod, 1, 0), Err(ArithError::DivByZero));
        assert_eq!(
            fold_binary(BinOp::Div, &Const::Int(1), &Const::Int(0)),
            None
        );
        assert_eq!(
            fold_binary(BinOp::Mod, &Const::Int(1), &Const::Int(0)),
            None
        );
    }

    #[test]
    fn float_division_by_zero_is_ieee() {
        assert_eq!(float_op(BinOp::FDiv, 1.0, 0.0), f64::INFINITY);
        assert!(float_op(BinOp::FDiv, 0.0, 0.0).is_nan());
    }

    #[test]
    fn folding_matches_runtime_semantics() {
        assert_eq!(
            fold_binary(BinOp::Add, &Const::Int(i64::MAX), &Const::Int(1)),
            Some(Const::Int(i64::MIN))
        );
        assert_eq!(
            fold_binary(
                BinOp::Concat,
                &Const::Str("a".into()),
                &Const::Str("b".into())
            ),
            Some(Const::Str("ab".into()))
        );
        assert_eq!(
            fold_binary(BinOp::Lt, &Const::Int(1), &Const::Int(2)),
            Some(Const::Bool(true))
        );
        assert_eq!(
            fold_binary(BinOp::Ge, &Const::Str("b".into()), &Const::Str("a".into())),
            Some(Const::Bool(true))
        );
        assert_eq!(
            fold_binary(BinOp::Eq, &Const::Unit, &Const::Unit),
            Some(Const::Bool(true))
        );
    }

    #[test]
    fn nan_is_never_ordered_but_is_comparable_for_equality() {
        let nan = Const::Float(f64::NAN);
        assert_eq!(fold_binary(BinOp::Lt, &nan, &Const::Float(1.0)), None);
        assert_eq!(fold_binary(BinOp::Ge, &Const::Float(1.0), &nan), None);
        assert_eq!(fold_binary(BinOp::Eq, &nan, &nan), Some(Const::Bool(false)));
        assert_eq!(fold_binary(BinOp::Ne, &nan, &nan), Some(Const::Bool(true)));
    }

    #[test]
    fn identical_distinguishes_signed_zero_and_equates_nan() {
        assert!(!const_identical(&Const::Float(0.0), &Const::Float(-0.0)));
        assert!(const_identical(
            &Const::Float(f64::NAN),
            &Const::Float(f64::NAN)
        ));
        assert!(const_identical(&Const::Int(3), &Const::Int(3)));
        assert!(!const_identical(&Const::Int(3), &Const::Int(4)));
    }

    #[test]
    fn unary_folding() {
        assert_eq!(
            fold_unary(UnOp::Neg, &Const::Int(i64::MIN)),
            Some(Const::Int(i64::MIN))
        );
        assert_eq!(
            fold_unary(UnOp::Not, &Const::Bool(true)),
            Some(Const::Bool(false))
        );
        assert_eq!(
            fold_unary(UnOp::FNeg, &Const::Float(1.5)),
            Some(Const::Float(-1.5))
        );
        assert_eq!(fold_unary(UnOp::Neg, &Const::Bool(true)), None);
    }

    #[test]
    fn mismatched_types_do_not_fold() {
        assert_eq!(
            fold_binary(BinOp::Add, &Const::Int(1), &Const::Float(1.0)),
            None
        );
        assert_eq!(
            fold_binary(BinOp::Eq, &Const::Int(1), &Const::Bool(true)),
            None
        );
    }
}
