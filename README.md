# emberlang

[![CI](https://github.com/ErenYeager1836/emberlang/actions/workflows/ci.yml/badge.svg)](https://github.com/ErenYeager1836/emberlang/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small statically-typed programming language, implemented from scratch in Rust with no dependencies:

lexer -> recursive-descent / Pratt parser -> **Hindley-Milner type inference** -> three-address IR -> **optimisation passes** -> **linear-scan register allocation** -> **register-based bytecode VM** with a **mark-sweep garbage collector**, plus a REPL and a tree-walking interpreter that serves as the benchmark baseline.

The surface language is deliberately small and sharply specified. The depth is in the pipeline, and in measuring it: every performance claim below comes from a benchmark in this repository, including the claims that turned out to be negative.

```text
fn compose(f, g) { fn(x) { f(g(x)) } }      // no annotations anywhere

compose : forall 'a 'b 'c. fn(fn('a) -> 'b, fn('c) -> 'a) -> fn('c) -> 'b
```

## Contents

- [Quick start](#quick-start) | [The language](#the-language) | [A sample program](#a-sample-program) | [Diagnostics](#diagnostics)
- [Architecture](#architecture) | [Instruction set](#instruction-set) | [Garbage collector](#garbage-collector)
- [Testing and verification](#testing-and-verification) | [Benchmarks](#benchmarks) | [What this is not](#what-this-is-not)

## Quick start

```sh
cargo build --release
./target/release/emberlang run examples/tour.ember
./target/release/emberlang repl
```

```text
emberlang run <file> [--no-opt] [--tree-walk] [--gc-stress] [--stats]
emberlang check <file>                 type-check and print every top-level type
emberlang dump tokens|ast|types|ir|bytecode <file> [--no-opt]
emberlang repl
```

Exit status: `0` success, `1` compile error, `2` runtime error, `64` usage error.

The REPL keeps one type environment, one function table and one heap across inputs. Definitions persist (closures included), a bare expression is printed with its type, a type error never leaves a half-defined name behind, and `:type <expr>` shows a type without running anything:

```text
>> fn twice(f, x) { f(f(x)) }
twice : forall 'a. fn(fn('a) -> 'a, 'a) -> 'a = <fn #1>
>> twice(fn(n) { n * 2 }, 5)
20 : int
>> :type twice
forall 'a. fn(fn('a) -> 'a, 'a) -> 'a
```

## The language

emberlang is expression-oriented, lexically scoped, and statically typed with full inference. It has `int` (64-bit, wrapping), `float`, `bool`, `string`, `()`, homogeneous arrays `[T]`, and first-class closures.

### Grammar

```ebnf
program     = { statement } ;

statement   = ";"
            | "let" IDENT [ ":" type ] "=" expr ";"
            | "fn"  IDENT "(" [ params ] ")" [ "->" type ] block      (* recursive binding *)
            | "while" expr block
            | "return" [ expr ] ";"
            | place "=" expr ";"                                      (* assignment *)
            | expr ";"
            | block_like ;                                            (* if / block: no ";" needed *)

place       = IDENT | postfix "[" expr "]" ;
block       = "{" { statement } [ expr ] "}" ;                        (* trailing expr is the value *)
params      = param { "," param } [ "," ] ;
param       = IDENT [ ":" type ] ;

type        = IDENT                                                   (* int float bool string unit *)
            | "(" ")"                                                 (* unit *)
            | "[" type "]"
            | "fn" "(" [ type { "," type } ] ")" "->" type ;          (* lower-case IDENT = type variable *)

expr        = or ;
or          = and  { "||" and } ;
and         = cmp  { "&&" cmp } ;
cmp         = add  { ("==" | "!=" | "<" | "<=" | ">" | ">=") add } ;
add         = mul  { ("+" | "-" | "+." | "-." | "++") mul } ;
mul         = unary { ("*" | "/" | "%" | "*." | "/.") unary } ;
unary       = ("-" | "-." | "!") unary | postfix ;
postfix     = primary { "(" [ expr { "," expr } [ "," ] ] ")" | "[" expr "]" } ;
primary     = INT | FLOAT | STRING | "true" | "false" | "(" ")" | "(" expr ")"
            | "[" [ expr { "," expr } [ "," ] ] "]"
            | "fn" "(" [ params ] ")" [ "->" type ] block             (* closure *)
            | if | block | IDENT ;
if          = "if" expr block [ "else" ( if | block ) ] ;
```

All binary operators are left-associative. `//` and nestable `/* */` comments; `_` digit separators; string escapes `\n \t \r \0 \\ \"`.

### Operators are not overloaded

`+` is `int`, `+.` is `float`, `++` is `string`. That is a design decision, not an omission: with one type per operator, inference needs no overload resolution, a type error can say "for floats, use `+.`", and the IR needs no type information at all because the operator alone selects the instruction. The cost is `1.0 +. 2.0` instead of `1.0 + 2.0`.

### Semantics worth knowing

- **Integers wrap** (two's complement); division and `%` by zero are runtime errors; `i64::MIN / -1` is `i64::MIN`.
- **Floats are IEEE 754.** Ordering a NaN (`<`, `<=`, ...) is a *runtime error*; `==` on NaN is `false`.
- **Comparison is structural and polymorphic** (`forall a. a -> a -> bool`): arrays compare element-wise, strings lexicographically. Comparing two distinct closures is a runtime error (the type system does not rule it out).
- **Closures capture by value.** A closure gets a copy of each captured variable when it is created and mutates its own copy; the copy persists across calls (`counter` below), but it is not shared with the creating scope or with sibling closures. Arrays are heap objects, so a captured *array* is still the same array.
- **`fn name(..)` declarations are immutable and may refer to themselves**; a local `fn` finds itself through the running closure rather than through a captured slot (a slot that is still empty when the closure is created).
- **Top-level names are unique within a file** (`let a = 1; let a = 2;` is a type error); locals may shadow freely, and `let x = x + 1;` reads the *outer* `x`.
- **No forward references**: a function can only call functions defined above it (plus itself). Mutual recursion is expressed by passing a function in.
- Built-ins: `print`, `len`, `push`, `array_new(n, fill)`, `str_int`, `str_float`, `to_float`, `to_int` (saturating; NaN is 0). They are polymorphic where it makes sense (`print : forall a. fn(a) -> ()`) and can be passed around as values.

### The type system

Hindley-Milner with let-polymorphism, implemented as Algorithm W over a union-find with level-based generalisation (as in OCaml):

- **Unification with an occurs check**, fused with level adjustment in one traversal. `fn(x) { x(x) }` is rejected as an infinite type rather than looping later.
- **Generalisation by levels**, not by scanning the environment: a variable is quantified exactly when it was created deeper than the `let` being generalised and has not been unified with anything shallower.
- **The value restriction.** Only syntactic values (literals, variables, lambdas) are generalised. This is necessary because arrays are mutable: without it, `let xs = array_new(1, 0); push(xs, true);` type-checks and then reads a `bool` as an `int`. A test pins that exact program. The restriction has a real cost, also pinned by a test: `let h = f(id);` is an application, so `h` loses polymorphism.
- **Monomorphic recursion.** A `fn` is a monotype inside its own body.
- **Annotations are checked, not trusted.** `let f: fn(a) -> a = fn(x) { x + 1 };` is rejected ("annotation is more general than the implementation: `a` was forced to `int`"), via a rigid-variable escape check.
- **Error recovery**: a failed unification yields a fresh type variable, so one mistake produces one diagnostic rather than a cascade.

## A sample program

[`examples/tour.ember`](examples/tour.ember):

```text
fn compose(f, g) { fn(x) { f(g(x)) } }

fn map(f, xs) {
    let out = array_new(0, f(xs[0]));
    let i = 0;
    while i < len(xs) { push(out, f(xs[i])); i = i + 1; }
    out
}

fn fold(f, init, xs) {
    let acc = init;
    let i = 0;
    while i < len(xs) { acc = f(acc, xs[i]); i = i + 1; }
    acc
}

let double = fn(x) { x * 2 };
let describe = fn(n) { "<" ++ str_int(n) ++ ">" };

let xs = [1, 2, 3, 4, 5];
print(map(double, xs));
print(map(compose(describe, double), xs));
print(fold(fn(a, b) { a + b }, 0, xs));

fn counter() {
    let n = 0;
    fn() { n = n + 1; n }
}
let c = counter();
c();
c();
print(c());

fn collatz_steps(n) {
    fn go(k, steps) {
        if k == 1 { return steps; }
        go(if k % 2 == 0 { k / 2 } else { 3 * k + 1 }, steps + 1)
    }
    go(n, 0)
}
print(collatz_steps(27));
```

```text
$ emberlang run examples/tour.ember
[2, 4, 6, 8, 10]
[<2>, <4>, <6>, <8>, <10>]
15
3
111

$ emberlang check examples/tour.ember
compose : forall 'a 'b 'c. fn(fn('a) -> 'b, fn('c) -> 'a) -> fn('c) -> 'b
fold    : forall 'a 'b. fn(fn('a, 'b) -> 'a, 'a, ['b]) -> 'a
map     : forall 'a 'b. fn(fn('a) -> 'b, ['a]) -> ['b]
...
```

## Diagnostics

Every phase reports through one renderer with real line/column and a caret; none of them panics on bad input (the parser has a property-test suite that feeds it arbitrary text, every prefix and suffix of real programs, and single-character deletions).

```text
error[type]: type mismatch in argument 2
 --> bad.ember:2:21
  |
2 | let total = area(3, 4.5);
  |                     ^^^ expected `int`, found `float`
  |
2 | let total = area(3, 4.5);
  |             ---- in a call to `area`
  |
```

Other things the messages do: suggest the fix for common mistakes (`for floats, use +.`, `to join strings, use ++`, `did you mean `count`?`), point at *both* branches of a mismatched `if`, point back at the element that fixed an array's type, and recover from syntax errors to report several at once. The parser refuses pathologically nested input with a diagnostic instead of overflowing the stack (the limit was measured, not guessed; see `MAX_DEPTH` in `src/parser.rs`).

## Architecture

```text
 source
   |  lexer.rs      byte-span tokens; recovers after bad characters
   v
 tokens
   |  parser.rs     recursive descent + precedence climbing; error recovery
   v
 AST  ----------------------------------------------+
   |  infer.rs + types.rs   Algorithm W, union-find,  |  interp.rs
   v                        levels, value restriction |  tree-walking baseline
 typed AST                                            |  (same AST, same semantics)
   |  lower.rs      three-address IR, CFG, closure conversion
   v
 IR (basic blocks, virtual registers)
   |  opt.rs        const folding/propagation, copy propagation, DCE, CFG cleanup
   v
 optimised IR
   |  regalloc.rs   linear scan over live intervals
   |  codegen.rs    bytecode, compare-and-branch fusion, call windows
   v
 bytecode
   |  vm.rs + gc.rs register VM, mark-sweep collector
   v
 output
```

| module | what it is |
|---|---|
| `span`, `diag` | byte spans, a line-start index, and the single diagnostic renderer |
| `lexer`, `parser`, `ast` | front end; AST with an s-expression printer used by the precedence tests |
| `types`, `infer` | the HM engine and the traversal that drives it |
| `ir`, `lower` | the three-address IR and AST lowering (name resolution, closure conversion, CFG construction) |
| `ops` | **scalar operator semantics, defined once** and shared by the constant folder, the VM and the tree-walker, so an optimised program cannot disagree with an unoptimised one |
| `opt` | the optimisation passes |
| `regalloc`, `codegen`, `bytecode` | register allocation, code generation, the instruction set |
| `vm`, `gc` | the register VM and the garbage collector |
| `interp` | the tree-walking baseline |
| `driver`, `repl`, `main` | the pipeline entry points, the REPL, the CLI |

### IR

Three-address code over basic blocks with explicit terminators (`jump`, `branch`, `ret`) and unbounded virtual registers. It is *not* SSA: a source variable is one register written many times, which keeps lowering simple. It carries no types, because operators are not overloaded. Closures are converted Lua-style: a capture is either a local of the immediately enclosing function or one of *its* upvalues, so capture works through any depth of nesting, including through intermediate lambdas that never mention the variable. Inspect it with `emberlang dump ir`.

### Optimiser

Four passes, each independently switchable so the benchmarks can attribute a speedup (or its absence) to a specific pass:

| pass | what it does |
|---|---|
| `const_fold` | Forward dataflow over a Top / Const / Bottom lattice, conditional in the SCCP sense: a branch on a known constant only propagates along the edge actually taken. Folds arithmetic and comparisons, rewrites branches on known conditions into jumps. Bit-exact on floats so `0.0` and `-0.0` are not merged. |
| `copy_prop` | Block-local copy propagation with correct invalidation when either side of a copy is redefined. |
| `dce` | Global backward liveness. Deletes unused instructions only if they are pure **and cannot trap**: `let x = a[10];` survives unused, so an optimised program raises exactly the runtime errors the unoptimised one does. |
| `simplify_cfg` | Unreachable-block removal, jump threading through empty blocks (bounded, so an empty infinite loop cannot hang the compiler), and merging a block into its sole predecessor. |

Folding never changes behaviour: an operation that would fail at runtime (`1 / 0`, ordering a NaN) is left in the program. Passes run to a fixed point and are idempotent (tested).

### Register allocation

Poletto-Sarkar linear scan. Instructions read at position `2n` and write at `2n+1`, so `r3 = add r3, r4` can reuse a dying operand's register. Intervals come from block-level liveness, one interval per virtual register. Parameters are pre-coloured to their index (the calling convention puts arguments there) and `move` destinations prefer their source's register, so most copies coalesce away. There is **no spilling**; exceeding 65,535 simultaneously live registers is a reported error. The test-suite validates allocations with an *independent* checker that recomputes liveness at every instruction boundary, and a test hands it a deliberately bad allocation to prove it can fail.

### The VM

A register machine: one loop, one `match`, no recursion on the Rust stack. An instruction is an 8-byte `enum` (pinned by a test) with 16-bit register operands. A frame is `[parameters | allocator registers | call window]`, and **a callee's frame starts at the caller's call window**, so no argument is copied between frames at the call itself (Lua's trick). The caller still has to put each argument into the window, and the `fib` listing below shows `MOVE`s doing that which the register allocator does not remove. Integers that fit in 32 bits are immediates; strings and floats come from a deduplicated constant pool that is allocated once and rooted. The compiler fuses `t = a < b; branch t` into a single compare-and-branch when `t` has no other use.

Calls are frames on an explicit stack: depth is bounded by `VmConfig::max_frames` (100,000 by default) and overflow is a clean runtime error, not a crash.

## Instruction set

53 instructions. `r` operands are 16-bit registers; jump offsets are relative to the *next* instruction.

| | mnemonic | operands | effect |
|---|---|---|---|
| **load** | `LOADK` | dst, k | `dst = constants[k]` (strings, floats, ints not fitting 32 bits) |
| | `LOADI` | dst, imm32 | `dst = imm` |
| | `LOADB` / `LOADU` | dst [, bool] | `dst = true/false` / `dst = ()` |
| | `MOVE` | dst, src | `dst = src` |
| **int** | `ADD` `SUB` `MUL` | dst, a, b | wrapping arithmetic |
| | `DIV` `MOD` | dst, a, b | truncating; **traps on zero** |
| | `NEG` | dst, src | wrapping negate |
| **float** | `FADD` `FSUB` `FMUL` `FDIV` | dst, a, b | IEEE 754 |
| | `FNEG` | dst, src | |
| **string** | `CONCAT` | dst, a, b | allocates |
| **compare** | `EQ` `NE` | dst, a, b | structural; traps on closures |
| | `LT` `LE` `GT` `GE` | dst, a, b | structural; traps on NaN / closures |
| | `NOT` | dst, src | |
| **jump** | `JMP` | off32 | |
| | `JMPIF` `JMPIFNOT` | cond, off32 | jump on `true` / `false` |
| | `JMPLT` `JMPNLT` `JMPLE` `JMPNLE` `JMPEQ` `JMPNEQ` | a, b, off16 | **fused compare-and-branch** (`>`/`>=` are `<`/`<=` with swapped operands) |
| **array** | `NEWARR` | dst, start, n | `dst = [r(start)..r(start+n-1)]`; allocates |
| | `ARRGET` | dst, arr, idx | bounds-checked |
| | `ARRSET` | arr, idx, val | bounds-checked |
| **function** | `CLOSURE` | dst, tmpl | builds a closure from a template; allocates |
| | `CALL` | dst, callee, start, nargs | arguments are `r(start)..`; the callee's frame begins at `start` |
| | `RET` / `RETU` | src | return a value / `()` |
| | `GETUP` `SETUP` | dst/idx, idx/src | read / write a captured variable |
| | `GETSELF` | dst | the currently running closure |
| | `GETG` `SETG` | dst/idx, idx/src | globals (top-level `let`s) |
| **builtin** | `PRINT` `LEN` `PUSH` `ARRNEW` | | |
| | `STRINT` `STRFLT` `TOFLT` `TOINT` | | |

`emberlang dump bytecode` prints a listing. For `fib`, `the compare-and-branch is fused into one `JMPNLT`, and the allocator leaves some moves behind (at `0007` and `0012` an argument is computed into one register and then `MOVE`d into the call window)`:

```text
== fn main #0 (params 0, upvals 0, regs 2, frame 3) [entry] ==
0000  CLOSURE   r0 t0
0001  SETG      g0 r0
0002  GETG      r0 g0
0003  LOADI     r1 27
0004  MOVE      r2 r1
0005  CALL      r0 r0 args=r2..+1
0006  PRINT     r0
0007  RETU      
      t0: fn #1 captures []
== fn fib #1 (params 1, upvals 0, regs 5, frame 6) ==
0000  LOADI     r1 2
0001  JMPNLT    r0 r1 +2   ; -> 0004
0002  MOVE      r1 r0
0003  JMP       +12   ; -> 0016
0004  GETG      r2 g0
0005  LOADI     r3 1
0006  SUB       r3 r0 r3
0007  MOVE      r5 r3
0008  CALL      r2 r2 args=r5..+1
0009  GETG      r3 g0
0010  LOADI     r4 2
0011  SUB       r0 r0 r4
0012  MOVE      r5 r0
0013  CALL      r0 r3 args=r5..+1
0014  ADD       r0 r2 r0
0015  MOVE      r1 r0
0016  RET       r1
```

## Garbage collector

A stop-the-world mark-sweep collector (`src/gc.rs`).

**It needs no `unsafe`, and the crate is `#![forbid(unsafe_code)]` end to end.** The heap is *handle-based*: a reference is a slot index plus a generation counter, not a pointer. Freeing a slot bumps its generation, so a handle to a collected object no longer matches and `Heap::get` returns `None` instead of reading freed memory or silently aliasing whatever object reused the slot. That turns what would be a use-after-free in a pointer-based collector into a detectable, countable event. The price is a bounds check and a generation compare per dereference, which the benchmarks below include.

- **Cycles are collected** (reachability from roots, not reference counting). The language's types forbid a directly self-containing array, but not an array holding a closure that captured the array; the test-suite builds exactly that in a loop.
- **Marking uses an explicit worklist**, not recursion: a 200,000-deep chain is a test.
- **Roots are exactly**: live registers, globals, the constant pool, and the closure of every active frame. The VM collects only at allocating instructions and *before* they read their operands, so there are no temporaries in Rust locals to miss.
- **Trigger**: when live objects reach `max(256, 2 x live-after-last-collection)`.
- **Statistics are a first-class output** (`--stats`): allocated, freed, live, peak live, collections, table slots, and `stale_derefs`.

### How it is verified

1. **Reclamation is asserted from statistics.** Allocation-heavy programs run to completion with `peak_live` bounded by a small constant while tens of thousands of objects are allocated (e.g. 90,000 allocations of cyclic closure/array pairs with a peak of < 3,000 live), and slot reuse is checked (5,000 allocations must not mean 5,000 slots).
2. **No use-after-free: stale-handle dereferences are counted automatically** by the heap, and every end-to-end and differential run asserts the count is **zero**.
3. **GC stress mode** collects before *every* allocation. The whole end-to-end corpus and the differential properties run under it and must produce byte-identical output. A missing root, the classic collector bug, becomes a deterministic failure instead of a heisenbug.
4. **Miri was not run**: no nightly toolchain with Miri was available in the environment this was built in. Since the crate contains no `unsafe`, Miri could only exercise the standard library; verification rests on 1-3.

## Testing and verification

`cargo test` runs **363 tests**, all passing: 247 unit tests across the phases (lexer, parser, type checker, IR, optimiser, register allocator, VM, GC, REPL), 56 type-checking tests (`tests/typecheck.rs`), 45 end-to-end tests that run whole programs (`tests/e2e.rs`), 10 parser property tests (`tests/parser_props.rs`) and 5 differential property tests (`tests/differential.rs`).

The **differential tests** are the strongest part: random well-typed programs (generated as source text, typed by construction) run through the unoptimised VM, the optimised VM, the VM under GC stress, and the tree-walking interpreter, which shares only the parser and type checker with the compiler. All four must agree on printed output *and* on the failure message. A campaign of about 25,000 generated programs found no disagreement.

To check that the harness can actually fail, five deliberate sabotages were applied one at a time: copy propagation that never invalidates, a lattice meet that merges unequal constants, DCE that deletes trapping instructions, the VM computing `>` as `<`, and integer `+` computed as `-`. All five were caught (four by assertion, the fifth by a hang, since every loop diverged). Writing the tree-walker also found two real lowering bugs the VM tests had missed: `let x = x + 1;` reading an uninitialised register, and top-level redeclarations sharing one global slot.

## Benchmarks

**Method.** [criterion](https://crates.io/crates/criterion), release profile with thin LTO, pinned to one core with `taskset`, on an 11th-gen Intel Core i5-1135G7 laptop (4 cores / 8 threads, 2.40 GHz, Linux) (`rustc 1.100.1`). The machine was a shared desktop with other processes running, so absolute times carry noise; each cell is criterion's mean with a 95% confidence interval and the ratios below are shown with the range their intervals allow. Compilation is excluded from execution timings; VM setup is *included*. Before timing anything, each benchmark asserts that every back end and configuration prints the same answer. Reproduce with `cargo bench` then `python3 scripts/bench_report.py`; every number below is extracted from criterion's output by that script, not typed.

The programs are in [`benches/programs/`](benches/programs): `fib` (call-heavy), `loop` (arithmetic and branches), `closures` (calls through first-class functions and captured state), `alloc` (short-lived arrays and strings against a 20,000-object live set, so collection does real marking), `sieve` (array reads and writes), `float` (Mandelbrot), and `constants`, a **synthetic** program full of constant subexpressions that exists only to show the best case for constant folding.

### Register VM vs tree-walking interpreter

| program | tree-walker | register VM | speedup (range) |
|---|---:|---:|---:|
| fib | 302.9 ms | 63.1 ms | 4.80x (4.50-5.17) |
| loop | 1.26 s | 256.0 ms | 4.93x (4.67-5.22) |
| closures | 537.1 ms | 129.5 ms | 4.15x (3.84-4.49) |
| alloc | 473.7 ms | 105.6 ms | 4.49x (4.18-4.86) |
| sieve | 2.11 s | 451.2 ms | 4.68x (4.42-4.95) |
| float | 500.4 ms | 70.2 ms | 7.13x (6.65-7.68) |
| constants | 1.49 s | 174.4 ms | 8.53x (7.56-9.34) |

Geometric mean speedup over the 6 non-synthetic programs: **4.95x**

The register VM is faster than the tree-walker on every program: **4.2x to 7.1x on the six real programs** (geometric mean 4.95x), and no confidence interval comes near 1.00. `constants` is synthetic and is excluded from that mean.

Two caveats. The tree-walker is a baseline I wrote over the same AST and the same `ops` module, so this ratio measures the VM against *that* interpreter, not against a tuned production one; a better tree-walker would narrow the gap. And I have not profiled where the speedup comes from, so I make no claim about how much of it is register frames, zero-copy calls, immediate operands or fused compare-and-branch.

### Do the optimisation passes help?

Speedup of each variant relative to `none` (>1 is faster; the range is
the confidence-interval bound, so a range straddling 1.00 means *no
measurable difference*).

| program | const_fold | copy_prop | dce | simplify_cfg | all_passes | fusion | everything |
|---|---:|---:|---:|---:|---:|---:|---:|
| fib | 1.09x | 1.01x ~ | 1.06x ~ | 0.99x ~ | 1.10x | 1.11x ~ | 1.10x |
| loop | 0.85x | 0.90x ~ | 1.09x ~ | 0.99x ~ | 1.16x | 1.05x ~ | 1.15x |
| closures | 1.07x | 1.02x ~ | 0.89x | 0.80x | 0.92x ~ | 1.03x ~ | 1.07x |
| alloc | 1.00x ~ | 1.04x | 2.21x | 1.08x | 2.80x | 1.13x | 2.42x |
| sieve | 0.85x | 0.79x | 1.05x ~ | 0.90x | 1.15x | 0.74x | 0.90x |
| float | 1.06x ~ | 1.03x ~ | 1.21x | 1.06x ~ | 0.97x ~ | 1.09x ~ | 1.18x |
| constants (synthetic) | 1.10x | 1.00x ~ | 0.98x ~ | 0.89x | 1.59x | 0.93x | 1.69x |

`~` marks a result whose confidence interval includes 1.00, i.e. not distinguishable from noise.

Absolute times for `none` and `everything`:

| program | none | everything |
|---|---:|---:|
| fib | 76.0 ms | 69.4 ms |
| loop | 312.1 ms | 270.2 ms |
| closures | 142.1 ms | 132.3 ms |
| alloc | 217.4 ms | 89.8 ms |
| sieve | 437.7 ms | 487.2 ms |
| float | 84.1 ms | 71.2 ms |
| constants | 269.2 ms | 159.3 ms |

The passes help on some programs, hurt on others, and their effects are not additive.

- **Clear wins:** `alloc` (2.42x for the default pipeline, almost all of it from `dce`, which is 2.21x alone), `float` (1.18x), `loop` (1.15x) and `fib` (1.10x). `constants` (1.69x) is synthetic and exists only to show the best case for constant folding, so it is not evidence about real code.
- **A measured loss:** on `sieve` the default pipeline is **0.90x, 487 ms against 438 ms with no passes**, and the interval excludes 1.00. The four IR passes together (`all_passes`) are 1.15x on `sieve`, while compare-and-branch fusion alone (`fusion`) is 0.74x, so the fusion peephole is what turns that program from a gain into a loss. I did not investigate why and will not guess a mechanism.
- **Fusion is a mixed bet.** It is on by default. Across these programs it helps `alloc` (1.13x), is within noise on four, and hurts `sieve` (0.74x) and the synthetic `constants` (0.93x). Comparing `all_passes` with `everything` shows no consistent winner (`sieve` 1.15x vs 0.90x, `float` 0.97x vs 1.18x, `alloc` 2.80x vs 2.42x). Whether it should stay on by default is not settled by this data.
- **Single passes can be slower than no passes:** `const_fold` is 0.85x on `loop` and `sieve`, `copy_prop` is 0.79x on `sieve`, `simplify_cfg` is 0.80x on `closures`. I have not isolated why.
- **Noise.** Cells marked `~` cannot be told apart from noise. The load average was about 16 on 8 hardware threads when sampled mid-run (a VM, browsers and desktop apps were active), so treat any difference under roughly 10% with suspicion even when it is not marked `~`, and rerun before relying on it.

### What the passes cost at compile time

| program | passes off | passes on | cost of the passes |
|---|---:|---:|---:|
| fib | 36.8 us | 52.8 us | 1.43x |
| loop | 52.8 us | 130.6 us | 2.47x |
| closures | 168.5 us | 243.0 us | 1.44x |
| alloc | 145.6 us | 246.9 us | 1.70x |
| sieve | 86.3 us | 204.4 us | 2.37x |
| float | 166.4 us | 376.5 us | 2.26x |
| constants | 50.0 us | 94.5 us | 1.89x |

The passes make compilation 1.4x to 2.5x slower, but in absolute terms that is **16 to 210 microseconds** (`sieve`: 86 us to 204 us), against execution times of tens to hundreds of milliseconds. It only matters for very short-lived programs, such as a one-line REPL input. It also applies to programs where the passes made execution slower (`sieve`), where the compile cost buys nothing.

## What this is not

An honest list, because the point of the project is the pipeline, not a claim to be a product.

- **Not production-ready.** It is a learning-grade language implementation built to be correct, tested and measured, not to be depended on.
- **A deliberately tiny language.** No structs, enums or pattern matching; no user-defined types; no tuples; no modules or imports; no FFI; no I/O beyond `print`; no concurrency; no `break`/`continue`; no string indexing, slicing or even string length. Arrays are homogeneous. No type classes, so comparison is polymorphic at the type level and fails at runtime for closures and NaN ordering.
- **No forward references and no mutual recursion** at the top level (pass a function as a parameter instead).
- **Closures capture by value.** There are no shared mutable upvalue cells; two closures from one scope do not see each other's writes.
- **Type inference limits.** Rank-1 polymorphism only; no polymorphic recursion; the value restriction costs polymorphism for non-syntactic-value `let`s.
- **The collector is stop-the-world and non-moving**, with no generations and no incremental or concurrent marking. It triggers on object *count*, not bytes, so a few huge arrays do not provoke collections. Handle-based references cost a check per dereference.
- **The register allocator does not spill** and uses single-interval live ranges (no splitting), so it can waste a register across a hole.
- **The optimiser is intra-procedural.** No inlining, no loop-invariant code motion, no common-subexpression elimination, no loop inversion, no tail-call elimination. Copy propagation is block-local.
- **The VM is a plain `match` interpreter** (no computed goto, no superinstructions beyond compare-and-branch, no JIT). Parser nesting is limited to 64 levels; the tree-walker is limited to 5,000 call depth (the VM to 100,000).
- **The tree-walking baseline resolves variables by name at runtime.** A tree-walker that resolved variables to slots ahead of time would be faster than this one, and that comparison is *not* made here, so the VM speedup above is against a straightforward interpreter, not the best possible one.
- **Not fuzzed with `cargo-fuzz`.** The substitute is `proptest`: arbitrary-text and token-soup parser properties, plus the differential generators. A coverage-guided fuzzer would likely find more.
- **Miri was not run** (see above).
- **Benchmarks were taken on one shared machine**; treat the absolute numbers as indicative and the ratios as the result.

## Repository layout

```text
src/            the compiler, VM, collector, interpreter, REPL and CLI
tests/          e2e.rs, differential.rs, typecheck.rs, parser_props.rs
benches/        criterion benchmarks and the programs they run
examples/       tour.ember and fib.ember
scripts/        bench_report.py (criterion output -> README tables)
```

## License

MIT; see [LICENSE](LICENSE).
