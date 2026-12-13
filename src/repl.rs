//! The interactive session.
//!
//! A [`Session`] keeps one type environment, one function table, one VM and
//! one heap alive across inputs, so a definition made on one line is usable on
//! the next -- including closures, which refer to their code by function index
//! and therefore need every later input to extend the same table.
//!
//! Each input is handled transactionally. It is parsed, type-checked against a
//! *clone* of the checker, and only on success is the real checker replaced,
//! the code lowered and run. A type error therefore cannot leave a name in the
//! environment that has no value behind it.
//!
//! Re-defining a name is allowed here (it is the point of a REPL) and gives it
//! a *new* global slot; functions defined earlier keep seeing the old one.
//!
//! A bare expression is bound to `it` and printed with its type, unless it is
//! of type `()`.

use crate::ast::{Expr, Ident, Program, Stmt, StmtKind};
use crate::codegen::{self, CodegenConfig};
use crate::diag;
use crate::driver::SharedBuf;
use crate::infer::Checker;
use crate::lexer::{self, TokenKind};
use crate::lower::Lowerer;
use crate::opt::{self, OptConfig};
use crate::parser;
use crate::span::SourceMap;
use crate::vm::{Vm, VmConfig};
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

pub struct Session {
    checker: Checker,
    lowerer: Lowerer,
    vm: Vm,
    opt: OptConfig,
    codegen: CodegenConfig,
}

/// What the session wants shown after an input.
#[derive(Debug, PartialEq, Eq)]
pub enum Reply {
    /// Nothing to show.
    Silent,
    /// Lines to print, one per definition / the value of an expression.
    Lines(Vec<String>),
}

impl Session {
    /// `out` receives whatever the program `print`s.
    pub fn new(out: Box<dyn Write>) -> Session {
        let mut checker = Checker::new();
        checker.set_allow_redefinition(true);
        let empty = crate::bytecode::Chunk {
            funcs: Vec::new(),
            consts: Vec::new(),
            entry: 0,
            n_globals: 0,
            global_names: Vec::new(),
        };
        Session {
            checker,
            lowerer: Lowerer::new(),
            vm: Vm::new(empty, out, VmConfig::default()),
            opt: OptConfig::all(),
            codegen: CodegenConfig::default(),
        }
    }

    /// Evaluate one input. `Err` carries a fully rendered message.
    pub fn eval(&mut self, input: &str) -> Result<Reply, String> {
        let sm = SourceMap::new("<repl>", input);
        let mut program = self.parse(input, &sm)?;
        let bare_expr = self.bind_trailing_expression(&mut program);

        // Type-check against a clone so a failure leaves the session intact.
        let mut trial = self.checker.clone();
        let defined = match trial.check_incremental(&program) {
            Ok(d) => d,
            Err(errs) => return Err(diag::render_all(&errs, &sm)),
        };
        self.checker = trial;

        let ir = self.lowerer.lower_more(&program);
        let mut ir = ir;
        opt::optimize(&mut ir, self.opt);
        let chunk =
            codegen::generate(&ir, self.codegen).map_err(|e| format!("error[codegen]: {e}"))?;
        self.vm.load_chunk(chunk);
        self.vm.run().map_err(|e| e.to_string())?;

        let mut lines = Vec::new();
        for (name, ty) in defined {
            let Some(v) = self.vm.global(&name) else {
                continue;
            };
            let shown = self.vm.heap().format(v);
            if bare_expr && name == "it" {
                if ty != "()" {
                    lines.push(format!("{shown} : {ty}"));
                }
            } else {
                lines.push(format!("{name} : {ty} = {shown}"));
            }
        }
        Ok(if lines.is_empty() {
            Reply::Silent
        } else {
            Reply::Lines(lines)
        })
    }

    /// The type of an expression, without running it.
    pub fn type_of(&mut self, expr_src: &str) -> Result<String, String> {
        let src = format!("let it = {expr_src};");
        let sm = SourceMap::new("<repl>", src.as_str());
        let program = self.parse(&src, &sm)?;
        let mut trial = self.checker.clone();
        match trial.check_incremental(&program) {
            Ok(d) => Ok(d.into_iter().next().map(|(_, t)| t).unwrap_or_default()),
            Err(errs) => Err(diag::render_all(&errs, &sm)),
        }
    }

    fn parse(&self, input: &str, sm: &SourceMap) -> Result<Program, String> {
        let (program, errs) = parser::parse(input);
        if errs.is_empty() {
            return Ok(program);
        }
        // Forgive a missing final semicolon, which is natural to omit when
        // typing `let x = 1`.
        let trimmed = input.trim_end();
        if !trimmed.ends_with(';') && !trimmed.ends_with('}') {
            let with_semi = format!("{trimmed};");
            let (p2, e2) = parser::parse(&with_semi);
            if e2.is_empty() {
                return Ok(p2);
            }
        }
        Err(diag::render_all(&errs, sm))
    }

    /// If the input ends in a bare expression, rewrite it to `let it = ..;` so
    /// its value can be read back. Returns whether it did.
    fn bind_trailing_expression(&self, program: &mut Program) -> bool {
        let Some(last) = program.stmts.last_mut() else {
            return false;
        };
        let StmtKind::Expr(e) = &last.kind else {
            return false;
        };
        let e: Expr = e.clone();
        let span = e.span;
        *last = Stmt {
            kind: StmtKind::Let {
                name: Ident::new("it", span),
                ty: None,
                init: e,
                recursive: false,
            },
            span,
        };
        true
    }
}

/// Does `input` look unfinished (an unclosed bracket)? Then the REPL should
/// read another line rather than report a parse error.
pub fn needs_more_input(input: &str) -> bool {
    let (toks, _) = lexer::lex(input);
    let mut depth = 0i32;
    for t in &toks {
        match t.kind {
            TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => depth += 1,
            TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => depth -= 1,
            _ => {}
        }
    }
    depth > 0
}

const HELP: &str = "\
Enter a definition (`let x = 1;`, `fn f(a) { a }`) or an expression.
  :type <expr>   show an expression's type without evaluating it
  :help          this text
  :quit          leave (or Ctrl-D)
";

/// Run the REPL on stdin/stdout.
pub fn run_stdio() -> ExitCode {
    let stdin = io::stdin();
    let mut session = Session::new(Box::new(io::stdout()));
    println!(
        "emberlang {} -- :help for help, :quit to leave",
        env!("CARGO_PKG_VERSION")
    );
    let mut buf = String::new();
    loop {
        print!("{}", if buf.is_empty() { ">> " } else { ".. " });
        let _ = io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => {
                println!();
                return ExitCode::SUCCESS;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
        if buf.is_empty() {
            let t = line.trim();
            if t == ":quit" || t == ":q" {
                return ExitCode::SUCCESS;
            }
            if t == ":help" {
                print!("{HELP}");
                continue;
            }
            if let Some(rest) = t.strip_prefix(":type") {
                match session.type_of(rest.trim()) {
                    Ok(t) => println!("{t}"),
                    Err(e) => eprint!("{e}"),
                }
                continue;
            }
            if t.is_empty() {
                continue;
            }
        }
        buf.push_str(&line);
        if needs_more_input(&buf) {
            continue;
        }
        let input = std::mem::take(&mut buf);
        match session.eval(&input) {
            Ok(Reply::Silent) => {}
            Ok(Reply::Lines(ls)) => ls.iter().for_each(|l| println!("{l}")),
            Err(e) => eprint!(
                "{}",
                if e.ends_with('\n') {
                    e
                } else {
                    format!("{e}\n")
                }
            ),
        }
        let _ = io::stdout().flush();
    }
}

/// A session whose program output is captured, for tests.
pub fn captured() -> (Session, SharedBuf) {
    let buf = SharedBuf::new();
    (Session::new(Box::new(buf.clone())), buf)
}
