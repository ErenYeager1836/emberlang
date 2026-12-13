//! `emberlang` command-line interface.

use emberlang::driver::{self, Backend, CompileError, CompileOptions};
use emberlang::span::SourceMap;
use emberlang::vm::{Vm, VmConfig};
use emberlang::{ast, infer, lexer, parser};
use std::io::{self, Write};
use std::process::ExitCode;

const USAGE: &str = "\
emberlang - a small statically-typed language with HM inference and a register VM

USAGE:
    emberlang run <file> [options]       Compile and run a program
    emberlang check <file>               Type-check only
    emberlang dump <stage> <file> [opt]  Print an intermediate representation
    emberlang repl                       Start an interactive session
    emberlang --help | --version

RUN OPTIONS:
    --no-opt        Disable every IR pass and compare-and-branch fusion
    --tree-walk     Use the tree-walking interpreter instead of the VM
    --gc-stress     Collect before every allocation (slow; for debugging)
    --stats         Print optimiser and garbage-collector statistics to stderr

DUMP STAGES:
    tokens | ast | types | ir | bytecode        (`ir` and `bytecode` honour --no-opt)

EXIT STATUS:
    0 success   1 compile error   2 runtime error   64 usage error
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("--help") | Some("-h") | Some("help") => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("--version") | Some("-V") => {
            println!("emberlang {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("run") => cmd_run(&args[1..]),
        Some("check") => cmd_check(&args[1..]),
        Some("dump") => cmd_dump(&args[1..]),
        Some("repl") => emberlang::repl::run_stdio(),
        // `emberlang file.ember` is shorthand for `run`.
        Some(path) if !path.starts_with('-') => cmd_run(&args),
        Some(other) => usage_error(&format!("unknown option `{other}`")),
    }
}

fn usage_error(msg: &str) -> ExitCode {
    eprintln!("error: {msg}\n\n{USAGE}");
    ExitCode::from(64)
}

fn read(path: &str) -> Result<String, ExitCode> {
    std::fs::read_to_string(path).map_err(|e| {
        eprintln!("error: cannot read `{path}`: {e}");
        ExitCode::from(1)
    })
}

fn cmd_run(args: &[String]) -> ExitCode {
    let mut path = None;
    let mut opts = CompileOptions::default();
    let mut backend = Backend::Vm;
    let mut cfg = VmConfig::default();
    let mut stats = false;
    for a in args {
        match a.as_str() {
            "--no-opt" => opts = CompileOptions::unoptimized(),
            "--tree-walk" => backend = Backend::TreeWalk,
            "--gc-stress" => cfg.gc_stress = true,
            "--stats" => stats = true,
            s if s.starts_with('-') => return usage_error(&format!("unknown option `{s}`")),
            s => {
                if path.replace(s).is_some() {
                    return usage_error("only one input file is accepted");
                }
            }
        }
    }
    let Some(path) = path else {
        return usage_error("`run` needs a file");
    };
    let src = match read(path) {
        Ok(s) => s,
        Err(c) => return c,
    };
    let sm = SourceMap::new(path, src.clone());

    match backend {
        Backend::Vm => {
            let compiled = match driver::compile(&src, opts) {
                Ok(c) => c,
                Err(e) => return report_compile_error(&e, &sm),
            };
            if stats {
                eprintln!("{}", describe_opt(&compiled.opt_stats));
            }
            let mut vm = Vm::new(compiled.chunk, Box::new(io::stdout()), cfg);
            let res = vm.run();
            let _ = io::stdout().flush();
            if stats {
                eprintln!("{}", describe_gc(&vm.heap().stats()));
            }
            match res {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::from(2)
                }
            }
        }
        Backend::TreeWalk => {
            // Stream output directly: the driver's captured form would hide
            // it until exit.
            let outcome = driver::run_program(&src, backend, opts, cfg);
            print!("{}", outcome.output);
            let _ = io::stdout().flush();
            if stats {
                eprintln!("{}", describe_gc(&outcome.gc));
            }
            match outcome.failure {
                None => ExitCode::SUCCESS,
                Some(f) if f.kind == driver::FailureKind::Compile => {
                    eprint!("{}", f.message.replace("<input>", path));
                    ExitCode::from(1)
                }
                Some(f) => {
                    eprintln!("runtime error: {}", f.message);
                    ExitCode::from(2)
                }
            }
        }
    }
}

fn describe_opt(s: &emberlang::opt::OptStats) -> String {
    format!(
        "[opt] instructions {} -> {}, blocks {} -> {} (folded {}, branches folded {}, copies {}, dead removed {}, blocks removed {}, {} rounds)",
        s.instrs_before, s.instrs_after, s.blocks_before, s.blocks_after, s.folded,
        s.branches_folded, s.copies_propagated, s.dead_removed, s.blocks_removed, s.rounds
    )
}

fn describe_gc(g: &emberlang::gc::GcStats) -> String {
    format!(
        "[gc] allocated {}, freed {}, live {}, peak live {}, collections {}, slots {}, stale derefs {}",
        g.allocated, g.freed, g.live, g.peak_live, g.collections, g.slots, g.stale_derefs
    )
}

fn report_compile_error(e: &CompileError, sm: &SourceMap) -> ExitCode {
    eprint!("{}", e.render(sm));
    ExitCode::from(1)
}

fn cmd_check(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        return usage_error("`check` needs a file");
    };
    let src = match read(path) {
        Ok(s) => s,
        Err(c) => return c,
    };
    let sm = SourceMap::new(path, src.clone());
    let (program, errs) = parser::parse(&src);
    if !errs.is_empty() {
        eprint!("{}", emberlang::diag::render_all(&errs, &sm));
        return ExitCode::from(1);
    }
    match infer::check(&program) {
        Ok(info) => {
            for (name, _) in &info.top_level {
                if let Some(t) = info.show(name) {
                    println!("{name} : {t}");
                }
            }
            ExitCode::SUCCESS
        }
        Err(errs) => {
            eprint!("{}", emberlang::diag::render_all(&errs, &sm));
            ExitCode::from(1)
        }
    }
}

fn cmd_dump(args: &[String]) -> ExitCode {
    let (Some(stage), Some(path)) = (args.first(), args.get(1)) else {
        return usage_error("`dump` needs a stage and a file");
    };
    let no_opt = args.iter().any(|a| a == "--no-opt");
    let src = match read(path) {
        Ok(s) => s,
        Err(c) => return c,
    };
    let sm = SourceMap::new(path, src.clone());
    match stage.as_str() {
        "tokens" => {
            let (toks, errs) = lexer::lex(&src);
            for t in toks {
                let lc = sm.line_col(t.span.lo);
                println!("{}:{}\t{:?}", lc.line, lc.col, t.kind);
            }
            if errs.is_empty() {
                ExitCode::SUCCESS
            } else {
                eprint!("{}", emberlang::diag::render_all(&errs, &sm));
                ExitCode::from(1)
            }
        }
        "ast" => {
            let (program, errs) = parser::parse(&src);
            if !errs.is_empty() {
                eprint!("{}", emberlang::diag::render_all(&errs, &sm));
                return ExitCode::from(1);
            }
            for s in &program.stmts {
                println!("{}", ast::sexpr_stmt(s));
            }
            ExitCode::SUCCESS
        }
        "types" => cmd_check(&args[1..]),
        "ir" | "bytecode" => {
            let opts = if no_opt {
                CompileOptions::unoptimized()
            } else {
                CompileOptions::default()
            };
            match driver::compile(&src, opts) {
                Ok(c) => {
                    if stage == "ir" {
                        print!("{}", c.ir.render());
                    } else {
                        print!("{}", c.chunk.disassemble());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => report_compile_error(&e, &sm),
            }
        }
        other => usage_error(&format!("unknown dump stage `{other}`")),
    }
}
