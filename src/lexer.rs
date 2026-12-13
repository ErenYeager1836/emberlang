//! Hand-written lexer.
//!
//! Produces a flat `Vec<Token>` terminated by a single [`TokenKind::Eof`], so
//! the parser can always peek without bounds checks. Every token carries an
//! exact [`Span`]; literal payloads are decoded eagerly (numbers parsed,
//! string escapes resolved) so later phases never re-read the source text.
//!
//! Lexing is fallible but *total*: on an unexpected character it records a
//! diagnostic, skips the character, and keeps going, so a single typo does not
//! hide the rest of the file's errors.

use crate::diag::{Diagnostic, Phase};
use crate::span::Span;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    // Literals
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),

    // Keywords
    Let,
    Fn,
    If,
    Else,
    While,
    Return,
    True,
    False,

    // Integer arithmetic
    Plus,
    Minus,
    Star,
    Slash,
    Percent,

    // Float arithmetic (distinct operators: emberlang has no operator overloading)
    PlusDot,
    MinusDot,
    StarDot,
    SlashDot,

    // String concatenation
    PlusPlus,

    // Comparison
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,

    // Logic
    AmpAmp,
    PipePipe,
    Bang,

    // Misc
    Eq,
    Arrow,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Colon,
    Eof,
}

impl TokenKind {
    /// Human-readable name used in "expected X, found Y" messages.
    pub fn describe(&self) -> String {
        match self {
            TokenKind::Int(n) => format!("integer `{n}`"),
            TokenKind::Float(x) => format!("float `{x}`"),
            TokenKind::Str(_) => "string literal".to_string(),
            TokenKind::Ident(s) => format!("identifier `{s}`"),
            other => format!("`{}`", other.text()),
        }
    }

    /// The exact source spelling for fixed tokens.
    pub fn text(&self) -> &'static str {
        match self {
            TokenKind::Int(_) => "<int>",
            TokenKind::Float(_) => "<float>",
            TokenKind::Str(_) => "<string>",
            TokenKind::Ident(_) => "<ident>",
            TokenKind::Let => "let",
            TokenKind::Fn => "fn",
            TokenKind::If => "if",
            TokenKind::Else => "else",
            TokenKind::While => "while",
            TokenKind::Return => "return",
            TokenKind::True => "true",
            TokenKind::False => "false",
            TokenKind::Plus => "+",
            TokenKind::Minus => "-",
            TokenKind::Star => "*",
            TokenKind::Slash => "/",
            TokenKind::Percent => "%",
            TokenKind::PlusDot => "+.",
            TokenKind::MinusDot => "-.",
            TokenKind::StarDot => "*.",
            TokenKind::SlashDot => "/.",
            TokenKind::PlusPlus => "++",
            TokenKind::EqEq => "==",
            TokenKind::BangEq => "!=",
            TokenKind::Lt => "<",
            TokenKind::LtEq => "<=",
            TokenKind::Gt => ">",
            TokenKind::GtEq => ">=",
            TokenKind::AmpAmp => "&&",
            TokenKind::PipePipe => "||",
            TokenKind::Bang => "!",
            TokenKind::Eq => "=",
            TokenKind::Arrow => "->",
            TokenKind::LParen => "(",
            TokenKind::RParen => ")",
            TokenKind::LBrace => "{",
            TokenKind::RBrace => "}",
            TokenKind::LBracket => "[",
            TokenKind::RBracket => "]",
            TokenKind::Comma => ",",
            TokenKind::Semi => ";",
            TokenKind::Colon => ":",
            TokenKind::Eof => "end of input",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind.describe())
    }
}

pub struct Lexer<'src> {
    src: &'src str,
    bytes: &'src [u8],
    pos: usize,
    tokens: Vec<Token>,
    errors: Vec<Diagnostic>,
}

/// Lex a whole source string. Returns the tokens plus any diagnostics; tokens
/// are still usable (with gaps) when diagnostics are non-empty, which lets the
/// driver report lex and parse errors from one run.
pub fn lex(src: &str) -> (Vec<Token>, Vec<Diagnostic>) {
    let mut lx = Lexer::new(src);
    lx.run();
    (lx.tokens, lx.errors)
}

impl<'src> Lexer<'src> {
    pub fn new(src: &'src str) -> Self {
        Lexer {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            tokens: Vec::new(),
            errors: Vec::new(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, off: usize) -> Option<u8> {
        self.bytes.get(self.pos + off).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        // Advance by one full UTF-8 scalar so `pos` never lands mid-character.
        self.pos += utf8_len(b);
        Some(b)
    }

    fn eat(&mut self, b: u8) -> bool {
        if self.peek() == Some(b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn push(&mut self, kind: TokenKind, lo: usize) {
        self.tokens.push(Token {
            kind,
            span: Span::new(lo as u32, self.pos as u32),
        });
    }

    fn error(&mut self, span: Span, msg: impl Into<String>) {
        self.errors.push(Diagnostic::new(Phase::Lex, span, msg));
    }

    fn run(&mut self) {
        loop {
            self.skip_trivia();
            let lo = self.pos;
            let Some(b) = self.peek() else { break };
            match b {
                b'0'..=b'9' => self.number(lo),
                b'"' => self.string(lo),
                b'_' | b'a'..=b'z' | b'A'..=b'Z' => self.ident(lo),
                _ => self.operator(lo),
            }
        }
        let end = self.src.len() as u32;
        self.tokens.push(Token {
            kind: TokenKind::Eof,
            span: Span::new(end, end),
        });
    }

    /// Whitespace, line comments and nestable block comments.
    fn skip_trivia(&mut self) {
        loop {
            match self.peek() {
                Some(b) if b.is_ascii_whitespace() => {
                    self.pos += 1;
                }
                Some(b'/') if self.peek_at(1) == Some(b'/') => {
                    while let Some(b) = self.peek() {
                        if b == b'\n' {
                            break;
                        }
                        self.pos += utf8_len(b);
                    }
                }
                Some(b'/') if self.peek_at(1) == Some(b'*') => {
                    let lo = self.pos;
                    self.pos += 2;
                    let mut depth = 1usize;
                    while depth > 0 {
                        match self.peek() {
                            None => {
                                let span = Span::new(lo as u32, self.pos as u32);
                                self.error(span, "unterminated block comment");
                                return;
                            }
                            Some(b'*') if self.peek_at(1) == Some(b'/') => {
                                self.pos += 2;
                                depth -= 1;
                            }
                            Some(b'/') if self.peek_at(1) == Some(b'*') => {
                                self.pos += 2;
                                depth += 1;
                            }
                            Some(b) => self.pos += utf8_len(b),
                        }
                    }
                }
                _ => return,
            }
        }
    }

    /// Integer or float literal. `_` is allowed as a digit separator. A float
    /// requires at least one digit after the `.`, which keeps `1.` from
    /// silently lexing as `1.0` and leaves room for a future `.` operator.
    fn number(&mut self, lo: usize) {
        let mut is_float = false;
        while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') && matches!(self.peek_at(1), Some(b'0'..=b'9')) {
            is_float = true;
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
                self.pos += 1;
            }
        }
        // Exponent, e.g. 1e9 / 1.5e-3. Only consumed when it is well formed so
        // that `1else` does not get eaten.
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let mut look = 1;
            if matches!(self.peek_at(look), Some(b'+' | b'-')) {
                look += 1;
            }
            if matches!(self.peek_at(look), Some(b'0'..=b'9')) {
                is_float = true;
                self.pos += look;
                while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
                    self.pos += 1;
                }
            }
        }

        let raw: String = self.src[lo..self.pos]
            .chars()
            .filter(|&c| c != '_')
            .collect();
        let span = Span::new(lo as u32, self.pos as u32);
        if is_float {
            match raw.parse::<f64>() {
                Ok(v) => self.push(TokenKind::Float(v), lo),
                Err(_) => {
                    self.error(span, format!("invalid float literal `{raw}`"));
                    self.push(TokenKind::Float(0.0), lo);
                }
            }
        } else {
            match raw.parse::<i64>() {
                Ok(v) => self.push(TokenKind::Int(v), lo),
                Err(_) => {
                    self.error(
                        span,
                        format!("integer literal `{raw}` does not fit in a 64-bit int"),
                    );
                    self.push(TokenKind::Int(0), lo);
                }
            }
        }
    }

    fn string(&mut self, lo: usize) {
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let Some(b) = self.peek() else {
                self.error(
                    Span::new(lo as u32, self.pos as u32),
                    "unterminated string literal",
                );
                break;
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    break;
                }
                b'\n' => {
                    // Strings do not span lines: report at the newline and stop,
                    // which localises the error instead of swallowing the file.
                    self.error(
                        Span::new(lo as u32, self.pos as u32),
                        "unterminated string literal",
                    );
                    break;
                }
                b'\\' => {
                    let esc_lo = self.pos;
                    self.pos += 1;
                    match self.bump() {
                        Some(b'n') => out.push('\n'),
                        Some(b't') => out.push('\t'),
                        Some(b'r') => out.push('\r'),
                        Some(b'0') => out.push('\0'),
                        Some(b'\\') => out.push('\\'),
                        Some(b'"') => out.push('"'),
                        Some(_) => {
                            let span = Span::new(esc_lo as u32, self.pos as u32);
                            let text = self.src[esc_lo..self.pos].to_string();
                            self.error(span, format!("unknown escape sequence `{text}`"));
                        }
                        None => {
                            self.error(
                                Span::new(lo as u32, self.pos as u32),
                                "unterminated string literal",
                            );
                            break;
                        }
                    }
                }
                _ => {
                    let ch_lo = self.pos;
                    self.pos += utf8_len(b);
                    out.push_str(&self.src[ch_lo..self.pos]);
                }
            }
        }
        self.push(TokenKind::Str(out), lo);
    }

    fn ident(&mut self, lo: usize) {
        while matches!(
            self.peek(),
            Some(b'_' | b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9')
        ) {
            self.pos += 1;
        }
        let word = &self.src[lo..self.pos];
        let kind = match word {
            "let" => TokenKind::Let,
            "fn" => TokenKind::Fn,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "return" => TokenKind::Return,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            other => TokenKind::Ident(other.to_string()),
        };
        self.push(kind, lo);
    }

    fn operator(&mut self, lo: usize) {
        let b = self.bump().expect("operator called at eof");
        let kind = match b {
            b'+' => {
                if self.eat(b'.') {
                    TokenKind::PlusDot
                } else if self.eat(b'+') {
                    TokenKind::PlusPlus
                } else {
                    TokenKind::Plus
                }
            }
            b'-' => {
                if self.eat(b'.') {
                    TokenKind::MinusDot
                } else if self.eat(b'>') {
                    TokenKind::Arrow
                } else {
                    TokenKind::Minus
                }
            }
            b'*' => {
                if self.eat(b'.') {
                    TokenKind::StarDot
                } else {
                    TokenKind::Star
                }
            }
            b'/' => {
                if self.eat(b'.') {
                    TokenKind::SlashDot
                } else {
                    TokenKind::Slash
                }
            }
            b'%' => TokenKind::Percent,
            b'=' => {
                if self.eat(b'=') {
                    TokenKind::EqEq
                } else {
                    TokenKind::Eq
                }
            }
            b'!' => {
                if self.eat(b'=') {
                    TokenKind::BangEq
                } else {
                    TokenKind::Bang
                }
            }
            b'<' => {
                if self.eat(b'=') {
                    TokenKind::LtEq
                } else {
                    TokenKind::Lt
                }
            }
            b'>' => {
                if self.eat(b'=') {
                    TokenKind::GtEq
                } else {
                    TokenKind::Gt
                }
            }
            b'&' => {
                if self.eat(b'&') {
                    TokenKind::AmpAmp
                } else {
                    let span = Span::new(lo as u32, self.pos as u32);
                    self.errors.push(
                        Diagnostic::new(Phase::Lex, span, "unexpected `&`")
                            .with_note("emberlang has no bitwise operators; did you mean `&&`?"),
                    );
                    return;
                }
            }
            b'|' => {
                if self.eat(b'|') {
                    TokenKind::PipePipe
                } else {
                    let span = Span::new(lo as u32, self.pos as u32);
                    self.errors.push(
                        Diagnostic::new(Phase::Lex, span, "unexpected `|`")
                            .with_note("emberlang has no bitwise operators; did you mean `||`?"),
                    );
                    return;
                }
            }
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b':' => TokenKind::Colon,
            _ => {
                let span = Span::new(lo as u32, self.pos as u32);
                let text = self.src[lo..self.pos].to_string();
                self.error(span, format!("unexpected character `{text}`"));
                return;
            }
        };
        self.push(kind, lo);
    }
}

/// Length in bytes of the UTF-8 scalar starting with `b`.
fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        // Continuation or invalid lead byte: advance one to guarantee progress.
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lex and assert no diagnostics, returning kinds without the trailing Eof.
    fn kinds(src: &str) -> Vec<TokenKind> {
        let (toks, errs) = lex(src);
        assert!(errs.is_empty(), "unexpected lex errors: {errs:?}");
        let mut k: Vec<_> = toks.into_iter().map(|t| t.kind).collect();
        assert_eq!(k.pop(), Some(TokenKind::Eof));
        k
    }

    fn errs(src: &str) -> Vec<String> {
        let (_, errs) = lex(src);
        errs.into_iter().map(|e| e.message).collect()
    }

    #[test]
    fn always_ends_with_exactly_one_eof() {
        let (toks, _) = lex("");
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].kind, TokenKind::Eof);
        assert_eq!(toks[0].span, Span::new(0, 0));
    }

    #[test]
    fn keywords_are_not_identifiers() {
        use TokenKind::*;
        assert_eq!(
            kinds("let fn if else while return true false"),
            vec![Let, Fn, If, Else, While, Return, True, False]
        );
        // ...but words that merely start with a keyword are identifiers.
        assert_eq!(
            kinds("lets ifx returns"),
            vec![
                Ident("lets".into()),
                Ident("ifx".into()),
                Ident("returns".into())
            ]
        );
    }

    #[test]
    fn integer_literals_with_separators() {
        assert_eq!(
            kinds("0 7 1_000_000"),
            vec![
                TokenKind::Int(0),
                TokenKind::Int(7),
                TokenKind::Int(1_000_000)
            ]
        );
    }

    #[test]
    fn float_literals_and_exponents() {
        assert_eq!(
            kinds("1.5 0.25 1e9 1.5e-3 2E+2"),
            vec![
                TokenKind::Float(1.5),
                TokenKind::Float(0.25),
                TokenKind::Float(1e9),
                TokenKind::Float(1.5e-3),
                TokenKind::Float(2E+2),
            ]
        );
    }

    #[test]
    fn trailing_dot_is_not_a_float() {
        // `1.` must not lex as a float; the `.` is simply an unexpected char.
        let (toks, errs) = lex("1.");
        assert_eq!(toks[0].kind, TokenKind::Int(1));
        assert_eq!(errs.len(), 1);
        assert!(errs[0].message.contains("unexpected character `.`"));
    }

    #[test]
    fn exponent_marker_does_not_eat_a_keyword() {
        // `1else` is Int(1) then `else`, not a malformed exponent.
        assert_eq!(kinds("1else"), vec![TokenKind::Int(1), TokenKind::Else]);
    }

    #[test]
    fn integer_overflow_is_reported_not_panicked() {
        let msgs = errs("99999999999999999999999");
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].contains("does not fit in a 64-bit int"), "{msgs:?}");
    }

    #[test]
    fn operator_maximal_munch() {
        use TokenKind::*;
        // The tricky overlaps: + +. ++ / - -. -> / = == / ! != / < <= / > >=
        assert_eq!(
            kinds("+ +. ++ - -. -> * *. / /. % = == ! != < <= > >= && ||"),
            vec![
                Plus, PlusDot, PlusPlus, Minus, MinusDot, Arrow, Star, StarDot, Slash, SlashDot,
                Percent, Eq, EqEq, Bang, BangEq, Lt, LtEq, Gt, GtEq, AmpAmp, PipePipe
            ]
        );
    }

    #[test]
    fn float_ops_lex_without_spaces() {
        use TokenKind::*;
        assert_eq!(
            kinds("a+.b"),
            vec![Ident("a".into()), PlusDot, Ident("b".into())]
        );
        assert_eq!(kinds("1.0+.2.0"), vec![Float(1.0), PlusDot, Float(2.0)]);
    }

    #[test]
    fn punctuation() {
        use TokenKind::*;
        assert_eq!(
            kinds("(){}[],;:"),
            vec![LParen, RParen, LBrace, RBrace, LBracket, RBracket, Comma, Semi, Colon]
        );
    }

    #[test]
    fn line_and_nested_block_comments() {
        assert_eq!(
            kinds("1 // two\n3"),
            vec![TokenKind::Int(1), TokenKind::Int(3)]
        );
        assert_eq!(
            kinds("1 /* a /* nested */ still */ 3"),
            vec![TokenKind::Int(1), TokenKind::Int(3)]
        );
        // A line comment at EOF without a newline must terminate.
        assert_eq!(kinds("1 // end"), vec![TokenKind::Int(1)]);
    }

    #[test]
    fn unterminated_block_comment_is_an_error() {
        let msgs = errs("1 /* oops");
        assert_eq!(msgs, vec!["unterminated block comment"]);
    }

    #[test]
    fn string_escapes_are_decoded() {
        assert_eq!(
            kinds(r#" "a\nb\tc\\d\"e" "#),
            vec![TokenKind::Str("a\nb\tc\\d\"e".into())]
        );
    }

    #[test]
    fn unknown_escape_is_reported() {
        let msgs = errs(r#" "a\qb" "#);
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].contains("unknown escape sequence"), "{msgs:?}");
    }

    #[test]
    fn unterminated_string_at_newline_and_eof() {
        assert_eq!(errs("\"abc"), vec!["unterminated string literal"]);
        // A string broken by a newline is reported at the newline, then lexing
        // resumes on the next line -- so the dangling quote there is a second,
        // genuinely separate error rather than cascade noise.
        assert_eq!(
            errs("\"abc\ndef\""),
            vec!["unterminated string literal", "unterminated string literal"]
        );
    }

    #[test]
    fn unterminated_string_error_points_at_the_opening_quote() {
        let (_, e) = lex("let s = \"oops;");
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].span.lo, 8);
    }

    #[test]
    fn spans_are_exact() {
        let (toks, _) = lex("let x = 42;");
        let spans: Vec<_> = toks.iter().map(|t| (t.span.lo, t.span.hi)).collect();
        assert_eq!(
            spans,
            vec![(0, 3), (4, 5), (6, 7), (8, 10), (10, 11), (11, 11)]
        );
    }

    #[test]
    fn spans_are_exact_across_comments_and_newlines() {
        let src = "// hi\nfoo  bar";
        let (toks, _) = lex(src);
        assert_eq!(
            &src[toks[0].span.lo as usize..toks[0].span.hi as usize],
            "foo"
        );
        assert_eq!(
            &src[toks[1].span.lo as usize..toks[1].span.hi as usize],
            "bar"
        );
    }

    #[test]
    fn single_ampersand_and_pipe_suggest_the_doubled_form() {
        let (_, e) = lex("a & b");
        assert_eq!(e.len(), 1);
        assert!(e[0].notes[0].contains("&&"), "{:?}", e[0].notes);
        let (_, e) = lex("a | b");
        assert!(e[0].notes[0].contains("||"), "{:?}", e[0].notes);
    }

    #[test]
    fn recovers_and_keeps_lexing_after_a_bad_character() {
        // The `#` is skipped; tokens either side still come through.
        let (toks, e) = lex("1 # 2");
        assert_eq!(e.len(), 1);
        let ks: Vec<_> = toks.iter().map(|t| t.kind.clone()).collect();
        assert_eq!(
            ks,
            vec![TokenKind::Int(1), TokenKind::Int(2), TokenKind::Eof]
        );
    }

    #[test]
    fn non_ascii_does_not_split_a_character_or_hang() {
        // Multi-byte input must terminate and produce one error per scalar.
        let (toks, e) = lex("é");
        assert_eq!(toks.len(), 1); // just Eof
        assert_eq!(e.len(), 1);
        assert!(e[0].message.contains('é'), "{:?}", e[0].message);
    }

    #[test]
    fn non_ascii_inside_a_string_is_preserved() {
        assert_eq!(kinds("\"héllo ☃\""), vec![TokenKind::Str("héllo ☃".into())]);
    }

    #[test]
    fn describe_is_human_readable() {
        assert_eq!(TokenKind::Int(3).describe(), "integer `3`");
        assert_eq!(TokenKind::Ident("x".into()).describe(), "identifier `x`");
        assert_eq!(TokenKind::LBrace.describe(), "`{`");
        assert_eq!(TokenKind::Eof.describe(), "`end of input`");
        assert_eq!(TokenKind::While.text(), "while");
    }
}
