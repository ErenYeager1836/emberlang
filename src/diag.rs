//! Diagnostics: structured errors that render with a source line and a caret.
//!
//! Every phase of the compiler reports failures as a [`Diagnostic`] carrying a
//! primary [`Span`]. Rendering is centralised here so that a type error and a
//! parse error look identical to the user.

use crate::span::{SourceMap, Span};
use std::fmt;

/// Which phase produced a diagnostic. Used only for the `error[...]` tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Lex,
    Parse,
    Type,
    Lower,
    Runtime,
}

impl Phase {
    fn tag(self) -> &'static str {
        match self {
            Phase::Lex => "lex",
            Phase::Parse => "parse",
            Phase::Type => "type",
            Phase::Lower => "lower",
            Phase::Runtime => "runtime",
        }
    }
}

/// An additional span annotated with a note, rendered under the primary one.
#[derive(Clone, Debug)]
pub struct Label {
    pub span: Span,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub phase: Phase,
    pub message: String,
    pub span: Span,
    /// Short text printed directly beside the caret.
    pub caret_note: Option<String>,
    /// Secondary spans, e.g. "the other branch has type int".
    pub labels: Vec<Label>,
    /// Free-form advice printed after the snippet.
    pub notes: Vec<String>,
}

impl Diagnostic {
    pub fn new(phase: Phase, span: Span, message: impl Into<String>) -> Self {
        Diagnostic {
            phase,
            message: message.into(),
            span,
            caret_note: None,
            labels: Vec::new(),
            notes: Vec::new(),
        }
    }

    pub fn with_caret_note(mut self, note: impl Into<String>) -> Self {
        self.caret_note = Some(note.into());
        self
    }

    pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
        });
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    /// Render the diagnostic against a source map:
    ///
    /// ```text
    /// error[type]: type mismatch
    ///  --> prog.ember:3:11
    ///   |
    /// 3 |   let x = 1 + true;
    ///   |               ^^^^ expected int, found bool
    ///   |
    ///   = note: `+` operates on int
    /// ```
    pub fn render(&self, sm: &SourceMap) -> String {
        let mut out = String::new();
        let lc = sm.line_col(self.span.lo);
        out.push_str(&format!("error[{}]: {}\n", self.phase.tag(), self.message));
        out.push_str(&format!(" --> {}:{}:{}\n", sm.name(), lc.line, lc.col));
        // Width of the line-number gutter, sized to the largest line we print.
        let max_line = self
            .labels
            .iter()
            .map(|l| sm.line_col(l.span.lo).line)
            .chain(std::iter::once(lc.line))
            .max()
            .unwrap_or(lc.line);
        let gutter = max_line.to_string().len();
        let pad = " ".repeat(gutter);

        out.push_str(&format!("{pad} |\n"));
        render_snippet(
            &mut out,
            sm,
            self.span,
            self.caret_note.as_deref(),
            gutter,
            '^',
        );
        for label in &self.labels {
            out.push_str(&format!("{pad} |\n"));
            render_snippet(&mut out, sm, label.span, Some(&label.message), gutter, '-');
        }
        out.push_str(&format!("{pad} |\n"));
        for note in &self.notes {
            out.push_str(&format!("{pad} = note: {note}\n"));
        }
        out
    }
}

fn render_snippet(
    out: &mut String,
    sm: &SourceMap,
    span: Span,
    note: Option<&str>,
    gutter: usize,
    marker: char,
) {
    let lc = sm.line_col(span.lo);
    let text = sm.line_text(lc.line);
    let num = lc.line.to_string();
    out.push_str(&format!("{:>gutter$} | {}\n", num, text, gutter = gutter));

    // The caret run is clamped to the end of the primary line: a span that
    // crosses a newline (e.g. a multi-line block) only gets underlined on its
    // first line, which keeps the output readable.
    let end_lc = sm.line_col(span.hi);
    let span_chars = if end_lc.line == lc.line {
        (end_lc.col.saturating_sub(lc.col)).max(1)
    } else {
        (text.chars().count() as u32 + 1)
            .saturating_sub(lc.col)
            .max(1)
    };

    let indent = " ".repeat(gutter);
    let lead = " ".repeat(lc.col.saturating_sub(1) as usize);
    let carets: String = std::iter::repeat(marker)
        .take(span_chars as usize)
        .collect();
    match note {
        Some(n) => out.push_str(&format!("{indent} | {lead}{carets} {n}\n")),
        None => out.push_str(&format!("{indent} | {lead}{carets}\n")),
    }
}

impl fmt::Display for Diagnostic {
    /// Span-free rendering, for contexts with no source map to hand.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}]: {}", self.phase.tag(), self.message)
    }
}

impl std::error::Error for Diagnostic {}

/// Render a batch of diagnostics, newline-separated.
pub fn render_all(diags: &[Diagnostic], sm: &SourceMap) -> String {
    diags
        .iter()
        .map(|d| d.render(sm))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_caret_under_the_right_columns() {
        let src = "let a = 1;\nlet b = 1 + true;\n";
        let sm = SourceMap::new("prog.ember", src);
        // Span of `true` on line 2.
        let lo = src.find("true").unwrap() as u32;
        let d = Diagnostic::new(Phase::Type, Span::new(lo, lo + 4), "type mismatch")
            .with_caret_note("expected int, found bool")
            .with_note("`+` operates on int");
        let text = d.render(&sm);
        assert!(text.contains("error[type]: type mismatch"), "{text}");
        assert!(text.contains("--> prog.ember:2:13"), "{text}");
        assert!(text.contains("2 | let b = 1 + true;"), "{text}");
        assert!(
            text.contains("  |             ^^^^ expected int, found bool"),
            "{text}"
        );
        assert!(text.contains("= note: `+` operates on int"), "{text}");
    }

    #[test]
    fn secondary_labels_render() {
        let src = "if x { 1 } else { true }";
        let sm = SourceMap::new("m", src);
        let d = Diagnostic::new(Phase::Type, Span::new(18, 22), "if branches disagree")
            .with_label(Span::new(7, 8), "this branch has type int");
        let text = d.render(&sm);
        assert!(text.contains("^^^^"), "{text}");
        assert!(text.contains("- this branch has type int"), "{text}");
    }

    #[test]
    fn multiline_span_is_clamped_to_first_line() {
        let src = "fn f() {\n  1\n}";
        let sm = SourceMap::new("m", src);
        let d = Diagnostic::new(Phase::Parse, Span::new(0, src.len() as u32), "bad fn");
        let text = d.render(&sm);
        // Must not spill carets across the whole file.
        let caret_line = text.lines().find(|l| l.contains('^')).unwrap();
        assert!(caret_line.matches('^').count() <= src.lines().next().unwrap().len() + 1);
    }

    #[test]
    fn gutter_widens_for_large_line_numbers() {
        let src = "\n".repeat(120) + "let x = 1;";
        let sm = SourceMap::new("m", &src);
        let lo = src.find("let").unwrap() as u32;
        let d = Diagnostic::new(Phase::Parse, Span::new(lo, lo + 3), "oops");
        let text = d.render(&sm);
        assert!(text.contains("121 | let x = 1;"), "{text}");
    }
}
