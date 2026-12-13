//! Source positions.
//!
//! A [`Span`] is a half-open byte range `[lo, hi)` into the source text. Byte
//! offsets are cheap to carry around in tokens and AST nodes; they are resolved
//! to human-facing line/column pairs only when a diagnostic is actually
//! rendered (see [`SourceMap`]).

use std::fmt;

/// A half-open byte range into a source file.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub lo: u32,
    pub hi: u32,
}

impl Span {
    pub const fn new(lo: u32, hi: u32) -> Self {
        Span { lo, hi }
    }

    /// A zero-width span, used for compiler-synthesised nodes.
    pub const fn dummy() -> Self {
        Span { lo: 0, hi: 0 }
    }

    /// The smallest span covering both `self` and `other`.
    pub fn merge(self, other: Span) -> Span {
        Span {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    pub fn len(self) -> u32 {
        self.hi.saturating_sub(self.lo)
    }

    pub fn is_empty(self) -> bool {
        self.hi <= self.lo
    }
}

impl fmt::Debug for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.lo, self.hi)
    }
}

/// A 1-based line/column pair. Columns count *characters*, not bytes, so that
/// the caret in a diagnostic lines up for non-ASCII source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineCol {
    pub line: u32,
    pub col: u32,
}

/// Owns a source file's text plus a precomputed table of line-start offsets,
/// which turns span resolution into a binary search.
pub struct SourceMap {
    name: String,
    src: String,
    /// Byte offset of the first character of each line.
    line_starts: Vec<u32>,
}

impl SourceMap {
    pub fn new(name: impl Into<String>, src: impl Into<String>) -> Self {
        let src: String = src.into();
        let mut line_starts = vec![0u32];
        for (i, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push(i as u32 + 1);
            }
        }
        SourceMap {
            name: name.into(),
            src,
            line_starts,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn source(&self) -> &str {
        &self.src
    }

    /// Resolve a byte offset to a 1-based line and column.
    pub fn line_col(&self, offset: u32) -> LineCol {
        let offset = offset.min(self.src.len() as u32);
        // `partition_point` gives the number of line starts <= offset, which is
        // exactly the 1-based line number.
        let line_idx = self.line_starts.partition_point(|&s| s <= offset) - 1;
        let line_start = self.line_starts[line_idx] as usize;
        let col = self.src[line_start..offset as usize].chars().count() as u32 + 1;
        LineCol {
            line: line_idx as u32 + 1,
            col,
        }
    }

    /// The text of a 1-based line number, without its trailing newline.
    pub fn line_text(&self, line: u32) -> &str {
        let idx = (line as usize).saturating_sub(1);
        if idx >= self.line_starts.len() {
            return "";
        }
        let start = self.line_starts[idx] as usize;
        let end = self
            .line_starts
            .get(idx + 1)
            .map(|&e| e as usize)
            .unwrap_or(self.src.len());
        self.src[start..end].trim_end_matches(['\n', '\r'])
    }

    /// The source text a span covers.
    pub fn snippet(&self, span: Span) -> &str {
        let lo = (span.lo as usize).min(self.src.len());
        let hi = (span.hi as usize).min(self.src.len());
        if lo > hi {
            return "";
        }
        &self.src[lo..hi]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_col_first_line() {
        let sm = SourceMap::new("t", "let x = 1;\nlet y = 2;\n");
        assert_eq!(sm.line_col(0), LineCol { line: 1, col: 1 });
        assert_eq!(sm.line_col(4), LineCol { line: 1, col: 5 });
    }

    #[test]
    fn line_col_second_line() {
        let sm = SourceMap::new("t", "let x = 1;\nlet y = 2;\n");
        assert_eq!(sm.line_col(11), LineCol { line: 2, col: 1 });
        assert_eq!(sm.line_col(15), LineCol { line: 2, col: 5 });
    }

    #[test]
    fn line_col_at_eof() {
        let sm = SourceMap::new("t", "ab");
        assert_eq!(sm.line_col(2), LineCol { line: 1, col: 3 });
        // Clamped rather than panicking.
        assert_eq!(sm.line_col(99), LineCol { line: 1, col: 3 });
    }

    #[test]
    fn columns_count_characters_not_bytes() {
        // "héllo" - the 'é' is two bytes, so the byte offset of 'l' is 3 but it
        // is the 3rd character.
        let sm = SourceMap::new("t", "héllo");
        assert_eq!(sm.line_col(3), LineCol { line: 1, col: 3 });
    }

    #[test]
    fn line_text_strips_newline() {
        let sm = SourceMap::new("t", "alpha\nbeta\r\ngamma");
        assert_eq!(sm.line_text(1), "alpha");
        assert_eq!(sm.line_text(2), "beta");
        assert_eq!(sm.line_text(3), "gamma");
        assert_eq!(sm.line_text(99), "");
    }

    #[test]
    fn span_merge_and_snippet() {
        let sm = SourceMap::new("t", "abcdef");
        let a = Span::new(1, 2);
        let b = Span::new(4, 5);
        assert_eq!(a.merge(b), Span::new(1, 5));
        assert_eq!(sm.snippet(a.merge(b)), "bcde");
        assert_eq!(Span::new(3, 3).len(), 0);
        assert!(Span::dummy().is_empty());
    }
}
