use crate::lexer::{self, Kind};

const TEST_ATTRIBUTES: [&str; 4] = ["test", "bench", "should_panic", "ignore"];
const TEST_CONFIGURATIONS: [&str; 3] = ["test", "doctest", "doc"];
const REASON: &str = "reason";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub line: usize,
    pub message: String,
}

pub struct Lines {
    starts: Vec<usize>,
}

impl Lines {
    pub fn new(source: &str) -> Self {
        let mut starts = vec![0];
        starts.extend(source.match_indices('\n').map(|(index, _)| index + 1));
        Lines { starts }
    }

    pub fn line(&self, offset: usize) -> usize {
        let line = self.starts.partition_point(|&start| start <= offset);
        assert!(line >= 1);
        line
    }
}

type Significant<'a> = (Kind, &'a str, usize);

pub fn check_rust(source: &str) -> Vec<Finding> {
    let lines = Lines::new(source);
    let tokens = match lexer::lex(source) {
        Ok(tokens) => tokens,
        Err(error) => {
            let message = format!("cannot lex: {}", error.message);
            return vec![Finding { line: lines.line(error.offset), message }];
        }
    };
    let mut findings: Vec<Finding> = tokens
        .iter()
        .filter(|token| token.kind == Kind::Comment)
        .map(|token| Finding {
            line: lines.line(token.start),
            message: comment_kind(&source[token.start..token.end]).to_string(),
        })
        .collect();
    let significant: Vec<Significant> = tokens
        .iter()
        .filter(|token| !matches!(token.kind, Kind::Whitespace | Kind::Comment))
        .map(|token| (token.kind, &source[token.start..token.end], token.start))
        .collect();
    for index in 0..significant.len() {
        let found = attribute(&significant, index).or_else(|| configuration_macro(&significant, index));
        if let Some(message) = found {
            findings.push(Finding { line: lines.line(significant[index].2), message });
        }
    }
    findings
}

fn comment_kind(text: &str) -> &'static str {
    assert!(text.starts_with("//") || text.starts_with("/*"));
    let outer_line = text.starts_with("///") && !text.starts_with("////");
    let outer_block = text.starts_with("/**") && !text.starts_with("/***") && text != "/**/";
    if outer_line || outer_block || text.starts_with("//!") || text.starts_with("/*!") {
        "doc comment"
    } else {
        "comment"
    }
}

fn is_punct(token: Option<&Significant>, text: &str) -> bool {
    token.is_some_and(|token| token.0 == Kind::Punct && token.1 == text)
}

fn attribute(tokens: &[Significant], index: usize) -> Option<String> {
    if !is_punct(tokens.get(index), "#") {
        return None;
    }
    let mut open = index + 1;
    if is_punct(tokens.get(open), "!") {
        open += 1;
    }
    if !is_punct(tokens.get(open), "[") {
        return None;
    }
    let close = matching(tokens, open)?;
    let inner = &tokens[open + 1..close];
    let path = inner.iter().take_while(|token| token.0 == Kind::Ident || is_punct(Some(token), ":")).count();
    let first = inner[..path].iter().rev().find(|token| token.0 == Kind::Ident)?.1;
    let idents: Vec<&str> =
        inner.iter().filter(|token| token.0 == Kind::Ident).map(|token| token.1).collect();
    assert!(path <= inner.len() && idents.contains(&first));
    let reasons =
        inner.windows(2).filter(|pair| pair[0].1 == REASON && is_punct(Some(&pair[1]), "=")).count();
    if reasons > 0 {
        return Some(format!("{REASON} in an attribute: a comment"));
    }
    if TEST_ATTRIBUTES.contains(&first) {
        return Some(format!("#[{first}] attribute"));
    }
    if first == "doc" {
        return Some("doc attribute".to_string());
    }
    if idents.contains(&"missing_docs") {
        return Some("missing_docs lint attribute".to_string());
    }
    let configuration = matches!(first, "cfg" | "cfg_attr");
    if configuration && idents.iter().any(|ident| TEST_CONFIGURATIONS.contains(ident)) {
        return Some(format!("{first} attribute on a test or doc configuration"));
    }
    None
}

fn configuration_macro(tokens: &[Significant], index: usize) -> Option<String> {
    let name = tokens.get(index)?;
    if name.0 != Kind::Ident || name.1 != "cfg" || !is_punct(tokens.get(index + 1), "!") {
        return None;
    }
    if !is_punct(tokens.get(index + 2), "(") {
        return None;
    }
    let close = matching(tokens, index + 2)?;
    let inner = &tokens[index + 3..close];
    let test = inner.iter().any(|token| token.0 == Kind::Ident && TEST_CONFIGURATIONS.contains(&token.1));
    test.then(|| "cfg! on a test or doc configuration".to_string())
}

fn matching(tokens: &[Significant], open: usize) -> Option<usize> {
    assert!(open < tokens.len());
    let mut depth = 0usize;
    for (offset, token) in tokens[open..].iter().enumerate() {
        if token.0 != Kind::Punct {
            continue;
        }
        match token.1 {
            "[" | "(" | "{" => depth += 1,
            "]" | ")" | "}" => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(open + offset);
                }
            }
            _ => {}
        }
    }
    None
}

const SCRIPT_MODULES: [&str; 3] = ["node:fs", "node:wasi", "node:worker_threads"];
const SCRIPT_LOADERS: [&str; 4] = ["require", "createRequire", "getBuiltinModule", "eval"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Script<'a> {
    Word(&'a str),
    Literal(&'a str),
    Punct(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiteralEnd {
    Closed,
    Substitution,
    Open,
}

pub fn check_script(source: &str) -> Vec<Finding> {
    let lines = Lines::new(source);
    let (tokens, mut findings) = scan_script(source, &lines);
    for (index, &(token, offset)) in tokens.iter().enumerate() {
        let next = tokens.get(index + 1).map(|token| token.0);
        let after = tokens.get(index + 2).map(|token| token.0);
        let specifier = match (token, next, after) {
            (Script::Word("import"), Some(Script::Punct(b'.')), _) => continue,
            (Script::Word("import"), Some(Script::Punct(b'(')), Some(Script::Literal(text))) => Some(text),
            (Script::Word("import"), Some(Script::Punct(b'(')), _) => None,
            (Script::Word("import" | "from"), Some(Script::Literal(text)), _) => Some(text),
            _ => continue,
        };
        let message = match specifier {
            Some(text) if SCRIPT_MODULES.contains(&text) => continue,
            Some(text) => format!("import of {text:?}, which is not one of {SCRIPT_MODULES:?}"),
            None => "import of a computed module".to_string(),
        };
        findings.push(Finding { line: lines.line(offset), message });
    }
    for &(token, offset) in &tokens {
        let message = match token {
            Script::Word(word) if SCRIPT_LOADERS.contains(&word) => format!("{word}: a module loader"),
            Script::Punct(b'#') => "hash outside a string: a hashbang line or a private name".to_string(),
            _ => continue,
        };
        findings.push(Finding { line: lines.line(offset), message });
    }
    assert!(findings.len() <= 2 * tokens.len() + source.len());
    findings.sort_by_key(|finding| finding.line);
    findings
}

fn literal_end(bytes: &[u8], start: usize, quote: u8) -> (usize, LiteralEnd) {
    assert!(matches!(quote, b'\'' | b'"' | b'`'));
    assert!(start <= bytes.len());
    let mut position = start;
    for _ in start..bytes.len() {
        let Some(&byte) = bytes.get(position) else { break };
        let substitution = quote == b'`' && byte == b'$' && bytes.get(position + 1) == Some(&b'{');
        if byte == quote {
            return (position, LiteralEnd::Closed);
        } else if substitution {
            return (position, LiteralEnd::Substitution);
        } else if byte == b'\n' && quote != b'`' {
            return (position, LiteralEnd::Open);
        }
        position += if byte == b'\\' { 2 } else { 1 };
    }
    (bytes.len(), LiteralEnd::Open)
}

fn comment_end(bytes: &[u8], start: usize) -> usize {
    assert!(bytes[start] == b'/' && matches!(bytes.get(start + 1), Some(b'/' | b'*')));
    let rest = &bytes[start + 2..];
    let end = if bytes[start + 1] == b'/' {
        rest.iter().position(|&byte| byte == b'\n').map_or(bytes.len(), |at| start + 2 + at)
    } else {
        rest.windows(2).position(|pair| pair == b"*/").map_or(bytes.len(), |at| start + 4 + at)
    };
    assert!(end > start + 1 && end <= bytes.len());
    end
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'$' || byte >= 0x80
}

fn scan_script<'a>(source: &'a str, lines: &Lines) -> (Vec<(Script<'a>, usize)>, Vec<Finding>) {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut findings = Vec::new();
    let mut substitutions: Vec<usize> = Vec::new();
    let mut position = 0;
    for _ in 0..bytes.len() {
        let Some(&byte) = bytes.get(position) else { break };
        let start = position;
        let resumed = byte == b'}' && substitutions.last() == Some(&0);
        if resumed || matches!(byte, b'\'' | b'"' | b'`') {
            let (end, ended) = literal_end(bytes, start + 1, if resumed { b'`' } else { byte });
            tokens.push((Script::Literal(&source[start + 1..end]), start));
            match (resumed, ended) {
                (false, LiteralEnd::Substitution) => substitutions.push(0),
                (true, LiteralEnd::Closed) => {
                    substitutions.pop();
                }
                (_, LiteralEnd::Open) => {
                    findings.push(Finding { line: lines.line(start), message: "open string".to_string() });
                }
                _ => {}
            }
            position = end + if ended == LiteralEnd::Substitution { 2 } else { 1 };
        } else if byte == b'/' && matches!(bytes.get(start + 1), Some(b'/' | b'*')) {
            findings.push(Finding { line: lines.line(start), message: "comment".to_string() });
            position = comment_end(bytes, start);
        } else if is_word(byte) {
            position += bytes[start..].iter().take_while(|&&byte| is_word(byte)).count();
            tokens.push((Script::Word(&source[start..position]), start));
        } else {
            let depth = substitutions.last_mut();
            match (byte, depth) {
                (b'{', Some(depth)) => *depth += 1,
                (b'}', Some(depth)) => *depth -= 1,
                (b'/', _) => {
                    let message = "slash outside a string: a division or a regular expression".to_string();
                    findings.push(Finding { line: lines.line(start), message });
                }
                _ => {}
            }
            if !byte.is_ascii_whitespace() {
                tokens.push((Script::Punct(byte), start));
            }
            position += 1;
        }
    }
    assert!(position >= bytes.len());
    assert!(tokens.len() <= bytes.len());
    (tokens, findings)
}
