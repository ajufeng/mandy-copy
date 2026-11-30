//! Zero-external-dependency `tracing::Subscriber` for `leonida-vk` writing structured logs
//! strictly to `stderr` (never `stdout`, preserving `--json` output).
//!
//! Filter precedence: `LEONIDA_VK_LOG` -> `RUST_LOG` -> default `warn`.
//! Supports global levels (`off`, `error`, `warn`, `info`, `debug`, `trace`) as well as
//! comma-separated module/target overrides (e.g., `warn,vk_linux_hle=debug,leonida_vk=info`).

use std::fmt::{self, Write as _};
use std::io::{self, Write as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Parsed log level filter supporting optional target prefix directives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LogFilter {
    default_level: Option<Level>,
    directives: Vec<(String, Option<Level>)>,
}

impl LogFilter {
    /// Parses a filter string such as `"warn"`, `"info"`, `"off"`, or
    /// `"warn,vk_linux_hle=debug,leonida_vk=trace"`.
    pub(crate) fn parse(spec: &str) -> Self {
        let mut default_level = Some(Level::WARN);
        let mut directives: Vec<(String, Option<Level>)> = Vec::new();
        for raw_part in spec.split(',') {
            let part = raw_part.trim();
            if part.is_empty() {
                continue;
            }
            if let Some((target, lvl_str)) = part.split_once('=') {
                let target = target.trim();
                if !target.is_empty()
                    && let Some(parsed) = parse_level_token(lvl_str.trim())
                {
                    directives.push((target.to_owned(), parsed));
                }
            } else if let Some(parsed) = parse_level_token(part) {
                default_level = parsed;
            }
        }
        // Sort longest target prefix first so most-specific directive wins cleanly.
        directives.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        Self {
            default_level,
            directives,
        }
    }

    /// Resolves filter from `LEONIDA_VK_LOG` -> `RUST_LOG` -> `"warn"`.
    pub(crate) fn from_env() -> Self {
        if let Ok(val) = std::env::var("LEONIDA_VK_LOG")
            && !val.trim().is_empty()
        {
            return Self::parse(&val);
        }
        if let Ok(val) = std::env::var("RUST_LOG")
            && !val.trim().is_empty()
        {
            return Self::parse(&val);
        }
        Self::parse("warn")
    }

    /// Returns whether an event with `target` and `level` passes this filter.
    pub(crate) fn allows(&self, target: &str, level: &Level) -> bool {
        let max_level = self
            .directives
            .iter()
            .find(|(prefix, _)| {
                target == prefix
                    || target
                        .strip_prefix(prefix.as_str())
                        .is_some_and(|rest| rest.starts_with("::"))
            })
            .map(|(_, lvl)| *lvl)
            .unwrap_or(self.default_level);
        match max_level {
            Some(max) => *level <= max,
            None => false,
        }
    }
}

fn parse_level_token(tok: &str) -> Option<Option<Level>> {
    if tok.eq_ignore_ascii_case("off") || tok.eq_ignore_ascii_case("none") {
        Some(None)
    } else if tok.eq_ignore_ascii_case("error") {
        Some(Some(Level::ERROR))
    } else if tok.eq_ignore_ascii_case("warn") || tok.eq_ignore_ascii_case("warning") {
        Some(Some(Level::WARN))
    } else if tok.eq_ignore_ascii_case("info") {
        Some(Some(Level::INFO))
    } else if tok.eq_ignore_ascii_case("debug") {
        Some(Some(Level::DEBUG))
    } else if tok.eq_ignore_ascii_case("trace") {
        Some(Some(Level::TRACE))
    } else {
        None
    }
}

struct StderrTracingSubscriber {
    filter: LogFilter,
    start: Instant,
    next_span_id: AtomicU64,
}

impl StderrTracingSubscriber {
    fn new(filter: LogFilter) -> Self {
        Self {
            filter,
            start: Instant::now(),
            next_span_id: AtomicU64::new(1),
        }
    }
}

struct FieldFormatter {
    message: Option<String>,
    fields: String,
}

impl FieldFormatter {
    fn new() -> Self {
        Self {
            message: None,
            fields: String::new(),
        }
    }

    fn push_kv(&mut self, name: &str, val: fmt::Arguments<'_>) {
        if name == "message" {
            let mut s = String::new();
            let _ = s.write_fmt(val);
            self.message = Some(s);
        } else {
            if !self.fields.is_empty() {
                self.fields.push(' ');
            }
            let _ = write!(self.fields, "{name}={val}");
        }
    }
}

impl Visit for FieldFormatter {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.push_kv(field.name(), format_args!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.push_kv(field.name(), format_args!("{value}"));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push_kv(field.name(), format_args!("{value}"));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push_kv(field.name(), format_args!("{value}"));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push_kv(field.name(), format_args!("{value}"));
    }
}

impl Subscriber for StderrTracingSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.filter.allows(metadata.target(), metadata.level())
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        let raw = self.next_span_id.fetch_add(1, Ordering::Relaxed).max(1);
        Id::from_u64(raw)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        if !self.filter.allows(meta.target(), meta.level()) {
            return;
        }
        let mut visitor = FieldFormatter::new();
        event.record(&mut visitor);
        let elapsed_ms = self.start.elapsed().as_millis();
        let lvl = match *meta.level() {
            Level::ERROR => "ERROR",
            Level::WARN => "WARN ",
            Level::INFO => "INFO ",
            Level::DEBUG => "DEBUG",
            Level::TRACE => "TRACE",
        };
        let mut line = String::with_capacity(128);
        let _ = write!(line, "[{elapsed_ms:>7}ms {lvl} {}]", meta.target());
        if let Some(msg) = visitor.message {
            line.push(' ');
            line.push_str(&msg);
        }
        if !visitor.fields.is_empty() {
            line.push(' ');
            line.push_str(&visitor.fields);
        }
        line.push('\n');
        let mut err = io::stderr().lock();
        let _ = err.write_all(line.as_bytes());
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// Installs the global zero-dependency stderr `tracing::Subscriber` (idempotent; ignores
/// already-set errors).
pub(crate) fn init_stderr_tracing() {
    let sub = StderrTracingSubscriber::new(LogFilter::from_env());
    let _ = tracing::subscriber::set_global_default(sub);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_filter_parses_levels_and_target_directives() {
        let f = LogFilter::parse("warn,vk_linux_hle=debug,leonida_vk::native_exec=trace");
        assert!(f.allows("other_crate", &Level::ERROR));
        assert!(f.allows("other_crate", &Level::WARN));
        assert!(!f.allows("other_crate", &Level::INFO));
        assert!(f.allows("vk_linux_hle::kernelbase", &Level::DEBUG));
        assert!(!f.allows("vk_linux_hle::kernelbase", &Level::TRACE));
        assert!(f.allows("leonida_vk::native_exec", &Level::TRACE));

        let off = LogFilter::parse("off");
        assert!(!off.allows("leonida_vk", &Level::ERROR));
    }
}
