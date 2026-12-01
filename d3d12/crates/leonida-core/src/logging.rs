//! One tracing setup for every binary.
//!
//! Filter with `LEONIDA_LOG` (falls back to `RUST_LOG`), e.g.
//! `LEONIDA_LOG=leonida_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

fn resolve_filter(default_level: &str, env: impl Fn(&str) -> Option<String>) -> EnvFilter {
    let parse = |key: &str| {
        env(key)
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .and_then(|v| EnvFilter::try_new(v).ok())
    };
    parse("LEONIDA_LOG")
        .or_else(|| parse("RUST_LOG"))
        .unwrap_or_else(|| EnvFilter::new(default_level))
}

pub fn init(default_level: &str) {
    let filter = resolve_filter(default_level, |k| std::env::var(k).ok());
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_invalid_leonida_log_falls_back_to_rust_log_or_default() {
        let filter = resolve_filter("info", |k| match k {
            "LEONIDA_LOG" => Some(String::new()),
            "RUST_LOG" => Some("warn".into()),
            _ => None,
        });
        assert_eq!(filter.to_string(), "warn");

        let filter = resolve_filter("info", |k| match k {
            "LEONIDA_LOG" => Some("   ".into()),
            "RUST_LOG" => Some(String::new()),
            _ => None,
        });
        assert_eq!(filter.to_string(), "info");

        let filter = resolve_filter("info", |k| match k {
            "LEONIDA_LOG" => Some("invalid[filter".into()),
            "RUST_LOG" => Some("debug".into()),
            _ => None,
        });
        assert_eq!(filter.to_string(), "debug");
    }
}
