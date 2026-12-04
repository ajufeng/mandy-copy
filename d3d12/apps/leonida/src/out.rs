//! Output that a stream the reader has left does not turn into a panic.
//!
//! `println!` and `eprintln!` panic when their write fails, and a write fails
//! for good once the pipe's reader is gone: a launcher that closes the pipe it
//! started the run with, a `| head` that has stopped reading. That would end a
//! run with a panic on its next line of progress, the title still running
//! behind it, with nothing said of the title's own exit.
//!
//! [`say!`] and [`say_err!`] write the same text through [`line_to`] and drop a
//! failed write instead, as `run::report_watch` already did for its watched
//! values.

use std::io::{self, Write};

/// Writes `args` and its newline to `out`, dropping a failed write: a stream
/// the write cannot reach is not a reason to end the process. The whole line is
/// formatted first and written with one `write_all`: `write_fmt` would write a
/// piece per literal and per argument and a separate one for the newline, and a
/// writer outside this stream's lock could land between them.
pub(crate) fn line_to(mut out: impl Write, args: std::fmt::Arguments<'_>) {
    let mut text = args.to_string();
    text.push('\n');
    let _ = out.write_all(text.as_bytes());
}

/// One line to stdout, dropped if stdout cannot be written (see [`say!`]).
pub(crate) fn line(args: std::fmt::Arguments<'_>) {
    line_to(io::stdout().lock(), args);
}

/// One line to stderr, dropped if stderr cannot be written (see [`say_err!`]).
pub(crate) fn line_err(args: std::fmt::Arguments<'_>) {
    line_to(io::stderr().lock(), args);
}

/// `println!`'s text, one line to stdout, with a failed write dropped.
macro_rules! say {
    ($($arg:tt)*) => {
        $crate::out::line(format_args!($($arg)*))
    };
}

/// `eprintln!`'s text, one line to stderr, with a failed write dropped.
macro_rules! say_err {
    ($($arg:tt)*) => {
        $crate::out::line_err(format_args!($($arg)*))
    };
}

pub(crate) use {say, say_err};

#[cfg(test)]
mod tests {
    use super::line_to;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    /// The write end of a pipe whose reader is gone: a child that exits takes
    /// its read end with it, as a launcher closing the pipe does.
    fn closed_pipe() -> std::process::ChildStdin {
        let mut child = Command::new(std::env::current_exe().expect("this test's own executable"))
            .arg("--list")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the child that holds the pipe's read end");
        let pipe = child.stdin.take().expect("the pipe's write end");
        child.wait().expect("wait for the child to close its end");
        pipe
    }

    #[test]
    fn a_line_to_a_closed_pipe_is_dropped_not_a_panic() {
        let mut pipe = closed_pipe();
        // The premise: the pipe really is closed, and a write straight to it
        // fails, which is what `println!` panics on.
        assert!(
            pipe.write_all(b"probe").is_err(),
            "expected writing to a pipe whose reader has gone to fail"
        );
        // What `say!` and `say_err!` write through: the same failed write, dropped.
        line_to(pipe, format_args!("a line nobody reads {}", 1));
    }
}
