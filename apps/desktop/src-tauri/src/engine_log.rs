//! The engine's log, in a file a person can open (KI-90) and in memory for the window that says
//! why no engine answers (ADR-062, choice 1). A release build has no console, so until this the
//! engine's lines went nowhere. The engine writes no key and no token to them.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const CURRENT: &str = "engine.log";
pub const PREVIOUS: &str = "engine.previous.log";

/// How much one file may hold before it becomes the previous one: a run of weeks must not fill
/// the disk, and two files of this size are still read by any editor.
const MOST_BYTES: u64 = 5 * 1024 * 1024;
/// What the window shows: enough for an error and what led to it.
const TAIL_LINES: usize = 40;
const TAIL_CHARS: usize = 400;

#[derive(Default)]
pub struct EngineLog {
    dir: Option<PathBuf>,
    file: Option<File>,
    written: u64,
    tail: VecDeque<String>,
}

impl EngineLog {
    /// Start this launch's log in `dir`, keeping the last one beside it. A folder that cannot be
    /// written leaves the lines in memory only: a log must never stop the app.
    pub fn open(dir: Option<PathBuf>) -> Self {
        let mut log = EngineLog {
            dir,
            ..Default::default()
        };
        log.turn_over();
        log
    }

    fn turn_over(&mut self) {
        self.file = None;
        self.written = 0;
        let Some(dir) = &self.dir else { return };
        let _ = fs::create_dir_all(dir);
        let current = dir.join(CURRENT);
        if current.is_file() {
            let _ = fs::rename(&current, dir.join(PREVIOUS));
        }
        self.file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&current)
            .ok();
    }

    pub fn line(&mut self, text: &str) {
        let text = without_colours(text.trim_end());
        if text.is_empty() {
            return;
        }
        if self.written > MOST_BYTES {
            self.turn_over();
        }
        if let Some(file) = &mut self.file {
            if writeln!(file, "{text}").is_ok() {
                self.written += text.len() as u64 + 1;
            }
        }
        if self.tail.len() == TAIL_LINES {
            self.tail.pop_front();
        }
        self.tail.push_back(text.chars().take(TAIL_CHARS).collect());
    }

    pub fn tail(&self) -> Vec<String> {
        self.tail.iter().cloned().collect()
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }
}

/// The text without terminal colour codes (`ESC [ … letter`), which a file and a window show as
/// noise.
fn without_colours(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            while chars.next().is_some_and(|c| !c.is_ascii_alphabetic()) {}
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of this test's own under the build folder; the name has a space and an accent.
    fn folder(name: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local/log tests é")
            .join(name);
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn read(dir: &Path, name: &str) -> String {
        fs::read_to_string(dir.join(name)).unwrap()
    }

    #[test]
    fn a_launch_keeps_the_log_of_the_one_before_it() {
        let dir = folder("rotation");
        for launch in ["first", "second", "third"] {
            EngineLog::open(Some(dir.clone())).line(launch);
        }
        assert_eq!(read(&dir, CURRENT), "third\n");
        assert_eq!(read(&dir, PREVIOUS), "second\n");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_long_run_turns_the_file_over_instead_of_growing_for_ever() {
        let dir = folder("size");
        let mut log = EngineLog::open(Some(dir.clone()));
        log.line("early");
        log.written = MOST_BYTES + 1;
        log.line("late");
        assert_eq!(read(&dir, CURRENT), "late\n");
        assert_eq!(read(&dir, PREVIOUS), "early\n");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_window_gets_the_last_lines_without_colours_or_endless_ones() {
        let mut log = EngineLog::open(None);
        for n in 0..TAIL_LINES + 5 {
            log.line(&format!("line {n}\r\n"));
        }
        log.line("\u{1b}[31merror\u{1b}[0m é");
        log.line("   ");
        log.line(&"x".repeat(5000));
        let tail = log.tail();
        assert_eq!(tail.len(), TAIL_LINES);
        assert_eq!(tail[TAIL_LINES - 2], "error é");
        assert_eq!(tail[TAIL_LINES - 1].len(), TAIL_CHARS);
    }

    #[test]
    fn a_folder_that_cannot_be_made_leaves_the_lines_in_memory() {
        let file = folder("not a folder");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, "x").unwrap();
        let mut log = EngineLog::open(Some(file.join("log")));
        log.line("still here");
        assert_eq!(log.tail(), vec!["still here"]);
        fs::remove_file(file).unwrap();
    }
}
