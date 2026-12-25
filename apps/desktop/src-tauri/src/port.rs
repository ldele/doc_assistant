//! Which program holds the engine's port (ADR-062, choice 6). Read with Windows' own tools, by
//! full path and without a console window, as `engine::end_tree` runs `taskkill`.

use std::net::TcpListener;
use std::time::{Duration, Instant};

/// The engine's port (`apps/api/__main__.py`), fixed in the frontend and the CSP too.
pub const API_PORT: u16 = 8001;

/// The engine's executable, in this version and in every earlier one that shipped as a program of
/// its own. A holder with this name is an engine of this app.
pub const ENGINE_EXE: &str = "doc-assistant-api.exe";

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Holder {
    pub pid: u32,
    pub name: String,
    /// An engine of this app that no open window is using: one an earlier launch left behind.
    pub ours: bool,
    /// An engine of this app, and another window of the app is open: it is that window's.
    pub other_window: bool,
}

pub fn is_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// Wait until nothing listens on `port`, and say whether that came. Windows can hold a port for a
/// moment after its process is gone.
pub fn wait_until_free(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    loop {
        if is_free(port) {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The process listening on `port` in `netstat -ano`'s table. The state's word is translated in
/// other languages of Windows, so a listener is known by its foreign address, whose port is 0.
fn listener_pid(table: &str, port: u16) -> Option<u32> {
    let ends = format!(":{port}");
    table.lines().find_map(|line| {
        let columns: Vec<&str> = line.split_whitespace().collect();
        let listens = columns.len() >= 5
            && columns[0].eq_ignore_ascii_case("TCP")
            && columns[1].ends_with(&ends)
            && columns[2].ends_with(":0");
        listens.then(|| columns.last()?.parse().ok()).flatten()
    })
}

/// The names and process ids in `tasklist /FO CSV /NH`. With nothing to list it prints a sentence,
/// which has no quoted columns.
fn listed_tasks(csv: &str) -> Vec<(String, u32)> {
    csv.lines()
        .filter_map(|line| {
            let mut columns = line.trim().strip_prefix('"')?.split("\",\"");
            let name = columns.next()?.to_string();
            let pid = columns.next()?.trim_end_matches('"').parse().ok()?;
            Some((name, pid))
        })
        .collect()
}

fn describe(name: String, pid: u32, another_window: bool) -> Holder {
    let engine = name.eq_ignore_ascii_case(ENGINE_EXE);
    Holder {
        pid,
        name,
        ours: engine && !another_window,
        other_window: engine && another_window,
    }
}

#[cfg(windows)]
pub fn system32(tool: &str) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".into());
    let mut command =
        std::process::Command::new(std::path::Path::new(&root).join("System32").join(tool));
    command
        .stdin(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);
    command
}

#[cfg(windows)]
fn output_of(tool: &str, args: &[&str]) -> String {
    system32(tool)
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

/// The program listening on `port`, or `None` when none can be named.
#[cfg(windows)]
pub fn holder(port: u16) -> Option<Holder> {
    let pid = listener_pid(&output_of("netstat.exe", &["-ano", "-p", "TCP"]), port)?;
    let one = output_of(
        "tasklist.exe",
        &["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"],
    );
    let name = listed_tasks(&one)
        .into_iter()
        .find_map(|(name, found)| (found == pid).then_some(name))?;
    Some(describe(name, pid, another_window_is_open()))
}

/// Whether this program runs a second time: its engine is then in use, not left behind.
#[cfg(windows)]
fn another_window_is_open() -> bool {
    let Some(own) = std::env::current_exe()
        .ok()
        .and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()))
    else {
        return true; // cannot tell: nothing is ended
    };
    let filter = format!("IMAGENAME eq {own}");
    listed_tasks(&output_of(
        "tasklist.exe",
        &["/FI", &filter, "/FO", "CSV", "/NH"],
    ))
    .iter()
    .any(|(_, pid)| *pid != std::process::id())
}

#[cfg(not(windows))]
pub fn holder(_port: u16) -> Option<Holder> {
    None // the app ships for Windows only; elsewhere the port is said to be taken, by no name
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = "\r\nConnexions actives\r\n\r\n  Proto  Adresse locale         Adresse distante       État\r\n  TCP    127.0.0.1:18001        0.0.0.0:0              LISTENING       11\r\n  TCP    127.0.0.1:8001         127.0.0.1:51000        ESTABLISHED     12\r\n  TCP    127.0.0.1:51000        127.0.0.1:8001         ESTABLISHED     13\r\n  TCP    127.0.0.1:8001         0.0.0.0:0              ABHÖREN         4242\r\n";

    #[test]
    fn the_listener_is_found_in_any_language_and_never_a_client_or_a_longer_port() {
        assert_eq!(listener_pid(TABLE, 8001), Some(4242));
        assert_eq!(listener_pid(TABLE, 51000), None);
        assert_eq!(listener_pid(TABLE, 80), None);
        assert_eq!(listener_pid("", 8001), None);
    }

    #[test]
    fn a_task_is_read_with_its_name_and_nothing_from_a_sentence() {
        let csv = "\"my, own tool.exe\",\"4242\",\"Console\",\"1\",\"12,345 K\"\r\n";
        assert_eq!(listed_tasks(csv), vec![("my, own tool.exe".into(), 4242)]);
        assert!(listed_tasks("INFO: No tasks are running which match.").is_empty());
    }

    #[test]
    fn only_an_engine_no_window_uses_is_ours_to_end() {
        let left = describe("Doc-Assistant-API.exe".into(), 1, false);
        assert!(left.ours && !left.other_window);
        let used = describe(ENGINE_EXE.into(), 1, true);
        assert!(!used.ours && used.other_window);
        let other = describe("python.exe".into(), 1, false);
        assert!(!other.ours && !other.other_window);
    }

    #[test]
    fn a_taken_port_is_not_waited_for_past_the_time_given() {
        let held = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = held.local_addr().unwrap().port();
        assert!(!wait_until_free(port, Duration::from_millis(150)));
        drop(held);
        assert!(wait_until_free(port, Duration::from_secs(5)));
    }

    /// The real tools, on a port this test holds itself.
    #[cfg(windows)]
    #[test]
    fn this_very_process_is_named_as_the_holder_of_its_own_port() {
        let held = TcpListener::bind("127.0.0.1:0").unwrap();
        let found = holder(held.local_addr().unwrap().port()).expect("a holder");
        assert_eq!(found.pid, std::process::id());
        assert!(found.name.to_lowercase().ends_with(".exe"));
        assert!(!found.ours);
    }
}
