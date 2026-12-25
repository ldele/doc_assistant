//! The engine this launch runs: started, watched, ended, and started again on a person's press
//! (ADR-062). The window learns why no engine answers from here, by the `engine_state` command
//! and the `engine-state` event, since an engine that is not there cannot say so itself.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_shell::process::{CommandChild, CommandEvent, TerminatedPayload};
use tauri_plugin_shell::ShellExt;

use crate::engine_log::EngineLog;
use crate::library::read_choice;
use crate::port::{self, Holder, API_PORT};
use crate::LaunchToken;

/// The repairs the engine carries out at a start (`library_repair.ACTIONS`). Nothing else is ever
/// handed to it, whatever the window sends.
const REPAIRS: [&str; 4] = [
    "rebuild-index",
    "rebuild-library",
    "new-library",
    "reset-settings",
];

/// How long a start waits for the port of the engine before it.
const PORT_WAIT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Started, answering or not.
    #[default]
    Running,
    /// No engine to start: the developer runs one (`just api`).
    Development,
    /// An installed app whose engine is not there.
    NotInInstall,
    PortTaken,
    /// The remembered library folder holds no library (KI-86). Nothing was started on it.
    LibraryMissing,
    /// It ended by itself, or could not be started.
    Stopped,
}

#[derive(Default)]
struct Run {
    child: Option<CommandChild>,
    /// Counts starts and ends, so an event of an engine this shell has ended is known as old.
    launch: u64,
    state: State,
    detail: Option<String>,
    holder: Option<Holder>,
    /// The window has seen this engine's library open. Before that, an engine that ends was most
    /// likely ended by the library it was opening.
    opened: bool,
    /// Started without opening the library, after one that ended while it did.
    safe: bool,
    /// The app is closing: nothing is started any more.
    closing: bool,
}

/// The engine and its log (KI-71: ended when the app exits; KI-90: the log).
pub struct Engine {
    run: Mutex<Run>,
    log: Mutex<EngineLog>,
    /// One start at a time: a press during a start waits for it.
    starting: Mutex<()>,
}

/// What the window reads. Mirrored by `EngineState` in `src/lib/core/tauri.ts`.
#[derive(Clone, serde::Serialize)]
pub struct EngineState {
    state: State,
    detail: Option<String>,
    holder: Option<Holder>,
    port: u16,
    library: Option<String>,
    log: Vec<String>,
}

#[derive(Clone, Copy, Default)]
struct How<'a> {
    repair: Option<&'a str>,
    safe: bool,
}

/// A poisoned lock still guards sound data here: every writer sets whole fields.
fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|broken| broken.into_inner())
}

impl Engine {
    pub fn new(log_dir: Option<PathBuf>) -> Self {
        Engine {
            run: Mutex::default(),
            log: Mutex::new(EngineLog::open(log_dir)),
            starting: Mutex::default(),
        }
    }
}

/// End a process and everything it started. On Windows `taskkill /T` ends the tree, run from
/// System32 by full path and without a console window (checklist §6: no console window, ever).
#[cfg(windows)]
fn end_tree(pid: u32) -> bool {
    port::system32("taskkill.exe")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(not(windows))]
fn end_tree(_pid: u32) -> bool {
    false
}

/// End this launch's engine, if it runs, and forget it. It also exits by itself once this process
/// is gone (`DOC_PARENT_PID`, `apps/api/parent_watch.py`), for a crash where this never runs.
pub fn end(app: &AppHandle, closing: bool) {
    let Some(engine) = app.try_state::<Engine>() else {
        return;
    };
    let child = {
        let mut run = held(&engine.run);
        run.launch += 1;
        run.closing |= closing;
        run.child.take()
    };
    if let Some(child) = child {
        if !end_tree(child.pid()) {
            let _ = child.kill();
        }
    }
}

/// The frozen backend's executable inside the bundle: `<resources>/backend/doc-assistant-api`
/// (`scripts/build_sidecar.py` puts the one-dir build there). `None` in dev, where there is no
/// frozen build and the backend runs separately (`just api`).
pub fn bundled(app: &AppHandle) -> Option<PathBuf> {
    let name = if cfg!(windows) {
        port::ENGINE_EXE
    } else {
        "doc-assistant-api"
    };
    let exe = app.path().resource_dir().ok()?.join("backend").join(name);
    exe.is_file().then_some(exe)
}

fn snapshot(app: &AppHandle) -> EngineState {
    let engine = app.state::<Engine>();
    let run = held(&engine.run);
    let log = held(&engine.log).tail();
    EngineState {
        state: run.state,
        detail: run.detail.clone(),
        holder: run.holder.clone(),
        port: API_PORT,
        library: read_choice(app).data_home,
        log,
    }
}

fn say(app: &AppHandle, state: State, detail: Option<String>, holder: Option<Holder>) {
    {
        let engine = app.state::<Engine>();
        let mut run = held(&engine.run);
        run.state = state;
        run.detail = detail;
        run.holder = holder;
    }
    let _ = app.emit("engine-state", snapshot(app));
}

/// Whether the remembered folder holds a library. The same look as `open_library`'s.
pub fn holds_library(home: &str) -> bool {
    Path::new(home).join("library.db").is_file()
}

/// One start at a time, from the end of the engine before it to its own. Two presses close together
/// would otherwise both end nothing, and the second would find the first one's engine on the port
/// and show it as a program in the way. `first` says whether there is still something to start.
fn in_turn(turn: &Mutex<()>, first: impl FnOnce() -> bool, start: impl FnOnce()) {
    let _one = held(turn);
    if first() {
        start();
    }
}

/// Start the engine, or say why not. Blocks while it waits for the port; never call it on the
/// window's thread, and only inside [`in_turn`].
fn start(app: &AppHandle, how: How<'_>) {
    let engine = app.state::<Engine>();
    let Some(exe) = bundled(app) else {
        let state = if tauri::is_dev() {
            State::Development
        } else {
            State::NotInInstall
        };
        return say(app, state, None, None);
    };
    let library = read_choice(app).data_home;
    if library.as_deref().is_some_and(|home| !holds_library(home)) {
        return say(app, State::LibraryMissing, None, None);
    }
    if !port::wait_until_free(API_PORT, PORT_WAIT) {
        return say(app, State::PortTaken, None, port::holder(API_PORT));
    }
    let mut command = app
        .shell()
        .command(exe)
        .env("DOC_API_TOKEN", &app.state::<LaunchToken>().0)
        // The backend exits when this process does (KI-71).
        .env("DOC_PARENT_PID", std::process::id().to_string());
    for (name, value) in choices(library.as_deref(), how) {
        command = command.env(name, value);
    }
    // Under the lock, so an app that closes now either sees the engine and ends it, or is seen.
    let spawned = {
        let mut run = held(&engine.run);
        if run.closing {
            return;
        }
        command.spawn().map(|(events, child)| {
            run.launch += 1;
            run.child = Some(child);
            run.opened = false;
            run.safe = how.safe;
            (run.launch, events)
        })
    };
    let (launch, mut events) = match spawned {
        Ok(started) => started,
        Err(e) => return say(app, State::Stopped, Some(e.to_string()), None),
    };
    say(app, State::Running, None, None);
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = events.recv().await {
            match event {
                CommandEvent::Stderr(line) | CommandEvent::Stdout(line) => {
                    let line = String::from_utf8_lossy(&line).into_owned();
                    #[cfg(debug_assertions)]
                    eprintln!("[engine] {}", line.trim_end());
                    held(&app.state::<Engine>().log).line(&line);
                }
                CommandEvent::Terminated(how) => {
                    let app = app.clone();
                    // Starting it again waits for the port, so not on this runtime's thread.
                    tauri::async_runtime::spawn_blocking(move || ended(&app, launch, how));
                    return;
                }
                _ => {}
            }
        }
    });
}

/// What this start tells the engine, beyond the token and this process's id.
fn choices<'a>(library: Option<&'a str>, how: How<'a>) -> Vec<(&'static str, &'a str)> {
    let mut env = Vec::new();
    if let Some(home) = library {
        env.push(("DOC_DATA_DIR", home));
        // The second guard: the folder may go between the look above and the engine's own.
        env.push(("DOC_LIBRARY_MUST_EXIST", "1"));
    }
    if let Some(repair) = how.repair {
        env.push(("DOC_REPAIR", repair));
    }
    if how.safe {
        env.push(("DOC_SAFE_START", "1"));
    }
    env
}

/// The engine of start `launch` has ended. One that ended while it opened the library is started
/// once more without opening it, so that it can say what is wrong; any other end is told.
fn ended(app: &AppHandle, launch: u64, payload: TerminatedPayload) {
    let again = {
        let engine = app.state::<Engine>();
        let mut run = held(&engine.run);
        if run.launch != launch || run.closing {
            return; // ended by this shell
        }
        run.child = None;
        starts_again(run.opened, run.safe)
    };
    let said = exit_in_words(payload.code);
    held(&app.state::<Engine>().log).line(&format!("-- the engine ended: {said} --"));
    if again {
        let engine = app.state::<Engine>();
        let how = How {
            safe: true,
            ..How::default()
        };
        // A press that came while this waited has started one already.
        in_turn(
            &engine.starting,
            || held(&engine.run).launch == launch,
            || start(app, how),
        );
    } else {
        say(app, State::Stopped, Some(said), None);
    }
}

fn starts_again(opened: bool, safe: bool) -> bool {
    !opened && !safe
}

/// Windows' own codes for a crash are read in hexadecimal; an ordinary one is a small number.
fn exit_in_words(code: Option<i32>) -> String {
    match code {
        Some(code @ 0..=255) => format!("exit code {code}"),
        Some(code) => format!("exit code {:#010X}", code as u32),
        None => "ended by the system".into(),
    }
}

fn start_again(app: &AppHandle, how: How<'_>) {
    let first = || {
        end(app, false);
        true
    };
    in_turn(&app.state::<Engine>().starting, first, || start(app, how));
}

/// Run something that may wait on a thread that may be waited on.
pub async fn off_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| e.to_string())
}

/// The first start of this launch, behind the window's back so that it is drawn at once.
pub fn launch(app: AppHandle) {
    std::thread::spawn(move || {
        let engine = app.state::<Engine>();
        // A press before this one's turn has started one already.
        in_turn(
            &engine.starting,
            || held(&engine.run).launch == 0,
            || start(&app, How::default()),
        );
    });
}

/// Start the engine again on the library now remembered (`library::open_library`).
pub fn restart(app: &AppHandle) {
    start_again(app, How::default());
}

/// Whether an engine of this launch runs.
pub fn runs(app: &AppHandle) -> bool {
    held(&app.state::<Engine>().run).child.is_some()
}

#[tauri::command]
pub fn engine_state(app: AppHandle) -> EngineState {
    snapshot(&app)
}

/// End the engine and start it again, with one repair to carry out first or none.
#[tauri::command]
pub async fn restart_engine(app: AppHandle, repair: Option<String>) -> Result<(), String> {
    let repair = match repair {
        Some(asked) => Some(
            REPAIRS
                .into_iter()
                .find(|known| *known == asked)
                .ok_or(format!("{asked} is not a repair"))?,
        ),
        None => None,
    };
    if bundled(&app).is_none() && tauri::is_dev() {
        return Err("there is no bundled engine to start again (development)".into());
    }
    off_thread(move || {
        start_again(
            &app,
            How {
                repair,
                safe: false,
            },
        )
    })
    .await
}

/// *End it and try again*: end an engine of this app that no window uses, then start this one.
/// Looked up again here, since the program on the port may have changed since the window was told.
#[tauri::command]
pub async fn end_port_holder(app: AppHandle) -> Result<(), String> {
    off_thread(move || {
        if let Some(found) = port::holder(API_PORT) {
            if !found.ours {
                return Err(format!(
                    "{} (process {}) is not an engine this app may end",
                    found.name, found.pid
                ));
            }
            if !end_tree(found.pid) {
                return Err(format!("Windows did not end process {}", found.pid));
            }
        }
        start_again(&app, How::default());
        Ok(())
    })
    .await?
}

/// The window has seen the library open.
#[tauri::command]
pub fn library_opened(app: AppHandle) {
    held(&app.state::<Engine>().run).opened = true;
}

/// *Open the log folder*, in the file manager.
#[tauri::command]
pub fn open_log_folder(app: AppHandle) -> Result<(), String> {
    let engine = app.state::<Engine>();
    let dir = held(&engine.log)
        .dir()
        .map(Path::to_path_buf)
        .ok_or("this app has no log folder")?;
    open::that_detached(dir).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remembered_library_has_to_exist_and_the_apps_own_does_not() {
        assert!(choices(None, How::default()).is_empty());
        assert_eq!(
            choices(Some("E:\\Papers"), How::default()),
            vec![
                ("DOC_DATA_DIR", "E:\\Papers"),
                ("DOC_LIBRARY_MUST_EXIST", "1")
            ]
        );
    }

    #[test]
    fn a_repair_and_a_safe_start_are_told_to_the_engine_only_when_asked_for() {
        let repair = How {
            repair: Some(REPAIRS[0]),
            safe: false,
        };
        assert_eq!(choices(None, repair), vec![("DOC_REPAIR", "rebuild-index")]);
        let safe = How {
            repair: None,
            safe: true,
        };
        assert_eq!(choices(None, safe), vec![("DOC_SAFE_START", "1")]);
    }

    #[test]
    fn only_an_engine_that_ended_before_its_library_opened_starts_again_and_only_once() {
        assert!(starts_again(false, false));
        assert!(!starts_again(false, true));
        assert!(!starts_again(true, false));
    }

    #[test]
    fn a_start_ends_the_engine_of_a_start_asked_for_just_before_it() {
        let turn = Mutex::new(());
        let running = Mutex::new(0);
        let in_the_way = Mutex::new(0);
        std::thread::scope(|threads| {
            for _ in 0..8 {
                threads.spawn(|| {
                    let end = || {
                        *held(&running) = 0;
                        true
                    };
                    let start = || {
                        std::thread::sleep(Duration::from_millis(5)); // the wait for the port
                        *held(&in_the_way) += *held(&running);
                        *held(&running) += 1;
                    };
                    in_turn(&turn, end, start);
                });
            }
        });
        assert_eq!((*held(&in_the_way), *held(&running)), (0, 1));
        in_turn(&turn, || false, || panic!("nothing was left to start"));
    }

    #[test]
    fn an_exit_is_said_as_people_look_it_up() {
        assert_eq!(exit_in_words(Some(1)), "exit code 1");
        assert_eq!(exit_in_words(Some(-1073740940)), "exit code 0xC0000374");
        assert_eq!(exit_in_words(None), "ended by the system");
    }

    #[test]
    fn a_folder_without_a_library_is_not_one() {
        assert!(!holds_library("Z:\\no such drive"));
        assert!(!holds_library(env!("CARGO_MANIFEST_DIR")));
    }
}
