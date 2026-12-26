//! Which library the app opens, remembered by the shell (ADR-061).

use std::path::PathBuf;

use tauri::{AppHandle, Manager};

use crate::engine;

/// Which library folder the backend opens (ADR-061 choice 2), kept in the shell's own config
/// folder as `library.json`. `data_home: None` is the app's own library, which the backend finds
/// by itself; a folder is handed to it as `DOC_DATA_DIR`, the variable it reads first
/// (`config.py`). `previous` is where *Go back* returns after a switch that failed (choice 7).
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct LibraryChoice {
    pub data_home: Option<String>,
    previous: Option<String>,
}

fn choice_file(app: &AppHandle) -> Option<PathBuf> {
    Some(app.path().app_config_dir().ok()?.join("library.json"))
}

/// The remembered choice. A missing or unreadable file is the app's own library: a broken
/// setting must never stop the app from starting.
pub fn read_choice(app: &AppHandle) -> LibraryChoice {
    choice_file(app)
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn write_choice(app: &AppHandle, choice: &LibraryChoice) -> Result<(), String> {
    let file = choice_file(app).ok_or("no config folder for this app")?;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let text = serde_json::to_string_pretty(choice).map_err(|e| e.to_string())?;
    std::fs::write(file, text).map_err(|e| e.to_string())
}

/// What the window needs to show the library control: whether there is a backend to restart
/// (not in dev, ADR-061 choice 9), the library open now (`None`: the app's own), and the one
/// before it.
#[derive(serde::Serialize)]
pub struct LibraryState {
    bundled: bool,
    data_home: Option<String>,
    previous: Option<String>,
}

#[tauri::command]
pub fn library_state(app: AppHandle) -> LibraryState {
    let choice = read_choice(&app);
    LibraryState {
        bundled: engine::bundled(&app).is_some(),
        data_home: choice.data_home,
        previous: choice.previous,
    }
}

/// Open a library folder, or the app's own with `None`: remember it, then restart the backend
/// on it. The folder was checked by the backend first (`/api/libraries/inspect`); this only
/// refuses a folder with no `library.db`, so a stray call cannot point the app at nothing.
#[tauri::command]
pub async fn open_library(app: AppHandle, data_home: Option<String>) -> Result<(), String> {
    if engine::bundled(&app).is_none() {
        return Err("there is no bundled engine to start again (development)".into());
    }
    if let Some(home) = &data_home {
        if !engine::holds_library(home) {
            return Err(format!("{home} is not a library: it holds no library.db"));
        }
    }
    let current = read_choice(&app).data_home;
    // The same library again is nothing to do, unless its engine is gone (ADR-062).
    if current == data_home && engine::runs(&app) {
        return Ok(());
    }
    if current != data_home {
        write_choice(
            &app,
            &LibraryChoice {
                data_home,
                previous: current,
            },
        )?;
    }
    engine::off_thread(move || engine::restart(&app)).await
}
