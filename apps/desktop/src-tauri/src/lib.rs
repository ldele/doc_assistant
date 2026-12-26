//! doc_assistant desktop shell. Hosts the Svelte webview; all logic stays in the Python
//! core behind the FastAPI/SSE boundary (PR-M2). PR-M4 freezes that backend (PyInstaller);
//! since KI-73 it ships as a **folder** (`bundle.resources` in tauri.conf.json, unpacked once
//! by the installer) and is spawned on startup by path (`engine.rs`). The frontend's readiness
//! gate polls `/api/health` until it is warm.

mod engine;
mod engine_log;
mod library;
mod port;
mod updates;

use tauri::{Manager, RunEvent};

/// Security S-6 (docs/security.md S1b): the token this launch's API requires on every request
/// that can change something. The sidecar reads it from `DOC_API_TOKEN`; the window asks for it
/// with the `api_token` command and sends it in `X-Doc-Api-Token`.
struct LaunchToken(String);

#[tauri::command]
fn api_token(token: tauri::State<'_, LaunchToken>) -> String {
    token.0.clone()
}

/// This repository's releases on GitHub: the only addresses the window may open (ADR-044, KI-105).
const RELEASES_PAGE: &str = "https://github.com/ldele/doc_assistant/releases";

/// The address to open for `asked`: itself when it is one of this repository's release pages,
/// otherwise the latest-release page. Nothing else is ever opened, whatever the window sends.
fn release_page(asked: &str) -> String {
    let under = asked
        .strip_prefix(RELEASES_PAGE)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'));
    let plain = asked
        .chars()
        .all(|c| c.is_ascii_graphic() && c != '"' && c != '\\');
    if under && plain {
        asked.to_string()
    } else {
        format!("{RELEASES_PAGE}/latest")
    }
}

/// *Open the release page* (Settings > General > Updates) in the default browser. A link in the
/// window opens nothing in Tauri, and the window holds no permission to open an address, on
/// purpose (KI-73); this command opens one of the release pages and nothing else (KI-105).
#[tauri::command]
fn open_release_page(url: String) -> Result<(), String> {
    open::that_detached(release_page(&url)).map_err(|e| e.to_string())
}

/// Where *Find on the web* may take a reference (ROADMAP 122): a DOI's page, an arXiv paper's
/// page, a title search. `web_link` in `src/doc_assistant/library/citations.py` builds them.
const REFERENCE_PAGES: [&str; 3] = [
    "https://doi.org/10.",
    "https://arxiv.org/abs/",
    "https://scholar.google.com/scholar?q=",
];

/// `asked` when it is one of the three kinds of reference page, in plain characters. A reference
/// comes from a document, so its text is never trusted: an address with anything else in it is
/// refused, not repaired.
fn reference_page(asked: &str) -> Option<&str> {
    let known = REFERENCE_PAGES
        .iter()
        .any(|page| asked.len() > page.len() && asked.starts_with(page));
    let plain = asked
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "-._~:/?=&%+;()".contains(c));
    (known && plain).then_some(asked)
}

/// *Find on the web*, beside a reference (Library, a document's page), in the default browser. Like
/// `open_release_page`, it stands in for a permission the window does not hold.
#[tauri::command]
fn open_reference_page(url: String) -> Result<(), String> {
    let page = reference_page(&url).ok_or("Not a page for a reference.")?;
    open::that_detached(page).map_err(|e| e.to_string())
}

/// A fresh random token per launch (32 bytes from the OS, hex). A `DOC_API_TOKEN` already in the
/// environment is used instead: the release check (`scripts/rg012/`) launches the installed app
/// and drives its API from outside the window, so it has to know the token. Whoever can set this
/// process's environment already runs as the user.
fn launch_token() -> String {
    if let Ok(preset) = std::env::var("DOC_API_TOKEN") {
        if !preset.trim().is_empty() {
            return preset.trim().to_string();
        }
    }
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .expect("the OS random source failed; refusing to start unprotected");
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        // AD1: file/folder picker for Add documents. Reachable from JS only as
        // `window.__TAURI__.dialog` (withGlobalTauri), and only `open` is permitted.
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            api_token,
            open_release_page,
            open_reference_page,
            library::library_state,
            library::open_library,
            engine::engine_state,
            engine::restart_engine,
            engine::end_port_holder,
            engine::library_opened,
            engine::open_log_folder,
            updates::check_updates
        ])
        .setup(|app| {
            app.manage(LaunchToken(launch_token()));
            app.manage(engine::Engine::new(app.path().app_log_dir().ok()));
            // The bundled FastAPI backend, on the library the person chose (ADR-061). In dev there
            // is no frozen build (run the backend separately with `just api`, which checks no
            // token unless one is set). The shell plugin starts it without a console window.
            engine::launch(app.handle().clone());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                engine::end(app, true);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::{reference_page, release_page};

    const LATEST: &str = "https://github.com/ldele/doc_assistant/releases/latest";

    #[test]
    fn a_release_page_of_this_repository_opens_as_asked() {
        let tag = "https://github.com/ldele/doc_assistant/releases/tag/v0.8.2";
        assert_eq!(release_page(tag), tag);
        assert_eq!(release_page(LATEST), LATEST);
    }

    #[test]
    fn anything_else_opens_the_latest_release_page() {
        for asked in [
            "",
            "https://example.com/",
            "https://github.com/ldele/doc_assistant/releasesX",
            "https://github.com/ldele/doc_assistant/issues",
            "https://github.com/ldele/doc_assistant.evil.com/releases",
            "http://github.com/ldele/doc_assistant/releases/latest",
            "file:///C:/Windows/System32/calc.exe",
            "https://github.com/ldele/doc_assistant/releases/tag/v1 & calc",
            "https://github.com/ldele/doc_assistant/releases/\\host\\share",
        ] {
            assert_eq!(release_page(asked), LATEST, "{asked}");
        }
    }

    #[test]
    fn a_references_page_opens_as_asked() {
        for asked in [
            "https://doi.org/10.1016/0012-1606(88)90067-x",
            "https://doi.org/10.1002/1098-108X(199412)16:4%3C363::AID-EAT%3E3.0.CO;2-%23",
            "https://arxiv.org/abs/hep-th/9901001",
            "https://scholar.google.com/scholar?q=Q+%26+A%3A+%C3%A9%3F",
        ] {
            assert_eq!(reference_page(asked), Some(asked));
        }
    }

    #[test]
    fn any_other_address_a_reference_carries_is_refused() {
        for asked in [
            "",
            "https://doi.org/",
            "https://doi.org/../evil",
            "https://doi.org.evil.com/10.1/x",
            "http://doi.org/10.1/x",
            "https://arxiv.org/abs/",
            "https://arxiv.org.evil.com/abs/1409.0473",
            "https://scholar.google.com@evil.com/scholar?q=x",
            "https://example.com/?https://doi.org/10.1/x",
            "file:///C:/Windows/System32/calc.exe",
            "https://doi.org/10.1/x\" & calc",
            "https://doi.org/10.1/x\\y",
            "https://doi.org/10.1/x y",
            "https://doi.org/10.1/x\ny",
        ] {
            assert_eq!(reference_page(asked), None, "{asked}");
        }
    }
}
