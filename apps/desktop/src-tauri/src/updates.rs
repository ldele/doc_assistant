//! The update check made by the shell, for when no engine answers (ADR-062, choice 2). The rules
//! are ADR-044's, as in `doc_assistant.services.update_check`: one GET to one fixed address, on a
//! press only, three states and never a guess, and nothing about the person but the app's name and
//! version. The window gains no reach: it asks this command, which takes no address.

use std::time::Duration;

const LATEST_API: &str = "https://api.github.com/repos/ldele/doc_assistant/releases/latest";
const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum State {
    Current,
    UpdateAvailable,
    Unknown,
}

/// The engine's `UpdateStatus` without what only the engine knows (the automatic check's switch).
#[derive(Debug, PartialEq, serde::Serialize)]
pub struct UpdateStatus {
    state: State,
    current_version: String,
    latest_version: Option<String>,
    release_url: String,
    /// Plain words, set only for `unknown`.
    reason: Option<String>,
}

#[derive(serde::Deserialize)]
struct Release {
    tag_name: Option<String>,
    html_url: Option<String>,
}

type Version<'a> = (u64, u64, u64, bool, &'a str);

fn digits(text: &str) -> Option<(u64, &str)> {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    Some((text[..end].parse().ok()?, &text[end..]))
}

/// What follows the numbers: nothing for a release, `-rc1` and the like for one before it.
fn suffix(rest: &str) -> Option<&str> {
    match rest.strip_prefix(['-', '+', '.']) {
        Some(pre) if !pre.is_empty() => Some(pre),
        Some(_) => None,
        None => rest.is_empty().then_some(""),
    }
}

/// `0.5.0`, `v0.5.0`, `0.6` or `0.6.0-rc1`, in an order where a pre-release comes before its own
/// release. The pairs both languages must agree on are in `tests/fixtures/version_pairs.json`.
fn parse_version(raw: &str) -> Option<Version<'_>> {
    let text = raw.trim();
    let (major, rest) = digits(text.strip_prefix('v').unwrap_or(text))?;
    let (minor, rest) = digits(rest.strip_prefix('.')?)?;
    let with_patch = rest
        .strip_prefix('.')
        .and_then(digits)
        .and_then(|(patch, rest)| Some((patch, suffix(rest)?)));
    let (patch, pre) = match with_patch {
        Some(found) => found,
        None => (0, suffix(rest)?),
    };
    Some((major, minor, patch, pre.is_empty(), pre))
}

/// False when either side cannot be read: a missed notice costs less than one for a release that
/// does not exist.
fn is_newer(candidate: &str, current: &str) -> bool {
    match (parse_version(candidate), parse_version(current)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

fn unknown(current: &str, reason: &str) -> UpdateStatus {
    UpdateStatus {
        state: State::Unknown,
        current_version: current.into(),
        latest_version: None,
        release_url: crate::release_page(""),
        reason: Some(reason.into()),
    }
}

/// What a release found on GitHub means for the version that runs.
fn judge(release: Release, current: &str) -> UpdateStatus {
    let tag = release.tag_name.unwrap_or_default();
    if parse_version(&tag).is_none() {
        return unknown(
            current,
            "The latest release has no version this app can read.",
        );
    }
    UpdateStatus {
        state: if is_newer(&tag, current) {
            State::UpdateAvailable
        } else {
            State::Current
        },
        current_version: current.into(),
        latest_version: Some(tag.trim().trim_start_matches('v').to_string()),
        release_url: crate::release_page(&release.html_url.unwrap_or_default()),
        reason: None,
    }
}

/// Whether a redirect stays with the host that was asked: GitHub answers a renamed repository with
/// one. Anything else is not followed, so the check speaks to one server only.
fn stays(host: Option<&str>, followed: usize) -> bool {
    host == Some("api.github.com") && followed < 3
}

async fn latest_release(current: &str) -> Result<Release, reqwest::Error> {
    reqwest::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::custom(|next| {
            if stays(next.url().host_str(), next.previous().len()) {
                next.follow()
            } else {
                next.stop()
            }
        }))
        .timeout(TIMEOUT)
        // GitHub requires a name. It is all this request says.
        .user_agent(format!("Provenote/{current}"))
        .build()?
        .get(LATEST_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
}

/// *Check now* and *Check for updates* while no engine answers.
#[tauri::command]
pub async fn check_updates(app: tauri::AppHandle) -> UpdateStatus {
    let current = app.package_info().version.to_string();
    match latest_release(&current).await {
        Ok(release) => judge(release, &current),
        Err(e) if e.is_timeout() => unknown(&current, "GitHub did not answer in time."),
        Err(e) if e.is_status() => unknown(&current, "GitHub did not give an answer. Try later."),
        Err(e) if e.is_decode() => unknown(&current, "GitHub's answer could not be read."),
        Err(_) => unknown(&current, "GitHub could not be reached. Are you online?"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize)]
    struct Table {
        pairs: Vec<(String, String, bool)>,
    }

    #[test]
    fn the_shell_and_the_engine_order_versions_alike() {
        let table: Table = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/version_pairs.json"
        ))
        .unwrap();
        assert!(table.pairs.len() > 15);
        for (candidate, current, newer) in table.pairs {
            assert_eq!(
                is_newer(&candidate, &current),
                newer,
                "{candidate} over {current}"
            );
        }
    }

    /// The one real request, over the system's TLS. Not in the ordinary run, which is offline:
    /// `cargo test -- --ignored`.
    #[test]
    #[ignore = "asks GitHub"]
    fn github_answers_with_a_release_this_app_can_read() {
        let found = tauri::async_runtime::block_on(latest_release("0.0.1")).unwrap();
        assert_eq!(judge(found, "0.0.1").state, State::UpdateAvailable);
    }

    #[test]
    fn a_redirect_is_followed_only_to_the_same_host() {
        assert!(stays(Some("api.github.com"), 1));
        assert!(!stays(Some("example.com"), 1));
        assert!(!stays(None, 1));
        assert!(!stays(Some("api.github.com"), 3));
    }

    fn release(tag: &str, url: &str) -> Release {
        Release {
            tag_name: Some(tag.into()),
            html_url: Some(url.into()),
        }
    }

    #[test]
    fn a_newer_release_is_offered_with_its_own_page_and_no_other_address() {
        let page = "https://github.com/ldele/doc_assistant/releases/tag/v9.0.0";
        let found = judge(release("v9.0.0", page), "0.8.2");
        assert_eq!(found.state, State::UpdateAvailable);
        assert_eq!(found.latest_version.as_deref(), Some("9.0.0"));
        assert_eq!(found.release_url, page);
        let elsewhere = judge(release("v9.0.0", "https://example.com/setup.exe"), "0.8.2");
        assert_eq!(elsewhere.release_url, crate::release_page(""));
    }

    #[test]
    fn the_same_version_is_current_and_an_unreadable_one_is_unknown_never_current() {
        assert_eq!(judge(release("v0.8.2", ""), "0.8.2").state, State::Current);
        let odd = judge(release("nightly", ""), "0.8.2");
        assert_eq!(odd.state, State::Unknown);
        assert!(odd.reason.is_some());
        let empty = Release {
            tag_name: None,
            html_url: None,
        };
        assert_eq!(judge(empty, "0.8.2").state, State::Unknown);
    }
}
