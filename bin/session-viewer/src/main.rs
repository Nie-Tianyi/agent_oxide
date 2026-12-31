//! Local, read-only session viewer. One process owns a single CLI-selected
//! source. HTTP clients may only select typed IDs within that source.
//! Closing the process releases the store without resuming any session.
#![deny(unsafe_code)]

mod project;
mod source;

#[cfg(test)]
mod tests;

use agent_oxide::events::{RunId, SessionId};
use axum::{
    Json, Router,
    extract::{Path, Query, Request, State},
    http::{HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::get,
};
use serde::Deserialize;
use serde_json::Value;
use source::{Source, ViewerError};
use std::{net::SocketAddr, path::PathBuf};
use tokio::net::TcpListener;

/// Read one optional local path, then serve until interrupted. Missing explicit
/// paths are errors. An absent default directory is an empty catalog.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let path = arguments.next();
    if arguments.next().is_some() {
        return Err(
            "expected a single session directory, <uuid>.jsonl file or SQLite database".into(),
        );
    }
    if path
        .as_deref()
        .is_some_and(|arg| arg == "-h" || arg == "--help")
    {
        println!(
            "session-viewer [DIRECTORY | <uuid>.jsonl | DATABASE]\nDefault: .agent/sessions (read-only). Press Ctrl+C to stop."
        );
        return Ok(());
    }
    let source = match path {
        Some(path) => Source::open(PathBuf::from(path)).await?,
        None => Source::directory(".agent/sessions"),
    };
    // Let the OS choose a free loopback port, including when several viewers run.
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let address = listener.local_addr()?;
    println!("Session Viewer   http://{address}/\nRead-only · Ctrl+C to stop");
    axum::serve(listener, router(source, address)).await?;
    Ok(())
}

/// Serve only bundled assets and the three read endpoints. A run endpoint is
/// available for a focused inspection without returning adjacent turns.
fn router(source: Source, address: SocketAddr) -> Router {
    Router::new()
        .route(
            "/",
            get(async || Html(include_str!("../assets/index.html"))),
        )
        .route(
            "/viewer.css",
            get(async || {
                (
                    [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
                    include_str!("../assets/viewer.css"),
                )
            }),
        )
        .route(
            "/i18n.js",
            get(async || {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../assets/i18n.js"),
                )
            }),
        )
        .route(
            "/viewer.js",
            get(async || {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../assets/viewer.js"),
                )
            }),
        )
        .route("/api/sessions", get(catalog))
        .route("/api/sessions/{session}", get(session))
        .route("/api/sessions/{session}/runs/{run}", get(run))
        .layer(middleware::from_fn_with_state(address, local_only))
        .with_state(source)
}

/// Reject unexpected hosts, cross-origin requests and direct browser navigation
/// to private JSON. Do not cache bodies or permit remote content or framing.
async fn local_only(State(address): State<SocketAddr>, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let authority = address.to_string();
    let is_api = request.uri().path().starts_with("/api/");
    if headers
        .get(header::HOST)
        .is_none_or(|host| host != authority.as_str())
        || headers
            .get(header::ORIGIN)
            .is_some_and(|origin| origin != format!("http://{authority}").as_str())
        || (is_api
            && (headers
                .get("x-oxide-viewer")
                .is_none_or(|value| value != "1")
                || headers
                    .get("sec-fetch-site")
                    .is_some_and(|site| site != "same-origin")))
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    ));
    response
}

/// Exclusive cursor returned by the preceding catalog page.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    /// Canonical session UUID or the beginning of the listing.
    after: Option<String>,
}

/// List titles and IDs only. Per-file failures stay in the JSONL listing.
async fn catalog(
    State(source): State<Source>,
    Query(page): Query<Page>,
) -> Result<Json<Value>, ViewerError> {
    let after = page.after.as_deref().map(parse_id).transpose()?;
    source.page(after).await.map(Json)
}

/// Parse IDs before selecting any file. No user-supplied paths enter the store.
fn parse_id(raw: &str) -> Result<SessionId, ViewerError> {
    raw.parse().map_err(|_| ViewerError::InvalidId)
}

/// Return one fixed history for both views so switching tabs never alters it.
async fn session(
    State(source): State<Source>,
    Path(id): Path<String>,
) -> Result<Response, ViewerError> {
    inspect(source, parse_id(&id)?, None).await
}

/// Select one invocation, rejecting malformed UUIDs or absent runs.
async fn run(
    State(source): State<Source>,
    Path((id, run)): Path<(String, String)>,
) -> Result<Response, ViewerError> {
    let selected = run.parse().map_err(|_| ViewerError::InvalidId)?;
    inspect(source, parse_id(&id)?, Some(selected)).await
}

/// Offload Markdown and JSON work to the blocking pool. Disconnection may
/// discard the result but never acquires a writer or changes the source.
async fn inspect(
    source: Source,
    id: SessionId,
    selected: Option<RunId>,
) -> Result<Response, ViewerError> {
    let history = source.load(id).await?;
    // Serialize the potentially large body before returning to the async runtime.
    tokio::task::spawn_blocking(move || {
        project::view(&history, selected).map(|value| Json(value).into_response())
    })
    .await
    .map_err(|_| ViewerError::Worker)?
}
