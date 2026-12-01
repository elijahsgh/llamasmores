use axum::body::Body;
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tokio_util::io::ReaderStream;
use tracing::info;

use crate::manager::{BackendManager, InFlightGuard};
use crate::sessions::{
    fingerprint_conversation, normalize_model_id, normalize_session_name, parse_qsgg_header,
};

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
];

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<BackendManager>,
    pub ui_index_path: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
pub struct LoadReq {
    pub model: Option<String>,
    pub session: Option<String>,
    #[serde(default = "default_true")]
    pub restore: bool,
}

#[derive(Debug, Default, Deserialize)]
pub struct UnloadReq {
    pub session: Option<String>,
    #[serde(default = "default_true")]
    pub save: bool,
    #[serde(default)]
    pub evict_hot: bool,
}

#[derive(Debug, Default, Deserialize)]
pub struct FlushReq {
    #[serde(default)]
    pub evict_hot: bool,
}

#[derive(Debug, Deserialize)]
pub struct SaveReq {
    pub session: String,
}

#[derive(Debug, Deserialize)]
pub struct RestoreReq {
    pub model: Option<String>,
    pub session: String,
}

fn default_true() -> bool {
    true
}

fn err_json(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({ "detail": msg.to_string() }))).into_response()
}

async fn cors_layer(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        add_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    add_cors_headers(resp.headers_mut());
    resp
}

fn add_cors_headers(headers: &mut HeaderMap) {
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Content-Type, Authorization, X-Session-Id"),
    );
}

pub fn build_router(manager: Arc<BackendManager>, ui_index_path: Option<PathBuf>) -> Router {
    let state = AppState {
        manager,
        ui_index_path,
    };

    Router::new()
        .route("/", get(serve_dashboard))
        .route("/dashboard", get(serve_dashboard))
        .route("/favicon.ico", get(|| async { StatusCode::NO_CONTENT }))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/admin/status", get(admin_status))
        .route("/admin/models", get(admin_models))
        .route("/admin/load", post(admin_load))
        .route("/admin/unload", post(admin_unload))
        .route("/admin/flush", post(admin_flush))
        .route("/admin/save", post(admin_save))
        .route("/admin/restore", post(admin_restore))
        .route("/admin/erase", post(admin_erase))
        .route("/admin/sessions", get(admin_sessions))
        .route("/admin/sessions/{model}/{name}", delete(admin_delete_session))
        .route("/admin/sessions/{model}/{name}/download", get(admin_download_session))
        .route("/admin/sessions/{model}/{name}/upload", post(admin_upload_session))
        .fallback(proxy_fallback)
        .layer(middleware::from_fn(cors_layer))
        .with_state(state)
}

async fn serve_dashboard(State(st): State<AppState>) -> Response {
    if let Some(ref p) = st.ui_index_path {
        if let Ok(html) = tokio::fs::read_to_string(p).await {
            return Html(html).into_response();
        }
    }
    err_json(StatusCode::NOT_FOUND, "ui/index.html not found")
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.manager.status().await;
    Json(json!({
        "status": "ok",
        "backend_loaded": snap.loaded,
        "loaded_model": snap.loaded_model,
    }))
}

async fn list_models(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.manager.status().await;
    let now = crate::sessions::now_unix_secs() as u64;
    let data: Vec<Value> = snap
        .models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": now,
                "owned_by": "llamasmores",
                "meta": {
                    "display_name": m.display_name,
                    "loaded": m.loaded,
                    "is_default": m.is_default,
                    "ctx_size": m.ctx_size,
                }
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn admin_status(State(st): State<AppState>) -> impl IntoResponse {
    Json(st.manager.status().await)
}

async fn admin_models(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.manager.status().await;
    Json(json!({
        "default_model": snap.default_model,
        "loaded_model": snap.loaded_model,
        "models": snap.models,
    }))
}

async fn admin_load(
    State(st): State<AppState>,
    body: Option<Json<LoadReq>>,
) -> Response {
    let req = body.map(|j| j.0).unwrap_or_default();
    match st
        .manager
        .load(req.model.as_deref(), req.restore, req.session.as_deref())
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_json(StatusCode::BAD_REQUEST, e),
    }
}

async fn admin_unload(
    State(st): State<AppState>,
    body: Option<Json<UnloadReq>>,
) -> Response {
    let req = body.map(|j| j.0).unwrap_or_default();
    match st
        .manager
        .unload(req.save, req.session.as_deref(), req.evict_hot)
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn admin_flush(
    State(st): State<AppState>,
    body: Option<Json<FlushReq>>,
) -> Response {
    let req = body.map(|j| j.0).unwrap_or_default();
    match st.manager.flush(req.evict_hot).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn admin_save(State(st): State<AppState>, Json(req): Json<SaveReq>) -> Response {
    match st.manager.save(&req.session).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_json(StatusCode::CONFLICT, e),
    }
}

async fn admin_restore(State(st): State<AppState>, Json(req): Json<RestoreReq>) -> Response {
    match st.manager.restore(req.model.as_deref(), &req.session).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_json(StatusCode::BAD_REQUEST, e),
    }
}

async fn admin_erase(State(st): State<AppState>) -> Response {
    match st.manager.erase().await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn admin_sessions(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.manager.status().await;
    Json(json!({
        "tiers": snap.tiers,
        "sessions": snap.sessions,
    }))
}

async fn admin_delete_session(
    State(st): State<AppState>,
    AxumPath((model, name)): AxumPath<(String, String)>,
) -> Response {
    match st.manager.delete_session(&model, &name).await {
        Ok(true) => Json(json!({ "deleted": format!("{model}/{name}") })).into_response(),
        Ok(false) => err_json(StatusCode::NOT_FOUND, format!("Session not found: {model}/{name}")),
        Err(e) => err_json(StatusCode::BAD_REQUEST, e),
    }
}

async fn admin_download_session(
    State(st): State<AppState>,
    AxumPath((model, name)): AxumPath<(String, String)>,
) -> Response {
    let fname = match normalize_session_name(&name) {
        Ok(f) => f,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let path = match st.manager.session_download_path(&model, &fname).await {
        Ok(Some(p)) => p,
        Ok(None) => return err_json(StatusCode::NOT_FOUND, format!("Session not found: {model}/{fname}")),
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let stream = ReaderStream::new(file);
    let body = Body::from_stream(stream);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    if let Ok(val) = HeaderValue::from_str(&format!("attachment; filename=\"{fname}\"")) {
        headers.insert(header::CONTENT_DISPOSITION, val);
    }
    (StatusCode::OK, headers, body).into_response()
}

async fn admin_upload_session(
    State(st): State<AppState>,
    AxumPath((model, name)): AxumPath<(String, String)>,
    request: Request,
) -> Response {
    let model_id = match normalize_model_id(&model) {
        Ok(m) => m,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    if !st.manager.config.models.contains_key(&model_id) {
        return err_json(StatusCode::BAD_REQUEST, format!("Unknown model id: '{model_id}'"));
    }
    let fname = match normalize_session_name(&name) {
        Ok(f) => f,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };

    let dst_dir = st.manager.config.sessions.cold_dir.join(&model_id);
    if let Err(e) = tokio::fs::create_dir_all(&dst_dir).await {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let dst = dst_dir.join(&fname);
    let tmp = dst_dir.join(format!(".{fname}.upload.{}", std::process::id()));

    let mut file = match tokio::fs::File::create(&tmp).await {
        Ok(f) => f,
        Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    let mut header_buf: Vec<u8> = Vec::with_capacity(24);
    let mut total_bytes: u64 = 0;
    let mut stream = request.into_body().into_data_stream();

    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                let _ = tokio::fs::remove_file(&tmp).await;
                return err_json(StatusCode::BAD_REQUEST, format!("Upload stream error: {e}"));
            }
        };
        if chunk.is_empty() {
            continue;
        }
        if header_buf.len() < 24 {
            let need = (24 - header_buf.len()).min(chunk.len());
            header_buf.extend_from_slice(&chunk[..need]);
            if header_buf.len() >= 4 && &header_buf[0..4] != b"qsgg" {
                let _ = tokio::fs::remove_file(&tmp).await;
                return err_json(
                    StatusCode::BAD_REQUEST,
                    "Invalid snapshot file: expected llama.cpp 'qsgg' magic header.",
                );
            }
        }
        if let Err(e) = file.write_all(&chunk).await {
            let _ = tokio::fs::remove_file(&tmp).await;
            return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
        total_bytes += chunk.len() as u64;
    }

    if let Err(e) = file.flush().await {
        let _ = tokio::fs::remove_file(&tmp).await;
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    drop(file);

    let tokens = match parse_qsgg_header(&header_buf) {
        Ok(t) => t,
        Err(e) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            return err_json(StatusCode::BAD_REQUEST, e);
        }
    };

    if let Err(e) = tokio::fs::rename(&tmp, &dst).await {
        let _ = tokio::fs::remove_file(&tmp).await;
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
    }

    st.manager.register_uploaded_session(&model_id, &fname, tokens).await;
    let size_mib = ((total_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0;
    info!("Uploaded {model_id}/{fname} ({size_mib:.2} MiB, tokens={tokens:?})");

    Json(json!({
        "uploaded": format!("{model_id}/{fname}"),
        "model": model_id,
        "name": fname,
        "size_mib": size_mib,
        "tokens": tokens,
    }))
    .into_response()
}

fn resolve_model_and_session(
    st: &AppState,
    path: &str,
    headers: &HeaderMap,
    raw_body: bytes::Bytes,
) -> (Option<String>, Option<String>, Option<String>, bytes::Bytes) {
    let explicit_hdr = headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| normalize_session_name(s).ok());

    let mut target_model: Option<String> = None;
    let mut target_session = explicit_hdr;
    let mut preview: Option<String> = None;

    let is_inference = matches!(
        path,
        "/v1/chat/completions" | "/v1/completions" | "/completion" | "/completions"
    );
    if !is_inference || raw_body.is_empty() {
        return (target_model, target_session, preview, raw_body);
    }

    let Ok(mut payload) = serde_json::from_slice::<Value>(&raw_body) else {
        return (target_model, target_session, preview, raw_body);
    };
    let Some(obj) = payload.as_object_mut() else {
        return (target_model, target_session, preview, raw_body);
    };

    let mut modified = false;
    if let Some(model_str) = obj.get("model").and_then(|v| v.as_str()).map(|s| s.to_string()) {
        if let Some((base, tag)) = model_str.split_once('#') {
            let base_clean = base.trim();
            if !base_clean.is_empty() {
                target_model = Some(base_clean.to_string());
                obj.insert("model".into(), Value::String(base_clean.to_string()));
                modified = true;
            }
            if target_session.is_none() && !tag.trim().is_empty() {
                if let Ok(norm) = normalize_session_name(tag) {
                    target_session = Some(norm);
                }
            }
        } else if !model_str.trim().is_empty() {
            target_model = Some(model_str.trim().to_string());
        }
    }

    if target_session.is_none()
        && st.manager.config.sessions.auto_sessions
        && path == "/v1/chat/completions"
    {
        if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
            if let Some((fp, prev)) = fingerprint_conversation(msgs) {
                target_session = Some(fp);
                preview = Some(prev);
            }
        }
    }

    if target_session.is_none() {
        target_session = normalize_session_name(&st.manager.config.sessions.default_session).ok();
    }

    let out_body = if modified {
        serde_json::to_vec(&payload)
            .map(bytes::Bytes::from)
            .unwrap_or(raw_body)
    } else {
        raw_body
    };

    (target_model, target_session, preview, out_body)
}

async fn proxy_fallback(State(st): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    let uri = request.uri().clone();
    let path = uri.path().to_string();
    let query = uri.query().map(|q| format!("?{q}")).unwrap_or_default();
    let headers = request.headers().clone();

    let raw_body = match axum::body::to_bytes(request.into_body(), 128 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("Body read error: {e}")),
    };

    let mark_used = matches!(
        path.as_str(),
        "/v1/chat/completions" | "/v1/completions" | "/completion" | "/completions"
    );

    let (target_model, target_session, preview, fwd_body) =
        resolve_model_and_session(&st, &path, &headers, raw_body);

    let guard: InFlightGuard = match st
        .manager
        .acquire_for_request(
            target_model.as_deref(),
            if mark_used { target_session.as_deref() } else { None },
            preview.as_deref(),
            mark_used,
        )
        .await
    {
        Ok(g) => g,
        Err(e) => return err_json(StatusCode::BAD_GATEWAY, format!("Backend start failed: {e}")),
    };

    let upstream_url = format!("{}{}{}", st.manager.config.backend_url(), path, query);
    let mut req_builder = st.manager.http.request(method, &upstream_url);
    for (k, v) in headers.iter() {
        let kl = k.as_str().to_ascii_lowercase();
        if !HOP_BY_HOP.contains(&kl.as_str()) && kl != "x-session-id" {
            req_builder = req_builder.header(k, v);
        }
    }

    let upstream_resp = match req_builder.body(fwd_body).send().await {
        Ok(r) => r,
        Err(e) => {
            drop(guard);
            return err_json(StatusCode::BAD_GATEWAY, format!("Upstream llama-server error: {e}"));
        }
    };

    let status = upstream_resp.status();
    let mut resp_headers = HeaderMap::new();
    for (k, v) in upstream_resp.headers().iter() {
        let kl = k.as_str().to_ascii_lowercase();
        if !HOP_BY_HOP.contains(&kl.as_str()) {
            if let Ok(name) = HeaderName::from_bytes(k.as_str().as_bytes()) {
                resp_headers.insert(name, v.clone());
            }
        }
    }
    if mark_used {
        if let Some(ref s) = target_session {
            if let Ok(val) = HeaderValue::from_str(s) {
                resp_headers.insert(HeaderName::from_static("x-llamasmores-session"), val);
            }
        }
    }

    // Hold `guard` inside the stream so `in_flight` decrements when streaming finishes or aborts.
    let byte_stream = upstream_resp.bytes_stream();
    let guarded_stream = futures_util::stream::unfold(
        (Box::pin(byte_stream), Some(guard)),
        |(mut s, g)| async move {
            match s.next().await {
                Some(item) => Some((item, (s, g))),
                None => {
                    drop(g);
                    None
                }
            }
        },
    );

    (status, resp_headers, Body::from_stream(guarded_stream)).into_response()
}
