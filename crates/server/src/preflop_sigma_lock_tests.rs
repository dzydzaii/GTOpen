//! `/api/preflop/lock` with `sigma`, an exact na x 169 matrix, over HTTP. The
//! matrix rules themselves are in `crates/solver/tests/preflop_sigma_lock.rs`.
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use tower::ServiceExt;

use super::*;

const CLASSES: usize = 169;

fn session() -> Arc<AppState> {
    static EQ: std::sync::OnceLock<Arc<solver::preflop::equity::EquityTable>> =
        std::sync::OnceLock::new();
    let eq = EQ
        .get_or_init(|| Arc::new(solver::preflop::equity::EquityTable::build(1)))
        .clone();
    let cfg = serde_json::from_value(serde_json::json!({
        "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 20.0,
        "limp": true, "open_raises": [2.0, 3.0], "raise_mults": [3.0],
        "max_raises": 2, "add_allin": true, "realization": "raw"
    }))
    .unwrap();
    let solver = solver::preflop::PreflopSolver::new(cfg, eq).unwrap();
    let state = Arc::new(AppState::default());
    *state.preflop.lock().unwrap() = Some(PreflopSession {
        solver: Arc::new(Mutex::new(solver)),
        stop: Arc::new(AtomicBool::new(false)),
        abandon: Arc::new(AtomicBool::new(false)),
        status: Arc::new(Mutex::new(PreflopStatus {
            state: "idle".into(),
            ..Default::default()
        })),
        worker: None,
    });
    state
}

/// The reply's status and its JSON, or its text when it is not JSON.
async fn post(state: &Arc<AppState>, path: &str, body: String) -> (StatusCode, serde_json::Value) {
    let response = Router::new()
        .route("/api/preflop/lock", axum::routing::post(pf_lock))
        .route("/api/preflop/node", axum::routing::post(pf_node))
        .with_state(state.clone())
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let text = String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    (
        status,
        serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text)),
    )
}

async fn lock(state: &Arc<AppState>, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
    post(state, "/api/preflop/lock", body.to_string()).await
}

async fn root_node(state: &Arc<AppState>) -> serde_json::Value {
    let (code, out) = post(state, "/api/preflop/node", r#"{"path": []}"#.into()).await;
    assert_eq!(code, StatusCode::OK, "{out}");
    out
}

async fn root_actions(state: &Arc<AppState>) -> usize {
    root_node(state).await["actions"].as_array().unwrap().len()
}

/// Only for a locked node: an unsolved, unlocked one has no strategy to show.
async fn root_strategy(state: &Arc<AppState>) -> Vec<f64> {
    serde_json::from_value(root_node(state).await["strategy"].clone()).unwrap()
}

/// Lock the root to `matrix`, for a refused request to leave alone.
async fn locked_session() -> (Arc<AppState>, Vec<f64>) {
    let state = session();
    let kept = matrix(root_actions(&state).await);
    let (code, out) = lock(&state, serde_json::json!({"path": [], "sigma": kept})).await;
    assert_eq!(code, StatusCode::OK, "{out}");
    (state, kept)
}

/// A different strategy from `matrix`: every hand plays all actions evenly.
fn even(na: usize) -> Vec<f64> {
    vec![1.0 / na as f64; na * CLASSES]
}

/// Action-major: hand class h puts a share that depends on h on action 0 and
/// the rest evenly on the others, so no two neighbouring hands are alike.
fn matrix(na: usize) -> Vec<f64> {
    let mut out = vec![0.0; na * CLASSES];
    for h in 0..CLASSES {
        let first = (h + 1) as f64 / 171.0;
        out[h] = first;
        for a in 1..na {
            out[a * CLASSES + h] = (1.0 - first) / (na - 1) as f64;
        }
    }
    out
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-7, "value {i}: {g} instead of {w}");
    }
}

fn calls() -> serde_json::Value {
    serde_json::json!({
        "call": vec![1.0; CLASSES],
        "raise": vec![0.0; CLASSES],
        "jam": vec![0.0; CLASSES],
    })
}

#[tokio::test]
async fn sigma_locks_the_node_to_the_matrix_sent() {
    let state = session();
    let sigma = matrix(root_actions(&state).await);
    let (code, out) = lock(&state, serde_json::json!({"path": [], "sigma": sigma})).await;
    assert_eq!(code, StatusCode::OK, "{out}");
    assert_close(&root_strategy(&state).await, &sigma);
}

#[tokio::test]
async fn sigma_together_with_policy_is_refused() {
    let (state, kept) = locked_session().await;
    let sigma = even(kept.len() / CLASSES);
    let (code, out) = lock(
        &state,
        serde_json::json!({"path": [], "sigma": sigma, "policy": calls()}),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{out}");
    assert_eq!(out, "give either sigma or policy");
    assert_close(&root_strategy(&state).await, &kept);
    // each is fine alone, so it is the pair that was refused
    for body in [
        serde_json::json!({"path": [], "policy": calls()}),
        serde_json::json!({"path": [], "sigma": sigma}),
    ] {
        let (code, out) = lock(&state, body).await;
        assert_eq!(code, StatusCode::OK, "{out}");
    }
}

#[tokio::test]
async fn a_bad_sigma_is_a_bad_request() {
    let (state, kept) = locked_session().await;
    let good = even(kept.len() / CLASSES);
    let mut high = good.clone();
    high[0] += 0.5;
    for (sigma, reason) in [
        (high, "class 0 sums to"),
        (good[1..].to_vec(), "sigma needs"),
    ] {
        let (code, out) = lock(&state, serde_json::json!({"path": [], "sigma": sigma})).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{out}");
        assert!(out.as_str().unwrap().contains(reason), "{out}");
    }
    // JSON has no Infinity, but a number too big for f32 arrives as one
    let mut huge = serde_json::json!(good).to_string();
    huge.replace_range(1..huge.find(',').unwrap(), "1e39");
    let (code, out) = post(
        &state,
        "/api/preflop/lock",
        format!(r#"{{"path": [], "sigma": {huge}}}"#),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{out}");
    assert!(
        out.as_str().unwrap().contains("finite and nonnegative"),
        "{out}"
    );
    assert_close(&root_strategy(&state).await, &kept);
}

/// A script whose matrix came out as null must hear of it: on a solved game
/// the request used to freeze the node as solved and answer `ok`.
#[tokio::test]
async fn a_null_sigma_is_refused_and_locks_nothing() {
    let state = session();
    let (solver, _, _) = pf_session(&state).unwrap();
    for _ in 0..20 {
        solver.lock().unwrap().iterate();
    }
    for body in [
        serde_json::json!({"path": [], "sigma": null}),
        serde_json::json!({"path": [], "sigma": null, "policy": calls()}),
    ] {
        let (code, out) = lock(&state, body).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{out}");
        assert!(out.as_str().unwrap().contains("sigma is null"), "{out}");
        let locked = solver.lock().unwrap().unlock_point(&[]).unwrap();
        assert!(!locked, "a refused request left a lock");
    }
    // without the field the same request still freezes the node as solved
    let (code, out) = lock(&state, serde_json::json!({"path": []})).await;
    assert_eq!(code, StatusCode::OK, "{out}");
    assert!(solver.lock().unwrap().unlock_point(&[]).unwrap());
}
