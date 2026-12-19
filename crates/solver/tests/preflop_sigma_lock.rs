//! A preflop node locked to an exact na x 169 matrix (`lock_point_sigma`):
//! every hand keeps its own split, and a matrix that is not a strategy is
//! refused without touching the node.
use std::sync::Arc;

use solver::preflop::{
    equity::{EquityTable, NUM_CLASSES},
    PreflopConfig, PreflopSolver,
};

/// f32 storage of an f64 request: at most half an ulp below 1.
const TOL: f64 = 1e-7;

fn equity() -> Arc<EquityTable> {
    static EQ: std::sync::OnceLock<Arc<EquityTable>> = std::sync::OnceLock::new();
    EQ.get_or_init(|| Arc::new(EquityTable::build(1000)))
        .clone()
}

/// Heads-up with two open sizes, so a node has two raises to split between.
fn game() -> PreflopSolver {
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 20.0,
        "limp": true, "open_raises": [2.0, 3.0], "raise_mults": [3.0],
        "max_raises": 2, "add_allin": true, "realization": "raw"
    }))
    .unwrap();
    PreflopSolver::new(cfg, equity()).unwrap()
}

fn actions(s: &PreflopSolver, path: &[usize]) -> usize {
    s.node_view(path).unwrap().actions.len()
}

/// The root action of this kind.
fn root_action(s: &PreflopSolver, kind: &str) -> usize {
    s.node_view(&[])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == kind)
        .unwrap()
}

/// Action-major na x 169, every hand class with a split of its own.
fn matrix(na: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    let mut draw = || {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((x >> 40) + 1) as f64
    };
    let mut out = vec![0.0; na * NUM_CLASSES];
    for h in 0..NUM_CLASSES {
        let w: Vec<f64> = (0..na).map(|_| draw()).collect();
        let sum: f64 = w.iter().sum();
        for a in 0..na {
            out[a * NUM_CLASSES + h] = w[a] / sum;
        }
    }
    out
}

fn as_f32(m: &[f64]) -> Vec<f32> {
    m.iter().map(|&v| v as f32).collect()
}

fn assert_plays(s: &PreflopSolver, path: &[usize], want: &[f64]) {
    let got = s.node_view(path).unwrap().strategy.unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g as f64 - w).abs() <= TOL, "value {i}: {g} instead of {w}");
    }
}

#[test]
fn locked_nodes_play_the_exact_matrix_before_and_after_solving() {
    let mut s = game();
    let root = matrix(actions(&s, &[]), 1);
    assert!(
        s.node_view(&[])
            .unwrap()
            .actions
            .iter()
            .filter(|a| a.kind == "raise")
            .count()
            >= 2
    );
    let call = root_action(&s, "call");
    s.lock_point_sigma(&[], as_f32(&root)).unwrap();
    let limped = matrix(actions(&s, &[call]), 2);
    s.lock_point_sigma(&[call], as_f32(&limped)).unwrap();
    assert_plays(&s, &[], &root);
    assert_plays(&s, &[call], &limped);

    for _ in 0..50 {
        s.iterate();
    }
    assert_plays(&s, &[], &root);
    assert_plays(&s, &[call], &limped);
}

#[test]
fn a_sum_within_the_tolerance_is_taken_and_one_outside_is_not() {
    let mut s = game();
    let na = actions(&s, &[]);
    let base = as_f32(&matrix(na, 3));
    let off_by = |d: f32| {
        let mut m = base.clone();
        m[7] += d; // action 0 of hand class 7
        m
    };
    s.lock_point_sigma(&[], off_by(5e-5)).unwrap();
    for d in [2e-4, -2e-4] {
        let mut m = off_by(d);
        if d < 0.0 {
            // keep the changed value nonnegative: take it from the largest
            m = base.clone();
            let a = (0..na)
                .max_by(|&x, &y| m[x * NUM_CLASSES + 7].total_cmp(&m[y * NUM_CLASSES + 7]))
                .unwrap();
            m[a * NUM_CLASSES + 7] += d;
        }
        let err = s.lock_point_sigma(&[], m).unwrap_err();
        assert!(err.contains("class 7 sums to"), "{d}: {err}");
    }
}

#[test]
fn a_refused_matrix_leaves_the_node_as_it_was() {
    let mut s = game();
    let na = actions(&s, &[]);
    let kept = matrix(na, 4);
    s.lock_point_sigma(&[], as_f32(&kept)).unwrap();

    let other = as_f32(&matrix(na, 5));
    // hand class 0 gets `first` and `second` on two actions, nothing else
    let with = |first: f32, second: f32| {
        let mut m = other.clone();
        for a in 0..na {
            m[a * NUM_CLASSES] = 0.0;
        }
        m[0] = first;
        m[NUM_CLASSES] = second;
        m
    };
    let mut long = other.clone();
    long.push(0.0);
    let cases: Vec<(&str, Vec<f32>, &str)> = vec![
        ("sum below 1", with(0.25, 0.25), "class 0 sums to"),
        ("sum above 1", with(1.0, 1.0), "class 0 sums to"),
        // sums to 1, so only the sign can refuse it
        ("negative", with(-0.25, 1.25), "finite and nonnegative"),
        (
            "infinite",
            with(f32::INFINITY, 0.0),
            "finite and nonnegative",
        ),
        (
            "minus infinite",
            with(f32::NEG_INFINITY, 0.0),
            "finite and nonnegative",
        ),
        ("NaN", with(f32::NAN, 1.0), "finite and nonnegative"),
        ("empty", vec![], "sigma needs"),
        ("one row", vec![1.0; NUM_CLASSES], "sigma needs"),
        (
            "one short",
            other[..other.len() - 1].to_vec(),
            "sigma needs",
        ),
        ("one long", long, "sigma needs"),
    ];
    for (name, sigma, reason) in cases {
        let err = s.lock_point_sigma(&[], sigma).unwrap_err();
        assert!(err.contains(reason), "{name}: {err}");
        assert_plays(&s, &[], &kept);
    }
}

#[test]
fn only_an_action_node_can_be_locked() {
    let mut s = game();
    let fold = root_action(&s, "fold");
    // the fold ends the hand: nobody acts there
    assert!(s.node_view(&[fold]).unwrap().actions.is_empty());
    let sigma = as_f32(&matrix(actions(&s, &[]), 6));
    let err = s.lock_point_sigma(&[fold], sigma.clone()).unwrap_err();
    assert!(err.contains("only action nodes"), "{err}");
    let err = s.lock_point_sigma(&[999], sigma).unwrap_err();
    assert!(err.contains("bad path"), "{err}");
    assert!(!s.unlock_point(&[fold]).unwrap());
}

#[test]
fn a_matrix_lock_is_kept_by_save_and_load() {
    let mut s = game();
    let root = matrix(actions(&s, &[]), 7);
    s.lock_point_sigma(&[], as_f32(&root)).unwrap();
    let path = std::env::temp_dir().join(format!("gto-sigma-lock-{}.gtop", std::process::id()));
    let file = path.to_str().unwrap();
    s.save_game(file).unwrap();
    let loaded = PreflopSolver::load_game(file, equity());
    std::fs::remove_file(&path).unwrap();
    let mut loaded = loaded.unwrap();
    assert_plays(&loaded, &[], &root);
    assert!(loaded.unlock_point(&[]).unwrap(), "it came back as a lock");
}
