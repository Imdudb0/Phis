//! M^obs (identités du Thm 1.2, causalité des vues), budget RAM et Moule.

use phisharp::config::{A, Arch, RamLayout};
use phisharp::mat::{Mat, Real};
use phisharp::memory::{Memory, Mold, ObsMem, probe_len};
use phisharp::ram::{Ram, parse_size};
use phisharp::rng::Rng;
use phisharp::tape::heaviside;

fn budget(limit: u64) -> Ram {
    Ram { limit, layout: RamLayout::REFERENCE, arch: Arch::REFERENCE }
}

/// `len` octets tirés parmi `alphabet` valeurs de Σ.
fn stream(rng: &mut Rng, len: usize, alphabet: usize) -> Vec<u8> {
    let sigma = rng.permutation(A);
    (0..len).map(|_| sigma[rng.below(alphabet)] as u8).collect()
}

/// Absorbe `x` en blocs de tailles aléatoires.
fn absorbed(rng: &mut Rng, x: &[u8], ram: &Ram) -> ObsMem {
    let mut mem = ObsMem::new();
    let mut at = 0;
    while at < x.len() {
        let step = rng.between(1, x.len() - at);
        mem.absorb(&x[at..at + step], ram, 0);
        at += step;
    }
    mem
}

fn indicator(r: usize, c: usize, f: impl Fn(usize, usize) -> bool) -> Mat {
    Mat::from_fn(r, c, |i, j| if f(i, j) { 1.0 } else { 0.0 })
}

#[test]
fn theorem_1_2_identities() {
    let mut rng = Rng::new(10);
    let big = budget(1 << 24);
    for alphabet in [1, 2, 3, 17, 256] {
        let x = stream(&mut rng, 600, alphabet);
        let mem = absorbed(&mut rng, &x, &big);
        let view = mem.view();
        let (u, b) = (view.u(), view.b());
        assert_eq!((mem.h_len(), mem.h_obs(), mem.rows()), (600, 600, 1024));
        assert_eq!(b.matmul_t(&b), indicator(b.r, b.r, |i, j| i == j));
        assert_eq!(u.matmul(&b), indicator(600, A, |i, j| usize::from(x[i]) == j));
        let equal = indicator(600, 600, |i, j| x[i] == x[j]);
        assert_eq!(u.matmul_t(&u), equal);
        assert!((0..600).all(|i| (0..600).all(|j| view.gram(i, j) == equal.at(i, j))));
    }
}

#[test]
fn trace_is_permutation_invariant() {
    let mut rng = Rng::new(11);
    let big = budget(1 << 24);
    let x = stream(&mut rng, 300, 9);
    let pi = rng.permutation(A);
    let y: Vec<u8> = x.iter().map(|&v| pi[usize::from(v)] as u8).collect();
    let (a, b) = (absorbed(&mut rng, &x, &big), absorbed(&mut rng, &y, &big));
    assert_eq!(a.view().trace(), b.view().trace());
    // B(πX) = B(X)·P_πᵀ
    let p = indicator(A, A, |i, j| pi[j] == i);
    assert_eq!(b.view().b(), a.view().b().matmul_t(&p));
}

#[test]
fn prefix_views_are_causal() {
    let mut rng = Rng::new(12);
    let big = budget(1 << 24);
    let x = stream(&mut rng, 200, 30);
    let whole = absorbed(&mut rng, &x, &big);
    for len in 0..=x.len() {
        let partial = absorbed(&mut rng, &x[..len], &big);
        let view = whole.view().prefix(len);
        assert_eq!(view.trace(), partial.view().trace());
        assert_eq!(view.b(), partial.view().b());
    }
}

#[test]
fn saturation_never_exceeds_the_budget() {
    let mut rng = Rng::new(13);
    let x = stream(&mut rng, 5000, 40);
    for limit in [0, 40, 41, 100, 1000, 4096] {
        let tight = budget(limit);
        let mut mem = ObsMem::new();
        for (i, &byte) in x.iter().enumerate() {
            mem.absorb(&[byte], &tight, 0);
            assert!(mem.h_obs() == 0 || tight.obs(mem.rows(), mem.c_sym()) <= limit);
            assert_eq!(mem.h_len(), i + 1);
        }
        assert!(mem.saturated() && !mem.sufficient(false));
        // exactement la mémoire d'un préfixe du flux, sans symbole orphelin
        let free = absorbed(&mut rng, &x[..mem.h_obs()], &budget(1 << 24));
        assert_eq!(mem.view().trace(), free.view().trace());
        assert_eq!(mem.view().b(), free.view().b());
    }
}

#[test]
fn capacity_doubling_and_sufficiency_gate() {
    let big = budget(1 << 20);
    let mut memory = Memory::new(Arch::REFERENCE);
    assert_eq!(memory.kappa(), (0, 0, 0));
    assert!(!memory.obs.sufficient(false));
    // (r^obs, γ sans eos, γ avec eos) après chaque octet
    let expected = [(1, false, false), (2, true, false), (4, true, true), (4, true, true), (8, true, true)];
    for (i, (rows, conjecture, conclusion)) in expected.into_iter().enumerate() {
        memory.obs.absorb(b"a", &big, 0);
        assert_eq!((memory.obs.h_obs(), memory.obs.rows()), (i + 1, rows));
        let gates = (memory.obs.sufficient(false), memory.obs.sufficient(true));
        assert_eq!(gates, (conjecture, conclusion));
    }
}

#[test]
fn probe_length_matches_threshold_neurons() {
    for h in 3..200 {
        let s: Real = (1..=h)
            .map(|tau| {
                let (t, h) = (tau as Real, h as Real);
                let early = heaviside(2.5 - t) + heaviside(3.0 * h - 4.0 * t + 0.5);
                heaviside(h - t - 0.5) * heaviside(early - 0.5)
            })
            .sum();
        assert_eq!(probe_len(h), s as usize, "h = {h}");
    }
    assert_eq!([0, 1, 2, 8].map(probe_len), [0, 1, 2, 6]);
}

#[test]
fn majority_baseline() {
    let big = budget(1 << 20);
    let of = |x: &[u8]| {
        let mut mem = ObsMem::new();
        mem.absorb(x, &big, 0);
        mem.view().baseline()
    };
    assert_eq!(of(b"aaaa"), 1.0 - 1.0 / A as Real);
    assert_eq!(of(b"aaab"), 0.25);
    assert_eq!(of(b"abababab"), 0.5);
}

/*#[test]
fn growth_arbitration() {
    let any = budget(u64::MAX);
    // β_rel = 4·(4r² + r(c + 32)) + 8
    assert_eq!(any.rel(1, 1), 4 * 37 + 8);
    assert_eq!(any.growth((2, 2), (2, 2), any.rel(4, 4)), (2, 2));
    assert_eq!(any.growth((2, 2), (2, 2), any.rel(4, 2)), (2, 0));
    assert_eq!(any.growth((2, 2), (2, 2), any.rel(2, 4)), (0, 2));
    assert_eq!(any.growth((4, 2), (4, 0), any.rel(6, 2)), (2, 0));
    assert_eq!(any.growth((4, 2), (0, 4), any.rel(4, 5)), (0, 3));
    assert_eq!(any.growth((4, 4), (4, 4), any.rel(4, 4)), (0, 0));
}*/

#[test]
fn budget_syntax() {
    assert_eq!(parse_size("65536"), Some(65_536));
    assert_eq!(parse_size(" 64M "), Some(64 << 20));
    assert_eq!(parse_size("2g"), Some(2 << 30));
    assert_eq!((parse_size("x"), parse_size("")), (None, None));
}

/*#[test]
fn mold_trimming() {
    let f = vec![Mat::from_fn(4, 4, |i, j| (10 * i + j) as Real); 2];
    let mold = Mold::trimmed(&f, &f[0], &Mat::filled(4, 3, 1.0), 2, 3, 7);
    assert_eq!((mold.rho(), mold.ell(), mold.h_len), (2, 3, 7));
    assert_eq!(mold.f[1].d, [0.0, 1.0, 10.0, 11.0]);
    assert_eq!(mold.q.d, [0.0, 1.0, 2.0, 10.0, 11.0, 12.0]);
}*/