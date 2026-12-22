#[test]
fn committed_mold_replays_the_candidate() {
    let trace = [0u8, 1, 2, 0, 1, 2, 0, 1];
    // lignes de B : l'octet que désigne chaque indice de la trace
    let symbols = *b"abc";
    let (h, mut checked) = (20, 0);
    for seed in 0..8 {
        let mut weights = Weights::init(SMALL, &mut Rng::new(60 + seed));
        // une graine sur deux avec des portes tranchées : étendues variables
        if seed % 2 == 0 {
            sharpen(&mut weights);
        }
        let w = rec_weights(&weights);
        let t = Tape::new();
        let (th, _) = weights.bind(&t, false);
        let hyp = hypothesize(&t, &th.hyp, &CFG, &trace, None);
        // c = 10 > h_vue − 1 = 7 : au moins trois colonnes de Q sont rognées
        for track in project(&t, &th.proj, &CFG, &hyp, &trace, (5, 10), &mut Mode::Hard) {
            let mold_vars = MoldVars::from(&track);
            let a_rt = t.value(unroll(&t, &th.rec, &CFG, mold_vars, h, &mut Mode::Hard));
            let f: Vec<Mat> = track.f.iter().map(|&v| Mat::clone(&t.value(v))).collect();
            let (q, s0) = (t.value(track.q), t.value(track.s0));
            let mold = Mold::trimmed(&f, &q, &s0, track.rho, track.ell, h);
            let pointers = t.value(track.pointers);
            let byte = |row: &[Real]| symbols[argmax(row, |_| true).expect("ligne vide")];
            let conclusion: Vec<u8> = (0..track.ell).map(|j| byte(pointers.row(j))).collect();
            // référence : Û = A_rt·C̃ sur les capacités complètes
            let u_hat = a_rt.matmul(&pointers);
            let read = if track.ell == 0 { 0 } else { h };
            let want: Vec<u8> = (0..read).map(|i| byte(u_hat.row(i))).collect();
            assert_eq!(evaluate(&w, &conclusion, &mold), want, "graine {seed}");
            checked += usize::from(track.ell > 0);
        }
    }
    assert!(checked > 0, "toutes les pistes sont vides");
}

/// Θ_Rec réglé à la main (Prop. 2.1(2)) : S_τ = F^(keep)·S_{τ−1}, portes saturées.
fn transport(w: &mut Weights, keep: usize) {
    let t = Tape::new();
    let (th, vars) = w.bind(&t, false);
    let at = |v: Var| vars.iter().position(|&x| x == v).expect("tenseur de Θ");
    for k in at(th.rec.channels[0].w_ctx)..=at(th.rec.w_q) {
        Rc::make_mut(&mut w.tensors[k]).d.fill(0.0);
    }
    let mut set = |v: Var, x: Real| Rc::make_mut(&mut w.tensors[at(v)]).d.fill(x);
    for (m, channel) in th.rec.channels.iter().enumerate() {
        set(channel.b_gamma, if m == keep { 40.0 } else { -40.0 });
    }
    set(th.rec.b_f, 40.0);
    set(th.rec.b_i, -40.0);
    // w_q = e_1
    Rc::make_mut(&mut w.tensors[at(th.rec.w_q)]).d[0] = 1.0;
}

/// Moule périodique de la Prop. 2.1(3) : F^(1) = P_p^cyc, S_0 = e_1·e_1ᵀ, Q = I_p.
fn periodic(p: usize, h_len: usize) -> Mold {
    let bit = |on: bool| -> Real { if on { 1.0 } else { 0.0 } };
    let mut f = vec![Mat::zeros(p, p); SMALL.k_f];
    f[0] = Mat::from_fn(p, p, |i, j| bit(i == (j + 1) % p));
    let q = Mat::from_fn(p, p, |i, j| bit(i == j));
    let s0 = Mat::from_fn(p, SMALL.d, |i, j| bit(i == 0 && j == 0));
    Mold { f, q, s0, h_len }
}

#[test]
fn periodic_law_is_replayed_exactly() {
    let mut weights = Weights::init(SMALL, &mut Rng::new(70));
    transport(&mut weights, 1);
    let w = rec_weights(&weights);
    assert_eq!(evaluate(&w, b"ab", &periodic(2, 8)), b"abababab");
    for p in [1, 3, 7, 16] {
        let conclusion: Vec<u8> = (b'a'..).take(p).collect();
        let want: Vec<u8> = conclusion.iter().copied().cycle().take(1000).collect();
        assert_eq!(evaluate(&w, &conclusion, &periodic(p, 1000)), want, "p = {p}");
    }
}