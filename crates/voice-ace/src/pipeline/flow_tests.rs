use super::*;

#[test]
fn threefry_noise_is_deterministic_and_gaussian() {
    let (a, b, c) = (
        threefry_noise(16, 42).unwrap(),
        threefry_noise(16, 42).unwrap(),
        threefry_noise(16, 43).unwrap(),
    );
    assert!(a == b && a != c && a.iter().all(|v| v.is_finite()));
    let mean = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
    let var = a.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
    assert!(mean.abs() < 0.1 && (var - 1.0).abs() < 0.15, "mean={mean} var={var}");
    assert!((threefry_noise(768, 42).unwrap()[64822] - (-5.035_406_f32)).abs() < 1e-5);
    for bad in [0, usize::MAX, 1usize << 57] {
        assert!(threefry_noise(bad, 42).is_err());
    }
}

#[test]
fn window_silence_indexing_and_rk2_misaligned_guards() {
    let tmp = crate::TempTestDir::new("flow");
    let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("s.qtts"), 8, 4, 16, 16, 24, [0x11; 16]);
    let sil = fill_window_silence(&assets, 4).unwrap();
    for f in 0..4 {
        assert_eq!(sil[f * LATENT_DIM], f as f32);
    }
    let h = DIT_HIDDEN_DIM;
    let mut dst = vec![0.0f32; 10 * h];
    assert!(
        pack_varlen_dit_in(
            &mut dst,
            10,
            1,
            &vec![1.0; 2 * h + 1],
            &vec![2.0; h],
            &vec![3.0; h],
            &vec![4.0; h],
            &vec![5.0; 4 * h],
            &vec![0.5; 4 * h],
            3,
            4
        )
        .is_err()
    );
    let spec2 = FlowSolverSpec::from_legacy(2, 0).unwrap();
    let mut calls = 0;
    assert!(
        solve_window_ab3(
            &vec![0.0; 4 * LATENT_DIM],
            &vec![0.0; 4 * LATENT_DIM],
            &[],
            4,
            4,
            0,
            &spec2,
            |_, _, _| {
                calls += 1;
                Ok(vec![0.0; if calls == 2 { LATENT_DIM } else { 4 * LATENT_DIM }])
            }
        )
        .is_err()
    );
    assert!(
        build_valid_mask(0, 0, 0).is_err()
            && build_valid_mask(MAX_TENSOR_LEN + 1, 0, 0).is_err()
            && build_valid_mask(10, usize::MAX, 1).is_err()
    );
    assert!(
        pack_varlen_dit_in(
            &mut dst,
            10,
            usize::MAX,
            &[],
            &[],
            &vec![0.0; h],
            &vec![0.0; h],
            &vec![0.0; 4 * h],
            &vec![0.0; 4 * h],
            3,
            4
        )
        .is_err()
    );
    let spec1 = FlowSolverSpec::from_legacy(1, 0).unwrap();
    for (vf, wf) in [(0, 0), (1, 1usize << 57), (1, usize::MAX)] {
        assert!(solve_window_ab3(&[], &[], &[], vf, wf, 0, &spec1, |_, _, _| Ok(vec![])).is_err());
    }
}

#[test]
fn valid_mask_and_varlen_packing_layout() {
    assert_eq!(
        build_valid_mask(10, 2, 3).unwrap(),
        vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    );
    assert!(build_valid_mask(5, 3, 3).is_err() && build_valid_mask(5, 0, 6).is_err());
    let (h, frames, dit_seq, pad_left, valid) = (DIT_HIDDEN_DIM, 4, 10, 1, 3);
    let mut dst = vec![9.0f32; dit_seq * h];
    pack_varlen_dit_in(
        &mut dst,
        dit_seq,
        pad_left,
        &vec![1.0; 2 * h],
        &vec![2.0; h],
        &vec![3.0; h],
        &vec![4.0; h],
        &vec![5.0; frames * h],
        &vec![0.5; frames * h],
        valid,
        frames,
    )
    .unwrap();
    assert_eq!(
        (dst[0], dst[h], dst[3 * h], dst[4 * h], dst[5 * h], dst[6 * h], dst[9 * h]),
        (0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 0.0)
    );
}

#[test]
fn solve_window_ab3_locks_reference_blends_redo_and_pads_tail() {
    let (frames, valid, redo) = (8, 6, 2);
    let (random, source) = (vec![1.0f32; frames * LATENT_DIM], vec![-7.0f32; frames * LATENT_DIM]);
    let mut reference = vec![10.0f32; 4 * LATENT_DIM];
    reference[2 * LATENT_DIM..].fill(20.0);
    let spec = FlowSolverSpec::from_legacy(4, 1).unwrap();
    let mut seen_pad = true;
    let out = solve_window_ab3(&random, &source, &reference, valid, frames, redo, &spec, |x, _, _| {
        seen_pad &= x[valid * LATENT_DIM..].iter().all(|&v| v == -7.0);
        Ok(vec![0.5f32; frames * LATENT_DIM])
    })
    .unwrap();
    assert!(seen_pad && out.len() == valid * LATENT_DIM);
    assert!(out[..2 * LATENT_DIM].iter().all(|&v| v == 10.0));
    assert!(out[2 * LATENT_DIM..3 * LATENT_DIM].iter().all(|&v| v == 20.0));
    assert!(out[3 * LATENT_DIM..].iter().all(|&v| (v - 0.5).abs() < 1e-4));
}

#[test]
fn solve_window_ab3_integrates_linear_velocity_and_fails_fast() {
    let (frames, n) = (4, 4 * LATENT_DIM);
    let (random, zeros) = (vec![1.0f32; n], vec![0.0f32; n]);

    // Constant velocity over 15 uniform AB3+RK2 steps => 16 NFEs, x0 = 1.0 - 0.75 = 0.25.
    let spec0 = FlowSolverSpec::from_legacy(15, 0).unwrap();
    let mut passes = 0;
    let y = solve_window_ab3(&random, &zeros, &[], frames, frames, 0, &spec0, |_, _, _| {
        passes += 1;
        let mut v = vec![0.75f32; n];
        for i in (1..n).step_by(2) {
            v[i] = -0.5;
        }
        Ok(v)
    })
    .unwrap();
    assert_eq!(passes, 16);
    assert!((y[0] - 0.25).abs() < 1e-5 && (y[1] - 1.5).abs() < 1e-5);

    // Non-constant linear velocity v(t) = 2*(1 - t): exact integral over [0, 1] is 1.0 -> x0 = 0.0.
    let spec_lin = FlowSolverSpec::from_legacy(8, 0).unwrap();
    let y_lin = solve_window_ab3(&random, &zeros, &[], frames, frames, 0, &spec_lin, |_, t, _| {
        Ok(vec![2.0 * (1.0 - t); n])
    })
    .unwrap();
    assert!(y_lin.iter().all(|&v| v.abs() < 1e-5), "got {}", y_lin[0]);

    // Mismatched velocity output length fails fast.
    let spec4 = FlowSolverSpec::from_legacy(4, 0).unwrap();
    assert!(solve_window_ab3(&random, &zeros, &[], frames, frames, 0, &spec4, |_, _, _| Ok(vec![0.0])).is_err());

    // Predictor error stops immediately on step 0 without retry.
    let mut fail_passes = 0;
    assert!(solve_window_ab3(&random, &zeros, &[], frames, frames, 0, &spec0, |_, _, _| {
        fail_passes += 1;
        Err(TtsError::Internal("interrupted".into()))
    })
    .is_err());
    assert_eq!(fail_passes, 1);

    // Step sequence passes `None` strictly for the off-grid RK2 midpoint.
    let spec1 = FlowSolverSpec::from_legacy(6, 1).unwrap();
    let mut steps = Vec::new();
    solve_window_ab3(&random, &zeros, &[], frames, frames, 0, &spec1, |_, _, step| {
        steps.push(step);
        Ok(vec![0.0; n])
    })
    .unwrap();
    assert_eq!(
        steps,
        vec![Some(0), None, Some(1), Some(2), Some(3), Some(4), Some(5)]
    );
}

#[test]
fn fill_time_embed_validates_length_and_populates_cos_sin() {
    assert!(fill_time_embed(&mut [], 0.5).is_err());
    assert!(fill_time_embed(&mut vec![0.0; TIME_ROWS * LATENT_DIM - 1], 0.5).is_err());
    assert!(fill_time_embed(&mut vec![0.0; TIME_ROWS * LATENT_DIM + 1], 0.5).is_err());

    let mut buf = vec![0.0f32; TIME_ROWS * LATENT_DIM];
    fill_time_embed(&mut buf, 0.0).unwrap();
    assert!(buf[..LATENT_DIM].iter().all(|&v| v == 1.0));
    assert!(buf[LATENT_DIM..].iter().all(|&v| v == 0.0));

    fill_time_embed(&mut buf, 0.75).unwrap();
    assert!((buf[0] - 0.75_f32.cos()).abs() < 1e-6);
    assert!((buf[LATENT_DIM] - 0.75_f32.sin()).abs() < 1e-6);
}

#[test]
fn power_grid_monotonicity_and_exact_values() {
    for mode in 0..=4 {
        assert!(FlowSolverSpec::from_legacy(0, mode).is_err(), "mode={mode} steps=0");
        assert!(FlowSolverSpec::from_legacy(MAX_DIT_STEPS + 1, mode).is_err(), "mode={mode} steps=MAX+1");
        assert!(FlowSolverSpec::from_legacy(usize::MAX, mode).is_err(), "mode={mode} steps=usize::MAX");
        let max_spec = FlowSolverSpec::from_legacy(MAX_DIT_STEPS, mode).unwrap();
        let max_grid = max_spec.build_time_grid().unwrap();
        assert_eq!(max_grid.len(), MAX_DIT_STEPS + 1);
        assert_eq!((max_grid[0], max_grid[MAX_DIT_STEPS]), (1.0, 0.0));
        assert!(max_grid.windows(2).all(|w| w[0] > w[1]));

        let mut too_many = max_spec.clone();
        too_many.steps = MAX_DIT_STEPS + 1;
        assert!(
            solve_window_ab3(&vec![0.0; 4 * LATENT_DIM], &vec![0.0; 4 * LATENT_DIM], &[], 4, 4, 0, &too_many, |_, _, _| Ok(vec![])).is_err()
        );
        let mut overflow = max_spec;
        overflow.steps = usize::MAX;
        assert!(
            solve_window_ab3(&vec![0.0; 4 * LATENT_DIM], &vec![0.0; 4 * LATENT_DIM], &[], 4, 4, 0, &overflow, |_, _, _| Ok(vec![])).is_err()
        );
    }
    assert_eq!(FlowSolverSpec::from_legacy(5, 0).unwrap().nfe_per_window().unwrap(), 6);
    assert_eq!(FlowSolverSpec::from_legacy(5, 1).unwrap().nfe_per_window().unwrap(), 6);
    assert_eq!(FlowSolverSpec::from_legacy(5, 2).unwrap().nfe_per_window().unwrap(), 6);
    assert_eq!(FlowSolverSpec::from_legacy(5, 3).unwrap().nfe_per_window().unwrap(), 5);
    assert_eq!(FlowSolverSpec::from_legacy(5, 4).unwrap().nfe_per_window().unwrap(), 5);
    assert!(
        FlowSolverSpec {
            steps: usize::MAX,
            grid: TimeGrid::Uniform {},
            use_rk2: true,
            cache: FlowCachePolicy::None {},
        }
        .nfe_per_window()
        .is_err()
    );
    assert_eq!(
        FlowSolverSpec {
            steps: usize::MAX,
            grid: TimeGrid::Uniform {},
            use_rk2: false,
            cache: FlowCachePolicy::None {},
        }
        .nfe_per_window()
        .unwrap(),
        usize::MAX
    );

    for (steps, mode, expected_gamma) in [(4, 3, 1.4_f64), (5, 4, 1.4_f64), (6, 3, 1.5_f64)] {
        assert_eq!(power_grid_gamma(steps), expected_gamma);
        let grid = FlowSolverSpec::from_legacy(steps, mode).unwrap().build_time_grid().unwrap();
        assert_eq!(grid.len(), steps + 1);
        assert_eq!(grid[0], 1.0);
        assert_eq!(grid[steps], 0.0);
        for w in grid.windows(2) {
            assert!(w[0] > w[1], "grid not strictly descending: {grid:?}");
        }
        for (k, &t) in grid.iter().enumerate().take(steps).skip(1) {
            let want = (1.0 - k as f64 / steps as f64).powf(expected_gamma) as f32;
            assert!((t - want).abs() < 1e-6, "k={k} got={t} want={want}");
        }
    }
    // Spot-check exact (1 - k/N)^gamma nodes.
    let g4 = FlowSolverSpec::from_legacy(4, 3).unwrap().build_time_grid().unwrap();
    assert!((g4[1] - 0.668476).abs() < 1e-5 && (g4[2] - 0.378929).abs() < 1e-5 && (g4[3] - 0.143587).abs() < 1e-5);
    let g5 = FlowSolverSpec::from_legacy(5, 4).unwrap().build_time_grid().unwrap();
    assert!((g5[1] - 0.731688).abs() < 1e-5 && (g5[2] - 0.489116).abs() < 1e-5 && (g5[3] - 0.277258).abs() < 1e-5 && (g5[4] - 0.105061).abs() < 1e-5);
    let g6 = FlowSolverSpec::from_legacy(6, 3).unwrap().build_time_grid().unwrap();
    assert!((g6[1] - 0.760726).abs() < 1e-5 && (g6[2] - 0.544331).abs() < 1e-5 && (g6[3] - 0.353553).abs() < 1e-5 && (g6[4] - 0.192450).abs() < 1e-5 && (g6[5] - 0.068041).abs() < 1e-5);
}

#[test]
fn explicit_time_grid_validates_and_integrates() {
    let schedule = vec![1.0, 0.72, 0.41, 0.15, 0.0];
    let spec = FlowSolverSpec {
        steps: 4,
        grid: TimeGrid::Explicit { timesteps: schedule.clone() },
        use_rk2: false,
        cache: FlowCachePolicy::None {},
    };
    assert_eq!(spec.build_time_grid().unwrap(), schedule);
    assert!(spec.validate().is_ok());

    let (frames, n) = (4, 4 * LATENT_DIM);
    let (random, zeros) = (vec![1.0f32; n], vec![0.0f32; n]);
    let mut seen_t = Vec::new();
    let out = solve_window_ab3(&random, &zeros, &[], frames, frames, 0, &spec, |_, t, step| {
        assert!(step.is_some());
        seen_t.push(t);
        Ok(vec![0.25f32; n])
    })
    .unwrap();
    assert_eq!(seen_t, vec![1.0, 0.72, 0.41, 0.15]);
    assert!(out.iter().all(|&v| (v - 0.75).abs() < 1e-5));

    // Reject wrong length, wrong endpoints, non-strictly-descending, and non-finite entries.
    for (steps, ts) in [
        (3, vec![1.0, 0.72, 0.41, 0.15, 0.0]),
        (5, vec![1.0, 0.72, 0.41, 0.15, 0.0]),
        (4, vec![0.99, 0.72, 0.41, 0.15, 0.0]),
        (4, vec![1.0, 0.72, 0.41, 0.15, 0.01]),
        (4, vec![1.0, 0.5, 0.5, 0.15, 0.0]),
        (4, vec![1.0, 0.4, 0.6, 0.15, 0.0]),
        (4, vec![1.0, f32::NAN, 0.4, 0.15, 0.0]),
        (4, vec![1.0, f32::INFINITY, 0.4, 0.15, 0.0]),
    ] {
        let bad = FlowSolverSpec {
            steps,
            grid: TimeGrid::Explicit { timesteps: ts },
            use_rk2: false,
            cache: FlowCachePolicy::None {},
        };
        assert!(bad.validate().is_err(), "expected err for {bad:?}");
    }
}

#[test]
fn should_reuse_at_covers_all_modes() {
    let flags = |mode, steps| {
        let spec = FlowSolverSpec::from_legacy(steps, mode).unwrap();
        (0..steps).map(|s| spec.should_reuse_at(s)).collect::<Vec<_>>()
    };
    assert_eq!(flags(0, 6), vec![false; 6]);
    assert_eq!(flags(1, 6), vec![false, false, false, true, false, false]);
    assert_eq!(flags(2, 6), vec![false, false, true, true, true, false]);
    assert_eq!(flags(3, 5), vec![false; 5]);
    assert_eq!(flags(4, 3), vec![false, false, false]);
    assert_eq!(flags(4, 4), vec![false, false, true, false]);
    assert_eq!(flags(4, 5), vec![false, false, true, false, false]);
    assert_eq!(flags(4, 6), vec![false, false, true, false, false, false]);
}

#[test]
fn solve_window_ab3_power_grid_no_rk2_calls_exact_steps_and_integrates() {
    let (frames, n) = (4, 4 * LATENT_DIM);
    let (random, source) = (vec![1.0f32; n], vec![0.0f32; n]);
    // Constant velocity v(t) = 0.25 over [1, 0] -> exact x0 = 1.0 - 0.25 = 0.75.
    let spec3_5 = FlowSolverSpec::from_legacy(5, DIT_CACHE_POWER_GRID_NO_CACHE).unwrap();
    let mut seen = Vec::new();
    let out_const = solve_window_ab3(&random, &source, &[], frames, frames, 0, &spec3_5, |_, t, step| {
        seen.push((t, step));
        Ok(vec![0.25f32; n])
    })
    .unwrap();
    assert_eq!(seen.len(), 5, "no RK2 midpoint for dit_cache=3");
    assert!(seen.iter().all(|&(_, step)| step.is_some()));
    assert!(out_const.iter().all(|&v| (v - 0.75).abs() < 1e-4));

    // Linear velocity v(t) = 2.0 * (1.0 - t): exact integral over [0, 1] is 1.0 -> x0 = 0.0.
    let spec3_6 = FlowSolverSpec::from_legacy(6, DIT_CACHE_POWER_GRID_NO_CACHE).unwrap();
    let mut seen_lin = 0usize;
    let out_lin = solve_window_ab3(&random, &source, &[], frames, frames, 0, &spec3_6, |_, t, _| {
        seen_lin += 1;
        Ok(vec![2.0 * (1.0 - t); n])
    })
    .unwrap();
    assert_eq!(seen_lin, 6);
    assert!(out_lin.iter().all(|&v| v.abs() < 0.08), "max err {}", out_lin[0]);

    // Mode 4 calls predict exactly dit_steps times and marks allow_cache only on step 2 when steps >= 4.
    let spec4_5 = FlowSolverSpec::from_legacy(5, DIT_CACHE_POWER_GRID_TAYLOR_SEER).unwrap();
    let mut flags = Vec::new();
    solve_window_ab3(&random, &source, &[], frames, frames, 0, &spec4_5, |_, _, step| {
        flags.push(step.is_some_and(|k| spec4_5.should_reuse_at(k)));
        Ok(vec![0.1f32; n])
    })
    .unwrap();
    assert_eq!(flags, vec![false, false, true, false, false]);
}

#[test]
fn taylorseer_extrapolation_matches_formula_and_safely_falls_back() {
    let spec = FlowSolverSpec::from_legacy(5, DIT_CACHE_POWER_GRID_TAYLOR_SEER).unwrap();
    let grid = spec.build_time_grid().unwrap();
    let mut cache = FlowResidualCache::new(&spec.cache);
    let (mut c0, mut c1) = (0usize, 0usize);
    // Linear residual drift: d0(t) = a0 + b0 * t, d1(t) = a1 + b1 * t.
    let (a0, b0, a1, b1) = (1.5f32, -2.0f32, -0.5f32, 3.0f32);
    let mut seen_step2 = None;
    for (step, &t) in grid.iter().take(5).enumerate() {
        let x_in = vec![0.25f32, -0.75f32, 2.0f32, 0.0f32];
        let (h1, reused) = cache
            .eval_dit01(
                &spec,
                &x_in,
                t,
                Some(step),
                |inp| {
                    c0 += 1;
                    Ok(inp.iter().map(|&v| v + a0 + b0 * t).collect())
                },
                |inp| {
                    c1 += 1;
                    Ok(inp.iter().map(|&v| v + a1 + b1 * t).collect())
                },
            )
            .unwrap();
        assert_eq!(reused, step == 2);
        if step == 2 {
            seen_step2 = Some((x_in, h1));
        }
    }
    assert_eq!((c0, c1), (4, 4), "dit0 and dit1 must skip step 2");
    let (x_in, h1) = seen_step2.unwrap();
    let (t_prev, t_curr, t_now) = (grid[0], grid[1], grid[2]);
    let ratio = ((t_now as f64 - t_curr as f64) / (t_curr as f64 - t_prev as f64)) as f32;
    let d0_prev = a0 + b0 * t_prev;
    let d0_curr = a0 + b0 * t_curr;
    let d1_prev = a1 + b1 * t_prev;
    let d1_curr = a1 + b1 * t_curr;
    for (i, &xi) in x_in.iter().enumerate() {
        let want_h0 = xi + d0_curr + 0.75 * ratio * (d0_curr - d0_prev);
        let want_h1 = want_h0 + d1_curr + 0.65 * ratio * (d1_curr - d1_prev);
        assert!((h1[i] - want_h1).abs() < 1e-5, "h1[{i}] {} vs {want_h1}", h1[i]);
    }

    // Missing history falls back to fresh evaluation.
    let mut empty = FlowResidualCache::new(&spec.cache);
    let (mut fc0, mut fc1) = (0usize, 0usize);
    let (fh1, reused) = empty
        .eval_dit01(
            &spec,
            &[1.0, 2.0],
            0.5,
            Some(2),
            |inp| {
                fc0 += 1;
                Ok(inp.iter().map(|&v| v + 1.0).collect())
            },
            |inp| {
                fc1 += 1;
                Ok(inp.iter().map(|&v| v + 2.0).collect())
            },
        )
        .unwrap();
    assert!(!reused && (fc0, fc1) == (1, 1) && fh1 == vec![4.0, 5.0]);

    // Tiny dt (< 1e-7) falls back to fresh evaluation (no div-by-zero).
    let mut dt_cache = FlowResidualCache::new(&spec.cache);
    dt_cache.eval_dit01(&spec, &[1.0], 0.5, Some(0), |_| Ok(vec![2.0]), |_| Ok(vec![4.0])).unwrap();
    dt_cache.eval_dit01(&spec, &[1.0], 0.5 - 1e-8, Some(1), |_| Ok(vec![2.0]), |_| Ok(vec![4.0])).unwrap();
    let (mut dc0, mut dc1) = (0usize, 0usize);
    let (_dh1, dt_reused) = dt_cache
        .eval_dit01(
            &spec,
            &[1.0],
            0.4,
            Some(2),
            |inp| {
                dc0 += 1;
                Ok(inp.iter().map(|&v| v + 1.0).collect())
            },
            |inp| {
                dc1 += 1;
                Ok(inp.iter().map(|&v| v + 2.0).collect())
            },
        )
        .unwrap();
    assert!(!dt_reused && (dc0, dc1) == (1, 1));

    // Non-finite extrapolated activation falls back cleanly to fresh evaluation.
    let mut nf_cache = FlowResidualCache::new(&spec.cache);
    nf_cache.eval_dit01(&spec, &[0.0], 1.0, Some(0), |_| Ok(vec![f32::MAX]), |h| Ok(vec![h[0]])).unwrap();
    nf_cache.eval_dit01(&spec, &[0.0], 0.7, Some(1), |_| Ok(vec![-f32::MAX]), |h| Ok(vec![h[0]])).unwrap();
    let (mut nc0, mut nc1) = (0usize, 0usize);
    let (nh1, nf_reused) = nf_cache
        .eval_dit01(
            &spec,
            &[0.0],
            0.4,
            Some(2),
            |inp| {
                nc0 += 1;
                Ok(vec![inp[0] + 0.5])
            },
            |inp| {
                nc1 += 1;
                Ok(vec![inp[0] + 0.25])
            },
        )
        .unwrap();
    assert!(!nf_reused && (nc0, nc1) == (1, 1) && nh1 == vec![0.75]);
    assert!(nf_cache.is_empty());
}

#[test]
fn flow_residual_cache_releases_early_supports_multi_skip_and_handles_non_finite() {
    // 1. Single skip [2] on 5 steps: buffers cleared immediately at step 2, zero wasted recording on steps 3-4.
    let spec_single = FlowSolverSpec {
        steps: 5,
        grid: TimeGrid::Power { gamma: 1.4 },
        use_rk2: false,
        cache: FlowCachePolicy::TaylorSeerDit01 {
            min_steps: 4,
            skip_steps: vec![2],
            damp_d0: 0.75,
            damp_d1: 0.65,
        },
    };
    let grid5 = spec_single.build_time_grid().unwrap();
    let mut cache = FlowResidualCache::new(&spec_single.cache);
    let (mut d0_calls, mut d1_calls, mut reused_steps) = (0usize, 0usize, Vec::new());
    for (step, &t) in grid5.iter().take(5).enumerate() {
        let (h1, reused) = cache
            .eval_dit01(
                &spec_single,
                &[1.0, 2.0],
                t,
                Some(step),
                |inp| {
                    d0_calls += 1;
                    Ok(inp.iter().map(|&v| v + 0.5 * t).collect())
                },
                |inp| {
                    d1_calls += 1;
                    Ok(inp.iter().map(|&v| v + 0.25 * t).collect())
                },
            )
            .unwrap();
        assert_eq!(h1.len(), 2);
        if reused {
            reused_steps.push(step);
        }
        if step <= 1 {
            assert!(!cache.is_empty(), "must retain history before step 2");
        } else {
            assert!(cache.is_empty(), "must release buffers at step {step} after last skip");
        }
    }
    assert_eq!(reused_steps, vec![2]);
    assert_eq!((d0_calls, d1_calls), (4, 4));

    // 2. Multi-skip [2, 4] on 6 steps keeps history until step 4, then releases immediately.
    let spec_multi = FlowSolverSpec {
        steps: 6,
        grid: TimeGrid::Power { gamma: 1.5 },
        use_rk2: false,
        cache: FlowCachePolicy::TaylorSeerDit01 {
            min_steps: 5,
            skip_steps: vec![2, 4],
            damp_d0: 0.75,
            damp_d1: 0.65,
        },
    };
    let grid6 = spec_multi.build_time_grid().unwrap();
    let mut cache_multi = FlowResidualCache::new(&spec_multi.cache);
    let (mut m0, mut m1, mut m_reused) = (0usize, 0usize, Vec::new());
    for (step, &t) in grid6.iter().take(6).enumerate() {
        let (_h1, reused) = cache_multi
            .eval_dit01(
                &spec_multi,
                &[0.5, -0.5],
                t,
                Some(step),
                |inp| {
                    m0 += 1;
                    Ok(inp.iter().map(|&v| v + 0.1 * t).collect())
                },
                |inp| {
                    m1 += 1;
                    Ok(inp.iter().map(|&v| v + 0.2 * t).collect())
                },
            )
            .unwrap();
        if reused {
            m_reused.push(step);
        }
        if step < 4 {
            assert!(!cache_multi.is_empty(), "must keep history until step 4 (at step {step})");
        } else {
            assert!(cache_multi.is_empty(), "must clear buffers at step {step}");
        }
    }
    assert_eq!(m_reused, vec![2, 4]);
    assert_eq!((m0, m1), (4, 4));

    // 3. LegacyDit1 releases cached residual right after the final odd reuse step.
    let spec_odd = FlowSolverSpec::from_legacy(5, 1).unwrap();
    let mut odd_cache = FlowResidualCache::new(&spec_odd.cache);
    let mut odd_reused = Vec::new();
    for step in 0..5 {
        let (_h1, reused) = odd_cache
            .eval_dit01(
                &spec_odd,
                &[1.0],
                1.0 - step as f32 * 0.2,
                Some(step),
                |x| Ok(x.to_vec()),
                |x| Ok(vec![x[0] + 0.5]),
            )
            .unwrap();
        if reused {
            odd_reused.push(step);
        }
        if step >= 3 {
            assert!(odd_cache.is_empty(), "LegacyDit1 must clear after last reuse step 3");
        }
    }
    assert_eq!(odd_reused, vec![3]);
}

#[test]
fn rk2_midpoint_bypasses_and_preserves_taylorseer_history() {
    let expected_steps = vec![
        Some(0), // step 0 (record)
        None,    // step 0 RK2 midpoint (MUST NOT read, record, or clear step-0 history)
        Some(1), // step 1 (record)
        Some(2), // step 2 (extrapolate from step 0 & step 1, then release)
        Some(3), // step 3 (cleared)
        Some(4), // step 4 (cleared)
    ];

    for grid in [TimeGrid::Uniform {}, TimeGrid::Power { gamma: 1.4 }] {
        let spec = FlowSolverSpec {
            steps: 5,
            grid,
            use_rk2: true,
            cache: FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 4,
                skip_steps: vec![2],
                damp_d0: 0.75,
                damp_d1: 0.65,
            },
        };
        let (frames, n) = (4, 4 * LATENT_DIM);
        let (random, source) = (vec![1.0f32; n], vec![0.0f32; n]);
        let mut cache = FlowResidualCache::new(&spec.cache);
        let (mut seen_steps, mut reused_indices, mut d0, mut d1) = (Vec::new(), Vec::new(), 0usize, 0usize);
        let mut idx = 0usize;
        let _ = solve_window_ab3(&random, &source, &[], frames, frames, 0, &spec, |inp, t, step| {
            seen_steps.push(step);
            let (h1, reused) = cache.eval_dit01(
                &spec,
                inp,
                t,
                step,
                |x| {
                    d0 += 1;
                    Ok(x.iter().map(|&v| v + 0.1 * t).collect())
                },
                |x| {
                    d1 += 1;
                    Ok(x.iter().map(|&v| v + 0.2 * t).collect())
                },
            )?;
            if reused {
                reused_indices.push(idx);
            }
            if step.is_none() {
                assert!(!cache.is_empty(), "RK2 midpoint must preserve step-0 TaylorSeer history");
            }
            if idx >= 3 {
                assert!(cache.is_empty(), "cache must be empty immediately after step 2");
            }
            idx += 1;
            Ok(vec![h1[0] * 0.0 + 0.25; n])
        })
        .unwrap();
        assert_eq!(seen_steps, expected_steps);
        assert_eq!(reused_indices, vec![3], "eval index 3 is solver step 2");
        assert_eq!((d0, d1), (5, 5), "6 total NFEs minus 1 skipped step 2");
        assert!(cache.is_empty());
    }
}
