use super::*;
use std::io;
use std::time::Duration;

#[test]
fn parallel_for_preserves_grain_alignment_and_exact_coverage() {
    let profile = DeviceProfile::probe();
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
    let n = 1024usize;
    let grain = 16usize;
    let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();

    pool.parallel_for(n, grain, |start, end| {
        assert_eq!(start % grain, 0);
        assert!(end <= n);
        for hit in &hits[start..end] {
            hit.fetch_add(1, Ordering::Relaxed);
        }
    });

    for h in &hits {
        assert_eq!(h.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn worker_affinity_pinning_runs_cleanly_on_linux() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
    let observed = AtomicUsize::new(0);
    pool.parallel_for(64, 16, |start, end| {
        observed.fetch_add(end - start, Ordering::Relaxed);
    });
    assert_eq!(observed.load(Ordering::Relaxed), 64);
}

#[test]
fn hot_burst_uses_zero_mutex_wakeups_and_parks_cleanly_on_idle() {
    // Use a generous spin window here so parallel `cargo test` OS scheduling jitter cannot
    // spuriously expire the spin timer mid-burst under `[profile.test.package.voice-hal]
    // opt-level = 2` (500k spins shrink below a ~4 ms Linux timeslice when optimized);
    // production default is `DEFAULT_SPIN_ITERS` (12_000).
    let pool = ClusterThreadPool::with_cores_and_spin(
        ClusterRole::PerfSteady,
        vec![0, 1, 2, 3],
        50_000_000,
    );
    // Warmup dispatch so all background workers are active and spinning.
    pool.parallel_for(128, 16, |_, _| {});
    let wakeups_after_warmup = pool.cold_wakeups();

    // Simulate 240 consecutive Code Predictor matmuls (2 full frames) in a tight hot burst.
    let total = AtomicUsize::new(0);
    for _ in 0..240 {
        pool.parallel_for(256, 16, |start, end| {
            total.fetch_add(end - start, Ordering::Relaxed);
        });
    }
    assert_eq!(total.load(Ordering::Relaxed), 240 * 256);
    assert_eq!(
        pool.cold_wakeups(),
        wakeups_after_warmup,
        "hot burst must incur zero Mutex/Condvar wakeups"
    );

    // Now test idle parking with a short-spin pool.
    let idle_pool =
        ClusterThreadPool::with_cores_and_spin(ClusterRole::PerfSteady, vec![0, 1, 2, 3], 64);
    idle_pool.parallel_for(128, 16, |_, _| {});
    // Wait briefly for all 3 background workers to exhaust 64 spins and park on Condvar.
    for _ in 0..100 {
        if idle_pool.parked_workers() == 3 {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        idle_pool.parked_workers(),
        3,
        "all background workers must park cleanly when idle"
    );

    // Dispatch after parking must cleanly wake all workers and compute exact coverage.
    let after_wake = AtomicUsize::new(0);
    idle_pool.parallel_for(256, 16, |start, end| {
        after_wake.fetch_add(end - start, Ordering::Relaxed);
    });
    assert_eq!(after_wake.load(Ordering::Relaxed), 256);
    assert!(idle_pool.cold_wakeups() >= 1);
}

#[test]
fn concurrent_callers_partial_tiles_and_rapid_drop_never_deadlock() {
    let pool = Arc::new(ClusterThreadPool::with_cores_and_spin(
        ClusterRole::PerfSteady,
        vec![0, 1, 2, 3, 4, 5],
        128,
    ));
    let mut callers = Vec::new();
    for t in 0..4usize {
        let p = Arc::clone(&pool);
        callers.push(thread::spawn(move || {
            for iter in 0..80usize {
                // Mix partial-worker tile counts (2 tiles on 6 threads) and full dispatches.
                let n = if iter % 3 == 0 { 32 } else { 192 };
                let sum = AtomicUsize::new(0);
                p.parallel_for(n, 16, |start, end| {
                    sum.fetch_add((end - start) * (t + 1), Ordering::Relaxed);
                });
                assert_eq!(sum.load(Ordering::Relaxed), n * (t + 1));
            }
        }));
    }
    for c in callers {
        c.join().expect("caller thread ok");
    }
    drop(pool);

    // Rapid create -> park/spin -> drop lifecycle stress test.
    for spin in [0usize, 16, 1024] {
        let p = ClusterThreadPool::with_cores_and_spin(
            ClusterRole::PerfSteady,
            vec![0, 1, 2, 3],
            spin,
        );
        p.parallel_for(64, 16, |_, _| {});
        drop(p);
    }
}

#[test]
fn worker_panic_propagates_and_poison_rejects_waiters() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, usize::MAX]);
    let result = catch_unwind(AssertUnwindSafe(|| {
        pool.parallel_for(2, 1, |start, _| {
            if start != 0 {
                panic!("worker sentinel");
            }
        })
    }));
    assert_eq!(
        result.unwrap_err().downcast_ref::<&str>(),
        Some(&"worker sentinel")
    );
    assert_eq!(pool.affinity_failures(), 1);
    for n in [1, 2] {
        assert!(catch_unwind(AssertUnwindSafe(|| pool.parallel_for(n, 1, |_, _| {}))).is_err());
    }
}

#[test]
fn same_pool_recursion_runs_on_caller_and_worker_locally() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
    let hits = AtomicUsize::new(0);
    pool.parallel_for(2, 1, |_, _| {
        let tid = thread::current().id();
        pool.parallel_for(64, 8, |start, end| {
            assert_eq!(tid, thread::current().id());
            assert_eq!((start, end), (0, 64));
            hits.fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(hits.load(Ordering::Relaxed), 2);
}

#[test]
fn queued_caller_observes_worker_failure_before_dispatch() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
    let barrier = std::sync::Barrier::new(2);
    let ran = AtomicBool::new(false);
    thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            barrier.wait();
            catch_unwind(AssertUnwindSafe(|| {
                pool.parallel_for(2, 1, |_, _| {
                    ran.store(true, Ordering::Relaxed);
                })
            }))
            .is_err()
        });
        let dispatch = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(2, 1, |start, _| {
                if start != 0 {
                    barrier.wait();
                    // Allow the other caller to contend for this dispatch.
                    thread::sleep(Duration::from_millis(5));
                    panic!("background failure");
                }
            })
        }));
        assert!(dispatch.is_err());
        assert!(waiter.join().unwrap());
    });
    assert!(!ran.load(Ordering::Relaxed));
}

#[test]
fn unified_pool_scoped_cap_zero_spin_and_mask_update_work() {
    let pool = ClusterThreadPool::with_cluster_mask(
        ClusterRole::AllNonLittle,
        4,
        vec![0, 1, 2, 3],
        64,
    );
    // Uncapped dispatch covers all 64 elements cleanly
    let sum = AtomicUsize::new(0);
    pool.parallel_for(64, 8, |s, e| {
        sum.fetch_add(e - s, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 64);

    // Scoped worker cap (e.g. cap=2, then cap=1) still covers 100% of range and restores
    {
        let _cap2 = pool.scoped_worker_cap(2);
        let s2 = AtomicUsize::new(0);
        pool.parallel_for(64, 8, |s, e| {
            s2.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(s2.load(Ordering::Relaxed), 64);
    }
    {
        let _cap1 = pool.scoped_worker_cap(1);
        let s1 = AtomicUsize::new(0);
        pool.parallel_for(64, 8, |s, e| {
            s1.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(s1.load(Ordering::Relaxed), 64);
    }

    // Zero-spin Eco mode + dynamic cluster mask switch works without respawning threads
    pool.set_spin_iters(0);
    pool.update_affinity_mask(&[0, 1]);
    let s3 = AtomicUsize::new(0);
    pool.parallel_for(64, 8, |s, e| {
        s3.fetch_add(e - s, Ordering::Relaxed);
    });
    assert_eq!(s3.load(Ordering::Relaxed), 64);
}

#[test]
fn parallel_chunks_mut_handles_empty_zero_chunk_and_single_thread() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    let calls = AtomicUsize::new(0);

    let mut empty: Vec<u32> = Vec::new();
    pool.parallel_chunks_mut(&mut empty, 4, |_, _| {
        calls.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    let mut non_empty = vec![1u32, 2, 3, 4];
    pool.parallel_chunks_mut(&mut non_empty, 0, |_, _| {
        calls.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(non_empty, vec![1, 2, 3, 4]);

    let single = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let mut data = vec![0usize; 12];
    single.parallel_chunks_mut(&mut data, 3, |chunk_start, sub| {
        assert_eq!(chunk_start, 0);
        assert_eq!(sub.len(), 12);
        for (ci, row) in sub.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = (chunk_start + ci) * 10 + j;
            }
        }
    });
    let expected: Vec<usize> = (0..4).flat_map(|c| (0..3).map(move |j| c * 10 + j)).collect();
    assert_eq!(data, expected);
}

#[test]
fn parallel_chunks_mut_disjoint_multi_thread_and_non_divisible_remainder() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);

    // Divisible multi-thread writes (64 chunks of 8 elements).
    let stride = 8usize;
    let num_chunks = 64usize;
    let mut grid = vec![0usize; num_chunks * stride];
    let visits = AtomicUsize::new(0);
    pool.parallel_chunks_mut(&mut grid, stride, |chunk_start, sub| {
        assert_eq!(sub.len() % stride, 0);
        for (local_chunk, row) in sub.chunks_exact_mut(stride).enumerate() {
            let c = chunk_start + local_chunk;
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = c * 100 + j + 1;
            }
            visits.fetch_add(1, Ordering::Relaxed);
        }
    });
    assert_eq!(visits.load(Ordering::Relaxed), num_chunks);
    for c in 0..num_chunks {
        for j in 0..stride {
            assert_eq!(grid[c * stride + j], c * 100 + j + 1);
        }
    }

    // Non-divisible remainder (25 elements, chunk_len = 4 -> 6 full + 1 trailing of len 1).
    for threads in [2usize, 4usize] {
        let p =
            ClusterThreadPool::with_cores(ClusterRole::PerfSteady, (0..threads).collect());
        let mut buf = vec![0usize; 25];
        p.parallel_chunks_mut(&mut buf, 4, |chunk_start, sub| {
            let elem_base = chunk_start * 4;
            for (offset, slot) in sub.iter_mut().enumerate() {
                *slot = elem_base + offset + 1;
            }
        });
        let expected: Vec<usize> = (1..=25).collect();
        assert_eq!(buf, expected);
    }

    // Single partial chunk where chunk_len > slice.len().
    let mut small = vec![0usize; 3];
    pool.parallel_chunks_mut(&mut small, 10, |chunk_start, sub| {
        assert_eq!(chunk_start, 0);
        assert_eq!(sub.len(), 3);
        for (i, slot) in sub.iter_mut().enumerate() {
            *slot = i + 7;
        }
    });
    assert_eq!(small, vec![7, 8, 9]);
}

#[test]
fn parallel_chunks_mut_nested_reentrancy_and_send_not_sync() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    // `Cell<usize>` is `Send` and `!Sync`, proving only `T: Send` is required.
    let mut cells: Vec<Cell<usize>> = (0..48).map(|_| Cell::new(0)).collect();
    pool.parallel_chunks_mut(&mut cells, 12, |outer_start, outer_sub| {
        let outer_tid = thread::current().id();
        pool.parallel_chunks_mut(outer_sub, 4, |inner_start, inner_sub| {
            assert_eq!(thread::current().id(), outer_tid);
            assert_eq!(inner_start, 0);
            let base = outer_start * 12;
            for (i, cell) in inner_sub.iter().enumerate() {
                cell.set(base + i + 1);
            }
        });
    });
    let got: Vec<usize> = cells.into_iter().map(Cell::into_inner).collect();
    let expected: Vec<usize> = (1..=48).collect();
    assert_eq!(got, expected);
}

#[test]
fn partial_worker_spawn_failure_degrades_cleanly() {
    let mut attempts = 0usize;
    let pool = ClusterThreadPool::with_mask_and_spin_with_spawner(
        ClusterRole::PerfSteady,
        vec![0, 1, 2, 3],
        vec![0, 1, 2, 3],
        64,
        |worker_idx, core_id, shared| {
            attempts += 1;
            if worker_idx == 0 {
                thread::Builder::new()
                    .name(format!("voice-partial-w{}", worker_idx + 1))
                    .spawn(move || worker_loop(worker_idx + 1, core_id, shared))
            } else {
                Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "simulated spawn failure",
                ))
            }
        },
    );

    // Must stop on first spawn error so background worker IDs stay contiguous.
    assert_eq!(attempts, 2);
    assert_eq!(pool.num_threads(), 2);
    assert_eq!(pool.core_ids().len(), 2);
    assert_eq!(pool.workers.len(), 1);
    assert_eq!(pool.shared.max_active_workers.load(Ordering::Acquire), 2);

    let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
    pool.parallel_for(64, 8, |start, end| {
        for hit in &hits[start..end] {
            hit.fetch_add(1, Ordering::Relaxed);
        }
    });
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

    let mut data = vec![0usize; 33];
    pool.parallel_chunks_mut(&mut data, 5, |chunk_start, sub| {
        let base = chunk_start * 5;
        for (i, slot) in sub.iter_mut().enumerate() {
            *slot = base + i + 1;
        }
    });
    assert_eq!(data, (1..=33).collect::<Vec<_>>());

    {
        let _cap = pool.scoped_worker_cap(8);
        assert_eq!(pool.shared.max_active_workers.load(Ordering::Acquire), 2);
    }
    drop(pool);
}

#[test]
fn total_worker_spawn_failure_falls_back_to_caller_only() {
    let mut attempts = 0usize;
    let pool = ClusterThreadPool::with_mask_and_spin_with_spawner(
        ClusterRole::PerfSteady,
        vec![0, 1, 2, 3],
        vec![0, 1, 2, 3],
        64,
        |_worker_idx, _core_id, _shared| {
            attempts += 1;
            Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "simulated total spawn failure",
            ))
        },
    );

    assert_eq!(attempts, 1);
    assert_eq!(pool.num_threads(), 1);
    assert_eq!(pool.core_ids().len(), 1);
    assert!(pool.workers.is_empty());
    assert_eq!(pool.shared.max_active_workers.load(Ordering::Acquire), 1);

    let caller_tid = thread::current().id();
    let total = AtomicUsize::new(0);
    pool.parallel_for(64, 8, |start, end| {
        assert_eq!(thread::current().id(), caller_tid);
        total.fetch_add(end - start, Ordering::Relaxed);
    });
    assert_eq!(total.load(Ordering::Relaxed), 64);

    let mut buf = vec![0usize; 19];
    pool.parallel_chunks_mut(&mut buf, 4, |chunk_start, sub| {
        assert_eq!(chunk_start, 0);
        for (i, slot) in sub.iter_mut().enumerate() {
            *slot = i + 1;
        }
    });
    assert_eq!(buf, (1..=19).collect::<Vec<_>>());
    drop(pool);
}

#[test]
fn drop_recovers_from_poisoned_locks_after_worker_panic() {
    let pool = ClusterThreadPool::with_cores_and_spin(ClusterRole::PerfSteady, vec![0, 1], 16);
    let shared = Arc::clone(&pool.shared);

    // Explicitly poison `park_lock` and `panic_payloads` on another thread.
    let poison_park = thread::spawn(move || {
        let _g = shared.park_lock.lock().unwrap();
        panic!("poison park_lock");
    });
    assert!(poison_park.join().is_err());
    assert!(pool.shared.park_lock.is_poisoned());

    // Wait briefly so the background worker parks on the poisoned `park_lock` without panicking.
    for _ in 0..100 {
        if pool.parked_workers() == 1 {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }

    // Trigger a worker panic and verify the pool propagates it cleanly.
    let panic_res = catch_unwind(AssertUnwindSafe(|| {
        pool.parallel_for(2, 1, |start, _| {
            if start != 0 {
                panic!("worker boom with poisoned lock");
            }
        });
    }));
    assert_eq!(
        panic_res.unwrap_err().downcast_ref::<&str>(),
        Some(&"worker boom with poisoned lock")
    );
    assert!(pool.shared.failed.load(Ordering::Acquire));

    // Poison `panic_payloads` and verify empty-payload recovery path doesn't panic on remove(0).
    let shared_for_payload = Arc::clone(&pool.shared);
    let poison_payload = thread::spawn(move || {
        let _g = shared_for_payload.panic_payloads.lock().unwrap();
        panic!("poison panic_payloads");
    });
    assert!(poison_payload.join().is_err());
    assert!(pool.shared.panic_payloads.is_poisoned());
    assert!(pool
        .shared
        .panic_payloads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty());

    unsafe fn noop_job(_ctx: *const (), _start: usize, _end: usize) {}
    let empty_err = catch_unwind(AssertUnwindSafe(|| {
        pool.dispatch_epoch(noop_job, std::ptr::null(), 2, 1, 2, || {});
    }));
    assert_eq!(
        empty_err.unwrap_err().downcast_ref::<&str>(),
        Some(&"voice worker pool poisoned by callback panic")
    );

    let drop_res = catch_unwind(AssertUnwindSafe(move || {
        drop(pool);
    }));
    assert!(
        drop_res.is_ok(),
        "Drop must recover from poisoned locks without double-panic"
    );
}

#[test]
fn scoped_thread_qos_nests_and_recovers_on_panic() {
    let _normal = qos_test_normal_guard();
    assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
    {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        assert_eq!(current_thread_qos(), ThreadQosClass::Utility);
        {
            let _b = scoped_thread_qos(ThreadQosClass::Background);
            assert_eq!(current_thread_qos(), ThreadQosClass::Background);
        }
        assert_eq!(current_thread_qos(), ThreadQosClass::Utility);

        let panicked = catch_unwind(|| {
            let _b = scoped_thread_qos(ThreadQosClass::Background);
            assert_eq!(current_thread_qos(), ThreadQosClass::Background);
            panic!("unwind qos guard");
        });
        assert!(panicked.is_err());
        assert_eq!(current_thread_qos(), ThreadQosClass::Utility);
    }
    assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
}

#[test]
fn scoped_thread_qos_baseline_query_failure_skips_native_mutation_and_restores_tls() {
    #[cfg(target_vendor = "apple")]
    use std::collections::HashMap;
    use std::sync::Barrier;

    let pool = ClusterThreadPool::with_cores(ClusterRole::PrimeBurst, vec![0, 1, 2, 3]);
    assert_eq!(pool.num_threads(), 4);
    #[cfg(target_vendor = "apple")]
    let caller_tid = thread::current().id();

    // Capture each worker's native Apple baseline (if on Apple) before injecting failure.
    #[cfg(target_vendor = "apple")]
    let orig_native: HashMap<thread::ThreadId, Option<(libc::qos_class_t, libc::c_int)>> = {
        let _normal = qos_test_normal_guard();
        let mu = Mutex::new(HashMap::new());
        let b = Barrier::new(4);
        pool.parallel_for(4, 1, |_, _| {
            if thread::current().id() != caller_tid {
                mu.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(thread::current().id(), query_apple_thread_qos());
            }
            b.wait();
        });
        let map = mu.into_inner().unwrap_or_else(|e| e.into_inner());
        assert_eq!(map.len(), 3);
        map
    };

    // Inject baseline-query failure exclusively across the real ClusterThreadPool dispatch.
    let fail = ScopedQosBaselineFailGuard::inject_failure();
    #[cfg(target_vendor = "apple")]
    let caller_orig_native = query_apple_thread_qos();

    let post_tls = Arc::new(Mutex::new(Vec::new()));
    let post_tls_cb = Arc::clone(&post_tls);
    #[cfg(target_vendor = "apple")]
    let post_native = Arc::new(Mutex::new(HashMap::new()));
    #[cfg(target_vendor = "apple")]
    let post_native_cb = Arc::clone(&post_native);
    *pool
        .shared
        .post_restore_hook
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |worker_id, qos| {
        post_tls_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((worker_id, qos));
        #[cfg(target_vendor = "apple")]
        post_native_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(thread::current().id(), query_apple_thread_qos());
    }));

    let in_task_tls = Mutex::new(Vec::new());
    let in_task_writes = Mutex::new(Vec::new());
    #[cfg(target_vendor = "apple")]
    let in_task_native = Mutex::new(HashMap::new());
    {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        let b = Barrier::new(4);
        pool.parallel_for(4, 1, |_, _| {
            in_task_tls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(current_thread_qos());
            in_task_writes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(SCOPED_QOS_NATIVE_WRITES.load(Ordering::SeqCst));
            #[cfg(target_vendor = "apple")]
            if thread::current().id() != caller_tid {
                in_task_native
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(thread::current().id(), query_apple_thread_qos());
            }
            b.wait();
        });
        #[cfg(target_vendor = "apple")]
        {
            let (cq, crel) = query_apple_thread_qos().expect("caller native qos ok");
            let (oq, orel) = caller_orig_native.expect("caller orig native qos ok");
            assert_eq!(cq as u32, oq as u32);
            assert_eq!(crel, orel);
        }
    }

    assert_eq!(fail.native_writes(), 0);
    assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
    assert_eq!(
        in_task_tls.into_inner().unwrap_or_else(|e| e.into_inner()),
        vec![ThreadQosClass::Utility; 4]
    );
    assert_eq!(
        in_task_writes
            .into_inner()
            .unwrap_or_else(|e| e.into_inner()),
        vec![0usize; 4]
    );
    let mut restored_tls = post_tls.lock().unwrap_or_else(|e| e.into_inner()).clone();
    restored_tls.sort_by_key(|&(wid, _)| wid);
    assert_eq!(
        restored_tls,
        vec![
            (1, ThreadQosClass::Foreground),
            (2, ThreadQosClass::Foreground),
            (3, ThreadQosClass::Foreground),
        ]
    );

    #[cfg(target_vendor = "apple")]
    {
        let in_map = in_task_native
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        let post_map = post_native.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(in_map.len(), 3);
        assert_eq!(post_map.len(), 3);
        for (tid, orig_opt) in &orig_native {
            let (oq, orel) = orig_opt.expect("orig worker native qos ok");
            let (iq, irel) = in_map[tid].expect("in-task worker native qos ok");
            assert_eq!(iq as u32, oq as u32);
            assert_eq!(irel, orel);
            let (rq, rrel) = post_map[tid].expect("post-restore worker native qos ok");
            assert_eq!(rq as u32, oq as u32);
            assert_eq!(rrel, orel);
        }
    }
    drop(fail);

    // Also sanity-check the set_native=false branch skips restore_native while restoring TLS.
    let mut set_calls = 0usize;
    let mut restore_calls = 0usize;
    let (prev, native) = enter_scoped_qos(
        ThreadQosClass::Background,
        || Some((0x15u32, -3i32)),
        |_| {
            set_calls += 1;
            false
        },
    );
    assert_eq!(current_thread_qos(), ThreadQosClass::Background);
    assert_eq!(set_calls, 1);
    assert_eq!(native, None);
    exit_scoped_qos(prev, native, |_| restore_calls += 1);
    assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
    assert_eq!(restore_calls, 0);
}

#[test]
fn cluster_pool_restores_qos_before_completion_on_normal_and_panic() {
    use std::sync::Barrier;

    let _normal = qos_test_normal_guard();
    let install_hook = |p: &ClusterThreadPool| {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_cb = Arc::clone(&log);
        *p.shared
            .post_restore_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |worker_id, qos| {
            log_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((worker_id, qos));
        }));
        log
    };

    // Use a huge spin budget so Apple background zero-spin parking is genuinely exercised.
    let pool = ClusterThreadPool::with_cores_and_spin(
        ClusterRole::PrimeBurst,
        vec![0, 1, 2, 3],
        50_000_000,
    );
    assert_eq!(pool.num_threads(), 4);

    // 1. Utility dispatch: NO follow-up foreground dispatch; hook observes restored Foreground
    //    strictly after _qos_guard drops and before WorkerDoneGuard publishes completion.
    let post_util = install_hook(&pool);
    {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        let barrier = Barrier::new(4);
        let obs = Mutex::new(Vec::new());
        pool.parallel_for(4, 1, |start, end| {
            obs.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((end - start, current_thread_qos()));
            barrier.wait();
        });
        assert_eq!(
            obs.into_inner().unwrap_or_else(|e| e.into_inner()),
            vec![(1, ThreadQosClass::Utility); 4]
        );
    }
    let mut util_restored = post_util.lock().unwrap_or_else(|e| e.into_inner()).clone();
    util_restored.sort_by_key(|&(wid, _)| wid);
    assert_eq!(
        util_restored,
        vec![
            (1, ThreadQosClass::Foreground),
            (2, ThreadQosClass::Foreground),
            (3, ThreadQosClass::Foreground),
        ]
    );

    // On Apple, non-Foreground workers skip the 50M spin loop and park promptly at 0% CPU.
    // On Linux/Android, spin behavior is intentionally unchanged from `main`.
    #[cfg(target_vendor = "apple")]
    {
        for _ in 0..100 {
            if pool.parked_workers() == 3 {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            pool.parked_workers(),
            3,
            "non-Foreground Apple workers must park cleanly without busy-spinning"
        );
    }

    // 2. Background dispatch: NO follow-up foreground dispatch.
    let post_bg = install_hook(&pool);
    {
        let _b = scoped_thread_qos(ThreadQosClass::Background);
        let barrier = Barrier::new(4);
        let obs = Mutex::new(Vec::new());
        pool.parallel_for(4, 1, |start, end| {
            obs.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((end - start, current_thread_qos()));
            barrier.wait();
        });
        assert_eq!(
            obs.into_inner().unwrap_or_else(|e| e.into_inner()),
            vec![(1, ThreadQosClass::Background); 4]
        );
    }
    let mut bg_restored = post_bg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    bg_restored.sort_by_key(|&(wid, _)| wid);
    assert_eq!(
        bg_restored,
        vec![
            (1, ThreadQosClass::Foreground),
            (2, ThreadQosClass::Foreground),
            (3, ThreadQosClass::Foreground),
        ]
    );

    // 3. Panic inside worker task: worker restores Foreground strictly before WorkerDoneGuard drops.
    let panic_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
    assert_eq!(panic_pool.num_threads(), 2);
    let post_panic = install_hook(&panic_pool);
    let caught = catch_unwind(AssertUnwindSafe(|| {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        panic_pool.parallel_for(2, 1, |start, _| {
            if start != 0 {
                panic!("qos panic sentinel");
            }
        });
    }));
    assert_eq!(
        caught.unwrap_err().downcast_ref::<&str>(),
        Some(&"qos panic sentinel")
    );
    assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
    assert_eq!(
        post_panic.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        vec![(1, ThreadQosClass::Foreground)]
    );
}

#[test]
fn nested_pool_dispatch_propagates_logical_qos_from_worker_to_inner_pool() {
    use crate::runtime::overlapped_pool::OverlappedWorkerPool;
    use std::sync::Barrier;

    let _normal = qos_test_normal_guard();
    let outer = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
    let inner_cluster = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
    let inner_overlapped = OverlappedWorkerPool::new("hal-nested-qos", 1);
    assert_eq!(outer.num_threads(), 2);
    assert_eq!(inner_cluster.num_threads(), 2);
    assert_eq!(inner_overlapped.num_extra_workers(), 1);
    let caller_tid = thread::current().id();
    let worker_ran_nested = AtomicBool::new(false);

    // Record post-restore hook observations across outer & inner cluster pools.
    let outer_post = Arc::new(Mutex::new(Vec::new()));
    let outer_post_cb = Arc::clone(&outer_post);
    *outer
        .shared
        .post_restore_hook
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |wid, qos| {
        outer_post_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((wid, qos));
    }));
    let inner_post = Arc::new(Mutex::new(Vec::new()));
    let inner_post_cb = Arc::clone(&inner_post);
    *inner_cluster
        .shared
        .post_restore_hook
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |wid, qos| {
        inner_post_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((wid, qos));
    }));

    // Dispatch from a Utility caller -> outer worker -> inner_cluster & inner_overlapped.
    // All assertions run AFTER barrier joins so a failure can never deadlock.
    let outer_util_obs = Mutex::new(Vec::new());
    let inner_cluster_util_obs = Mutex::new(Vec::new());
    let inner_ov_util_obs = Mutex::new(Vec::new());
    let inner_ov_util_res: Mutex<Option<Option<Result<(), ()>>>> = Mutex::new(None);
    {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        let outer_barrier = Barrier::new(2);
        outer.parallel_for(2, 1, |_, _| {
            outer_util_obs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(current_thread_qos());
            outer_barrier.wait();
            if thread::current().id() != caller_tid {
                let inner_b = Barrier::new(2);
                inner_cluster.parallel_for(2, 1, |_, _| {
                    inner_cluster_util_obs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(current_thread_qos());
                    inner_b.wait();
                });
                let ov_b = Barrier::new(2);
                let res: Option<Result<(), ()>> = inner_overlapped.dispatch_overlapped(
                    1,
                    &|_| {
                        inner_ov_util_obs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(current_thread_qos());
                        ov_b.wait();
                    },
                    &|| false,
                    || {
                        inner_ov_util_obs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(current_thread_qos());
                        ov_b.wait();
                        Ok(())
                    },
                );
                *inner_ov_util_res.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                worker_ran_nested.store(true, Ordering::Release);
            }
        });
    }
    assert!(worker_ran_nested.load(Ordering::Acquire));
    assert_eq!(
        outer_util_obs.into_inner().unwrap_or_else(|e| e.into_inner()),
        vec![ThreadQosClass::Utility; 2]
    );
    assert_eq!(
        inner_cluster_util_obs
            .into_inner()
            .unwrap_or_else(|e| e.into_inner()),
        vec![ThreadQosClass::Utility; 2]
    );
    assert_eq!(
        inner_ov_util_obs
            .into_inner()
            .unwrap_or_else(|e| e.into_inner()),
        vec![ThreadQosClass::Utility; 2]
    );
    assert_eq!(
        inner_ov_util_res
            .into_inner()
            .unwrap_or_else(|e| e.into_inner()),
        Some(Some(Ok(())))
    );
    // Both outer and inner workers restored Foreground BEFORE completion (no follow-up dispatch).
    assert_eq!(
        outer_post.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        vec![(1, ThreadQosClass::Foreground)]
    );
    assert_eq!(
        inner_post.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        vec![(1, ThreadQosClass::Foreground)]
    );
}

#[cfg(target_vendor = "apple")]
#[test]
fn apple_native_qos_restores_before_completion_without_followup_dispatch() {
    use std::collections::HashMap;
    use std::sync::Barrier;

    type QosMap = HashMap<usize, Option<(libc::qos_class_t, libc::c_int)>>;

    let _normal = qos_test_normal_guard();
    let (initial_qos, initial_rel) =
        query_apple_thread_qos().expect("pthread_get_qos_class_np failed");
    let pool = ClusterThreadPool::with_cores(ClusterRole::PrimeBurst, vec![0, 1, 2, 3]);
    assert_eq!(pool.num_threads(), 4);
    let caller_tid = thread::current().id();

    let post_restore: Arc<Mutex<QosMap>> = Arc::new(Mutex::new(HashMap::new()));
    let post_cb = Arc::clone(&post_restore);
    *pool
        .shared
        .post_restore_hook
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |worker_id, _| {
        post_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(worker_id, query_apple_thread_qos());
    }));

    // 1. Normal completion under Utility, NO subsequent foreground dispatch.
    let worker_utility_obs = Mutex::new(Vec::new());
    {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        let (q, rel) = query_apple_thread_qos().expect("pthread_get_qos_class_np failed");
        assert_eq!(q as u32, libc::qos_class_t::QOS_CLASS_UTILITY as u32);
        assert_eq!(rel, 0);
        let b = Barrier::new(4);
        pool.parallel_for(4, 1, |_, _| {
            if thread::current().id() != caller_tid {
                worker_utility_obs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(query_apple_thread_qos());
            }
            b.wait();
        });
    }
    let (after_qos, after_rel) =
        query_apple_thread_qos().expect("pthread_get_qos_class_np failed");
    assert_eq!(after_qos as u32, initial_qos as u32);
    assert_eq!(after_rel, initial_rel);
    let utility_samples = worker_utility_obs
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(utility_samples.len(), 3);
    for sample in utility_samples {
        let (wq, wrel) = sample.expect("pthread_get_qos_class_np failed");
        assert_eq!(wq as u32, libc::qos_class_t::QOS_CLASS_UTILITY as u32);
        assert_eq!(wrel, 0);
    }
    let restored_map = post_restore.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert_eq!(restored_map.len(), 3);
    for wid in 1..=3 {
        let (rq, rrel) = restored_map[&wid].expect("post-restore pthread_get_qos_class_np failed");
        assert_eq!(
            rq as u32,
            libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE as u32
        );
        assert_eq!(rrel, 0);
    }

    // 2. Panic unwind restores exact (qos_class, rel_prio) on caller AND worker pre-completion.
    let panicked_caller = catch_unwind(|| {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        let (q, rel) = query_apple_thread_qos().expect("pthread_get_qos_class_np failed");
        assert_eq!(q as u32, libc::qos_class_t::QOS_CLASS_UTILITY as u32);
        assert_eq!(rel, 0);
        panic!("unwind native qos guard");
    });
    assert!(panicked_caller.is_err());
    let (unwind_qos, unwind_rel) =
        query_apple_thread_qos().expect("pthread_get_qos_class_np failed");
    assert_eq!(unwind_qos as u32, initial_qos as u32);
    assert_eq!(unwind_rel, initial_rel);

    let panic_pool = ClusterThreadPool::with_cores(ClusterRole::PrimeBurst, vec![0, 1]);
    assert_eq!(panic_pool.num_threads(), 2);
    let panic_post: Arc<Mutex<QosMap>> = Arc::new(Mutex::new(HashMap::new()));
    let panic_post_cb = Arc::clone(&panic_post);
    *panic_pool
        .shared
        .post_restore_hook
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |worker_id, _| {
        panic_post_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(worker_id, query_apple_thread_qos());
    }));
    let panicked_worker = catch_unwind(AssertUnwindSafe(|| {
        let _u = scoped_thread_qos(ThreadQosClass::Utility);
        panic_pool.parallel_for(2, 1, |start, _| {
            if start != 0 {
                panic!("apple worker qos panic");
            }
        });
    }));
    assert!(panicked_worker.is_err());
    let panic_restored = panic_post.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert_eq!(panic_restored.len(), 1);
    let (prq, prrel) = panic_restored[&1].expect("post-panic pthread_get_qos_class_np failed");
    assert_eq!(
        prq as u32,
        libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE as u32
    );
    assert_eq!(prrel, 0);
}
