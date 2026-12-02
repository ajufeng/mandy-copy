use std::sync::mpsc;
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST,
    THREAD_PRIORITY_NORMAL,
};

use super::*;

const LIMIT: Duration = Duration::from_secs(5);

fn pending() -> Arc<Pending> {
    let p = Pending::new(Vec::new(), None);
    p.queue_state.store(MAKING, Ordering::Relaxed);
    Arc::new(p)
}

/// Hold B in its predicate while A refuses. With the global completion
/// lock neither of A's parked waiters could return until B let it go.
#[test]
fn refusal_wakes_all_its_waiters_independently_of_another_pipeline() {
    for panics in [false, true] {
        let (a, b) = (pending(), pending());
        let (entered, parked) = mpsc::channel();
        let (finished, results) = mpsc::channel();
        let (hold, held) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        std::thread::scope(|s| {
            for _ in 0..2 {
                let (a, entered, finished) = (&a, entered.clone(), finished.clone());
                s.spawn(move || {
                    let mut first = true;
                    a.completion.wait(Instant::now(), LIMIT * 3, || {
                        if first {
                            first = false;
                            entered.send(()).unwrap();
                        }
                        a.made.get().is_some()
                    });
                    finished.send(gone(a)).unwrap();
                });
            }
            for _ in 0..2 {
                parked.recv_timeout(LIMIT).unwrap();
            }
            // Acquire after the last predicate check: both can now be woken.
            a.completion.wait(Instant::now(), Duration::ZERO, || true);
            let other = &b;
            s.spawn(move || {
                let mut first = true;
                other.completion.wait(Instant::now(), LIMIT * 3, || {
                    if first {
                        first = false;
                        hold.send(()).unwrap();
                        resume.recv_timeout(LIMIT * 2).unwrap();
                    }
                    other.made.get().is_some()
                });
            });
            held.recv_timeout(LIMIT).unwrap();
            s.spawn(|| {
                a.make_with(|| {
                    assert!(!panics, "synthetic compiler panic");
                    None
                })
            });
            let first = results.recv_timeout(LIMIT);
            let second = first.as_ref().ok().map(|_| results.recv_timeout(LIMIT));
            release.send(()).unwrap();
            assert!(b.made.get().is_none());
            b.make_with(|| None);
            assert_eq!(
                (first, second),
                (Ok(Gone::Refused), Some(Ok(Gone::Refused)))
            );
        });
    }
}

fn priority() -> i32 {
    // SAFETY: plain query of this dedicated test thread's base priority.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

#[test]
fn a_worker_with_a_waiter_restores_its_priority_even_on_unwind() {
    std::thread::spawn(|| {
        for base in [THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_BELOW_NORMAL] {
            completion::set_current(base);
            for panics in [false, true] {
                let p = pending();
                start(&p, REQUESTED);
                let _caller = p.completion.demand();
                let mut observed = None;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    p.completion.build(base, || {
                        observed = Some(priority());
                        assert!(!panics, "synthetic unwind through build guard");
                    });
                }));
                assert_eq!(result.is_err(), panics);
                assert_eq!((observed, priority()), (Some(THREAD_PRIORITY_NORMAL), base));
            }
        }
    })
    .join()
    .unwrap();
}

#[test]
fn priority_tracks_live_waiters_during_an_early_build() {
    let (p, next) = (pending(), pending());
    let (query, queries) = mpsc::channel();
    let (answer, answers) = mpsc::channel();
    let (entered, entering) = mpsc::channel();
    std::thread::scope(|s| {
        let (p, next) = (&p, &next);
        let worker = s.spawn(move || {
            completion::set_current(THREAD_PRIORITY_LOWEST);
            p.completion.build(THREAD_PRIORITY_LOWEST, || {
                while queries.recv_timeout(LIMIT).is_ok() {
                    answer.send(priority()).unwrap();
                }
            });
            next.completion.build(THREAD_PRIORITY_LOWEST, || {
                let _late = p.completion.demand();
                assert_eq!(priority(), THREAD_PRIORITY_LOWEST);
            });
        });
        let sample = || {
            query.send(()).unwrap();
            answers.recv_timeout(LIMIT).unwrap()
        };
        start(p, REQUESTED);
        assert_eq!(
            sample(),
            THREAD_PRIORITY_LOWEST,
            "a request need not block a frame"
        );
        let waiter = s.spawn(move || {
            let mut entered = Some(entered);
            p.completion.wait(Instant::now(), LIMIT * 3, || {
                if let Some(entered) = entered.take() {
                    entered.send(()).unwrap();
                }
                p.made.get().is_some()
            });
        });
        entering.recv_timeout(LIMIT).unwrap();
        // Pass the predicate lock after the first waiter has joined and parked.
        p.completion.wait(Instant::now(), Duration::ZERO, || true);
        assert_eq!(sample(), THREAD_PRIORITY_NORMAL);
        let synchronous = p.completion.demand();
        p.make_with(|| None);
        waiter.join().unwrap();
        assert_eq!(
            sample(),
            THREAD_PRIORITY_NORMAL,
            "the synchronous caller still waits"
        );
        drop(synchronous);
        assert_eq!(sample(), THREAD_PRIORITY_LOWEST, "the last caller left");
        drop(query);
        worker.join().unwrap();
    });
}

#[test]
fn a_request_whose_wait_budget_expired_does_not_boost_a_later_build() {
    std::thread::spawn(|| {
        completion::set_current(THREAD_PRIORITY_LOWEST);
        for budget in [Duration::ZERO, Duration::from_millis(1)] {
            let p = pending();
            start(&p, REQUESTED);
            until_made(&p, budget, &Mutex::new(Queue::new()));
            p.completion.build(THREAD_PRIORITY_LOWEST, || {
                assert_eq!(priority(), THREAD_PRIORITY_LOWEST);
            });
        }
    })
    .join()
    .unwrap();
}
