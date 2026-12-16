//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the thread
//! that made it (its [`Home`]). The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.
//!
//! **Homes.** A reset allocator goes back to the thread that made it, not
//! to one pool for every thread: a thread that records dozens of lists a
//! frame would pass its allocators, and what its lists grew them to, on to
//! lighter threads, until every allocator is the size of the heaviest list
//! it ever met. The cost: a thread keeps its reset allocators until it ends
//! (then they are released), so many long-lived threads that seldom record
//! keep more alive than one pool would. Ported from larpcity/larp#5573 by
//! brutalizer69.
//!
//! **Retiring.** Under Wine an allocator's memory is the host driver's own:
//! vkd3d-proton keeps the Vulkan command buffers of every list opened on it
//! and resets its pool without releasing them, and RADV keeps each command
//! buffer's largest command stream and upload buffer, on the card where all
//! of its memory is CPU-visible. Each command buffer of an allocator stays
//! the size of the heaviest list it met: card memory no pool of the account
//! names, which only grows (several GB an hour on a 16 GB Radeon, while
//! every pool stayed level, when any thread took any free allocator). A
//! home keeps that to one thread's lists; nothing but the allocator's
//! release gives it back. So there an allocator is released after
//! [`RETIRE_AFTER_WINE`] resets, one a frame at most, instead of going back
//! to its home, and its thread makes one anew when it needs one
//! (`LARP_ALLOCATOR_RESETS`: the resets, 0 never; unset elsewhere, where
//! making an allocator is the costly part and its memory the PC's).

use std::cell::RefCell;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and compute queue lists.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// One thread's allocators reset and free, by kind, the last given back
/// taken first (module comment).
struct Home<T> {
    inner: Mutex<HomeInner<T>>,
}

struct HomeInner<T> {
    by_kind: [Vec<T>; 3],
    /// The thread has ended: what comes back is released.
    closed: bool,
}

impl<T> Home<T> {
    fn new() -> Self {
        Self { inner: Mutex::new(HomeInner { by_kind: [Vec::new(), Vec::new(), Vec::new()], closed: false }) }
    }

    /// Keeps `item` for its thread, or drops it where the thread has ended:
    /// whether it was kept.
    fn push(&self, kind: usize, item: T, free: &AtomicUsize) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            drop(inner);
            drop(item);
            return false;
        }
        inner.by_kind[kind].push(item);
        free.fetch_add(1, Relaxed);
        true
    }

    fn pop(&self, kind: usize, free: &AtomicUsize) -> Option<T> {
        let item = self.inner.lock().unwrap_or_else(|e| e.into_inner()).by_kind[kind].pop();
        if item.is_some() {
            free.fetch_sub(1, Relaxed);
        }
        item
    }

    /// The thread ends: takes no more, and gives what it keeps to the caller
    /// to drop outside the lock. A give-back that reached the home before
    /// this drops its item, uncounted.
    fn close(&self, free: &AtomicUsize) -> Vec<T> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        let mut kept = Vec::with_capacity(inner.by_kind.iter().map(Vec::len).sum());
        for items in &mut inner.by_kind {
            free.fetch_sub(items.len(), Relaxed);
            kept.append(items);
        }
        kept
    }
}

/// Gives `item` back to the thread that made it (`home`): reset (`reset`)
/// and kept there, or released where the thread has ended or it is due
/// (`retires`, asked only of an item its thread would keep). Whether it was
/// kept.
fn return_home<T>(
    home: &Weak<Home<T>>,
    kind: usize,
    item: T,
    free: &AtomicUsize,
    retires: impl FnOnce(&T) -> bool,
    reset: impl FnOnce(&T),
) -> bool {
    let Some(home) = home.upgrade() else {
        return false;
    };
    if retires(&item) {
        return false;
    }
    reset(&item);
    home.push(kind, item, free)
}

/// Allocators reset and free in every thread's [`Home`], for the report.
static FREE: AtomicUsize = AtomicUsize::new(0);

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    /// The thread that made it; none for a list of an ending thread.
    home: Weak<Home<Arc<Pooled>>>,
    /// An exclusive native recording. Check busy allocators without
    /// acquiring their lease-state locks.
    recording: AtomicBool,
    /// Its resets since it was made ([`retire_after`]).
    resets: AtomicU32,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, Release);
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resets an allocator is released after under Wine (module comment):
/// some eight seconds of frames at 40 a second. Long enough that making
/// allocators and growing their command buffers again is no cost a frame
/// shows, short enough that what a heavy list left in them does not add up.
/// With each thread keeping its own allocators more of them are alive at
/// once than with one shared stack, so they are let go sooner: at 600 a
/// 16 GB Radeon at 5120x1440 sat near its budget, at 300 it did not.
const RETIRE_AFTER_WINE: u32 = 300;

fn retirement_limit(asked: Option<&str>, wine: bool) -> u32 {
    asked.and_then(|s| s.trim().parse().ok()).unwrap_or(if wine { RETIRE_AFTER_WINE } else { 0 })
}

/// A zero limit disables retirement.
fn retire_after() -> u32 {
    static AFTER: OnceLock<u32> = OnceLock::new();
    *AFTER.get_or_init(|| {
        let asked = std::env::var("LARP_ALLOCATOR_RESETS").ok();
        let after = retirement_limit(asked.as_deref(), crate::host::on_wine());
        if after != 0 {
            tracing::info!(
                "command allocators: each is released after {after} resets, one a frame at most, so the host driver \
                 gives back the command buffers it keeps for it (LARP_ALLOCATOR_RESETS; 0 keeps them for good)"
            );
        }
        after
    })
}

/// The frame an allocator was last retired in: one a frame at most, so the
/// release of its command buffers is no hitch.
static RETIRED_AT: AtomicU64 = AtomicU64::new(u64::MAX);

fn claim_retirement(last: &AtomicU64, frame: u64) -> bool {
    // A delayed thread with an older frame must not reopen the current one.
    last.fetch_update(Relaxed, Relaxed, |prev| (prev == u64::MAX || prev < frame).then_some(frame)).is_ok()
}

/// Whether `pooled`, with no lease and no thread, is to be released now
/// rather than reset and kept.
fn retires(pooled: &Pooled) -> bool {
    let after = retire_after();
    if after == 0 {
        return false;
    }
    // Only free() can reach this allocator here. A due allocator that
    // misses this frame's slot stays due without growing the counter.
    let resets = pooled.resets.load(Relaxed);
    if resets < after {
        pooled.resets.store(resets + 1, Relaxed);
        return false;
    }
    claim_retirement(&RETIRED_AT, crate::queue::presented())
}

/// Resets an allocator no lease and no thread holds and keeps it for the
/// thread that made it, or lets it go where that thread has ended or it is
/// due ([`retires`]).
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    // Where it is released, every list recorded from it has landed (no
    // lease is out), which is all D3D12 asks before an allocator's release.
    // The last reference goes with `pooled` here or with the lease that
    // called.
    let home = pooled.home.clone();
    let kind = pooled.kind;
    let retire = |p: &Arc<Pooled>| {
        let due = retires(p);
        if due {
            COUNTS[RETIRED].fetch_add(1, Relaxed);
        }
        due
    };
    return_home(&home, kind, pooled, &FREE, retire, |p| {
        // `retires` counted this reset when it found the allocator not due.
        // SAFETY: every list recorded from it since its reset gave its lease
        // back: none is recording, and none the card may still run.
        if let Err(e) = unsafe { p.allocator.Reset() } {
            crate::host::fail(format_args!("a command allocator did not reset ({e})"));
        }
        COUNTS[RESET].fetch_add(1, Relaxed);
    });
}

/// A thread's allocators for the frame, by kind, and its [`Home`] (made
/// with its first allocator).
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
    home: Option<Arc<Home<Arc<Pooled>>>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retirement_defaults_to_wine_and_respects_explicit_limits() {
        assert_eq!(retirement_limit(None, false), 0);
        assert_eq!(retirement_limit(None, true), RETIRE_AFTER_WINE);
        assert_eq!(retirement_limit(Some(" 0 "), true), 0);
        assert_eq!(retirement_limit(Some("12"), false), 12);
        assert_eq!(retirement_limit(Some("invalid"), true), RETIRE_AFTER_WINE);
    }

    #[test]
    fn retirement_allows_one_release_per_frame_even_with_late_callers() {
        let last = AtomicU64::new(u64::MAX);
        assert!(claim_retirement(&last, 0));
        assert!(!claim_retirement(&last, 0));
        assert!(claim_retirement(&last, 2));
        assert!(!claim_retirement(&last, 1));
        assert!(!claim_retirement(&last, 2));
        assert!(claim_retirement(&last, 3));
    }

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::{COMPUTE, COPY, DIRECT, Home, drain_preserving_capacity, return_home};

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn each_thread_takes_back_only_what_it_gave_and_free_counts_all() {
        let free = AtomicUsize::new(0);
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());

        heavy.push(DIRECT, "heavy-1", &free);
        heavy.push(DIRECT, "heavy-2", &free);
        light.push(DIRECT, "light-1", &free);
        light.push(COPY, "light-copy", &free);
        light.push(COMPUTE, "light-compute", &free);
        assert_eq!(free.load(Relaxed), 5);

        assert_eq!(light.pop(DIRECT, &free), Some("light-1"));
        assert_eq!(light.pop(DIRECT, &free), None);
        assert_eq!(heavy.pop(DIRECT, &free), Some("heavy-2"));
        assert_eq!(heavy.pop(DIRECT, &free), Some("heavy-1"));
        assert_eq!(light.pop(COPY, &free), Some("light-copy"));
        assert_eq!(light.pop(COMPUTE, &free), Some("light-compute"));
        assert_eq!(free.load(Relaxed), 0);
    }

    #[test]
    fn a_give_back_after_its_thread_ended_is_released_unreset() {
        let free = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);
        let mut resets = 0;

        assert!(return_home(&weak, DIRECT, "kept", &free, |_| false, |_| resets += 1));
        assert_eq!(resets, 1);
        assert_eq!(free.load(Relaxed), 1);
        assert_eq!(home.pop(DIRECT, &free), Some("kept"));
        assert_eq!(free.load(Relaxed), 0);

        // The thread ending while a give-back holds its home: the item is
        // reset, then dropped, and not counted free.
        assert!(home.close(&free).is_empty());
        assert!(!return_home(&weak, DIRECT, "closed", &free, |_| false, |_| resets += 1));
        assert_eq!(resets, 2);
        assert_eq!(free.load(Relaxed), 0);
        assert_eq!(home.pop(DIRECT, &free), None);

        // Its home gone: no reset, and retirement is not asked (the frame's
        // one release is not spent on it).
        drop(home);
        let mut asked = false;
        let given = return_home(
            &weak,
            DIRECT,
            "ended",
            &free,
            |_| {
                asked = true;
                true
            },
            |_| resets += 1,
        );
        assert!(!given);
        assert!(!asked);
        assert_eq!(resets, 2);
        assert_eq!(free.load(Relaxed), 0);
    }

    #[test]
    fn closing_a_home_gives_up_what_it_keeps() {
        let free = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);

        assert!(home.push(DIRECT, 10u32, &free));
        assert!(home.push(COPY, 20u32, &free));
        assert!(home.push(COMPUTE, 30u32, &free));
        assert_eq!(free.load(Relaxed), 3);

        assert_eq!(home.close(&free), [10, 20, 30]);
        assert_eq!(free.load(Relaxed), 0);

        drop(home);
        assert!(weak.upgrade().is_none());
    }

    /// Stands for an allocator: counted alive until dropped, as `Pooled`
    /// counts `ALIVE`.
    struct Alive<'a>(&'a AtomicUsize);

    impl<'a> Alive<'a> {
        fn new(alive: &'a AtomicUsize) -> Self {
            alive.fetch_add(1, Relaxed);
            Self(alive)
        }
    }

    impl Drop for Alive<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Relaxed);
        }
    }

    #[test]
    fn a_retiring_allocator_is_released_and_not_kept() {
        let free = AtomicUsize::new(0);
        let alive = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);
        let mut resets = 0;

        let due = Alive::new(&alive);
        let young = Alive::new(&alive);
        assert_eq!(alive.load(Relaxed), 2);

        assert!(!return_home(&weak, DIRECT, due, &free, |_| true, |_| resets += 1));
        assert_eq!(resets, 0);
        assert_eq!(alive.load(Relaxed), 1);
        assert_eq!(free.load(Relaxed), 0);
        assert!(home.pop(DIRECT, &free).is_none());

        assert!(return_home(&weak, DIRECT, young, &free, |_| false, |_| resets += 1));
        assert_eq!(resets, 1);
        assert_eq!(alive.load(Relaxed), 1);
        assert_eq!(free.load(Relaxed), 1);

        // The thread ends: what its home keeps is released too.
        drop(home.close(&free));
        assert_eq!(alive.load(Relaxed), 0);
        assert_eq!(free.load(Relaxed), 0);
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn a_retired_command_allocator_leaves_its_home_and_the_alive_count() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicU32};

        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;

        use super::{ALIVE, COUNTS, KINDS, Pooled};

        let mut device: Option<ID3D12Device> = None;
        // SAFETY: create the default device with a live output slot.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12 device");
        let device = device.expect("device");
        let free = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        // As `take` makes one, for this home.
        let make = || {
            // SAFETY: plain object creation.
            let allocator = unsafe { device.CreateCommandAllocator(KINDS[DIRECT]) }.expect("allocator");
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind: DIRECT,
                home: Arc::downgrade(&home),
                recording: AtomicBool::new(false),
                resets: AtomicU32::new(0),
                state: Mutex::default(),
            })
        };
        // SAFETY: no list was opened on it.
        let reset = |p: &Arc<Pooled>| unsafe { p.allocator.Reset() }.expect("reset");
        let before = COUNTS[ALIVE].load(Relaxed);

        let (due, young) = (make(), make());
        assert_eq!(COUNTS[ALIVE].load(Relaxed), before + 2);
        assert!(!return_home(&due.home.clone(), DIRECT, due, &free, |_| true, reset));
        assert_eq!(COUNTS[ALIVE].load(Relaxed), before + 1);
        assert_eq!(free.load(Relaxed), 0);
        assert!(home.pop(DIRECT, &free).is_none());

        assert!(return_home(&young.home.clone(), DIRECT, young, &free, |_| false, reset));
        assert_eq!(COUNTS[ALIVE].load(Relaxed), before + 1);
        assert_eq!(free.load(Relaxed), 1);

        drop(home.close(&free));
        assert_eq!(COUNTS[ALIVE].load(Relaxed), before);
        assert_eq!(free.load(Relaxed), 0);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        // The home first: what `let_go` gives back is released, not kept.
        if let Some(home) = self.home.take() {
            drop(home.close(&FREE));
        }
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()], home: None })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().rev().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let home = taken.home.get_or_insert_with(|| Arc::new(Home::new())).clone();
                    let p = take(kind, Some(&home))?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, None)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled.recording.load(Relaxed) || pooled.recording.swap(true, Acquire) {
        return false;
    }
    let mut state = lock(pooled);
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept in the thread's [`Home`] or made,
/// taken by that thread (`home`) or by one list alone.
fn take(kind: usize, home: Option<&Arc<Home<Arc<Pooled>>>>) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.and_then(|h| h.pop(kind, &FREE));
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                home: home.map(Arc::downgrade).unwrap_or_default(),
                recording: AtomicBool::new(false),
                resets: AtomicU32::new(0),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = home.is_some();
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const RETIRED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); allocators alive; and, since the start, allocators
/// released for their age ([`retires`]).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {} released for their age since the start; host lists not sent as \
         they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        COUNTS[RETIRED].load(Relaxed),
        skipped as f64 / frames,
    );
}
