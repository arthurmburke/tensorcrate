//! Turning fusion on and off.

use std::cell::Cell;

/// Whether programs run as one kernel, or as one kernel per instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum Mode {
    #[default]
    Fused,
    /// Every instruction becomes the existing [`Kernels`](crate::tensors::Kernels) operation it names,
    /// with every intermediate materialized — what the code did before fusion,
    /// and on the host the exact reference fusion is tested against.
    Unfused,
}

thread_local! {
    static MODE: Cell<Mode> = const { Cell::new(Mode::Fused) };
}

/// This thread's fusion mode.
pub fn mode() -> Mode {
    MODE.with(Cell::get)
}

/// Set this thread's fusion mode.
pub fn set_mode(mode: Mode) {
    MODE.with(|cell| cell.set(mode));
}

/// Run `f` with this thread's fusion mode set to `mode`, restoring the previous
/// one afterwards — even if `f` panics.
pub fn with_mode<R>(mode: Mode, f: impl FnOnce() -> R) -> R {
    struct Restore(Mode);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_mode(self.0);
        }
    }
    let _restore = Restore(self::mode());
    set_mode(mode);
    f()
}
