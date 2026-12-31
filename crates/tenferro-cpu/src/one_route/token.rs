//! The placement token of one lane, which ends with the lane (E4).

use std::{cell::RefCell, mem, process, rc::Rc};

use tenferro_core::op::Error;
use threadteam::Exec;

/// The forked token of a lane while the lane runs, and nothing afterwards.
///
/// An engine holds only `'static` values, but the token borrows the team of the
/// split engine. A lane is a `&mut Engine`, so safe code can move the engine
/// out of it (`mem::replace`) and keep it, for example in a thread-local. The
/// token therefore stays in this slot: [`LaneToken::scope`] empties it before
/// the borrow ends, and [`LaneToken::lend`] gives it only to a callback. An
/// engine that was kept finds an empty slot.
///
/// The slot is an `Rc` in the engine, so neither leaves the thread of the lane.
pub(super) struct LaneToken(RefCell<Option<Exec<'static>>>);

/// Empties the slot when the scope ends, also by a panic. It is a local
/// variable of [`LaneToken::scope`], so no caller can skip it.
struct Revoke(Rc<LaneToken>);

impl Drop for Revoke {
    fn drop(&mut self) {
        match self.0 .0.try_borrow_mut() {
            Ok(mut token) => drop(token.take()),
            // A callback of `lend` would still run on this thread below the
            // scope that called it. The token must not outlive its team.
            Err(_) => process::abort(),
        }
    }
}

impl LaneToken {
    /// Calls `f` with a slot that holds `token` until `f` ends.
    pub(super) fn scope<R>(token: Exec<'_>, f: impl FnOnce(Rc<Self>) -> R) -> R {
        // SAFETY: only the lifetime changes. The extended token is reachable
        // through the slot alone: the field is private to this module, `lend`
        // reborrows it for a callback that works for every lifetime, and
        // nothing else reads it. `Revoke` takes it out of the slot and drops it
        // before this function returns or unwinds, that is, while the original
        // borrow still lives. No unwinding is possible before the guard exists.
        let token = unsafe { mem::transmute::<Exec<'_>, Exec<'static>>(token) };
        let guard = Revoke(Rc::new(Self(RefCell::new(Some(token)))));
        f(guard.0.clone())
    }

    /// Lends the token to `f`.
    ///
    /// # Errors
    /// Returns [`Error::Lanes`] once the lane has ended.
    pub(super) fn lend<R>(&self, f: impl FnOnce(Exec<'_>) -> Result<R, Error>) -> Result<R, Error> {
        match self.0.try_borrow_mut().as_deref_mut() {
            Ok(Some(token)) => f(token.reborrow()),
            _ => Err(Error::Lanes("the lane of this engine has ended".into())),
        }
    }

    /// The threads of the lane, or one once it has ended.
    pub(super) fn threads(&self) -> usize {
        match self.0.try_borrow().as_deref() {
            Ok(Some(token)) => token.budget().get(),
            _ => 1,
        }
    }
}
