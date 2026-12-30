//! Shared checks for contiguous, nonempty C arrays.
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(super) type Result<T> = std::result::Result<T, i32>;

pub(super) unsafe fn read<'a, T>(p: *const T, n: usize) -> Result<&'a [T]> {
    if p.is_null()
        || !p.is_aligned()
        || n == 0
        || n > isize::MAX as usize / std::mem::size_of::<T>()
    {
        return Err(-1);
    }
    Ok(std::slice::from_raw_parts(p, n))
}

pub(super) unsafe fn write<'a, T>(p: *mut T, n: usize) -> Result<&'a mut [T]> {
    if p.is_null()
        || !p.is_aligned()
        || n == 0
        || n > isize::MAX as usize / std::mem::size_of::<T>()
    {
        return Err(-1);
    }
    Ok(std::slice::from_raw_parts_mut(p, n))
}

pub(super) fn guard(f: impl FnOnce() -> Result<()>) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).map_or(-2, |r| r.err().unwrap_or(0))
}
