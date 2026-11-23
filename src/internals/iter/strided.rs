//! Strided views over component data.
//!
//! [`Strided`] and [`StridedMut`] are the strided counterparts of `&[T]` and `&mut [T]`: element
//! `i` lives `i * stride` bytes after element `0`, where the stride is chosen by whoever creates
//! the view rather than being fixed at `size_of::<T>()`.
//!
//! That is enough to describe, without copying:
//!
//! - an ordinary contiguous slice (`stride == size_of::<T>()`),
//! - one field of an array of records (`stride == size_of::<Record>()`),
//! - one component of an interleaved, array-of-structs archetype,
//! - every n-th element of a slice.
//!
//! Both types implement [`TrustedRandomAccess`], so they plug into [`IndexedIter`], tuple zipping
//! and parallel iteration exactly as slices do.

use std::{
    fmt,
    marker::PhantomData,
    ops::{Index, IndexMut, Range},
    ptr::NonNull,
};

use super::indexed::{IndexedIter, TrustedRandomAccess};

/// Checks the invariants shared by [`Strided`] and [`StridedMut`] constructors.
#[inline]
fn check_geometry<T>(ptr: NonNull<T>, len: usize, stride: usize) {
    // Bounding the whole extent means index arithmetic (`i * stride` for any `i <= len`) can
    // never overflow, whatever the caller passed in.
    assert!(
        len.checked_mul(stride)
            .is_some_and(|bytes| bytes <= isize::MAX as usize),
        "strided view extends beyond isize::MAX bytes"
    );
    debug_assert!(ptr.is_aligned(), "strided view pointer is misaligned");
    debug_assert_eq!(
        stride % align_of::<T>(),
        0,
        "strided view stride is not a multiple of the element alignment"
    );
}

/// A shared view of `len` values of type `T`, `stride` bytes apart.
///
/// This is to [`StridedMut`] what `&[T]` is to `&mut [T]`.
pub struct Strided<'a, T> {
    ptr: NonNull<T>,
    len: usize,
    stride: usize,
    _marker: PhantomData<&'a T>,
}

impl<'a, T> Strided<'a, T> {
    /// Creates a view from its raw parts.
    ///
    /// # Panics
    /// Panics if `len * stride` overflows `isize`.
    ///
    /// # Safety
    /// For the lifetime `'a`, and for every `i < len`:
    /// - `ptr` offset by `i * stride` bytes must point to an initialised `T`, aligned for `T`,
    ///   that is not mutated through any other pointer.
    /// - Those bytes must all lie within a single allocation.
    ///
    /// Elements may overlap (`stride < size_of::<T>()`) since shared access never conflicts, but
    /// `stride` must be a multiple of `align_of::<T>()`.
    pub unsafe fn from_raw_parts(ptr: NonNull<T>, len: usize, stride: usize) -> Self {
        check_geometry(ptr, len, stride);
        Self {
            ptr,
            len,
            stride,
            _marker: PhantomData,
        }
    }

    /// Creates a contiguous view of a slice.
    pub fn from_slice(slice: &'a [T]) -> Self {
        Self {
            ptr: NonNull::from(slice).cast(),
            len: slice.len(),
            stride: size_of::<T>(),
            _marker: PhantomData,
        }
    }

    /// The number of elements in the view.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the view has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The distance in bytes between consecutive elements.
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Returns the elements as a slice, if they are laid out contiguously.
    pub fn as_contiguous(&self) -> Option<&'a [T]> {
        if self.len <= 1 || self.stride == size_of::<T>() {
            // Safety: the elements are `size_of::<T>()` apart (or there is at most one), and the
            // constructor's contract makes each of them valid for `'a`.
            Some(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) })
        } else {
            None
        }
    }

    /// Returns a reference to the element at `index`, or `None` if it is out of bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&'a T> {
        if index < self.len {
            // Safety: `index < len`.
            Some(unsafe { self.get_unchecked(index) })
        } else {
            None
        }
    }

    /// Returns a reference to the element at `index` without bounds checking.
    ///
    /// # Safety
    /// `index` must be less than `self.len()`.
    #[inline]
    pub unsafe fn get_unchecked(&self, index: usize) -> &'a T {
        debug_assert!(index < self.len);
        // Safety: the caller guarantees `index < len`, and the constructor's contract makes the
        // element at that offset valid for `'a`.
        unsafe { &*self.ptr.as_ptr().byte_add(index * self.stride) }
    }

    /// Returns an iterator over the elements.
    #[inline]
    pub fn iter(&self) -> IndexedIter<Self> {
        IndexedIter::new(*self)
    }

    /// Returns the view of the elements in `range`.
    ///
    /// # Panics
    /// Panics if the range is out of bounds or decreasing.
    pub fn subview(self, range: Range<usize>) -> Self {
        assert!(range.start <= range.end, "subview range is decreasing");
        let (_, tail) = self.split_at(range.start);
        let (view, _) = tail.split_at(range.end - range.start);
        view
    }

    /// Reinterprets the elements as values of type `C`.
    ///
    /// # Safety
    /// Every element must be a valid `C`, which in practice means `C` is `T` or has the same
    /// size, alignment and validity as `T`.
    #[inline]
    pub unsafe fn cast<C>(self) -> Strided<'a, C> {
        debug_assert_eq!(size_of::<T>(), size_of::<C>());
        debug_assert_eq!(align_of::<T>(), align_of::<C>());
        Strided {
            ptr: self.ptr.cast(),
            len: self.len,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Splits the view into `[0, index)` and `[index, len)`.
    ///
    /// # Panics
    /// Panics if `index > len`.
    pub fn split_at(self, index: usize) -> (Self, Self) {
        assert!(index <= self.len, "split index out of bounds");
        // `wrapping_byte_add` because for `index == len` the result may lie past the end of the
        // allocation (e.g. a field view over an array of records). That pointer is never
        // dereferenced since the right half is then empty.
        let right = self.ptr.as_ptr().wrapping_byte_add(index * self.stride);
        (
            Self {
                ptr: self.ptr,
                len: index,
                stride: self.stride,
                _marker: PhantomData,
            },
            Self {
                // Safety: the offset is tiny compared to the address space, so it cannot wrap to null.
                ptr: unsafe { NonNull::new_unchecked(right) },
                len: self.len - index,
                stride: self.stride,
                _marker: PhantomData,
            },
        )
    }
}

impl<T> Clone for Strided<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Strided<'_, T> {}

impl<T: fmt::Debug> fmt::Debug for Strided<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<'a, T> From<&'a [T]> for Strided<'a, T> {
    fn from(slice: &'a [T]) -> Self {
        Self::from_slice(slice)
    }
}

impl<T> Index<usize> for Strided<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &T {
        self.get(index).expect("index out of bounds")
    }
}

impl<'a, T> IntoIterator for Strided<'a, T> {
    type Item = &'a T;
    type IntoIter = IndexedIter<Self>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        IndexedIter::new(self)
    }
}

// Safety: a `Strided` only grants shared access to `T`s, like `&[T]`.
unsafe impl<T: Sync> Send for Strided<'_, T> {}
unsafe impl<T: Sync> Sync for Strided<'_, T> {}

// Safety: `get_unchecked` is sound for `i < len`, and `split_at` returns disjoint ranges.
unsafe impl<'a, T> TrustedRandomAccess for Strided<'a, T> {
    type Item = &'a T;

    #[inline]
    fn len(&self) -> usize {
        Strided::len(self)
    }

    #[inline]
    unsafe fn get_unchecked(&mut self, i: usize) -> Self::Item {
        unsafe { Strided::get_unchecked(self, i) }
    }

    #[inline]
    fn split_at(self, index: usize) -> (Self, Self) {
        Strided::split_at(self, index)
    }
}

/// A mutable view of `len` values of type `T`, `stride` bytes apart.
///
/// This is to [`Strided`] what `&mut [T]` is to `&[T]`. Unlike a shared view, elements may never
/// overlap, so `stride >= size_of::<T>()`.
pub struct StridedMut<'a, T> {
    ptr: NonNull<T>,
    len: usize,
    stride: usize,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T> StridedMut<'a, T> {
    /// Creates a view from its raw parts.
    ///
    /// # Panics
    /// Panics if `stride < size_of::<T>()` (elements would overlap), or if `len * stride`
    /// overflows `isize`.
    ///
    /// # Safety
    /// For the lifetime `'a`, and for every `i < len`:
    /// - `ptr` offset by `i * stride` bytes must point to an initialised `T`, aligned for `T`,
    ///   that is not accessed through any other pointer.
    /// - Those bytes must all lie within a single allocation.
    ///
    /// `stride` must be a multiple of `align_of::<T>()`.
    pub unsafe fn from_raw_parts(ptr: NonNull<T>, len: usize, stride: usize) -> Self {
        assert!(
            stride >= size_of::<T>(),
            "mutable strided view elements would overlap"
        );
        check_geometry(ptr, len, stride);
        Self {
            ptr,
            len,
            stride,
            _marker: PhantomData,
        }
    }

    /// Creates a contiguous view of a slice.
    pub fn from_slice(slice: &'a mut [T]) -> Self {
        Self {
            len: slice.len(),
            ptr: NonNull::from(slice).cast(),
            stride: size_of::<T>(),
            _marker: PhantomData,
        }
    }

    /// The number of elements in the view.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the view has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The distance in bytes between consecutive elements.
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Borrows this view as a shared one.
    #[inline]
    pub fn as_shared(&self) -> Strided<'_, T> {
        Strided {
            ptr: self.ptr,
            len: self.len,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Reborrows this view for a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> StridedMut<'_, T> {
        StridedMut {
            ptr: self.ptr,
            len: self.len,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Returns the elements as a shared slice, if they are laid out contiguously.
    pub fn as_contiguous(&self) -> Option<&[T]> {
        self.as_shared().as_contiguous()
    }

    /// Returns the elements as a mutable slice, if they are laid out contiguously.
    ///
    /// On failure the view is handed back unchanged.
    pub fn into_contiguous(self) -> Result<&'a mut [T], Self> {
        if self.len <= 1 || self.stride == size_of::<T>() {
            // Safety: the elements are `size_of::<T>()` apart (or there is at most one), and the
            // constructor's contract gives us exclusive access to each for `'a`.
            Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) })
        } else {
            Err(self)
        }
    }

    /// Returns a reference to the element at `index`, or `None` if it is out of bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index < self.len {
            // Safety: `index < len`.
            Some(unsafe { self.as_shared().get_unchecked(index) })
        } else {
            None
        }
    }

    /// Returns a mutable reference to the element at `index`, or `None` if it is out of bounds.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index < self.len {
            // Safety: `index < len`.
            Some(unsafe { self.get_unchecked_mut(index) })
        } else {
            None
        }
    }

    /// Consumes the view and returns a mutable reference to the element at `index`, which
    /// lives as long as the view's lifetime rather than a borrow of it.
    #[inline]
    pub fn into_get_mut(self, index: usize) -> Option<&'a mut T> {
        if index < self.len {
            // Safety: `index < len`, and the view is consumed so nothing else can reach the
            // element for `'a`.
            Some(unsafe { &mut *self.ptr.as_ptr().byte_add(index * self.stride) })
        } else {
            None
        }
    }

    /// Reinterprets the elements as values of type `C`.
    ///
    /// # Safety
    /// Every element must be a valid `C`, which in practice means `C` is `T` or has the same
    /// size, alignment and validity as `T`.
    #[inline]
    pub unsafe fn cast<C>(self) -> StridedMut<'a, C> {
        debug_assert_eq!(size_of::<T>(), size_of::<C>());
        debug_assert_eq!(align_of::<T>(), align_of::<C>());
        StridedMut {
            ptr: self.ptr.cast(),
            len: self.len,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Returns a mutable reference to the element at `index` without bounds checking.
    ///
    /// # Safety
    /// `index` must be less than `self.len()`.
    #[inline]
    pub unsafe fn get_unchecked_mut(&mut self, index: usize) -> &mut T {
        debug_assert!(index < self.len);
        // Safety: the caller guarantees `index < len`, and the constructor's contract gives us
        // exclusive access to that element.
        unsafe { &mut *self.ptr.as_ptr().byte_add(index * self.stride) }
    }

    /// Returns an iterator over shared references to the elements.
    #[inline]
    pub fn iter(&self) -> IndexedIter<Strided<'_, T>> {
        IndexedIter::new(self.as_shared())
    }

    /// Returns an iterator over mutable references to the elements.
    #[inline]
    pub fn iter_mut(&mut self) -> IndexedIter<StridedMut<'_, T>> {
        IndexedIter::new(self.reborrow())
    }

    /// Splits the view into `[0, index)` and `[index, len)`.
    ///
    /// # Panics
    /// Panics if `index > len`.
    pub fn split_at(self, index: usize) -> (Self, Self) {
        assert!(index <= self.len, "split index out of bounds");
        // See `Strided::split_at` for why this wraps.
        let right = self.ptr.as_ptr().wrapping_byte_add(index * self.stride);
        (
            Self {
                ptr: self.ptr,
                len: index,
                stride: self.stride,
                _marker: PhantomData,
            },
            Self {
                // Safety: the offset is tiny compared to the address space, so it cannot wrap to null.
                ptr: unsafe { NonNull::new_unchecked(right) },
                len: self.len - index,
                stride: self.stride,
                _marker: PhantomData,
            },
        )
    }
}

impl<T: fmt::Debug> fmt::Debug for StridedMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<'a, T> From<&'a mut [T]> for StridedMut<'a, T> {
    fn from(slice: &'a mut [T]) -> Self {
        Self::from_slice(slice)
    }
}

impl<T> Index<usize> for StridedMut<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &T {
        self.get(index).expect("index out of bounds")
    }
}

impl<T> IndexMut<usize> for StridedMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut T {
        self.get_mut(index).expect("index out of bounds")
    }
}

impl<'a, T> IntoIterator for StridedMut<'a, T> {
    type Item = &'a mut T;
    type IntoIter = IndexedIter<Self>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        IndexedIter::new(self)
    }
}

// Safety: a `StridedMut` grants exclusive access to `T`s, like `&mut [T]`.
unsafe impl<T: Send> Send for StridedMut<'_, T> {}
unsafe impl<T: Sync> Sync for StridedMut<'_, T> {}

// Safety: `get_unchecked` is sound for `i < len`; since `stride >= size_of::<T>()` distinct
// indices never alias, and `split_at` returns disjoint ranges.
unsafe impl<'a, T> TrustedRandomAccess for StridedMut<'a, T> {
    type Item = &'a mut T;

    #[inline]
    fn len(&self) -> usize {
        StridedMut::len(self)
    }

    #[inline]
    unsafe fn get_unchecked(&mut self, i: usize) -> Self::Item {
        debug_assert!(i < self.len);
        // Safety: the caller guarantees `i < len`. The returned reference is allowed to outlive
        // this borrow of `self` because the trait requires distinct items for distinct indices.
        unsafe { &mut *self.ptr.as_ptr().byte_add(i * self.stride) }
    }

    #[inline]
    fn split_at(self, index: usize) -> (Self, Self) {
        StridedMut::split_at(self, index)
    }
}

#[cfg(test)]
mod test {
    use std::mem::offset_of;

    use super::*;

    #[repr(C)]
    #[derive(Debug, Clone, PartialEq)]
    struct Record {
        a: u32,
        b: u64,
    }

    fn records(n: u32) -> Vec<Record> {
        (0..n)
            .map(|i| {
                Record {
                    a: i,
                    b: u64::from(i) * 10,
                }
            })
            .collect()
    }

    /// A shared view of field `b` of every record.
    fn field_b(records: &[Record]) -> Strided<'_, u64> {
        // Derived from the slice pointer, so its provenance covers every record.
        let base = records.as_ptr().wrapping_byte_add(offset_of!(Record, b));
        unsafe {
            Strided::from_raw_parts(
                NonNull::new(base.cast_mut().cast()).unwrap(),
                records.len(),
                size_of::<Record>(),
            )
        }
    }

    /// A mutable view of field `b` of every record.
    fn field_b_mut(records: &mut [Record]) -> StridedMut<'_, u64> {
        let len = records.len();
        let base = records
            .as_mut_ptr()
            .wrapping_byte_add(offset_of!(Record, b));
        unsafe {
            StridedMut::from_raw_parts(NonNull::new(base.cast()).unwrap(), len, size_of::<Record>())
        }
    }

    #[test]
    fn contiguous_matches_slice() {
        let values = [1, 2, 3, 4, 5];
        let view = Strided::from_slice(&values);

        assert_eq!(view.len(), 5);
        assert_eq!(view.stride(), size_of::<i32>());
        assert_eq!(view.as_contiguous(), Some(&values[..]));
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), values);
        assert_eq!(view[3], 4);
    }

    #[test]
    fn reads_one_field_of_interleaved_records() {
        let records = records(4);
        let view = field_b(&records);

        assert_eq!(view.len(), 4);
        assert_eq!(view.stride(), size_of::<Record>());
        assert!(view.as_contiguous().is_none());
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), [0, 10, 20, 30]);
        assert_eq!(view.get(4), None);
    }

    #[test]
    fn writes_one_field_without_touching_others() {
        let mut records = records(4);
        {
            let mut view = field_b_mut(&mut records);
            for (i, value) in view.iter_mut().enumerate() {
                *value = 1000 + i as u64;
            }
            view[0] += 1;
        }

        assert_eq!(
            records.iter().map(|r| r.b).collect::<Vec<_>>(),
            [1001, 1001, 1002, 1003]
        );
        assert_eq!(
            records.iter().map(|r| r.a).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
    }

    #[test]
    fn iterates_in_reverse() {
        let records = records(4);
        let collected: Vec<u64> = field_b(&records).iter().rev().copied().collect();
        assert_eq!(collected, [30, 20, 10, 0]);
    }

    #[test]
    fn split_at_yields_disjoint_halves() {
        let records = records(5);
        let (left, right) = field_b(&records).split_at(2);

        assert_eq!(left.iter().copied().collect::<Vec<_>>(), [0, 10]);
        assert_eq!(right.iter().copied().collect::<Vec<_>>(), [20, 30, 40]);
    }

    #[test]
    fn split_at_the_ends() {
        let records = records(3);

        let (left, right) = field_b(&records).split_at(3);
        assert_eq!(left.len(), 3);
        assert!(right.is_empty());

        let (left, right) = field_b(&records).split_at(0);
        assert!(left.is_empty());
        assert_eq!(right.len(), 3);
    }

    #[test]
    fn split_mut_halves_can_be_written_independently() {
        let mut records = records(4);
        let (mut left, mut right) = field_b_mut(&mut records).split_at(2);
        *left.get_mut(1).unwrap() = 7;
        *right.get_mut(0).unwrap() = 8;

        assert_eq!(
            records.iter().map(|r| r.b).collect::<Vec<_>>(),
            [0, 7, 8, 30]
        );
    }

    #[test]
    fn zips_strided_and_contiguous_views() {
        let records = records(3);
        let plain = [1u8, 2, 3];
        let zipped = IndexedIter::new((field_b(&records), Strided::from_slice(&plain)));

        assert_eq!(
            zipped.map(|(b, p)| (*b, *p)).collect::<Vec<_>>(),
            [(0, 1), (10, 2), (20, 3)]
        );
    }

    #[test]
    fn single_element_is_always_contiguous() {
        let records = records(1);
        let view = field_b(&records);
        assert_eq!(view.as_contiguous(), Some(&[0u64][..]));
    }

    #[test]
    fn mut_into_contiguous() {
        let mut values = [1, 2, 3];
        let view = StridedMut::from_slice(&mut values);
        view.into_contiguous().unwrap()[0] = 9;
        assert_eq!(values, [9, 2, 3]);

        let mut records = records(3);
        let view = field_b_mut(&mut records);
        let view = view.into_contiguous().unwrap_err();
        assert_eq!(view.len(), 3);
    }

    #[test]
    fn empty_view() {
        let view = Strided::<u32>::from_slice(&[]);
        assert!(view.is_empty());
        assert_eq!(view.iter().next(), None);
        assert_eq!(view.as_contiguous(), Some(&[][..]));
    }

    #[test]
    fn zero_sized_elements() {
        let items = [(), (), ()];
        let view = Strided::from_slice(&items);
        assert_eq!(view.stride(), 0);
        assert_eq!(view.iter().count(), 3);
        assert_eq!(view.split_at(1).1.len(), 2);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn index_out_of_bounds_panics() {
        let values = [1, 2];
        let _ = Strided::from_slice(&values)[2];
    }

    #[test]
    #[should_panic(expected = "split index out of bounds")]
    fn split_past_the_end_panics() {
        let values = [1, 2];
        let _ = Strided::from_slice(&values).split_at(3);
    }

    #[test]
    #[should_panic(expected = "would overlap")]
    fn mutable_view_rejects_overlapping_elements() {
        let mut words = [0u32; 4];
        // A stride of 2 bytes over `u32`s would make elements overlap.
        let _ =
            unsafe { StridedMut::from_raw_parts(NonNull::new(words.as_mut_ptr()).unwrap(), 2, 2) };
    }

    #[test]
    #[should_panic(expected = "beyond isize::MAX")]
    fn oversized_extent_is_rejected() {
        let mut word = 0u8;
        let _ = unsafe { Strided::from_raw_parts(NonNull::from(&mut word), usize::MAX, 2) };
    }

    #[test]
    fn auto_traits_match_slices() {
        fn send_sync<T: Send + Sync>() {}
        fn send<T: Send>() {}

        send_sync::<Strided<'_, u32>>();
        send_sync::<StridedMut<'_, u32>>();
        send::<StridedMut<'_, std::cell::Cell<u32>>>();
    }
}
