//! The default layout: archetypes that have not been written for a while are copied next to each
//! other, into one shared allocation.
//!
//! ```text
//! Loose    A0 A0 A0 ..  | A1 A1 ..  | A2 A2 A2 A2 ..       one allocation per archetype
//! Packed   A0 A0 A0 A1 A1 A2 A2 A2 A2                       one allocation, no spare room
//! ```
//!
//! Iterating several archetypes in a row then walks one block of memory. Appending to a packed
//! archetype which has no room left moves it out into a loose allocation of its own again.
//!
//! A [`Buffer`] is either a [`Loose`] array, the simplest layout, or a window into a shared
//! allocation. [`PackedStorage`] is the [`PackingStorage`] using it, and is what
//! `Component::Storage` is.

use std::{mem::size_of, ptr::NonNull, rc::Rc};

use super::{
    packed::{drop_raw, swap_remove_raw, ArrayLayout, ElementLayout, Loose, PackingStorage},
    raw_alloc::RawAlloc,
    Epoch,
};

/// The default [`PackingStorage`]: it packs archetypes into shared allocations.
pub type PackedStorage<T> = PackingStorage<Buffer<T>>;

/// The components of one archetype, in an allocation of its own or in one shared with others.
///
/// Only the [`Loose`] variant knows about epochs: it records when it was last written, so that
/// packing can leave archetypes which are still changing alone.
#[derive(Debug)]
pub enum Buffer<T> {
    /// An allocation owned exclusively by a single archetype.
    Loose {
        array: Loose<T>,
        last_written: Epoch,
    },
    /// A window into an allocation shared with other archetypes.
    Packed(Window<T>),
}

/// The elements of an archetype in an allocation shared with other archetypes: `len` initialised
/// elements at the start of a window of `cap` elements, `offset` elements into the allocation.
#[derive(Debug)]
pub struct Window<T> {
    raw: Rc<RawAlloc<T>>,
    offset: usize,
    cap: usize,
    len: usize,
}

impl<T> Window<T> {
    fn as_raw_slice(&self) -> (NonNull<T>, usize) {
        // Safety: a window always lies within the shared allocation,
        // i.e. `offset + cap <= raw.capacity()` (established in `Buffer::pack_into`),
        // so `add` stays in bounds.
        (unsafe { self.raw.ptr().add(self.offset) }, self.len)
    }

    /// The number of elements that fit in the window beyond the current ones.
    fn spare(&self) -> usize {
        self.cap - self.len
    }
}

impl<T> Drop for Window<T> {
    fn drop(&mut self) {
        // Safety: the first `len` elements of the window are initialised, and owned by it.
        // This only releases our reference to the shared allocation otherwise.
        unsafe { drop_raw(self.as_raw_slice().0, self.len) };
    }
}

impl<T: 'static> Buffer<T> {
    fn new() -> Self {
        Self::Loose {
            array: Loose::new(),
            last_written: 0,
        }
    }

    /// Whether the archetype is a candidate for (re)packing: it is already packed, or was not
    /// written since `epoch_threshold`.
    fn should_pack(&self, epoch_threshold: Epoch) -> bool {
        match self {
            Self::Loose { last_written, .. } => *last_written <= epoch_threshold,
            Self::Packed(_) => true,
        }
    }

    /// The estimated cache misses saved by packing this archetype.
    fn estimate_fragmentation(&self) -> f32 {
        match self {
            Self::Loose { .. } => 1f32,
            Self::Packed(window) => {
                f32::min(1f32, window.spare() as f32 * size_of::<T>() as f32 / 16f32)
            }
        }
    }

    /// Forgets the elements, without dropping them, so that the memory can be released.
    ///
    /// # Safety
    /// The elements must have been moved out, and must not be used through `self` again.
    unsafe fn forget_elements(&mut self) {
        match self {
            // Safety: lowering the length is fine, the caller moved the elements out.
            Self::Loose { array, .. } => unsafe { array.set_len(0) },
            Self::Packed(window) => window.len = 0,
        }
    }

    /// Moves the elements into `dst` at `offset`, and makes that window the new layout.
    ///
    /// # Safety
    /// `dst` must have room for `len()` elements starting at `offset`, and that range must not be
    /// used by anything else.
    unsafe fn pack_into(&mut self, dst: Rc<RawAlloc<T>>, offset: usize) {
        let (ptr, len) = self.as_raw_slice();
        debug_assert_ne!(size_of::<T>(), 0);
        debug_assert!(dst.capacity() >= offset.checked_add(len).unwrap());
        unsafe { std::ptr::copy_nonoverlapping(ptr.as_ptr(), dst.ptr().as_ptr().add(offset), len) };

        // The elements now live in `dst`: forget the old copies, so that replacing `self`
        // only releases the old memory.
        unsafe { self.forget_elements() };
        *self = Self::Packed(Window {
            raw: dst,
            offset,
            cap: len,
            len,
        });
    }
}

// Safety: the elements are in the loose array, or in the window, which is within the shared
// allocation (see `Window::as_raw_slice`), and the windows of different archetypes do not overlap.
// Elements are moved between the two (`pack_into`, and `ensure_capacity` unpacking) with the old length zeroed, so they
// are owned, and dropped, once. The `Rc` of a packed buffer is shared between the archetypes of
// one storage, which is the only thing that touches it. `PackingStorage` is `Send` and `Sync` on
// that basis.
unsafe impl<T: 'static> ElementLayout for Buffer<T> {
    type Item = T;

    fn empty() -> Self {
        Self::new()
    }

    fn len(&self) -> usize {
        match self {
            Self::Loose { array, .. } => array.len(),
            Self::Packed(window) => window.len,
        }
    }

    fn ensure_capacity(&mut self, epoch: Epoch, space: usize) {
        match self {
            Self::Loose {
                array,
                last_written,
            } => {
                if array.ensure_capacity(space) {
                    *last_written = epoch;
                }
            }
            Self::Packed(window) => {
                // Out of room: move out of the shared allocation into a loose array of its own.
                if window.spare() < space {
                    let (ptr, len) = window.as_raw_slice();
                    // Safety: the first `len` elements of the window are initialised.
                    let array = unsafe { Loose::from_copy(ptr.as_ptr(), len, space) };
                    // The elements now live in `array`: the window must not drop them.
                    window.len = 0;
                    // This releases our reference to the shared allocation.
                    *self = Self::Loose {
                        array,
                        last_written: epoch,
                    };
                }
            }
        }
    }

    fn swap_remove(&mut self, epoch: Epoch, index: usize) -> T {
        match self {
            Self::Loose {
                array,
                last_written,
            } => {
                let value = array.swap_remove(index);
                *last_written = epoch;
                value
            }
            // Packed windows are not tracked.
            Self::Packed(window) => {
                let (ptr, len) = window.as_raw_slice();
                // Safety: the first `len` elements of the window are initialised.
                let value = unsafe { swap_remove_raw(ptr, len, index) };
                window.len -= 1;
                value
            }
        }
    }

    unsafe fn reset_after_move_out(&mut self) {
        // Safety: the caller moved the elements out.
        unsafe { self.forget_elements() };
        // This releases the memory, or the reference to the shared allocation.
        *self = Self::new();
    }

    fn fragmentation(layouts: &[Self], entity_len: usize) -> f32 {
        if entity_len == 0 {
            return 0f32;
        }

        layouts.iter().fold(0f32, |total, layout| {
            total + layout.estimate_fragmentation()
        }) / entity_len as f32
    }

    fn pack(layouts: &mut [Self], epoch_threshold: Epoch) -> usize {
        if size_of::<T>() == 0 {
            return 0;
        }

        let len = layouts
            .iter()
            .filter(|layout| layout.should_pack(epoch_threshold))
            .map(|layout| layout.len())
            .sum();

        let packed = Rc::new(RawAlloc::new(len));

        let mut cursor = 0;
        for layout in layouts
            .iter_mut()
            .filter(|layout| layout.should_pack(epoch_threshold))
        {
            // Safety: `packed` has room for the lengths of all layouts that pass the filter, and
            // each is given its own range, starting where the previous one ended.
            unsafe { layout.pack_into(Rc::clone(&packed), cursor) };
            cursor += layout.len();
        }

        cursor
    }
}

// Safety: the array is the loose array, or the window; see the `ElementLayout` impl.
unsafe impl<T: 'static> ArrayLayout for Buffer<T> {
    fn as_raw_slice(&self) -> (NonNull<T>, usize) {
        match self {
            Self::Loose { array, .. } => array.as_raw_slice(),
            Self::Packed(window) => window.as_raw_slice(),
        }
    }

    unsafe fn extend_memcopy(&mut self, epoch: Epoch, ptr: *const T, count: usize) {
        self.ensure_capacity(epoch, count);
        match self {
            Self::Loose {
                array,
                last_written,
            } => {
                unsafe { array.extend_memcopy(ptr, count) };
                *last_written = epoch;
            }
            Self::Packed(window) => {
                // There is room, or `ensure_capacity` would have unpacked.
                debug_assert!(window.spare() >= count);
                let (dst, len) = window.as_raw_slice();
                unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_ptr().add(len), count) };
                window.len += count;
            }
        }
    }
}

#[cfg(test)]
mod test {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use super::*;
    use crate::internals::storage::{
        archetype::ArchetypeIndex, make_elements, ComponentSliceMut, ComponentStorage, DropCounter,
        PackableStorage, UnknownComponentStorage,
    };

    /// A buffer holding `count` droppable elements.
    fn filled(drops: &Arc<AtomicUsize>, count: usize) -> Buffer<DropCounter> {
        let mut buffer = Buffer::empty();
        let mut data = make_elements(drops, count);
        unsafe {
            buffer.extend_memcopy(0, data.as_ptr(), data.len());
            // The buffer owns the elements now: the vec only frees its own allocation.
            data.set_len(0);
        }
        buffer
    }

    fn capacity<T>(buffer: &Buffer<T>) -> usize {
        match buffer {
            Buffer::Loose { array, .. } => array.capacity(),
            Buffer::Packed(window) => window.cap,
        }
    }

    fn contents<T: Copy + 'static>(buffer: &Buffer<T>) -> Vec<T> {
        let (ptr, len) = buffer.as_raw_slice();
        unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) }.to_vec()
    }

    fn collect<T: Copy>(slice: ComponentSliceMut<'_, T>) -> Vec<T> {
        slice.into_iter().map(|x| *x).collect()
    }

    // ---- Tests checking double drops ----

    /// Double-drop test: `pack_into` memcopies the elements into the shared allocation and then
    /// overwrites `*self`, which must not run `Drop` on the elements that had just been moved.
    #[test]
    fn pack_does_not_drop_elements() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut buffer = filled(&drops, 3);
            unsafe { buffer.pack_into(Rc::new(RawAlloc::new(3)), 0) };
            assert_eq!(
                drops.load(Ordering::SeqCst),
                0,
                "pack dropped elements it only moved"
            );
            assert_eq!(buffer.len(), 3);
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            3,
            "each element must be dropped exactly once"
        );
    }

    /// Double-drop test: growing a `Packed` buffer moves the elements into a new `Loose`
    /// allocation and must not drop the old copies.
    #[test]
    fn grow_from_packed_does_not_drop_elements() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut buffer = filled(&drops, 3);
            unsafe { buffer.pack_into(Rc::new(RawAlloc::new(3)), 0) };
            buffer.ensure_capacity(0, 1);
            assert!(matches!(buffer, Buffer::Loose { .. }));
            assert_eq!(
                drops.load(Ordering::SeqCst),
                0,
                "grow dropped elements it only moved"
            );
            assert_eq!(buffer.len(), 3);
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            3,
            "each element must be dropped exactly once"
        );
    }

    /// Double-drop test: re-packing an already packed buffer moves it into a new shared allocation.
    #[test]
    fn repack_does_not_drop_elements() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut buffer = filled(&drops, 3);
            unsafe {
                buffer.pack_into(Rc::new(RawAlloc::new(3)), 0);
                buffer.pack_into(Rc::new(RawAlloc::new(4)), 1);
            }
            assert_eq!(
                drops.load(Ordering::SeqCst),
                0,
                "re-pack dropped elements it only moved"
            );
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            3,
            "each element must be dropped exactly once"
        );
    }

    /// Double-drop test through the public storage API:
    /// `pack` followed by a write that forces the packed archetype to become loose again.
    #[test]
    fn storage_pack_then_grow_drops_each_element_once() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut storage = PackedStorage::<DropCounter>::default();
            storage.insert_archetype(ArchetypeIndex(0), Some(0));
            let mut data = make_elements(&drops, 3);
            unsafe {
                storage.extend_memcopy(ArchetypeIndex(0), data.as_ptr(), data.len());
                data.set_len(0);
            }

            storage.pack(0);
            assert_eq!(drops.load(Ordering::SeqCst), 0);

            let mut more = make_elements(&drops, 2);
            unsafe {
                storage.extend_memcopy(ArchetypeIndex(0), more.as_ptr(), more.len());
                more.set_len(0);
            }
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            assert_eq!(
                storage.get(ArchetypeIndex(0)).unwrap().into_iter().count(),
                5
            );
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            5,
            "each element must be dropped exactly once"
        );
    }

    // ---- Tests checking overflows and leaks ----

    /// Overflow test: growing a `Packed` buffer allocates `len` elements instead of
    /// `new_capacity`, so the resulting `Loose` buffer has no room for the elements the caller
    /// asked for. The following `extend_memcopy` then writes past the end of the buffer
    /// (heap overflow).
    ///
    /// This test checks the capacity invariant only, so it does not itself trigger the overflow.
    #[test]
    fn packed_grow_provides_requested_capacity() {
        let mut buffer = Buffer::<u64>::empty();
        let data = [1u64, 2, 3];
        unsafe {
            buffer.extend_memcopy(0, data.as_ptr(), data.len());
            buffer.pack_into(Rc::new(RawAlloc::new(3)), 0);
        }
        assert!(matches!(&buffer, Buffer::Packed(Window { cap: 3, .. })));
        assert_eq!(buffer.len(), 3);

        // Ask for room for one more element (this is what `extend_memcopy` does first).
        buffer.ensure_capacity(0, 1);

        let len = buffer.len();
        let cap = capacity(&buffer);
        assert!(
            cap - len >= 1,
            "no room for the requested element after growing: len = {len}, cap = {cap}"
        );
        assert_eq!(contents(&buffer), [1u64, 2, 3]);
    }

    /// Overflow test: same cause, asking for a larger amount.
    #[test]
    fn packed_grow_allocates_new_capacity() {
        let mut buffer = Buffer::<u64>::empty();
        let data = [1u64, 2, 3];
        unsafe {
            buffer.extend_memcopy(0, data.as_ptr(), data.len());
            buffer.pack_into(Rc::new(RawAlloc::new(3)), 0);
        }

        buffer.ensure_capacity(0, 7);

        assert!(
            capacity(&buffer) >= 10,
            "room for 7 more after 3 produced capacity {}",
            capacity(&buffer)
        );
        assert_eq!(contents(&buffer), [1u64, 2, 3]);
    }

    /// A packed buffer that lost an element has room for one, so it takes it without leaving the
    /// shared allocation.
    #[test]
    fn packed_buffer_appends_into_its_spare_room() {
        let mut buffer = Buffer::<u64>::empty();
        let data = [1u64, 2, 3];
        unsafe {
            buffer.extend_memcopy(0, data.as_ptr(), data.len());
            buffer.pack_into(Rc::new(RawAlloc::new(3)), 0);
        }
        buffer.swap_remove(0, 0);
        assert_eq!(contents(&buffer), [3u64, 2]);

        unsafe { buffer.extend_memcopy(0, [9u64].as_ptr(), 1) };

        assert!(
            matches!(&buffer, Buffer::Packed(_)),
            "unpacked without need"
        );
        assert_eq!(contents(&buffer), [3u64, 2, 9]);
    }

    /// Leak test: the slow path of `transfer_archetype` `mem::forget`s the old source layout.
    /// That is right for the elements (they were memcopied) but it also leaks the buffer,
    /// and for a packed one it leaks an `Rc` reference so the shared allocation is never freed.
    #[test]
    fn transfer_archetype_slow_path_does_not_leak_packed_allocation() {
        fn insert_usizes(
            storage: &mut PackedStorage<usize>,
            archetype: ArchetypeIndex,
            values: &[usize],
        ) {
            unsafe { storage.extend_memcopy(archetype, values.as_ptr(), values.len()) };
        }

        let mut src = PackedStorage::<usize>::default();
        src.insert_archetype(ArchetypeIndex(0), Some(0));
        insert_usizes(&mut src, ArchetypeIndex(0), &[1, 2, 3]);
        src.pack(0);

        // Hold our own reference to the shared allocation so we can observe its refcount.
        let shared = match &src.layouts[0] {
            Buffer::Packed(window) => Rc::clone(&window.raw),
            Buffer::Loose { .. } => panic!("expected the archetype to be packed"),
        };
        assert_eq!(Rc::strong_count(&shared), 2); // the buffer + us

        // Destination is non-empty, which forces the memcopy (slow) path.
        let mut dst = PackedStorage::<usize>::default();
        dst.insert_archetype(ArchetypeIndex(0), Some(0));
        insert_usizes(&mut dst, ArchetypeIndex(0), &[10]);

        src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

        // The data arrived correctly...
        unsafe {
            let slice = dst.get_mut(ArchetypeIndex(0)).unwrap();
            assert_eq!(collect(slice), [10usize, 1, 2, 3]);
        }
        assert_eq!(src.get(ArchetypeIndex(0)).unwrap().into_iter().count(), 0);

        // ...and the source no longer references the shared buffer, so only we do.
        assert_eq!(
            Rc::strong_count(&shared),
            1,
            "the old source layout was forgotten, leaking its Rc reference"
        );
    }

    // ---- Tests of the packing policy ----

    /// Packing puts all the archetypes that were not written recently in one allocation,
    /// and leaves the others alone.
    #[test]
    fn pack_shares_one_allocation_between_stable_archetypes() {
        let mut storage = PackedStorage::<usize>::default();
        for i in 0..3 {
            storage.insert_archetype(ArchetypeIndex(i), None);
            let values = [i as usize; 4];
            unsafe { storage.extend_memcopy(ArchetypeIndex(i), values.as_ptr(), 4) };
        }

        assert_eq!(storage.pack(0), 12);

        let windows: Vec<_> = storage
            .layouts
            .iter()
            .map(|layout| {
                match layout {
                    Buffer::Packed(window) => (Rc::as_ptr(&window.raw), window.offset, window.cap),
                    Buffer::Loose { .. } => panic!("expected every archetype to be packed"),
                }
            })
            .collect();
        assert!(windows.iter().all(|(raw, ..)| *raw == windows[0].0));
        assert_eq!(
            windows
                .iter()
                .map(|(_, offset, cap)| (*offset, *cap))
                .collect::<Vec<_>>(),
            [(0, 4), (4, 4), (8, 4)]
        );
    }

    /// An archetype written after the threshold is not stable yet, and stays loose.
    #[test]
    fn pack_skips_recently_written_archetypes() {
        let mut storage = PackedStorage::<usize>::default();
        storage.insert_archetype(ArchetypeIndex(0), None);
        storage.insert_archetype(ArchetypeIndex(1), None);
        let values = [1usize, 2];
        unsafe { storage.extend_memcopy(ArchetypeIndex(0), values.as_ptr(), 2) };
        unsafe { storage.extend_memcopy(ArchetypeIndex(1), values.as_ptr(), 2) };

        for _ in 0..5 {
            storage.increment_epoch();
        }
        // Written in epoch 5: only archetype 0 is older than 3 epochs.
        unsafe { storage.extend_memcopy(ArchetypeIndex(1), values.as_ptr(), 2) };

        assert_eq!(storage.pack(3), 2);
        assert!(matches!(storage.layouts[0], Buffer::Packed(_)));
        assert!(matches!(storage.layouts[1], Buffer::Loose { .. }));
    }

    /// Fragmentation is the share of the estimated misses that packing would save: loose
    /// archetypes count in full, packed ones by their spare room.
    #[test]
    fn fragmentation_counts_loose_archetypes_in_full() {
        let mut storage = PackedStorage::<u64>::default();
        storage.insert_archetype(ArchetypeIndex(0), None);
        unsafe { storage.extend_memcopy(ArchetypeIndex(0), [1u64, 2, 3, 4].as_ptr(), 4) };
        assert_eq!(storage.fragmentation(), 1.0 / 4.0);

        storage.pack(0);
        assert_eq!(storage.fragmentation(), 0.0);
    }

    crate::internals::storage::storage_tests!(shared, PackedStorage);
}
