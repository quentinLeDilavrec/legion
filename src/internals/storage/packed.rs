//! Component storage which keeps an array of components per archetype, and may rearrange them.
//!
//! A [`PackingStorage`] does all of the bookkeeping a legion storage needs: the archetype index,
//! the slice table that queries read, versions, and the epoch clock. What an archetype's array
//! looks like in memory, and how the arrays get rearranged over time, is left to an
//! [`ArrayLayout`] (an [`ElementLayout`] whose elements are one array):
//!
//! ```text
//!                  PackingStorage<L, T>
//!                          |
//!                 Vec<L>   one layout per archetype
//!                          |
//!        Loose<T>   |   Buffer<T>  (component_packed.rs)
//!        one owned  |   Loose, or a window into an allocation shared with other archetypes
//!        allocation |
//! ```
//!
//! - [`Loose`] is the simplest layout, and the one the others build on: an allocation owned by
//!   one archetype, with `len` initialised elements. It is the layout of [`PlainStorage`], which
//!   never moves anything.
//! - [`Buffer`](super::component_packed::Buffer) is a `Loose` array that can be packed into a
//!   shared allocation, and unpacked again when it needs room.
//!   [`PackedStorage`](super::component_packed::PackedStorage) is the storage using it, and is
//!   what `Component::Storage` is.
//!
//! The two traits split the work. [`ElementLayout`] is all that packing needs to know about an
//! archetype's elements: how many there are, how to make room, how to remove one, and how to
//! rearrange several archetypes. [`ArrayLayout`] adds what this storage needs to read and write
//! them: one array of `Item`s, because that is what its slice table, and the queries reading it,
//! expect. The layout is free to decide where that array lives, and when it moves. A layout which
//! cannot be read that way (components of several types stored together, say) needs a storage of
//! its own, like [`InterleavedStorage`](super::interleaved); the packing policy can still be
//! written against [`ElementLayout`].
//!
//! Every layout makes a different concrete storage type. [`Components::get_downcast`] looks a
//! storage up by `Component::Storage`, which is `PackedStorage` for every type. A world gets a
//! storage with another layout when the source of an insert asks for it, with
//! [`EntityLayout::register_component_in`](super::archetype::EntityLayout::register_component_in).
//! It is then reached through the storage traits, and queries, entries and writers panic on its
//! component type rather than find nothing.
//!
//! [`Components::get_downcast`]: super::Components::get_downcast

use std::{cell::UnsafeCell, iter::Zip, mem::ManuallyDrop, ptr::NonNull, slice::Iter};

use super::{
    archetype::ArchetypeIndex, component::Component, next_component_version, raw_alloc::RawAlloc,
    view_from_raw_parts, view_from_raw_parts_mut, ComponentIndex, ComponentMeta, ComponentSlice,
    ComponentSliceMut, ComponentStorage, Epoch, PackableStorage, UnknownComponentStorage,
};

/// The elements of one archetype, and the policy for rearranging those of several archetypes.
///
/// This is what packing needs to know about an archetype's elements, and nothing about how they
/// are read or written: how many there are, how to make room for more, how to remove one, and how
/// to rearrange several archetypes. A layout is free to keep its elements however it likes, for
/// instance in one array, or in several. [`ArrayLayout`] is the one whose elements are a single
/// array.
///
/// A layout owns the elements it holds: they are dropped when it is dropped, and not before.
///
/// # Safety
/// Implementations must uphold:
/// - Elements are moved, never duplicated or lost: after any method the layout owns exactly the
///   elements it had, plus those added, minus those removed. In particular, nothing a layout
///   moves to another place may be dropped from the old one.
/// - [`len`](Self::len) is the number of elements the layout owns.
/// - The layout may be sent to another thread together with the storage that owns it, and shared
///   with it. If it contains shared state (such as an `Rc`), that state must only be reachable
///   through the storages of one [`Components`](super::Components).
pub unsafe trait ElementLayout: Sized {
    /// The type of the elements.
    type Item;

    /// An empty layout.
    fn empty() -> Self;

    /// The number of elements.
    fn len(&self) -> usize;

    /// Returns `true` if there is no element.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Makes sure there is room for `space` more elements, so that adding them does not have to
    /// make room again. `epoch` is the current epoch.
    fn ensure_capacity(&mut self, epoch: Epoch, space: usize);

    /// Removes the element at `index` and returns it, moving the last element into its place.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    fn swap_remove(&mut self, epoch: Epoch, index: usize) -> Self::Item;

    /// Releases the memory without dropping any element, leaving an empty layout.
    ///
    /// # Safety
    /// The caller must have moved the elements out (e.g. by memcopy), so that they are not dropped
    /// twice.
    unsafe fn reset_after_move_out(&mut self);

    /// A heuristic estimating the cache misses saved, per entity, by [`pack`](Self::pack).
    /// `entity_len` is the number of elements in `layouts`. See [`PackableStorage::fragmentation`].
    ///
    /// A layout which never moves has nothing to save: that is the default.
    fn fragmentation(layouts: &[Self], entity_len: usize) -> f32 {
        let _ = (layouts, entity_len);
        0.0
    }

    /// Rearranges the layouts of the archetypes which were not written since `epoch_threshold`,
    /// and returns the number of elements that were moved. See [`PackableStorage::pack`].
    ///
    /// The storage refreshes its slice table afterwards, so the layout does not have to.
    /// The default moves nothing.
    fn pack(layouts: &mut [Self], epoch_threshold: Epoch) -> usize {
        let _ = (layouts, epoch_threshold);
        0
    }
}

/// An [`ElementLayout`] whose elements are one array, which is what [`PackingStorage`] reads.
///
/// # Safety
/// Implementations must uphold:
/// - [`as_raw_slice`](Self::as_raw_slice) returns a non-null, aligned pointer which is valid for
///   reads and writes of the returned number of initialised elements, which is
///   [`len`](ElementLayout::len). The pointer stays valid until the next call taking `&mut self`,
///   and no other layout owns any of these elements. It may dangle if `len()` is zero or the
///   element is zero-sized.
/// - [`extend_memcopy`](Self::extend_memcopy) appends the elements at the end of that array.
pub unsafe trait ArrayLayout: ElementLayout {
    /// A pointer to the first element, and the number of elements.
    fn as_raw_slice(&self) -> (NonNull<Self::Item>, usize);

    /// Appends `count` elements, copied from `ptr`. `epoch` is the current epoch.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `count` elements, which must be valid instances of
    /// `Item`. They are moved into the layout, so the caller must not drop the source afterwards.
    unsafe fn extend_memcopy(&mut self, epoch: Epoch, ptr: *const Self::Item, count: usize);
}

/// The capacity to grow to when there is room for `len` elements and `space` more are needed.
fn grown_capacity(len: usize, space: usize) -> usize {
    len.checked_mul(2)
        .and_then(|doubled| doubled.checked_add(space))
        .expect("component storage capacity overflow")
}

/// Removes the element at `index` of the `len` elements at `ptr` and returns it, moving the last
/// element into its place. The caller must then consider the array one element shorter.
///
/// # Safety
/// `ptr` must be valid for reads and writes of `len` initialised elements.
///
/// # Panics
/// Panics if `index` is out of bounds.
pub(super) unsafe fn swap_remove_raw<T>(ptr: NonNull<T>, len: usize, index: usize) -> T {
    assert!(len > index);
    unsafe {
        let item_ptr = ptr.as_ptr().add(index);
        let last_ptr = ptr.as_ptr().add(len - 1);
        if index < len - 1 {
            std::ptr::swap(item_ptr, last_ptr);
        }
        std::ptr::read(last_ptr)
    }
}

/// Drops the `len` elements at `ptr`.
///
/// # Safety
/// `ptr` must be valid for reads and writes of `len` initialised elements, which must not be used
/// afterwards.
pub(super) unsafe fn drop_raw<T>(ptr: NonNull<T>, len: usize) {
    if std::mem::needs_drop::<T>() {
        for i in 0..len {
            unsafe { std::ptr::drop_in_place(ptr.as_ptr().add(i)) };
        }
    }
}

/// The simplest array layout: an allocation owned by one archetype, holding `len` initialised
/// elements at its start.
///
/// It knows nothing about epochs or packing. Other layouts are built on it.
#[derive(Debug)]
pub struct Loose<T> {
    raw: RawAlloc<T>,
    len: usize,
}

impl<T> Loose<T> {
    /// Constructs an empty array, which does not allocate.
    pub fn new() -> Self {
        Self {
            raw: RawAlloc::new(0),
            len: 0,
        }
    }

    /// Constructs an array of the first `len` elements of `raw`.
    ///
    /// # Safety
    /// The first `len` elements of `raw` must be initialised, and are owned by the array.
    pub unsafe fn from_raw_parts(raw: RawAlloc<T>, len: usize) -> Self {
        debug_assert!(len <= raw.capacity());
        Self { raw, len }
    }

    /// Constructs an array holding a copy of the `len` elements at `ptr`, with room for `space`
    /// more, sized like [`ensure_capacity`](Self::ensure_capacity) would have grown it.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len` elements, which must be valid instances of `T`.
    /// They are moved into the array, so the caller must not use or drop the source afterwards.
    pub unsafe fn from_copy(ptr: *const T, len: usize, space: usize) -> Self {
        let raw = RawAlloc::new(grown_capacity(len, space));
        unsafe { std::ptr::copy_nonoverlapping(ptr, raw.ptr().as_ptr(), len) };
        Self { raw, len }
    }

    /// Takes the allocation and the number of initialised elements at its start apart.
    /// The elements are now the caller's.
    pub fn into_parts(self) -> (RawAlloc<T>, usize) {
        let this = ManuallyDrop::new(self);
        // Safety: `this` is never used or dropped again, so `raw` is moved out exactly once,
        // and its elements are not dropped here.
        (unsafe { std::ptr::read(&raw const this.raw) }, this.len)
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if there is no element.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of elements the allocation has room for.
    pub fn capacity(&self) -> usize {
        self.raw.capacity()
    }

    /// A pointer to the first element, and the number of elements.
    pub fn as_raw_slice(&self) -> (NonNull<T>, usize) {
        (self.raw.ptr(), self.len)
    }

    /// Sets the number of elements.
    ///
    /// # Safety
    /// The first `len` elements must be initialised, and `len` must not exceed the capacity.
    /// Lowering the length forgets the elements past it: the caller must have moved them out.
    pub unsafe fn set_len(&mut self, len: usize) {
        debug_assert!(len <= self.capacity());
        self.len = len;
    }

    /// Makes sure there is room for `space` more elements. Returns `true` if it had to grow.
    pub fn ensure_capacity(&mut self, space: usize) -> bool {
        if self.capacity() - self.len >= space {
            return false;
        }
        debug_assert_ne!(std::mem::size_of::<T>(), 0);
        self.raw.grow(grown_capacity(self.len, space));
        true
    }

    /// Appends `count` elements, copied from `ptr`.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `count` elements, which must be valid instances of `T`.
    /// They are moved into the array, so the caller must not drop the source afterwards.
    pub unsafe fn extend_memcopy(&mut self, ptr: *const T, count: usize) {
        self.ensure_capacity(count);
        unsafe { std::ptr::copy_nonoverlapping(ptr, self.raw.ptr().as_ptr().add(self.len), count) };
        self.len += count;
    }

    /// Removes the element at `index` and returns it, moving the last element into its place.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    pub fn swap_remove(&mut self, index: usize) -> T {
        // Safety: the first `len` elements are initialised.
        let value = unsafe { swap_remove_raw(self.raw.ptr(), self.len, index) };
        self.len -= 1;
        value
    }
}

impl<T> Default for Loose<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for Loose<T> {
    fn drop(&mut self) {
        // Safety: the first `len` elements are initialised, and owned by `self`.
        unsafe { drop_raw(self.raw.ptr(), self.len) };
    }
}

// Safety: `RawAlloc` owns its memory exclusively, and `Loose` owns the elements, drops them, and
// never moves them anywhere on its own.
unsafe impl<T> ElementLayout for Loose<T> {
    type Item = T;

    fn empty() -> Self {
        Self::new()
    }

    fn len(&self) -> usize {
        self.len
    }

    fn ensure_capacity(&mut self, _epoch: Epoch, space: usize) {
        Loose::ensure_capacity(self, space);
    }

    fn swap_remove(&mut self, _epoch: Epoch, index: usize) -> T {
        Loose::swap_remove(self, index)
    }

    unsafe fn reset_after_move_out(&mut self) {
        // Safety: the caller moved the elements out.
        unsafe { self.set_len(0) };
        *self = Self::new();
    }
}

// Safety: `as_raw_slice` is the allocation and the length, and `extend_memcopy` appends to it.
unsafe impl<T> ArrayLayout for Loose<T> {
    fn as_raw_slice(&self) -> (NonNull<T>, usize) {
        Loose::as_raw_slice(self)
    }

    unsafe fn extend_memcopy(&mut self, _epoch: Epoch, ptr: *const T, count: usize) {
        unsafe { Loose::extend_memcopy(self, ptr, count) };
    }
}

/// A [`PackingStorage`] which never packs: every archetype owns its allocation.
pub type PlainStorage<T> = PackingStorage<Loose<T>>;

/// Stores a slice of components of type `T` for each archetype.
/// Archetype slices are sorted according to the group that component `T` belongs to.
/// What each slice looks like in memory, and whether slices are moved together to optimise for
/// group-based access, is up to the [`ArrayLayout`] `L`.
#[derive(Debug)]
pub struct PackingStorage<L: ArrayLayout, T: Component = <L as ElementLayout>::Item> {
    // Sparse indirection table
    index: Vec<usize>,
    // Ordered archetype slices: (ptr, len)
    slices: Vec<(NonNull<T>, usize)>,
    // The total number of components stored
    entity_len: usize,
    // The current epoch
    epoch: Epoch,
    // Ordered archetype versions
    versions: Vec<UnsafeCell<u64>>,
    // Ordered archetype layouts
    pub(super) layouts: Vec<L>,
}

// these are needed because of the UnsafeCell in versions
// but we write protect that ourselves
unsafe impl<L: ArrayLayout<Item = T>, T: Component> Send for PackingStorage<L, T> {}
unsafe impl<L: ArrayLayout<Item = T>, T: Component> Sync for PackingStorage<L, T> {}

impl<L: ArrayLayout<Item = T>, T: Component> PackingStorage<L, T> {
    fn swap_remove_internal(
        &mut self,
        ArchetypeIndex(archetype): ArchetypeIndex,
        ComponentIndex(index): ComponentIndex,
    ) -> T {
        let slice_index = self.index[archetype as usize];
        let layout = &mut self.layouts[slice_index];
        let component = layout.swap_remove(self.epoch, index);
        self.update_slice(slice_index);
        self.entity_len -= 1;
        component
    }

    #[inline]
    fn update_slice(&mut self, slice_index: usize) {
        self.slices[slice_index] = self.layouts[slice_index].as_raw_slice();
    }

    fn index(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> usize {
        self.index[archetype as usize]
    }
}

impl<L: 'static + ArrayLayout<Item = T>, T: Component> UnknownComponentStorage
    for PackingStorage<L, T>
{
    fn move_component(
        &mut self,
        source: ArchetypeIndex,
        index: ComponentIndex,
        dst: ArchetypeIndex,
    ) {
        // find archetype locations
        let src_slice_index = self.index(source);
        let dst_slice_index = self.index(dst);

        // remove component from source slice
        let src_layout = &mut self.layouts[src_slice_index];
        let value = src_layout.swap_remove(self.epoch, index.0);

        // insert component into destination slice
        let dst_layout = &mut self.layouts[dst_slice_index];
        unsafe {
            dst_layout.extend_memcopy(self.epoch, std::ptr::from_ref(&value), 1);
            *self.versions[dst_slice_index].get() = next_component_version();
        }

        // update slice pointers
        self.update_slice(src_slice_index);
        self.update_slice(dst_slice_index);

        // forget component to prevent it being dropped (we copied it into the destination)
        std::mem::forget(value);
    }

    fn insert_archetype(&mut self, archetype: ArchetypeIndex, index: Option<usize>) {
        let index = index.unwrap_or(self.slices.len());
        let arch_index = archetype.0 as usize;

        // create new layout for archetype
        let layout = L::empty();

        // insert archetype into collections
        self.slices.insert(index, layout.as_raw_slice());
        self.versions.insert(index, UnsafeCell::new(0));
        self.layouts.insert(index, layout);

        // update index
        for i in self.index.iter_mut().filter(|i| **i != !0 && **i >= index) {
            *i += 1;
        }
        if arch_index >= self.index.len() {
            self.index.resize(arch_index + 1, !0);
        }
        self.index[arch_index] = index;
    }

    fn transfer_archetype(
        &mut self,
        src_archetype: ArchetypeIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        let dst = dst.downcast_mut::<Self>().unwrap();
        let src_index = self.index(src_archetype);
        let dst_index = dst.index(dst_archetype);

        // update total counts
        let count = self.layouts[src_index].len();
        self.entity_len -= count;
        dst.entity_len += count;

        if dst.layouts[dst_index].is_empty() {
            // fast path:
            // swap the layouts
            std::mem::swap(&mut self.layouts[src_index], &mut dst.layouts[dst_index]);

            // bump destination version
            unsafe { *dst.versions[dst_index].get() = next_component_version() };
        } else {
            // memcopy components into the destination
            let (ptr, len) = self.get_raw(src_archetype).unwrap();
            unsafe { dst.extend_memcopy_raw(dst_archetype, ptr, len) };

            // Safety: The components were memcopied into the destination, so reset the source
            // without running their destructors. This also releases its memory,
            // or its reference to a shared packed buffer.
            unsafe { self.layouts[src_index].reset_after_move_out() };
        }

        // update slice pointers
        self.update_slice(src_index);
        dst.update_slice(dst_index);
    }

    /// Moves a component to a new storage.
    fn transfer_component(
        &mut self,
        src_archetype: ArchetypeIndex,
        src_component: ComponentIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        let component = self.swap_remove_internal(src_archetype, src_component);
        unsafe {
            dst.extend_memcopy_raw(
                dst_archetype,
                std::ptr::from_ref(&component).cast::<u8>(),
                1,
            )
        };
        std::mem::forget(component);
    }

    fn swap_remove(&mut self, archetype: ArchetypeIndex, index: ComponentIndex) {
        self.swap_remove_internal(archetype, index);
    }

    fn as_packable(&mut self) -> Option<&mut dyn PackableStorage> {
        Some(self)
    }

    fn element_vtable(&self) -> ComponentMeta {
        ComponentMeta::of::<T>()
    }

    fn get_raw(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<(*const u8, usize)> {
        let slice_index = *self.index.get(archetype as usize)?;
        let (ptr, len) = self.slices.get(slice_index)?;
        Some((ptr.as_ptr() as *const u8, *len))
    }

    unsafe fn get_mut_raw(
        &self,
        ArchetypeIndex(archetype): ArchetypeIndex,
    ) -> Option<(*mut u8, usize)> {
        let slice_index = *self.index.get(archetype as usize)?;
        let (ptr, len) = self.slices.get(slice_index)?;
        unsafe { *self.versions.get_unchecked(slice_index).get() = next_component_version() };
        Some((ptr.as_ptr().cast::<u8>(), *len))
    }

    unsafe fn extend_memcopy_raw(
        &mut self,
        ArchetypeIndex(archetype): ArchetypeIndex,
        ptr: *const u8,
        count: usize,
    ) {
        let slice_index = self.index[archetype as usize];
        let layout = &mut self.layouts[slice_index];
        unsafe { layout.extend_memcopy(self.epoch, ptr.cast::<T>(), count) };
        self.slices[slice_index] = layout.as_raw_slice();
        self.entity_len += count;
        unsafe { *self.versions[slice_index].get() = next_component_version() };
    }

    fn ensure_capacity(&mut self, ArchetypeIndex(archetype): ArchetypeIndex, capacity: usize) {
        let slice_index = self.index[archetype as usize];
        let layout = &mut self.layouts[slice_index];
        layout.ensure_capacity(self.epoch, capacity);
        // A layout may move its array to make room.
        self.slices[slice_index] = layout.as_raw_slice();
    }
}

impl<L: ArrayLayout<Item = T>, T: Component> PackableStorage for PackingStorage<L, T> {
    fn increment_epoch(&mut self) {
        self.epoch += 1;
    }

    fn pack(&mut self, age_threshold: Epoch) -> usize {
        let epoch_threshold = self.epoch.saturating_sub(age_threshold);
        let moved = L::pack(&mut self.layouts, epoch_threshold);

        for slice_index in 0..self.slices.len() {
            self.update_slice(slice_index);
        }
        moved
    }

    fn fragmentation(&self) -> f32 {
        L::fragmentation(&self.layouts, self.entity_len)
    }
}

impl<L: ArrayLayout<Item = T>, T: Component> Default for PackingStorage<L, T> {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            slices: Vec::new(),
            versions: Vec::new(),
            layouts: Vec::new(),
            entity_len: 0,
            epoch: 0,
        }
    }
}

impl<L: 'static + ArrayLayout<Item = T>, T: Component> ComponentStorage<T>
    for PackingStorage<L, T>
{
    type Iter<'a> = ComponentIter<'a, T>;
    type IterMut<'a> = ComponentIterMut<'a, T>;

    unsafe fn extend_memcopy(&mut self, archetype: ArchetypeIndex, ptr: *const T, count: usize) {
        unsafe { self.extend_memcopy_raw(archetype, ptr.cast::<u8>(), count) };
    }

    fn get(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<ComponentSlice<'_, T>> {
        let slice_index = *self.index.get(archetype as usize)?;
        let (ptr, len) = self.slices.get(slice_index)?;
        let slice = unsafe { view_from_raw_parts(*ptr, *len) };
        let version = unsafe { &*self.versions.get_unchecked(slice_index).get() };
        Some(ComponentSlice::new(slice, version))
    }

    unsafe fn get_mut(
        &self,
        ArchetypeIndex(archetype): ArchetypeIndex,
    ) -> Option<ComponentSliceMut<'_, T>> {
        let slice_index = *self.index.get(archetype as usize)?;
        let (ptr, len) = self.slices.get(slice_index)?;
        let slice = unsafe { view_from_raw_parts_mut(*ptr, *len) };
        let version = unsafe { &mut *self.versions.get_unchecked(slice_index).get() };
        Some(ComponentSliceMut::new(slice, version))
    }

    fn iter(&self, start_inclusive: usize, end_exclusive: usize) -> Self::Iter<'_> {
        ComponentIter {
            slices: self.slices[start_inclusive..end_exclusive]
                .iter()
                .zip(self.versions[start_inclusive..end_exclusive].iter()),
        }
    }

    unsafe fn iter_mut(&self, start_inclusive: usize, end_exclusive: usize) -> Self::IterMut<'_> {
        ComponentIterMut {
            slices: self.slices[start_inclusive..end_exclusive]
                .iter()
                .zip(self.versions[start_inclusive..end_exclusive].iter()),
        }
    }

    fn len(&self) -> usize {
        self.layouts.len()
    }
}

#[doc(hidden)]
pub struct ComponentIter<'a, T> {
    slices: Zip<Iter<'a, (NonNull<T>, usize)>, Iter<'a, UnsafeCell<u64>>>,
}

impl<'a, T> Iterator for ComponentIter<'a, T> {
    type Item = ComponentSlice<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.slices.next().map(|((ptr, len), version)| {
            let slice = unsafe { view_from_raw_parts(*ptr, *len) };
            let version = unsafe { &*version.get() };
            ComponentSlice::new(slice, version)
        })
    }
}

#[doc(hidden)]
pub struct ComponentIterMut<'a, T> {
    slices: Zip<Iter<'a, (NonNull<T>, usize)>, Iter<'a, UnsafeCell<u64>>>,
}

impl<'a, T> Iterator for ComponentIterMut<'a, T> {
    type Item = ComponentSliceMut<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.slices.next().map(|((ptr, len), version)| {
            // safety: we know each slice is disjoint
            let slice = unsafe { view_from_raw_parts_mut(*ptr, *len) };
            let version = unsafe { &mut *version.get() };
            ComponentSliceMut::new(slice, version)
        })
    }
}

#[cfg(test)]
mod test {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use super::*;
    use crate::internals::storage::{make_elements, DropCounter};

    #[test]
    fn plain_storage_never_moves_anything() {
        let mut storage = PlainStorage::<usize>::default();
        storage.insert_archetype(ArchetypeIndex(0), None);
        let values = [1usize, 2, 3];
        unsafe { storage.extend_memcopy(ArchetypeIndex(0), values.as_ptr(), 3) };

        assert_eq!(storage.fragmentation(), 0.0);
        assert_eq!(storage.pack(0), 0);
    }

    // ---- `Loose` on its own ----

    #[test]
    fn loose_drops_its_elements_once() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut loose = Loose::<DropCounter>::new();
            let mut elements = make_elements(&drops, 5);
            unsafe {
                loose.extend_memcopy(elements.as_ptr(), elements.len());
                elements.set_len(0);
            }
            drop(loose.swap_remove(1));
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert_eq!(loose.len(), 4);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn loose_into_parts_hands_the_elements_over() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut loose = Loose::<DropCounter>::new();
        let mut elements = make_elements(&drops, 3);
        unsafe {
            loose.extend_memcopy(elements.as_ptr(), elements.len());
            elements.set_len(0);
        }

        let (raw, len) = loose.into_parts();
        assert_eq!(len, 3);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "into_parts dropped elements"
        );

        // Safety: `raw` holds the 3 elements `into_parts` returned.
        let loose = unsafe { Loose::from_raw_parts(raw, len) };
        drop(loose);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn loose_from_copy_has_room_for_the_requested_space() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut elements = make_elements(&drops, 3);
            // Safety: the elements are moved into `loose`, and the vec forgets them.
            let mut loose = unsafe { Loose::from_copy(elements.as_ptr(), 3, 5) };
            unsafe { elements.set_len(0) };

            assert_eq!(loose.len(), 3);
            assert!(loose.capacity() >= 3 + 5);
            assert!(!loose.ensure_capacity(5), "from_copy did not leave room");
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            drop(loose.swap_remove(0));
        }
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn loose_ensure_capacity_reports_growth() {
        let mut loose = Loose::<u64>::new();
        assert!(loose.ensure_capacity(4));
        assert!(loose.capacity() >= 4);
        assert!(!loose.ensure_capacity(4));
    }

    #[test]
    fn loose_zst_never_allocates() {
        let mut loose = Loose::<()>::new();
        unsafe { loose.extend_memcopy([(), (), ()].as_ptr(), 3) };
        assert_eq!(loose.len(), 3);
        loose.swap_remove(0);
        assert_eq!(loose.len(), 2);
    }

    crate::internals::storage::storage_tests!(plain, PlainStorage);
}
