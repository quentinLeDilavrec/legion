//! A component storage which stores several component types together, like a tuple.
//!
//! [`PackedStorage`](super::component_packed::PackedStorage) keeps each component type in its own array.
//! An [`InterleavedLayout`] instead names a *group* of component types, and every archetype's
//! components of those types share one allocation of records: one record per entity, holding
//! its `A`, its `B`, and so on, back to back. Reading all of an entity's grouped components
//! touches one cache line, not one per type.
//!
//! ```text
//! SoA (PackedStorage)      A A A A | B B B B
//! interleaved              A B | A B | A B | A B        <- one record per entity
//! ```
//!
//! A component type's view of such an allocation is a [`Strided`] view whose stride is the record
//! size and which starts at the component's offset in the record. Nothing in a query can tell,
//! which is the point: the layout of an archetype can change without changing how entities find
//! their components (an archetype and an offset within its allocation).
//!
//! # Using it
//!
//! ```ignore
//! let mut components = Components::default();
//! InterleavedLayout::new()
//!     .field::<Position>()
//!     .field::<Velocity>()
//!     .install(&mut components);
//! ```
//!
//! In a world, [`register_in`](InterleavedLayout::register_in) puts the group in the
//! [`EntityLayout`] of an insert, and the world installs the
//! storages of the whole group when it makes the first archetype with one of the types.
//!
//! [`install`](InterleavedLayout::install) registers one [`InterleavedStorage`] per field type
//! in a [`Components`] directly. The storages are separate objects,
//! as the rest of legion expects one storage per component type, but they share their
//! allocations. [`install`](InterleavedLayout::install) lays the fields out in the order they were
//! declared, like a `repr(C)` tuple, and [`install_sorted`](InterleavedLayout::install_sorted)
//! puts the most aligned first, which wastes the least memory on padding.
//!
//! # How the shared state is kept consistent
//!
//! - **An archetype has all of the group's types, or none.** The record layout is the same for
//!   the whole group, and is computed when it is installed. Every slot of a record is therefore
//!   used, and a type of the group can't be removed from an entity: that would move it to an
//!   archetype which lacks the type. Writing to such an archetype panics. (Removing the entity
//!   altogether is fine, as is adding or removing types outside the group.)
//! - **Each field tracks its own length.** Legion removes and inserts one component type at a time:
//!   removing an entity calls `swap_remove` on the storage of each of its component types
//!   in turn. So `swap_remove` on field `A` moves only `A`'s bytes within the record array, and
//!   leaves `B` for `B`'s own `swap_remove`.
//!   Likewise each field appends to its own tail.
//!   The lengths live in the storage of each field, and so does dropping the values.
//!   What is shared is only the allocation, one per archetype.
//! - **Growing reallocates the whole record array,** so views are invalidated by anything that
//!   needs `&mut` access, as always.
//!
//! # Soundness
//!
//! The storages of one group share their allocations through an [`Arc`], and a storage can be
//! modified through `&mut` while a sibling's view of the same allocation is alive.
//! Rust cannot see that, so soundness rests on one rule that this module enforces by construction:
//! **the storages of a group only ever exist together, inside the one [`Components`] that
//! [`InterleavedLayout::install`] registered them in.**
//! A view borrows that `Components` (shared) and structural changes need it `&mut`,
//! so the borrow checker rules the conflict out.
//! (A group's storages can only be created by `install`,
//! or alone by [`Default`], in which case there are no siblings.)
//!
//! # Looking at the layout
//!
//! Records contain padding, which wastes memory. [`InterleavedStorage::record_layout`] describes
//! the records, and [`InterleavedLayout::record_layout`] previews them before anything is
//! installed. A [`RecordLayout`] reports the padding and prints as a diagram:
//!
//! ```text
//! 24-byte record, align 8: 11 bytes used, 13 unused (46% used)
//!   #0 [   0,    1)  A  (size 1, align 1)
//!      [   1,    8)  unused, 7 bytes
//!   #1 [   8,   16)  B  (size 8, align 8)
//!   #2 [  16,   18)  C  (size 2, align 2)
//!      [  18,   24)  unused, 6 bytes
//! ```
//!
//! # Limitations
//!
//! - Legion picks a component's storage type through `Component::Storage`,
//!   which is [`PackedStorage`](super::component_packed::PackedStorage) for every type.
//!   Queries and worlds therefore cannot use this storage yet;
//!   it can be used through [`Components`] and the storage traits.
//! - Components are not contiguous, so [`get_raw`](UnknownComponentStorage::get_raw) and
//!   [`get_mut_raw`](UnknownComponentStorage::get_mut_raw) return `None` unless the record holds
//!   just this component.
//!   Serialization reads through `get_raw` and cannot see grouped fields.
//! - Removing a single type of a group from an entity is not supported, see above.
//! - There is no packing.

use std::{
    alloc::Layout,
    cell::UnsafeCell,
    marker::PhantomData,
    mem::{needs_drop, size_of, MaybeUninit},
    ptr::NonNull,
    slice::Iter,
    sync::Arc,
};

use super::{
    archetype::{ArchetypeIndex, EntityLayout},
    component::{Component, ComponentTypeId},
    next_component_version,
    spec::{StorageInstaller, StorageSpec},
    ComponentIndex, ComponentMeta, ComponentSlice, ComponentSliceMut, ComponentStorage, Components,
    UnknownComponentStorage,
};
use crate::internals::iter::strided::{Strided, StridedMut};

mod record;

pub use record::{Padding, PaddingKind, RecordField, RecordLayout};

/// How a group places its fields in a record: [`record::place`] or [`record::place_sorted`].
type Place = fn(&[(usize, usize)]) -> (Vec<usize>, usize, usize);

/// What the group needs to know about one of its component types.
#[derive(Clone)]
struct FieldInfo {
    type_id: ComponentTypeId,
    name: &'static str,
    meta: ComponentMeta,
}

impl FieldInfo {
    fn of<T: Component>() -> Self {
        Self {
            type_id: ComponentTypeId::of::<T>(),
            name: std::any::type_name::<T>(),
            meta: ComponentMeta::of::<T>(),
        }
    }

    fn size_and_align(&self) -> (usize, usize) {
        (self.meta.size(), self.meta.align())
    }

    /// This field, placed at `offset` in a record.
    fn at(&self, offset: usize) -> RecordField {
        RecordField {
            name: self.name,
            offset,
            size: self.meta.size(),
            align: self.meta.align(),
        }
    }
}

/// Where each of `fields` goes in a record, according to `place`.
fn place_fields(fields: &[FieldInfo], place: Place) -> (Vec<usize>, usize, usize) {
    let specs: Vec<_> = fields.iter().map(FieldInfo::size_and_align).collect();
    place(&specs)
}

/// The allocation of the records of one archetype: room for `cap` of them.
///
/// It does not know how many records are in use. Each field knows how many values it has.
struct Buffer {
    ptr: NonNull<u8>,
    cap: usize,
    /// How many of the group's fields have been inserted into this archetype.
    registered: usize,
}

/// The state shared by the storages of one group: its fields, where they are in a record, and an
/// allocation per archetype.
///
/// Field `k` of record `i` of an archetype is at `offsets[k]` bytes into record `i`, which is
/// `i * stride` bytes into that archetype's allocation.
struct Shared {
    fields: Box<[FieldInfo]>,
    offsets: Box<[usize]>,
    stride: usize,
    align: usize,
    buffers: UnsafeCell<Vec<Buffer>>,
}

// Safety: see the module documentation. The storages of a group live together in one
// `Components`, which is `Send` and `Sync` as a whole, and which serialises every access
// that changes a buffer.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn new(fields: Vec<FieldInfo>, place: Place) -> Self {
        let (offsets, stride, align) = place_fields(&fields, place);
        Self {
            fields: fields.into(),
            offsets: offsets.into(),
            stride,
            align,
            buffers: UnsafeCell::new(Vec::new()),
        }
    }

    fn record_layout(&self) -> RecordLayout {
        RecordLayout::with_placing(&self.fields, &self.offsets, self.stride, self.align)
    }

    fn layout(&self, cap: usize) -> Layout {
        cap.checked_mul(self.stride)
            .and_then(|size| Layout::from_size_align(size, self.align).ok())
            .expect("component storage capacity overflow")
    }

    fn empty_buffer(&self) -> Buffer {
        Buffer {
            // An aligned pointer which is never dereferenced, until there is an allocation.
            // Safety: the alignment is a power of two, so it is not zero.
            ptr: unsafe { NonNull::new_unchecked(std::ptr::without_provenance_mut(self.align)) },
            // Records of nothing but zero-sized fields need no memory.
            cap: if self.stride == 0 { usize::MAX } else { 0 },
            registered: 0,
        }
    }

    /// Records that `archetype` has a value of a field, giving it a buffer if it has none.
    ///
    /// # Safety
    /// Nothing may be reading the buffers. (Buffers are only touched for the duration of one
    /// storage method, and views hold pointers to the allocations, not to the buffers.)
    unsafe fn register(&self, archetype: usize) {
        let buffers = unsafe { &mut *self.buffers.get() };
        if buffers.len() <= archetype {
            buffers.resize_with(archetype + 1, || self.empty_buffer());
        }
        buffers[archetype].registered += 1;
    }

    /// Makes room for `extra` more records than the `len` which a field has.
    ///
    /// # Safety
    /// As for [`register`](Self::register): nothing else may be accessing the buffers.
    unsafe fn reserve(&self, archetype: usize, len: usize, extra: usize) {
        let need = len
            .checked_add(extra)
            .expect("component storage capacity overflow");
        let buffer = unsafe { &mut (&mut *self.buffers.get())[archetype] };
        assert!(
            buffer.registered == self.fields.len(),
            "an archetype must have all the components of an InterleavedLayout, or none of them \
             (was one of them removed from an entity?)"
        );
        if self.stride == 0 || need <= buffer.cap {
            return;
        }
        let new_cap = buffer
            .cap
            .checked_mul(2)
            .map_or(need, |doubled| doubled.max(need));
        let new_layout = self.layout(new_cap);
        let ptr = if buffer.cap == 0 {
            // Safety: the size is not zero, as `new_cap > 0` and `stride > 0`.
            unsafe { std::alloc::alloc(new_layout) }
        } else {
            // Safety: `ptr` was allocated with `layout(cap)`; the new size is not zero and,
            // being that of a valid `Layout`, does not overflow `isize` when rounded up.
            unsafe {
                std::alloc::realloc(
                    buffer.ptr.as_ptr(),
                    self.layout(buffer.cap),
                    new_layout.size(),
                )
            }
        };
        buffer.ptr =
            NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(new_layout));
        buffer.cap = new_cap;
    }

    /// Returns the buffer of `archetype`, for reading.
    ///
    /// Parallel systems may read through sibling storages at the same time, so this must not
    /// create a `&mut`.
    ///
    /// # Safety
    /// Nothing may be modifying the buffers.
    unsafe fn read_buffer(&self, archetype: usize) -> &Buffer {
        unsafe { &(&*self.buffers.get())[archetype] }
    }

    /// A pointer to field `k` of record `index`.
    ///
    /// # Safety
    /// As for [`read_buffer`](Self::read_buffer). The archetype must have an allocation, and
    /// `index` must be below its capacity.
    unsafe fn field_ptr(&self, archetype: usize, k: usize, index: usize) -> *mut u8 {
        let buffer = unsafe { self.read_buffer(archetype) };
        // Safety: the offset is within the record, which is within the allocation.
        unsafe {
            buffer
                .ptr
                .as_ptr()
                .add(index * self.stride + self.offsets[k])
        }
    }

    /// Writes `count` values of field `k`, read from the contiguous array at `src`, to the
    /// records starting at `index`.
    ///
    /// # Safety
    /// As for [`field_ptr`](Self::field_ptr), for the `count` records. `src` must point to
    /// `count` values of the field's type, which the allocation then owns.
    unsafe fn write(&self, archetype: usize, k: usize, index: usize, src: *const u8, count: usize) {
        let size = self.fields[k].meta.size();
        if size == 0 || count == 0 {
            return;
        }
        if self.stride == size {
            // The record holds nothing else, so the values are back to back.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src,
                    self.field_ptr(archetype, k, index),
                    count * size,
                )
            };
        } else {
            for i in 0..count {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(i * size),
                        self.field_ptr(archetype, k, index + i),
                        size,
                    )
                };
            }
        }
    }

    /// Where field `k` of the archetype starts, and how far apart its values are.
    ///
    /// # Safety
    /// As for [`read_buffer`](Self::read_buffer). The archetype must have values of the field,
    /// so that it has an allocation.
    unsafe fn column(&self, archetype: usize, k: usize) -> (NonNull<u8>, usize) {
        let buffer = unsafe { self.read_buffer(archetype) };
        // Safety: the offset is within the record, which is within the allocation (or, if the
        // records are zero-sized, zero).
        let base = unsafe { buffer.ptr.as_ptr().add(self.offsets[k]) };
        // Safety: `ptr` is not null, and adding a small offset cannot wrap to null.
        (unsafe { NonNull::new_unchecked(base) }, self.stride)
    }

    /// # Safety
    /// For `'a`, nothing may mutate field `field` of the archetype's allocation.
    /// The archetype must have `len` values of the field.
    unsafe fn view<'a, T>(&self, archetype: usize, field: usize, len: usize) -> Strided<'a, T> {
        if len == 0 {
            return unsafe { Strided::from_raw_parts(NonNull::dangling(), 0, size_of::<T>()) };
        }
        let (ptr, stride) = unsafe { self.column(archetype, field) };
        // Safety: the values are `stride` bytes apart, aligned, initialised, and in one allocation.
        unsafe { Strided::from_raw_parts(ptr.cast::<T>(), len, stride) }
    }

    /// # Safety
    /// For `'a`, nothing else may access field `field` of the archetype's allocation.
    /// The archetype must have `len` values of the field.
    unsafe fn view_mut<'a, T>(
        &self,
        archetype: usize,
        field: usize,
        len: usize,
    ) -> StridedMut<'a, T> {
        if len == 0 {
            return unsafe { StridedMut::from_raw_parts(NonNull::dangling(), 0, size_of::<T>()) };
        }
        let (ptr, stride) = unsafe { self.column(archetype, field) };
        // Safety: as for `view`. The stride is at least the record size, so values do not
        // overlap, and other fields' values are at different offsets.
        unsafe { StridedMut::from_raw_parts(ptr.cast::<T>(), len, stride) }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if self.stride == 0 {
            return;
        }
        for buffer in std::mem::take(self.buffers.get_mut()) {
            if buffer.cap > 0 {
                // Safety: the allocation was made with this layout. The values in it were
                // dropped by the storages of the fields, which have been dropped by now, as
                // they hold an `Arc`.
                unsafe { std::alloc::dealloc(buffer.ptr.as_ptr(), self.layout(buffer.cap)) };
            }
        }
    }
}

type Constructor = fn(Arc<Shared>, usize) -> Box<dyn UnknownComponentStorage>;

/// Makes the spec of a field's storage, given what installs the group.
type SpecMaker = fn(StorageInstaller) -> StorageSpec;

/// Declares which component types are stored together, in which order.
#[derive(Default)]
pub struct InterleavedLayout {
    fields: Vec<FieldInfo>,
    constructors: Vec<Constructor>,
    spec_makers: Vec<SpecMaker>,
}

impl InterleavedLayout {
    /// Creates a layout with no fields.
    pub fn new() -> Self {
        Self::default()
    }

    /// Describes the records of the group, to see how much padding they have before anything is
    /// installed with [`install`](Self::install).
    pub fn record_layout(&self) -> RecordLayout {
        let (offsets, stride, align) = place_fields(&self.fields, record::place);
        RecordLayout::with_placing(&self.fields, &offsets, stride, align)
    }

    /// Like [`record_layout`](Self::record_layout), for a layout installed with
    /// [`install_sorted`](Self::install_sorted).
    pub fn record_layout_sorted(&self) -> RecordLayout {
        let (offsets, stride, align) = place_fields(&self.fields, record::place_sorted);
        RecordLayout::with_placing(&self.fields, &offsets, stride, align)
    }

    /// Adds a component type to the group.
    ///
    /// # Panics
    /// Panics if the type is already in the group.
    #[must_use]
    pub fn field<T: Component>(mut self) -> Self {
        let info = FieldInfo::of::<T>();
        assert!(
            self.fields.iter().all(|f| f.type_id != info.type_id),
            "a component type can only be in an InterleavedLayout once"
        );
        self.fields.push(info);
        self.constructors
            .push(|shared, field| Box::new(InterleavedStorage::<T>::new(shared, field)));
        self.spec_makers
            .push(StorageSpec::group::<InterleavedStorage<T>>);
        self
    }

    /// Creates a storage for each field and registers them in `components`.
    ///
    /// The components of a record are laid out in the order they were declared in,
    /// like a `repr(C)` tuple.
    /// That leaves padding wherever a component is more aligned than what comes before it.
    /// [`install_sorted`](Self::install_sorted) does not.
    ///
    /// # Panics
    /// Panics if the layout has no fields, or if `components` already has a storage for one of
    /// its component types. Nothing is registered in that case.
    pub fn install(self, components: &mut Components) {
        self.install_with(components, record::place);
    }

    /// Registers the group's component types in an entity layout, so that a world which makes an
    /// archetype of it creates the group's storages, laid out as [`install`](Self::install) does.
    ///
    /// This is how a world gets the group: the first archetype of the world which has one of the
    /// types installs the storages of all of them, and an archetype which has only some of them
    /// can then not be written to (see the module docs).
    ///
    /// # Panics
    /// Panics if the layout has no fields, or if `layout` already has one of the types. The world
    /// panics, when it makes the archetype, if one of the types already has another storage.
    pub fn register_in(self, layout: &mut EntityLayout) {
        self.register_with(layout, record::place);
    }

    /// Like [`register_in`](Self::register_in), for a group laid out as
    /// [`install_sorted`](Self::install_sorted) does.
    pub fn register_sorted_in(self, layout: &mut EntityLayout) {
        self.register_with(layout, record::place_sorted);
    }

    fn register_with(self, layout: &mut EntityLayout, place: Place) {
        assert!(
            !self.fields.is_empty(),
            "an InterleavedLayout needs at least one field"
        );
        let type_ids: Vec<_> = self.fields.iter().map(|field| field.type_id).collect();
        let spec_makers = self.spec_makers.clone();

        let group = Arc::new(self);
        let installer: StorageInstaller =
            Arc::new(move |components| group.install_into(components, place));
        for (type_id, make) in type_ids.into_iter().zip(spec_makers) {
            // Safety: the spec makes the `InterleavedStorage` of this very type.
            unsafe { layout.register_component_with(type_id, make(Arc::clone(&installer))) };
        }
    }

    /// Like [`install`](Self::install), but puts the most aligned components first in a record,
    /// whatever order they were declared in. Components of equal alignment stay in the order they
    /// were declared in.
    ///
    /// That leaves no padding between components, and so the least padding overall: only what is
    /// needed at the end of the record to align the next one.
    ///
    /// # Panics
    /// As for [`install`](Self::install).
    pub fn install_sorted(self, components: &mut Components) {
        self.install_with(components, record::place_sorted);
    }

    fn install_with(self, components: &mut Components, place: Place) {
        self.install_into(components, place);
    }

    /// Creates the storages of the group, with records of their own, in `components`.
    fn install_into(&self, components: &mut Components, place: Place) {
        assert!(
            !self.fields.is_empty(),
            "an InterleavedLayout needs at least one field"
        );
        for field in &self.fields {
            assert!(
                components.get(field.type_id).is_none(),
                "cannot install the interleaved group: {} already has a storage",
                field.type_id
            );
        }

        let shared = Arc::new(Shared::new(self.fields.clone(), place));
        for (k, construct) in self.constructors.iter().enumerate() {
            let type_id = shared.fields[k].type_id;
            components.get_or_insert_with(type_id, || construct(Arc::clone(&shared), k));
        }
    }
}

/// The storage of one component type of an [`InterleavedLayout`] group.
///
/// Created by [`InterleavedLayout::install`]. See the [module documentation](self).
///
/// `InterleavedStorage::<T>::default()` is a group of one type, which has no siblings to share
/// records with, and so is an ordinary contiguous storage.
pub struct InterleavedStorage<T: Component> {
    shared: Arc<Shared>,
    field: usize,
    // Sparse indirection table: archetype index -> position in `order`.
    index: Vec<usize>,
    // The archetypes this field is in, in the order the storage iterates them.
    order: Vec<u32>,
    // How many values this field has in each archetype, in the same order.
    lens: Vec<usize>,
    // Versions, in the same order.
    versions: Vec<UnsafeCell<u64>>,
    _marker: PhantomData<fn() -> T>,
}

// Safety: `shared` is covered by the module documentation, and the versions are write protected
// by the access rules of `get_mut` and `iter_mut`.
unsafe impl<T: Component> Send for InterleavedStorage<T> {}
unsafe impl<T: Component> Sync for InterleavedStorage<T> {}

impl<T: Component> Default for InterleavedStorage<T> {
    fn default() -> Self {
        let shared = Shared::new(vec![FieldInfo::of::<T>()], record::place);
        Self::new(Arc::new(shared), 0)
    }
}

impl<T: Component> Drop for InterleavedStorage<T> {
    fn drop(&mut self) {
        if !needs_drop::<T>() {
            return;
        }
        for (&archetype, &len) in self.order.iter().zip(&self.lens) {
            for i in 0..len {
                // Safety: the first `len` values of the field are initialised and owned, and the
                // allocation is freed only when the last storage of the group is dropped.
                unsafe {
                    self.shared
                        .field_ptr(archetype as usize, self.field, i)
                        .cast::<T>()
                        .drop_in_place()
                };
            }
        }
    }
}

impl<T: Component> InterleavedStorage<T> {
    fn new(shared: Arc<Shared>, field: usize) -> Self {
        Self {
            shared,
            field,
            index: Vec::new(),
            order: Vec::new(),
            lens: Vec::new(),
            versions: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// The position of the archetype in `order`, if this storage has it.
    fn find(&self, archetype: u32) -> Option<usize> {
        self.index
            .get(archetype as usize)
            .copied()
            .filter(|&position| position != !0)
    }

    fn position(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> usize {
        self.find(archetype)
            .expect("the archetype was not inserted into the storage")
    }

    /// Describes the records which hold this storage's components and those of the other types
    /// of its group, including how much of them is unused.
    pub fn record_layout(&self) -> RecordLayout {
        self.shared.record_layout()
    }

    fn bump_version(&mut self, position: usize) {
        *self.versions[position].get_mut() = next_component_version();
    }

    /// Removes the component and hands it to the caller.
    fn remove(&mut self, archetype: ArchetypeIndex, index: ComponentIndex) -> T {
        let position = self.position(archetype);
        let len = self.lens[position];
        assert!(index.0 < len, "component index out of bounds");
        let last = len - 1;
        let arch = archetype.0 as usize;
        let mut value = MaybeUninit::<T>::uninit();
        if size_of::<T>() != 0 {
            // Safety: both indices are below `len`, so the archetype has an allocation, and
            // `value` has room for a `T`. `&mut self` gives access to the storage.
            unsafe {
                let removed = self.shared.field_ptr(arch, self.field, index.0);
                std::ptr::copy_nonoverlapping(removed, value.as_mut_ptr().cast(), size_of::<T>());
                if index.0 != last {
                    let moved = self.shared.field_ptr(arch, self.field, last);
                    std::ptr::copy_nonoverlapping(moved, removed, size_of::<T>());
                }
            }
        }
        self.lens[position] = last;
        // Safety: the bytes were read out of an initialised `T` (or, as it is zero-sized, there
        // are none to read).
        unsafe { value.assume_init() }
    }

    /// The type check shared by the transfer methods.
    fn downcast_destination(dst: &mut dyn UnknownComponentStorage) -> &mut Self {
        dst.downcast_mut::<Self>()
            .expect("the destination storage is not an InterleavedStorage of the same type")
    }
}

impl<T: Component> UnknownComponentStorage for InterleavedStorage<T> {
    fn insert_archetype(&mut self, archetype: ArchetypeIndex, index: Option<usize>) {
        let index = index.unwrap_or(self.order.len());
        let arch_index = archetype.0 as usize;

        // Safety: `&mut self` gives access to the storage.
        unsafe { self.shared.register(arch_index) };
        self.order.insert(index, archetype.0);
        self.lens.insert(index, 0);
        self.versions.insert(index, UnsafeCell::new(0));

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
        let dst = Self::downcast_destination(dst);
        debug_assert!(!Arc::ptr_eq(&self.shared, &dst.shared));
        let src_position = self.position(src_archetype);
        let dst_position = dst.position(dst_archetype);
        let (src_arch, dst_arch) = (src_archetype.0 as usize, dst_archetype.0 as usize);
        let len = self.lens[src_position];

        if len > 0 {
            let dst_len = dst.lens[dst_position];
            // Safety: `&mut self` and `&mut dst` give access to both storages, which do not share
            // buffers. The source's values are copied out and then forgotten, not dropped.
            unsafe {
                dst.shared.reserve(dst_arch, dst_len, len);
                for i in 0..len {
                    let src = self.shared.field_ptr(src_arch, self.field, i);
                    dst.shared.write(dst_arch, dst.field, dst_len + i, src, 1);
                }
            }
            dst.lens[dst_position] = dst_len + len;
            self.lens[src_position] = 0;
        }
        dst.bump_version(dst_position);
    }

    fn transfer_component(
        &mut self,
        src_archetype: ArchetypeIndex,
        src_component: ComponentIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        // Check the destination before removing anything, so a mistake loses no component.
        let dst = Self::downcast_destination(dst);
        let component = self.remove(src_archetype, src_component);
        // Safety: the component is copied into the destination, and forgotten below.
        unsafe { dst.extend_memcopy_raw(dst_archetype, (&raw const component).cast(), 1) };
        std::mem::forget(component);
    }

    fn move_component(
        &mut self,
        source: ArchetypeIndex,
        index: ComponentIndex,
        dst: ArchetypeIndex,
    ) {
        if source == dst {
            // Moving a component to the archetype it is already in changes nothing.
            return;
        }
        let component = self.remove(source, index);
        // Safety: the component is copied into the destination, and forgotten below.
        unsafe { self.extend_memcopy_raw(dst, (&raw const component).cast(), 1) };
        std::mem::forget(component);
    }

    fn swap_remove(&mut self, archetype: ArchetypeIndex, index: ComponentIndex) {
        drop(self.remove(archetype, index));
    }

    fn element_vtable(&self) -> ComponentMeta {
        ComponentMeta::of::<T>()
    }

    fn get_raw(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<(*const u8, usize)> {
        let position = self.find(archetype)?;
        let len = self.lens[position];
        if len == 0 {
            return Some((NonNull::<T>::dangling().as_ptr().cast_const().cast(), 0));
        }
        // Safety: this only reads the buffer, and the storage is borrowed shared.
        let (ptr, stride) = unsafe { self.shared.column(archetype as usize, self.field) };
        // A raw slice is contiguous, which interleaved components are not.
        (stride == size_of::<T>()).then(|| (ptr.as_ptr().cast_const(), len))
    }

    unsafe fn get_mut_raw(&self, archetype: ArchetypeIndex) -> Option<(*mut u8, usize)> {
        let (ptr, len) = self.get_raw(archetype)?;
        let position = self.position(archetype);
        // Safety: the caller guarantees exclusive access to this archetype's slice.
        unsafe { *self.versions[position].get() = next_component_version() };
        Some((ptr.cast_mut(), len))
    }

    unsafe fn extend_memcopy_raw(
        &mut self,
        archetype: ArchetypeIndex,
        ptr: *const u8,
        count: usize,
    ) {
        let position = self.position(archetype);
        let len = self.lens[position];
        let arch = archetype.0 as usize;
        // Safety: the caller guarantees `ptr` points to `count` components of type `T`, and
        // `&mut self` gives access to the storage.
        unsafe {
            self.shared.reserve(arch, len, count);
            self.shared.write(arch, self.field, len, ptr, count);
        }
        self.lens[position] = len + count;
        self.bump_version(position);
    }

    fn ensure_capacity(&mut self, archetype: ArchetypeIndex, capacity: usize) {
        let position = self.position(archetype);
        // Safety: `&mut self` gives access to the storage.
        unsafe {
            self.shared
                .reserve(archetype.0 as usize, self.lens[position], capacity)
        };
    }
}

impl<T: Component> ComponentStorage<T> for InterleavedStorage<T> {
    type Iter<'a> = ComponentIter<'a, T>;
    type IterMut<'a> = ComponentIterMut<'a, T>;

    unsafe fn extend_memcopy(&mut self, archetype: ArchetypeIndex, ptr: *const T, count: usize) {
        unsafe { self.extend_memcopy_raw(archetype, ptr.cast::<u8>(), count) };
    }

    fn get(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<ComponentSlice<'_, T>> {
        let position = self.find(archetype)?;
        // Safety: the storage is borrowed shared, and so is the `Components` it lives in.
        let view = unsafe {
            self.shared
                .view(archetype as usize, self.field, self.lens[position])
        };
        Some(ComponentSlice::new(view, unsafe {
            &*self.versions[position].get()
        }))
    }

    unsafe fn get_mut(
        &self,
        ArchetypeIndex(archetype): ArchetypeIndex,
    ) -> Option<ComponentSliceMut<'_, T>> {
        let position = self.find(archetype)?;
        // Safety: the caller guarantees exclusive access to this archetype's slice.
        let view = unsafe {
            self.shared
                .view_mut(archetype as usize, self.field, self.lens[position])
        };
        Some(ComponentSliceMut::new(view, unsafe {
            &mut *self.versions[position].get()
        }))
    }

    fn iter(&self, start_inclusive: usize, end_exclusive: usize) -> Self::Iter<'_> {
        ComponentIter {
            shared: &self.shared,
            field: self.field,
            archetypes: self.order[start_inclusive..end_exclusive].iter(),
            lens: self.lens[start_inclusive..end_exclusive].iter(),
            versions: self.versions[start_inclusive..end_exclusive].iter(),
            _marker: PhantomData,
        }
    }

    unsafe fn iter_mut(&self, start_inclusive: usize, end_exclusive: usize) -> Self::IterMut<'_> {
        ComponentIterMut {
            shared: &self.shared,
            field: self.field,
            archetypes: self.order[start_inclusive..end_exclusive].iter(),
            lens: self.lens[start_inclusive..end_exclusive].iter(),
            versions: self.versions[start_inclusive..end_exclusive].iter(),
            _marker: PhantomData,
        }
    }

    fn len(&self) -> usize {
        self.order.len()
    }
}

#[doc(hidden)]
pub struct ComponentIter<'a, T> {
    shared: &'a Shared,
    field: usize,
    archetypes: Iter<'a, u32>,
    lens: Iter<'a, usize>,
    versions: Iter<'a, UnsafeCell<u64>>,
    _marker: PhantomData<fn() -> T>,
}

impl<'a, T: 'a> Iterator for ComponentIter<'a, T> {
    type Item = ComponentSlice<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let archetype = *self.archetypes.next()?;
        let len = *self.lens.next()?;
        let version = self.versions.next()?;
        // Safety: the iterator borrows the storage shared.
        let view = unsafe { self.shared.view(archetype as usize, self.field, len) };
        Some(ComponentSlice::new(view, unsafe { &*version.get() }))
    }
}

#[doc(hidden)]
pub struct ComponentIterMut<'a, T> {
    shared: &'a Shared,
    field: usize,
    archetypes: Iter<'a, u32>,
    lens: Iter<'a, usize>,
    versions: Iter<'a, UnsafeCell<u64>>,
    _marker: PhantomData<fn() -> T>,
}

impl<'a, T: 'a> Iterator for ComponentIterMut<'a, T> {
    type Item = ComponentSliceMut<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let archetype = *self.archetypes.next()?;
        let len = *self.lens.next()?;
        let version = self.versions.next()?;
        // Safety: each archetype is distinct, so the views are disjoint, and the caller of
        // `iter_mut` guaranteed exclusive access.
        let view = unsafe { self.shared.view_mut(archetype as usize, self.field, len) };
        Some(ComponentSliceMut::new(view, unsafe { &mut *version.get() }))
    }
}

#[cfg(test)]
mod test;

// --- helpers for creating memory layouts

#[must_use]
/// Create a memory layout for T, a [`Component`] type.
pub fn simple_layout<T: Component>() -> SimpleLayout {
    SimpleLayout(InterleavedLayout::default().field::<T>())
}

/// A memory layout for a single [`Component`] type.
pub struct SimpleLayout(InterleavedLayout);

// trivial builder pattern
impl SimpleLayout {
    #[must_use]
    /// Add a [`Component`] type to the layout, making it a multi-component layout.
    /// See [`InterleavedLayout`] for more information.
    pub fn field<T: Component>(self) -> InterleavedLayout {
        self.0.field::<T>()
    }
}

// mimic inheritance
impl std::ops::Deref for SimpleLayout {
    type Target = InterleavedLayout;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[test]
fn simple_layout_then_interleaved() {
    struct A(#[allow(unused)] u32);
    struct B(#[allow(unused)] u32);
    let simple = simple_layout::<A>();
    println!("{:#}", simple.record_layout());
    let interleaved = simple.field::<B>();
    println!("{:#}", interleaved.record_layout());
}
