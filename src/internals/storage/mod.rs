use std::{
    any::Any,
    collections::{HashMap, HashSet},
    hash::BuildHasherDefault,
    ops::{Deref, DerefMut, Index, IndexMut},
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};

use archetype::ArchetypeIndex;
use component::{Component, ComponentTypeId};

use crate::internals::hash::ComponentTypeIdHasher;
#[cfg(feature = "strided")]
pub use crate::internals::iter::strided::{Strided, StridedMut};

pub mod archetype;
pub mod component;
pub mod component_packed;
pub mod component_set;
pub mod group;
pub mod index;
#[cfg(feature = "strided")]
pub mod interleaved;
pub mod list;
pub mod packed;
pub mod raw_alloc;
pub mod slicevec;
pub mod spec;
pub mod split_enum;

/// Contains information about the type of a component.
#[derive(Copy, Clone)]
pub struct ComponentMeta {
    size: usize,
    align: usize,
    drop_fn: Option<fn(*mut u8)>,
}

impl PartialEq for ComponentMeta {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size
            && self.align == other.align
            && if let Some(self_drop_fn) = self.drop_fn {
                if let Some(other_drop_fn) = other.drop_fn {
                    std::ptr::fn_addr_eq(self_drop_fn, other_drop_fn)
                } else {
                    false
                }
            } else {
                other.drop_fn.is_none()
            }
    }
}

impl ComponentMeta {
    /// Returns the component meta of component type `T`.
    pub fn of<T: 'static>() -> Self {
        ComponentMeta {
            size: std::mem::size_of::<T>(),
            align: std::mem::align_of::<T>(),
            drop_fn: if std::mem::needs_drop::<T>() {
                Some(|ptr| unsafe { std::ptr::drop_in_place(ptr.cast::<T>()) })
            } else {
                None
            },
        }
    }

    /// Returns the size of the component.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Returns the alignment of the component.
    pub fn align(&self) -> usize {
        self.align
    }

    /// Drops the component.
    ///
    /// # Safety
    /// The caller must ensure that the memory location referred to by `value` is
    /// not accessed again before it is re-initialized.
    pub unsafe fn drop(&self, value: *mut u8) {
        if let Some(drop_fn) = self.drop_fn {
            drop_fn(value)
        }
    }
}

/// The index of a component within an archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct ComponentIndex(pub(crate) usize);

#[cfg(feature = "internals")]
impl ComponentIndex {
    /// Constructs a component index from a raw index.
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the raw index. Custom [`UnknownComponentStorage`] implementations need this to
    /// interpret the indices they are handed.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// A world epoch. Epochs are incremented each time a world is packed, and are used
/// by the packing heuristics as a measure of age.
pub type Epoch = u64;

/// The version of a component slice. Versions are incremented when the slice is
/// accessed mutably.
pub type Version = u64;

static COMPONENT_VERSION: AtomicU64 = AtomicU64::new(0);

/// Returns a new, globally unique component version. Custom storages should assign one to a slice
/// whenever it is handed out mutably or written to, so that change detection keeps working.
#[doc(hidden)]
pub fn next_component_version() -> u64 {
    COMPONENT_VERSION.fetch_add(1, Ordering::SeqCst)
}

/// A storage location for component data slices. Each component storage may hold one slice for
/// each archetype inserted into the storage. The type of component stored is not known statically.
pub trait UnknownComponentStorage: Any + Send + Sync {
    /// Returns this storage's packing interface, if it supports packing.
    ///
    /// Storages that have no notion of repacking (the default) return `None`, and are skipped by
    /// [`Components::pack`].
    fn as_packable(&mut self) -> Option<&mut dyn PackableStorage> {
        None
    }

    /// The name of the type of this storage, for error messages.
    fn storage_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Inserts a new empty component slice for an archetype into this storage.
    fn insert_archetype(&mut self, archetype: ArchetypeIndex, index: Option<usize>);

    /// Moves an archetype's component slice to a new storage.
    fn transfer_archetype(
        &mut self,
        src_archetype: ArchetypeIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    );

    /// Moves a component to a new storage.
    fn transfer_component(
        &mut self,
        src_archetype: ArchetypeIndex,
        src_component: ComponentIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    );

    /// Moves a component from one archetype to another.
    fn move_component(
        &mut self,
        source: ArchetypeIndex,
        index: ComponentIndex,
        dst: ArchetypeIndex,
    );

    /// Removes a component from an archetype slice, swapping it with the last component in the slice.
    fn swap_remove(&mut self, archetype: ArchetypeIndex, index: ComponentIndex);

    /// Returns the component metadata.
    fn element_vtable(&self) -> ComponentMeta;

    /// Returns a pointer to the given archetype's component slice, and its length in components. Otherwise:
    /// - Returns `None` if it does not contain the given archetype.
    /// - Returns `None` for storages whose components are not laid out contiguously (see the `strided` feature).
    ///
    /// Note: The components are back to back, so this describes a native slice.
    fn get_raw(&self, archetype: ArchetypeIndex) -> Option<(*const u8, usize)>;

    /// Returns a pointer to the given archetype's component slice, and its length in components.
    /// Otherwise `None` like [`get_raw`](Self::get_raw).
    ///
    /// # Safety
    /// The caller is responsible for ensuring that they have exclusive access to the given archetype's slice.
    unsafe fn get_mut_raw(&self, archetype: ArchetypeIndex) -> Option<(*mut u8, usize)>;

    /// Writes new components into the given archetype's component slice via a memcopy.
    ///
    /// # Safety
    /// `ptr` must point to a valid array of the correct component type of length at least as long as `len`.
    /// The data in this array will be memcopied into the world's internal storage.
    /// If the component type is not `Copy`, then the caller must ensure that the memory
    /// copied is not accessed until it is re-initialized. It is recommended to immediately
    /// `std::mem::forget` the source after calling `extend_memcopy_raw`.
    unsafe fn extend_memcopy_raw(&mut self, archetype: ArchetypeIndex, ptr: *const u8, len: usize);

    /// Ensures that the given spare capacity is available for component insertions. This is a performance hint and
    /// should not be required before `extend_memcopy` is called.
    fn ensure_capacity(&mut self, archetype: ArchetypeIndex, space: usize);
}

impl dyn UnknownComponentStorage {
    /// Returns a reference to the concrete storage type `T`, if this storage is a `T`.
    pub fn downcast_ref<T: UnknownComponentStorage>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref()
    }

    /// Returns a mutable reference to the concrete storage type `T`, if this storage is a `T`.
    pub fn downcast_mut<T: UnknownComponentStorage>(&mut self) -> Option<&mut T> {
        (self as &mut dyn Any).downcast_mut()
    }
}

/// An optional capability of a component storage: rearranging its archetype slices in memory to
/// make iteration over several archetypes cheaper.
///
/// A storage opts in by implementing this trait and returning `Some(self)` from
/// [`UnknownComponentStorage::as_packable`].
pub trait PackableStorage {
    /// Notifies the storage of the start of a new epoch.
    ///
    /// Epochs are the clock used to decide how long a slice has been stable.
    fn increment_epoch(&mut self);

    /// Packs archetype slices which have been stable for at least `epoch_threshold` epochs.
    ///
    /// Returns the number of components that were moved.
    fn pack(&mut self, epoch_threshold: Epoch) -> usize;

    /// A heuristic estimating cache misses for an iteration through all components due to
    /// archetype fragmentation.
    fn fragmentation(&self) -> f32;
}

/// The type through which the components of one archetype are read.
///
/// This is `&[T]`, or a `Strided` view if the `strided` feature is enabled. Code which should
/// build with either should stick to what they have in common: indexing, [`IntoIterator`],
/// `len`, and the helpers on [`ComponentSlice`].
#[cfg(not(feature = "strided"))]
pub type SliceView<'a, T> = &'a [T];

/// The type through which the components of one archetype are read.
///
/// This is `&[T]`, or a `Strided` view if the `strided` feature is enabled. Code which should
/// build with either should stick to what they have in common: indexing, [`IntoIterator`],
/// `len`, and the helpers on [`ComponentSlice`].
#[cfg(feature = "strided")]
pub type SliceView<'a, T> = Strided<'a, T>;

/// The type through which the components of one archetype are written.
///
/// This is `&mut [T]`, or a `StridedMut` view if the `strided` feature is enabled.
#[cfg(not(feature = "strided"))]
pub type SliceViewMut<'a, T> = &'a mut [T];

/// The type through which the components of one archetype are written.
///
/// This is `&mut [T]`, or a `StridedMut` view if the `strided` feature is enabled.
#[cfg(feature = "strided")]
pub type SliceViewMut<'a, T> = StridedMut<'a, T>;

/// Builds a [`SliceView`] of `len` consecutive components.
///
/// This is how a [`ComponentStorage`] whose components are contiguous creates the view it hands
/// out. With the `strided` feature the view's stride is `size_of::<T>()`.
///
/// # Safety
/// For the lifetime `'a`, `ptr` must be valid for reads of `len` consecutive, initialised and
/// aligned `T`s, and none of them may be mutated.
pub unsafe fn view_from_raw_parts<'a, T>(ptr: NonNull<T>, len: usize) -> SliceView<'a, T> {
    #[cfg(not(feature = "strided"))]
    {
        unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) }
    }
    #[cfg(feature = "strided")]
    {
        unsafe { Strided::from_raw_parts(ptr, len, size_of::<T>()) }
    }
}

/// Builds a [`SliceViewMut`] of `len` consecutive components.
///
/// This is how a [`ComponentStorage`] whose components are contiguous creates the view it hands
/// out. With the `strided` feature the view's stride is `size_of::<T>()`.
///
/// # Safety
/// For the lifetime `'a`, `ptr` must be valid for reads and writes of `len` consecutive,
/// initialised and aligned `T`s, and nothing else may access them.
pub unsafe fn view_from_raw_parts_mut<'a, T>(ptr: NonNull<T>, len: usize) -> SliceViewMut<'a, T> {
    #[cfg(not(feature = "strided"))]
    {
        unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) }
    }
    #[cfg(feature = "strided")]
    {
        unsafe { StridedMut::from_raw_parts(ptr, len, size_of::<T>()) }
    }
}

/// Views a native slice, for data which is not owned by a [`ComponentStorage`] (e.g. entities).
pub(crate) fn view_from_slice<T>(slice: &[T]) -> SliceView<'_, T> {
    #[cfg(not(feature = "strided"))]
    {
        slice
    }
    #[cfg(feature = "strided")]
    {
        Strided::from_slice(slice)
    }
}

/// Reinterprets a view as a view of `C`.
///
/// # Safety
/// `C` must be the same type as `T`.
pub(crate) unsafe fn cast_view<'a, T, C>(view: &SliceView<'a, T>) -> SliceView<'a, C> {
    #[cfg(not(feature = "strided"))]
    {
        unsafe { std::slice::from_raw_parts(view.as_ptr().cast::<C>(), view.len()) }
    }
    #[cfg(feature = "strided")]
    {
        unsafe { (*view).cast::<C>() }
    }
}

/// Reinterprets a mutable view as a view of `C`.
///
/// # Safety
/// `C` must be the same type as `T`.
pub(crate) unsafe fn cast_view_mut<'a, T, C>(view: SliceViewMut<'a, T>) -> SliceViewMut<'a, C> {
    #[cfg(not(feature = "strided"))]
    {
        unsafe { std::slice::from_raw_parts_mut(view.as_mut_ptr().cast::<C>(), view.len()) }
    }
    #[cfg(feature = "strided")]
    {
        unsafe { view.cast::<C>() }
    }
}

/// Borrows a mutable view as a shared one.
pub(crate) fn view_as_shared<'s, T>(view: &'s SliceViewMut<'_, T>) -> SliceView<'s, T> {
    #[cfg(not(feature = "strided"))]
    {
        view
    }
    #[cfg(feature = "strided")]
    {
        view.as_shared()
    }
}

/// Reborrows a mutable view for a shorter lifetime.
pub(crate) fn view_reborrow<'s, T>(view: &'s mut SliceViewMut<'_, T>) -> SliceViewMut<'s, T> {
    #[cfg(not(feature = "strided"))]
    {
        view
    }
    #[cfg(feature = "strided")]
    {
        view.reborrow()
    }
}

/// An accessor for a shared view of the components of a single archetype.
///
/// The view is a native slice, unless the `strided` feature is enabled. In that case it is a
/// `Strided` view, and this type derefs to nothing: use `into_strided`,
/// `get`, `iter` and `len` instead.
pub struct ComponentSlice<'a, T> {
    pub(crate) components: SliceView<'a, T>,
    pub(crate) version: &'a Version,
}

impl<'a, T> ComponentSlice<'a, T> {
    /// Constructs an accessor for a shared view of components.
    ///
    /// This is what a [`ComponentStorage`] implementation returns from [`ComponentStorage::get`]
    /// and its iterators.
    ///
    /// - `components` is the archetype's component view.
    /// - `version` is the slice's change-detection version. Shared access only reads it; it is
    ///   the storage's job to assign a fresh one (see `next_component_version`) whenever the
    ///   slice is written to.
    pub fn new(components: SliceView<'a, T>, version: &'a Version) -> Self {
        Self {
            components,
            version,
        }
    }

    /// Consumes the accessor and returns a reference to the component at `index`, or `None` if
    /// there is no such component.
    pub fn into_get(self, index: usize) -> Option<&'a T> {
        self.components.get(index)
    }
}

#[cfg(not(feature = "strided"))]
impl<'a, T> ComponentSlice<'a, T> {
    /// Converts this slice into its inner value.
    pub fn into_slice(self) -> &'a [T] {
        self.components
    }
}

#[cfg(feature = "strided")]
impl<'a, T> ComponentSlice<'a, T> {
    /// Converts this accessor into its inner strided view.
    pub fn into_strided(self) -> Strided<'a, T> {
        self.components
    }

    /// The number of components.
    pub fn len(&self) -> usize {
        self.components.len()
    }

    /// Returns `true` if there are no components.
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Returns a reference to the component at `index`, or `None` if it is out of bounds.
    pub fn get(&self, index: usize) -> Option<&T> {
        self.components.get(index)
    }

    /// Returns an iterator over the components.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.components.iter()
    }
}

#[cfg(not(feature = "strided"))]
impl<'a, T> From<ComponentSlice<'a, T>> for &'a [T] {
    fn from(slice: ComponentSlice<'a, T>) -> Self {
        slice.components
    }
}

#[cfg(not(feature = "strided"))]
impl<'a, T> Deref for ComponentSlice<'a, T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.components
    }
}

impl<'a, T> IntoIterator for ComponentSlice<'a, T> {
    type Item = &'a T;
    type IntoIter = <SliceView<'a, T> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        IntoIterator::into_iter(self.components)
    }
}

impl<'a, T> Index<ComponentIndex> for ComponentSlice<'a, T> {
    type Output = T;
    fn index(&self, index: ComponentIndex) -> &Self::Output {
        &self.components[index.0]
    }
}

/// An accessor for a mutable view of the components of a single archetype.
///
/// The view is a native slice, unless the `strided` feature is enabled. In that case it is a
/// `StridedMut` view, and this type derefs to nothing: use
/// `into_strided`, `get`, `iter` and `len` instead.
pub struct ComponentSliceMut<'a, T> {
    // todo would be better if these were private and we controlled version increments more centrally
    pub(crate) components: SliceViewMut<'a, T>,
    pub(crate) version: &'a mut Version,
}

impl<'a, T> ComponentSliceMut<'a, T> {
    /// Constructs an accessor for a mutable view of components.
    ///
    /// This is what a [`ComponentStorage`] implementation returns from
    /// [`ComponentStorage::get_mut`] and its mutable iterators.
    ///
    /// - `components` is the archetype's component view.
    /// - `version` is the slice's change-detection version. It is overwritten with a fresh
    ///   version (see `next_component_version`) when the accessor is consumed (`into_slice`,
    ///   `into_strided`, `into_get_mut` or `into_iter`). Writing through `IndexMut` does not
    ///   bump it, so a storage that hands out this type for such accesses must bump the version
    ///   itself.
    pub fn new(components: SliceViewMut<'a, T>, version: &'a mut Version) -> Self {
        Self {
            components,
            version,
        }
    }

    /// Consumes the accessor and returns a mutable reference to the component at `index`, or
    /// `None` if there is no such component.
    /// This increments the slice's version.
    pub fn into_get_mut(self, index: usize) -> Option<&'a mut T> {
        *self.version = next_component_version();
        let components = self.components;
        #[cfg(not(feature = "strided"))]
        {
            components.get_mut(index)
        }
        #[cfg(feature = "strided")]
        {
            components.into_get_mut(index)
        }
    }
}

#[cfg(not(feature = "strided"))]
impl<'a, T> ComponentSliceMut<'a, T> {
    /// Converts this slice into its inner value.
    /// This increments the slice's version.
    pub fn into_slice(self) -> &'a mut [T] {
        *self.version = next_component_version();
        self.components
    }
}

#[cfg(feature = "strided")]
impl<'a, T> ComponentSliceMut<'a, T> {
    /// Converts this accessor into its inner strided view.
    /// This increments the slice's version.
    pub fn into_strided(self) -> StridedMut<'a, T> {
        *self.version = next_component_version();
        self.components
    }

    /// The number of components.
    pub fn len(&self) -> usize {
        self.components.len()
    }

    /// Returns `true` if there are no components.
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Returns a reference to the component at `index`, or `None` if it is out of bounds.
    pub fn get(&self, index: usize) -> Option<&T> {
        self.components.get(index)
    }

    /// Returns an iterator over the components.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.components.iter()
    }
}

#[cfg(not(feature = "strided"))]
impl<'a, T> Deref for ComponentSliceMut<'a, T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.components
    }
}

impl<'a, T> IntoIterator for ComponentSliceMut<'a, T> {
    type Item = &'a mut T;
    type IntoIter = <SliceViewMut<'a, T> as IntoIterator>::IntoIter;

    /// This increments the slice's version.
    fn into_iter(self) -> Self::IntoIter {
        *self.version = next_component_version();
        IntoIterator::into_iter(self.components)
    }
}

impl<'a, T> Index<ComponentIndex> for ComponentSliceMut<'a, T> {
    type Output = T;
    fn index(&self, index: ComponentIndex) -> &Self::Output {
        &self.components[index.0]
    }
}

impl<'a, T> IndexMut<ComponentIndex> for ComponentSliceMut<'a, T> {
    fn index_mut(&mut self, index: ComponentIndex) -> &mut Self::Output {
        &mut self.components[index.0]
    }
}

/// A storage location for component data slices. Each component storage may hold once slice for
/// each archetype inserted into the storage.
pub trait ComponentStorage<T: 'static>: UnknownComponentStorage + Default {
    /// An iterator of shared archetype slice references.
    type Iter<'a>: Iterator<Item = ComponentSlice<'a, T>>
    where
        Self: 'a;

    /// An iterator of mutable archetype slice references.
    type IterMut<'a>: Iterator<Item = ComponentSliceMut<'a, T>>
    where
        Self: 'a;

    /// Returns the number of archetype slices stored.
    fn len(&self) -> usize;

    /// Returns `true` if the storage contains no archetypes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copies new components into the specified archetype slice.
    ///
    /// # Safety
    /// The components located at `ptr` are memcopied into the storage. If `T` is not `Copy`, then the
    /// previous memory location should no longer be accessed.
    unsafe fn extend_memcopy(&mut self, archetype: ArchetypeIndex, ptr: *const T, len: usize);

    /// Gets the component slice for the specified archetype.
    fn get(&self, archetype: ArchetypeIndex) -> Option<ComponentSlice<'_, T>>;

    /// Gets a mutable component slice for the specified archetype.
    ///
    /// # Safety
    /// Ensure that the requested archetype slice is not concurrently borrowed anywhere else such that memory
    /// is not mutably aliased.
    unsafe fn get_mut(&self, archetype: ArchetypeIndex) -> Option<ComponentSliceMut<'_, T>>;

    /// Iterates through all archetype component slices.
    fn iter(&self, start_inclusive: usize, end_exclusive: usize) -> Self::Iter<'_>;

    /// Iterates through all mutable archetype component slices.
    ///
    /// # Safety
    /// Ensure that all requested archetype slices are not concurrently borrowed anywhere else such that memory
    /// is not mutably aliased.
    unsafe fn iter_mut(&self, start_inclusive: usize, end_exclusive: usize) -> Self::IterMut<'_>;
}

/// Contains the storages for all component types in a world.
#[derive(Default)]
pub struct Components {
    storages: HashMap<
        ComponentTypeId,
        Box<dyn UnknownComponentStorage>,
        BuildHasherDefault<ComponentTypeIdHasher>,
    >,
}

impl Components {
    /// Gets or inserts the storage for the given component type.
    pub fn get_or_insert_with<F>(
        &mut self,
        type_id: ComponentTypeId,
        mut create: F,
    ) -> &mut dyn UnknownComponentStorage
    where
        F: FnMut() -> Box<dyn UnknownComponentStorage>,
    {
        let cell = self.storages.entry(type_id).or_insert_with(|| create());
        cell.deref_mut()
    }

    /// Returns the storage for the given component type.
    pub fn get(&self, type_id: ComponentTypeId) -> Option<&dyn UnknownComponentStorage> {
        self.storages.get(&type_id).map(|cell| cell.deref())
    }

    /// Makes sure the world has a storage for `type_id`, creating it from `spec` if it has none.
    ///
    /// # Panics
    /// Panics if there is a storage which is not of the type `spec` makes (when it knows), or
    /// if `spec` is an installer which does not register one. Nothing is registered then.
    pub fn install(&mut self, type_id: ComponentTypeId, spec: &spec::StorageSpec) {
        match self.storages.get(&type_id) {
            Some(existing) => spec.check(type_id, &**existing),
            None => spec.run(type_id, self),
        }
    }

    /// Like [`install`](Self::install), and returns the storage.
    pub fn get_or_install(
        &mut self,
        type_id: ComponentTypeId,
        spec: &spec::StorageSpec,
    ) -> &mut dyn UnknownComponentStorage {
        self.install(type_id, spec);
        self.storages
            .get_mut(&type_id)
            .expect("`install` registers the storage")
            .deref_mut()
    }

    /// Returns the storage for the given component type, if the world has one.
    ///
    /// # Panics
    /// Panics if the world has a storage for `T` which is not a `T::Storage`: the typed accessors
    /// (and so queries, entries and writers) only know `Component::Storage`. Silently finding
    /// nothing would look like there being no such components. Read a storage of another type
    /// with [`get`](Self::get) and `downcast_ref`.
    pub fn get_downcast<T: Component>(&self) -> Option<&T::Storage> {
        let type_id = ComponentTypeId::of::<T>();
        let storage = self.get(type_id)?;
        Some(
            storage
                .downcast_ref()
                .unwrap_or_else(|| wrong_storage::<T>(type_id, storage)),
        )
    }

    /// Returns the storage for the given component type.
    pub fn get_mut(
        &mut self,
        type_id: ComponentTypeId,
    ) -> Option<&mut dyn UnknownComponentStorage> {
        self.storages.get_mut(&type_id).map(|cell| cell.deref_mut())
    }

    /// Returns the storage for the given component type, if the world has one.
    ///
    /// # Panics
    /// As [`get_downcast`](Self::get_downcast).
    pub fn get_downcast_mut<T: Component>(&mut self) -> Option<&mut T::Storage> {
        let type_id = ComponentTypeId::of::<T>();
        let storage = self.get_mut(type_id)?;
        if !(&*storage as &dyn Any).is::<T::Storage>() {
            wrong_storage::<T>(type_id, storage);
        }
        storage.downcast_mut()
    }

    /// Returns a writer for writing to multiple component storages.
    pub fn get_multi_mut(&mut self) -> MultiMut<'_> {
        MultiMut::new(self)
    }

    /// Repacks all component storages.
    pub fn pack(&mut self, options: &PackOptions) {
        let mut total_moved_bytes = 0;
        for storage in self.iter_storages_mut() {
            let Some(storage) = storage.as_packable() else {
                continue;
            };

            if storage.fragmentation() >= options.fragmentation_threshold {
                total_moved_bytes += storage.pack(options.stability_threshold);
            }

            if total_moved_bytes >= options.maximum_iteration_size {
                break;
            }
        }

        for storage in self.iter_storages_mut() {
            if let Some(storage) = storage.as_packable() {
                storage.increment_epoch();
            }
        }
    }

    fn iter_storages_mut(&mut self) -> impl Iterator<Item = &mut dyn UnknownComponentStorage> {
        self.storages.iter_mut().map(|(_, cell)| cell.deref_mut())
    }
}

impl std::fmt::Debug for Components {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.storages.keys()).finish()
    }
}

#[cold]
#[inline(never)]
fn wrong_storage<T: Component>(type_id: ComponentTypeId, found: &dyn UnknownComponentStorage) -> ! {
    panic!(
        "component `{type_id}` is stored in a `{}`, not in its `Component::Storage`, a `{}`: \
         queries, entries and writers only read the latter. Read the storage through \
         `Components::get` and `downcast_ref`, or keep this component out of them.",
        found.storage_name(),
        std::any::type_name::<T::Storage>(),
    )
}

/// Describes how to perform a component pack operation.
#[derive(Copy, Clone, Debug)]
pub struct PackOptions {
    /// The number of frames that an archetype has to remain stable before it
    /// will be considered a candidate for packing.
    pub stability_threshold: u64,

    /// The estimated number of cache misses due to fragmentation per entity
    /// that would be saved by a repack before a component storage may consider
    /// repacking itself.
    pub fragmentation_threshold: f32,

    /// The target maximum number of entities to move during a repack before
    /// the pack is halted.
    pub maximum_iteration_size: usize,
}

impl PackOptions {
    /// Force a repack.
    pub fn force() -> Self {
        Self {
            stability_threshold: 0,
            fragmentation_threshold: 0.0,
            maximum_iteration_size: usize::MAX,
        }
    }
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            stability_threshold: 120,
            fragmentation_threshold: 1.0 / 64.0,
            maximum_iteration_size: 4 * 1024 * 1024,
        }
    }
}

/// Provides mutable access to multiple different component storages from a single world.
pub struct MultiMut<'a> {
    components: &'a mut Components,
    #[cfg(debug_assertions)]
    claimed: HashSet<ComponentTypeId, BuildHasherDefault<ComponentTypeIdHasher>>,
}

impl<'a> MultiMut<'a> {
    fn new(components: &'a mut Components) -> Self {
        Self {
            components,
            #[cfg(debug_assertions)]
            claimed: HashSet::default(),
        }
    }

    /// Claims exclusive access to a component storage.
    ///
    /// # Safety
    /// The caller must ensure that each component type is only claimed once, as doing otherwise
    /// may result in mutable aliases of the component storage. This is validated in debug builds.
    ///
    /// # Panics
    /// Panics if the storage of `T` is not a `T::Storage`, as
    /// [`Components::get_downcast`] does.
    pub unsafe fn claim<T: Component>(&mut self) -> Option<&'a mut T::Storage> {
        let type_id = ComponentTypeId::of::<T>();
        #[cfg(debug_assertions)]
        {
            assert!(!self.claimed.contains(&type_id));
            self.claimed.insert(type_id);
        }
        // Self::extend_lifetime extends the local borrow up to 'a.
        // This is highly unsafe as it would allow aliasing a mutable borrow
        // by calling claim() multiple times for the same component.
        // However, the caller is responsible for not doing this as part of claim's safety rules.
        // We validate this in debug builds.
        let storage = self
            .components
            .storages
            .get_mut(&type_id)
            .map(|cell| unsafe { Self::extend_lifetime(cell) }.deref_mut())?;
        if !(&*storage as &dyn Any).is::<T::Storage>() {
            wrong_storage::<T>(type_id, storage);
        }
        storage.downcast_mut()
    }

    /// Claims exclusive access to a component storage.
    ///
    /// # Safety
    /// The caller must ensure that each component type is only claimed once, as doing otherwise
    /// may result in mutable aliases of the component storage. This is validated in debug builds.
    pub unsafe fn claim_unknown(
        &mut self,
        type_id: ComponentTypeId,
    ) -> Option<&'a mut dyn UnknownComponentStorage> {
        #[cfg(debug_assertions)]
        {
            assert!(!self.claimed.contains(&type_id));
            self.claimed.insert(type_id);
        }
        // Self::extend_lifetime extends the local borrow up to 'a.
        // This is highly unsafe as it would allow aliasing a mutable borrow
        // by calling claim_unknown() multiple times for the same component.
        // However, the caller is responsible for not doing this as part of claim_unknown's safety rules.
        // We validate this in debug builds.
        self.components
            .storages
            .get_mut(&type_id)
            .map(|cell| unsafe { Self::extend_lifetime(cell) }.deref_mut())
    }

    unsafe fn extend_lifetime<'b, T>(value: &'b mut T) -> &'a mut T {
        unsafe { std::mem::transmute::<&'b mut T, &'a mut T>(value) }
    }
}

#[cfg(test)]
use test_support::*;

/// The behaviour every layout must have. Each layout instantiates it with its storage.
#[cfg(test)]
macro_rules! storage_tests {
    ($module:ident, $storage:ident) => {
        mod $module {
            use super::*;
            use crate::internals::storage::{
                make_elements, Component, ComponentIndex, DropCounter,
            };

            type Storage<T> = $storage<T>;

            fn collect<T: Copy>(slice: ComponentSliceMut<'_, T>) -> Vec<T> {
                slice.into_iter().map(|x| *x).collect()
            }

            fn push<T: Component>(storage: &mut Storage<T>, archetype: u32, mut values: Vec<T>) {
                // The storage takes the elements, so the vec only frees its buffer.
                unsafe {
                    storage.extend_memcopy(
                        ArchetypeIndex(archetype),
                        values.as_ptr(),
                        values.len(),
                    );
                    values.set_len(0);
                }
            }

            fn read<T: Component + Copy>(storage: &Storage<T>, archetype: u32) -> Vec<T> {
                storage
                    .get(ArchetypeIndex(archetype))
                    .unwrap()
                    .into_iter()
                    .map(|x| *x)
                    .collect()
            }

            fn with_archetypes<T: Component>(count: u32) -> Storage<T> {
                let mut storage = Storage::<T>::default();
                for i in 0..count {
                    storage.insert_archetype(ArchetypeIndex(i), None);
                }
                storage
            }

            #[test]
            fn create_storage() {
                drop(Storage::<usize>::default());
            }

            #[test]
            fn create_zst_storage() {
                drop(Storage::<()>::default());
            }

            #[test]
            fn insert_archetype() {
                let mut storage = Storage::<usize>::default();
                storage.insert_archetype(ArchetypeIndex(0), Some(0));
            }

            #[test]
            fn insert_zst_archetype() {
                let mut storage = Storage::<()>::default();
                storage.insert_archetype(ArchetypeIndex(0), Some(0));
            }

            #[test]
            fn insert_components() {
                let mut storage = with_archetypes::<usize>(1);
                push(&mut storage, 0, vec![1, 2, 3]);

                let slice = unsafe { storage.get_mut(ArchetypeIndex(0)) }.unwrap();
                assert_eq!(collect(slice), [1usize, 2, 3]);
            }

            #[test]
            fn insert_zst_components() {
                let mut storage = with_archetypes::<()>(1);
                push(&mut storage, 0, vec![(), (), ()]);

                let slice = unsafe { storage.get_mut(ArchetypeIndex(0)) }.unwrap();
                assert_eq!(collect(slice), [(), (), ()]);
            }

            #[test]
            fn growing_keeps_the_contents() {
                let mut storage = with_archetypes::<usize>(1);
                let mut expected = Vec::new();
                for i in 0..100 {
                    push(&mut storage, 0, vec![i]);
                    expected.push(i);
                }
                assert_eq!(read(&storage, 0), expected);
            }

            #[test]
            fn ensure_capacity_keeps_the_contents_and_the_slice_table() {
                let mut storage = with_archetypes::<usize>(1);
                push(&mut storage, 0, vec![1, 2, 3]);
                storage.pack(0);

                storage.ensure_capacity(ArchetypeIndex(0), 100);
                assert_eq!(read(&storage, 0), [1, 2, 3]);

                push(&mut storage, 0, (4..104).collect());
                assert_eq!(read(&storage, 0), (1..104).collect::<Vec<_>>());
            }

            #[test]
            fn swap_remove_first() {
                let mut storage = with_archetypes::<usize>(1);
                push(&mut storage, 0, vec![1, 2, 3]);

                storage.swap_remove(ArchetypeIndex(0), ComponentIndex(0));
                assert_eq!(read(&storage, 0), [3, 2]);
            }

            #[test]
            fn swap_remove_last() {
                let mut storage = with_archetypes::<usize>(1);
                push(&mut storage, 0, vec![1, 2, 3]);

                storage.swap_remove(ArchetypeIndex(0), ComponentIndex(2));
                assert_eq!(read(&storage, 0), [1, 2]);
            }

            /// Fragmentation divides by `entity_len`,
            /// so an empty storage yields NaN (no archetypes: 0/0)
            /// or infinity (empty loose archetypes: 1/0).
            #[test]
            fn fragmentation_of_empty_storage_is_finite() {
                let no_archetypes = Storage::<usize>::default();
                assert!(no_archetypes.fragmentation().is_finite());

                let storage = with_archetypes::<usize>(1);
                assert!(storage.fragmentation().is_finite());
            }

            #[test]
            fn packing_keeps_the_contents_and_later_writes_work() {
                let mut storage = with_archetypes::<usize>(3);
                push(&mut storage, 0, vec![1, 2, 3]);
                push(&mut storage, 1, vec![10]);
                push(&mut storage, 2, vec![100, 200]);

                storage.pack(0);
                assert_eq!(read(&storage, 0), [1, 2, 3]);
                assert_eq!(read(&storage, 1), [10]);
                assert_eq!(read(&storage, 2), [100, 200]);

                push(&mut storage, 1, vec![11, 12, 13, 14]);
                storage.swap_remove(ArchetypeIndex(0), ComponentIndex(0));
                storage.pack(0);
                assert_eq!(read(&storage, 0), [3, 2]);
                assert_eq!(read(&storage, 1), [10, 11, 12, 13, 14]);
                assert_eq!(read(&storage, 2), [100, 200]);
            }

            #[test]
            fn transfer_archetype_into_an_empty_archetype() {
                let mut src = with_archetypes::<usize>(1);
                push(&mut src, 0, vec![1, 2, 3]);
                let mut dst = with_archetypes::<usize>(1);

                src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

                assert_eq!(read(&dst, 0), [1, 2, 3]);
                assert!(read(&src, 0).is_empty());
            }

            #[test]
            fn transfer_archetype_into_a_non_empty_archetype() {
                let mut src = with_archetypes::<usize>(1);
                push(&mut src, 0, vec![1, 2, 3]);
                src.pack(0);
                let mut dst = with_archetypes::<usize>(1);
                push(&mut dst, 0, vec![10]);

                src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

                assert_eq!(read(&dst, 0), [10, 1, 2, 3]);
                assert!(read(&src, 0).is_empty());
            }

            #[test]
            fn move_component_between_archetypes() {
                let mut storage = with_archetypes::<usize>(2);
                push(&mut storage, 0, vec![1, 2, 3]);
                push(&mut storage, 1, vec![10]);

                storage.move_component(ArchetypeIndex(0), ComponentIndex(0), ArchetypeIndex(1));

                assert_eq!(read(&storage, 0), [3, 2]);
                assert_eq!(read(&storage, 1), [10, 1]);
            }

            /// Every element is dropped exactly once, however it got removed or moved.
            #[test]
            fn every_element_is_dropped_exactly_once() {
                let drops = Arc::new(AtomicUsize::new(0));
                {
                    let mut storage = with_archetypes::<DropCounter>(2);
                    push(&mut storage, 0, make_elements(&drops, 4));
                    push(&mut storage, 1, make_elements(&drops, 2));
                    assert_eq!(drops.load(Ordering::SeqCst), 0);

                    storage.pack(0);
                    push(&mut storage, 0, make_elements(&drops, 3));
                    assert_eq!(drops.load(Ordering::SeqCst), 0);

                    storage.swap_remove(ArchetypeIndex(0), ComponentIndex(1));
                    assert_eq!(drops.load(Ordering::SeqCst), 1);

                    storage.move_component(ArchetypeIndex(1), ComponentIndex(0), ArchetypeIndex(0));
                    assert_eq!(drops.load(Ordering::SeqCst), 1);
                }
                assert_eq!(drops.load(Ordering::SeqCst), 9);
            }
        }
    };
}

#[cfg(test)]
pub(crate) use storage_tests;

/// Helpers shared by the tests of the storages.
#[cfg(test)]
mod test_support {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    /// Component that records how many times it has been dropped, via a per-test counter.
    ///
    /// `Component` requires `Send + Sync`, hence the atomic counter.
    pub struct DropCounter {
        _value: u64,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Builds `count` droppable elements.
    ///
    /// A test which memcopies them into a storage must then `set_len(0)` on the vec, or its drop
    /// would drop the elements a second time.
    pub fn make_elements(drops: &Arc<AtomicUsize>, count: usize) -> Vec<DropCounter> {
        (0..count as u64)
            .map(|i| {
                DropCounter {
                    _value: i,
                    drops: Arc::clone(drops),
                }
            })
            .collect()
    }
}
