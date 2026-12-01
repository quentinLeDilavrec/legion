//! A component storage for variable-sized arrays of values, which are set when the entity is
//! inserted and are read-only after that.
//!
//! The component type is `Vec<V>`: that is what you give to an insert. The storage does not keep
//! the vectors. It moves their elements into **one flat array per archetype** and remembers where
//! each entity's elements are:
//!
//! ```text
//! as Vec<V>   entity 0 -> [a b c]     entity 1 -> []    entity 2 -> [d e]      3 heap blocks,
//!                                                                              24 bytes each
//! as a list   spans   [(0,3) (3,0) (3,2)]                  8 bytes per entity
//!             values  [a b c d e]                          one allocation, in entity order
//! ```
//!
//! No entity owns a heap allocation, a scan of the lists of an archetype reads one block of
//! memory front to back, and there is no capacity slack per entity. The cost is that a list is a
//! slice `&[V]` of the flat array, not something which can grow in place.
//!
//! # Why this forbids mutation
//!
//! The elements of a list are shared with their neighbours in one array, so there is no way to
//! give one entity a bigger or smaller list without moving the others. The storage therefore only
//! offers `&[V]`: [`get_mut_raw`](UnknownComponentStorage::get_mut_raw) returns `None`, there is
//! no mutable accessor, and a query cannot write the component (queries cannot read it either, as
//! for any storage which is not `Component::Storage`). Lists are set once, by an insert. This
//! module has no `unsafe` code besides reading the vectors an insert hands over.
//!
//! What can still change, and keeps every list as it was:
//!
//! - **Appending entities** adds spans and values at the end of the archetype's array.
//! - **Removing an entity** (`swap_remove`) moves the last span into its place. If its values
//!   were at the end of the array they are dropped from it. Otherwise they stay as a *hole*,
//!   which [`pack`](PackableStorage::pack) closes once the archetype has been left alone for a
//!   while, with the same epochs and thresholds as the other storages.
//!
//! # Limits
//!
//! - Values are `Copy` ([`ListValue`]): holes and compaction are plain copies, and nothing needs
//!   dropping. A list of strings does not fit; keep those in a plain storage.
//! - An archetype has at most `u32::MAX` values in total, which inserting more panics about.
//! - Queries cannot read it, and [`get_raw`](UnknownComponentStorage::get_raw) is `None`, so
//!   serialization cannot see it. Read it through [`ListStorage::get`].
//! - A world has one storage per component type, and the type here is `Vec<V>`: a world which has
//!   `Vec<V>` components in the default storage refuses this one, and says so.

use std::mem::{size_of, ManuallyDrop};

use super::{
    archetype::{ArchetypeIndex, EntityLayout},
    component::ComponentTypeId,
    next_component_version,
    spec::StorageSpec,
    ComponentIndex, ComponentMeta, Epoch, PackableStorage, UnknownComponentStorage,
};

/// The number of bytes in a cache line, the unit of the fragmentation estimate.
const CACHE_LINE: f32 = 64.0;

/// What a list holds: plain values, which can be copied freely.
pub trait ListValue: Copy + Send + Sync + 'static {}

impl<V: Copy + Send + Sync + 'static> ListValue for V {}

/// Registers component `Vec<V>` in `layout`, to be stored in a [`ListStorage<V>`].
///
/// A world has one storage per component type, so this only works if the world has no `Vec<V>`
/// in another storage. Otherwise it panics when it makes the archetype, naming both.
pub fn register_in<V: ListValue>(layout: &mut EntityLayout) {
    // Safety: a `ListStorage<V>` stores `Vec<V>`s.
    unsafe {
        layout.register_component_with(
            ComponentTypeId::of::<Vec<V>>(),
            StorageSpec::of::<ListStorage<V>>(),
        );
    }
}

/// Where the values of one list are in the array of their archetype.
#[derive(Clone, Copy, Debug)]
struct Span {
    start: u32,
    len: u32,
}

impl Span {
    fn range(self) -> std::ops::Range<usize> {
        self.start as usize..self.start as usize + self.len as usize
    }
}

/// The lists of one archetype: a span per entity, and the array they are spans of.
struct Column<V> {
    spans: Vec<Span>,
    values: Vec<V>,
    /// How many of `values` no span covers any more. `values.len() - garbage` are live.
    garbage: usize,
    last_written: Epoch,
}

impl<V: ListValue> Column<V> {
    fn new() -> Self {
        Self {
            spans: Vec::new(),
            values: Vec::new(),
            garbage: 0,
            last_written: 0,
        }
    }

    fn get(&self, index: usize) -> Option<&[V]> {
        Some(&self.values[self.spans.get(index)?.range()])
    }

    fn push(&mut self, epoch: Epoch, items: &[V]) {
        let end = self.values.len() + items.len();
        let end = u32::try_from(end).expect("too many values in one archetype");
        self.spans.push(Span {
            start: end - items.len() as u32,
            len: items.len() as u32,
        });
        self.values.extend_from_slice(items);
        self.last_written = epoch;
    }

    /// Forgets the list of the entity at `index`, and moves the last entity into its place.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    fn remove(&mut self, epoch: Epoch, index: usize) {
        let span = self.spans.swap_remove(index);
        if span.range().end == self.values.len() {
            // Nothing is after it: the array just gets shorter.
            self.values.truncate(span.start as usize);
        } else {
            self.garbage += span.len as usize;
        }
        self.last_written = epoch;
    }

    /// Like [`remove`](Self::remove), and returns the list.
    fn take(&mut self, epoch: Epoch, index: usize) -> Vec<V> {
        let items = self.get(index).expect("index out of bounds").to_vec();
        self.remove(epoch, index);
        items
    }

    /// Closes the holes, keeping the lists in entity order. Returns the number of values moved.
    fn compact(&mut self) -> usize {
        if self.garbage == 0 {
            return 0;
        }
        let live = self.values.len() - self.garbage;
        let mut values = Vec::with_capacity(live);
        for span in &mut self.spans {
            let items = &self.values[span.range()];
            span.start = values.len() as u32;
            values.extend_from_slice(items);
        }
        debug_assert_eq!(values.len(), live);
        self.values = values;
        self.garbage = 0;
        live
    }
}

/// The lists of one archetype, as a reader sees them.
pub struct ListSlice<'a, V> {
    column: &'a Column<V>,
}

impl<V> Clone for ListSlice<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for ListSlice<'_, V> {}

impl<'a, V: ListValue> ListSlice<'a, V> {
    /// The number of entities, which is the number of lists.
    pub fn len(&self) -> usize {
        self.column.spans.len()
    }

    /// Returns `true` if there is no entity.
    pub fn is_empty(&self) -> bool {
        self.column.spans.is_empty()
    }

    /// The list of the entity at `index`.
    pub fn get(&self, index: usize) -> Option<&'a [V]> {
        self.column.get(index)
    }

    /// Iterates over the lists, in entity order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &'a [V]> + 'a {
        let column = self.column;
        column.spans.iter().map(|span| &column.values[span.range()])
    }

    /// The number of values in all the lists.
    pub fn total_values(&self) -> usize {
        self.column.values.len() - self.column.garbage
    }

    /// Returns `true` if the array has no holes: the lists are back to back, in entity order, and
    /// are the whole of [`values`](Self::values).
    pub fn is_compact(&self) -> bool {
        self.column.garbage == 0
    }

    /// The array the lists are in, which has the lists of all the entities one after the other
    /// if the archetype [is compact](Self::is_compact).
    pub fn values(&self) -> &'a [V] {
        &self.column.values
    }
}

/// Stores the lists of each archetype. See the [module](self) docs.
pub struct ListStorage<V: ListValue> {
    // Sparse indirection table
    index: Vec<usize>,
    // The total number of components stored
    entity_len: usize,
    // The current epoch
    epoch: Epoch,
    // Ordered archetype versions. Only structural changes bump them: lists cannot be mutated.
    versions: Vec<u64>,
    // Ordered archetype columns
    columns: Vec<Column<V>>,
}

impl<V: ListValue> Default for ListStorage<V> {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            entity_len: 0,
            epoch: 0,
            versions: Vec::new(),
            columns: Vec::new(),
        }
    }
}

impl<V: ListValue> ListStorage<V> {
    /// The lists of an archetype, or `None` if the storage does not have the archetype.
    pub fn get(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<ListSlice<'_, V>> {
        let position = *self.index.get(archetype as usize)?;
        Some(ListSlice {
            column: self.columns.get(position)?,
        })
    }

    /// The version of an archetype's lists: it changes whenever entities are added or removed.
    pub fn version(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<u64> {
        let position = *self.index.get(archetype as usize)?;
        self.versions.get(position).copied()
    }

    fn position(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> usize {
        self.index[archetype as usize]
    }
}

impl<V: ListValue> UnknownComponentStorage for ListStorage<V> {
    fn as_packable(&mut self) -> Option<&mut dyn PackableStorage> {
        Some(self)
    }

    fn insert_archetype(&mut self, archetype: ArchetypeIndex, index: Option<usize>) {
        let index = index.unwrap_or(self.columns.len());
        let arch_index = archetype.0 as usize;

        self.versions.insert(index, 0);
        self.columns.insert(index, Column::new());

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
        let dst = dst
            .downcast_mut::<Self>()
            .expect("the destination storage is not a ListStorage of the same type");
        let src_position = self.position(src_archetype);
        let dst_position = dst.position(dst_archetype);

        let count = self.columns[src_position].spans.len();
        self.entity_len -= count;
        dst.entity_len += count;

        let epoch = dst.epoch;
        if dst.columns[dst_position].spans.is_empty() {
            // fast path: the destination takes the arrays as they are
            std::mem::swap(
                &mut self.columns[src_position],
                &mut dst.columns[dst_position],
            );
            dst.columns[dst_position].last_written = epoch;
        } else {
            let source = std::mem::replace(&mut self.columns[src_position], Column::new());
            let target = &mut dst.columns[dst_position];
            for span in &source.spans {
                target.push(epoch, &source.values[span.range()]);
            }
        }
        self.versions[src_position] = next_component_version();
        dst.versions[dst_position] = next_component_version();
    }

    fn transfer_component(
        &mut self,
        src_archetype: ArchetypeIndex,
        src_component: ComponentIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        let position = self.position(src_archetype);
        let items = self.columns[position].take(self.epoch, src_component.0);
        self.versions[position] = next_component_version();
        self.entity_len -= 1;

        // The destination reads the vector and frees it.
        let items = ManuallyDrop::new(items);
        // Safety: `items` is a valid `Vec<V>` which is moved into `dst` and not used again.
        unsafe {
            dst.extend_memcopy_raw(
                dst_archetype,
                std::ptr::from_ref::<Vec<V>>(&items).cast::<u8>(),
                1,
            )
        };
    }

    fn move_component(
        &mut self,
        source: ArchetypeIndex,
        index: ComponentIndex,
        dst: ArchetypeIndex,
    ) {
        let src_position = self.position(source);
        let dst_position = self.position(dst);
        let epoch = self.epoch;

        let items = self.columns[src_position].take(epoch, index.0);
        self.columns[dst_position].push(epoch, &items);
        self.versions[src_position] = next_component_version();
        self.versions[dst_position] = next_component_version();
    }

    fn swap_remove(&mut self, archetype: ArchetypeIndex, index: ComponentIndex) {
        let position = self.position(archetype);
        self.columns[position].remove(self.epoch, index.0);
        self.versions[position] = next_component_version();
        self.entity_len -= 1;
    }

    fn element_vtable(&self) -> ComponentMeta {
        ComponentMeta::of::<Vec<V>>()
    }

    /// Always `None`: the lists are not an array of `Vec<V>`.
    fn get_raw(&self, _: ArchetypeIndex) -> Option<(*const u8, usize)> {
        None
    }

    /// Always `None`: lists are read-only.
    unsafe fn get_mut_raw(&self, _: ArchetypeIndex) -> Option<(*mut u8, usize)> {
        None
    }

    unsafe fn extend_memcopy_raw(
        &mut self,
        archetype: ArchetypeIndex,
        ptr: *const u8,
        count: usize,
    ) {
        let position = self.position(archetype);
        let epoch = self.epoch;
        let column = &mut self.columns[position];
        column.spans.reserve(count);
        // The trait's contract is a pointer to an array of the component type, so it is aligned.
        #[allow(clippy::cast_ptr_alignment)]
        let ptr = ptr.cast::<Vec<V>>();
        for i in 0..count {
            // Safety: the caller guarantees `count` valid vectors at `ptr`, which are ours now.
            // The elements are copied out, and the vector drops, which frees its buffer.
            let items = unsafe { ptr.add(i).read() };
            column.push(epoch, &items);
        }
        self.entity_len += count;
        self.versions[position] = next_component_version();
    }

    fn ensure_capacity(&mut self, archetype: ArchetypeIndex, space: usize) {
        let position = self.position(archetype);
        self.columns[position].spans.reserve(space);
    }
}

impl<V: ListValue> PackableStorage for ListStorage<V> {
    fn increment_epoch(&mut self) {
        self.epoch += 1;
    }

    /// Closes the holes of the archetypes which were not written since `age_threshold` epochs.
    fn pack(&mut self, age_threshold: Epoch) -> usize {
        let epoch_threshold = self.epoch.saturating_sub(age_threshold);
        self.columns
            .iter_mut()
            .filter(|column| column.last_written <= epoch_threshold)
            .map(Column::compact)
            .sum()
    }

    /// The cache lines of holes per entity, which closing them would save.
    fn fragmentation(&self) -> f32 {
        if self.entity_len == 0 {
            return 0.0;
        }
        let wasted: usize = self
            .columns
            .iter()
            .map(|column| column.garbage * size_of::<V>())
            .sum();
        wasted as f32 / CACHE_LINE / self.entity_len as f32
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::internals::storage::{component::ComponentTypeId, Components, PackOptions};

    fn storage(archetypes: u32) -> ListStorage<u32> {
        let mut storage = ListStorage::default();
        for i in 0..archetypes {
            storage.insert_archetype(ArchetypeIndex(i), None);
        }
        storage
    }

    fn push<V: ListValue>(storage: &mut ListStorage<V>, archetype: u32, mut lists: Vec<Vec<V>>) {
        // The storage takes the vectors, so the outer vec only frees its own buffer.
        unsafe {
            storage.extend_memcopy_raw(
                ArchetypeIndex(archetype),
                lists.as_ptr().cast::<u8>(),
                lists.len(),
            );
            lists.set_len(0);
        }
    }

    fn read<V: ListValue>(storage: &ListStorage<V>, archetype: u32) -> Vec<Vec<V>> {
        storage
            .get(ArchetypeIndex(archetype))
            .unwrap()
            .iter()
            .map(<[V]>::to_vec)
            .collect()
    }

    /// `count` lists of lengths 0, 1, 2, 3, 0, 1, ...
    fn lists(count: u32) -> Vec<Vec<u32>> {
        (0..count)
            .map(|i| (0..i % 4).map(|k| i * 10 + k).collect())
            .collect()
    }

    /// A small deterministic generator, so that the tests need no dependency.
    fn lcg(state: &mut u64) -> usize {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as usize
    }

    #[test]
    fn lists_of_every_length_read_back() {
        let mut storage = storage(1);
        let expected = lists(25);
        push(&mut storage, 0, expected.clone());

        assert_eq!(read(&storage, 0), expected);
        let slice = storage.get(ArchetypeIndex(0)).unwrap();
        assert_eq!(slice.len(), 25);
        assert!(slice.get(25).is_none());
        assert_eq!(slice.get(3), Some(&[30, 31, 32][..]));
        assert_eq!(slice.get(4), Some(&[][..]));
    }

    #[test]
    fn the_values_are_one_array_in_entity_order() {
        let mut storage = storage(1);
        push(&mut storage, 0, vec![vec![1, 2, 3], vec![], vec![4, 5]]);

        let slice = storage.get(ArchetypeIndex(0)).unwrap();
        assert!(slice.is_compact());
        assert_eq!(slice.values(), [1, 2, 3, 4, 5]);
        assert_eq!(slice.total_values(), 5);
    }

    #[test]
    fn appending_to_an_archetype_keeps_what_is_there() {
        let mut storage = storage(1);
        let mut expected = lists(10);
        push(&mut storage, 0, expected.clone());
        let more = lists(7);
        push(&mut storage, 0, more.clone());
        expected.extend(more);

        assert_eq!(read(&storage, 0), expected);
    }

    #[test]
    fn zero_sized_values_work() {
        let mut storage = ListStorage::<()>::default();
        storage.insert_archetype(ArchetypeIndex(0), None);
        push(&mut storage, 0, vec![vec![(), ()], vec![], vec![()]]);
        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));

        assert_eq!(read(&storage, 0), [vec![()], vec![]]);
        assert_eq!(storage.fragmentation(), 0.0);
    }

    // ---- Lists are read-only ----

    #[test]
    fn there_is_no_raw_access_to_the_lists() {
        let mut storage = storage(1);
        push(&mut storage, 0, lists(5));

        assert!(storage.get_raw(ArchetypeIndex(0)).is_none());
        assert!(unsafe { storage.get_mut_raw(ArchetypeIndex(0)) }.is_none());
    }

    /// Reading never changes a version: only adding and removing entities does.
    #[test]
    fn versions_change_with_structure_only() {
        let mut storage = storage(1);
        let start = storage.version(ArchetypeIndex(0)).unwrap();
        push(&mut storage, 0, lists(5));
        let added = storage.version(ArchetypeIndex(0)).unwrap();
        assert!(added > start);

        drop(read(&storage, 0));
        assert!(!storage.get(ArchetypeIndex(0)).unwrap().values().is_empty());
        assert_eq!(storage.version(ArchetypeIndex(0)), Some(added));

        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));
        assert!(storage.version(ArchetypeIndex(0)).unwrap() > added);
    }

    // ---- Removal and holes ----

    #[test]
    fn swap_remove_matches_a_vec() {
        let mut storage = storage(1);
        let mut model = lists(120);
        push(&mut storage, 0, model.clone());

        let mut state = 7;
        while model.len() > 10 {
            let index = lcg(&mut state) % model.len();
            model.swap_remove(index);
            storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(index));
            assert_eq!(read(&storage, 0), model, "after removing {index}");
        }
    }

    #[test]
    fn removing_the_last_list_leaves_no_hole() {
        let mut storage = storage(1);
        push(&mut storage, 0, vec![vec![1, 2], vec![3], vec![4, 5, 6]]);

        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(2));

        let slice = storage.get(ArchetypeIndex(0)).unwrap();
        assert!(slice.is_compact());
        assert_eq!(slice.values(), [1, 2, 3]);
    }

    #[test]
    fn removing_a_list_in_the_middle_leaves_a_hole() {
        let mut storage = storage(1);
        push(&mut storage, 0, vec![vec![1, 2], vec![3], vec![4, 5, 6]]);

        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));

        let slice = storage.get(ArchetypeIndex(0)).unwrap();
        assert!(!slice.is_compact());
        assert_eq!(slice.total_values(), 4);
        assert_eq!(slice.values().len(), 6);
        assert_eq!(read(&storage, 0), [vec![4, 5, 6], vec![3]]);
    }

    // ---- Packing ----

    #[test]
    fn packing_closes_the_holes_and_keeps_the_lists() {
        let mut storage = storage(1);
        let mut model = lists(60);
        push(&mut storage, 0, model.clone());
        for index in [0, 10, 3, 25, 1] {
            model.swap_remove(index);
            storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(index));
        }
        assert!(!storage.get(ArchetypeIndex(0)).unwrap().is_compact());

        let moved = storage.pack(0);

        let slice = storage.get(ArchetypeIndex(0)).unwrap();
        assert!(slice.is_compact());
        assert_eq!(moved, slice.total_values());
        assert_eq!(read(&storage, 0), model);
        assert_eq!(
            slice.values(),
            model.concat(),
            "compaction keeps the lists in entity order"
        );
    }

    #[test]
    fn packing_an_archetype_without_holes_moves_nothing() {
        let mut storage = storage(1);
        push(&mut storage, 0, lists(20));
        assert_eq!(storage.pack(0), 0);
    }

    #[test]
    fn an_archetype_written_recently_is_left_alone() {
        let mut storage = storage(2);
        push(&mut storage, 0, lists(20));
        push(&mut storage, 1, lists(20));
        // Lists in the middle, so that they leave holes.
        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(1));
        storage.swap_remove(ArchetypeIndex(1), ComponentIndex::new(1));
        for _ in 0..5 {
            storage.increment_epoch();
        }
        // Written in epoch 5: only archetype 0 is older than 3 epochs.
        storage.swap_remove(ArchetypeIndex(1), ComponentIndex::new(2));

        storage.pack(3);

        assert!(storage.get(ArchetypeIndex(0)).unwrap().is_compact());
        assert!(!storage.get(ArchetypeIndex(1)).unwrap().is_compact());
    }

    #[test]
    fn fragmentation_is_the_cache_lines_of_holes_per_entity() {
        let mut storage = storage(1);
        assert_eq!(storage.fragmentation(), 0.0);

        // 32 lists of 8 values: 1024 bytes. Removing the first leaves a hole of 32 bytes.
        push(&mut storage, 0, vec![vec![0u32; 8]; 32]);
        assert_eq!(storage.fragmentation(), 0.0);
        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));
        assert_eq!(storage.fragmentation(), 32.0 / 64.0 / 31.0);

        storage.pack(0);
        assert_eq!(storage.fragmentation(), 0.0);
    }

    /// `Components::pack` drives the compaction, through `as_packable`.
    #[test]
    fn components_pack_closes_holes_through_the_storage_traits() {
        let mut components = Components::default();
        let type_id = ComponentTypeId::of::<Vec<u32>>();
        let storage =
            components.get_or_insert_with(type_id, || Box::new(ListStorage::<u32>::default()));
        storage.insert_archetype(ArchetypeIndex(0), None);
        let mut values = vec![vec![0u32; 16]; 100];
        unsafe {
            storage.extend_memcopy_raw(
                ArchetypeIndex(0),
                values.as_ptr().cast::<u8>(),
                values.len(),
            );
            values.set_len(0);
        }
        for _ in 0..50 {
            storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));
        }

        components.pack(&PackOptions::force());

        let storage = components
            .get(type_id)
            .unwrap()
            .downcast_ref::<ListStorage<u32>>()
            .unwrap();
        assert!(storage.get(ArchetypeIndex(0)).unwrap().is_compact());
    }

    // ---- Transfers ----

    #[test]
    fn transfer_into_an_empty_archetype_keeps_the_arrays() {
        let mut src = storage(1);
        let mut dst = storage(1);
        let expected = lists(30);
        push(&mut src, 0, expected.clone());

        src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

        assert_eq!(read(&dst, 0), expected);
        assert!(read(&src, 0).is_empty());
    }

    #[test]
    fn transfer_into_a_non_empty_archetype_appends_in_order() {
        let mut src = storage(1);
        let mut dst = storage(1);
        let moved = lists(12);
        let resident = vec![vec![100, 101], vec![]];
        push(&mut src, 0, moved.clone());
        push(&mut dst, 0, resident.clone());

        src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

        let expected: Vec<_> = resident.iter().chain(&moved).cloned().collect();
        assert_eq!(read(&dst, 0), expected);
        assert!(read(&src, 0).is_empty());
    }

    #[test]
    fn move_and_transfer_a_single_list() {
        let mut storage = storage(2);
        push(&mut storage, 0, vec![vec![1, 2], vec![3], vec![4, 5, 6]]);
        push(&mut storage, 1, vec![vec![9]]);

        storage.move_component(ArchetypeIndex(0), ComponentIndex::new(0), ArchetypeIndex(1));
        assert_eq!(read(&storage, 0), [vec![4, 5, 6], vec![3]]);
        assert_eq!(read(&storage, 1), [vec![9], vec![1, 2]]);

        let mut other = ListStorage::<u32>::default();
        other.insert_archetype(ArchetypeIndex(0), None);
        storage.transfer_component(
            ArchetypeIndex(0),
            ComponentIndex::new(1),
            ArchetypeIndex(0),
            &mut other,
        );
        assert_eq!(read(&other, 0), [vec![3]]);
        assert_eq!(read(&storage, 0), [vec![4, 5, 6]]);
    }

    #[test]
    fn ensure_capacity_changes_nothing_visible() {
        let mut storage = storage(1);
        push(&mut storage, 0, lists(5));
        storage.ensure_capacity(ArchetypeIndex(0), 1000);
        assert_eq!(read(&storage, 0), lists(5));
    }

    #[test]
    fn archetypes_inserted_out_of_order_keep_their_own_lists() {
        let mut storage = ListStorage::<u32>::default();
        storage.insert_archetype(ArchetypeIndex(2), None);
        storage.insert_archetype(ArchetypeIndex(0), Some(0));
        storage.insert_archetype(ArchetypeIndex(1), Some(1));
        push(&mut storage, 0, vec![vec![0]]);
        push(&mut storage, 1, vec![vec![1, 1]]);
        push(&mut storage, 2, vec![vec![2, 2, 2]]);

        assert_eq!(read(&storage, 0), [vec![0]]);
        assert_eq!(read(&storage, 1), [vec![1, 1]]);
        assert_eq!(read(&storage, 2), [vec![2, 2, 2]]);
    }
}
