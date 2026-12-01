//! A storage of variable-sized lists in CSR form, for a world which never removes entities.
//!
//! The component type is `Vec<V>`, as for the library's `ListStorage`, which this one is
//! specialised from. Where `ListStorage` keeps a `(start, len)` span per entity, so that removing
//! an entity can leave a hole, this keeps only **the offsets of the lists in one flat array**:
//!
//! ```text
//! lists     [1 2]  []  [3]  [4 5 6]
//! offsets   [0, 2, 2, 3, 6]            one more than there are entities, 4 bytes each
//! values    [1 2 3 4 5 6]
//! list(i) = values[offsets[i] .. offsets[i + 1]]
//! ```
//!
//! That is the compressed sparse row layout of graph libraries: half the bookkeeping of spans,
//! lists back to back in entity order, and `offsets` and `values` are plain slices which can be
//! handed to code which expects CSR.
//!
//! It only works because **nothing is ever removed**. Removing an entity from the middle would
//! shift every offset after it, or leave a hole which offsets cannot describe. So the storage
//! refuses: `swap_remove`, `move_component` and `transfer_component` panic. An
//! [`AppendWorld`](crate::world::AppendWorld) never calls them, and the panic is what you get from
//! a world which does. Moving a whole archetype is fine, as nothing is left behind.
//!
//! Like every storage which is not `Component::Storage`, queries cannot read it, and it has no
//! raw access: [`get_raw`](UnknownComponentStorage::get_raw) and
//! [`get_mut_raw`](UnknownComponentStorage::get_mut_raw) are `None`. Lists are read-only.
//!
//! This is written against the public `internals` traits only: it is what a user of the library
//! can write.

use legion::internals::storage::{
    archetype::ArchetypeIndex, list::ListValue, next_component_version, ComponentIndex,
    ComponentMeta, UnknownComponentStorage,
};

/// The lists of one archetype.
struct Column<V> {
    /// `offsets[i]..offsets[i + 1]` is where the list of entity `i` is in `values`. Starts as `[0]`.
    offsets: Vec<u32>,
    values: Vec<V>,
}

impl<V: ListValue> Column<V> {
    fn new() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    fn get(&self, index: usize) -> Option<&[V]> {
        let start = *self.offsets.get(index)? as usize;
        let end = *self.offsets.get(index + 1)? as usize;
        Some(&self.values[start..end])
    }

    fn push(&mut self, items: &[V]) {
        let end = u32::try_from(self.values.len() + items.len())
            .expect("too many values in one archetype");
        self.values.extend_from_slice(items);
        self.offsets.push(end);
    }
}

/// The lists of one archetype, as a reader sees them.
pub struct CsrSlice<'a, V> {
    column: &'a Column<V>,
}

impl<V> Clone for CsrSlice<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for CsrSlice<'_, V> {}

impl<'a, V: ListValue> CsrSlice<'a, V> {
    /// The number of entities, which is the number of lists.
    pub fn len(&self) -> usize {
        self.column.len()
    }

    /// Returns `true` if there is no entity.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The list of the entity at `index`.
    pub fn get(&self, index: usize) -> Option<&'a [V]> {
        self.column.get(index)
    }

    /// Iterates over the lists, in entity order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &'a [V]> + 'a {
        let column = self.column;
        column
            .offsets
            .windows(2)
            .map(|pair| &column.values[pair[0] as usize..pair[1] as usize])
    }

    /// The offsets of the lists: `len() + 1` of them, the first one `0` and the last one the
    /// length of [`values`](Self::values).
    pub fn offsets(&self) -> &'a [u32] {
        &self.column.offsets
    }

    /// The values of all the lists, one list after the other.
    pub fn values(&self) -> &'a [V] {
        &self.column.values
    }
}

/// Stores the lists of each archetype in CSR form. See the [module](self) docs.
pub struct CsrStorage<V: ListValue> {
    // Sparse indirection table
    index: Vec<usize>,
    // Ordered archetype versions: only appending entities changes them
    versions: Vec<u64>,
    // Ordered archetype columns
    columns: Vec<Column<V>>,
}

impl<V: ListValue> Default for CsrStorage<V> {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            versions: Vec::new(),
            columns: Vec::new(),
        }
    }
}

impl<V: ListValue> CsrStorage<V> {
    /// The lists of an archetype, or `None` if the storage does not have the archetype.
    pub fn get(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<CsrSlice<'_, V>> {
        let position = *self.index.get(archetype as usize)?;
        Some(CsrSlice {
            column: self.columns.get(position)?,
        })
    }

    /// The version of an archetype's lists: it changes when entities are appended.
    pub fn version(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<u64> {
        let position = *self.index.get(archetype as usize)?;
        self.versions.get(position).copied()
    }

    fn position(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> usize {
        self.index[archetype as usize]
    }
}

fn append_only() -> ! {
    panic!(
        "a CsrStorage is append-only: offsets cannot describe an entity which was removed from \
         the middle. Use the library's ListStorage where entities are removed"
    )
}

impl<V: ListValue> UnknownComponentStorage for CsrStorage<V> {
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

    /// Moves every list of an archetype to another storage's archetype. Nothing is left in a
    /// middle, so this is allowed: the source ends up empty.
    fn transfer_archetype(
        &mut self,
        src_archetype: ArchetypeIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        let dst = dst
            .downcast_mut::<Self>()
            .expect("the destination storage is not a CsrStorage of the same type");
        let src_position = self.position(src_archetype);
        let dst_position = dst.position(dst_archetype);

        let source = std::mem::replace(&mut self.columns[src_position], Column::new());
        let target = &mut dst.columns[dst_position];
        if target.len() == 0 {
            // fast path: the destination takes the arrays as they are
            *target = source;
        } else {
            // Offsets are rebased by appending list by list.
            for list in (CsrSlice { column: &source }).iter() {
                target.push(list);
            }
        }
        self.versions[src_position] = next_component_version();
        dst.versions[dst_position] = next_component_version();
    }

    fn transfer_component(
        &mut self,
        _: ArchetypeIndex,
        _: ComponentIndex,
        _: ArchetypeIndex,
        _: &mut dyn UnknownComponentStorage,
    ) {
        append_only()
    }

    fn move_component(&mut self, _: ArchetypeIndex, _: ComponentIndex, _: ArchetypeIndex) {
        append_only()
    }

    fn swap_remove(&mut self, _: ArchetypeIndex, _: ComponentIndex) {
        append_only()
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
        let column = &mut self.columns[position];
        column.offsets.reserve(count);
        // The trait's contract is a pointer to an array of the component type, so it is aligned.
        #[allow(clippy::cast_ptr_alignment)]
        let ptr = ptr.cast::<Vec<V>>();
        for i in 0..count {
            // Safety: the caller guarantees `count` valid vectors at `ptr`, which are ours now.
            // The values are copied out, and the vector drops, which frees its buffer.
            let items = unsafe { ptr.add(i).read() };
            column.push(&items);
        }
        self.versions[position] = next_component_version();
    }

    fn ensure_capacity(&mut self, archetype: ArchetypeIndex, space: usize) {
        let position = self.position(archetype);
        self.columns[position].offsets.reserve(space);
    }
}
