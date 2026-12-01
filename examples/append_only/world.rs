use std::{
    any::{Any, TypeId},
    collections::{HashMap, HashSet},
    hash::Hash,
    mem::ManuallyDrop,
};

#[cfg(feature = "strided")]
use legion::internals::storage::interleaved::InterleavedLayout;
use legion::internals::storage::{
    archetype::{Archetype, ArchetypeIndex, EntityLayout},
    component::{Component, ComponentTypeId},
    index::SearchIndex,
    list::{ListStorage, ListValue},
    spec::StorageSpec,
    split_enum::{EnumStorage, SplitEnum},
    ComponentStorage, Components, PackOptions, UnknownComponentStorage,
};

use crate::{
    csr::{CsrSlice, CsrStorage},
    id::AppendId,
    index::{Inserted, UniqueIndex},
};

/// A group of components inserted together as one entity. Implemented for tuples of up to six
/// components.
pub trait Bundle: Sized {
    /// Adds the bundle's component types to `layout`, each with the storage `choices` has for it,
    /// or `Component::Storage`.
    ///
    /// # Panics
    /// Panics if the bundle contains the same component type twice.
    fn register(layout: &mut EntityLayout, choices: &StorageChoices);

    /// Moves the bundle's components into the storages, at the end of `archetype`'s slices.
    fn write(self, components: &mut Components, archetype: ArchetypeIndex);

    /// Returns the bundle's component of type `T`, if it has one.
    fn find<T: 'static>(&self) -> Option<&T>;
}

/// The storage the world chose for each component type which does not use `Component::Storage`.
///
/// Chosen with [`AppendWorld::store_in`], [`AppendWorld::store_enum`] and
/// [`AppendWorld::interleave`], before the first entity with the component.
#[derive(Default)]
pub struct StorageChoices(HashMap<ComponentTypeId, StorageSpec>);

impl StorageChoices {
    /// Adds `T` to `layout`, in the storage chosen for it.
    fn register<T: Component>(&self, layout: &mut EntityLayout) {
        match self.0.get(&ComponentTypeId::of::<T>()) {
            // Safety: a choice is only made for the component type its storage stores.
            Some(spec) => unsafe {
                layout.register_component_with(ComponentTypeId::of::<T>(), spec.clone());
            },
            None => layout.register_component::<T>(),
        }
    }
}

/// Writes through the storage trait, so that it works for whichever storage the component is in.
fn write_one<T: Component>(components: &mut Components, archetype: ArchetypeIndex, value: T) {
    let storage = components
        .get_mut(ComponentTypeId::of::<T>())
        .expect("a component's storage is created together with its archetype");
    // The storage takes ownership of the bytes, so `value` must not be dropped here.
    let value = ManuallyDrop::new(value);
    // Safety: `value` is a valid `T`, and it is never used or dropped again. The storage is the
    // one the layout asked for, which stores `T`.
    unsafe { storage.extend_memcopy_raw(archetype, std::ptr::from_ref::<T>(&value).cast(), 1) };
}

macro_rules! impl_bundle {
    ($($t:ident),+) => {
        impl<$($t: Component),+> Bundle for ($($t,)+) {
            fn register(layout: &mut EntityLayout, choices: &StorageChoices) {
                $( choices.register::<$t>(layout); )+
            }

            #[allow(non_snake_case)]
            fn write(self, components: &mut Components, archetype: ArchetypeIndex) {
                let ($($t,)+) = self;
                $( write_one(components, archetype, $t); )+
            }

            #[allow(non_snake_case)]
            fn find<Wanted: 'static>(&self) -> Option<&Wanted> {
                let ($($t,)+) = self;
                $(
                    let any: &dyn Any = $t;
                    if let Some(found) = any.downcast_ref::<Wanted>() {
                        return Some(found);
                    }
                )+
                None
            }
        }
    };
}

impl_bundle!(A);
impl_bundle!(A, B);
impl_bundle!(A, B, C);
impl_bundle!(A, B, C, D);
impl_bundle!(A, B, C, D, E);
impl_bundle!(A, B, C, D, E, F);

/// A component that every entity of the world has, with a default value for entities that are
/// created without it. Type-erased so that the world can keep a list of them.
trait GlobalComponent {
    fn component_type(&self) -> ComponentTypeId;
    fn register(&self, layout: &mut EntityLayout);
    fn fill(&self, components: &mut Components, archetype: ArchetypeIndex, count: usize);
}

struct GlobalDefault<T>(T);

impl<T: Component + Clone> GlobalComponent for GlobalDefault<T> {
    fn component_type(&self) -> ComponentTypeId {
        ComponentTypeId::of::<T>()
    }

    fn register(&self, layout: &mut EntityLayout) {
        layout.register_component::<T>();
    }

    /// Appends `count` copies of the default to the end of `archetype`'s `T` slice.
    fn fill(&self, components: &mut Components, archetype: ArchetypeIndex, count: usize) {
        if count == 0 {
            return;
        }
        let storage = components
            .get_downcast_mut::<T>()
            .expect("a global component's storage exists");
        let mut values = vec![self.0.clone(); count];
        // Safety: `values` holds `count` valid elements. After the copy the storage owns them, so
        // the vector's length is zeroed to free its buffer without dropping them.
        unsafe {
            storage.extend_memcopy(archetype, values.as_ptr(), count);
            values.set_len(0);
        }
    }
}

/// Why a component could not be borrowed mutably.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutError {
    /// The entity does not exist or does not have the component.
    Missing,
    /// The component type was declared immutable with [`AppendWorld::freeze`].
    Immutable(ComponentTypeId),
}

/// What an index key function is allowed to see of the entity being inserted: its components,
/// but only those declared immutable with [`AppendWorld::freeze`].
///
/// This is what guarantees that a key never depends on data that can change later.
pub struct KeyView<'a, B> {
    bundle: &'a B,
    frozen: &'a HashSet<ComponentTypeId>,
}

impl<B: Bundle> KeyView<'_, B> {
    /// Returns the entity's component of type `T`.
    ///
    /// # Panics
    /// Panics if `T` has not been frozen, or if the entity does not have a `T`.
    pub fn get<T: Component>(&self) -> &T {
        let name = std::any::type_name::<T>();
        assert!(
            self.frozen.contains(&ComponentTypeId::of::<T>()),
            "the key reads `{name}`, which is not immutable: call `freeze::<{name}>()` first"
        );
        self.bundle
            .find::<T>()
            .unwrap_or_else(|| panic!("the key reads `{name}`, but the entity does not contain it"))
    }
}

/// A dense numbering of the entities of an [`AppendWorld`], valid while it is borrowed. See
/// [`AppendWorld::dense_index`].
pub struct DenseIndex<'w> {
    world: &'w AppendWorld,
    /// `bases[a]..bases[a + 1]` are the numbers of the entities of archetype `a`.
    bases: Vec<usize>,
}

impl DenseIndex<'_> {
    /// The number of entities.
    pub fn len(&self) -> usize {
        self.bases[self.bases.len() - 1]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of an entity, or `None` if the world has no such entity.
    pub fn number(&self, id: AppendId) -> Option<usize> {
        self.world
            .contains(id)
            .then(|| self.bases[id.archetype().0 as usize] + id.index())
    }

    /// The entity with a number, or `None` if it is `len()` or more.
    pub fn id(&self, number: usize) -> Option<AppendId> {
        if number >= self.len() {
            return None;
        }
        // The last base which is not after `number` starts the archetype it is in. (This world
        // makes an archetype when it gets its first entity, so none is empty. Were one to be,
        // its base would repeat, and the last of the repeats is the one with entities.)
        let archetype = self.bases.partition_point(|base| *base <= number) - 1;
        Some(AppendId::new(
            ArchetypeIndex(archetype as u32),
            number - self.bases[archetype],
        ))
    }
}

/// A minimal append-only world.
///
/// - **Entities are never removed or moved**, so an [`AppendId`] encodes the entity's location
///   and there is no location map.
/// - **Components can still be added, to everyone, at any time** with
///   [`add_global`](Self::add_global). That changes layouts but not IDs or positions.
/// - **Components that feed an index key are immutable**, see [`freeze`](Self::freeze).
///
/// Built from the `internals` building blocks:
/// - `Archetype<AppendId>`,
/// - `Components` (with `PackedStorage` underneath), and
/// - `SearchIndex`.
#[derive(Default)]
pub struct AppendWorld {
    components: Components,
    archetypes: Vec<Archetype<AppendId>>,
    /// Mirrors `archetypes`: position `i` holds the component types of archetype `i`.
    search: SearchIndex,
    globals: Vec<Box<dyn GlobalComponent>>,
    frozen: HashSet<ComponentTypeId>,
    choices: StorageChoices,
}

impl AppendWorld {
    /// The number of entities.
    pub fn len(&self) -> usize {
        self.archetypes.iter().map(|a| a.entities().len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of archetypes. Archetypes are never removed or merged, so this only grows.
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    pub fn contains(&self, id: AppendId) -> bool {
        self.archetypes
            .get(id.archetype().0 as usize)
            .is_some_and(|archetype| id.index() < archetype.entities().len())
    }

    /// All entity IDs, archetype by archetype.
    pub fn entities(&self) -> impl Iterator<Item = AppendId> + '_ {
        self.archetypes
            .iter()
            .flat_map(|archetype| archetype.entities().iter().copied())
    }

    /// A dense numbering of the entities, `0..len()`, for algorithms which want plain arrays
    /// indexed by entity, such as the in-degree of every node of a graph.
    ///
    /// An [`AppendId`] is not that number: it is a position inside *one archetype*, and entities
    /// of different archetypes share indexes. Numbering them all means putting the archetypes one
    /// after the other, and every entity added to an archetype shifts the ones after it. So the
    /// numbering borrows the world: it can be used for as long as no entity is inserted, which
    /// the borrow checker enforces, and not afterwards. IDs are what to keep.
    pub fn dense_index(&self) -> DenseIndex<'_> {
        let mut bases = Vec::with_capacity(self.archetypes.len() + 1);
        let mut total = 0;
        bases.push(0);
        for archetype in &self.archetypes {
            total += archetype.entities().len();
            bases.push(total);
        }
        DenseIndex { world: self, bases }
    }

    /// Declares component `T` immutable, for good.
    ///
    /// From now on [`get_mut`](Self::get_mut) and [`for_each`](Self::for_each) refuse to give out
    /// mutable access to it, and index keys may be derived from it (see [`KeyView`]). Reading is
    /// unaffected, and so is inserting new entities. Freezing twice is harmless; there is
    /// deliberately no way to undo it, since that would let an index go stale.
    pub fn freeze<T: Component>(&mut self) {
        self.frozen.insert(ComponentTypeId::of::<T>());
    }

    /// Keeps component `T` in a `S` instead of in `T::Storage`.
    ///
    /// Any storage of `T`s will do, such as `PlainStorage<T>`: one array per archetype which is
    /// never rearranged. Read it with [`get_in`](Self::get_in).
    ///
    /// # Panics
    /// Panics if an entity already has a `T`: a component type has one storage, for good.
    pub fn store_in<T: Component, S: ComponentStorage<T>>(&mut self) {
        self.choose(ComponentTypeId::of::<T>(), StorageSpec::of::<S>());
    }

    /// Keeps the enum `E` in an [`EnumStorage`], which stores the variants of a stable archetype
    /// in columns of their own once [`pack`](Self::pack) finds it worth it. Read it with
    /// [`get_enum`](Self::get_enum).
    ///
    /// # Panics
    /// Panics if an entity already has an `E`.
    pub fn store_enum<E: SplitEnum>(&mut self) {
        self.choose(
            ComponentTypeId::of::<E>(),
            StorageSpec::of::<EnumStorage<E>>(),
        );
    }

    /// Keeps the `Vec<V>` components in a [`ListStorage`]: the elements of every entity's vector
    /// are moved into one flat array per archetype, and are read-only from then on. The entity
    /// inserts a `Vec<V>`, and reads a `&[V]` with [`get_list`](Self::get_list).
    ///
    /// # Panics
    /// Panics if an entity already has a `Vec<V>`.
    pub fn store_list<V: ListValue>(&mut self) {
        self.choose(
            ComponentTypeId::of::<Vec<V>>(),
            StorageSpec::of::<ListStorage<V>>(),
        );
    }

    /// Keeps the `Vec<V>` components in a [`CsrStorage`]: the lists of an archetype are one flat
    /// array and `n + 1` offsets, as in a CSR graph. That only works because this world never
    /// removes entities. Read them with [`get_csr`](Self::get_csr) and [`csr`](Self::csr).
    ///
    /// # Panics
    /// Panics if an entity already has a `Vec<V>`, or if they are to be kept in another storage.
    pub fn store_csr<V: ListValue>(&mut self) {
        self.choose(
            ComponentTypeId::of::<Vec<V>>(),
            StorageSpec::of::<CsrStorage<V>>(),
        );
    }

    /// Keeps the component types of `group` together, in records with one slot for each. Read
    /// them with [`get_in`](Self::get_in) and `InterleavedStorage`.
    ///
    /// An archetype which has some of the types must have all of them, or writing to it panics.
    ///
    /// # Panics
    /// Panics if an entity already has one of the types, or the group has none.
    #[cfg(feature = "strided")]
    pub fn interleave(&mut self, group: InterleavedLayout) {
        let mut scratch = EntityLayout::new();
        group.register_in(&mut scratch);
        for (type_id, spec) in scratch
            .component_types()
            .iter()
            .zip(scratch.storage_specs())
        {
            self.choose(*type_id, spec.clone());
        }
    }

    fn choose(&mut self, type_id: ComponentTypeId, spec: StorageSpec) {
        if let Some(chosen) = self.choices.0.get(&type_id) {
            assert!(
                chosen.storage_name() == spec.storage_name(),
                "`{type_id}` is already to be kept in a `{}`, not in a `{}`",
                chosen.storage_name().unwrap_or("?"),
                spec.storage_name().unwrap_or("?"),
            );
        }
        assert!(
            !self
                .archetypes
                .iter()
                .any(|archetype| archetype.layout().has_component_by_id(type_id)),
            "`{type_id}` already has a storage: choose it before the first entity which has it"
        );
        assert!(
            !self
                .globals
                .iter()
                .any(|global| global.component_type() == type_id),
            "`{type_id}` is global, which keeps it in its ordinary storage"
        );
        self.choices.0.insert(type_id, spec);
    }

    /// Returns `true` if `T` has been frozen.
    pub fn is_frozen<T: Component>(&self) -> bool {
        self.frozen.contains(&ComponentTypeId::of::<T>())
    }

    /// Inserts an entity and returns its ID. Any global component the bundle does not contain is
    /// added with its default value.
    ///
    /// This is the insert for entities nobody looks up by anything but their ID, such as the nodes
    /// of a graph: the ID is the position, so there is no map from a key to it, and nothing is
    /// deduplicated. Use [`insert_unique`](Self::insert_unique) for entities with a key. Both can
    /// be used on one world, and an entity inserted here is in no index.
    pub fn insert<B: Bundle>(&mut self, bundle: B) -> AppendId {
        let mut layout = EntityLayout::new();
        B::register(&mut layout, &self.choices);

        // Globals the bundle does not provide are filled in with their default afterwards.
        let mut defaulted = Vec::new();
        for (i, global) in self.globals.iter().enumerate() {
            if !layout.has_component_by_id(global.component_type()) {
                global.register(&mut layout);
                defaulted.push(i);
            }
        }

        let archetype = self.archetype_for(layout);
        bundle.write(&mut self.components, archetype);
        for i in defaulted {
            self.globals[i].fill(&mut self.components, archetype, 1);
        }

        let slot = &mut self.archetypes[archetype];
        let id = AppendId::new(archetype, slot.entities().len());
        slot.push(id);
        id
    }

    /// Inserts an entity unless one with the same key already exists in `index`. This is the only
    /// way to add an entity to the world.
    ///
    /// Any global component (see [`add_global`](Self::add_global)) the bundle does not contain is
    /// added with its default value.
    ///
    /// `key` computes the key from a [`KeyView`] of the bundle, *before* anything is inserted, so
    /// a duplicate costs one hash lookup and the bundle is dropped. The key can read any subset
    /// of the bundle's components, which is what makes this structural deduplication, but only
    /// components declared immutable with [`freeze`](Self::freeze).
    ///
    /// # Panics
    /// Panics if `key` reads a component that is not frozen, or that the bundle does not contain.
    pub fn insert_unique<B: Bundle, K: Hash + Eq>(
        &mut self,
        index: &mut UniqueIndex<K>,
        bundle: B,
        key: impl FnOnce(KeyView<'_, B>) -> K,
    ) -> Inserted {
        let key = key(KeyView {
            bundle: &bundle,
            frozen: &self.frozen,
        });
        index.get_or_insert_with(key, || self.insert(bundle))
    }

    /// Adds component `T` to every entity, existing and future, without changing any ID.
    ///
    /// - Every existing entity gets a clone of `default`.
    /// - Entities inserted later get a clone of `default` too, unless their bundle contains a `T`
    ///   of its own.
    ///
    /// Each archetype keeps its index, and its entities keep their positions. Its layout is
    /// extended by rebuilding the `Archetype` (the type has no way to change a layout in place),
    /// which drops any event subscribers it had; this world has none.
    ///
    /// # Panics
    /// Panics, leaving the world untouched, if `T` is already global, or if any entity already has a `T`.
    /// Requiring that nobody has it yet is what keeps every layout unique.
    pub fn add_global<T: Component + Clone>(&mut self, default: T) {
        let type_id = ComponentTypeId::of::<T>();
        assert!(
            !self
                .globals
                .iter()
                .any(|global| global.component_type() == type_id),
            "component is already global"
        );
        assert!(
            !self.choices.0.contains_key(&type_id),
            "a component kept in a chosen storage cannot be global"
        );
        assert!(
            !self
                .archetypes
                .iter()
                .any(|archetype| archetype.layout().has_component::<T>()),
            "some entities already have this component, so it cannot be added to the whole world"
        );

        let global = GlobalDefault(default);
        self.components
            .get_or_insert_with(type_id, || Box::new(T::Storage::default()));

        for i in 0..self.archetypes.len() {
            let index = self.archetypes[i].index();
            let ids = self.archetypes[i].entities().to_vec();
            let mut layout = (**self.archetypes[i].layout()).clone();
            layout.register_component::<T>();

            let mut rebuilt = Archetype::new(index, layout);
            rebuilt.reserve(ids.len());
            for id in &ids {
                rebuilt.push(*id);
            }
            self.archetypes[i] = rebuilt;

            self.components
                .get_mut(type_id)
                .expect("storage was created above")
                .insert_archetype(index, None);
            global.fill(&mut self.components, index, ids.len());
        }

        self.search = SearchIndex::default();
        for archetype in &self.archetypes {
            self.search.push(archetype.layout().component_set());
        }
        self.globals.push(Box::new(global));
    }

    /// Returns the entity's `T`, if the entity exists and has one.
    pub fn get<T: Component>(&self, id: AppendId) -> Option<&T> {
        let storage = self.components.get_downcast::<T>()?;
        storage.get(id.archetype())?.into_get(id.index())
    }

    /// Returns the entity's `T`, kept in a `S`. See [`store_in`](Self::store_in).
    ///
    /// # Panics
    /// Panics if the world keeps `T` in a storage which is not a `S`.
    pub fn get_in<T: Component, S: ComponentStorage<T>>(&self, id: AppendId) -> Option<&T> {
        let storage = self.storage_as::<S>(ComponentTypeId::of::<T>())?;
        storage.get(id.archetype())?.into_get(id.index())
    }

    /// Returns the entity's list of `V`s, kept in CSR form. See [`store_csr`](Self::store_csr).
    ///
    /// # Panics
    /// Panics if the world keeps `Vec<V>` in another storage than a `CsrStorage`.
    pub fn get_csr<V: ListValue>(&self, id: AppendId) -> Option<&[V]> {
        self.csr(id.archetype())?.get(id.index())
    }

    /// The lists of an archetype, with their `offsets()` and `values()` as flat slices.
    ///
    /// # Panics
    /// As [`get_csr`](Self::get_csr).
    pub fn csr<V: ListValue>(&self, archetype: ArchetypeIndex) -> Option<CsrSlice<'_, V>> {
        self.storage_as::<CsrStorage<V>>(ComponentTypeId::of::<Vec<V>>())?
            .get(archetype)
    }

    /// Returns the entity's list of `V`s. See [`store_list`](Self::store_list).
    ///
    /// # Panics
    /// Panics if the world keeps `Vec<V>` in another storage than a `ListStorage`.
    pub fn get_list<V: ListValue>(&self, id: AppendId) -> Option<&[V]> {
        let storage = self.storage_as::<ListStorage<V>>(ComponentTypeId::of::<Vec<V>>())?;
        storage.get(id.archetype())?.get(id.index())
    }

    /// Returns a view of the entity's enum `E`. See [`store_enum`](Self::store_enum).
    ///
    /// # Panics
    /// Panics if the world keeps `E` in another storage than an `EnumStorage`.
    pub fn get_enum<E: SplitEnum>(&self, id: AppendId) -> Option<E::Ref<'_>> {
        let storage = self.storage_as::<EnumStorage<E>>(ComponentTypeId::of::<E>())?;
        storage.get(id.archetype())?.get(id.index())
    }

    /// Iterates over views of every `E` in the world with its entity's ID.
    ///
    /// # Panics
    /// As [`get_enum`](Self::get_enum).
    pub fn iter_enum<E: SplitEnum>(&self) -> impl Iterator<Item = (AppendId, E::Ref<'_>)> + '_ {
        let storage = self.storage_as::<EnumStorage<E>>(ComponentTypeId::of::<E>());
        self.archetypes.iter().flat_map(move |archetype| {
            let index = archetype.index();
            let elements = storage.and_then(|storage| storage.get(index));
            (0..elements.map_or(0, |elements| elements.len())).map(move |i| {
                let view = elements.and_then(|elements| elements.get(i));
                (
                    AppendId::new(index, i),
                    view.expect("the index is within the archetype"),
                )
            })
        })
    }

    /// Rearranges the storages which can be, such as splitting the enums of archetypes which have
    /// not been written for a while. Entity IDs and positions do not change.
    pub fn pack(&mut self, options: PackOptions) {
        self.components.pack(&options);
    }

    /// The world's storage of component `T`, as the type `S`, to use what only `S` has, such as
    /// an `EnumStorage`'s `buffer`.
    ///
    /// # Panics
    /// Panics if the storage of `T` is not a `S`.
    pub fn storage<T: Component, S: UnknownComponentStorage>(&self) -> Option<&S> {
        self.storage_as::<S>(ComponentTypeId::of::<T>())
    }

    /// The storage of a component type, if it has one, as the type `S`.
    fn storage_as<S: UnknownComponentStorage>(&self, type_id: ComponentTypeId) -> Option<&S> {
        let storage = self.components.get(type_id)?;
        Some(storage.downcast_ref::<S>().unwrap_or_else(|| {
            panic!(
                "component `{type_id}` is stored in a `{}`, not in a `{}`",
                storage.storage_name(),
                std::any::type_name::<S>()
            )
        }))
    }

    /// Returns the entity's `T` mutably.
    ///
    /// Fails with [`MutError::Immutable`] if `T` has been frozen, whether or not the entity
    /// exists, and with [`MutError::Missing`] if the entity does not exist or has no `T`.
    pub fn get_mut<T: Component>(&mut self, id: AppendId) -> Result<&mut T, MutError> {
        self.check_mutable::<T>()?;
        let storage = self
            .components
            .get_downcast::<T>()
            .ok_or(MutError::Missing)?;
        // Safety: `&mut self` gives exclusive access to every storage.
        unsafe { storage.get_mut(id.archetype()) }
            .ok_or(MutError::Missing)?
            .into_get_mut(id.index())
            .ok_or(MutError::Missing)
    }

    /// Iterates over every `T` in the world with its entity's ID.
    pub fn iter<T: Component>(&self) -> impl Iterator<Item = (AppendId, &T)> + '_ {
        let storage = self.components.get_downcast::<T>();
        self.archetypes.iter().flat_map(move |archetype| {
            let index = archetype.index();
            storage
                .and_then(|storage| storage.get(index))
                .into_iter()
                .flatten()
                .enumerate()
                .map(move |(i, value)| (AppendId::new(index, i), value))
        })
    }

    /// Calls `f` for every entity that has both an `A` and a `B`, reading the former and writing
    /// the latter. This is how a component added with [`add_global`](Self::add_global) gets its
    /// real values computed later.
    ///
    /// Fails with [`MutError::Immutable`], without calling `f`, if `B` has been frozen. `A` may
    /// be frozen: it is only read.
    ///
    /// # Panics
    /// Panics if `A` and `B` are the same type.
    pub fn for_each<A: Component, B: Component>(
        &mut self,
        mut f: impl FnMut(AppendId, &A, &mut B),
    ) -> Result<(), MutError> {
        assert_ne!(
            TypeId::of::<A>(),
            TypeId::of::<B>(),
            "cannot borrow the same component both shared and mutably"
        );
        self.check_mutable::<B>()?;
        let (Some(reads), Some(writes)) = (
            self.components.get_downcast::<A>(),
            self.components.get_downcast::<B>(),
        ) else {
            return Ok(());
        };

        for archetype in &self.archetypes {
            let index = archetype.index();
            // Safety: `&mut self` gives exclusive access, and `A != B` means the two storages
            // are different objects, so the shared and mutable slices cannot overlap.
            let (Some(a), Some(b)) = (reads.get(index), unsafe { writes.get_mut(index) }) else {
                continue;
            };
            for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
                f(AppendId::new(index, i), a, b);
            }
        }
        Ok(())
    }

    fn check_mutable<T: Component>(&self) -> Result<(), MutError> {
        let type_id = ComponentTypeId::of::<T>();
        if self.frozen.contains(&type_id) {
            Err(MutError::Immutable(type_id))
        } else {
            Ok(())
        }
    }

    /// Finds the archetype with exactly this layout, creating it if there is none.
    fn archetype_for(&mut self, layout: EntityLayout) -> ArchetypeIndex {
        if let Some(existing) = self.search.search(&layout).next() {
            return existing;
        }

        let index =
            ArchetypeIndex(u32::try_from(self.archetypes.len()).expect("too many archetypes"));
        self.search.push(layout.component_set());
        for (type_id, spec) in layout.component_types().iter().zip(layout.storage_specs()) {
            self.components
                .get_or_install(*type_id, spec)
                .insert_archetype(index, None);
        }
        self.archetypes.push(Archetype::new(index, layout));
        index
    }
}
