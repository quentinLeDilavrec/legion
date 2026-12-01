//! A world with components kept in storages other than `Component::Storage`, chosen by the source
//! of the insert through `EntityLayout` storage specs, and the checks which make the mistakes
//! this allows fail loudly.
//!
//! The three layouts are a plain array (`PlainStorage`), an enum split by variant (`EnumStorage`),
//! and several component types interleaved into records (`InterleavedLayout`, with `strided`).
//! Queries cannot read them: they only know `Component::Storage`. The tests read through the
//! world's `Components`, and check that a query says so instead of finding nothing.

use std::{
    marker::PhantomData,
    mem::ManuallyDrop,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
};

use legion::{
    internals::{
        entity::{Entity, EntityLocation},
        insert::{ArchetypeSource, ArchetypeWriter, ComponentSource, IntoComponentSource},
        query::filter::filter_fns::any,
        storage::{
            archetype::{ArchetypeIndex, EntityLayout},
            component::ComponentTypeId,
            list::{self, ListStorage},
            packed::PlainStorage,
            spec::StorageSpec,
            split_enum::EnumStorage,
            ComponentStorage, Components, PackOptions, UnknownComponentStorage,
        },
    },
    query::IntoQuery,
    world::EntityStore,
    World,
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Tag(u32);

// Only the interleaved tests use these, and they need `strided`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[cfg_attr(not(feature = "strided"), allow(dead_code))]
struct Pos {
    x: f32,
    y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[cfg_attr(not(feature = "strided"), allow(dead_code))]
struct Vel {
    dx: f32,
    dy: f32,
}

legion::split_enum! {
    #[derive(Clone, Debug, PartialEq)]
    enum Children {
        Leaf,
        One(u64),
        Few { first: u64, len: u8 },
        Many([u64; 16]),
    }
}

// ---- Sources: what a user writes to choose a storage ----

/// Inserts one `T` per item, in the storage `register` asks for.
struct Stored<T, I> {
    register: fn(&mut EntityLayout),
    iter: I,
    _marker: PhantomData<fn() -> T>,
}

fn stored<T, I: IntoIterator<Item = T>>(
    register: fn(&mut EntityLayout),
    items: I,
) -> Stored<T, I::IntoIter> {
    Stored {
        register,
        iter: items.into_iter(),
        _marker: PhantomData,
    }
}

impl<T: legion::internals::storage::component::Component, I: Iterator<Item = T>> ArchetypeSource
    for Stored<T, I>
{
    type Filter = EntityLayout;

    fn filter(&self) -> EntityLayout {
        self.layout_now()
    }

    fn layout(&mut self) -> EntityLayout {
        self.layout_now()
    }

    fn chooses_storages(&self) -> bool {
        true
    }
}

impl<T, I> Stored<T, I> {
    fn layout_now(&self) -> EntityLayout {
        let mut layout = EntityLayout::new();
        (self.register)(&mut layout);
        layout
    }
}

impl<T: legion::internals::storage::component::Component, I: Iterator<Item = T>> ComponentSource
    for Stored<T, I>
{
    fn push_components<'a>(
        &mut self,
        writer: &mut ArchetypeWriter<'a>,
        mut entities: impl Iterator<Item = Entity>,
    ) {
        let mut target = writer.claim_components_unknown(ComponentTypeId::of::<T>());
        for value in &mut self.iter {
            writer.push(entities.next().unwrap());
            // The storage owns the bytes now.
            let value = ManuallyDrop::new(value);
            // Safety: `value` is a valid `T`, never used or dropped again.
            unsafe { target.extend_memcopy_raw(std::ptr::from_ref::<T>(&value).cast(), 1) };
        }
    }
}

impl<T: legion::internals::storage::component::Component, I: Iterator<Item = T>> IntoComponentSource
    for Stored<T, I>
{
    type Source = Self;

    fn into(self) -> Self {
        self
    }
}

fn register_plain_tag(layout: &mut EntityLayout) {
    layout.register_component_in::<Tag, PlainStorage<Tag>>();
}

fn register_split_children(layout: &mut EntityLayout) {
    // Safety: an `EnumStorage<Children>` stores `Children`.
    unsafe {
        layout.register_component_with(
            ComponentTypeId::of::<Children>(),
            StorageSpec::of::<EnumStorage<Children>>(),
        );
    }
}

fn nodes(count: usize) -> Vec<Children> {
    (0..count as u64)
        .map(|i| {
            match i % 8 {
                0..=4 => Children::Leaf,
                5 => Children::One(i),
                6 => {
                    Children::Few {
                        first: i,
                        len: (i % 7) as u8,
                    }
                }
                _ => Children::Many([i; 16]),
            }
        })
        .collect()
}

fn to_owned(view: ChildrenRef<'_>) -> Children {
    match view {
        ChildrenRef::Leaf => Children::Leaf,
        ChildrenRef::One(child) => Children::One(*child),
        ChildrenRef::Few { first, len } => {
            Children::Few {
                first: *first,
                len: *len,
            }
        }
        ChildrenRef::Many(children) => Children::Many(*children),
    }
}

fn location(world: &World, entity: Entity) -> EntityLocation {
    world.entry_ref(entity).unwrap().location()
}

fn storage_of<S: UnknownComponentStorage>(world: &World, type_id: ComponentTypeId) -> &S {
    world
        .components()
        .get(type_id)
        .expect("the world has a storage for the component")
        .downcast_ref::<S>()
        .expect("the storage is of the type the source chose")
}

// ---- A plain array ----

#[test]
fn a_source_can_put_a_component_in_a_plain_storage() {
    let mut world = World::default();
    let entities = world
        .extend(stored(register_plain_tag, (0..100).map(Tag)))
        .to_vec();
    assert_eq!(world.len(), 100);

    let storage = storage_of::<PlainStorage<Tag>>(&world, ComponentTypeId::of::<Tag>());
    let location = location(&world, entities[42]);
    let tags = storage.get(location.archetype()).unwrap();
    assert_eq!(tags[location.component()], Tag(42));
    assert_eq!(tags.len(), 100);
}

#[test]
fn inserting_again_with_the_same_choice_accumulates() {
    let mut world = World::default();
    world.extend(stored(register_plain_tag, (0..10).map(Tag)));
    world.extend(stored(register_plain_tag, (10..25).map(Tag)));

    let storage = storage_of::<PlainStorage<Tag>>(&world, ComponentTypeId::of::<Tag>());
    let values: Vec<_> = storage
        .get(ArchetypeIndex(0))
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(values, (0..25).map(Tag).collect::<Vec<_>>());
}

#[test]
fn removing_entities_goes_through_the_chosen_storage() {
    let mut world = World::default();
    let entities = world
        .extend(stored(register_plain_tag, (0..10).map(Tag)))
        .to_vec();

    assert!(world.remove(entities[0]));
    assert!(world.remove(entities[5]));

    let storage = storage_of::<PlainStorage<Tag>>(&world, ComponentTypeId::of::<Tag>());
    let values: Vec<_> = storage
        .get(ArchetypeIndex(0))
        .unwrap()
        .iter()
        .copied()
        .collect();
    // `swap_remove` twice: 9 takes the place of 0, then 8 the place of 5.
    assert_eq!(
        values,
        [9, 1, 2, 3, 4, 8, 6, 7].map(Tag),
        "entities and components must stay aligned"
    );
    let location = location(&world, entities[9]);
    assert_eq!(
        storage.get(location.archetype()).unwrap()[location.component()],
        Tag(9)
    );
}

// ---- An enum split by variant ----

#[test]
fn a_source_can_put_an_enum_in_the_split_storage() {
    let mut world = World::default();
    let expected = nodes(1000);
    let entities = world
        .extend(stored(register_split_children, expected.clone()))
        .to_vec();

    // The world packs the storage like any other: the archetype is mostly leaves.
    world.pack(PackOptions::force());

    let storage = storage_of::<EnumStorage<Children>>(&world, ComponentTypeId::of::<Children>());
    assert!(storage.buffer(ArchetypeIndex(0)).unwrap().is_split());
    for i in [0, 5, 6, 7, 999] {
        let location = location(&world, entities[i]);
        let view = storage
            .get(location.archetype())
            .unwrap()
            .get(location.component().get())
            .unwrap();
        assert_eq!(to_owned(view), expected[i], "entity {i}");
    }
}

#[test]
fn removing_entities_from_a_split_archetype_keeps_the_rest() {
    let mut world = World::default();
    let mut model = nodes(200);
    let mut entities = world
        .extend(stored(register_split_children, model.clone()))
        .to_vec();
    world.pack(PackOptions::force());

    for index in [0, 198, 17, 17, 3, 100] {
        let removed = entities.swap_remove(index);
        model.swap_remove(index);
        assert!(world.remove(removed));
    }

    let storage = storage_of::<EnumStorage<Children>>(&world, ComponentTypeId::of::<Children>());
    for (entity, expected) in entities.iter().zip(&model) {
        let location = location(&world, *entity);
        let view = storage
            .get(location.archetype())
            .unwrap()
            .get(location.component().get())
            .unwrap();
        assert_eq!(&to_owned(view), expected);
    }
}

#[test]
fn the_chosen_storage_travels_with_the_entities_to_another_world() {
    let mut source = World::default();
    let expected = nodes(300);
    let entities = source
        .extend(stored(register_split_children, expected.clone()))
        .to_vec();
    source.pack(PackOptions::force());

    // The destination has no storage for `Children`: it is made from the source's layout.
    let mut destination = World::default();
    destination.move_from(&mut source, &any());

    assert_eq!(destination.len(), 300);
    let storage =
        storage_of::<EnumStorage<Children>>(&destination, ComponentTypeId::of::<Children>());
    let location = location(&destination, entities[299]);
    let view = storage
        .get(location.archetype())
        .unwrap()
        .get(location.component().get())
        .unwrap();
    assert_eq!(to_owned(view), expected[299]);
}

// ---- Variable-sized lists ----

fn register_lists(layout: &mut EntityLayout) {
    list::register_in::<u32>(layout);
}

fn adjacency(count: u32) -> Vec<Vec<u32>> {
    (0..count)
        .map(|i| (0..i % 5).map(|k| i * 100 + k).collect())
        .collect()
}

fn list_of(world: &World, entity: Entity) -> Vec<u32> {
    let at = location(world, entity);
    storage_of::<ListStorage<u32>>(world, ComponentTypeId::of::<Vec<u32>>())
        .get(at.archetype())
        .unwrap()
        .get(at.component().get())
        .unwrap()
        .to_vec()
}

#[test]
fn a_source_can_put_variable_sized_lists_in_a_flat_storage() {
    let mut world = World::default();
    let expected = adjacency(50);
    let entities = world
        .extend(stored(register_lists, expected.clone()))
        .to_vec();

    for i in [0, 1, 4, 5, 49] {
        assert_eq!(list_of(&world, entities[i]), expected[i], "entity {i}");
    }
    // One array for all of them, not a block per entity.
    let storage = storage_of::<ListStorage<u32>>(&world, ComponentTypeId::of::<Vec<u32>>());
    let slice = storage.get(ArchetypeIndex(0)).unwrap();
    assert_eq!(slice.values(), expected.concat());
}

#[test]
fn removing_entities_keeps_lists_aligned_and_packing_closes_the_holes() {
    let mut world = World::default();
    let mut model = adjacency(80);
    let mut entities = world.extend(stored(register_lists, model.clone())).to_vec();

    for index in [0, 40, 3, 3, 60, 10] {
        let removed = entities.swap_remove(index);
        model.swap_remove(index);
        assert!(world.remove(removed));
    }
    for (entity, expected) in entities.iter().zip(&model) {
        assert_eq!(&list_of(&world, *entity), expected);
    }

    world.pack(PackOptions::force());

    let storage = storage_of::<ListStorage<u32>>(&world, ComponentTypeId::of::<Vec<u32>>());
    assert!(storage.get(ArchetypeIndex(0)).unwrap().is_compact());
    for (entity, expected) in entities.iter().zip(&model) {
        assert_eq!(&list_of(&world, *entity), expected);
    }
}

#[test]
fn lists_move_to_another_world_with_their_storage() {
    let mut source = World::default();
    let expected = adjacency(30);
    let entities = source
        .extend(stored(register_lists, expected.clone()))
        .to_vec();

    let mut destination = World::default();
    destination.move_from(&mut source, &any());

    assert_eq!(destination.len(), 30);
    assert_eq!(list_of(&destination, entities[29]), expected[29]);
}

/// Lists are read-only: the world has no way to write them, and queries do not read them.
#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn a_query_over_lists_panics() {
    let mut world = World::default();
    world.extend(stored(register_lists, adjacency(5)));

    let _ = <&Vec<u32>>::query().iter(&world).count();
}

/// `Vec<u32>` is also an ordinary component, so the world refuses the second storage.
#[test]
#[should_panic(expected = "a component type has one storage per world")]
fn lists_are_refused_where_vecs_are_already_ordinary_components() {
    let mut world = World::default();
    world.push((vec![1u32, 2],));

    world.extend(stored(register_lists, adjacency(3)));
}

// ---- Interleaved records ----

#[cfg(feature = "strided")]
mod interleaved {
    use legion::internals::storage::interleaved::{InterleavedLayout, InterleavedStorage};

    use super::*;

    /// Inserts `(Pos, Vel)` pairs, kept in records of both.
    struct Pairs<I> {
        register: fn(&mut EntityLayout),
        iter: I,
    }

    fn pairs<I: IntoIterator<Item = (Pos, Vel)>>(
        register: fn(&mut EntityLayout),
        items: I,
    ) -> Pairs<I::IntoIter> {
        Pairs {
            register,
            iter: items.into_iter(),
        }
    }

    fn register_pos_vel(layout: &mut EntityLayout) {
        InterleavedLayout::new()
            .field::<Pos>()
            .field::<Vel>()
            .register_in(layout);
    }

    fn register_vel_pos(layout: &mut EntityLayout) {
        InterleavedLayout::new()
            .field::<Vel>()
            .field::<Pos>()
            .register_in(layout);
    }

    impl<I> Pairs<I> {
        fn layout_now(&self) -> EntityLayout {
            let mut layout = EntityLayout::new();
            (self.register)(&mut layout);
            layout
        }
    }

    impl<I: Iterator<Item = (Pos, Vel)>> ArchetypeSource for Pairs<I> {
        type Filter = EntityLayout;

        fn filter(&self) -> EntityLayout {
            self.layout_now()
        }

        fn layout(&mut self) -> EntityLayout {
            self.layout_now()
        }

        fn chooses_storages(&self) -> bool {
            true
        }
    }

    impl<I: Iterator<Item = (Pos, Vel)>> ComponentSource for Pairs<I> {
        fn push_components<'a>(
            &mut self,
            writer: &mut ArchetypeWriter<'a>,
            mut entities: impl Iterator<Item = Entity>,
        ) {
            let mut positions = writer.claim_components_unknown(ComponentTypeId::of::<Pos>());
            let mut velocities = writer.claim_components_unknown(ComponentTypeId::of::<Vel>());
            for (pos, vel) in &mut self.iter {
                writer.push(entities.next().unwrap());
                // Safety: plain `Copy` data, valid for the storages of its own type.
                unsafe {
                    positions.extend_memcopy_raw(std::ptr::from_ref(&pos).cast(), 1);
                    velocities.extend_memcopy_raw(std::ptr::from_ref(&vel).cast(), 1);
                }
            }
        }
    }

    impl<I: Iterator<Item = (Pos, Vel)>> IntoComponentSource for Pairs<I> {
        type Source = Self;

        fn into(self) -> Self {
            self
        }
    }

    fn pair(i: u32) -> (Pos, Vel) {
        (
            Pos {
                x: i as f32,
                y: -(i as f32),
            },
            Vel {
                dx: 1.0,
                dy: i as f32 * 2.0,
            },
        )
    }

    fn read_pos(world: &World, entity: Entity) -> Pos {
        let at = location(world, entity);
        let storage = storage_of::<InterleavedStorage<Pos>>(world, ComponentTypeId::of::<Pos>());
        storage.get(at.archetype()).unwrap()[at.component()]
    }

    fn read_vel(world: &World, entity: Entity) -> Vel {
        let at = location(world, entity);
        let storage = storage_of::<InterleavedStorage<Vel>>(world, ComponentTypeId::of::<Vel>());
        storage.get(at.archetype()).unwrap()[at.component()]
    }

    #[test]
    fn a_source_can_put_components_in_interleaved_records() {
        let mut world = World::default();
        let entities = world
            .extend(pairs(register_pos_vel, (0..50).map(pair)))
            .to_vec();

        for i in [0, 7, 49] {
            let (pos, vel) = pair(i as u32);
            assert_eq!(read_pos(&world, entities[i]), pos);
            assert_eq!(read_vel(&world, entities[i]), vel);
        }

        // The two storages share one allocation: records of both, not two arrays.
        let positions = storage_of::<InterleavedStorage<Pos>>(&world, ComponentTypeId::of::<Pos>());
        assert!(positions
            .record_layout()
            .to_string()
            .contains("16-byte record"));
    }

    #[test]
    fn removing_an_entity_from_interleaved_records_keeps_the_rest() {
        let mut world = World::default();
        let entities = world
            .extend(pairs(register_pos_vel, (0..20).map(pair)))
            .to_vec();

        assert!(world.remove(entities[3]));
        assert!(world.remove(entities[19]));

        for i in (0..20).filter(|i| *i != 3 && *i != 19) {
            let (pos, vel) = pair(i as u32);
            assert_eq!(read_pos(&world, entities[i]), pos, "entity {i}");
            assert_eq!(read_vel(&world, entities[i]), vel, "entity {i}");
        }
    }

    #[test]
    fn interleaved_records_move_to_another_world_with_their_layout() {
        let mut source = World::default();
        let entities = source
            .extend(pairs(register_vel_pos, (0..40).map(pair)))
            .to_vec();

        let mut destination = World::default();
        destination.move_from(&mut source, &any());

        assert_eq!(destination.len(), 40);
        let (pos, vel) = pair(33);
        assert_eq!(read_pos(&destination, entities[33]), pos);
        assert_eq!(read_vel(&destination, entities[33]), vel);
    }

    /// `Pos` is already in an ordinary storage, so a group which wants it cannot be installed.
    #[test]
    #[should_panic(expected = "a component type has one storage per world")]
    fn a_group_over_a_component_with_another_storage_panics() {
        let mut world = World::default();
        world.push((Pos { x: 0.0, y: 0.0 },));
        world.extend(pairs(register_pos_vel, (0..3).map(pair)));
    }

    /// Here `Vel`, the first of the group, has no storage, so the installer runs, and finds that
    /// `Pos` has one: it says so before registering anything.
    #[test]
    #[should_panic(expected = "cannot install the interleaved group")]
    fn an_installer_which_finds_a_member_taken_panics() {
        let mut world = World::default();
        world.push((Pos { x: 0.0, y: 0.0 },));
        world.extend(pairs(register_vel_pos, (0..3).map(pair)));
    }

    #[test]
    fn a_failed_group_install_leaves_the_world_usable() {
        let mut world = World::default();
        world.push((Pos { x: 0.0, y: 0.0 },));

        let result = catch_unwind(AssertUnwindSafe(|| {
            world.extend(pairs(register_vel_pos, (0..3).map(pair)));
        }));

        assert!(result.is_err());
        assert_eq!(world.len(), 1);
        assert!(world
            .components()
            .get(ComponentTypeId::of::<Vel>())
            .is_none());
        world.push((Pos { x: 1.0, y: 1.0 },));
        assert_eq!(<&Pos>::query().iter(&world).count(), 2);
    }
}

// ---- Failing loudly ----

/// A query only knows `Component::Storage`. Finding nothing would look like there being no
/// such components, so it says what is wrong.
#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn a_query_over_a_component_in_another_storage_panics() {
    let mut world = World::default();
    world.extend(stored(register_split_children, nodes(10)));

    let count = <&Children>::query().iter(&world).count();
    assert_eq!(
        count, 0,
        "unreachable: the query must not silently find nothing"
    );
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn a_mutable_query_over_a_component_in_another_storage_panics() {
    let mut world = World::default();
    world.extend(stored(register_split_children, nodes(10)));

    let _ = <&mut Children>::query().iter_mut(&mut world).count();
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn an_entry_over_a_component_in_another_storage_panics() {
    let mut world = World::default();
    let entities = world
        .extend(stored(register_split_children, nodes(10)))
        .to_vec();

    let _ = world
        .entry(entities[0])
        .unwrap()
        .get_component::<Children>()
        .map(|_| ());
}

/// `World::push` writes through `Component::Storage`: into the archetype which already exists,
/// it would find the wrong storage.
#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn pushing_an_ordinary_component_into_a_chosen_storage_panics() {
    let mut world = World::default();
    world.extend(stored(register_split_children, nodes(10)));

    world.push((Children::Leaf,));
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn adding_a_component_whose_storage_was_chosen_panics() {
    let mut world = World::default();
    world.extend(stored(register_split_children, nodes(10)));
    let entity = world.push((1u8,));

    world.entry(entity).unwrap().add_component(Children::Leaf);
}

/// The archetype exists, with the ordinary storage: a source which asks for another one is told.
#[test]
#[should_panic(expected = "a component type has one storage per world")]
fn a_source_which_asks_for_another_storage_than_an_archetype_has_panics() {
    let mut world = World::default();
    world.push((Tag(0),));

    world.extend(stored(register_plain_tag, (1..3).map(Tag)));
}

/// The archetype is new, but the world already has the component in another storage.
#[test]
#[should_panic(expected = "a component type has one storage per world")]
fn a_new_archetype_which_asks_for_another_storage_panics() {
    let mut world = World::default();
    world.push((Tag(0), 7u8));

    world.extend(stored(register_plain_tag, (1..3).map(Tag)));
}

#[test]
fn a_refused_insert_changes_nothing() {
    let mut world = World::default();
    world.push((Tag(0), 7u8));

    let result = catch_unwind(AssertUnwindSafe(|| {
        world.extend(stored(register_plain_tag, (1..3).map(Tag)));
    }));

    assert!(result.is_err());
    assert_eq!(world.len(), 1);
    world.push((Tag(5), 8u8));
    assert_eq!(<&Tag>::query().iter(&world).count(), 2);
}

/// The message names both storages.
#[test]
fn the_conflict_message_names_both_storages() {
    let mut world = World::default();
    world.push((Tag(0), 7u8));

    let panic = catch_unwind(AssertUnwindSafe(|| {
        world.extend(stored(register_plain_tag, (1..3).map(Tag)));
    }))
    .unwrap_err();
    let message = panic
        .downcast_ref::<String>()
        .expect("the panic has a formatted message");

    assert!(message.contains("PackingStorage"), "{message}");
    assert!(message.contains("Loose"), "{message}");
    assert!(message.contains("Tag"), "{message}");
}

/// Moving entities whose components are stored differently than in the destination.
#[test]
#[should_panic(expected = "a component type has one storage per world")]
fn moving_into_a_world_with_another_storage_panics() {
    let mut source = World::default();
    source.extend(stored(register_plain_tag, (0..3).map(Tag)));

    let mut destination = World::default();
    destination.push((Tag(9),));
    destination.move_from(&mut source, &any());
}

#[test]
fn an_installer_which_registers_nothing_panics() {
    let mut components = Components::default();
    let spec = StorageSpec::group::<PlainStorage<Tag>>(Arc::new(|_| {}));

    let panic = catch_unwind(AssertUnwindSafe(|| {
        components.install(ComponentTypeId::of::<Tag>(), &spec);
    }))
    .unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();

    assert!(message.contains("did not register it"), "{message}");
}

/// A storage which is not the type the spec promises is caught, whoever made it.
#[test]
fn an_installer_which_registers_the_wrong_storage_panics() {
    let mut components = Components::default();
    let spec = StorageSpec::group::<PlainStorage<Tag>>(Arc::new(|components| {
        components.get_or_insert_with(ComponentTypeId::of::<Tag>(), || {
            Box::new(EnumStorage::<Children>::default())
        });
    }));

    let panic = catch_unwind(AssertUnwindSafe(|| {
        components.install(ComponentTypeId::of::<Tag>(), &spec);
    }))
    .unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();

    assert!(message.contains("one storage per world"), "{message}");
}

#[test]
fn typed_access_to_a_storage_which_is_not_there_is_none() {
    let components = Components::default();
    assert!(components.get_downcast::<Tag>().is_none());
}

#[test]
fn typed_access_panics_on_the_wrong_storage_and_names_it() {
    let mut components = Components::default();
    components.install(
        ComponentTypeId::of::<Tag>(),
        &StorageSpec::of::<PlainStorage<Tag>>(),
    );

    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _ = components.get_downcast::<Tag>();
    }))
    .unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();

    assert!(
        message.contains("not in its `Component::Storage`"),
        "{message}"
    );
    assert!(message.contains("Loose"), "{message}");

    let mut components = components;
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _ = components.get_downcast_mut::<Tag>();
    }))
    .unwrap_err();
    assert!(panic.downcast_ref::<String>().is_some());
}

#[test]
fn the_default_storage_still_works_through_queries_and_entries() {
    let mut world = World::default();
    let entity = world.push((Tag(3), 1u8));

    assert_eq!(<&Tag>::query().iter(&world).count(), 1);
    assert_eq!(
        world.entry(entity).unwrap().get_component::<Tag>().unwrap(),
        &Tag(3)
    );
    world.entry(entity).unwrap().add_component(5u16);
    world.entry(entity).unwrap().remove_component::<u8>();
    assert_eq!(<&Tag>::query().iter(&world).count(), 1);
}
