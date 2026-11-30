use std::panic::{catch_unwind, AssertUnwindSafe};

use legion::{
    internals::{
        entity::{Entity, EntityLocation},
        query::filter::filter_fns::any,
        storage::{
            archetype::ArchetypeIndex,
            component::ComponentTypeId,
            interleaved::InterleavedStorage,
            packed::PlainStorage,
            split_enum::{EnumSlice, EnumStorage},
            ComponentStorage, PackOptions,
        },
    },
    query::IntoQuery,
    world::EntityStore,
    World,
};

use crate::scene::{
    children_for, full, full_rows, light, light_rows, light_with_plain_health, Children, Health,
    Name, Pos, Vel,
};

fn location(world: &World, entity: Entity) -> EntityLocation {
    world.entry_ref(entity).unwrap().location()
}

fn storage_name<T: 'static>(world: &World) -> String {
    world
        .components()
        .get(ComponentTypeId::of::<T>())
        .expect("the world has a storage for the component")
        .storage_name()
        .to_string()
}

fn children_storage(world: &World) -> &EnumStorage<Children> {
    world
        .components()
        .get(ComponentTypeId::of::<Children>())
        .unwrap()
        .downcast_ref::<EnumStorage<Children>>()
        .expect("`Children` is in an EnumStorage")
}

fn owned(view: ChildrenRef<'_>) -> Children {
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
use crate::scene::ChildrenRef;

fn children_of(world: &World, entity: Entity) -> Children {
    let at = location(world, entity);
    let slice: EnumSlice<'_, Children> = children_storage(world).get(at.archetype()).unwrap();
    owned(slice.get(at.component().get()).unwrap())
}

fn pos_of(world: &World, entity: Entity) -> Pos {
    let at = location(world, entity);
    let storage = world
        .components()
        .get(ComponentTypeId::of::<Pos>())
        .unwrap()
        .downcast_ref::<InterleavedStorage<Pos>>()
        .unwrap();
    storage.get(at.archetype()).unwrap()[at.component()]
}

fn vel_of(world: &World, entity: Entity) -> Vel {
    let at = location(world, entity);
    let storage = world
        .components()
        .get(ComponentTypeId::of::<Vel>())
        .unwrap()
        .downcast_ref::<InterleavedStorage<Vel>>()
        .unwrap();
    storage.get(at.archetype()).unwrap()[at.component()]
}

fn name_of(world: &World, entity: Entity) -> Name {
    let at = location(world, entity);
    let storage = world
        .components()
        .get(ComponentTypeId::of::<Name>())
        .unwrap()
        .downcast_ref::<PlainStorage<Name>>()
        .unwrap();
    storage.get(at.archetype()).unwrap()[at.component()].clone()
}

fn health_of(world: &World, entity: Entity) -> Health {
    *world
        .entry_ref(entity)
        .unwrap()
        .get_component::<Health>()
        .unwrap()
}

fn panic_message(result: std::thread::Result<()>) -> String {
    let panic = result.expect_err("expected a panic");
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

// ---- Making archetypes ----

#[test]
fn the_first_archetype_creates_a_storage_of_the_kind_each_component_asked_for() {
    let mut world = World::default();
    world.extend(full(full_rows(10)));

    assert!(storage_name::<Pos>(&world).contains("InterleavedStorage"));
    assert!(storage_name::<Vel>(&world).contains("InterleavedStorage"));
    assert!(storage_name::<Children>(&world).contains("EnumStorage"));
    assert!(storage_name::<Name>(&world).contains("Loose"));
    assert!(
        storage_name::<Health>(&world).contains("Buffer"),
        "the default"
    );
}

#[test]
fn every_component_is_read_back_from_its_own_storage() {
    let mut world = World::default();
    let rows = full_rows(40);
    let entities = world.extend(full(rows.clone())).to_vec();

    for i in [0, 6, 7, 9, 39] {
        let row = &rows[i];
        assert_eq!(pos_of(&world, entities[i]), row.pos, "entity {i}");
        assert_eq!(vel_of(&world, entities[i]), row.vel, "entity {i}");
        assert_eq!(children_of(&world, entities[i]), row.children, "entity {i}");
        assert_eq!(name_of(&world, entities[i]), row.name, "entity {i}");
        assert_eq!(health_of(&world, entities[i]), row.health, "entity {i}");
    }
}

/// The second kind of entity has an archetype of its own, but shares the storages of the
/// components it has in common. The interleaved group has no records in it.
#[test]
fn a_second_archetype_reuses_the_storages_it_shares() {
    let mut world = World::default();
    world.extend(full(full_rows(10)));
    let lights = world.extend(light(light_rows(20))).to_vec();

    let at = location(&world, lights[3]);
    assert_eq!(at.archetype(), ArchetypeIndex(1));
    assert_eq!(children_of(&world, lights[3]), children_for(3));
    assert_eq!(health_of(&world, lights[3]), Health(3));

    let positions = world
        .components()
        .get(ComponentTypeId::of::<Pos>())
        .unwrap()
        .downcast_ref::<InterleavedStorage<Pos>>()
        .unwrap();
    assert!(positions.get(ArchetypeIndex(0)).is_some());
    assert!(positions.get(ArchetypeIndex(1)).is_none());
    assert_eq!(
        children_storage(&world)
            .get(ArchetypeIndex(1))
            .unwrap()
            .len(),
        20
    );
}

#[test]
fn inserting_again_into_an_existing_archetype_accumulates() {
    let mut world = World::default();
    let first = world.extend(full(full_rows(10))).to_vec();
    let second = world.extend(full(full_rows(5))).to_vec();

    assert_eq!(location(&world, second[0]).archetype(), ArchetypeIndex(0));
    assert_eq!(location(&world, second[0]).component().get(), 10);
    assert_eq!(world.len(), 15);
    assert_eq!(name_of(&world, first[9]), name_of(&world, first[9]));
    assert_eq!(pos_of(&world, second[4]), full_rows(5)[4].pos);
}

// ---- Checks ----

/// The archetype is new, and `Health` is already in the default storage.
#[test]
fn a_new_archetype_which_asks_for_another_storage_is_refused() {
    let mut world = World::default();
    world.extend(full(full_rows(10)));

    let message = panic_message(catch_unwind(AssertUnwindSafe(|| {
        world.extend(light_with_plain_health(light_rows(5)));
    })));

    assert!(
        message.contains("a component type has one storage per world"),
        "{message}"
    );
    assert!(message.contains("Health"), "{message}");
}

/// The archetype exists: the source is checked anyway, because it chooses storages.
#[test]
fn an_existing_archetype_which_is_asked_for_another_storage_is_refused() {
    let mut world = World::default();
    world.extend(light(light_rows(10)));

    let message = panic_message(catch_unwind(AssertUnwindSafe(|| {
        world.extend(light_with_plain_health(light_rows(5)));
    })));

    assert!(
        message.contains("a component type has one storage per world"),
        "{message}"
    );
}

#[test]
fn a_refused_insert_changes_nothing() {
    let mut world = World::default();
    let entities = world.extend(light(light_rows(10))).to_vec();

    let refused = catch_unwind(AssertUnwindSafe(|| {
        world.extend(light_with_plain_health(light_rows(5)));
    }));

    assert!(refused.is_err());
    assert_eq!(world.len(), 10);
    assert_eq!(children_of(&world, entities[7]), children_for(7));
    // And the world takes the entities it was asked for the first time.
    world.extend(light(light_rows(3)));
    assert_eq!(world.len(), 13);
}

/// The group `Pos` and `Vel` goes in together or not at all: `Pos` is already somewhere else.
#[test]
fn an_interleaved_group_is_refused_when_a_member_is_stored_elsewhere() {
    let mut world = World::default();
    world.push((Pos { x: 0.0, y: 0.0 },));

    let message = panic_message(catch_unwind(AssertUnwindSafe(|| {
        world.extend(full(full_rows(3)));
    })));

    assert!(message.contains("one storage per world"), "{message}");
    assert_eq!(world.len(), 1);
}

// ---- Queries and packing ----

/// A query reads the default storage whatever else the entities have.
#[test]
fn queries_read_the_components_in_the_default_storage() {
    let mut world = World::default();
    world.extend(full(full_rows(10)));
    world.extend(light(light_rows(5)));

    let total: u32 = <&Health>::query().iter(&world).map(|health| health.0).sum();

    let expected: u32 = full_rows(10).iter().map(|row| row.health.0).sum::<u32>()
        + light_rows(5).iter().map(|row| row.health.0).sum::<u32>();
    assert_eq!(total, expected);
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn a_query_over_a_component_in_another_storage_says_so() {
    let mut world = World::default();
    world.extend(full(full_rows(10)));

    let _ = <&Pos>::query().iter(&world).count();
}

/// Only the storages which can be rearranged are: the enum is split, the others are untouched.
#[test]
fn packing_splits_the_enum_and_leaves_the_rest_alone() {
    let mut world = World::default();
    let entities = world.extend(full(full_rows(200))).to_vec();
    assert!(!children_storage(&world)
        .buffer(ArchetypeIndex(0))
        .unwrap()
        .is_split());

    world.pack(PackOptions::force());

    assert!(children_storage(&world)
        .buffer(ArchetypeIndex(0))
        .unwrap()
        .is_split());
    let rows = full_rows(200);
    for i in [0, 6, 7, 9, 199] {
        assert_eq!(children_of(&world, entities[i]), rows[i].children);
        assert_eq!(pos_of(&world, entities[i]), rows[i].pos);
        assert_eq!(name_of(&world, entities[i]), rows[i].name);
        assert_eq!(health_of(&world, entities[i]), rows[i].health);
    }
}

// ---- Moving between worlds ----

/// The destination has no storage for any of it: they are made from the layouts of the source,
/// and a split archetype stays split.
#[test]
fn moving_into_an_empty_world_makes_the_same_storages() {
    let mut source = World::default();
    let entities = source.extend(full(full_rows(200))).to_vec();
    let lights = source.extend(light(light_rows(30))).to_vec();
    source.pack(PackOptions::force());

    let mut destination = World::default();
    destination.move_from(&mut source, &any());

    assert_eq!(destination.len(), 230);
    assert!(source.is_empty());
    assert!(storage_name::<Pos>(&destination).contains("InterleavedStorage"));
    assert!(storage_name::<Children>(&destination).contains("EnumStorage"));
    assert!(children_storage(&destination)
        .buffer(ArchetypeIndex(0))
        .unwrap()
        .is_split());

    let rows = full_rows(200);
    for i in [0, 7, 9, 199] {
        assert_eq!(pos_of(&destination, entities[i]), rows[i].pos);
        assert_eq!(vel_of(&destination, entities[i]), rows[i].vel);
        assert_eq!(name_of(&destination, entities[i]), rows[i].name);
        assert_eq!(children_of(&destination, entities[i]), rows[i].children);
    }
    assert_eq!(children_of(&destination, lights[9]), children_for(9));
}

/// The destination keeps `Children` and `Health` in the same kinds of storage: the check passes,
/// and the entities are appended to what is there.
#[test]
fn moving_into_a_world_with_the_same_storages_appends() {
    let mut source = World::default();
    let moved = source.extend(light(light_rows(10))).to_vec();
    let mut destination = World::default();
    let resident = destination.extend(light(light_rows(5))).to_vec();

    destination.move_from(&mut source, &any());

    assert_eq!(destination.len(), 15);
    assert_eq!(children_of(&destination, resident[2]), children_for(2));
    assert_eq!(children_of(&destination, moved[9]), children_for(9));
    assert_eq!(health_of(&destination, moved[9]), Health(9));
}

/// The check comes before anything moves: the source keeps all its entities.
#[test]
fn moving_into_a_world_with_other_storages_is_refused_before_anything_moves() {
    let mut source = World::default();
    source.extend(light(light_rows(10)));
    let mut destination = World::default();
    destination.extend(light_with_plain_health(light_rows(2)));

    let message = panic_message(catch_unwind(AssertUnwindSafe(|| {
        destination.move_from(&mut source, &any());
    })));

    assert!(
        message.contains("a component type has one storage per world"),
        "{message}"
    );
    assert_eq!(source.len(), 10);
    assert_eq!(destination.len(), 2);
}
