//! Several storages in one append-only world.
//!
//! A component type is kept in `Component::Storage` unless the world is told otherwise, before the
//! first entity which has it: `store_in` for any storage of the type, `store_enum` for an enum
//! split by variant, `interleave` for component types stored together in records. One entity can
//! have components in all of them. IDs, positions, indexes and frozen components do not care.

use std::sync::Arc;

use legion::{
    internals::storage::{
        archetype::ArchetypeIndex, component_packed::PackedStorage, packed::PlainStorage,
        split_enum::EnumStorage, PackOptions,
    },
    split_enum,
};

use crate::{
    id::AppendId,
    index::{Inserted, UniqueIndex},
    world::AppendWorld,
    ExternalId, Name, Pos,
};

split_enum! {
    /// The children of a tree node, in the cheapest of four forms. Most nodes are leaves, and a
    /// plain enum pays for its biggest variant whatever it holds.
    ///
    /// Children are older nodes: a node can only point back, so the tree has no cycle.
    ///
    /// # What the variants mean
    ///
    /// This is the intended reading. **Nothing enforces it**: the enum is plain data, and the
    /// world never checks that an ID exists.
    ///
    /// An [`AppendId`] is `(archetype, index)`, and entities are only appended, so nodes inserted
    /// together, into the same archetype, get consecutive indexes. A run of siblings is then
    /// described by its first ID and its length, with no list.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum Children {
        /// No children. Stores no payload at all.
        Leaf,
        /// Exactly one child.
        One(AppendId),
        /// `len` children whose IDs are consecutive, from `first`: the nodes at
        /// `first.index() .. first.index() + len` of `first`'s archetype.
        Few { first: AppendId, len: u8 },
        /// Up to eight children which are not consecutive, listed one by one.
        Many([AppendId; 8]),
    }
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

fn name(s: &str) -> Name {
    Name(s.to_string())
}

/// A node `i`: mostly leaves, with the other variants in proportion.
///
/// This is test data to exercise storage, **not a consistent tree**: the IDs are arbitrary, and
/// the `len` of a `Few` run does not describe nodes which exist.
fn node(i: u64) -> Children {
    let id = AppendId::from_u64(i);
    match i % 10 {
        0..=6 => Children::Leaf,
        7 => Children::One(id),
        8 => {
            Children::Few {
                first: id,
                len: (i % 7) as u8,
            }
        }
        _ => Children::Many([id; 8]),
    }
}

/// A world with the enum split by variant, and entities keyed by their `ExternalId`.
fn tree_world() -> (AppendWorld, UniqueIndex<ExternalId>) {
    let mut world = AppendWorld::default();
    world.store_enum::<Children>();
    world.freeze::<ExternalId>();
    (world, UniqueIndex::new())
}

fn add_node(world: &mut AppendWorld, index: &mut UniqueIndex<ExternalId>, i: u64) -> AppendId {
    world
        .insert_unique(index, (ExternalId(i), node(i)), |key| {
            *key.get::<ExternalId>()
        })
        .id()
}

// ---- An enum split by variant ----

#[test]
fn an_enum_is_read_through_its_storage() {
    let (mut world, mut index) = tree_world();
    let ids: Vec<_> = (0..30)
        .map(|i| add_node(&mut world, &mut index, i))
        .collect();

    for (i, id) in ids.iter().enumerate() {
        assert_eq!(
            owned(world.get_enum::<Children>(*id).unwrap()),
            node(i as u64)
        );
        // The other component of the entity is in the ordinary storage.
        assert_eq!(world.get::<ExternalId>(*id), Some(&ExternalId(i as u64)));
    }
}

#[test]
fn packing_splits_the_archetype_and_changes_no_id() {
    let (mut world, mut index) = tree_world();
    let ids: Vec<_> = (0..1000)
        .map(|i| add_node(&mut world, &mut index, i))
        .collect();
    let storage = |world: &AppendWorld| {
        world
            .storage::<Children, EnumStorage<Children>>()
            .unwrap()
            .buffer(ArchetypeIndex(0))
            .unwrap()
            .is_split()
    };
    assert!(!storage(&world));

    world.pack(PackOptions::force());

    assert!(storage(&world), "70% leaves should be worth splitting");
    assert_eq!(world.entities().collect::<Vec<_>>(), ids);
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(
            owned(world.get_enum::<Children>(*id).unwrap()),
            node(i as u64)
        );
    }
    let all: Vec<_> = world
        .iter_enum::<Children>()
        .map(|(id, view)| (id, owned(view)))
        .collect();
    assert_eq!(all.len(), 1000);
    assert_eq!(all[8], (ids[8], node(8)));
}

#[test]
fn entities_can_be_added_to_a_split_archetype() {
    let (mut world, mut index) = tree_world();
    for i in 0..100 {
        add_node(&mut world, &mut index, i);
    }
    world.pack(PackOptions::force());

    let late = add_node(&mut world, &mut index, 100);

    assert_eq!(owned(world.get_enum::<Children>(late).unwrap()), node(100));
    assert_eq!(late.index(), 100);
}

/// An index keyed by the enum itself: equal subtrees are one node, and an ID is a subtree.
#[test]
fn a_frozen_enum_can_key_an_index_and_share_subtrees() {
    let mut world = AppendWorld::default();
    world.store_enum::<Children>();
    world.freeze::<Children>();
    let mut index = UniqueIndex::<Children>::new();
    let mut insert = |world: &mut AppendWorld, children: Children| {
        world.insert_unique(&mut index, (children,), |key| key.get::<Children>().clone())
    };

    let leaf = insert(&mut world, Children::Leaf).id();
    let a = insert(&mut world, Children::One(leaf));
    let b = insert(&mut world, Children::One(leaf));
    // A run of one child, `a`: a run of two would also have included the node after it.
    let pair = insert(
        &mut world,
        Children::Few {
            first: a.id(),
            len: 1,
        },
    );

    assert!(a.is_new());
    assert_eq!(
        b,
        Inserted::Existing(a.id()),
        "the same subtree is one node"
    );
    assert!(pair.is_new());
    assert_eq!(world.len(), 3);
    assert_eq!(
        owned(world.get_enum::<Children>(pair.id()).unwrap()),
        Children::Few {
            first: a.id(),
            len: 1
        }
    );
}

#[test]
fn an_enum_can_be_frozen() {
    let (mut world, _) = tree_world();
    world.freeze::<Children>();
    assert!(world.is_frozen::<Children>());
}

// ---- Any storage of the type ----

#[test]
fn a_component_can_be_kept_in_a_plain_storage() {
    let mut world = AppendWorld::default();
    world.store_in::<Name, PlainStorage<Name>>();
    world.freeze::<Name>();
    let mut names = UniqueIndex::<String>::new();

    let ids: Vec<_> = ["a", "b", "c"]
        .into_iter()
        .map(|n| {
            world
                .insert_unique(&mut names, (name(n), Pos { x: 1.0, y: 2.0 }), |key| {
                    key.get::<Name>().0.clone()
                })
                .id()
        })
        .collect();

    assert_eq!(
        world.get_in::<Name, PlainStorage<Name>>(ids[1]),
        Some(&name("b"))
    );
    // The other component is in the ordinary storage.
    assert_eq!(world.get::<Pos>(ids[1]), Some(&Pos { x: 1.0, y: 2.0 }));
    assert_eq!(names.get("c"), Some(ids[2]));
}

#[test]
fn components_in_a_chosen_storage_are_dropped_exactly_once() {
    #[derive(Debug)]
    struct Counted(#[allow(dead_code)] Arc<()>);

    let marker = Arc::new(());
    {
        let mut world = AppendWorld::default();
        world.store_in::<Counted, PlainStorage<Counted>>();
        world.freeze::<ExternalId>();
        let mut index = UniqueIndex::<ExternalId>::new();
        for i in 0..5 {
            world.insert_unique(
                &mut index,
                (ExternalId(i), Counted(Arc::clone(&marker))),
                |key| *key.get::<ExternalId>(),
            );
        }
        assert_eq!(Arc::strong_count(&marker), 6);

        // A refused duplicate drops the bundle it was given, and the world keeps its five.
        let duplicate = world.insert_unique(
            &mut index,
            (ExternalId(3), Counted(Arc::clone(&marker))),
            |key| *key.get::<ExternalId>(),
        );
        assert!(!duplicate.is_new());
        assert_eq!(Arc::strong_count(&marker), 6);
    }
    assert_eq!(Arc::strong_count(&marker), 1);
}

// ---- Variable-sized lists ----

/// A node whose children are listed by ID, without a heap block per node: the lists of all the
/// nodes of an archetype are one flat array, and are read-only once the node is inserted.
#[test]
fn lists_of_children_share_one_array() {
    let mut world = AppendWorld::default();
    world.store_list::<AppendId>();
    world.freeze::<ExternalId>();
    let mut index = UniqueIndex::<ExternalId>::new();
    let mut add = |world: &mut AppendWorld, i: u64, children: Vec<AppendId>| {
        world
            .insert_unique(&mut index, (ExternalId(i), children), |key| {
                *key.get::<ExternalId>()
            })
            .id()
    };

    // Children come first, so a node only points back.
    let leaves: Vec<_> = (0..4).map(|i| add(&mut world, i, vec![])).collect();
    let pair = add(&mut world, 10, vec![leaves[0], leaves[1]]);
    let all = add(&mut world, 11, leaves.clone());
    let root = add(&mut world, 12, vec![pair, all]);

    assert_eq!(world.get_list::<AppendId>(leaves[2]), Some(&[][..]));
    assert_eq!(
        world.get_list::<AppendId>(pair),
        Some(&[leaves[0], leaves[1]][..])
    );
    assert_eq!(world.get_list::<AppendId>(all), Some(&leaves[..]));
    assert_eq!(world.get_list::<AppendId>(root), Some(&[pair, all][..]));
    // Same archetype, same position: IDs are as for any other component.
    assert_eq!(root.to_string(), "0:6");
}

#[test]
fn a_frozen_list_can_key_an_index_and_share_subtrees() {
    let mut world = AppendWorld::default();
    world.store_list::<AppendId>();
    world.freeze::<Vec<AppendId>>();
    let mut index = UniqueIndex::<Vec<AppendId>>::new();
    let mut insert = |world: &mut AppendWorld, children: Vec<AppendId>| {
        world.insert_unique(&mut index, (children,), |key| {
            key.get::<Vec<AppendId>>().clone()
        })
    };

    let leaf = insert(&mut world, vec![]).id();
    let a = insert(&mut world, vec![leaf, leaf]);
    let b = insert(&mut world, vec![leaf, leaf]);

    assert!(a.is_new());
    assert_eq!(
        b,
        Inserted::Existing(a.id()),
        "the same children are one node"
    );
    assert_eq!(world.len(), 2);
    assert_eq!(world.get_list::<AppendId>(a.id()), Some(&[leaf, leaf][..]));
}

/// The storage has no mutable access, so there is nothing to forbid: the ordinary mutable accessor
/// does not reach it, and says so.
#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn a_list_cannot_be_borrowed_mutably() {
    let mut world = AppendWorld::default();
    world.store_list::<u32>();
    world.freeze::<ExternalId>();
    let mut index = UniqueIndex::<ExternalId>::new();
    let id = world
        .insert_unique(&mut index, (ExternalId(0), vec![1u32, 2]), |key| {
            *key.get::<ExternalId>()
        })
        .id();

    let _ = world.get_mut::<Vec<u32>>(id);
}

#[test]
fn lists_and_enums_and_ordinary_components_live_together() {
    let mut world = AppendWorld::default();
    world.store_list::<u32>();
    world.store_enum::<Children>();
    world.freeze::<ExternalId>();
    let mut index = UniqueIndex::<ExternalId>::new();
    let ids: Vec<_> = (0..20u64)
        .map(|i| {
            world
                .insert_unique(
                    &mut index,
                    (ExternalId(i), vec![i as u32; (i % 4) as usize], node(i)),
                    |key| *key.get::<ExternalId>(),
                )
                .id()
        })
        .collect();

    assert_eq!(world.archetype_count(), 1);
    assert_eq!(world.get_list::<u32>(ids[7]), Some(&[7, 7, 7][..]));
    assert_eq!(owned(world.get_enum::<Children>(ids[7]).unwrap()), node(7));
    assert_eq!(world.get::<ExternalId>(ids[7]), Some(&ExternalId(7)));
}

// ---- Several storages at once ----

/// One entity, three components, three kinds of storage.
#[test]
fn one_entity_can_have_components_in_several_storages() {
    let mut world = AppendWorld::default();
    world.store_in::<Name, PlainStorage<Name>>();
    world.store_enum::<Children>();
    world.freeze::<Name>();
    let mut names = UniqueIndex::<String>::new();

    let mut add = |world: &mut AppendWorld, n: &str, i: u64| {
        world
            .insert_unique(
                &mut names,
                (
                    name(n),
                    Pos {
                        x: i as f32,
                        y: 0.0,
                    },
                    node(i),
                ),
                |key| key.get::<Name>().0.clone(),
            )
            .id()
    };
    let ids: Vec<_> = (0..20)
        .map(|i| add(&mut world, &format!("n{i}"), i))
        .collect();

    // All three are in the one archetype, at the same position.
    assert_eq!(world.archetype_count(), 1);
    let id = ids[13];
    assert_eq!(id.to_string(), "0:13");
    assert_eq!(
        world.get_in::<Name, PlainStorage<Name>>(id),
        Some(&name("n13"))
    );
    assert_eq!(world.get::<Pos>(id), Some(&Pos { x: 13.0, y: 0.0 }));
    assert_eq!(owned(world.get_enum::<Children>(id).unwrap()), node(13));

    // And each is in the storage which was asked for.
    assert!(world.storage::<Name, PlainStorage<Name>>().is_some());
    assert!(world.storage::<Pos, PackedStorage<Pos>>().is_some());
    assert!(world.storage::<Children, EnumStorage<Children>>().is_some());
}

/// IDs and positions do not depend on where components are kept.
#[test]
fn ids_are_the_same_whatever_the_storages() {
    let ids_of = |choose: fn(&mut AppendWorld)| {
        let mut world = AppendWorld::default();
        choose(&mut world);
        world.freeze::<Name>();
        let mut names = UniqueIndex::<String>::new();
        (0..10)
            .map(|i| {
                world
                    .insert_unique(
                        &mut names,
                        (name(&i.to_string()), Pos { x: 0.0, y: 0.0 }),
                        |key| key.get::<Name>().0.clone(),
                    )
                    .id()
            })
            .collect::<Vec<_>>()
    };

    let ordinary = ids_of(|_| {});
    let plain = ids_of(|world| world.store_in::<Name, PlainStorage<Name>>());
    assert_eq!(ordinary, plain);
}

#[cfg(feature = "strided")]
mod interleaved {
    use std::panic::AssertUnwindSafe;

    use legion::internals::storage::interleaved::{InterleavedLayout, InterleavedStorage};

    use super::*;
    use crate::Vel;

    fn motion_world() -> (AppendWorld, UniqueIndex<ExternalId>) {
        let mut world = AppendWorld::default();
        world.interleave(InterleavedLayout::new().field::<Pos>().field::<Vel>());
        world.freeze::<ExternalId>();
        (world, UniqueIndex::new())
    }

    fn moving(world: &mut AppendWorld, index: &mut UniqueIndex<ExternalId>, i: u64) -> AppendId {
        world
            .insert_unique(
                index,
                (
                    ExternalId(i),
                    Pos {
                        x: i as f32,
                        y: 0.0,
                    },
                    Vel {
                        dx: 1.0,
                        dy: i as f32,
                    },
                ),
                |key| *key.get::<ExternalId>(),
            )
            .id()
    }

    #[test]
    fn components_can_be_kept_together_in_records() {
        let (mut world, mut index) = motion_world();
        let ids: Vec<_> = (0..40).map(|i| moving(&mut world, &mut index, i)).collect();

        for i in [0, 9, 39] {
            assert_eq!(
                world.get_in::<Pos, InterleavedStorage<Pos>>(ids[i]),
                Some(&Pos {
                    x: i as f32,
                    y: 0.0
                })
            );
            assert_eq!(
                world.get_in::<Vel, InterleavedStorage<Vel>>(ids[i]),
                Some(&Vel {
                    dx: 1.0,
                    dy: i as f32
                })
            );
        }
        // One record holds both: 8 bytes of `Pos`, 8 of `Vel`.
        let layout = world
            .storage::<Pos, InterleavedStorage<Pos>>()
            .unwrap()
            .record_layout();
        assert!(layout.to_string().contains("16-byte record"), "{layout}");
        // The component which is not in the group stays where it is.
        assert_eq!(world.get::<ExternalId>(ids[7]), Some(&ExternalId(7)));
    }

    /// The group is all or nothing in an archetype: every slot of a record is used.
    #[test]
    #[should_panic(expected = "all the components of an InterleavedLayout")]
    fn an_archetype_which_has_only_some_of_a_group_cannot_be_written() {
        let (mut world, mut index) = motion_world();
        world.insert_unique(&mut index, (ExternalId(1), Pos { x: 0.0, y: 0.0 }), |key| {
            *key.get::<ExternalId>()
        });
    }

    #[test]
    fn a_group_is_chosen_before_its_first_entity() {
        let (mut world, mut index) = motion_world();
        moving(&mut world, &mut index, 1);

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            world.store_in::<Pos, PlainStorage<Pos>>();
        }));

        assert!(result.is_err());
        assert_eq!(world.len(), 1);
    }
}

// ---- Failing loudly ----

/// The ordinary accessors only know `Component::Storage`: finding nothing would look like there
/// being no such component.
#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn reading_a_chosen_component_the_ordinary_way_panics() {
    let (mut world, mut index) = tree_world();
    let id = add_node(&mut world, &mut index, 0);

    let _ = world.get::<Children>(id);
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn iterating_a_chosen_component_the_ordinary_way_panics() {
    let (mut world, mut index) = tree_world();
    add_node(&mut world, &mut index, 0);

    let _ = world.iter::<Children>().count();
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn mutating_a_chosen_component_the_ordinary_way_panics() {
    let (mut world, mut index) = tree_world();
    let id = add_node(&mut world, &mut index, 0);

    let _ = world.get_mut::<Children>(id);
}

#[test]
#[should_panic(expected = "is stored in a")]
fn reading_a_component_as_the_wrong_storage_panics() {
    let mut world = AppendWorld::default();
    world.store_in::<Name, PlainStorage<Name>>();
    world.freeze::<Name>();
    let mut names = UniqueIndex::<String>::new();
    let id = world
        .insert_unique(&mut names, (name("a"),), |key| key.get::<Name>().0.clone())
        .id();

    let _ = world.get_in::<Name, PackedStorage<Name>>(id);
}

#[test]
#[should_panic(expected = "choose it before the first entity")]
fn a_storage_cannot_be_chosen_once_an_entity_has_the_component() {
    let (mut world, mut index) = tree_world();
    // `ExternalId` is already in an entity.
    add_node(&mut world, &mut index, 0);

    world.store_in::<ExternalId, PlainStorage<ExternalId>>();
}

#[test]
#[should_panic(expected = "cannot be global")]
fn a_component_in_a_chosen_storage_cannot_be_global() {
    let mut world = AppendWorld::default();
    world.store_in::<crate::Color, PlainStorage<crate::Color>>();
    world.add_global(crate::Color::default());
}

#[test]
fn a_component_without_a_choice_is_unaffected() {
    let (mut world, mut index) = tree_world();
    let id = add_node(&mut world, &mut index, 3);

    // `ExternalId` was never chosen, so the ordinary accessors work.
    assert_eq!(world.get::<ExternalId>(id), Some(&ExternalId(3)));
    assert_eq!(world.iter::<ExternalId>().count(), 1);
    assert!(world.get_mut::<ExternalId>(id).is_err(), "it is frozen");
}
