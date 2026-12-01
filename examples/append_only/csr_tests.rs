//! `CsrStorage` in an append-only world: the lists are `n + 1` offsets and one flat array, and
//! nothing can be removed.

use legion::{
    internals::storage::{
        archetype::ArchetypeIndex, list::ListStorage, ComponentIndex, UnknownComponentStorage,
    },
    split_enum,
};

use crate::{
    csr::CsrStorage,
    id::AppendId,
    index::{Inserted, UniqueIndex},
    world::AppendWorld,
    ExternalId, Pos,
};

fn csr_world() -> (AppendWorld, UniqueIndex<ExternalId>) {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.freeze::<ExternalId>();
    (world, UniqueIndex::new())
}

fn add(
    world: &mut AppendWorld,
    index: &mut UniqueIndex<ExternalId>,
    i: u64,
    list: Vec<u32>,
) -> AppendId {
    world
        .insert_unique(index, (ExternalId(i), list), |key| *key.get::<ExternalId>())
        .id()
}

/// Lists of lengths 0, 1, 2, 3, 0, 1, ...
fn lists(count: u32) -> Vec<Vec<u32>> {
    (0..count)
        .map(|i| (0..i % 4).map(|k| i * 10 + k).collect())
        .collect()
}

// ---- The layout ----

#[test]
fn the_lists_are_offsets_and_one_flat_array() {
    let (mut world, mut index) = csr_world();
    for (i, list) in [vec![1, 2], vec![], vec![3], vec![4, 5, 6]]
        .into_iter()
        .enumerate()
    {
        add(&mut world, &mut index, i as u64, list);
    }

    let graph = world.csr::<u32>(ArchetypeIndex(0)).unwrap();

    assert_eq!(graph.offsets(), [0, 2, 2, 3, 6]);
    assert_eq!(graph.values(), [1, 2, 3, 4, 5, 6]);
    assert_eq!(graph.len(), 4);
}

#[test]
fn an_empty_archetype_has_the_one_offset() {
    let mut storage = CsrStorage::<u32>::default();
    storage.insert_archetype(ArchetypeIndex(0), None);

    let graph = storage.get(ArchetypeIndex(0)).unwrap();

    assert_eq!(graph.offsets(), [0]);
    assert!(graph.is_empty());
    assert!(graph.get(0).is_none());
}

#[test]
fn lists_of_every_length_read_back_by_id() {
    let (mut world, mut index) = csr_world();
    let expected = lists(40);
    let ids: Vec<_> = expected
        .iter()
        .enumerate()
        .map(|(i, list)| add(&mut world, &mut index, i as u64, list.clone()))
        .collect();

    for (id, list) in ids.iter().zip(&expected) {
        assert_eq!(world.get_csr::<u32>(*id), Some(&list[..]));
    }
    let graph = world.csr::<u32>(ArchetypeIndex(0)).unwrap();
    let all: Vec<_> = graph.iter().map(<[u32]>::to_vec).collect();
    assert_eq!(all, expected);
    assert_eq!(graph.offsets().len(), 41, "n + 1 offsets, 4 bytes each");
}

/// The same lists in a `ListStorage` and in a `CsrStorage`: the CSR one only has the offsets.
#[test]
fn it_holds_what_a_list_storage_holds_with_half_the_bookkeeping() {
    let expected = lists(200);
    let mut csr = CsrStorage::<u32>::default();
    let mut spans = ListStorage::<u32>::default();
    csr.insert_archetype(ArchetypeIndex(0), None);
    spans.insert_archetype(ArchetypeIndex(0), None);
    let fill = |storage: &mut dyn UnknownComponentStorage| {
        let mut lists = expected.clone();
        // Safety: the storage takes the vectors, so the outer vec only frees its own buffer.
        unsafe {
            storage.extend_memcopy_raw(ArchetypeIndex(0), lists.as_ptr().cast(), lists.len());
            lists.set_len(0);
        }
    };
    fill(&mut csr);
    fill(&mut spans);

    let csr = csr.get(ArchetypeIndex(0)).unwrap();
    let spans = spans.get(ArchetypeIndex(0)).unwrap();
    assert!(csr.iter().eq(spans.iter()));
    assert_eq!(csr.values(), spans.values());
    // 4 bytes of offset per list (and one more), against an 8-byte span.
    assert_eq!(std::mem::size_of_val(csr.offsets()), 4 * 201);
}

#[test]
fn archetypes_have_offsets_of_their_own() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.freeze::<ExternalId>();
    let mut index = UniqueIndex::<ExternalId>::new();
    let mut insert = |world: &mut AppendWorld, i: u64, list: Vec<u32>, with_pos: bool| {
        if with_pos {
            world
                .insert_unique(
                    &mut index,
                    (ExternalId(i), list, Pos { x: 0.0, y: 0.0 }),
                    |key| *key.get::<ExternalId>(),
                )
                .id()
        } else {
            world
                .insert_unique(&mut index, (ExternalId(i), list), |key| {
                    *key.get::<ExternalId>()
                })
                .id()
        }
    };
    let a = insert(&mut world, 0, vec![1, 2, 3], false);
    let b = insert(&mut world, 1, vec![4], true);
    let c = insert(&mut world, 2, vec![5, 6], false);

    assert_eq!(world.archetype_count(), 2);
    assert_eq!(world.get_csr::<u32>(a), Some(&[1, 2, 3][..]));
    assert_eq!(world.get_csr::<u32>(b), Some(&[4][..]));
    assert_eq!(world.get_csr::<u32>(c), Some(&[5, 6][..]));
    assert_eq!(
        world.csr::<u32>(a.archetype()).unwrap().offsets(),
        [0, 3, 5]
    );
    assert_eq!(world.csr::<u32>(b.archetype()).unwrap().offsets(), [0, 1]);
}

// ---- With the rest of the world ----

#[test]
fn a_global_component_does_not_move_the_lists() {
    let (mut world, mut index) = csr_world();
    let ids: Vec<_> = lists(10)
        .into_iter()
        .enumerate()
        .map(|(i, list)| add(&mut world, &mut index, i as u64, list))
        .collect();
    let before = world
        .csr::<u32>(ids[0].archetype())
        .unwrap()
        .offsets()
        .to_vec();

    world.add_global(crate::Color::default());

    assert_eq!(world.entities().collect::<Vec<_>>(), ids);
    assert_eq!(
        world.csr::<u32>(ids[0].archetype()).unwrap().offsets(),
        before
    );
    assert_eq!(world.get_csr::<u32>(ids[9]), Some(&lists(10)[9][..]));
}

/// Equal lists are one node, as with any frozen component which keys an index.
#[test]
fn a_frozen_list_can_key_an_index() {
    let mut world = AppendWorld::default();
    world.store_csr::<AppendId>();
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

    assert_eq!(b, Inserted::Existing(a.id()));
    assert_eq!(world.csr::<AppendId>(a.id().archetype()).unwrap().len(), 2);
}

split_enum! {
    #[derive(Clone, Debug, PartialEq)]
    enum Shape {
        Dot,
        Wide([u64; 4]),
    }
}

#[test]
fn it_lives_with_an_enum_storage_on_one_entity() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.store_enum::<Shape>();
    world.freeze::<ExternalId>();
    let mut index = UniqueIndex::<ExternalId>::new();
    let id = world
        .insert_unique(
            &mut index,
            (ExternalId(1), vec![1u32, 2, 3], Shape::Wide([7; 4])),
            |key| *key.get::<ExternalId>(),
        )
        .id();

    assert_eq!(world.get_csr::<u32>(id), Some(&[1, 2, 3][..]));
    assert!(matches!(
        world.get_enum::<Shape>(id),
        Some(ShapeRef::Wide(&[7, 7, 7, 7]))
    ));
}

// ---- Append-only ----

/// Offsets cannot describe an entity removed from the middle, so the storage refuses.
#[test]
#[should_panic(expected = "append-only")]
fn removing_an_entity_is_refused() {
    let mut storage = CsrStorage::<u32>::default();
    storage.insert_archetype(ArchetypeIndex(0), None);
    let mut lists = lists(5);
    // Safety: the storage takes the vectors, so the outer vec only frees its own buffer.
    unsafe {
        storage.extend_memcopy_raw(ArchetypeIndex(0), lists.as_ptr().cast(), lists.len());
        lists.set_len(0);
    }

    storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(1));
}

#[test]
#[should_panic(expected = "append-only")]
fn moving_one_list_to_another_archetype_is_refused() {
    let mut storage = CsrStorage::<u32>::default();
    storage.insert_archetype(ArchetypeIndex(0), None);
    storage.insert_archetype(ArchetypeIndex(1), None);

    storage.move_component(ArchetypeIndex(0), ComponentIndex::new(0), ArchetypeIndex(1));
}

/// Moving a whole archetype leaves nothing in a middle, and rebases the offsets.
#[test]
fn a_whole_archetype_can_be_moved() {
    for resident in [false, true] {
        let mut src = CsrStorage::<u32>::default();
        let mut dst = CsrStorage::<u32>::default();
        src.insert_archetype(ArchetypeIndex(0), None);
        dst.insert_archetype(ArchetypeIndex(0), None);
        let push = |storage: &mut CsrStorage<u32>, mut lists: Vec<Vec<u32>>| {
            // Safety: as above.
            unsafe {
                storage.extend_memcopy_raw(ArchetypeIndex(0), lists.as_ptr().cast(), lists.len());
                lists.set_len(0);
            }
        };
        push(&mut src, vec![vec![1, 2], vec![], vec![3]]);
        if resident {
            push(&mut dst, vec![vec![9, 9, 9]]);
        }

        src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

        let moved = dst.get(ArchetypeIndex(0)).unwrap();
        if resident {
            assert_eq!(moved.offsets(), [0, 3, 5, 5, 6]);
            assert_eq!(moved.values(), [9, 9, 9, 1, 2, 3]);
        } else {
            assert_eq!(moved.offsets(), [0, 2, 2, 3]);
        }
        assert!(src.get(ArchetypeIndex(0)).unwrap().is_empty());
    }
}

// ---- Read-only and loud ----

#[test]
fn there_is_no_raw_access_to_the_lists() {
    let (mut world, mut index) = csr_world();
    add(&mut world, &mut index, 0, vec![1]);
    let storage = world.storage::<Vec<u32>, CsrStorage<u32>>().unwrap();

    assert!(storage.get_raw(ArchetypeIndex(0)).is_none());
    assert!(unsafe { storage.get_mut_raw(ArchetypeIndex(0)) }.is_none());
}

#[test]
#[should_panic(expected = "not in its `Component::Storage`")]
fn a_list_cannot_be_borrowed_mutably() {
    let (mut world, mut index) = csr_world();
    let id = add(&mut world, &mut index, 0, vec![1]);

    let _ = world.get_mut::<Vec<u32>>(id);
}

#[test]
#[should_panic(expected = "is stored in a")]
fn reading_csr_lists_as_a_list_storage_panics() {
    let (mut world, mut index) = csr_world();
    let id = add(&mut world, &mut index, 0, vec![1]);

    let _ = world.get_list::<u32>(id);
}

#[test]
#[should_panic(expected = "already to be kept in a")]
fn the_two_list_storages_cannot_both_be_chosen() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.store_list::<u32>();
}

#[test]
fn choosing_the_same_storage_twice_is_harmless() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.store_csr::<u32>();
}
