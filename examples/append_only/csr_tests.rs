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
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    for list in [vec![1u32, 2], vec![], vec![3], vec![4, 5, 6]] {
        world.insert((list,));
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
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    let expected = lists(40);
    let ids: Vec<_> = expected
        .iter()
        .map(|list| world.insert((list.clone(),)))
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

// ---- Without a key ----

/// A graph needs no index: a node is its position, and an edge is that position.
#[test]
fn a_graph_needs_no_key_or_map() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();

    // Node i points at older nodes only, by number.
    let nodes: Vec<_> = (0..100u32)
        .map(|i| world.insert(((i.saturating_sub(3)..i).rev().collect::<Vec<u32>>(),)))
        .collect();

    for (i, id) in nodes.iter().enumerate() {
        assert_eq!(
            (id.archetype().0, id.index()),
            (0, i),
            "the ID is the number"
        );
    }
    // Walk the graph from the last node along its first edge, reading the flat arrays only.
    let graph = world.csr::<u32>(ArchetypeIndex(0)).unwrap();
    let (offsets, edges) = (graph.offsets(), graph.values());
    let mut node = 99usize;
    let mut path = vec![node];
    while offsets[node] < offsets[node + 1] {
        node = edges[offsets[node] as usize] as usize;
        path.push(node);
    }
    assert_eq!(
        path.len(),
        100,
        "each node's first edge is the node just before it"
    );
    assert_eq!(world.get_csr::<u32>(nodes[5]), Some(&[4, 3, 2][..]));
}

/// Nothing is deduplicated: two identical nodes are two nodes.
#[test]
fn an_unkeyed_insert_does_not_deduplicate() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();

    let a = world.insert((vec![1u32],));
    let b = world.insert((vec![1u32],));

    assert_ne!(a, b);
    assert_eq!(world.len(), 2);
}

/// Keyed and unkeyed entities share a world, and an archetype: only the keyed ones are in an
/// index.
#[test]
fn keyed_and_unkeyed_entities_share_a_world() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.freeze::<Vec<u32>>();
    let mut index = UniqueIndex::<Vec<u32>>::new();

    let loose = world.insert((vec![1u32, 2],));
    let keyed = world.insert_unique(&mut index, (vec![1u32, 2],), |key| {
        key.get::<Vec<u32>>().clone()
    });

    // The index never saw the first one, so the same list is a new entity for it.
    assert!(keyed.is_new());
    assert_ne!(keyed.id(), loose);
    assert_eq!(index.get(&vec![1u32, 2]), Some(keyed.id()));
    assert_eq!(index.len(), 1);
    assert_eq!(
        world.get_csr::<u32>(loose),
        world.get_csr::<u32>(keyed.id())
    );
}

// ---- Several archetypes ----

fn pos() -> Pos {
    Pos { x: 0.0, y: 0.0 }
}

/// Nodes with a position and nodes without are different archetypes, and every archetype has
/// its own offsets and its own indexes: a `u32` edge could be a node of either.
#[test]
fn a_u32_edge_is_a_position_in_one_archetype_only() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    let plain = world.insert((Vec::<u32>::new(),));
    let placed = world.insert((vec![0u32], pos()));

    // Both are the first node of their archetype, and the edge `0` of the second one names...
    assert_eq!((plain.index(), placed.index()), (0, 0));
    assert_ne!(plain.archetype(), placed.archetype());
    // ...either of them: nothing says which, and nothing can check it.
    assert_eq!(world.get_csr::<u32>(placed), Some(&[0][..]));
    assert_eq!(world.archetype_count(), 2);
}

/// Edges which cross archetypes are `AppendId`s, which name an archetype too.
#[test]
fn edges_between_archetypes_are_ids() {
    let mut world = AppendWorld::default();
    world.store_csr::<AppendId>();
    // Interleaved kinds: 0 is plain, 1 placed, 2 plain, 3 placed. Each points back.
    let a0 = world.insert((Vec::<AppendId>::new(),));
    let b0 = world.insert((vec![a0], pos()));
    let a1 = world.insert((vec![b0],));
    let b1 = world.insert((vec![a1, b0], pos()));

    assert_eq!(world.archetype_count(), 2);
    // Walk everything reachable from `b1`, across both archetypes.
    let mut seen = vec![b1];
    let mut next = 0;
    while next < seen.len() {
        for edge in world.get_csr::<AppendId>(seen[next]).unwrap() {
            if !seen.contains(edge) {
                seen.push(*edge);
            }
        }
        next += 1;
    }
    seen.sort();
    let mut expected = vec![a0, b0, a1, b1];
    expected.sort();
    assert_eq!(seen, expected);
    // Each archetype has its own CSR block.
    assert_eq!(
        world.csr::<AppendId>(a0.archetype()).unwrap().offsets(),
        [0, 0, 1]
    );
    assert_eq!(
        world.csr::<AppendId>(b0.archetype()).unwrap().offsets(),
        [0, 1, 3]
    );
}

/// A dense numbering puts the archetypes one after the other.
#[test]
fn a_dense_index_numbers_every_entity_once() {
    let mut world = AppendWorld::default();
    world.store_csr::<AppendId>();
    let a0 = world.insert((Vec::<AppendId>::new(),));
    let b0 = world.insert((vec![a0], pos()));
    let a1 = world.insert((vec![b0],));
    let b1 = world.insert((vec![a1, b0], pos()));
    let ids = [a0, a1, b0, b1];

    let dense = world.dense_index();

    assert_eq!(dense.len(), 4);
    for (n, id) in ids.iter().enumerate() {
        assert_eq!(dense.number(*id), Some(n), "{id}");
        assert_eq!(dense.id(n), Some(*id));
    }
    assert_eq!(dense.id(4), None);
    assert_eq!(dense.number(AppendId::from_u64((7 << 32) | 3)), None);

    // Use it for what it is for: the in-degree of every node, in one array.
    let mut cited = vec![0u32; dense.len()];
    for archetype in 0..world.archetype_count() {
        let graph = world
            .csr::<AppendId>(ArchetypeIndex(archetype as u32))
            .unwrap();
        for edge in graph.values() {
            cited[dense.number(*edge).unwrap()] += 1;
        }
    }
    assert_eq!(cited, [1, 1, 2, 0], "a0, a1, b0, b1");
}

/// The numbering stays dense when a component is added to the whole world, which rebuilds the
/// archetypes: three entities in three archetypes get 0, 1 and 2.
#[test]
fn a_dense_index_is_dense_after_add_global() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    let a = world.insert((vec![1u32],));
    let b = world.insert((vec![2u32], pos()));
    world.add_global(crate::Color::default());
    let c = world.insert((vec![3u32], pos(), crate::Color::default()));

    let dense = world.dense_index();

    let numbers: Vec<_> = [a, b, c]
        .iter()
        .map(|id| dense.number(*id).unwrap())
        .collect();
    let mut sorted = numbers.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted, [0, 1, 2], "dense, with no gaps and no repeats");
    for id in [a, b, c] {
        assert_eq!(dense.id(dense.number(id).unwrap()), Some(id));
    }
}

/// The numbering does not outlive an insert, which would shift it: that is a borrow error. This
/// shows the shift the borrow protects from.
#[test]
fn numbers_shift_when_an_earlier_archetype_grows() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();
    world.insert((Vec::<u32>::new(),));
    let placed = world.insert((Vec::<u32>::new(), pos()));
    let before = world.dense_index().number(placed).unwrap();

    world.insert((Vec::<u32>::new(),)); // the first archetype grows

    let after = world.dense_index().number(placed).unwrap();
    assert_eq!(after, before + 1);
    assert_eq!(placed.index(), 0, "the ID did not change");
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
