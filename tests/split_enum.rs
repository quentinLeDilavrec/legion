//! `split_enum!` and `EnumStorage`, used the way another crate would.

use legion::internals::storage::{
    archetype::ArchetypeIndex,
    component::ComponentTypeId,
    split_enum::{EnumStorage, SplitEnum},
    Components, PackOptions,
};

legion::split_enum! {
    /// A tree node, whose children are in the next `len` nodes.
    #[derive(Clone, Debug, PartialEq)]
    pub enum Children {
        Leaf,
        One(u64),
        Few { first: u64, len: u8 },
        Many([u64; 16]),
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

#[test]
fn the_generated_items_are_usable_from_another_crate() {
    assert_eq!(Children::PAYLOAD.len(), 4);
    assert_eq!(Children::Leaf.variant(), 0);
    assert!(matches!(Children::One(3).view(), ChildrenRef::One(3)));
    let _columns = ChildrenColumns::default();
}

#[test]
fn packing_through_components_splits_a_tree_of_mostly_leaves() {
    let mut components = Components::default();
    let type_id = ComponentTypeId::of::<Children>();
    let storage =
        components.get_or_insert_with(type_id, || Box::new(EnumStorage::<Children>::default()));
    storage.insert_archetype(ArchetypeIndex(0), None);

    let expected = nodes(1000);
    let mut values = expected.clone();
    // Safety: the storage takes the elements, so the vec only frees its buffer.
    unsafe {
        storage.extend_memcopy_raw(
            ArchetypeIndex(0),
            values.as_ptr().cast::<u8>(),
            values.len(),
        );
        values.set_len(0);
    }

    components.pack(&PackOptions::force());

    let storage = components
        .get(type_id)
        .unwrap()
        .downcast_ref::<EnumStorage<Children>>()
        .unwrap();
    assert!(storage.buffer(ArchetypeIndex(0)).unwrap().is_split());
    let read: Vec<_> = storage
        .get(ArchetypeIndex(0))
        .unwrap()
        .iter()
        .map(to_owned)
        .collect();
    assert_eq!(read, expected);
}
