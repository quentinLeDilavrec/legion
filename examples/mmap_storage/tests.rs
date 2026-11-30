use legion::internals::storage::{
    archetype::ArchetypeIndex, component::ComponentTypeId, ComponentIndex, ComponentStorage,
    Components, PackOptions, UnknownComponentStorage,
};

use crate::{
    mapped::{insert_archetype_in, MappedStorage, Pod},
    Pos, ScratchDir,
};

fn pos(i: u32) -> Pos {
    Pos {
        x: i as f32,
        y: -(i as f32),
    }
}

fn poses(range: std::ops::Range<u32>) -> Vec<Pos> {
    range.map(pos).collect()
}

fn storage_in<T: Pod>(dir: &ScratchDir, archetypes: u32) -> MappedStorage<T> {
    let mut storage = MappedStorage::<T>::default();
    for i in 0..archetypes {
        insert_archetype_in(&mut storage, dir.path(), "col", ArchetypeIndex(i));
    }
    storage
}

fn push<T: Pod>(storage: &mut MappedStorage<T>, archetype: u32, values: &[T]) {
    // Safety: the elements are `Copy`, so the slice keeps valid ones.
    unsafe { storage.extend_memcopy(ArchetypeIndex(archetype), values.as_ptr(), values.len()) };
}

fn read<T: Pod>(storage: &MappedStorage<T>, archetype: u32) -> Vec<T> {
    storage
        .get(ArchetypeIndex(archetype))
        .unwrap()
        .into_iter()
        .copied()
        .collect()
}

fn file(dir: &ScratchDir, archetype: u32) -> std::path::PathBuf {
    dir.path().join(format!("col-{archetype}.col"))
}

#[test]
fn growing_keeps_the_contents() {
    let dir = ScratchDir::new("mmap_growth");
    let mut storage = storage_in::<Pos>(&dir, 1);
    let mut expected = Vec::new();
    for i in 0..10_000 {
        push(&mut storage, 0, &[pos(i)]);
        expected.push(pos(i));
    }
    assert_eq!(read(&storage, 0), expected);
}

#[test]
fn a_big_push_is_one_growth() {
    let dir = ScratchDir::new("mmap_big");
    let mut storage = storage_in::<Pos>(&dir, 1);
    let values = poses(0..200_000);
    push(&mut storage, 0, &values);
    assert_eq!(read(&storage, 0), values);
}

#[test]
fn the_elements_are_in_the_file() {
    let dir = ScratchDir::new("mmap_file");
    let mut storage = storage_in::<Pos>(&dir, 1);
    assert!(!file(&dir, 0).exists(), "an empty archetype needs no file");

    push(&mut storage, 0, &poses(0..100));

    let bytes = std::fs::read(file(&dir, 0)).unwrap();
    assert_eq!(&bytes[..8], b"LEGIONMP");
    assert!(bytes.len() >= 32 + 100 * std::mem::size_of::<Pos>());
    // The first element follows the 32-byte header.
    assert_eq!(&bytes[32..36], &0f32.to_le_bytes());
    assert_eq!(&bytes[40..44], &1f32.to_le_bytes());
}

#[test]
fn each_archetype_has_a_file_of_its_own() {
    let dir = ScratchDir::new("mmap_two");
    let mut storage = storage_in::<Pos>(&dir, 2);
    push(&mut storage, 0, &poses(0..5));
    push(&mut storage, 1, &poses(100..103));

    assert_eq!(read(&storage, 0), poses(0..5));
    assert_eq!(read(&storage, 1), poses(100..103));
    assert!(file(&dir, 0).exists() && file(&dir, 1).exists());
}

#[test]
fn swap_remove_matches_a_vec() {
    let dir = ScratchDir::new("mmap_remove");
    let mut storage = storage_in::<Pos>(&dir, 1);
    let mut model = poses(0..50);
    push(&mut storage, 0, &model);

    for index in [0, 48, 10, 10, 0, 40] {
        model.swap_remove(index);
        storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(index));
        assert_eq!(read(&storage, 0), model);
    }
}

#[test]
fn a_file_is_adopted_by_a_new_storage() {
    let dir = ScratchDir::new("mmap_reopen");
    {
        let mut storage = storage_in::<Pos>(&dir, 1);
        push(&mut storage, 0, &poses(0..1000));
    }

    let mut reopened = storage_in::<Pos>(&dir, 1);
    assert_eq!(read(&reopened, 0), poses(0..1000));

    // Appending goes on after what was there, and is there for the next one.
    push(&mut reopened, 0, &poses(1000..1010));
    drop(reopened);
    let again = storage_in::<Pos>(&dir, 1);
    assert_eq!(read(&again, 0), poses(0..1010));
}

#[test]
#[should_panic(expected = "element size")]
fn a_file_of_another_element_type_is_refused() {
    let dir = ScratchDir::new("mmap_mismatch");
    {
        let mut storage = storage_in::<u64>(&dir, 1);
        push(&mut storage, 0, &[1, 2, 3]);
    }
    drop(storage_in::<u32>(&dir, 1));
}

#[test]
#[should_panic(expected = "not a mapped array")]
fn a_file_which_is_not_a_mapped_array_is_refused() {
    let dir = ScratchDir::new("mmap_garbage");
    std::fs::write(file(&dir, 0), [7u8; 100]).unwrap();
    drop(storage_in::<u32>(&dir, 1));
}

/// Without a name, the elements go to an anonymous file in the temporary directory.
#[test]
fn an_unnamed_archetype_spills_to_an_anonymous_file() {
    let mut storage = MappedStorage::<u64>::default();
    storage.insert_archetype(ArchetypeIndex(0), None);
    let values: Vec<u64> = (0..100_000).collect();
    push(&mut storage, 0, &values);
    assert_eq!(read(&storage, 0), values);
}

#[test]
fn zero_sized_elements_need_no_file() {
    let dir = ScratchDir::new("mmap_zst");
    let mut storage = storage_in::<()>(&dir, 1);
    push(&mut storage, 0, &[(), (), ()]);
    storage.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));
    assert_eq!(read(&storage, 0).len(), 2);
    assert!(!file(&dir, 0).exists());
}

#[test]
fn transfer_into_an_empty_archetype_moves_the_elements() {
    let dir = ScratchDir::new("mmap_transfer_fast");
    let mut src = storage_in::<Pos>(&dir, 1);
    push(&mut src, 0, &poses(0..10));
    let other = ScratchDir::new("mmap_transfer_fast_dst");
    let mut dst = storage_in::<Pos>(&other, 1);

    src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

    assert_eq!(read(&dst, 0), poses(0..10));
    assert!(read(&src, 0).is_empty());
}

/// The slow path copies into the destination and then empties the source, whose file must not
/// keep the elements, or the next storage to adopt it would have them twice.
#[test]
fn transfer_into_a_non_empty_archetype_empties_the_source_file() {
    let src_dir = ScratchDir::new("mmap_transfer_src");
    let dst_dir = ScratchDir::new("mmap_transfer_dst");
    let mut src = storage_in::<Pos>(&src_dir, 1);
    let mut dst = storage_in::<Pos>(&dst_dir, 1);
    push(&mut src, 0, &poses(0..3));
    push(&mut dst, 0, &poses(100..101));

    src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

    assert_eq!(read(&dst, 0), [pos(100), pos(0), pos(1), pos(2)]);
    assert!(read(&src, 0).is_empty());
    assert_eq!(std::fs::metadata(file(&src_dir, 0)).unwrap().len(), 0);
    drop(src);
    assert!(read(&storage_in::<Pos>(&src_dir, 1), 0).is_empty());
}

#[test]
fn move_component_between_archetypes() {
    let dir = ScratchDir::new("mmap_move");
    let mut storage = storage_in::<Pos>(&dir, 2);
    push(&mut storage, 0, &poses(0..3));
    push(&mut storage, 1, &poses(10..11));

    storage.move_component(ArchetypeIndex(0), ComponentIndex::new(0), ArchetypeIndex(1));

    assert_eq!(read(&storage, 0), [pos(2), pos(1)]);
    assert_eq!(read(&storage, 1), [pos(10), pos(0)]);
}

#[test]
fn it_works_inside_components_and_packing_leaves_it_alone() {
    let dir = ScratchDir::new("mmap_components");
    let type_id = ComponentTypeId::of::<Pos>();
    let mut components = Components::default();
    let storage =
        components.get_or_insert_with(type_id, || Box::new(MappedStorage::<Pos>::default()));
    insert_archetype_in(storage, dir.path(), "col", ArchetypeIndex(0));
    assert!(storage.as_packable().is_some());

    let mapped = components
        .get_mut(type_id)
        .unwrap()
        .downcast_mut::<MappedStorage<Pos>>()
        .unwrap();
    push(mapped, 0, &poses(0..100));

    components.pack(&PackOptions::force());

    let mapped = components
        .get(type_id)
        .unwrap()
        .downcast_ref::<MappedStorage<Pos>>()
        .unwrap();
    assert_eq!(read(mapped, 0), poses(0..100));
}

/// Documents a gap: the storage counts the elements it was given, not the ones a layout adopted,
/// so removing more than were appended since goes below zero. Overflow is only checked in debug
/// builds.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "overflow")]
fn removing_adopted_elements_trips_the_storages_count() {
    let dir = ScratchDir::new("mmap_gap");
    {
        let mut storage = storage_in::<Pos>(&dir, 1);
        push(&mut storage, 0, &poses(0..3));
    }
    let mut reopened = storage_in::<Pos>(&dir, 1);
    reopened.swap_remove(ArchetypeIndex(0), ComponentIndex::new(0));
}
