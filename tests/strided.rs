//! Tests for the `strided` feature: component slices are strided views rather than native
//! slices, so storages are free to lay components out with any stride.
#![cfg(feature = "strided")]

use std::{mem::offset_of, ptr::NonNull};

use legion::{
    storage::{
        next_component_version, ComponentIndex, ComponentSlice, ComponentSliceMut, SliceView,
        SliceViewMut, Strided, StridedMut,
    },
    *,
};

/// An archetype laid out as an array of records, as an interleaved storage would.
#[repr(C)]
#[derive(Debug, Clone, PartialEq)]
struct Record {
    id: u32,
    value: u64,
}

fn records() -> Vec<Record> {
    (0..4)
        .map(|id| {
            Record {
                id,
                value: u64::from(id) * 10,
            }
        })
        .collect()
}

fn values(records: &[Record]) -> Strided<'_, u64> {
    let base = records
        .as_ptr()
        .wrapping_byte_add(offset_of!(Record, value));
    unsafe {
        Strided::from_raw_parts(
            NonNull::new(base.cast_mut().cast()).unwrap(),
            records.len(),
            size_of::<Record>(),
        )
    }
}

fn values_mut(records: &mut [Record]) -> StridedMut<'_, u64> {
    let len = records.len();
    let base = records
        .as_mut_ptr()
        .wrapping_byte_add(offset_of!(Record, value));
    unsafe {
        StridedMut::from_raw_parts(NonNull::new(base.cast()).unwrap(), len, size_of::<Record>())
    }
}

#[test]
fn queries_yield_strided_views() {
    let mut world = World::default();
    world.extend(vec![(1u32, true), (2u32, false), (3u32, true)]);

    let mut query = <&u32>::query();
    for chunk in query.iter_chunks(&world) {
        let view: SliceView<u32> = chunk.component_slice::<u32>().unwrap();
        let _: Strided<u32> = view;
        assert_eq!(view.stride(), size_of::<u32>());
        assert!(view.as_contiguous().is_some());
    }

    let total: u32 = query.iter(&world).sum();
    assert_eq!(total, 6);
}

#[test]
fn entities_are_strided_views_too() {
    let mut world = World::default();
    let entity = world.push((7u32,));

    let mut query = <(Entity, &u32)>::query();
    for chunk in query.iter_chunks(&world) {
        let (entities, values): (Strided<Entity>, Strided<u32>) = chunk.get_components();
        assert_eq!(entities.iter().copied().collect::<Vec<_>>(), [entity]);
        assert_eq!(values.iter().copied().collect::<Vec<_>>(), [7]);
    }
}

#[test]
fn mutable_chunks_yield_strided_views() {
    let mut world = World::default();
    world.extend(vec![(1u32, true), (2u32, false)]);

    let mut query = <&mut u32>::query();
    for mut chunk in query.iter_chunks_mut(&mut world) {
        let mut view: SliceViewMut<u32> = chunk.component_slice_mut::<u32>().unwrap();
        for value in view.iter_mut() {
            *value *= 10;
        }
        view[0] += 1;
    }

    let mut query = <&u32>::query();
    let mut found: Vec<u32> = query.iter(&world).copied().collect();
    found.sort_unstable();
    assert_eq!(found, [11, 20]);
}

#[test]
fn optional_components_are_strided_views() {
    let mut world = World::default();
    world.push((1u32, 5u8));
    world.push((2u32,));

    let mut query = <(&u32, Option<&u8>)>::query();
    let mut with = 0;
    let mut without = 0;
    for chunk in query.iter_chunks(&world) {
        let (_, small): (Strided<u32>, Option<Strided<u8>>) = chunk.get_components();
        match small {
            Some(small) => with += small.len(),
            None => without += 1,
        }
    }
    assert_eq!((with, without), (1, 1));
}

#[test]
fn component_slice_reads_a_non_contiguous_layout() {
    let records = records();
    let version = next_component_version();
    let slice = ComponentSlice::new(values(&records), &version);

    assert_eq!(slice.len(), 4);
    assert!(!slice.is_empty());
    assert_eq!(slice.get(2), Some(&20));
    assert_eq!(slice.get(4), None);
    assert_eq!(slice[ComponentIndex::new(3)], 30);
    assert_eq!(slice.iter().copied().collect::<Vec<_>>(), [0, 10, 20, 30]);
    assert_eq!(slice.into_get(1), Some(&10));
}

#[test]
fn component_slice_mut_writes_a_non_contiguous_layout() {
    let mut records = records();
    let initial = next_component_version();
    let mut version = initial;

    {
        let mut slice = ComponentSliceMut::new(values_mut(&mut records), &mut version);
        slice[ComponentIndex::new(0)] = 7;
    }
    assert_eq!(
        version, initial,
        "writing through IndexMut does not bump the version"
    );

    *ComponentSliceMut::new(values_mut(&mut records), &mut version)
        .into_get_mut(3)
        .unwrap() = 9;
    assert!(
        version > initial,
        "consuming the accessor bumps the version"
    );

    let before = version;
    for value in ComponentSliceMut::new(values_mut(&mut records), &mut version) {
        *value += 1;
    }
    assert!(version > before);

    assert_eq!(
        records.iter().map(|r| r.value).collect::<Vec<_>>(),
        [8, 11, 21, 10]
    );
    // the interleaved field is left alone
    assert_eq!(
        records.iter().map(|r| r.id).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
}

#[test]
fn into_strided_hands_back_the_view() {
    let records = records();
    let version = next_component_version();
    let view = ComponentSlice::new(values(&records), &version).into_strided();

    assert_eq!(view.stride(), size_of::<Record>());
    assert!(view.as_contiguous().is_none());
}
