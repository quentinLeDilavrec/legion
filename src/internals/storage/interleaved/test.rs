use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

#[derive(Debug, Clone, Copy, PartialEq)]
struct A(u8);
#[derive(Debug, Clone, Copy, PartialEq)]
struct B(u64);
#[derive(Debug, Clone, Copy, PartialEq)]
struct C(u16);
#[derive(Debug, Clone, Copy, PartialEq)]
struct Z;
#[derive(Debug, Clone, Copy, PartialEq)]
struct Y;

/// Components of an `A`, `B`, `C` group: offsets 0, 8 and 16 in records of 24 bytes.
fn abc() -> Components {
    let mut components = Components::default();
    InterleavedLayout::new()
        .field::<A>()
        .field::<B>()
        .field::<C>()
        .install(&mut components);
    components
}

/// A group of `B` alone, which is an ordinary contiguous storage.
fn b_only() -> Components {
    let mut components = Components::default();
    InterleavedLayout::new()
        .field::<B>()
        .install(&mut components);
    components
}

fn storage<T: Component>(components: &Components) -> &InterleavedStorage<T> {
    components
        .get(ComponentTypeId::of::<T>())
        .unwrap()
        .downcast_ref()
        .unwrap()
}

fn storage_mut<T: Component>(components: &mut Components) -> &mut InterleavedStorage<T> {
    components
        .get_mut(ComponentTypeId::of::<T>())
        .unwrap()
        .downcast_mut()
        .unwrap()
}

/// Gives an archetype a `T`, like a world does for each of the archetype's component types.
fn register<T: Component>(components: &mut Components, archetype: u32) {
    storage_mut::<T>(components).insert_archetype(ArchetypeIndex(archetype), None);
}

/// Appends components, like a world does with a contiguous array per component type.
fn push<T: Component>(components: &mut Components, archetype: u32, items: Vec<T>) {
    let mut items = std::mem::ManuallyDrop::new(items);
    unsafe {
        storage_mut::<T>(components).extend_memcopy(
            ArchetypeIndex(archetype),
            items.as_ptr(),
            items.len(),
        );
        // The components now belong to the storage; only free the vector's buffer.
        items.set_len(0);
        std::mem::ManuallyDrop::drop(&mut items);
    }
}

fn read<T: Component + Copy>(components: &Components, archetype: u32) -> Vec<T> {
    storage::<T>(components)
        .get(ArchetypeIndex(archetype))
        .unwrap()
        .iter()
        .copied()
        .collect()
}

fn view<T: Component>(components: &Components, archetype: u32) -> Strided<'_, T> {
    storage::<T>(components)
        .get(ArchetypeIndex(archetype))
        .unwrap()
        .into_strided()
}

fn addr<T>(value: &T) -> usize {
    std::ptr::from_ref(value).addr()
}

/// An `abc` world with one archetype of `n` entities `(A(i), B(10 i), C(100 i))`.
fn filled(n: u32) -> Components {
    let mut c = abc();
    register::<A>(&mut c, 0);
    register::<B>(&mut c, 0);
    register::<C>(&mut c, 0);
    push(&mut c, 0, (0..n).map(|i| A(i as u8)).collect());
    push(&mut c, 0, (0..n).map(|i| B(u64::from(i) * 10)).collect());
    push(
        &mut c,
        0,
        (0..n).map(|i| C((i as u16).wrapping_mul(100))).collect(),
    );
    c
}

/// Removes an entity like `World::remove` does: from every component type in turn.
fn remove_entity(components: &mut Components, archetype: u32, index: usize) {
    let (archetype, index) = (ArchetypeIndex(archetype), ComponentIndex(index));
    storage_mut::<A>(components).swap_remove(archetype, index);
    storage_mut::<B>(components).swap_remove(archetype, index);
    storage_mut::<C>(components).swap_remove(archetype, index);
}

#[test]
fn the_components_of_a_record_sit_next_to_each_other() {
    let c = filled(3);
    let (a, b, cc) = (view::<A>(&c, 0), view::<B>(&c, 0), view::<C>(&c, 0));

    assert_eq!((a.stride(), b.stride(), cc.stride()), (24, 24, 24));
    assert_eq!(addr(&b[0]) - addr(&a[0]), 8);
    assert_eq!(addr(&cc[0]) - addr(&b[0]), 8);
    assert_eq!(addr(&a[1]) - addr(&a[0]), 24);
    assert!(a.as_contiguous().is_none());

    assert_eq!(read::<A>(&c, 0), [A(0), A(1), A(2)]);
    assert_eq!(read::<B>(&c, 0), [B(0), B(10), B(20)]);
    assert_eq!(read::<C>(&c, 0), [C(0), C(100), C(200)]);
    for (i, b) in b.iter().enumerate() {
        assert_eq!(addr(b) % align_of::<B>(), 0, "record {i} is misaligned");
    }
}

#[test]
fn fields_are_laid_out_in_declaration_order() {
    let mut c = Components::default();
    InterleavedLayout::new()
        .field::<B>()
        .field::<A>()
        .install(&mut c);
    register::<A>(&mut c, 0);
    register::<B>(&mut c, 0);
    push(&mut c, 0, vec![A(1)]);
    push(&mut c, 0, vec![B(2)]);

    let (a, b) = (view::<A>(&c, 0), view::<B>(&c, 0));
    assert_eq!(addr(&a[0]) - addr(&b[0]), 8, "B comes first, then A");
    assert_eq!(b.stride(), 16);
}

#[test]
fn each_field_has_its_own_length() {
    let mut c = abc();
    register::<A>(&mut c, 0);
    register::<B>(&mut c, 0);
    register::<C>(&mut c, 0);
    push(&mut c, 0, vec![A(1), A(2), A(3)]);

    // `B` has been written to nothing yet, though the records exist
    assert_eq!(read::<A>(&c, 0).len(), 3);
    assert_eq!(read::<B>(&c, 0).len(), 0);

    push(&mut c, 0, vec![B(10), B(20)]);
    assert_eq!(read::<B>(&c, 0), [B(10), B(20)]);
    assert_eq!(read::<A>(&c, 0).len(), 3);
}

#[test]
fn removing_an_entity_removes_it_from_every_field() {
    let mut c = filled(4);
    remove_entity(&mut c, 0, 1);

    assert_eq!(read::<A>(&c, 0), [A(0), A(3), A(2)]);
    assert_eq!(read::<B>(&c, 0), [B(0), B(30), B(20)]);
    assert_eq!(read::<C>(&c, 0), [C(0), C(300), C(200)]);

    remove_entity(&mut c, 0, 2);
    remove_entity(&mut c, 0, 1);
    remove_entity(&mut c, 0, 0);
    assert!(read::<B>(&c, 0).is_empty());
}

#[test]
fn removing_from_one_field_leaves_the_others_alone() {
    let mut c = filled(3);
    storage_mut::<A>(&mut c).swap_remove(ArchetypeIndex(0), ComponentIndex(0));

    assert_eq!(read::<A>(&c, 0), [A(2), A(1)]);
    assert_eq!(read::<B>(&c, 0), [B(0), B(10), B(20)]);
    assert_eq!(read::<C>(&c, 0), [C(0), C(100), C(200)]);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn removing_past_the_end_panics() {
    let mut c = filled(2);
    storage_mut::<B>(&mut c).swap_remove(ArchetypeIndex(0), ComponentIndex(2));
}

#[test]
fn growing_keeps_every_field() {
    let mut c = abc();
    register::<A>(&mut c, 0);
    register::<B>(&mut c, 0);
    register::<C>(&mut c, 0);
    for i in 0..1000u32 {
        push(&mut c, 0, vec![A(i as u8)]);
        push(&mut c, 0, vec![B(u64::from(i))]);
        push(&mut c, 0, vec![C(i as u16)]);
    }

    let expected = |f: fn(u32) -> u64| (0..1000).map(f).collect::<Vec<_>>();
    let b: Vec<u64> = read::<B>(&c, 0).iter().map(|b| b.0).collect();
    assert_eq!(b, expected(u64::from));
    let a: Vec<u64> = read::<A>(&c, 0).iter().map(|a| u64::from(a.0)).collect();
    assert_eq!(a, expected(|i| u64::from(i as u8)));
    let cc: Vec<u64> = read::<C>(&c, 0).iter().map(|c| u64::from(c.0)).collect();
    assert_eq!(cc, expected(|i| u64::from(i as u16)));
}

#[test]
fn ensure_capacity_reserves_without_changing_the_contents() {
    let mut c = filled(2);
    storage_mut::<B>(&mut c).ensure_capacity(ArchetypeIndex(0), 100);

    assert_eq!(read::<A>(&c, 0), [A(0), A(1)]);
    assert_eq!(read::<B>(&c, 0), [B(0), B(10)]);
    push(&mut c, 0, (0..100).map(|i| B(i + 1000)).collect());
    assert_eq!(read::<B>(&c, 0).len(), 102);
    assert_eq!(read::<C>(&c, 0), [C(0), C(100)]);
}

#[test]
fn views_of_different_fields_can_be_written_at_the_same_time() {
    let c = filled(4);
    let archetype = ArchetypeIndex(0);
    // Safety: nothing else accesses the storages, and the fields are distinct.
    let (a, b, cc) = unsafe {
        (
            storage::<A>(&c).get_mut(archetype).unwrap().into_strided(),
            storage::<B>(&c).get_mut(archetype).unwrap().into_strided(),
            storage::<C>(&c).get_mut(archetype).unwrap().into_strided(),
        )
    };
    for ((a, b), cc) in a.into_iter().zip(b).zip(cc) {
        a.0 += 1;
        b.0 += 1;
        cc.0 += 1;
    }

    assert_eq!(read::<A>(&c, 0), [A(1), A(2), A(3), A(4)]);
    assert_eq!(read::<B>(&c, 0), [B(1), B(11), B(21), B(31)]);
    assert_eq!(read::<C>(&c, 0), [C(1), C(101), C(201), C(301)]);
}

#[test]
fn archetypes_are_kept_apart_and_ordered() {
    let mut c = b_only();
    register::<B>(&mut c, 0);
    register::<B>(&mut c, 1);
    // goes before the others when iterating
    storage_mut::<B>(&mut c).insert_archetype(ArchetypeIndex(2), Some(0));
    push(&mut c, 0, vec![B(10)]);
    push(&mut c, 1, vec![B(20), B(21)]);
    push(&mut c, 2, vec![B(30)]);

    assert_eq!(read::<B>(&c, 0), [B(10)]);
    assert_eq!(read::<B>(&c, 1), [B(20), B(21)]);
    assert_eq!(read::<B>(&c, 2), [B(30)]);
    let b = storage::<B>(&c);
    assert_eq!(b.len(), 3);
    let in_order: Vec<Vec<B>> = b
        .iter(0, 3)
        .map(|slice| slice.iter().copied().collect())
        .collect();
    assert_eq!(in_order, [vec![B(30)], vec![B(10)], vec![B(20), B(21)]]);
    assert!(b.get(ArchetypeIndex(9)).is_none());
}

#[test]
fn iter_mut_writes_through_the_records() {
    let c = filled(3);
    // Safety: nothing else accesses the storage.
    for slice in unsafe { storage::<B>(&c).iter_mut(0, 1) } {
        for value in slice {
            value.0 *= 2;
        }
    }
    assert_eq!(read::<B>(&c, 0), [B(0), B(20), B(40)]);
    assert_eq!(read::<A>(&c, 0), [A(0), A(1), A(2)]);
}

#[test]
fn writes_bump_the_version_of_the_written_field_only() {
    let mut c = filled(1);
    let version = |c: &Components| {
        (
            *storage::<A>(c).get(ArchetypeIndex(0)).unwrap().version,
            *storage::<B>(c).get(ArchetypeIndex(0)).unwrap().version,
        )
    };
    let (a, b) = version(&c);

    push(&mut c, 0, vec![B(1)]);
    let (a_after, b_after) = version(&c);
    assert_eq!(a_after, a);
    assert!(b_after > b);

    // reading does not
    assert_eq!(read::<B>(&c, 0), [B(0), B(1)]);
    assert_eq!(version(&c), (a_after, b_after));
}

#[test]
fn the_raw_accessors_only_describe_contiguous_components() {
    let c = filled(2);
    assert!(storage::<B>(&c).get_raw(ArchetypeIndex(0)).is_none());
    assert!(unsafe { storage::<B>(&c).get_mut_raw(ArchetypeIndex(0)) }.is_none());

    // a group of one is an ordinary contiguous array
    let mut alone = InterleavedStorage::<u32>::default();
    alone.insert_archetype(ArchetypeIndex(0), None);
    assert_eq!(alone.get_raw(ArchetypeIndex(0)).unwrap().1, 0);
    let values = [1u32, 2, 3];
    unsafe { alone.extend_memcopy(ArchetypeIndex(0), values.as_ptr(), 3) };
    let (ptr, len) = alone.get_raw(ArchetypeIndex(0)).unwrap();
    assert_eq!(len, 3);
    let first = alone.get(ArchetypeIndex(0)).unwrap().into_strided();
    assert_eq!(ptr.addr(), addr(&first[0]));
    assert!(alone
        .get(ArchetypeIndex(0))
        .unwrap()
        .into_strided()
        .as_contiguous()
        .is_some());
}

#[test]
fn zero_sized_components_share_records() {
    let mut c = Components::default();
    InterleavedLayout::new()
        .field::<A>()
        .field::<Z>()
        .install(&mut c);
    register::<A>(&mut c, 0);
    register::<Z>(&mut c, 0);
    push(&mut c, 0, vec![A(1), A(2), A(3)]);
    push(&mut c, 0, vec![Z, Z, Z]);

    assert_eq!(view::<Z>(&c, 0).len(), 3);
    storage_mut::<A>(&mut c).swap_remove(ArchetypeIndex(0), ComponentIndex(0));
    storage_mut::<Z>(&mut c).swap_remove(ArchetypeIndex(0), ComponentIndex(0));
    assert_eq!(read::<A>(&c, 0), [A(3), A(2)]);
    assert_eq!(view::<Z>(&c, 0).len(), 2);
}

#[test]
fn a_group_of_only_zero_sized_components_takes_no_memory() {
    let mut c = Components::default();
    InterleavedLayout::new()
        .field::<Z>()
        .field::<Y>()
        .install(&mut c);
    register::<Z>(&mut c, 0);
    register::<Y>(&mut c, 0);
    push(&mut c, 0, vec![Z; 1000]);
    push(&mut c, 0, vec![Y; 1000]);

    assert_eq!(view::<Z>(&c, 0).len(), 1000);
    assert_eq!(view::<Y>(&c, 0).stride(), 0);
}

#[test]
fn transfer_archetype_moves_a_field_between_worlds() {
    let mut src = filled(3);
    let mut dst = abc();
    for archetype_registration in [register::<A>, register::<B>, register::<C>] {
        archetype_registration(&mut dst, 0);
    }

    let src_a = storage_mut::<A>(&mut src);
    let dst_a = dst.get_mut(ComponentTypeId::of::<A>()).unwrap();
    src_a.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), dst_a);

    assert_eq!(read::<A>(&dst, 0), [A(0), A(1), A(2)]);
    assert!(read::<A>(&src, 0).is_empty());
    // the other fields move when their own storages are told to
    assert_eq!(read::<B>(&src, 0).len(), 3);
    assert!(read::<B>(&dst, 0).is_empty());
}

#[test]
fn transfer_archetype_appends_and_works_between_different_layouts() {
    let mut src = filled(3);
    // a group which only has `B`: a plain array, with a component already in it
    let mut dst = Components::default();
    InterleavedLayout::new().field::<B>().install(&mut dst);
    register::<B>(&mut dst, 0);
    push(&mut dst, 0, vec![B(99)]);

    let src_b = storage_mut::<B>(&mut src);
    let dst_b = dst.get_mut(ComponentTypeId::of::<B>()).unwrap();
    src_b.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), dst_b);

    assert_eq!(read::<B>(&dst, 0), [B(99), B(0), B(10), B(20)]);
    assert!(read::<B>(&src, 0).is_empty());
    assert_eq!(view::<B>(&dst, 0).stride(), 8);
    // the source can be used again
    push(&mut src, 0, vec![B(7)]);
    assert_eq!(read::<B>(&src, 0), [B(7)]);
}

#[test]
fn transfer_and_move_component() {
    let mut c = b_only();
    register::<B>(&mut c, 0);
    register::<B>(&mut c, 1);
    push(&mut c, 0, vec![B(1), B(2), B(3)]);
    push(&mut c, 1, vec![B(10)]);

    // within the storage
    storage_mut::<B>(&mut c).move_component(
        ArchetypeIndex(0),
        ComponentIndex(1),
        ArchetypeIndex(1),
    );
    assert_eq!(read::<B>(&c, 0), [B(1), B(3)]);
    assert_eq!(read::<B>(&c, 1), [B(10), B(2)]);

    // moving within an archetype changes nothing
    storage_mut::<B>(&mut c).move_component(
        ArchetypeIndex(0),
        ComponentIndex(0),
        ArchetypeIndex(0),
    );
    assert_eq!(read::<B>(&c, 0), [B(1), B(3)]);

    // to another storage
    let mut other = b_only();
    register::<B>(&mut other, 0);
    let dst = other.get_mut(ComponentTypeId::of::<B>()).unwrap();
    storage_mut::<B>(&mut c).transfer_component(
        ArchetypeIndex(0),
        ComponentIndex(0),
        ArchetypeIndex(0),
        dst,
    );
    assert_eq!(read::<B>(&c, 0), [B(3)]);
    assert_eq!(read::<B>(&other, 0), [B(1)]);
}

#[test]
#[should_panic(expected = "not an InterleavedStorage of the same type")]
fn transferring_to_a_different_storage_type_panics() {
    let mut src = filled(1);
    let mut dst = Components::default();
    InterleavedLayout::new().field::<C>().install(&mut dst);
    register::<C>(&mut dst, 0);

    let src_b = storage_mut::<B>(&mut src);
    let dst_c = dst.get_mut(ComponentTypeId::of::<C>()).unwrap();
    src_b.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), dst_c);
}

#[test]
#[should_panic(expected = "already has a storage")]
fn installing_over_an_existing_storage_panics() {
    let mut c = Components::default();
    c.get_or_insert_with(ComponentTypeId::of::<B>(), || {
        Box::new(InterleavedStorage::<B>::default())
    });
    InterleavedLayout::new()
        .field::<A>()
        .field::<B>()
        .install(&mut c);
}

#[test]
fn a_failed_install_registers_nothing() {
    let mut c = Components::default();
    c.get_or_insert_with(ComponentTypeId::of::<B>(), || {
        Box::new(InterleavedStorage::<B>::default())
    });
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        InterleavedLayout::new()
            .field::<A>()
            .field::<B>()
            .install(&mut c);
    }));
    assert!(result.is_err());
    assert!(c.get(ComponentTypeId::of::<A>()).is_none());
}

#[test]
#[should_panic(expected = "only be in an InterleavedLayout once")]
fn a_type_can_only_be_in_a_layout_once() {
    drop(InterleavedLayout::new().field::<A>().field::<A>());
}

// ---- Tests checking that components are dropped exactly once ----

struct Counted {
    _id: u32,
    drops: Arc<AtomicUsize>,
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

fn counted(drops: &Arc<AtomicUsize>, count: u32) -> Vec<Counted> {
    (0..count)
        .map(|_id| {
            Counted {
                _id,
                drops: Arc::clone(drops),
            }
        })
        .collect()
}

fn counted_group() -> Components {
    let mut c = Components::default();
    InterleavedLayout::new()
        .field::<Counted>()
        .field::<u32>()
        .install(&mut c);
    register::<Counted>(&mut c, 0);
    register::<u32>(&mut c, 0);
    c
}

#[test]
fn every_component_is_dropped_exactly_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    {
        let mut c = counted_group();
        // enough to force the records to be reallocated
        push(&mut c, 0, counted(&drops, 3));
        push(&mut c, 0, counted(&drops, 50));
        push(&mut c, 0, (0..53u32).collect());
        assert_eq!(drops.load(Ordering::SeqCst), 0, "inserting must not drop");

        storage_mut::<Counted>(&mut c).swap_remove(ArchetypeIndex(0), ComponentIndex(0));
        storage_mut::<u32>(&mut c).swap_remove(ArchetypeIndex(0), ComponentIndex(0));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
    assert_eq!(drops.load(Ordering::SeqCst), 53);
}

#[test]
fn transfers_do_not_drop_or_leak() {
    let drops = Arc::new(AtomicUsize::new(0));
    {
        let mut src = counted_group();
        let mut dst = counted_group();
        push(&mut src, 0, counted(&drops, 4));
        push(&mut dst, 0, counted(&drops, 2));

        let src_storage = storage_mut::<Counted>(&mut src);
        let dst_storage = dst.get_mut(ComponentTypeId::of::<Counted>()).unwrap();
        src_storage.transfer_component(
            ArchetypeIndex(0),
            ComponentIndex(1),
            ArchetypeIndex(0),
            dst_storage,
        );
        let src_storage = storage_mut::<Counted>(&mut src);
        let dst_storage = dst.get_mut(ComponentTypeId::of::<Counted>()).unwrap();
        src_storage.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), dst_storage);

        assert_eq!(drops.load(Ordering::SeqCst), 0, "transfers must not drop");
        assert_eq!(
            storage::<Counted>(&dst)
                .get(ArchetypeIndex(0))
                .unwrap()
                .len(),
            6
        );
        assert_eq!(
            storage::<Counted>(&src)
                .get(ArchetypeIndex(0))
                .unwrap()
                .len(),
            0
        );
    }
    assert_eq!(drops.load(Ordering::SeqCst), 6);
}

#[test]
fn dropping_an_untouched_group_is_fine() {
    drop(abc());
    let mut c = abc();
    register::<A>(&mut c, 0);
    drop(c);
}

// ---- Randomized test against a model ----
//
// Drives two worlds with random operations, the way legion's world drives its storages, and
// compares every storage against a plain `Vec` model after each operation. The two worlds lay
// the same components out differently, and entities move between archetypes of different shapes
// and between the worlds, so buffers are repeatedly in the awkward states where fields of one
// record have different lengths. Types of a group are never removed from an entity alone: each
// archetype has all the types of a group, or none.

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

/// A component with an identity, to see that none is lost, duplicated, or dropped early.
struct Tracked {
    id: u32,
    drops: Arc<AtomicUsize>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

/// The fields, as indices: `A`, `B`, `C` and `Tracked`.
const FIELDS: usize = 4;
/// Which fields each archetype has: all of them (twice), `A` and `B`, and `C` and `Tracked`.
/// Those are the two groups of each world.
const SHAPES: [u8; 4] = [0b1111, 0b0011, 0b1100, 0b1111];

fn has(mask: u8, field: usize) -> bool {
    mask >> field & 1 == 1
}

/// What a world should contain, as plain vectors.
#[derive(Clone, Default)]
struct ArchModel {
    a: Vec<u8>,
    b: Vec<u64>,
    c: Vec<u16>,
    d: Vec<u32>,
}

impl ArchModel {
    fn len(&self, mask: u8) -> usize {
        match mask.trailing_zeros() {
            0 => self.a.len(),
            1 => self.b.len(),
            2 => self.c.len(),
            _ => self.d.len(),
        }
    }

    fn swap_remove(&mut self, field: usize, index: usize) {
        match field {
            0 => drop(self.a.swap_remove(index)),
            1 => drop(self.b.swap_remove(index)),
            2 => drop(self.c.swap_remove(index)),
            _ => drop(self.d.swap_remove(index)),
        }
    }

    fn push(&mut self, field: usize, n: u32) {
        match field {
            0 => self.a.push(n as u8),
            1 => self.b.push(u64::from(n) * 7),
            2 => self.c.push((n as u16).wrapping_mul(3)),
            _ => self.d.push(n),
        }
    }

    fn move_to(&mut self, dst: &mut Self, field: usize, index: usize) {
        match field {
            0 => dst.a.push(self.a.swap_remove(index)),
            1 => dst.b.push(self.b.swap_remove(index)),
            2 => dst.c.push(self.c.swap_remove(index)),
            _ => dst.d.push(self.d.swap_remove(index)),
        }
    }

    fn append_to(&mut self, dst: &mut Self, field: usize) {
        match field {
            0 => dst.a.append(&mut self.a),
            1 => dst.b.append(&mut self.b),
            2 => dst.c.append(&mut self.c),
            _ => dst.d.append(&mut self.d),
        }
    }
}

fn two_mut<T>(items: &mut [T], i: usize, j: usize) -> (&mut T, &mut T) {
    assert_ne!(i, j);
    if i < j {
        let (low, high) = items.split_at_mut(j);
        (&mut low[i], &mut high[0])
    } else {
        let (low, high) = items.split_at_mut(i);
        (&mut high[0], &mut low[j])
    }
}

struct TestWorld {
    components: Components,
    archs: Vec<ArchModel>,
    /// For each field, the archetypes in the order the field's storage iterates them.
    order: [Vec<u32>; FIELDS],
}

impl TestWorld {
    /// Both worlds group `A` with `B`, and `C` with `Tracked`. World 0 lays them out in the order
    /// it is declared, and world 1 in a different order, and sorted.
    fn new(kind: usize) -> Self {
        let mut components = Components::default();
        if kind == 0 {
            InterleavedLayout::new()
                .field::<A>()
                .field::<B>()
                .install(&mut components);
            InterleavedLayout::new()
                .field::<C>()
                .field::<Tracked>()
                .install(&mut components);
        } else {
            InterleavedLayout::new()
                .field::<Tracked>()
                .field::<C>()
                .install(&mut components);
            InterleavedLayout::new()
                .field::<B>()
                .field::<A>()
                .install_sorted(&mut components);
        }
        Self {
            components,
            archs: vec![ArchModel::default(); SHAPES.len()],
            order: Default::default(),
        }
    }

    fn count(&self, arch: u32) -> usize {
        self.archs[arch as usize].len(SHAPES[arch as usize])
    }
}

struct Ctx {
    rng: Rng,
    drops: Arc<AtomicUsize>,
    /// How many `Tracked` have been made, and how many should have been dropped so far.
    created: usize,
    expected_drops: usize,
    next_value: u32,
}

impl Ctx {
    fn value(&mut self) -> u32 {
        self.next_value += 1;
        self.next_value
    }

    fn fields(&mut self, mask: u8) -> Vec<usize> {
        let mut fields: Vec<usize> = (0..FIELDS).filter(|f| has(mask, *f)).collect();
        self.rng.shuffle(&mut fields);
        fields
    }
}

fn insert_archetype_of(components: &mut Components, arch: u32, field: usize, at: usize) {
    let (arch, at) = (ArchetypeIndex(arch), Some(at));
    match field {
        0 => storage_mut::<A>(components).insert_archetype(arch, at),
        1 => storage_mut::<B>(components).insert_archetype(arch, at),
        2 => storage_mut::<C>(components).insert_archetype(arch, at),
        _ => storage_mut::<Tracked>(components).insert_archetype(arch, at),
    }
}

fn write_field(w: &mut TestWorld, ctx: &mut Ctx, arch: u32, field: usize, n: u32) {
    let c = &mut w.components;
    match field {
        0 => push(c, arch, vec![A(n as u8)]),
        1 => push(c, arch, vec![B(u64::from(n) * 7)]),
        2 => push(c, arch, vec![C((n as u16).wrapping_mul(3))]),
        _ => {
            ctx.created += 1;
            let tracked = Tracked {
                id: n,
                drops: Arc::clone(&ctx.drops),
            };
            push(c, arch, vec![tracked]);
        }
    }
    w.archs[arch as usize].push(field, n);
}

fn remove_field(w: &mut TestWorld, ctx: &mut Ctx, arch: u32, field: usize, index: usize) {
    let (a, i) = (ArchetypeIndex(arch), ComponentIndex(index));
    let c = &mut w.components;
    match field {
        0 => storage_mut::<A>(c).swap_remove(a, i),
        1 => storage_mut::<B>(c).swap_remove(a, i),
        2 => storage_mut::<C>(c).swap_remove(a, i),
        _ => {
            storage_mut::<Tracked>(c).swap_remove(a, i);
            ctx.expected_drops += 1;
        }
    }
    w.archs[arch as usize].swap_remove(field, index);
}

fn move_field(w: &mut TestWorld, from: u32, field: usize, index: usize, to: u32) {
    let (f, i, t) = (
        ArchetypeIndex(from),
        ComponentIndex(index),
        ArchetypeIndex(to),
    );
    let c = &mut w.components;
    match field {
        0 => storage_mut::<A>(c).move_component(f, i, t),
        1 => storage_mut::<B>(c).move_component(f, i, t),
        2 => storage_mut::<C>(c).move_component(f, i, t),
        _ => storage_mut::<Tracked>(c).move_component(f, i, t),
    }
    let (src, dst) = two_mut(&mut w.archs, from as usize, to as usize);
    src.move_to(dst, field, index);
}

fn transfer_field(src: &mut TestWorld, dst: &mut TestWorld, arch: u32, field: usize) {
    let a = ArchetypeIndex(arch);
    let type_id = match field {
        0 => ComponentTypeId::of::<A>(),
        1 => ComponentTypeId::of::<B>(),
        2 => ComponentTypeId::of::<C>(),
        _ => ComponentTypeId::of::<Tracked>(),
    };
    let to = dst.components.get_mut(type_id).unwrap();
    let from = &mut src.components;
    match field {
        0 => storage_mut::<A>(from).transfer_archetype(a, a, to),
        1 => storage_mut::<B>(from).transfer_archetype(a, a, to),
        2 => storage_mut::<C>(from).transfer_archetype(a, a, to),
        _ => storage_mut::<Tracked>(from).transfer_archetype(a, a, to),
    }
    src.archs[arch as usize].append_to(&mut dst.archs[arch as usize], field);
}

fn reserve_field(w: &mut TestWorld, arch: u32, field: usize, space: usize) {
    let (c, a) = (&mut w.components, ArchetypeIndex(arch));
    match field {
        0 => storage_mut::<A>(c).ensure_capacity(a, space),
        1 => storage_mut::<B>(c).ensure_capacity(a, space),
        2 => storage_mut::<C>(c).ensure_capacity(a, space),
        _ => storage_mut::<Tracked>(c).ensure_capacity(a, space),
    }
}

fn register_archetypes(w: &mut TestWorld, ctx: &mut Ctx) {
    let mut archetypes: Vec<u32> = (0..SHAPES.len() as u32).collect();
    ctx.rng.shuffle(&mut archetypes);
    for arch in archetypes {
        for field in ctx.fields(SHAPES[arch as usize]) {
            // mostly at the end, sometimes anywhere
            let len = w.order[field].len();
            let at = if ctx.rng.below(3) == 0 {
                ctx.rng.below(len + 1)
            } else {
                len
            };
            insert_archetype_of(&mut w.components, arch, field, at);
            w.order[field].insert(at, arch);
        }
    }
}

macro_rules! check_field {
    ($w:expr, $field:expr, $T:ty, $column:ident, $map:expr) => {{
        let w: &TestWorld = $w;
        let storage = storage::<$T>(&w.components);
        let order = &w.order[$field];
        let map = $map;

        // iterating the storage visits the archetypes in the order it was told to
        assert_eq!(storage.len(), order.len());
        let iterated: Vec<Vec<_>> = storage
            .iter(0, order.len())
            .map(|slice| slice.iter().map(&map).collect())
            .collect();
        let expected: Vec<Vec<_>> = order
            .iter()
            .map(|&a| w.archs[a as usize].$column.clone())
            .collect();
        assert_eq!(iterated, expected);

        // and each archetype can be found, if it has the field at all
        for a in 0..SHAPES.len() {
            let slice = storage.get(ArchetypeIndex(a as u32));
            assert_eq!(slice.is_some(), has(SHAPES[a], $field), "archetype {a}");
            if let Some(slice) = slice {
                let found: Vec<_> = slice.iter().map(&map).collect();
                assert_eq!(found, w.archs[a].$column, "archetype {a}");
            }
        }
    }};
}

fn verify(w: &TestWorld) {
    check_field!(w, 0, A, a, |a: &A| a.0);
    check_field!(w, 1, B, b, |b: &B| b.0);
    check_field!(w, 2, C, c, |c: &C| c.0);
    check_field!(w, 3, Tracked, d, |t: &Tracked| t.id);
}

fn run_model(seed: u64, operations: usize) {
    let mut ctx = Ctx {
        rng: Rng::new(seed),
        drops: Arc::new(AtomicUsize::new(0)),
        created: 0,
        expected_drops: 0,
        next_value: 0,
    };
    let mut worlds = [TestWorld::new(0), TestWorld::new(1)];
    for w in &mut worlds {
        register_archetypes(w, &mut ctx);
    }

    for step in 0..operations {
        let w = ctx.rng.below(2);
        let arch = ctx.rng.below(SHAPES.len()) as u32;
        let mask = SHAPES[arch as usize];
        let world = &mut worlds[w];

        match ctx.rng.below(10) {
            // add entities
            0..=3 => {
                for _ in 0..=ctx.rng.below(4) {
                    let n = ctx.value();
                    if ctx.rng.below(4) == 0 {
                        let space = ctx.rng.below(40);
                        let field = ctx.fields(mask)[0];
                        reserve_field(world, arch, field, space);
                    }
                    for field in ctx.fields(mask) {
                        write_field(world, &mut ctx, arch, field, n);
                    }
                }
            }
            // remove an entity
            4..=5 => {
                let count = world.count(arch);
                if count > 0 {
                    let index = ctx.rng.below(count);
                    for field in ctx.fields(mask) {
                        remove_field(world, &mut ctx, arch, field, index);
                    }
                }
            }
            // move an entity to another archetype of the same world, as adding or removing a
            // component does: shared components move, others are dropped, new ones are written
            6..=7 => {
                let to = ctx.rng.below(SHAPES.len()) as u32;
                let count = world.count(arch);
                if to != arch && count > 0 {
                    let to_mask = SHAPES[to as usize];
                    let index = ctx.rng.below(count);
                    for field in ctx.fields(mask) {
                        if has(to_mask, field) {
                            move_field(world, arch, field, index, to);
                        } else {
                            remove_field(world, &mut ctx, arch, field, index);
                        }
                    }
                    let n = ctx.value();
                    for field in ctx.fields(to_mask & !mask) {
                        write_field(world, &mut ctx, to, field, n);
                    }
                }
            }
            // hand a whole archetype over to the other world
            8 => {
                let (low, high) = worlds.split_at_mut(1);
                let (src, dst) = if w == 0 {
                    (&mut low[0], &mut high[0])
                } else {
                    (&mut high[0], &mut low[0])
                };
                for field in ctx.fields(mask) {
                    transfer_field(src, dst, arch, field);
                }
            }
            // reserve space
            _ => {
                let field = ctx.fields(mask)[0];
                let space = ctx.rng.below(100);
                reserve_field(world, arch, field, space);
            }
        }

        for world in &worlds {
            verify(world);
        }
        assert_eq!(
            ctx.drops.load(Ordering::SeqCst),
            ctx.expected_drops,
            "seed {seed}, step {step}: components were dropped when they should not have been"
        );
    }

    drop(worlds);
    assert_eq!(
        ctx.drops.load(Ordering::SeqCst),
        ctx.created,
        "seed {seed}: every component must be dropped exactly once"
    );
}

#[test]
fn random_operations_match_a_model() {
    let (seeds, operations) = if cfg!(miri) { (2, 30) } else { (40, 300) };
    for seed in 0..seeds {
        run_model(seed, operations);
    }
}

// ---- Threads ----

/// Parallel systems with different component permissions run at the same time, so different
/// fields of the same records are written from different threads while the records are shared.
#[test]
fn different_fields_of_the_same_records_can_be_written_by_different_threads() {
    let (n, rounds) = if cfg!(miri) { (64, 3) } else { (5000, 50) };
    let c = filled(n);
    let archetype = ArchetypeIndex(0);

    std::thread::scope(|scope| {
        scope.spawn(|| {
            for _ in 0..rounds {
                // Safety: this thread is the only one accessing field `A`.
                let a = unsafe { storage::<A>(&c).get_mut(archetype) }.unwrap();
                for a in a.into_strided() {
                    a.0 = a.0.wrapping_add(1);
                }
            }
        });
        scope.spawn(|| {
            for _ in 0..rounds {
                // Safety: this thread is the only one accessing field `B`.
                let b = unsafe { storage::<B>(&c).get_mut(archetype) }.unwrap();
                for b in b.into_strided() {
                    b.0 += 1;
                }
            }
        });
        scope.spawn(|| {
            for _ in 0..rounds {
                // Safety: this thread is the only one accessing field `C`.
                let cc = unsafe { storage::<C>(&c).get_mut(archetype) }.unwrap();
                for cc in cc.into_strided() {
                    cc.0 = cc.0.wrapping_add(1);
                }
            }
        });
    });

    let rounds_u8 = rounds as u8;
    let expected_a: Vec<A> = (0..n)
        .map(|i| A((i as u8).wrapping_add(rounds_u8)))
        .collect();
    let expected_b: Vec<B> = (0..n)
        .map(|i| B(u64::from(i) * 10 + rounds as u64))
        .collect();
    let expected_c: Vec<C> = (0..n)
        .map(|i| C((i as u16).wrapping_mul(100).wrapping_add(rounds as u16)))
        .collect();
    assert_eq!(read::<A>(&c, 0), expected_a);
    assert_eq!(read::<B>(&c, 0), expected_b);
    assert_eq!(read::<C>(&c, 0), expected_c);
}

#[test]
fn every_field_can_be_read_by_many_threads_at_once() {
    let n = if cfg!(miri) { 64 } else { 5000 };
    let c = filled(n);
    // the sum of every component of every record
    let expected: u64 = (0..n)
        .map(|i| u64::from(i as u8) + u64::from(i) * 10 + u64::from((i as u16).wrapping_mul(100)))
        .sum();

    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let (a, b, cc) = (view::<A>(&c, 0), view::<B>(&c, 0), view::<C>(&c, 0));
                    (0..n as usize)
                        .map(|i| u64::from(a[i].0) + b[i].0 + u64::from(cc[i].0))
                        .sum::<u64>()
                })
            })
            .collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
    });
}

// ---- Iterating records ----

use crate::internals::iter::indexed::{IndexedIter, TrustedRandomAccess};

#[test]
fn records_can_be_zipped_across_fields() {
    let c = filled(10);
    let archetype = ArchetypeIndex(0);
    // Safety: nothing else accesses the storages, and the fields are distinct.
    let a = unsafe { storage::<A>(&c).get_mut(archetype) }
        .unwrap()
        .into_strided();
    let b = view::<B>(&c, 0);
    let cc = view::<C>(&c, 0);

    for (a, b, cc) in IndexedIter::new((a, b, cc)) {
        a.0 = (b.0 + u64::from(cc.0)) as u8;
    }

    let expected: Vec<A> = (0..10u32).map(|i| A((i * 110) as u8)).collect();
    assert_eq!(read::<A>(&c, 0), expected);
}

#[test]
fn zipped_records_can_be_walked_backwards() {
    let c = filled(5);
    let pairs: Vec<(u64, u16)> = IndexedIter::new((view::<B>(&c, 0), view::<C>(&c, 0)))
        .rev()
        .map(|(b, cc)| (b.0, cc.0))
        .collect();
    assert_eq!(pairs, [(40, 400), (30, 300), (20, 200), (10, 100), (0, 0)]);
}

#[test]
fn zipped_records_can_be_split() {
    let c = filled(10);
    let archetype = ArchetypeIndex(0);
    // Safety: nothing else accesses the storages, and the fields are distinct.
    let a = unsafe { storage::<A>(&c).get_mut(archetype) }
        .unwrap()
        .into_strided();
    let b = unsafe { storage::<B>(&c).get_mut(archetype) }
        .unwrap()
        .into_strided();

    let (left, right) = TrustedRandomAccess::split_at((a, b), 4);
    for (a, b) in IndexedIter::new(left) {
        a.0 = 1;
        b.0 = 1;
    }
    for (a, b) in IndexedIter::new(right) {
        a.0 = 2;
        b.0 = 2;
    }

    assert_eq!(
        read::<A>(&c, 0),
        [A(1), A(1), A(1), A(1), A(2), A(2), A(2), A(2), A(2), A(2)]
    );
    assert_eq!(read::<B>(&c, 0).iter().map(|b| b.0).sum::<u64>(), 4 + 6 * 2);
}

#[cfg(feature = "parallel")]
#[test]
#[cfg_attr(miri, ignore = "rayon's dependencies do not pass Stacked Borrows")]
fn records_can_be_processed_in_parallel() {
    use rayon::iter::ParallelIterator;

    use crate::internals::iter::indexed::par_iter::Par;

    let n = 20_000;
    let c = filled(n);
    let archetype = ArchetypeIndex(0);
    // Safety: nothing else accesses the storages, and the fields are distinct.
    let (a, cc) = unsafe {
        (
            storage::<A>(&c).get_mut(archetype).unwrap().into_strided(),
            storage::<C>(&c).get_mut(archetype).unwrap().into_strided(),
        )
    };
    let b = view::<B>(&c, 0);

    Par::new((a, cc, b)).for_each(|(a, cc, b)| {
        a.0 = b.0 as u8;
        cc.0 = cc.0.wrapping_add(1);
    });

    let a: Vec<A> = read::<A>(&c, 0);
    let cc: Vec<C> = read::<C>(&c, 0);
    for i in 0..n as usize {
        assert_eq!(a[i], A((i as u64 * 10) as u8), "A {i}");
        assert_eq!(
            cc[i],
            C((i as u16).wrapping_mul(100).wrapping_add(1)),
            "C {i}"
        );
    }
}

// ---- Inspecting the layout ----

#[test]
fn the_record_layout_describes_the_real_records() {
    let c = filled(3);
    let layout = storage::<B>(&c).record_layout();

    assert_eq!((layout.stride, layout.align), (24, 8));
    let fields: Vec<_> = layout
        .fields
        .iter()
        .map(|f| (f.offset, f.size, f.align))
        .collect();
    assert_eq!(fields, [(0, 1, 1), (8, 8, 8), (16, 2, 2)]);
    assert!(layout.fields[1].name.ends_with("::B"));
    assert_eq!((layout.used_bytes(), layout.unused_bytes()), (11, 13));

    // and what it says is where the components really are
    let first = addr(&view::<A>(&c, 0)[0]);
    assert_eq!(addr(&view::<B>(&c, 0)[0]) - first, layout.fields[1].offset);
    assert_eq!(addr(&view::<C>(&c, 0)[0]) - first, layout.fields[2].offset);
    assert_eq!(view::<A>(&c, 0).stride(), layout.stride);
}

#[test]
fn every_field_of_a_group_reports_the_same_records() {
    let c = filled(2);
    let a = storage::<A>(&c).record_layout();
    assert_eq!(a, storage::<B>(&c).record_layout());
    assert_eq!(a, storage::<C>(&c).record_layout());
}

#[test]
fn the_layout_previewed_before_installing_is_the_one_you_get() {
    for sorted in [false, true] {
        let layout = InterleavedLayout::new()
            .field::<A>()
            .field::<B>()
            .field::<C>();
        let preview = if sorted {
            layout.record_layout_sorted()
        } else {
            layout.record_layout()
        };
        assert_eq!(preview.stride, if sorted { 16 } else { 24 });

        let mut c = Components::default();
        if sorted {
            layout.install_sorted(&mut c);
        } else {
            layout.install(&mut c);
        }
        assert_eq!(storage::<A>(&c).record_layout(), preview);
    }
}

#[test]
fn sorted_records_put_the_most_aligned_first() {
    let mut c = Components::default();
    InterleavedLayout::new()
        .field::<A>()
        .field::<B>()
        .field::<C>()
        .install_sorted(&mut c);
    for archetype_registration in [register::<A>, register::<B>, register::<C>] {
        archetype_registration(&mut c, 0);
    }
    push(&mut c, 0, vec![A(1), A(2)]);
    push(&mut c, 0, vec![B(10), B(20)]);
    push(&mut c, 0, vec![C(100), C(200)]);

    // `B`, `C`, `A`: sixteen bytes rather than twenty-four
    let (a, b, cc) = (view::<A>(&c, 0), view::<B>(&c, 0), view::<C>(&c, 0));
    assert_eq!(b.stride(), 16);
    assert_eq!(addr(&cc[0]) - addr(&b[0]), 8);
    assert_eq!(addr(&a[0]) - addr(&b[0]), 10);
    assert_eq!(read::<A>(&c, 0), [A(1), A(2)]);
    assert_eq!(read::<B>(&c, 0), [B(10), B(20)]);
    assert_eq!(read::<C>(&c, 0), [C(100), C(200)]);
}

#[test]
#[should_panic(expected = "all the components of an InterleavedLayout")]
fn writing_to_an_archetype_which_lacks_a_field_panics() {
    // as happens when a component of the group is removed from an entity
    let mut c = abc();
    register::<A>(&mut c, 0);
    register::<C>(&mut c, 0);
    push(&mut c, 0, vec![A(1)]);
}

#[test]
fn a_group_of_one_has_no_padding() {
    let alone = InterleavedStorage::<B>::default();
    let layout = alone.record_layout();
    assert_eq!(layout.stride, 8);
    assert!(layout.padding().is_empty());
    assert_eq!(layout.utilization(), 1.0);
}
