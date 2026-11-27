//! Tests for `InterleavedStorage`, going only through the public API, the way a crate building its
//! own ECS on top of `Components` would.
//!
//! The central claim is that the memory layout behind an archetype can change without changing
//! how entities find their components: an entity is an archetype and an offset in it, and that
//! stays true whether the components of the archetype are interleaved in one record array, or kept
//! in an array each. `MiniWorld` is a small world built that way, and the tests run the same
//! operations on worlds with different layouts and require identical results.
//!
//! A type of an interleaved group is never removed from an entity alone: an archetype has all the
//! types of a group, or none. So the groups here are `A` with `B`, and `C` alone, and the
//! archetypes are `(A, B, C)`, `(A, B)` and `(C)`.
#![cfg(feature = "strided")]

use std::collections::{BTreeMap, HashMap};

use legion::storage::{
    ArchetypeIndex, Component, ComponentIndex, ComponentStorage, ComponentTypeId, Components,
    InterleavedLayout, InterleavedStorage, UnknownComponentStorage,
};

#[derive(Debug, Clone, Copy, PartialEq)]
struct A(u8);
#[derive(Debug, Clone, Copy, PartialEq)]
struct B(u64);
#[derive(Debug, Clone, Copy, PartialEq)]
struct C(u16);

/// How the three component types are grouped into records.
#[derive(Debug, Clone, Copy)]
enum Layout {
    /// A record per type: the ordinary struct-of-arrays layout.
    Separate,
    /// `A` and `B` share a record; `C` has its own.
    Pairs,
    /// Like `Pairs`, with `B` declared first and the records sorted by alignment.
    Sorted,
}

const LAYOUTS: [Layout; 3] = [Layout::Separate, Layout::Pairs, Layout::Sorted];

fn install(layout: Layout, components: &mut Components) {
    match layout {
        Layout::Separate => {
            InterleavedLayout::new().field::<A>().install(components);
            InterleavedLayout::new().field::<B>().install(components);
            InterleavedLayout::new().field::<C>().install(components);
        }
        Layout::Pairs => {
            InterleavedLayout::new()
                .field::<A>()
                .field::<B>()
                .install(components);
            InterleavedLayout::new().field::<C>().install(components);
        }
        Layout::Sorted => {
            InterleavedLayout::new()
                .field::<B>()
                .field::<A>()
                .install_sorted(components);
            InterleavedLayout::new().field::<C>().install(components);
        }
    }
}

/// The archetypes: which components an entity has is decided by which one it is in.
const ABC: u32 = 0;
const AB: u32 = 1;
const C_ONLY: u32 = 2;
const ARCHETYPES: u32 = 3;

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

/// What a test can observe about an entity, whatever the layout.
#[derive(Debug, Clone, PartialEq)]
struct Snapshot {
    archetype: u32,
    offset: usize,
    a: Option<A>,
    b: Option<B>,
    c: Option<C>,
}

/// A world of three archetypes, `(A, B, C)`, `(A, B)` and `(C)`,
/// whose entities are identified by a key and found through an archetype and an offset,
/// which it keeps up to date as entities move.
/// All the component storage goes through `Components`.
struct MiniWorld {
    components: Components,
    /// For each archetype, the key of the entity at each offset.
    entities: Vec<Vec<u32>>,
    location: HashMap<u32, (u32, usize)>,
}

impl MiniWorld {
    fn new(layout: Layout) -> Self {
        let mut components = Components::default();
        install(layout, &mut components);
        let mut world = Self {
            components,
            entities: vec![Vec::new(); ARCHETYPES as usize],
            location: HashMap::new(),
        };
        for (archetype, has_a, has_b, has_c) in [
            (ABC, true, true, true),
            (AB, true, true, false),
            (C_ONLY, false, false, true),
        ] {
            let archetype = ArchetypeIndex(archetype);
            if has_a {
                storage_mut::<A>(&mut world.components).insert_archetype(archetype, None);
            }
            if has_b {
                storage_mut::<B>(&mut world.components).insert_archetype(archetype, None);
            }
            if has_c {
                storage_mut::<C>(&mut world.components).insert_archetype(archetype, None);
            }
        }
        world
    }

    fn push<T: Component + Copy>(&mut self, archetype: u32, value: T) {
        // Safety: `value` is a `T`, which is `Copy`, so it can be copied freely.
        unsafe {
            storage_mut::<T>(&mut self.components).extend_memcopy(
                ArchetypeIndex(archetype),
                &raw const value,
                1,
            );
        }
    }

    fn remove<T: Component>(&mut self, archetype: u32, offset: usize) {
        storage_mut::<T>(&mut self.components)
            .swap_remove(ArchetypeIndex(archetype), ComponentIndex::new(offset));
    }

    fn move_component<T: Component>(&mut self, from: u32, offset: usize, to: u32) {
        storage_mut::<T>(&mut self.components).move_component(
            ArchetypeIndex(from),
            ComponentIndex::new(offset),
            ArchetypeIndex(to),
        );
    }

    fn get<T: Component + Copy>(&self, key: u32) -> Option<T> {
        let &(archetype, offset) = self.location.get(&key)?;
        storage::<T>(&self.components)
            .get(ArchetypeIndex(archetype))?
            .into_get(offset)
            .copied()
    }

    fn set<T: Component>(&mut self, key: u32, value: T) {
        let (archetype, offset) = self.location[&key];
        // Safety: `&mut self` gives exclusive access to every storage.
        let slice = unsafe { storage::<T>(&self.components).get_mut(ArchetypeIndex(archetype)) };
        *slice.unwrap().into_get_mut(offset).unwrap() = value;
    }

    /// Records that the entity now sits at the end of `archetype`.
    fn enter(&mut self, key: u32, archetype: u32) {
        let entities = &mut self.entities[archetype as usize];
        self.location.insert(key, (archetype, entities.len()));
        entities.push(key);
    }

    /// Records that the entity left `archetype`, and that the last entity took its offset.
    fn leave(&mut self, key: u32) {
        let (archetype, offset) = self.location.remove(&key).unwrap();
        let entities = &mut self.entities[archetype as usize];
        entities.swap_remove(offset);
        if let Some(&moved) = entities.get(offset) {
            self.location.insert(moved, (archetype, offset));
        }
    }

    fn spawn_abc(&mut self, key: u32, (a, b, c): (A, B, C)) {
        self.push(ABC, a);
        self.push(ABC, b);
        self.push(ABC, c);
        self.enter(key, ABC);
    }

    fn spawn_ab(&mut self, key: u32, (a, b): (A, B)) {
        self.push(AB, a);
        self.push(AB, b);
        self.enter(key, AB);
    }

    fn spawn_c(&mut self, key: u32, c: C) {
        self.push(C_ONLY, c);
        self.enter(key, C_ONLY);
    }

    fn despawn(&mut self, key: u32) {
        let (archetype, offset) = self.location[&key];
        match archetype {
            ABC => {
                self.remove::<A>(ABC, offset);
                self.remove::<B>(ABC, offset);
                self.remove::<C>(ABC, offset);
            }
            AB => {
                self.remove::<A>(AB, offset);
                self.remove::<B>(AB, offset);
            }
            _ => self.remove::<C>(C_ONLY, offset),
        }
        self.leave(key);
    }

    /// Gives an `(A, B)` entity a `C`, moving it to the `(A, B, C)` archetype.
    fn add_c(&mut self, key: u32, c: C) {
        let (archetype, offset) = self.location[&key];
        assert_eq!(archetype, AB);
        self.move_component::<A>(AB, offset, ABC);
        self.move_component::<B>(AB, offset, ABC);
        self.push(ABC, c);
        self.leave(key);
        self.enter(key, ABC);
    }

    /// Takes the `C` from an `(A, B, C)` entity, moving it to the `(A, B)` archetype.
    fn remove_c(&mut self, key: u32) {
        let (archetype, offset) = self.location[&key];
        assert_eq!(archetype, ABC);
        self.move_component::<A>(ABC, offset, AB);
        self.move_component::<B>(ABC, offset, AB);
        self.remove::<C>(ABC, offset);
        self.leave(key);
        self.enter(key, AB);
    }

    fn snapshot(&self) -> BTreeMap<u32, Snapshot> {
        self.location
            .iter()
            .map(|(&key, &(archetype, offset))| {
                let snapshot = Snapshot {
                    archetype,
                    offset,
                    a: self.get(key),
                    b: self.get(key),
                    c: self.get(key),
                };
                (key, snapshot)
            })
            .collect()
    }

    /// Every component column of an archetype is as long as the archetype has entities.
    fn check_lengths(&self) {
        let len = |archetype: u32| self.entities[archetype as usize].len();
        let column = |t: Option<usize>, archetype: u32| {
            assert_eq!(t, Some(len(archetype)), "archetype {archetype}");
        };
        let of = |archetype: u32| ArchetypeIndex(archetype);
        let a = storage::<A>(&self.components);
        let b = storage::<B>(&self.components);
        let c = storage::<C>(&self.components);
        column(a.get(of(ABC)).map(|s| s.len()), ABC);
        column(b.get(of(ABC)).map(|s| s.len()), ABC);
        column(c.get(of(ABC)).map(|s| s.len()), ABC);
        column(a.get(of(AB)).map(|s| s.len()), AB);
        column(b.get(of(AB)).map(|s| s.len()), AB);
        column(c.get(of(C_ONLY)).map(|s| s.len()), C_ONLY);
        assert!(a.get(of(C_ONLY)).is_none() && b.get(of(C_ONLY)).is_none());
        assert!(c.get(of(AB)).is_none());
    }
}

/// Hands every archetype of `src` over to `dst`, field by field, as migrating a world to another
/// layout would. Entities keep their archetype and offset.
fn migrate(src: &mut MiniWorld, dst: &mut MiniWorld) {
    for archetype in 0..ARCHETYPES {
        let archetype = ArchetypeIndex(archetype);

        // an archetype is only in the storages of the components it has
        macro_rules! transfer {
            ($T:ty) => {
                if storage::<$T>(&src.components).get(archetype).is_some() {
                    let to = dst.components.get_mut(ComponentTypeId::of::<$T>()).unwrap();
                    storage_mut::<$T>(&mut src.components)
                        .transfer_archetype(archetype, archetype, to);
                }
            };
        }
        transfer!(A);
        transfer!(B);
        transfer!(C);
    }
    dst.entities = std::mem::take(&mut src.entities);
    dst.location = std::mem::take(&mut src.location);
    src.entities = vec![Vec::new(); ARCHETYPES as usize];
}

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
}

/// What the worlds should contain: the components of each entity.
#[derive(Default)]
struct Model {
    entities: HashMap<u32, (Option<A>, Option<B>, Option<C>)>,
    next_key: u32,
}

impl Model {
    /// The keys of the entities in an archetype, in a fixed order.
    fn keys(&self, archetype: u32) -> Vec<u32> {
        let mut keys: Vec<u32> = self
            .entities
            .iter()
            .filter(|(_, (a, b, c))| {
                matches!(
                    (archetype, a, b, c),
                    (ABC, Some(_), Some(_), Some(_))
                        | (AB, Some(_), Some(_), None)
                        | (C_ONLY, None, None, Some(_))
                )
            })
            .map(|(key, _)| *key)
            .collect();
        keys.sort_unstable();
        keys
    }
}

/// Performs one random operation on every world, and on the model.
fn step(worlds: &mut [MiniWorld], model: &mut Model, rng: &mut Rng) {
    let n = rng.next();
    let (a, b, c) = (A(n as u8), B(n >> 8), C((n >> 40) as u16));
    let pick =
        |rng: &mut Rng, keys: Vec<u32>| (!keys.is_empty()).then(|| keys[rng.below(keys.len())]);

    match rng.below(10) {
        0..=1 => {
            let key = model.next_key;
            model.next_key += 1;
            model.entities.insert(key, (Some(a), Some(b), Some(c)));
            worlds.iter_mut().for_each(|w| w.spawn_abc(key, (a, b, c)));
        }
        2..=3 => {
            let key = model.next_key;
            model.next_key += 1;
            model.entities.insert(key, (Some(a), Some(b), None));
            worlds.iter_mut().for_each(|w| w.spawn_ab(key, (a, b)));
        }
        4 => {
            let key = model.next_key;
            model.next_key += 1;
            model.entities.insert(key, (None, None, Some(c)));
            worlds.iter_mut().for_each(|w| w.spawn_c(key, c));
        }
        5 => {
            let archetype = rng.below(ARCHETYPES as usize) as u32;
            if let Some(key) = pick(rng, model.keys(archetype)) {
                model.entities.remove(&key);
                worlds.iter_mut().for_each(|w| w.despawn(key));
            }
        }
        6 => {
            if let Some(key) = pick(rng, model.keys(AB)) {
                model.entities.get_mut(&key).unwrap().2 = Some(c);
                worlds.iter_mut().for_each(|w| w.add_c(key, c));
            }
        }
        7 => {
            if let Some(key) = pick(rng, model.keys(ABC)) {
                model.entities.get_mut(&key).unwrap().2 = None;
                worlds.iter_mut().for_each(|w| w.remove_c(key));
            }
        }
        8 => {
            if let Some(key) = pick(rng, model.keys(ABC)) {
                model.entities.get_mut(&key).unwrap().1 = Some(b);
                worlds.iter_mut().for_each(|w| w.set(key, b));
            }
        }
        _ => {
            if let Some(key) = pick(rng, model.keys(C_ONLY)) {
                model.entities.get_mut(&key).unwrap().2 = Some(c);
                worlds.iter_mut().for_each(|w| w.set(key, c));
            }
        }
    }
}

/// Checks the worlds against the model, and that they agree about where every entity is.
fn verify(worlds: &[MiniWorld], model: &Model, context: &str) {
    let reference = worlds[0].snapshot();
    assert_eq!(reference.len(), model.entities.len(), "{context}");
    for (key, snapshot) in &reference {
        let expected = &model.entities[key];
        assert_eq!(
            (snapshot.a, snapshot.b, snapshot.c),
            *expected,
            "{context}: entity {key}"
        );
    }
    for (i, world) in worlds.iter().enumerate() {
        world.check_lengths();
        assert_eq!(
            world.snapshot(),
            reference,
            "{context}: world {i} disagrees with world 0 (components or locations)"
        );
    }
}

fn steps() -> (u64, usize) {
    if cfg!(miri) {
        (2, 40)
    } else {
        (12, 250)
    }
}

#[test]
fn layouts_are_interchangeable_under_random_operations() {
    let (seeds, steps) = steps();
    for seed in 0..seeds {
        let mut worlds = LAYOUTS.map(MiniWorld::new);
        let mut model = Model::default();
        let mut rng = Rng::new(seed);
        for i in 0..steps {
            step(&mut worlds, &mut model, &mut rng);
            verify(&worlds, &model, &format!("seed {seed}, step {i}"));
        }
        assert!(!model.entities.is_empty(), "seed {seed} did nothing");
    }
}

#[test]
fn migrating_between_layouts_keeps_every_entity_id() {
    let (seeds, steps) = steps();
    for seed in 0..seeds {
        let mut worlds = [MiniWorld::new(Layout::Pairs)];
        let mut model = Model::default();
        let mut rng = Rng::new(seed + 1000);
        for _ in 0..steps {
            step(&mut worlds, &mut model, &mut rng);
        }
        let [mut world] = worlds;
        let before = world.snapshot();

        // around the layouts and back again
        for layout in [
            Layout::Separate,
            Layout::Pairs,
            Layout::Sorted,
            Layout::Separate,
        ] {
            let mut next = MiniWorld::new(layout);
            migrate(&mut world, &mut next);
            assert_eq!(
                next.snapshot(),
                before,
                "seed {seed}: {layout:?} changed an entity's location or components"
            );
            next.check_lengths();
            world = next;
        }

        // the migrated world is a working world
        let mut worlds = [world];
        for i in 0..steps {
            step(&mut worlds, &mut model, &mut rng);
            verify(
                &worlds,
                &model,
                &format!("seed {seed}, after migrating, step {i}"),
            );
        }
    }
}

#[test]
fn queries_over_many_archetypes_see_every_entity_in_every_layout() {
    let count = if cfg!(miri) { 40 } else { 2000 };
    let mut worlds = LAYOUTS.map(MiniWorld::new);
    let mut model = Model::default();
    let mut rng = Rng::new(7);
    while model.entities.len() < count {
        step(&mut worlds, &mut model, &mut rng);
    }

    for world in &mut worlds {
        // `for_each`: read `B` and `C`, write `A`, over every entity which has all three
        let archetype = ArchetypeIndex(ABC);
        // Safety: `A`, `B` and `C` are distinct storages, and nothing else accesses them.
        let (a, b, c) = unsafe {
            (
                storage::<A>(&world.components).get_mut(archetype).unwrap(),
                storage::<B>(&world.components).get(archetype).unwrap(),
                storage::<C>(&world.components).get(archetype).unwrap(),
            )
        };
        for ((a, b), c) in a.into_iter().zip(b).zip(c) {
            a.0 = (b.0 as u8).wrapping_add(c.0 as u8);
        }
    }

    for (a, b, c) in model.entities.values_mut() {
        if let (Some(a), Some(b), Some(c)) = (a, b, c) {
            a.0 = (b.0 as u8).wrapping_add(c.0 as u8);
        }
    }
    verify(&worlds, &model, "after the query");

    // and the totals agree whichever way the components are laid out
    let totals: Vec<(u64, u64, u64)> = worlds
        .iter()
        .map(|w| {
            let sum = |archetype: u32| {
                let a: u64 = storage::<A>(&w.components)
                    .get(ArchetypeIndex(archetype))
                    .map_or(0, |s| s.iter().map(|a| u64::from(a.0)).sum());
                let b: u64 = storage::<B>(&w.components)
                    .get(ArchetypeIndex(archetype))
                    .map_or(0, |s| s.iter().map(|b| b.0 % 1000).sum());
                let c: u64 = storage::<C>(&w.components)
                    .get(ArchetypeIndex(archetype))
                    .map_or(0, |s| s.iter().map(|c| u64::from(c.0)).sum());
                (a, b, c)
            };
            (0..ARCHETYPES)
                .map(sum)
                .fold((0, 0, 0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2))
        })
        .collect();
    assert_eq!(totals[0], totals[1]);
    assert_eq!(totals[0], totals[2]);
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Position(f32);
#[derive(Debug, Clone, Copy, PartialEq)]
struct Velocity(f32);

/// A custom world keeps its storages in a `Components`. Installing an interleaved layout puts a
/// storage for each of its types there, which a world drives through the trait objects.
#[test]
fn interleaved_storages_live_in_components() {
    let mut components = Components::default();
    InterleavedLayout::new()
        .field::<Position>()
        .field::<Velocity>()
        .install(&mut components);
    let archetype = ArchetypeIndex(0);
    let (position, velocity) = (
        ComponentTypeId::of::<Position>(),
        ComponentTypeId::of::<Velocity>(),
    );

    // the way a world inserts an archetype, and then writes a contiguous array per type
    let positions = [Position(1.), Position(2.)];
    let velocities = [Velocity(10.), Velocity(20.)];
    for type_id in [position, velocity] {
        components
            .get_mut(type_id)
            .unwrap()
            .insert_archetype(archetype, None);
    }
    // Safety: the arrays hold two `Copy` values of the stored types.
    unsafe {
        components.get_mut(position).unwrap().extend_memcopy_raw(
            archetype,
            positions.as_ptr().cast(),
            2,
        );
        components.get_mut(velocity).unwrap().extend_memcopy_raw(
            archetype,
            velocities.as_ptr().cast(),
            2,
        );
    }

    let positions = storage::<Position>(&components)
        .get(archetype)
        .unwrap()
        .into_strided();
    let velocities = storage::<Velocity>(&components)
        .get(archetype)
        .unwrap()
        .into_strided();

    // one record of two `f32`s per entity: eight bytes apart, with the velocity right after
    assert_eq!(positions.stride(), 8);
    assert_eq!(velocities.stride(), 8);
    let address = |value: &f32| std::ptr::from_ref(value).addr();
    assert_eq!(address(&velocities[0].0) - address(&positions[0].0), 4);
    assert_eq!(
        positions.iter().copied().collect::<Vec<_>>(),
        [Position(1.), Position(2.)]
    );
    assert_eq!(
        velocities.iter().copied().collect::<Vec<_>>(),
        [Velocity(10.), Velocity(20.)]
    );
}

/// The records of each component's group, in a world of the given layout.
fn record_of_abc(layout: Layout) -> [legion::storage::RecordLayout; 3] {
    let world = MiniWorld::new(layout);
    [
        storage::<A>(&world.components).record_layout(),
        storage::<B>(&world.components).record_layout(),
        storage::<C>(&world.components).record_layout(),
    ]
}

/// How much memory an entity of `(A, B, C)` takes, and how much of it is unused, depends on the
/// layout, which can be read off the records.
#[test]
fn the_cost_of_a_layout_can_be_read_from_its_records() {
    // three arrays of single components: no padding
    let [a, b, c] = record_of_abc(Layout::Separate);
    assert_eq!((a.stride, b.stride, c.stride), (1, 8, 2));
    for record in [&a, &b, &c] {
        assert_eq!(record.unused_bytes(), 0);
        assert!(record.padding().is_empty());
    }

    // `A` and `B` share a record, and `C` has its own
    let [a, b, c] = record_of_abc(Layout::Pairs);
    assert_eq!(a, b);
    assert_eq!((a.stride, a.unused_bytes()), (16, 7));
    assert_eq!((c.stride, c.unused_bytes()), (2, 0));

    // sorted, the seven bytes are at the end, rather than between the components
    let [a, b, _] = record_of_abc(Layout::Sorted);
    assert_eq!(a, b);
    assert_eq!((a.stride, a.unused_bytes()), (16, 7));
    assert_eq!(
        a.padding().iter().map(|p| p.offset).collect::<Vec<_>>(),
        [9]
    );
}

#[test]
fn the_unused_space_can_be_displayed() {
    let [record, _, _] = record_of_abc(Layout::Pairs);
    let text = format!("{record:#}");

    assert!(text.starts_with("16-byte record, align 8: 9 bytes used, 7 unused (56% used)"));
    assert!(text.contains("unused, 7 bytes"), "{text}");
    assert!(text.ends_with("bytes: 0.......11111111"), "{text}");

    // the same group previewed before it is installed shows the same space
    let preview = InterleavedLayout::new()
        .field::<A>()
        .field::<B>()
        .record_layout();
    assert_eq!(preview, record);
}
