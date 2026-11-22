//! Model-based fuzz harness for [`legion::World`].
//!
//! [`run`] applies a sequence of [`Op`]s to two real worlds and, in lock-step, to a trivial
//! reference [`Model`]. After every operation the worlds are compared against the model: entity
//! counts, per-entity component values, query results, and the number of live components that own
//! resources (to catch leaks and double drops).
//!
//! The harness is driven by `fuzz/fuzz_targets/world.rs` (coverage-guided, under ASan), and by the
//! deterministic test at the bottom of this file (plain `cargo test`, also usable under Miri).
//!
//! Two worlds are used so that [`Op::MoveFrom`], [`Op::CloneFrom`] and [`Op::CloneFromSingle`]
//! have a populated source and destination.

use std::{any::type_name, cell::Cell, collections::HashMap, mem::align_of};

use arbitrary::Arbitrary;
use legion::{
    any, component,
    storage::{Component, ComponentTypeId, GroupDef, IntoSoa, PackOptions},
    world::{Duplicate, EntryRef},
    Entity, EntityStore, IntoQuery, World, WorldOptions,
};

/// The number of component types the harness knows about.
const COMPONENTS: usize = 5;
/// Index of [`Tracked`], the component whose lifetime is counted.
const TRACKED: usize = 4;
/// Operations beyond this are ignored, to keep each run fast.
const MAX_OPS: usize = 256;
/// Maximum number of entities pushed by a single `Extend`.
const MAX_EXTEND: usize = 50;
/// How many removed entities are remembered, to check that they stay removed.
const REMOVED_HISTORY: usize = 64;

// ---------------------------------------------------------------------------------------------
// Component types
// ---------------------------------------------------------------------------------------------

thread_local! {
    /// The number of live `Tracked` components. Incremented on construction and clone,
    /// decremented on drop, so it goes negative on a double drop and stays positive on a leak.
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn live() -> isize {
    LIVE.with(Cell::get)
}

fn add_live(delta: isize) {
    LIVE.with(|live| live.set(live.get() + delta));
}

/// A plain `Copy` component.
#[derive(Clone, Copy)]
struct Pos(u32);

/// A zero-sized component.
#[derive(Clone, Copy)]
struct Unit;

/// A component with a large alignment.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Aligned(u64);

/// A component which owns a heap allocation (double frees are caught by ASan and Miri).
#[derive(Clone)]
struct Boxed(Box<u64>);

/// A component whose live instances are counted.
struct Tracked(u64);

impl Tracked {
    fn new(value: u64) -> Self {
        add_live(1);
        Self(value)
    }
}

impl Clone for Tracked {
    fn clone(&self) -> Self {
        Self::new(self.0)
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        add_live(-1);
    }
}

/// Maps a component type to the `u64` "value" stored in the model.
trait Fuzzed: Component + Sized {
    /// Normalises a random seed to a value that survives a `make`/`value` round trip.
    fn canon(seed: u64) -> u64;
    fn make(value: u64) -> Self;
    fn value(&self) -> u64;
}

impl Fuzzed for Pos {
    fn canon(seed: u64) -> u64 {
        u64::from(seed as u32)
    }
    fn make(value: u64) -> Self {
        Self(value as u32)
    }
    fn value(&self) -> u64 {
        u64::from(self.0)
    }
}

impl Fuzzed for Unit {
    fn canon(_: u64) -> u64 {
        0
    }
    fn make(_: u64) -> Self {
        Self
    }
    fn value(&self) -> u64 {
        0
    }
}

impl Fuzzed for Aligned {
    fn canon(seed: u64) -> u64 {
        seed
    }
    fn make(value: u64) -> Self {
        Self(value)
    }
    fn value(&self) -> u64 {
        self.0
    }
}

impl Fuzzed for Boxed {
    fn canon(seed: u64) -> u64 {
        seed
    }
    fn make(value: u64) -> Self {
        Self(Box::new(value))
    }
    fn value(&self) -> u64 {
        *self.0
    }
}

impl Fuzzed for Tracked {
    fn canon(seed: u64) -> u64 {
        seed
    }
    fn make(value: u64) -> Self {
        Self::new(value)
    }
    fn value(&self) -> u64 {
        self.0
    }
}

/// Runs `$expr` with the alias `$C` set to the component type at runtime index `$idx`.
macro_rules! by_index {
    ($idx:expr, $C:ident => $expr:expr) => {
        match $idx {
            0 => by_index!(@c Pos, $C => $expr),
            1 => by_index!(@c Unit, $C => $expr),
            2 => by_index!(@c Aligned, $C => $expr),
            3 => by_index!(@c Boxed, $C => $expr),
            4 => by_index!(@c Tracked, $C => $expr),
            _ => unreachable!("component index out of range"),
        }
    };
    (@c $t:ty, $C:ident => $expr:expr) => {{
        type $C = $t;
        $expr
    }};
}

fn canon_of(index: usize, seed: u64) -> u64 {
    by_index!(index, C => C::canon(seed))
}

/// The seed used for component `index` of the `k`th entity of a batch.
fn elem_seed(seed: u64, k: usize, index: usize) -> u64 {
    seed.wrapping_add(k as u64).wrapping_add(index as u64)
}

// ---------------------------------------------------------------------------------------------
// Reference model
// ---------------------------------------------------------------------------------------------

/// The expected value of each component of an entity, if it has it.
type Slots = [Option<u64>; COMPONENTS];

fn slots_for(mask: u8, seed: u64) -> Slots {
    let mut slots = [None; COMPONENTS];
    for (i, slot) in slots.iter_mut().enumerate() {
        if mask & (1 << i) != 0 {
            *slot = Some(canon_of(i, elem_seed(seed, 0, i)));
        }
    }
    slots
}

/// What a world is expected to contain.
#[derive(Default)]
struct Model {
    /// Entities in insertion order, so that random indices can pick one.
    order: Vec<Entity>,
    data: HashMap<Entity, Slots>,
}

impl Model {
    fn insert(&mut self, entity: Entity, slots: Slots) {
        if self.data.insert(entity, slots).is_none() {
            self.order.push(entity);
        }
    }

    fn remove(&mut self, entity: Entity) -> bool {
        if self.data.remove(&entity).is_none() {
            return false;
        }
        let position = self.order.iter().position(|e| *e == entity).unwrap();
        self.order.swap_remove(position);
        true
    }

    fn pick(&self, index: u16) -> Option<Entity> {
        if self.order.is_empty() {
            None
        } else {
            Some(self.order[usize::from(index) % self.order.len()])
        }
    }

    fn tracked(&self) -> usize {
        self.data.values().filter(|s| s[TRACKED].is_some()).count()
    }

    /// The entities which have component `filter`, or all of them if there is no filter.
    fn matching(&self, filter: Option<usize>) -> Vec<Entity> {
        self.order
            .iter()
            .copied()
            .filter(|e| filter.is_none_or(|i| self.data[e][i].is_some()))
            .collect()
    }
}

fn note_removed(history: &mut Vec<Entity>, entity: Entity) {
    if history.len() >= REMOVED_HISTORY {
        history.remove(0);
    }
    history.push(entity);
}

// ---------------------------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------------------------

/// How to call [`World::pack`].
#[derive(Debug, Clone, Copy, Arbitrary)]
pub struct PackChoice {
    stability: u8,
    always_fragmented: bool,
    max_iteration: u8,
}

impl PackChoice {
    fn options(self) -> PackOptions {
        PackOptions {
            stability_threshold: u64::from(self.stability % 4),
            fragmentation_threshold: if self.always_fragmented {
                0.0
            } else {
                1.0 / 64.0
            },
            maximum_iteration_size: match self.max_iteration % 3 {
                0 => 1,
                1 => 16,
                _ => usize::MAX,
            },
        }
    }
}

/// A single operation. Indices and world numbers are reduced modulo what exists,
/// so every value is valid;
/// operations which cannot apply (e.g. removing from an empty world) are skipped.
#[derive(Debug, Arbitrary)]
pub enum Op {
    /// `World::push` of an entity with the components in `mask`.
    Push { world: u8, mask: u8, seed: u64 },
    /// `World::push_with_id`, reusing the ID of an entity of either world.
    PushWithId {
        world: u8,
        id_world: u8,
        index: u16,
        mask: u8,
        seed: u64,
    },
    /// `World::extend` with the components in `mask`, as an array of structs or a struct of arrays.
    Extend {
        world: u8,
        mask: u8,
        soa: bool,
        count: u8,
        seed: u64,
    },
    /// `World::remove`.
    Remove { world: u8, index: u16 },
    /// `World::clear`.
    Clear { world: u8 },
    /// `Entry::add_component`, which also replaces an existing component's value.
    AddComponent {
        world: u8,
        index: u16,
        component: u8,
        seed: u64,
    },
    /// `Entry::remove_component`.
    RemoveComponent {
        world: u8,
        index: u16,
        component: u8,
    },
    /// Mutates every instance of a component through a mutable query.
    Bump { world: u8, component: u8 },
    /// `World::pack`.
    Pack { world: u8, options: PackChoice },
    /// `World::move_from` the other world, optionally only entities with a component.
    MoveFrom { dst: u8, filter: Option<u8> },
    /// `World::clone_from` the other world, copying only the components in `registered`.
    CloneFrom {
        dst: u8,
        filter: Option<u8>,
        registered: u8,
    },
    /// `World::clone_from_single` from the other world.
    CloneFromSingle { dst: u8, index: u16, registered: u8 },
}

/// The full input: how components are grouped, and the operations to run.
#[derive(Debug, Arbitrary)]
pub struct Input {
    /// For each component, the group (0..3) it belongs to, or ungrouped.
    /// Both worlds use the same grouping.
    groups: [u8; COMPONENTS],
    ops: Vec<Op>,
}

/// The grouping of components, in terms of component masks.
///
/// A group `[A, B, C]` requires that every archetype contains a *prefix* of it (`{}`, `{A}`,
/// `{A, B}` or `{A, B, C}`), otherwise the component storages disagree on where to insert the
/// archetype and panic. That precondition is not checked by legion, so the harness has to keep
/// every layout it creates valid, and these masks are how it does so. Groups list their
/// components in ascending component index.
struct Groups {
    assignment: [u8; COMPONENTS],
    /// For each component, the members of its group which come before it.
    before: [u8; COMPONENTS],
    /// For each component, the members of its group which come after it.
    after: [u8; COMPONENTS],
}

impl Groups {
    fn new(assignment: &[u8; COMPONENTS]) -> Self {
        // Group 3 means "ungrouped".
        let assignment = assignment.map(|g| g % 4);
        let mut before = [0; COMPONENTS];
        let mut after = [0; COMPONENTS];
        for i in 0..COMPONENTS {
            for j in 0..COMPONENTS {
                if i != j && assignment[i] < 3 && assignment[i] == assignment[j] {
                    if j < i {
                        before[i] |= 1 << j;
                    } else {
                        after[i] |= 1 << j;
                    }
                }
            }
        }
        Self {
            assignment,
            before,
            after,
        }
    }

    /// Adds the group members which precede each member of `mask`.
    fn up_close(&self, mask: u8) -> u8 {
        (0..COMPONENTS)
            .filter(|i| mask & (1 << i) != 0)
            .fold(mask, |mask, i| mask | self.before[i])
    }

    /// Drops the members of `mask` which are not preceded by all of their group.
    fn down_close(&self, mask: u8) -> u8 {
        (0..COMPONENTS).fold(0, |kept, i| {
            if mask & (1 << i) != 0 && self.before[i] & !kept == 0 {
                kept | (1 << i)
            } else {
                kept
            }
        })
    }

    /// A non-empty, valid mask derived from a random byte.
    fn layout(&self, random: u8) -> u8 {
        self.up_close(random % 31 + 1)
    }
}

// ---------------------------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------------------------

fn make_world(groups: &Groups) -> World {
    let mut members: [Vec<ComponentTypeId>; 3] = Default::default();
    for i in 0..COMPONENTS {
        if let Some(group) = members.get_mut(usize::from(groups.assignment[i])) {
            group.push(by_index!(i, C => ComponentTypeId::of::<C>()));
        }
    }
    let groups = members
        .into_iter()
        .filter(|members| !members.is_empty())
        .map(GroupDef::from_vec)
        .collect();
    World::new(WorldOptions { groups })
}

/// Expands `$handler!($args...; 0 => Pos, 3 => Boxed, ...)` for the component types in `$mask`
/// (1..=31), so that a runtime mask can select a statically typed tuple.
macro_rules! with_layout {
    ($mask:expr, $handler:ident($($args:tt)*)) => {
        match $mask {
            1 => $handler!($($args)*; 0 => Pos),
            2 => $handler!($($args)*; 1 => Unit),
            3 => $handler!($($args)*; 0 => Pos, 1 => Unit),
            4 => $handler!($($args)*; 2 => Aligned),
            5 => $handler!($($args)*; 0 => Pos, 2 => Aligned),
            6 => $handler!($($args)*; 1 => Unit, 2 => Aligned),
            7 => $handler!($($args)*; 0 => Pos, 1 => Unit, 2 => Aligned),
            8 => $handler!($($args)*; 3 => Boxed),
            9 => $handler!($($args)*; 0 => Pos, 3 => Boxed),
            10 => $handler!($($args)*; 1 => Unit, 3 => Boxed),
            11 => $handler!($($args)*; 0 => Pos, 1 => Unit, 3 => Boxed),
            12 => $handler!($($args)*; 2 => Aligned, 3 => Boxed),
            13 => $handler!($($args)*; 0 => Pos, 2 => Aligned, 3 => Boxed),
            14 => $handler!($($args)*; 1 => Unit, 2 => Aligned, 3 => Boxed),
            15 => $handler!($($args)*; 0 => Pos, 1 => Unit, 2 => Aligned, 3 => Boxed),
            16 => $handler!($($args)*; 4 => Tracked),
            17 => $handler!($($args)*; 0 => Pos, 4 => Tracked),
            18 => $handler!($($args)*; 1 => Unit, 4 => Tracked),
            19 => $handler!($($args)*; 0 => Pos, 1 => Unit, 4 => Tracked),
            20 => $handler!($($args)*; 2 => Aligned, 4 => Tracked),
            21 => $handler!($($args)*; 0 => Pos, 2 => Aligned, 4 => Tracked),
            22 => $handler!($($args)*; 1 => Unit, 2 => Aligned, 4 => Tracked),
            23 => $handler!($($args)*; 0 => Pos, 1 => Unit, 2 => Aligned, 4 => Tracked),
            24 => $handler!($($args)*; 3 => Boxed, 4 => Tracked),
            25 => $handler!($($args)*; 0 => Pos, 3 => Boxed, 4 => Tracked),
            26 => $handler!($($args)*; 1 => Unit, 3 => Boxed, 4 => Tracked),
            27 => $handler!($($args)*; 0 => Pos, 1 => Unit, 3 => Boxed, 4 => Tracked),
            28 => $handler!($($args)*; 2 => Aligned, 3 => Boxed, 4 => Tracked),
            29 => $handler!($($args)*; 0 => Pos, 2 => Aligned, 3 => Boxed, 4 => Tracked),
            30 => $handler!($($args)*; 1 => Unit, 2 => Aligned, 3 => Boxed, 4 => Tracked),
            31 => $handler!(
                $($args)*; 0 => Pos, 1 => Unit, 2 => Aligned, 3 => Boxed, 4 => Tracked
            ),
            _ => unreachable!("layout masks are in 1..=31"),
        }
    };
}

/// Pushes one entity, with `World::push` or `World::push_with_id`.
macro_rules! push_handler {
    ($world:expr, $id:expr, $seed:expr; $($i:literal => $T:ty),+) => {{
        let components = ($(<$T>::make(<$T>::canon(elem_seed($seed, 0, $i))),)+);
        match $id {
            None => $world.push(components),
            Some(entity) => {
                $world.push_with_id(entity, components);
                entity
            }
        }
    }};
}

/// Extends a world with `$n` entities, as an array of structs or a struct of arrays.
macro_rules! extend_handler {
    ($world:expr, $soa:expr, $n:expr, $seed:expr; $($i:literal => $T:ty),+) => {{
        let n: usize = $n;
        let seed: u64 = $seed;
        if $soa {
            $world
                .extend(
                    (
                        $(
                            (0..n)
                                .map(|k| <$T>::make(<$T>::canon(elem_seed(seed, k, $i))))
                                .collect::<Vec<$T>>(),
                        )+
                    )
                        .into_soa(),
                )
                .to_vec()
        } else {
            $world
                .extend(
                    (0..n)
                        .map(|k| ($(<$T>::make(<$T>::canon(elem_seed(seed, k, $i))),)+))
                        .collect::<Vec<_>>(),
                )
                .to_vec()
        }
    }};
}

/// Pushes an entity with the components in `mask` (1..=31).
fn push_mask(world: &mut World, id: Option<Entity>, mask: u8, seed: u64) -> Entity {
    with_layout!(mask, push_handler(world, id, seed))
}

/// Extends the world with `n` entities with the components in `mask` (1..=31).
fn extend_mask(world: &mut World, mask: u8, soa: bool, n: usize, seed: u64) -> Vec<Entity> {
    with_layout!(mask, extend_handler(world, soa, n, seed))
}

/// Builds a `Duplicate` merger which registers the components in `registered`,
/// truncated so that cloned entities keep valid layouts (all components if that leaves none).
/// Returns it and the effective mask.
fn duplicate(groups: &Groups, registered: u8) -> (Duplicate, u8) {
    let mask = match groups.down_close(registered % 32) {
        0 => 31,
        mask => mask,
    };
    let mut dup = Duplicate::new();
    if mask & 1 != 0 {
        dup.register_copy::<Pos>();
    }
    if mask & 2 != 0 {
        dup.register_copy::<Unit>();
    }
    if mask & 4 != 0 {
        dup.register_copy::<Aligned>();
    }
    if mask & 8 != 0 {
        dup.register_clone::<Boxed>();
    }
    if mask & 16 != 0 {
        dup.register_clone::<Tracked>();
    }
    (dup, mask)
}

fn mask_slots(mut slots: Slots, mask: u8) -> Slots {
    for (i, slot) in slots.iter_mut().enumerate() {
        if mask & (1 << i) == 0 {
            *slot = None;
        }
    }
    slots
}

/// Returns `(destination, source)`.
fn split(worlds: &mut [World; 2], dst: usize) -> (&mut World, &mut World) {
    let [a, b] = worlds;
    if dst == 0 {
        (a, b)
    } else {
        (b, a)
    }
}

struct Harness {
    groups: Groups,
    worlds: [World; 2],
    models: [Model; 2],
    /// Entities recently removed from each world.
    removed: [Vec<Entity>; 2],
}

impl Harness {
    fn new(assignment: &[u8; COMPONENTS]) -> Self {
        let groups = Groups::new(assignment);
        Self {
            worlds: [make_world(&groups), make_world(&groups)],
            groups,
            models: Default::default(),
            removed: Default::default(),
        }
    }

    fn apply(&mut self, op: Op) {
        match op {
            Op::Push { world, mask, seed } => {
                let w = usize::from(world & 1);
                let mask = self.groups.layout(mask);
                let slots = slots_for(mask, seed);
                let entity = push_mask(&mut self.worlds[w], None, mask, seed);
                self.assert_fresh(entity);
                self.models[w].insert(entity, slots);
            }
            Op::PushWithId {
                world,
                id_world,
                index,
                mask,
                seed,
            } => {
                let w = usize::from(world & 1);
                let Some(entity) = self.models[usize::from(id_world & 1)].pick(index) else {
                    return;
                };
                let mask = self.groups.layout(mask);
                let slots = slots_for(mask, seed);
                // `push_with_id` replaces an existing entity with that ID.
                self.models[w].remove(entity);
                push_mask(&mut self.worlds[w], Some(entity), mask, seed);
                self.models[w].insert(entity, slots);
            }
            Op::Extend {
                world,
                mask,
                soa,
                count,
                seed,
            } => {
                let w = usize::from(world & 1);
                let n = usize::from(count) % MAX_EXTEND + 1;
                let mask = self.groups.layout(mask);
                let entities = extend_mask(&mut self.worlds[w], mask, soa, n, seed);
                assert_eq!(
                    entities.len(),
                    n,
                    "extend returned the wrong number of entities"
                );
                for (k, entity) in entities.into_iter().enumerate() {
                    self.assert_fresh(entity);
                    let mut slots = [None; COMPONENTS];
                    for (i, slot) in slots.iter_mut().enumerate() {
                        if mask & (1 << i) != 0 {
                            *slot = Some(canon_of(i, elem_seed(seed, k, i)));
                        }
                    }
                    self.models[w].insert(entity, slots);
                }
            }
            Op::Remove { world, index } => {
                let w = usize::from(world & 1);
                let Some(entity) = self.models[w].pick(index) else {
                    return;
                };
                assert!(
                    self.worlds[w].remove(entity),
                    "failed to remove a live entity"
                );
                assert!(
                    !self.worlds[w].remove(entity),
                    "removed the same entity twice"
                );
                self.models[w].remove(entity);
                note_removed(&mut self.removed[w], entity);
            }
            Op::Clear { world } => {
                let w = usize::from(world & 1);
                self.worlds[w].clear();
                for entity in std::mem::take(&mut self.models[w]).order {
                    note_removed(&mut self.removed[w], entity);
                }
            }
            Op::AddComponent {
                world,
                index,
                component,
                seed,
            } => {
                let w = usize::from(world & 1);
                let Some(entity) = self.models[w].pick(index) else {
                    return;
                };
                let component = usize::from(component) % COMPONENTS;
                let present = self.present_mask(w, entity);
                // Add the earlier members of the component's group first, so that every
                // intermediate layout is valid. An existing component is simply replaced.
                let wanted = self.groups.up_close(1 << component);
                let mut entry = self.worlds[w]
                    .entry(entity)
                    .expect("live entity has no entry");
                for i in 0..COMPONENTS {
                    if wanted & (1 << i) != 0 && (present & (1 << i) == 0 || i == component) {
                        let value = canon_of(i, elem_seed(seed, 0, i));
                        by_index!(i, C => entry.add_component(C::make(value)));
                        self.models[w].data.get_mut(&entity).unwrap()[i] = Some(value);
                    }
                }
            }
            Op::RemoveComponent {
                world,
                index,
                component,
            } => {
                let w = usize::from(world & 1);
                let Some(entity) = self.models[w].pick(index) else {
                    return;
                };
                let component = usize::from(component) % COMPONENTS;
                // Remove the later members of the component's group first, so that every
                // intermediate layout is valid.
                let unwanted = (1 << component) | self.groups.after[component];
                let mut entry = self.worlds[w]
                    .entry(entity)
                    .expect("live entity has no entry");
                for i in (0..COMPONENTS).rev() {
                    if unwanted & (1 << i) != 0 {
                        by_index!(i, C => entry.remove_component::<C>());
                        self.models[w].data.get_mut(&entity).unwrap()[i] = None;
                    }
                }
            }
            Op::Bump { world, component } => {
                let w = usize::from(world & 1);
                let component = usize::from(component) % COMPONENTS;
                by_index!(component, C => {
                    for c in <&mut C>::query().iter_mut(&mut self.worlds[w]) {
                        *c = C::make(C::canon(c.value().wrapping_add(1)));
                    }
                });
                for slots in self.models[w].data.values_mut() {
                    if let Some(value) = &mut slots[component] {
                        *value = canon_of(component, value.wrapping_add(1));
                    }
                }
            }
            Op::Pack { world, options } => {
                // Packing must not change anything observable.
                self.worlds[usize::from(world & 1)].pack(options.options());
            }
            Op::MoveFrom { dst, filter } => {
                let d = usize::from(dst & 1);
                let s = 1 - d;
                let filter = filter.map(|f| usize::from(f) % COMPONENTS);
                let matched = self.models[s].matching(filter);
                {
                    let (dst_world, src_world) = split(&mut self.worlds, d);
                    match filter {
                        None => dst_world.move_from(src_world, &any()),
                        Some(i) => {
                            by_index!(i, C => dst_world.move_from(src_world, &component::<C>()))
                        }
                    }
                }
                for entity in matched {
                    let slots = self.models[s].data[&entity];
                    // An entity with the same ID in the destination is replaced.
                    self.models[d].remove(entity);
                    self.models[d].insert(entity, slots);
                    self.models[s].remove(entity);
                    note_removed(&mut self.removed[s], entity);
                }
            }
            Op::CloneFrom {
                dst,
                filter,
                registered,
            } => {
                let d = usize::from(dst & 1);
                let s = 1 - d;
                let filter = filter.map(|f| usize::from(f) % COMPONENTS);
                let matched = self.models[s].matching(filter);
                let (mut dup, mask) = duplicate(&self.groups, registered);
                let mapping = {
                    let (dst_world, src_world) = split(&mut self.worlds, d);
                    let src_world: &World = src_world;
                    match filter {
                        None => dst_world.clone_from(src_world, &any(), &mut dup),
                        Some(i) => {
                            by_index!(
                                i, C => dst_world.clone_from(src_world, &component::<C>(), &mut dup)
                            )
                        }
                    }
                };
                assert_eq!(
                    mapping.len(),
                    matched.len(),
                    "clone_from mapped the wrong entities"
                );
                for entity in matched {
                    let cloned = *mapping
                        .get(&entity)
                        .expect("entity missing from the mapping");
                    assert!(
                        !self.models[d].data.contains_key(&cloned),
                        "clone_from reused an existing ID"
                    );
                    let slots = mask_slots(self.models[s].data[&entity], mask);
                    self.models[d].insert(cloned, slots);
                }
            }
            Op::CloneFromSingle {
                dst,
                index,
                registered,
            } => {
                let d = usize::from(dst & 1);
                let s = 1 - d;
                let Some(entity) = self.models[s].pick(index) else {
                    return;
                };
                let (mut dup, mask) = duplicate(&self.groups, registered);
                let cloned = {
                    let (dst_world, src_world) = split(&mut self.worlds, d);
                    dst_world.clone_from_single(src_world, entity, &mut dup)
                };
                assert!(
                    !self.models[d].data.contains_key(&cloned),
                    "clone_from_single reused an existing ID"
                );
                let slots = mask_slots(self.models[s].data[&entity], mask);
                self.models[d].insert(cloned, slots);
            }
        }
    }

    /// The mask of components that the model says `entity` has.
    fn present_mask(&self, w: usize, entity: Entity) -> u8 {
        let slots = self.models[w].data[&entity];
        (0..COMPONENTS).fold(0, |mask, i| mask | (u8::from(slots[i].is_some()) << i))
    }

    /// Newly allocated entity IDs must not collide with any existing entity.
    fn assert_fresh(&self, entity: Entity) {
        // An ID is only reused through `push_with_id`, so a fresh one is in neither model.
        for model in &self.models {
            assert!(
                !model.data.contains_key(&entity),
                "allocated an ID which is already in use"
            );
        }
    }

    /// Compares everything observable about the worlds with the models.
    fn verify(&self) {
        for w in 0..2 {
            let world = &self.worlds[w];
            let model = &self.models[w];

            assert_eq!(
                world.len(),
                model.data.len(),
                "world {w}: wrong entity count"
            );

            for (entity, slots) in &model.data {
                assert!(world.contains(*entity), "world {w}: lost an entity");
                let entry = world.entry_ref(*entity).expect("live entity has no entry");
                for (i, expected) in slots.iter().enumerate() {
                    by_index!(i, C => check_entry::<C>(&entry, *expected));
                }
            }

            for entity in &self.removed[w] {
                assert_eq!(
                    world.contains(*entity),
                    model.data.contains_key(entity),
                    "world {w}: wrong liveness for a removed entity"
                );
            }

            let all: Vec<Entity> = Entity::query().iter(world).copied().collect();
            assert_eq!(all.len(), model.data.len(), "world {w}: entity query count");
            for entity in all {
                assert!(
                    model.data.contains_key(&entity),
                    "world {w}: unexpected entity"
                );
            }

            for i in 0..COMPONENTS {
                by_index!(i, C => check_query::<C>(world, model, i));
            }
            check_pair_query(world, model);
        }

        let expected = self.models.iter().map(Model::tracked).sum::<usize>();
        assert_eq!(
            live(),
            expected as isize,
            "live component count does not match the models"
        );
    }
}

fn check_entry<C: Fuzzed>(entry: &EntryRef<'_>, expected: Option<u64>) {
    match (entry.get_component::<C>(), expected) {
        (Ok(component), Some(value)) => {
            assert_eq!(component.value(), value, "wrong {} value", type_name::<C>());
            assert_eq!(
                std::ptr::from_ref(component).addr() % align_of::<C>(),
                0,
                "misaligned {}",
                type_name::<C>()
            );
        }
        (Err(_), None) => {}
        (Ok(_), None) => panic!("unexpected {}", type_name::<C>()),
        (Err(err), Some(_)) => panic!("missing {}: {err:?}", type_name::<C>()),
    }
}

fn check_query<C: Fuzzed>(world: &World, model: &Model, index: usize) {
    let found: Vec<(Entity, u64)> = <(Entity, &C)>::query()
        .iter(world)
        .map(|(entity, component)| (*entity, component.value()))
        .collect();
    let expected = model.data.values().filter(|s| s[index].is_some()).count();
    assert_eq!(found.len(), expected, "{} query count", type_name::<C>());
    for (entity, value) in found {
        assert_eq!(
            model.data.get(&entity).and_then(|s| s[index]),
            Some(value),
            "{} query value",
            type_name::<C>()
        );
    }
}

/// A two-component query, which iterates two storages in lock-step.
fn check_pair_query(world: &World, model: &Model) {
    let found: Vec<(Entity, u64, u64)> = <(Entity, &Pos, &Tracked)>::query()
        .iter(world)
        .map(|(entity, pos, tracked)| (*entity, pos.value(), tracked.value()))
        .collect();
    let expected = model
        .data
        .values()
        .filter(|s| s[0].is_some() && s[TRACKED].is_some())
        .count();
    assert_eq!(found.len(), expected, "pair query count");
    for (entity, pos, tracked) in found {
        let slots = model
            .data
            .get(&entity)
            .expect("pair query returned an unknown entity");
        assert_eq!(
            (slots[0], slots[TRACKED]),
            (Some(pos), Some(tracked)),
            "pair query value"
        );
    }
}

/// Runs a fuzz input. Panics if the worlds ever disagree with the model.
pub fn run(input: Input) {
    LIVE.with(|live| live.set(0));
    {
        let mut harness = Harness::new(&input.groups);
        harness.verify();
        for op in input.ops.into_iter().take(MAX_OPS) {
            harness.apply(op);
            harness.verify();
        }
    }
    assert_eq!(live(), 0, "components were leaked or dropped twice");
}

/// Decodes `data` as an [`Input`] and runs it. Inputs which cannot be decoded are ignored.
pub fn run_bytes(data: &[u8]) {
    if let Ok(input) = Input::arbitrary_take_rest(arbitrary::Unstructured::new(data)) {
        run(input);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `run_bytes` deterministic pseudo-random inputs, so the harness runs under a plain
    /// `cargo test` (and Miri) without a fuzzer.
    #[test]
    fn random_inputs() {
        let (runs, len) = if cfg!(miri) { (2, 512) } else { (200, 4096) };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..runs {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    // xorshift64
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 24) as u8
                })
                .collect();
            run_bytes(&data);
        }
    }
}
