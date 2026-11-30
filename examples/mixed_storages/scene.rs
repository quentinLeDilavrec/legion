//! The components, and the sources which put them in the storages they are kept in.
//!
//! | component      | storage                                      | why                             |
//! |----------------|----------------------------------------------|---------------------------------|
//! | `Pos`, `Vel`   | `InterleavedStorage`, records of both        | always read together            |
//! | `Children`     | `EnumStorage`, split by variant              | mostly one small variant        |
//! | `Name`         | `PlainStorage`, one array, never rearranged  | strings: nothing to gain        |
//! | `Health`       | `PackedStorage`, `Component::Storage`        | the default, queries read it    |

use std::mem::ManuallyDrop;

use legion::internals::{
    entity::Entity,
    insert::{
        ArchetypeSource, ArchetypeWriter, ComponentSource, IntoComponentSource,
        UnknownComponentWriter,
    },
    storage::{
        archetype::EntityLayout, component::ComponentTypeId, interleaved::InterleavedLayout,
        packed::PlainStorage, spec::StorageSpec, split_enum::EnumStorage,
    },
};

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Pos {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Vel {
    pub dx: f32,
    pub dy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Health(pub u32);

#[derive(Clone, Debug, PartialEq)]
pub struct Name(pub String);

legion::split_enum! {
    /// The children of a scene node, as the index of the first one and how many there are. Most
    /// nodes are leaves, and a plain enum pays for its biggest variant whatever it holds.
    #[derive(Clone, Debug, PartialEq)]
    pub enum Children {
        Leaf,
        One(u32),
        Few { first: u32, len: u8 },
        Many([u32; 8]),
    }
}

/// An entity with everything: a node which moves, has a name, and has children.
#[derive(Clone, Debug, PartialEq)]
pub struct Full {
    pub pos: Pos,
    pub vel: Vel,
    pub children: Children,
    pub health: Health,
    pub name: Name,
}

/// An entity which is only part of the tree: it has children and health.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub children: Children,
    pub health: Health,
}

pub fn children_for(i: usize) -> Children {
    match i % 10 {
        9 => Children::Many([i as u32; 8]),
        7 => {
            Children::Few {
                first: i as u32,
                len: (i % 5) as u8,
            }
        }
        6 => Children::One(i as u32),
        _ => Children::Leaf,
    }
}

pub fn full_rows(count: usize) -> Vec<Full> {
    (0..count)
        .map(|i| {
            Full {
                pos: Pos {
                    x: i as f32,
                    y: -(i as f32),
                },
                vel: Vel {
                    dx: 1.0,
                    dy: i as f32 * 0.5,
                },
                children: children_for(i),
                health: Health(100 + i as u32),
                name: Name(format!("node {i}")),
            }
        })
        .collect()
}

pub fn light_rows(count: usize) -> Vec<Light> {
    (0..count)
        .map(|i| {
            Light {
                children: children_for(i),
                health: Health(i as u32),
            }
        })
        .collect()
}

// ---- Which storage each component is kept in ----

fn register_children(layout: &mut EntityLayout) {
    // Safety: an `EnumStorage<Children>` stores `Children`.
    unsafe {
        layout.register_component_with(
            ComponentTypeId::of::<Children>(),
            StorageSpec::of::<EnumStorage<Children>>(),
        );
    }
}

/// `Pos` and `Vel` in records of both, `Children` split, `Name` in a plain array, `Health` in
/// the default storage.
pub fn register_full(layout: &mut EntityLayout) {
    InterleavedLayout::new()
        .field::<Pos>()
        .field::<Vel>()
        .register_in(layout);
    register_children(layout);
    layout.register_component::<Health>();
    layout.register_component_in::<Name, PlainStorage<Name>>();
}

/// `Children` split, `Health` in the default storage.
pub fn register_light(layout: &mut EntityLayout) {
    register_children(layout);
    layout.register_component::<Health>();
}

/// Like [`register_light`], but asks for `Health` in a plain array: this contradicts
/// [`register_full`] and [`register_light`], and a world which has `Health` in the default
/// storage refuses it.
pub fn register_light_with_plain_health(layout: &mut EntityLayout) {
    register_children(layout);
    layout.register_component_in::<Health, PlainStorage<Health>>();
}

// ---- Sources ----

/// A kind of entity: which writers it needs, and how it puts its components in them.
pub trait Row: Send + Sync + 'static {
    type Targets<'a>;

    fn claim<'a>(writer: &mut ArchetypeWriter<'a>) -> Self::Targets<'a>;

    fn put(self, targets: &mut Self::Targets<'_>);
}

/// Writes a component through the untyped writer, which works for whichever storage it is in.
fn put<T>(target: &mut UnknownComponentWriter<'_>, value: T) {
    // The storage owns the bytes now.
    let value = ManuallyDrop::new(value);
    // Safety: `value` is a valid `T`, never used or dropped again. The layout of the source
    // asked for a storage of `T`s.
    unsafe { target.extend_memcopy_raw(std::ptr::from_ref::<T>(&value).cast(), 1) };
}

impl Row for Full {
    type Targets<'a> = [UnknownComponentWriter<'a>; 5];

    fn claim<'a>(writer: &mut ArchetypeWriter<'a>) -> Self::Targets<'a> {
        [
            writer.claim_components_unknown(ComponentTypeId::of::<Pos>()),
            writer.claim_components_unknown(ComponentTypeId::of::<Vel>()),
            writer.claim_components_unknown(ComponentTypeId::of::<Children>()),
            writer.claim_components_unknown(ComponentTypeId::of::<Health>()),
            writer.claim_components_unknown(ComponentTypeId::of::<Name>()),
        ]
    }

    fn put(self, targets: &mut Self::Targets<'_>) {
        let [pos, vel, children, health, name] = targets;
        put(pos, self.pos);
        put(vel, self.vel);
        put(children, self.children);
        put(health, self.health);
        put(name, self.name);
    }
}

impl Row for Light {
    type Targets<'a> = [UnknownComponentWriter<'a>; 2];

    fn claim<'a>(writer: &mut ArchetypeWriter<'a>) -> Self::Targets<'a> {
        [
            writer.claim_components_unknown(ComponentTypeId::of::<Children>()),
            writer.claim_components_unknown(ComponentTypeId::of::<Health>()),
        ]
    }

    fn put(self, targets: &mut Self::Targets<'_>) {
        let [children, health] = targets;
        put(children, self.children);
        put(health, self.health);
    }
}

/// Entities of one kind, and the storages they ask for.
pub struct Batch<T> {
    rows: std::vec::IntoIter<T>,
    register: fn(&mut EntityLayout),
}

impl<T> Batch<T> {
    fn layout_now(&self) -> EntityLayout {
        let mut layout = EntityLayout::new();
        (self.register)(&mut layout);
        layout
    }
}

pub fn full(rows: Vec<Full>) -> Batch<Full> {
    Batch {
        rows: rows.into_iter(),
        register: register_full,
    }
}

pub fn light(rows: Vec<Light>) -> Batch<Light> {
    Batch {
        rows: rows.into_iter(),
        register: register_light,
    }
}

pub fn light_with_plain_health(rows: Vec<Light>) -> Batch<Light> {
    Batch {
        rows: rows.into_iter(),
        register: register_light_with_plain_health,
    }
}

impl<T: Row> ArchetypeSource for Batch<T> {
    type Filter = EntityLayout;

    fn filter(&self) -> EntityLayout {
        self.layout_now()
    }

    fn layout(&mut self) -> EntityLayout {
        self.layout_now()
    }

    /// Makes the world check the storages against an archetype which already exists.
    fn chooses_storages(&self) -> bool {
        true
    }
}

impl<T: Row> ComponentSource for Batch<T> {
    fn push_components<'a>(
        &mut self,
        writer: &mut ArchetypeWriter<'a>,
        mut entities: impl Iterator<Item = Entity>,
    ) {
        let mut targets = T::claim(writer);
        for row in &mut self.rows {
            writer.push(entities.next().unwrap());
            row.put(&mut targets);
        }
    }
}

impl<T: Row> IntoComponentSource for Batch<T> {
    type Source = Self;

    fn into(self) -> Self {
        self
    }
}
