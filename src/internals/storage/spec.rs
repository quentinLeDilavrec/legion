//! How a world creates the storage of a component type.
//!
//! Every [`EntityLayout`](super::archetype::EntityLayout) carries, for each of its component
//! types, a [`StorageSpec`]. The first archetype of a world which has a type creates its storage
//! from the spec (see [`Components::install`]), and every later one checks that its spec agrees
//! with what is there: **a component type has one storage per world**, and asking for another is
//! an error, not a silent choice.
//!
//! A spec is one of:
//!
//! - a *constructor*: [`StorageSpec::of`] makes the storage with `Default`, which is what
//!   `Component::Storage` does for every type, and what a source picks another storage with;
//! - an *installer*: [`StorageSpec::group`] runs a function on the world's [`Components`], which
//!   registers the storage of this type **and possibly of others**. That is what a storage whose
//!   state is shared between component types needs, such as
//!   [`InterleavedLayout`](super::interleaved::InterleavedLayout): its storages cannot be made one
//!   at a time.
//!
//! A spec which knows the type of the storage it makes lets the world say what is wrong when two
//! disagree. [`StorageSpec::from_constructor`] does not: it takes any function, and trusts it.

use std::{
    any::{Any, TypeId},
    fmt,
    sync::Arc,
};

use super::{component::ComponentTypeId, Components, UnknownComponentStorage};

/// A function which registers one or several storages in a [`Components`].
pub type StorageInstaller = Arc<dyn Fn(&mut Components) + Send + Sync>;

/// The concrete type of a storage.
#[derive(Clone, Copy)]
struct StorageType {
    id: TypeId,
    name: &'static str,
}

impl StorageType {
    fn of<S: 'static>() -> Self {
        Self {
            id: TypeId::of::<S>(),
            name: std::any::type_name::<S>(),
        }
    }
}

#[derive(Clone)]
enum Install {
    Construct(fn() -> Box<dyn UnknownComponentStorage>),
    Group(StorageInstaller),
}

fn construct<S: UnknownComponentStorage + Default>() -> Box<dyn UnknownComponentStorage> {
    Box::new(S::default())
}

/// How to create the storage of one component type in a world. See the [module](self) docs.
#[derive(Clone)]
pub struct StorageSpec {
    storage: Option<StorageType>,
    install: Install,
}

impl StorageSpec {
    /// A spec which makes a storage of type `S` with [`Default`].
    pub fn of<S: UnknownComponentStorage + Default>() -> Self {
        Self {
            storage: Some(StorageType::of::<S>()),
            install: Install::Construct(construct::<S>),
        }
    }

    /// A spec which calls `constructor`.
    ///
    /// It does not know what it makes, so the world cannot tell whether a storage which is already
    /// there is the one it would have made. Prefer [`of`](Self::of).
    pub fn from_constructor(constructor: fn() -> Box<dyn UnknownComponentStorage>) -> Self {
        Self {
            storage: None,
            install: Install::Construct(constructor),
        }
    }

    /// A spec which runs `installer` to register the storage, of type `S`, of this component type.
    ///
    /// `installer` is only run when the world has no storage for this type yet. It must register
    /// one for it, and may register others, of the types which go with it. It has to leave the
    /// world's [`Components`] as it found it if it cannot, by panicking before it registers
    /// anything. It may be run again, for another world.
    pub fn group<S: UnknownComponentStorage>(installer: StorageInstaller) -> Self {
        Self {
            storage: Some(StorageType::of::<S>()),
            install: Install::Group(installer),
        }
    }

    /// The name of the type of storage this spec makes, if it knows it.
    pub fn storage_name(&self) -> Option<&'static str> {
        self.storage.map(|storage| storage.name)
    }

    /// Panics if `existing`, the storage a world has for `type_id`, is not what this spec makes.
    pub(super) fn check(&self, type_id: ComponentTypeId, existing: &dyn UnknownComponentStorage) {
        let Some(expected) = self.storage else {
            return;
        };
        if (existing as &dyn Any).type_id() != expected.id {
            panic!(
                "component `{type_id}` is stored in a `{}`, but this entity layout asks for a \
                 `{}`: a component type has one storage per world",
                existing.storage_name(),
                expected.name,
            );
        }
    }

    /// Creates the storage of `type_id` in `components`, which has none.
    pub(super) fn run(&self, type_id: ComponentTypeId, components: &mut Components) {
        match &self.install {
            Install::Construct(constructor) => {
                components.storages.insert(type_id, constructor());
            }
            Install::Group(installer) => {
                installer(components);
                let Some(installed) = components.storages.get(&type_id) else {
                    panic!(
                        "the installer of the storage of component `{type_id}` did not register it"
                    );
                };
                self.check(type_id, &**installed);
            }
        }
    }
}

impl fmt::Debug for StorageSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.install {
            Install::Construct(_) => "Construct",
            Install::Group(_) => "Group",
        };
        f.debug_struct("StorageSpec")
            .field("kind", &kind)
            .field("storage", &self.storage_name())
            .finish()
    }
}
