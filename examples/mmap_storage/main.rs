//! A component storage in memory-mapped files, written against legion's public `internals` traits.
//!
//! Run with `cargo run --example mmap_storage --features internals`, and test with
//! `cargo test --example mmap_storage --features internals`.
//!
//! The point is to find out whether a user can write their own file-backed storage with what
//! legion has. They can: [`mapped::MappedArray`] implements `ElementLayout` and `ArrayLayout`,
//! and the stock `PackingStorage` does the rest. The module docs of `mapped.rs` list what had to
//! be worked around.

// This is an example API: the demo below does not call every method.
#![allow(dead_code)]

#[cfg(all(unix, target_pointer_width = "64"))]
mod mapped;

#[cfg(all(test, not(miri), unix, target_pointer_width = "64"))]
mod tests;

#[cfg(not(all(unix, target_pointer_width = "64")))]
fn main() {
    eprintln!("this example needs a 64-bit unix");
}

#[cfg(all(unix, target_pointer_width = "64"))]
fn main() {
    demo::run();
}

/// A position, which is plain data and so can live in a file.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Pos {
    pub x: f32,
    pub y: f32,
}

#[cfg(all(unix, target_pointer_width = "64"))]
// Safety: `repr(C)`, two `f32`s, no padding, valid for any bit pattern.
unsafe impl mapped::Pod for Pos {}

/// A directory which is removed, with what is in it, when dropped.
pub struct ScratchDir(std::path::PathBuf);

impl ScratchDir {
    pub fn new(name: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "legion-{name}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("cannot create the scratch directory");
        Self(path)
    }

    pub fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.0));
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod demo {
    use legion::internals::storage::{
        archetype::ArchetypeIndex, component::ComponentTypeId, ComponentStorage, Components,
        PackOptions,
    };

    use crate::{
        mapped::{insert_archetype_in, MappedStorage},
        Pos, ScratchDir,
    };

    const COUNT: usize = 1_000_000;

    fn total(storage: &MappedStorage<Pos>) -> f64 {
        storage
            .get(ArchetypeIndex(0))
            .expect("the archetype exists")
            .into_iter()
            .map(|pos| f64::from(pos.x) + f64::from(pos.y))
            .sum()
    }

    pub fn run() {
        let dir = ScratchDir::new("mmap_storage");
        let type_id = ComponentTypeId::of::<Pos>();

        // The storage is in a `Components`, like any other, but a query would not find it:
        // `Component::Storage` is `PackedStorage` for every type.
        let mut components = Components::default();
        let storage =
            components.get_or_insert_with(type_id, || Box::new(MappedStorage::<Pos>::default()));
        insert_archetype_in(storage, dir.path(), "pos", ArchetypeIndex(0));

        let positions: Vec<Pos> = (0..COUNT)
            .map(|i| {
                Pos {
                    x: (i % 1000) as f32,
                    y: (i / 1000) as f32,
                }
            })
            .collect();
        let mapped = components
            .get_mut(type_id)
            .and_then(|storage| storage.downcast_mut::<MappedStorage<Pos>>())
            .expect("the storage was just made");
        // Safety: `Pos` is `Copy`, so the elements stay valid in the vec as well.
        unsafe { mapped.extend_memcopy(ArchetypeIndex(0), positions.as_ptr(), positions.len()) };

        let expected = total(mapped);
        let file = dir.path().join("pos-0.col");
        println!(
            "{COUNT} positions in {}: {} bytes on disk",
            file.display(),
            std::fs::metadata(&file).expect("the file exists").len()
        );
        println!("sum of the coordinates: {expected}");

        // Packing finds nothing to do: every archetype already has an allocation of its own.
        components.pack(&PackOptions::force());
        drop(components);

        // A new storage over the same file has the elements without reading them in.
        let mut reopened = MappedStorage::<Pos>::default();
        insert_archetype_in(&mut reopened, dir.path(), "pos", ArchetypeIndex(0));
        let slice = reopened
            .get(ArchetypeIndex(0))
            .expect("the archetype exists");
        println!("reopened: {} positions", slice.len());
        assert_eq!(total(&reopened), expected);
    }
}
