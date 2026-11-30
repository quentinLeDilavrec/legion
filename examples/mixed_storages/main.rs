//! One world, four kinds of storage: the default packed one, interleaved records, an enum split by
//! variant, and a plain array.
//!
//! Run with `cargo run --example mixed_storages --features internals`, and test with
//! `cargo test --example mixed_storages --features internals`.
//!
//! The source of an insert says which storage each component type is kept in (see `scene.rs`).
//! The world creates the storages when it makes the first archetype which has the type, and every
//! later insert, move or merge is checked against them: `World::install_storages` runs
//!
//! - when an archetype is made,
//! - when a source which chooses storages inserts into an archetype which exists, and
//! - when entities are moved in from another world, before anything moves.
//!
//! The demo goes through each of them. Queries only know `Component::Storage`, so they read
//! `Health` but would panic on the others: those are read through the world's `Components`.

// This is an example API: the demo below does not call every method.
#![allow(dead_code)]

#[cfg(feature = "strided")]
mod scene;

#[cfg(all(test, feature = "strided"))]
mod tests;

#[cfg(not(feature = "strided"))]
fn main() {
    eprintln!("this example needs the `strided` feature, which interleaved storages need");
}

#[cfg(feature = "strided")]
fn main() {
    demo::run();
}

#[cfg(feature = "strided")]
mod demo {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use legion::{
        internals::{
            query::filter::filter_fns::any,
            storage::{component::ComponentTypeId, PackOptions},
        },
        query::IntoQuery,
        World,
    };

    use crate::scene::{
        full, full_rows, light, light_rows, light_with_plain_health, Children, Health, Name, Pos,
        Vel,
    };

    fn storages(world: &World) {
        for (name, type_id) in [
            ("Pos", ComponentTypeId::of::<Pos>()),
            ("Vel", ComponentTypeId::of::<Vel>()),
            ("Children", ComponentTypeId::of::<Children>()),
            ("Name", ComponentTypeId::of::<Name>()),
            ("Health", ComponentTypeId::of::<Health>()),
        ] {
            let kind = world.components().get(type_id).map(|storage| {
                storage
                    .storage_name()
                    .replace("legion::internals::storage::", "")
            });
            println!("  {name:<9} {}", kind.as_deref().unwrap_or("(none yet)"));
        }
    }

    pub fn run() {
        let mut world = World::default();
        println!("an empty world has no storage:");
        storages(&world);

        // 1. Making the first archetype creates a storage for each of its component types, all
        //    of an interleaved group at once.
        world.extend(full(full_rows(100)));
        println!("\nafter 100 entities with everything:");
        storages(&world);

        // 2. A second kind of entity has some of the same components. Its archetype is new, and
        //    its components go to the storages which are there.
        world.extend(light(light_rows(50)));
        println!(
            "\nafter 50 entities with only children and health: {} entities",
            world.len()
        );

        // 3. A source which asks for another storage than the world has is refused, whether the
        //    archetype is new or not, and nothing changes.
        // The panic is expected: keep its default report out of the output.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let refused = catch_unwind(AssertUnwindSafe(|| {
            world.extend(light_with_plain_health(light_rows(5)));
        }));
        std::panic::set_hook(hook);
        if let Err(panic) = refused {
            let message = panic.downcast_ref::<String>().cloned().unwrap_or_default();
            println!("\nrefused: {message}");
        }
        println!("still {} entities", world.len());

        // 4. Packing rearranges the storages which can be: the enum is split by variant.
        world.pack(PackOptions::force());
        println!(
            "\nqueries read the default storage: {} entities have a Health",
            <&Health>::query().iter(&world).count()
        );

        // 5. Moving the entities to another world makes its storages from their layouts.
        let mut other = World::default();
        other.move_from(&mut world, &any());
        println!(
            "\nmoved to a new world: {} entities, which now keeps:",
            other.len()
        );
        storages(&other);
    }
}
