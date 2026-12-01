//! An append-only world with location-encoded entity IDs, built from legion's `internals`.
//!
//! Run with `cargo run --example append_only --features internals`, and test with
//! `cargo test --example append_only --features internals`.
//!
//! The idea: if entities are never removed or moved between archetypes,
//! an entity's `(archetype, position)` is fixed for life,
//! so the ID can simply *be* that pair.
//! That removes the `ID -> location` map and the generation counters a recycling scheme needs.
//! Components can still be added to the whole world afterwards (`add_global`),
//! because that changes layouts but not positions.
//! Lookups by anything other than the ID (an external ID, a content-derived key)
//! go through secondary `UniqueIndex`es that live next to the world.
//! Those never go stale, because the components their keys come from are frozen: the world refuses to mutate them.

// This is an example API: the demo below does not call every method.
#![allow(dead_code)]

mod csr;
mod id;
mod index;
mod world;

#[cfg(test)]
mod csr_tests;
#[cfg(test)]
mod storage_tests;
#[cfg(test)]
mod tests;

use index::UniqueIndex;
use world::AppendWorld;

fn main() {
    let mut world = AppendWorld::default();

    // Components that feed an index key must be declared immutable up front.
    world.freeze::<ExternalId>();
    world.freeze::<Name>();

    let mut by_external = UniqueIndex::<ExternalId>::new();
    let mut by_name = UniqueIndex::<String>::new();

    // Intrinsic IDs: key entities by their name. Dedup looks at that component only, whatever the
    // other components are.
    let rock = world
        .insert_unique(
            &mut by_name,
            (Name("rock".into()), Pos { x: 1.0, y: 2.0 }),
            |key| key.get::<Name>().0.clone(),
        )
        .id();
    let again = world.insert_unique(
        &mut by_name,
        (Name("rock".into()), Pos { x: 100.0, y: 100.0 }),
        |key| key.get::<Name>().0.clone(),
    );
    println!("rock = {rock}; inserting another \"rock\" -> {again:?}");
    println!("world still has {} entities", world.len());

    // Entities with other component sets land in other archetypes.
    let tree = world
        .insert_unique(
            &mut by_name,
            (
                Name("tree".into()),
                Pos { x: 5.0, y: 1.0 },
                Vel { dx: 0.0, dy: 0.0 },
            ),
            |key| key.get::<Name>().0.clone(),
        )
        .id();
    println!("tree = {tree}  (archetype:position)");

    // Externally assigned IDs, indexed by that ID. The reverse lookup is a component read.
    let npc = world.insert_unique(
        &mut by_external,
        (ExternalId(9001), Name("npc".into()), Pos { x: 0.0, y: 0.0 }),
        |key| *key.get::<ExternalId>(),
    );
    let impostor = world.insert_unique(
        &mut by_external,
        (
            ExternalId(9001),
            Name("impostor".into()),
            Pos { x: 9.0, y: 9.0 },
        ),
        |key| *key.get::<ExternalId>(),
    );
    println!("npc = {npc:?}, same external ID again = {impostor:?}");
    println!("lookup 9001 -> {:?}", by_external.get(&ExternalId(9001)));
    println!(
        "external ID of {} = {:?}",
        npc.id(),
        world.get::<ExternalId>(npc.id())
    );

    // Indexed components cannot be changed behind the index's back; others can.
    println!(
        "mutate a name:     {:?}",
        world.get_mut::<Name>(rock).map(|_| ())
    );
    println!(
        "mutate a position: {:?}",
        world.get_mut::<Pos>(rock).map(|_| ())
    );

    // A component added to the whole world later. IDs do not change.
    let before: Vec<_> = world.entities().collect();
    world.add_global(Color([0, 0, 0]));
    assert_eq!(before, world.entities().collect::<Vec<_>>());

    // New entities get the default too, unless they bring their own value.
    let bush = world
        .insert_unique(
            &mut by_name,
            (Name("bush".into()), Pos { x: 3.0, y: 3.0 }),
            |key| key.get::<Name>().0.clone(),
        )
        .id();
    let flower = world
        .insert_unique(
            &mut by_name,
            (Name("flower".into()), Color([255, 0, 128])),
            |key| key.get::<Name>().0.clone(),
        )
        .id();

    // Compute the real values later, from other components.
    world
        .for_each::<Pos, Color>(|_, pos, color| {
            *color = Color([(pos.x * 10.0) as u8, (pos.y * 10.0) as u8, 0]);
        })
        .expect("Color is not frozen");

    for id in [rock, tree, npc.id(), bush, flower] {
        println!(
            "{id}: {:?} color = {:?}",
            world.get::<Name>(id).map(|n| n.0.as_str()),
            world.get::<Color>(id)
        );
    }

    citation_graph();
    two_kinds_of_node();
}

/// The same idea with nodes in several archetypes: some have a position, some do not.
///
/// A `u32` would no longer say which node an edge means, as the first node of each archetype is
/// number 0, so edges are `AppendId`s, 8 bytes each. For arrays indexed by node, a dense
/// numbering puts the archetypes one after the other, and holds the world borrowed so that
/// inserting cannot shift it.
fn two_kinds_of_node() {
    use id::AppendId;

    let mut world = AppendWorld::default();
    world.store_csr::<AppendId>();

    let mut nodes: Vec<AppendId> = Vec::new();
    for i in 0..1000usize {
        // Each node points at a few earlier ones, whichever kind they are.
        let edges: Vec<AppendId> = [1, 3, 7]
            .into_iter()
            .filter(|back| *back <= i)
            .map(|back| nodes[i - back])
            .collect();
        nodes.push(if i % 3 == 0 {
            world.insert((
                edges,
                Pos {
                    x: i as f32,
                    y: 0.0,
                },
            ))
        } else {
            world.insert((edges,))
        });
    }

    let dense = world.dense_index();
    let mut cited = vec![0u32; dense.len()];
    let mut edge_count = 0;
    for archetype in 0..world.archetype_count() {
        let graph = world
            .csr::<AppendId>(legion::internals::storage::archetype::ArchetypeIndex(
                archetype as u32,
            ))
            .expect("every archetype has the component");
        edge_count += graph.values().len();
        for edge in graph.values() {
            cited[dense.number(*edge).expect("edges name existing nodes")] += 1;
        }
    }
    let most = (0..cited.len())
        .max_by_key(|n| cited[*n])
        .expect("there are nodes");
    println!(
        "\ntwo kinds of node: {} nodes in {} archetypes, {edge_count} edges",
        dense.len(),
        world.archetype_count(),
    );
    println!(
        "most cited: node {} ({}), {} times",
        most,
        dense.id(most).expect("it exists"),
        cited[most]
    );
}

/// Lists of variable length, one per entity, stored as a CSR graph.
///
/// Paper `i` cites a few older papers, so the graph has no cycle. The world never removes
/// anything, which is what lets the lists be `n + 1` offsets and one flat array of citations,
/// with no heap block per paper. Algorithms can then read them as the plain slices they are.
///
/// Nothing here is looked up by anything but its position, so there is no key, no index and no
/// map: the ID of a paper *is* its number, and a citation is that number.
fn citation_graph() {
    let mut world = AppendWorld::default();
    world.store_csr::<u32>();

    const PAPERS: u32 = 10_000;
    for i in 0..PAPERS {
        // Cites the papers at square distances: 1, 4, 9, ... back, while there are some.
        let cites: Vec<u32> = (1..)
            .map(|k| k * k)
            .take_while(|back| *back <= i % 40)
            .map(|back| i - back)
            .collect();
        let id = world.insert((cites,));
        assert_eq!(id.index(), i as usize, "the ID is the paper's number");
    }

    let graph = world
        .csr::<u32>(legion::internals::storage::archetype::ArchetypeIndex(0))
        .expect("the archetype exists");
    let (offsets, citations) = (graph.offsets(), graph.values());
    println!(
        "\ncitation graph: {} papers, {} citations",
        graph.len(),
        citations.len()
    );
    println!(
        "CSR: {} bytes of offsets + {} bytes of citations; {} Vec<u32>s would take {} bytes \
         of headers alone, plus a heap block each",
        std::mem::size_of_val(offsets),
        std::mem::size_of_val(citations),
        graph.len(),
        graph.len() * std::mem::size_of::<Vec<u32>>(),
    );

    // How often is each paper cited? One pass over the flat array.
    let mut cited = vec![0u32; graph.len()];
    for &paper in citations {
        cited[paper as usize] += 1;
    }
    let (most, times) = cited
        .iter()
        .enumerate()
        .max_by_key(|(_, times)| **times)
        .expect("there are papers");
    println!("most cited: paper {most}, {times} times");
    println!(
        "paper 39 cites {:?}",
        world.get_csr::<u32>(world.entities().nth(39).unwrap())
    );
}

// Sample components used by the demo and the tests.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pos {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vel {
    pub dx: f32,
    pub dy: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Name(pub String);

/// An identifier assigned from outside the world (a network ID, a save-file ID, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExternalId(pub u64);

/// A component added to the whole world after the fact, with a default value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color(pub [u8; 3]);
