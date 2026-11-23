use criterion::*;
use itertools::*;
use legion::*;

#[derive(Copy, Clone, Debug, PartialEq)]
struct A(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct B(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct C(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct D(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct E(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct F(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct Position(f32);

#[derive(Copy, Clone, Debug, PartialEq)]
struct Rotation(f32);

fn create_entities(
    world: &mut World,
    variants: &mut [Box<dyn FnMut(Entity, &mut World)>],
    num_components: usize,
    count: usize,
) {
    let len_variants = variants.len();
    let components = (0..)
        .flat_map(|step| (0..len_variants).map(move |i| (i + i * step) % len_variants))
        .chunks(num_components);

    for initializers in (&components).into_iter().take(count) {
        let entity = world.push((A(0.0),));
        for i in initializers {
            let init = variants.get_mut(i).unwrap();
            init(entity, world);
        }
    }
}

fn add_background_entities(world: &mut World, count: usize) {
    create_entities(
        world,
        &mut [
            Box::new(|e, w| w.entry(e).unwrap().add_component(B(0.0))),
            Box::new(|e, w| w.entry(e).unwrap().add_component(A(0.0))),
            Box::new(|e, w| w.entry(e).unwrap().add_component(C(0.0))),
            Box::new(|e, w| w.entry(e).unwrap().add_component(D(0.0))),
            Box::new(|e, w| w.entry(e).unwrap().add_component(E(0.0))),
            Box::new(|e, w| w.entry(e).unwrap().add_component(F(0.0))),
        ],
        5,
        count,
    );
}

fn setup(n: usize) -> World {
    let mut world = World::default();

    world.extend((0..n).map(|_| (Position(0.), Rotation(0.))));

    world
}

fn bench_create_delete(c: &mut Criterion) {
    let mut g = c.benchmark_group("create-delete");
    for i in 0..10 {
        g.bench_with_input(
            BenchmarkId::from_parameter(i * 100),
            &(i * 100),
            |b, count| {
                let mut world = setup(0);
                b.iter(|| {
                    let entities = world.extend((0..*count).map(|_| (Position(0.),))).to_vec();

                    for e in entities {
                        world.remove(e);
                    }
                })
            },
        );
    }
}

fn bench_iter_simple(c: &mut Criterion) {
    c.bench_function("iter-simple", |b| {
        let mut world = setup(2000);
        add_background_entities(&mut world, 10000);

        let mut query = <(Read<Position>, Write<Rotation>)>::query();

        b.iter(|| {
            for (pos, rot) in query.iter_mut(&mut world) {
                rot.0 = pos.0;
            }
        });
    });
}

fn bench_iter_complex(c: &mut Criterion) {
    c.bench_function("iter-complex", |b| {
        let mut world = setup(0);
        add_background_entities(&mut world, 10000);

        for _ in 0..200 {
            world.extend((0..2000).map(|_| (Position(0.), Rotation(0.))));
        }

        let mut query = <(Read<Position>, Write<Rotation>)>::query().filter(!component::<A>());

        b.iter(|| {
            for (pos, rot) in query.iter_mut(&mut world) {
                rot.0 = pos.0;
            }
        });
    });
}

// The `for-each-*` benchmarks do the same work as `iter-simple` and `iter-complex`, but through
// `for_each_mut`. Compare them when judging the `strided` feature: the stride arithmetic is only
// removed when the compiler can prove the components are contiguous, which depends on what it
// inlines into the loop. That varies between the two loop shapes, and even between builds with
// different sets of benchmarks. Always compare runs of the same benchmark binary.
fn bench_for_each_simple(c: &mut Criterion) {
    c.bench_function("for-each-simple", |b| {
        let mut world = setup(2000);
        add_background_entities(&mut world, 10000);

        let mut query = <(Read<Position>, Write<Rotation>)>::query();

        b.iter(|| {
            query.for_each_mut(&mut world, |(pos, rot)| {
                rot.0 = pos.0;
            });
        });
    });
}

fn bench_for_each_complex(c: &mut Criterion) {
    c.bench_function("for-each-complex", |b| {
        let mut world = setup(0);
        add_background_entities(&mut world, 10000);

        for _ in 0..200 {
            world.extend((0..2000).map(|_| (Position(0.), Rotation(0.))));
        }

        let mut query = <(Read<Position>, Write<Rotation>)>::query().filter(!component::<A>());

        b.iter(|| {
            query.for_each_mut(&mut world, |(pos, rot)| {
                rot.0 = pos.0;
            });
        });
    });
}

fn bench_iter_chunks_simple(c: &mut Criterion) {
    c.bench_function("iter-chunks-simple", |b| {
        let mut world = setup(10000);
        add_background_entities(&mut world, 10000);

        let mut query = <(Write<Position>, Read<Rotation>)>::query();

        b.iter(|| {
            for mut c in query.iter_chunks_mut(&mut world) {
                unsafe {
                    c.component_slice_mut::<Position>()
                        .unwrap()
                        .get_unchecked_mut(0)
                        .0 = 0.0
                };
            }
        });
    });
}

fn bench_iter_chunks_complex(c: &mut Criterion) {
    c.bench_function("iter-chunks-complex", |b| {
        let mut world = setup(0);
        add_background_entities(&mut world, 10000);

        for _ in 0..200 {
            world.extend((0..10000).map(|_| (Position(0.), Rotation(0.))));
        }

        let mut query = <(Write<Position>, Read<Rotation>)>::query().filter(!component::<A>());

        b.iter(|| {
            for mut c in query.iter_chunks_mut(&mut world) {
                unsafe {
                    c.component_slice_mut::<Position>()
                        .unwrap()
                        .get_unchecked_mut(0)
                        .0 = 0.0
                };
            }
        });
    });
}

criterion_group!(
    basic,
    bench_create_delete,
    bench_iter_simple,
    bench_iter_complex,
    bench_for_each_simple,
    bench_for_each_complex,
    bench_iter_chunks_simple,
    bench_iter_chunks_complex
);
criterion_main!(basic);
