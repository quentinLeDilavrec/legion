//! A component storage for enums, which stores the variants of a stable archetype separately.
//!
//! A plain enum component is stored as `[E]`, and every element is as big as the *biggest*
//! variant (plus the tag and padding), whatever it holds:
//!
//! ```text
//! flat     [ Dot ........ | Circle(f64) ... | Poly([f64; 16]) .............. | Dot ........ ]
//!             136 bytes       136 bytes          136 bytes                      136 bytes
//! ```
//!
//! When most elements are small variants, most of those bytes are wasted, and an iteration which
//! only looks at the variant still drags them through the cache. Once an archetype has not been
//! written for a while, and the estimate says splitting saves memory, it is *split*: every
//! variant gets a dense column of its own payloads, and every element keeps only a tag and a slot:
//!
//! ```text
//! split    tags   [0 ][1 ][2 ][0 ]         1 byte per element
//!          slots  [0 ][0 ][0 ][1 ]         4 bytes per element: the index in its variant's column
//!          Dot    [ () () ]                0 bytes per element
//!          Circle [ f64 ]                  8 bytes per element
//!          Poly   [ [f64; 16] ]            128 bytes per element
//! ```
//!
//! It is the same idea as [`PackedStorage`](super::component_packed::PackedStorage) moving
//! archetypes into a shared allocation, with the same policy: [`EnumBuffer`] implements
//! [`ElementLayout`], so [`Components::pack`](super::Components::pack) decides when, with the
//! epochs and thresholds of [`PackOptions`](super::PackOptions). The estimate is the number of
//! cache lines of memory the split would save per entity.
//!
//! # Using it
//!
//! Rust cannot take an enum apart on its own, so the enum implements [`SplitEnum`]: it names
//! its variants and says how to move a value into, and out of, one column per variant.
//! The [`split_enum!`](crate::split_enum) macro defines an enum and writes that implementation.
//! [`EnumStorage`] then keeps an [`EnumBuffer`] per archetype, and a reader sees an archetype as
//! an [`EnumSlice`], whose elements are `E::Ref<'_>`, a view enum of references with the same
//! variants as `E`, whichever way the archetype is stored.
//!
//! # Limitations
//!
//! - Queries cannot read it yet. `Component::Storage` is [`PackedStorage`] for every type, and a
//!   query needs a `&[T]` per archetype, which a split archetype does not have. Like
//!   [`InterleavedStorage`](super::interleaved), it can be used through
//!   [`Components`](super::Components) and the storage traits.
//! - [`get_raw`](UnknownComponentStorage::get_raw) and
//!   [`get_mut_raw`](UnknownComponentStorage::get_mut_raw) return `None` for a split archetype.
//!   Serialization reads through `get_raw`, and cannot see it.
//! - A split archetype stays split: it keeps taking new elements, but is never turned back into
//!   a flat one. The elements are meant to be written once and read many times.
//! - Splitting costs bytes per element for the tag, the slot, and the slot's owner (9 in all),
//!   so it only pays when the variants are smaller than the enum by more than that.
//!   Reading one element touches three places instead of one, which a scan hides but a random
//!   access does not.
//!
//! [`PackedStorage`]: super::component_packed::PackedStorage

use std::{
    cell::UnsafeCell,
    mem::{size_of, ManuallyDrop},
};

use super::{
    archetype::ArchetypeIndex,
    next_component_version,
    packed::{ElementLayout, Loose},
    ComponentIndex, ComponentMeta, Epoch, PackableStorage, UnknownComponentStorage,
};

/// An enum whose variants can be stored in columns of their own, see the [module](self) docs.
///
/// Variants are numbered `0..PAYLOAD.len()`, in any order, and the numbering must not change.
pub trait SplitEnum: Sized + Send + Sync + 'static {
    /// One column for each variant, holding the payloads of the elements of that variant.
    type Columns: Default + Send + Sync + 'static;

    /// A view of one element: an enum of references with the same variants as `Self`.
    type Ref<'a>: Copy
    where
        Self: 'a;

    /// The size in bytes of what each variant holds, once the tag is left out. A column's
    /// elements may be bigger than that (alignment), which only makes the estimate optimistic.
    const PAYLOAD: &'static [usize];

    /// The number of the value's variant, which is less than `PAYLOAD.len()`.
    fn variant(&self) -> usize;

    /// Appends the value's payload to its variant's column, and returns its slot in it.
    fn push(self, columns: &mut Self::Columns) -> usize;

    /// Removes the payload at `slot` of the column of `variant`, and returns the value it was
    /// part of. The last payload of the column takes its place, as in [`Vec::swap_remove`].
    fn swap_remove(columns: &mut Self::Columns, variant: usize, slot: usize) -> Self;

    /// The number of payloads in the column of `variant`.
    fn column_len(columns: &Self::Columns, variant: usize) -> usize;

    /// A view of the payload at `slot` of the column of `variant`.
    fn get(columns: &Self::Columns, variant: usize, slot: usize) -> Self::Ref<'_>;

    /// A view of the value itself.
    fn view(&self) -> Self::Ref<'_>;
}

/// Defines an enum, and implements [`SplitEnum`] for it.
///
/// ```ignore
/// legion::split_enum! {
///     #[derive(Clone, Debug, PartialEq)]
///     pub enum Shape {
///         Dot,
///         Circle(f64),
///         Rect { w: f32, h: f32 },
///         /// Variants can be documented.
///         Poly([f64; 16]),
///     }
/// }
/// ```
///
/// This defines `Shape` as written, with its attributes and visibility, and:
///
/// - `ShapeRef<'a>`, a `Copy` enum with the same variants as `Shape` holding references:
///   `ShapeRef::Circle(&f64)`, `ShapeRef::Rect { w: &f32, h: &f32 }`. It is what a reader sees,
///   and what [`SplitEnum::Ref`] is.
/// - `ShapeColumns`, a struct with a `Vec` of payloads for each variant. It is what
///   [`SplitEnum::Columns`] is, and there is no reason to use it directly.
/// - the `SplitEnum` implementation, which is what [`EnumStorage`] needs.
///
/// A variant is a unit, has one unnamed field, or has named fields. A variant with several unnamed
/// fields is not accepted: give it named fields, or one field which is a tuple.
///
/// The enum may have type parameters, written without bounds: `enum Slot<T, U> { .. }`, giving
/// `SlotRef<'a, T, U>` and `SlotColumns<T, U>`. The generated implementation requires them to be
/// `Send + Sync + 'static`, which [`SplitEnum`] needs, and nothing more. Lifetime and const
/// parameters, `where` clauses and explicit discriminants are not supported. At least one variant
/// must have a field, or `ShapeRef<'a>` would not use its lifetime.
///
/// The macro is exported from the crate root, and needs the `internals` feature to be usable from
/// another crate. It must be given the enum itself, as above: that is how it knows the variants.
#[macro_export]
macro_rules! split_enum {
    (
        $(#[$attr:meta])*
        $vis:vis enum $name:ident $( < $( $g:ident ),* $(,)? > )? {
            $(
                $(#[$vattr:meta])*
                $v:ident
                $( ( $t:ty $(,)? ) )?
                $( { $( $f:ident : $ft:ty ),* $(,)? } )?
            ),* $(,)?
        }
    ) => {
        $crate::__paste::paste! {
            $(#[$attr])*
            $vis enum $name $( < $( $g ),* > )? {
                $(
                    $(#[$vattr])*
                    $v $( ( $t ) )? $( { $( $f : $ft ),* } )?
                ),*
            }

            #[doc = concat!("A view of a [`", stringify!($name), "`]: references to its fields.")]
            #[allow(dead_code)]
            $vis enum [<$name Ref>]<'a $( , $( $g ),* )?> {
                $( $v $( ( &'a $t ) )? $( { $( $f : &'a $ft ),* } )? ),*
            }

            // Not derived: a derive would require `Clone` and `Copy` of the type parameters, which
            // a view, being only references, does not need.
            impl<'a $( , $( $g ),* )?> ::std::clone::Clone for [<$name Ref>]<'a $( , $( $g ),* )?> {
                fn clone(&self) -> Self {
                    *self
                }
            }

            impl<'a $( , $( $g ),* )?> ::std::marker::Copy for [<$name Ref>]<'a $( , $( $g ),* )?> {}

            #[doc = concat!("The payloads of the variants of a [`", stringify!($name), "`].")]
            #[allow(non_snake_case, dead_code)]
            $vis struct [<$name Columns>] $( < $( $g ),* > )? {
                $(
                    $vis $v: ::std::vec::Vec<
                        $crate::__split_enum_payload!( ; $( ( $t ) )? $( { $( $f : $ft ),* } )? )
                    >,
                )*
            }

            // Not derived, for the same reason: `Vec` is `Default` whatever it holds.
            impl $( < $( $g ),* > )? ::std::default::Default
                for [<$name Columns>] $( < $( $g ),* > )?
            {
                fn default() -> Self {
                    Self { $( $v: ::std::vec::Vec::new() ),* }
                }
            }

            const _: () = {
                // Numbers the variants, which Rust cannot do for an enum with fields.
                #[allow(dead_code)]
                enum __Variant { $( $v ),* }

                impl $( < $( $g: ::std::marker::Send + ::std::marker::Sync + 'static ),* > )?
                    $crate::internals::storage::split_enum::SplitEnum for $name $( < $( $g ),* > )?
                {
                    type Columns = [<$name Columns>] $( < $( $g ),* > )?;
                    type Ref<'a> = [<$name Ref>]<'a $( , $( $g ),* )?>;

                    const PAYLOAD: &'static [usize] = &[
                        $(
                            ::std::mem::size_of::<
                                $crate::__split_enum_payload!(
                                    ; $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                )
                            >()
                        ),*
                    ];

                    fn variant(&self) -> usize {
                        match self {
                            $(
                                $crate::__split_enum_pat_any!(
                                    $name $v ; $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                ) => __Variant::$v as usize
                            ),*
                        }
                    }

                    fn push(self, columns: &mut Self::Columns) -> usize {
                        match self {
                            $(
                                $crate::__split_enum_pat!(
                                    $name $v __x ; $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                ) => {
                                    columns.$v.push($crate::__split_enum_tuple!(
                                        __x ; $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                    ));
                                    columns.$v.len() - 1
                                }
                            ),*
                        }
                    }

                    fn swap_remove(
                        columns: &mut Self::Columns,
                        variant: usize,
                        slot: usize,
                    ) -> Self {
                        $(
                            if variant == __Variant::$v as usize {
                                return $crate::__split_enum_rebuild!(
                                    $name $v ; columns.$v.swap_remove(slot) ;
                                    $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                );
                            }
                        )*
                        unreachable!("variant {variant} is out of range")
                    }

                    fn column_len(columns: &Self::Columns, variant: usize) -> usize {
                        $(
                            if variant == __Variant::$v as usize {
                                return columns.$v.len();
                            }
                        )*
                        unreachable!("variant {variant} is out of range")
                    }

                    fn get(
                        columns: &Self::Columns,
                        variant: usize,
                        slot: usize,
                    ) -> Self::Ref<'_> {
                        $(
                            if variant == __Variant::$v as usize {
                                return $crate::__split_enum_ref!(
                                    [<$name Ref>] $v ; &columns.$v[slot] ;
                                    $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                );
                            }
                        )*
                        unreachable!("variant {variant} is out of range")
                    }

                    fn view(&self) -> Self::Ref<'_> {
                        match self {
                            $(
                                $crate::__split_enum_pat!(
                                    $name $v __x ; $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                ) => $crate::__split_enum_view!(
                                    [<$name Ref>] $v __x ;
                                    $( ( $t ) )? $( { $( $f : $ft ),* } )?
                                )
                            ),*
                        }
                    }
                }
            };
        }
    };
}

// The helpers of `split_enum!`. A variant is passed to them as its fields, which are one of
// nothing (a unit variant), `(Type)`, or `{ name: Type, .. }`: a macro cannot invent a name for
// an unnamed field, but it can look at what follows a `;` to treat each shape of variant.

/// The type of what a variant stores: the tuple of its fields.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_payload {
    ( ; ) => { () };
    ( ; ( $t:ty ) ) => { ($t,) };
    ( ; { $( $f:ident : $ft:ty ),* } ) => { ( $( $ft, )* ) };
}

/// A pattern matching any value of the variant.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_pat_any {
    ( $n:ident $v:ident ; ) => {
        $n::$v
    };
    ( $n:ident $v:ident ; ( $t:ty ) ) => {
        $n::$v(..)
    };
    ( $n:ident $v:ident ; { $( $f:ident : $ft:ty ),* } ) => {
        $n::$v { .. }
    };
}

/// A pattern binding the fields of the variant: the field of a one-field variant to `$x`, and the
/// named fields to their names.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_pat {
    ( $n:ident $v:ident $x:ident ; ) => { $n::$v };
    ( $n:ident $v:ident $x:ident ; ( $t:ty ) ) => { $n::$v($x) };
    ( $n:ident $v:ident $x:ident ; { $( $f:ident : $ft:ty ),* } ) => { $n::$v { $( $f ),* } };
}

/// The tuple of the fields bound by `__split_enum_pat`.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_tuple {
    ( $x:ident ; ) => { () };
    ( $x:ident ; ( $t:ty ) ) => { ($x,) };
    ( $x:ident ; { $( $f:ident : $ft:ty ),* } ) => { ( $( $f, )* ) };
}

/// The value of the variant, from the tuple of its fields.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_rebuild {
    ( $n:ident $v:ident ; $e:expr ; ) => {{
        let () = $e;
        $n::$v
    }};
    ( $n:ident $v:ident ; $e:expr ; ( $t:ty ) ) => {{
        let (__field,) = $e;
        $n::$v(__field)
    }};
    ( $n:ident $v:ident ; $e:expr ; { $( $f:ident : $ft:ty ),* } ) => {{
        let ( $( $f, )* ) = $e;
        $n::$v { $( $f ),* }
    }};
}

/// The view of the variant, from a reference to the tuple of its fields.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_ref {
    ( $r:ident $v:ident ; $e:expr ; ) => { $r::$v };
    ( $r:ident $v:ident ; $e:expr ; ( $t:ty ) ) => {{
        let (__field,) = $e;
        $r::$v(__field)
    }};
    ( $r:ident $v:ident ; $e:expr ; { $( $f:ident : $ft:ty ),* } ) => {{
        let ( $( $f, )* ) = $e;
        $r::$v { $( $f ),* }
    }};
}

/// The view of the variant, from the fields bound by `__split_enum_pat` on a reference.
#[doc(hidden)]
#[macro_export]
macro_rules! __split_enum_view {
    ( $r:ident $v:ident $x:ident ; ) => { $r::$v };
    ( $r:ident $v:ident $x:ident ; ( $t:ty ) ) => { $r::$v($x) };
    ( $r:ident $v:ident $x:ident ; { $( $f:ident : $ft:ty ),* } ) => { $r::$v { $( $f ),* } };
}

/// The bytes a split archetype spends on each element besides its payload: the variant (a `u8`),
/// the slot (a `u32`), and the entity that owns the slot (a `u32`), which keeps removals cheap.
pub const SPLIT_OVERHEAD: usize = size_of::<u8>() + 2 * size_of::<u32>();

/// The number of bytes in a cache line, the unit of the fragmentation estimate.
const CACHE_LINE: f32 = 64.0;

/// The elements of an archetype, stored by variant.
pub struct Split<E: SplitEnum> {
    /// The variant of each element.
    tags: Vec<u8>,
    /// The index of each element in the column of its variant.
    slots: Vec<u32>,
    /// For each variant, the index of the element which owns each slot of its column.
    owners: Vec<Vec<u32>>,
    columns: E::Columns,
}

impl<E: SplitEnum> Split<E> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            tags: Vec::with_capacity(capacity),
            slots: Vec::with_capacity(capacity),
            owners: (0..E::PAYLOAD.len()).map(|_| Vec::new()).collect(),
            columns: E::Columns::default(),
        }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// Returns `true` if there is no element.
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    /// A view of the element at `index`.
    pub fn get(&self, index: usize) -> Option<E::Ref<'_>> {
        let variant = usize::from(*self.tags.get(index)?);
        Some(E::get(&self.columns, variant, self.slots[index] as usize))
    }

    fn push(&mut self, element: E) {
        let index = u32::try_from(self.tags.len()).expect("too many elements in one archetype");
        let variant = element.variant();
        let tag = u8::try_from(variant).expect("an enum may have at most 256 variants");
        let slot = E::push(element, &mut self.columns);
        debug_assert_eq!(slot, self.owners[variant].len());
        self.owners[variant].push(index);
        self.tags.push(tag);
        self.slots
            .push(u32::try_from(slot).expect("too many elements in one archetype"));
    }

    /// Removes the element at `index` and returns it, moving the last element into its place.
    fn swap_remove(&mut self, index: usize) -> E {
        let variant = usize::from(self.tags[index]);
        let slot = self.slots[index] as usize;

        // Take the payload out. The last payload of its column moves into `slot`, so the element
        // which owned that one must now point at `slot`.
        let element = E::swap_remove(&mut self.columns, variant, slot);
        self.owners[variant].swap_remove(slot);
        if let Some(&moved) = self.owners[variant].get(slot) {
            self.slots[moved as usize] = u32::try_from(slot).expect("slots fit in a u32");
        }

        // Then the element itself: the last element moves into `index`, and its slot is now owned
        // by `index`. This reads the slot after the fix above, which may have been its own.
        let last = self.tags.len() - 1;
        if index != last {
            let last_variant = usize::from(self.tags[last]);
            let last_slot = self.slots[last] as usize;
            self.owners[last_variant][last_slot] =
                u32::try_from(index).expect("indices fit in a u32");
        }
        self.tags.swap_remove(index);
        self.slots.swap_remove(index);
        element
    }

    /// Takes every element out, in order.
    fn into_elements(mut self) -> Vec<E> {
        let mut elements: Vec<Option<E>> = (0..self.len()).map(|_| None).collect();
        for variant in 0..E::PAYLOAD.len() {
            // From the end, so that the payloads which have not been taken yet do not move.
            while let Some(slot) = E::column_len(&self.columns, variant).checked_sub(1) {
                let element = E::swap_remove(&mut self.columns, variant, slot);
                elements[self.owners[variant][slot] as usize] = Some(element);
            }
        }
        elements
            .into_iter()
            .map(|element| element.expect("every element owns a slot"))
            .collect()
    }
}

/// The elements of one archetype: flat, as an array of `E`, or [split](self) by variant.
pub enum EnumBuffer<E: SplitEnum> {
    /// One array of `E`, which any storage can read.
    Flat {
        array: Loose<E>,
        /// The number of elements of each variant, to estimate what splitting would save.
        counts: Vec<usize>,
        last_written: Epoch,
    },
    /// One column per variant.
    Split(Split<E>),
}

impl<E: SplitEnum> EnumBuffer<E> {
    fn new() -> Self {
        Self::Flat {
            array: Loose::new(),
            counts: vec![0; E::PAYLOAD.len()],
            last_written: 0,
        }
    }

    /// The bytes that splitting a flat archetype would save, or 0 if it is split or would grow.
    fn saving(&self) -> usize {
        match self {
            Self::Flat { array, counts, .. } => {
                let flat = array.len() * size_of::<E>();
                let split: usize = counts
                    .iter()
                    .zip(E::PAYLOAD)
                    .map(|(count, payload)| count * (payload + SPLIT_OVERHEAD))
                    .sum();
                flat.saturating_sub(split)
            }
            Self::Split(_) => 0,
        }
    }

    /// Whether the archetype is flat, was not written since `epoch_threshold`, and would shrink.
    fn should_split(&self, epoch_threshold: Epoch) -> bool {
        match self {
            Self::Flat { last_written, .. } => {
                *last_written <= epoch_threshold && self.saving() > 0
            }
            Self::Split(_) => false,
        }
    }

    /// Returns `true` if the archetype is split.
    pub fn is_split(&self) -> bool {
        matches!(self, Self::Split(_))
    }

    /// Appends an element. The caller makes room with `ensure_capacity` if it knows how many.
    fn push(&mut self, epoch: Epoch, element: E) {
        match self {
            Self::Flat {
                array,
                counts,
                last_written,
            } => {
                counts[element.variant()] += 1;
                let element = ManuallyDrop::new(element);
                // Safety: `element` is a valid `E` which is never used or dropped again.
                unsafe { array.extend_memcopy(std::ptr::from_ref::<E>(&element), 1) };
                *last_written = epoch;
            }
            Self::Split(split) => split.push(element),
        }
    }

    /// Takes every element out, in order, leaving the buffer empty and flat.
    fn drain(&mut self) -> Vec<E> {
        match std::mem::replace(self, Self::new()) {
            Self::Flat { mut array, .. } => {
                let (ptr, len) = array.as_raw_slice();
                let mut elements = Vec::with_capacity(len);
                // Safety: the first `len` elements of `array` are initialised. They are moved into
                // `elements`, and `array` forgets them, so they are dropped once.
                unsafe {
                    std::ptr::copy_nonoverlapping(ptr.as_ptr(), elements.as_mut_ptr(), len);
                    elements.set_len(len);
                    array.set_len(0);
                }
                elements
            }
            Self::Split(split) => split.into_elements(),
        }
    }

    /// Turns a flat archetype into a split one. Does nothing if it is already split.
    fn split(&mut self) {
        let Self::Flat { array, .. } = self else {
            return;
        };
        let (ptr, len) = array.as_raw_slice();
        let mut split = Split::with_capacity(len);
        for i in 0..len {
            // Safety: the first `len` elements of `array` are initialised, and each is read once.
            split.push(unsafe { ptr.as_ptr().add(i).read() });
        }
        // Safety: the elements were moved into `split`.
        unsafe { array.set_len(0) };
        *self = Self::Split(split);
    }
}

// Safety: the elements are in the flat array, which owns them, or in the columns of a split, which
// own the payloads of exactly the elements it holds, and are dropped with it. Elements are moved
// from one to the other (`split`, `drain`) with the old owner forgetting them first, so they are
// owned, and dropped, once. No state is shared between archetypes.
unsafe impl<E: SplitEnum> ElementLayout for EnumBuffer<E> {
    type Item = E;

    fn empty() -> Self {
        Self::new()
    }

    fn len(&self) -> usize {
        match self {
            Self::Flat { array, .. } => array.len(),
            Self::Split(split) => split.len(),
        }
    }

    fn ensure_capacity(&mut self, epoch: Epoch, space: usize) {
        match self {
            Self::Flat {
                array,
                last_written,
                ..
            } => {
                if array.ensure_capacity(space) {
                    *last_written = epoch;
                }
            }
            Self::Split(split) => {
                split.tags.reserve(space);
                split.slots.reserve(space);
            }
        }
    }

    fn swap_remove(&mut self, epoch: Epoch, index: usize) -> E {
        match self {
            Self::Flat {
                array,
                counts,
                last_written,
            } => {
                let element = array.swap_remove(index);
                counts[element.variant()] -= 1;
                *last_written = epoch;
                element
            }
            Self::Split(split) => split.swap_remove(index),
        }
    }

    unsafe fn reset_after_move_out(&mut self) {
        // Whichever way the elements were moved out, they are the caller's now: take them
        // out one more time, and forget them.
        let mut elements = self.drain();
        // Safety: the caller moved the elements out, so this vec must not drop them.
        unsafe { elements.set_len(0) };
    }

    fn fragmentation(layouts: &[Self], entity_len: usize) -> f32 {
        if entity_len == 0 {
            return 0.0;
        }
        layouts
            .iter()
            .map(|layout| layout.saving() as f32 / CACHE_LINE)
            .sum::<f32>()
            / entity_len as f32
    }

    fn pack(layouts: &mut [Self], epoch_threshold: Epoch) -> usize {
        let mut moved = 0;
        for layout in layouts {
            if layout.should_split(epoch_threshold) {
                moved += layout.len();
                layout.split();
            }
        }
        moved
    }
}

/// The elements of one archetype, as a reader sees them.
pub enum EnumSlice<'a, E: SplitEnum> {
    /// The archetype is flat.
    Flat(&'a [E]),
    /// The archetype is split.
    Split(&'a Split<E>),
}

impl<E: SplitEnum> Clone for EnumSlice<'_, E> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<E: SplitEnum> Copy for EnumSlice<'_, E> {}

impl<'a, E: SplitEnum> EnumSlice<'a, E> {
    /// The number of elements.
    pub fn len(&self) -> usize {
        match self {
            Self::Flat(slice) => slice.len(),
            Self::Split(split) => split.len(),
        }
    }

    /// Returns `true` if there is no element.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A view of the element at `index`.
    pub fn get(&self, index: usize) -> Option<E::Ref<'a>> {
        match *self {
            Self::Flat(slice) => slice.get(index).map(E::view),
            Self::Split(split) => split.get(index),
        }
    }

    /// Iterates over views of the elements, in order.
    pub fn iter(&self) -> impl Iterator<Item = E::Ref<'a>> + '_ {
        let this = *self;
        (0..this.len()).map(move |i| this.get(i).expect("index is in bounds"))
    }

    /// Returns `true` if the archetype is stored split.
    pub fn is_split(&self) -> bool {
        matches!(self, Self::Split(_))
    }
}

/// Stores the enums of each archetype, flat or split by variant. See the [module](self) docs.
pub struct EnumStorage<E: SplitEnum> {
    // Sparse indirection table
    index: Vec<usize>,
    // The total number of components stored
    entity_len: usize,
    // The current epoch
    epoch: Epoch,
    // Ordered archetype versions
    versions: Vec<UnsafeCell<u64>>,
    // Ordered archetype buffers
    layouts: Vec<EnumBuffer<E>>,
}

// these are needed because of the UnsafeCell in versions
// but we write protect that ourselves
unsafe impl<E: SplitEnum> Send for EnumStorage<E> {}
unsafe impl<E: SplitEnum> Sync for EnumStorage<E> {}

impl<E: SplitEnum> Default for EnumStorage<E> {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            entity_len: 0,
            epoch: 0,
            versions: Vec::new(),
            layouts: Vec::new(),
        }
    }
}

impl<E: SplitEnum> EnumStorage<E> {
    /// The elements of an archetype, or `None` if the storage does not have the archetype.
    pub fn get(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<EnumSlice<'_, E>> {
        let slice_index = *self.index.get(archetype as usize)?;
        Some(match self.layouts.get(slice_index)? {
            EnumBuffer::Flat { array, .. } => {
                let (ptr, len) = array.as_raw_slice();
                // Safety: the first `len` elements of the array are initialised, and nothing can
                // change them while `self` is borrowed.
                EnumSlice::Flat(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) })
            }
            EnumBuffer::Split(split) => EnumSlice::Split(split),
        })
    }

    /// The version of an archetype's elements: it changes whenever they may have.
    pub fn version(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<u64> {
        let slice_index = *self.index.get(archetype as usize)?;
        // Safety: versions are only written through `&mut self` or `get_mut_raw`, whose callers
        // must have exclusive access.
        Some(unsafe { *self.versions.get(slice_index)?.get() })
    }

    /// The buffer of an archetype, to see whether it is split.
    pub fn buffer(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<&EnumBuffer<E>> {
        self.layouts.get(*self.index.get(archetype as usize)?)
    }

    fn index(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> usize {
        self.index[archetype as usize]
    }

    fn bump_version(&self, slice_index: usize) {
        // Safety: callers have exclusive access to the archetype.
        unsafe { *self.versions[slice_index].get() = next_component_version() };
    }

    fn swap_remove_internal(
        &mut self,
        ArchetypeIndex(archetype): ArchetypeIndex,
        ComponentIndex(index): ComponentIndex,
    ) -> E {
        let slice_index = self.index[archetype as usize];
        let element = self.layouts[slice_index].swap_remove(self.epoch, index);
        self.entity_len -= 1;
        element
    }
}

impl<E: SplitEnum> UnknownComponentStorage for EnumStorage<E> {
    fn as_packable(&mut self) -> Option<&mut dyn PackableStorage> {
        Some(self)
    }

    fn insert_archetype(&mut self, archetype: ArchetypeIndex, index: Option<usize>) {
        let index = index.unwrap_or(self.layouts.len());
        let arch_index = archetype.0 as usize;

        self.versions.insert(index, UnsafeCell::new(0));
        self.layouts.insert(index, EnumBuffer::new());

        // update index
        for i in self.index.iter_mut().filter(|i| **i != !0 && **i >= index) {
            *i += 1;
        }
        if arch_index >= self.index.len() {
            self.index.resize(arch_index + 1, !0);
        }
        self.index[arch_index] = index;
    }

    fn transfer_archetype(
        &mut self,
        src_archetype: ArchetypeIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        let dst = dst.downcast_mut::<Self>().unwrap();
        let src_index = self.index(src_archetype);
        let dst_index = dst.index(dst_archetype);

        let count = self.layouts[src_index].len();
        self.entity_len -= count;
        dst.entity_len += count;

        if dst.layouts[dst_index].is_empty() {
            // fast path: swap the buffers, which keeps a split archetype split
            std::mem::swap(&mut self.layouts[src_index], &mut dst.layouts[dst_index]);
        } else {
            let elements = self.layouts[src_index].drain();
            let epoch = dst.epoch;
            let layout = &mut dst.layouts[dst_index];
            layout.ensure_capacity(epoch, count);
            for element in elements {
                layout.push(epoch, element);
            }
        }
        dst.bump_version(dst_index);
    }

    fn transfer_component(
        &mut self,
        src_archetype: ArchetypeIndex,
        src_component: ComponentIndex,
        dst_archetype: ArchetypeIndex,
        dst: &mut dyn UnknownComponentStorage,
    ) {
        let component = ManuallyDrop::new(self.swap_remove_internal(src_archetype, src_component));
        // Safety: `component` is a valid `E`, which is moved into `dst` and never dropped here.
        unsafe {
            dst.extend_memcopy_raw(
                dst_archetype,
                std::ptr::from_ref::<E>(&component).cast::<u8>(),
                1,
            )
        };
    }

    fn move_component(
        &mut self,
        source: ArchetypeIndex,
        index: ComponentIndex,
        dst: ArchetypeIndex,
    ) {
        let src_slice_index = self.index(source);
        let dst_slice_index = self.index(dst);

        let element = self.layouts[src_slice_index].swap_remove(self.epoch, index.0);
        self.layouts[dst_slice_index].push(self.epoch, element);
        self.bump_version(dst_slice_index);
    }

    fn swap_remove(&mut self, archetype: ArchetypeIndex, index: ComponentIndex) {
        self.swap_remove_internal(archetype, index);
    }

    fn element_vtable(&self) -> ComponentMeta {
        ComponentMeta::of::<E>()
    }

    fn get_raw(&self, ArchetypeIndex(archetype): ArchetypeIndex) -> Option<(*const u8, usize)> {
        let slice_index = *self.index.get(archetype as usize)?;
        match self.layouts.get(slice_index)? {
            EnumBuffer::Flat { array, .. } => {
                let (ptr, len) = array.as_raw_slice();
                Some((ptr.as_ptr().cast_const().cast::<u8>(), len))
            }
            EnumBuffer::Split(_) => None,
        }
    }

    unsafe fn get_mut_raw(
        &self,
        ArchetypeIndex(archetype): ArchetypeIndex,
    ) -> Option<(*mut u8, usize)> {
        let slice_index = *self.index.get(archetype as usize)?;
        match self.layouts.get(slice_index)? {
            EnumBuffer::Flat { array, .. } => {
                let (ptr, len) = array.as_raw_slice();
                self.bump_version(slice_index);
                Some((ptr.as_ptr().cast::<u8>(), len))
            }
            EnumBuffer::Split(_) => None,
        }
    }

    unsafe fn extend_memcopy_raw(
        &mut self,
        ArchetypeIndex(archetype): ArchetypeIndex,
        ptr: *const u8,
        count: usize,
    ) {
        let slice_index = self.index[archetype as usize];
        let epoch = self.epoch;
        let layout = &mut self.layouts[slice_index];
        layout.ensure_capacity(epoch, count);
        let ptr = ptr.cast::<E>();
        for i in 0..count {
            // Safety: the caller guarantees `count` valid elements at `ptr`, which are ours now.
            layout.push(epoch, unsafe { ptr.add(i).read() });
        }
        self.entity_len += count;
        self.bump_version(slice_index);
    }

    fn ensure_capacity(&mut self, ArchetypeIndex(archetype): ArchetypeIndex, space: usize) {
        let slice_index = self.index[archetype as usize];
        self.layouts[slice_index].ensure_capacity(self.epoch, space);
    }
}

impl<E: SplitEnum> PackableStorage for EnumStorage<E> {
    fn increment_epoch(&mut self) {
        self.epoch += 1;
    }

    fn pack(&mut self, age_threshold: Epoch) -> usize {
        let epoch_threshold = self.epoch.saturating_sub(age_threshold);
        let moved = EnumBuffer::pack(&mut self.layouts, epoch_threshold);
        for slice_index in 0..self.layouts.len() {
            if moved > 0 {
                self.bump_version(slice_index);
            }
        }
        moved
    }

    fn fragmentation(&self) -> f32 {
        EnumBuffer::fragmentation(&self.layouts, self.entity_len)
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use super::*;
    use crate::internals::storage::{component::ComponentTypeId, Components, PackOptions};

    crate::split_enum! {
        /// An enum with one big variant and some small ones, the case splitting is made for.
        #[derive(Clone, Debug, PartialEq)]
        enum Shape {
            Dot,
            Circle(f64),
            Poly([f64; 16]),
            /// Holds a shared pointer, so that the tests can see whether it is dropped exactly once.
            Tagged(Arc<()>),
        }
    }

    impl ShapeRef<'_> {
        fn to_owned(self) -> Shape {
            match self {
                ShapeRef::Dot => Shape::Dot,
                ShapeRef::Circle(radius) => Shape::Circle(*radius),
                ShapeRef::Poly(points) => Shape::Poly(*points),
                ShapeRef::Tagged(marker) => Shape::Tagged(Arc::clone(marker)),
            }
        }
    }

    /// `count` shapes, mostly dots: the variant is a function of the index.
    fn shapes(marker: &Arc<()>, count: usize) -> Vec<Shape> {
        (0..count)
            .map(|i| {
                match i % 10 {
                    0..=6 => Shape::Dot,
                    7 => Shape::Circle(i as f64),
                    8 => Shape::Poly([i as f64; 16]),
                    _ => Shape::Tagged(Arc::clone(marker)),
                }
            })
            .collect()
    }

    fn storage(archetypes: u32) -> EnumStorage<Shape> {
        let mut storage = EnumStorage::default();
        for i in 0..archetypes {
            storage.insert_archetype(ArchetypeIndex(i), None);
        }
        storage
    }

    fn push(storage: &mut EnumStorage<Shape>, archetype: u32, mut values: Vec<Shape>) {
        // The storage takes the elements, so the vec only frees its buffer.
        unsafe {
            storage.extend_memcopy_raw(
                ArchetypeIndex(archetype),
                values.as_ptr().cast::<u8>(),
                values.len(),
            );
            values.set_len(0);
        }
    }

    fn read(storage: &EnumStorage<Shape>, archetype: u32) -> Vec<Shape> {
        storage
            .get(ArchetypeIndex(archetype))
            .unwrap()
            .iter()
            .map(ShapeRef::to_owned)
            .collect()
    }

    fn is_split(storage: &EnumStorage<Shape>, archetype: u32) -> bool {
        storage
            .buffer(ArchetypeIndex(archetype))
            .unwrap()
            .is_split()
    }

    /// A small deterministic generator, so that the tests need no dependency.
    fn lcg(state: &mut u64) -> usize {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as usize
    }

    #[test]
    fn a_flat_archetype_reads_back() {
        let marker = Arc::new(());
        let mut storage = storage(1);
        let expected = shapes(&marker, 25);
        push(&mut storage, 0, expected.clone());

        assert!(!is_split(&storage, 0));
        assert_eq!(read(&storage, 0), expected);
        assert!(storage.get(ArchetypeIndex(0)).unwrap().get(25).is_none());
    }

    #[test]
    fn packing_splits_a_stable_archetype_and_keeps_its_contents() {
        let marker = Arc::new(());
        let mut storage = storage(1);
        let expected = shapes(&marker, 100);
        push(&mut storage, 0, expected.clone());

        assert!(storage.pack(0) > 0);

        assert!(is_split(&storage, 0));
        assert_eq!(read(&storage, 0), expected);
        assert_eq!(storage.get_raw(ArchetypeIndex(0)), None);
    }

    #[test]
    fn an_archetype_written_recently_stays_flat() {
        let marker = Arc::new(());
        let mut storage = storage(2);
        push(&mut storage, 0, shapes(&marker, 50));
        push(&mut storage, 1, shapes(&marker, 50));
        for _ in 0..5 {
            storage.increment_epoch();
        }
        // Written in epoch 5: only archetype 0 is older than 3 epochs.
        push(&mut storage, 1, shapes(&marker, 1));

        storage.pack(3);

        assert!(is_split(&storage, 0));
        assert!(!is_split(&storage, 1));
    }

    /// Splitting only pays if the enum is mostly small variants.
    #[test]
    fn an_archetype_of_big_variants_is_not_split() {
        let mut storage = storage(1);
        push(&mut storage, 0, vec![Shape::Poly([1.0; 16]); 50]);

        assert_eq!(storage.fragmentation(), 0.0);
        assert_eq!(storage.pack(0), 0);
        assert!(!is_split(&storage, 0));
    }

    #[test]
    fn fragmentation_is_the_cache_lines_saved_per_entity() {
        let mut storage = storage(1);
        assert_eq!(storage.fragmentation(), 0.0);

        push(&mut storage, 0, vec![Shape::Dot; 100]);
        let saved_per_entity = (size_of::<Shape>() - SPLIT_OVERHEAD) as f32 / CACHE_LINE;
        assert_eq!(storage.fragmentation(), saved_per_entity);

        storage.pack(0);
        assert_eq!(storage.fragmentation(), 0.0);
    }

    #[test]
    fn a_split_archetype_stays_split_when_it_grows() {
        let marker = Arc::new(());
        let mut storage = storage(1);
        let mut expected = shapes(&marker, 30);
        push(&mut storage, 0, expected.clone());
        storage.pack(0);

        let more = shapes(&marker, 17);
        push(&mut storage, 0, more.clone());
        expected.extend(more);

        assert!(is_split(&storage, 0));
        assert_eq!(read(&storage, 0), expected);
    }

    /// Removals keep every element where `swap_remove` would put it, whichever way the archetype
    /// is stored.
    #[test]
    fn swap_remove_matches_a_vec_flat_and_split() {
        for split in [false, true] {
            let marker = Arc::new(());
            let mut storage = storage(1);
            let mut model = shapes(&marker, 120);
            push(&mut storage, 0, model.clone());
            if split {
                storage.pack(0);
                assert!(is_split(&storage, 0));
            }

            let mut state = 7;
            while model.len() > 10 {
                let index = lcg(&mut state) % model.len();
                model.swap_remove(index);
                storage.swap_remove(ArchetypeIndex(0), ComponentIndex(index));
                assert_eq!(
                    read(&storage, 0),
                    model,
                    "after removing {index} (split: {split})"
                );
            }
        }
    }

    #[test]
    fn swap_remove_of_the_last_and_first_element() {
        let mut storage = storage(1);
        push(
            &mut storage,
            0,
            vec![
                Shape::Circle(1.0),
                Shape::Dot,
                Shape::Circle(2.0),
                Shape::Dot,
            ],
        );
        storage.pack(0);

        storage.swap_remove(ArchetypeIndex(0), ComponentIndex(3));
        assert_eq!(
            read(&storage, 0),
            [Shape::Circle(1.0), Shape::Dot, Shape::Circle(2.0)]
        );
        storage.swap_remove(ArchetypeIndex(0), ComponentIndex(0));
        assert_eq!(read(&storage, 0), [Shape::Circle(2.0), Shape::Dot]);
    }

    #[test]
    fn every_element_is_dropped_exactly_once() {
        let marker = Arc::new(());
        {
            let mut storage = storage(3);
            push(&mut storage, 0, shapes(&marker, 100));
            push(&mut storage, 1, shapes(&marker, 40));
            push(&mut storage, 2, shapes(&marker, 40));
            assert_eq!(Arc::strong_count(&marker), 1 + 10 + 4 + 4);

            storage.pack(0);
            assert_eq!(Arc::strong_count(&marker), 1 + 10 + 4 + 4);

            // Remove a `Tagged` (index 9) from a split archetype, and one from a flat one.
            storage.swap_remove(ArchetypeIndex(0), ComponentIndex(9));
            assert_eq!(Arc::strong_count(&marker), 1 + 9 + 4 + 4);
        }
        assert_eq!(
            Arc::strong_count(&marker),
            1,
            "an element was leaked or dropped twice"
        );
    }

    #[test]
    fn transfer_into_an_empty_archetype_keeps_the_representation() {
        let marker = Arc::new(());
        let mut src = storage(1);
        let mut dst = storage(1);
        let expected = shapes(&marker, 60);
        push(&mut src, 0, expected.clone());
        src.pack(0);

        src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

        assert!(is_split(&dst, 0));
        assert_eq!(read(&dst, 0), expected);
        assert!(read(&src, 0).is_empty());
    }

    #[test]
    fn transfer_into_a_non_empty_archetype_appends_in_order() {
        let marker = Arc::new(());
        for split in [false, true] {
            let mut src = storage(1);
            let mut dst = storage(1);
            let moved = shapes(&marker, 33);
            let resident = vec![Shape::Circle(-1.0), Shape::Dot];
            push(&mut src, 0, moved.clone());
            push(&mut dst, 0, resident.clone());
            if split {
                src.pack(0);
                assert!(is_split(&src, 0));
            }

            src.transfer_archetype(ArchetypeIndex(0), ArchetypeIndex(0), &mut dst);

            let expected: Vec<_> = resident.iter().chain(&moved).cloned().collect();
            assert_eq!(read(&dst, 0), expected, "split: {split}");
            assert!(read(&src, 0).is_empty());
        }
        assert_eq!(
            Arc::strong_count(&marker),
            1,
            "an element was leaked or dropped twice"
        );
    }

    #[test]
    fn move_and_transfer_a_single_component() {
        let marker = Arc::new(());
        let mut storage = storage(2);
        push(&mut storage, 0, shapes(&marker, 20));
        storage.pack(0);

        storage.move_component(ArchetypeIndex(0), ComponentIndex(0), ArchetypeIndex(1));
        assert_eq!(read(&storage, 1), [Shape::Dot]);
        assert_eq!(read(&storage, 0).len(), 19);

        let mut other = EnumStorage::<Shape>::default();
        other.insert_archetype(ArchetypeIndex(0), None);
        storage.transfer_component(
            ArchetypeIndex(0),
            ComponentIndex(7),
            ArchetypeIndex(0),
            &mut other,
        );
        assert_eq!(read(&other, 0).len(), 1);
        assert_eq!(read(&storage, 0).len(), 18);
    }

    #[test]
    fn reset_after_move_out_empties_both_representations() {
        let marker = Arc::new(());
        for split in [false, true] {
            let mut buffer = EnumBuffer::<Shape>::empty();
            buffer.ensure_capacity(0, 10);
            // Without `Tagged`: the elements are forgotten below, which must not leak an `Arc`.
            for shape in shapes(&marker, 10)
                .into_iter()
                .filter(|shape| !matches!(shape, Shape::Tagged(_)))
            {
                buffer.push(0, shape);
            }
            if split {
                buffer.split();
            }

            // The elements are "moved out" by being forgotten.
            unsafe { buffer.reset_after_move_out() };

            assert!(buffer.is_empty());
            assert!(!buffer.is_split());
        }
    }

    #[test]
    fn the_flat_representation_is_readable_as_raw_memory() {
        let mut storage = storage(1);
        push(&mut storage, 0, vec![Shape::Circle(3.0), Shape::Dot]);

        let (ptr, len) = storage.get_raw(ArchetypeIndex(0)).unwrap();
        assert_eq!(len, 2);
        // The pointer is the start of the storage's `[Shape]`, so it is aligned for `Shape`.
        #[allow(clippy::cast_ptr_alignment)]
        let ptr = ptr.cast::<Shape>();
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        assert_eq!(slice, [Shape::Circle(3.0), Shape::Dot]);
    }

    #[test]
    fn versions_change_with_writes() {
        let mut storage = storage(1);
        let before = storage.version(ArchetypeIndex(0)).unwrap();
        push(&mut storage, 0, vec![Shape::Dot]);
        let after = storage.version(ArchetypeIndex(0)).unwrap();
        assert!(after > before);
    }

    /// `Components::pack` drives the split, through `as_packable`.
    #[test]
    fn components_pack_splits_through_the_storage_traits() {
        let marker = Arc::new(());
        let mut components = Components::default();
        let type_id = ComponentTypeId::of::<Shape>();
        let storage =
            components.get_or_insert_with(type_id, || Box::new(EnumStorage::<Shape>::default()));
        storage.insert_archetype(ArchetypeIndex(0), None);
        let mut values = shapes(&marker, 80);
        unsafe {
            storage.extend_memcopy_raw(
                ArchetypeIndex(0),
                values.as_ptr().cast::<u8>(),
                values.len(),
            );
            values.set_len(0);
        }

        components.pack(&PackOptions::force());

        let storage = components
            .get(type_id)
            .unwrap()
            .downcast_ref::<EnumStorage<Shape>>()
            .unwrap();
        assert!(is_split(storage, 0));
        assert_eq!(read(storage, 0), shapes(&marker, 80));
    }

    #[test]
    fn a_split_archetype_is_much_smaller_than_a_flat_one() {
        // 70 of every 100 elements are dots, which a flat array pays the whole enum for.
        let marker = Arc::new(());
        let shapes = shapes(&marker, 1000);
        let mut storage = storage(1);
        push(&mut storage, 0, shapes);

        let flat = 1000 * size_of::<Shape>();
        let split: usize = [700, 100, 100, 100]
            .iter()
            .zip(Shape::PAYLOAD)
            .map(|(count, payload)| count * (payload + SPLIT_OVERHEAD))
            .sum();
        assert!(split * 3 < flat, "split: {split} bytes, flat: {flat} bytes");
        assert!(storage.fragmentation() > 1.0);
    }
}

/// Tests of `split_enum!` on enums with named fields, which the tests above do not have.
#[cfg(test)]
mod macro_test {
    use super::*;

    crate::split_enum! {
        #[derive(Clone, Debug, PartialEq)]
        pub(crate) enum Event {
            Idle,
            Key(u32),
            /// Named fields are stored together, as a tuple.
            Move { dx: i16, dy: i16 },
            Text { owner: String, body: String },
        }
    }

    fn events() -> Vec<Event> {
        let mut events = Vec::new();
        for i in 0..60i16 {
            events.push(match i % 6 {
                0..=2 => Event::Idle,
                3 => Event::Key(i as u32),
                4 => Event::Move { dx: i, dy: -i },
                _ => {
                    Event::Text {
                        owner: format!("owner {i}"),
                        body: "x".repeat(i as usize),
                    }
                }
            });
        }
        events
    }

    fn to_owned(view: EventRef<'_>) -> Event {
        match view {
            EventRef::Idle => Event::Idle,
            EventRef::Key(key) => Event::Key(*key),
            EventRef::Move { dx, dy } => Event::Move { dx: *dx, dy: *dy },
            EventRef::Text { owner, body } => {
                Event::Text {
                    owner: owner.clone(),
                    body: body.clone(),
                }
            }
        }
    }

    #[test]
    fn the_payload_of_a_variant_is_the_tuple_of_its_fields() {
        assert_eq!(
            Event::PAYLOAD,
            [
                0,
                size_of::<(u32,)>(),
                size_of::<(i16, i16)>(),
                size_of::<(String, String)>()
            ]
        );
    }

    #[test]
    fn variants_are_numbered_in_declaration_order() {
        assert_eq!(Event::Idle.variant(), 0);
        assert_eq!(Event::Key(1).variant(), 1);
        assert_eq!(Event::Move { dx: 0, dy: 0 }.variant(), 2);
        assert_eq!(
            Event::Text {
                owner: String::new(),
                body: String::new()
            }
            .variant(),
            3
        );
    }

    #[test]
    fn a_value_goes_into_the_columns_and_comes_back() {
        let mut columns = EventColumns::default();
        for event in events() {
            let variant = event.variant();
            let slot = event.clone().push(&mut columns);
            assert_eq!(Event::column_len(&columns, variant), slot + 1);
            assert_eq!(to_owned(Event::get(&columns, variant, slot)), event);
        }
        // The fields of a variant are in the column named after it.
        assert_eq!(columns.Idle.len(), 30);
        assert_eq!(columns.Key.len(), 10);
        assert_eq!(columns.Move[0], (4, -4));

        let text = Event::swap_remove(&mut columns, 3, 0);
        assert_eq!(
            text,
            Event::Text {
                owner: "owner 5".into(),
                body: "xxxxx".into()
            }
        );
    }

    #[test]
    fn a_view_of_a_value_shows_its_fields() {
        let event = Event::Move { dx: 3, dy: -3 };
        assert!(matches!(event.view(), EventRef::Move { dx: 3, dy: -3 }));
        let key = Event::Key(7);
        assert!(matches!(key.view(), EventRef::Key(7)));
    }

    #[test]
    fn views_are_copy() {
        let event = Event::Key(7);
        let view = event.view();
        let again = view;
        assert!(matches!(
            (view, again),
            (EventRef::Key(7), EventRef::Key(7))
        ));
    }

    /// The same enum in a storage, flat and then split, with `String`s so that a double drop or
    /// a leak would crash or be reported by a sanitizer.
    #[test]
    fn a_storage_of_the_enum_reads_back_flat_and_split() {
        let mut storage = EnumStorage::<Event>::default();
        storage.insert_archetype(ArchetypeIndex(0), None);
        let expected = events();
        let mut values = expected.clone();
        // Safety: the storage takes the elements, so the vec only frees its buffer.
        unsafe {
            storage.extend_memcopy_raw(
                ArchetypeIndex(0),
                values.as_ptr().cast::<u8>(),
                values.len(),
            );
            values.set_len(0);
        }

        let read = |storage: &EnumStorage<Event>| -> Vec<Event> {
            storage
                .get(ArchetypeIndex(0))
                .unwrap()
                .iter()
                .map(to_owned)
                .collect()
        };
        assert!(!storage.buffer(ArchetypeIndex(0)).unwrap().is_split());
        assert_eq!(read(&storage), expected);

        storage.pack(0);
        assert!(storage.buffer(ArchetypeIndex(0)).unwrap().is_split());
        assert_eq!(read(&storage), expected);

        // Remove from the front, which moves elements of every variant around.
        let mut model = expected;
        while model.len() > 5 {
            model.swap_remove(1);
            storage.swap_remove(ArchetypeIndex(0), ComponentIndex(1));
        }
        assert_eq!(read(&storage), model);
    }
}

/// Tests of `split_enum!` on generic enums.
#[cfg(test)]
mod generic_test {
    use std::sync::Arc;

    use super::*;

    /// Neither `Clone`, `Copy`, `Default` nor `Debug`: the generated items must not ask for them.
    #[allow(dead_code)]
    struct Opaque(Arc<()>);

    crate::split_enum! {
        #[allow(dead_code)]
        pub(crate) enum Slot<T, U> {
            Empty,
            Full(T),
            Pair { first: T, second: U },
            Other(U),
        }
    }

    crate::split_enum! {
        #[allow(dead_code)]
        enum One<T> {
            Nothing,
            Some(T),
        }
    }

    fn slots(marker: &Arc<()>, count: usize) -> Vec<Slot<Opaque, String>> {
        (0..count)
            .map(|i| {
                match i % 8 {
                    0..=3 => Slot::Empty,
                    4 => Slot::Full(Opaque(Arc::clone(marker))),
                    5 => {
                        Slot::Pair {
                            first: Opaque(Arc::clone(marker)),
                            second: format!("second {i}"),
                        }
                    }
                    _ => Slot::Other(format!("other {i}")),
                }
            })
            .collect()
    }

    /// The number of markers a slot holds, and a string which identifies the rest of it.
    fn describe(view: SlotRef<'_, Opaque, String>) -> (usize, Option<&str>) {
        match view {
            SlotRef::Empty => (0, None),
            SlotRef::Full(_) => (1, None),
            SlotRef::Pair { second, .. } => (1, Some(second.as_str())),
            SlotRef::Other(text) => (0, Some(text.as_str())),
        }
    }

    fn describe_owned(slot: &Slot<Opaque, String>) -> (usize, Option<&str>) {
        describe(slot.view())
    }

    #[test]
    fn payloads_are_the_sizes_of_the_field_tuples() {
        assert_eq!(
            <Slot<Opaque, String> as SplitEnum>::PAYLOAD,
            [
                0,
                size_of::<(Opaque,)>(),
                size_of::<(Opaque, String)>(),
                size_of::<(String,)>()
            ]
        );
        // The same macro, with other arguments.
        assert_eq!(<Slot<u8, u8> as SplitEnum>::PAYLOAD, [0, 1, 2, 1]);
        assert_eq!(<One<u64> as SplitEnum>::PAYLOAD, [0, 8]);
    }

    #[test]
    fn views_are_copy_without_the_type_parameters_being_copy() {
        let slot = Slot::<Opaque, String>::Other("x".into());
        let view = slot.view();
        let again = view;
        assert_eq!(describe(view), describe(again));
    }

    #[test]
    fn columns_are_default_without_the_type_parameters_being_default() {
        let columns = SlotColumns::<Opaque, String>::default();
        assert_eq!(
            <Slot<Opaque, String> as SplitEnum>::column_len(&columns, 1),
            0
        );
    }

    /// Flat, split, and after removals, with values that count how often they are dropped.
    #[test]
    fn a_storage_of_a_generic_enum_drops_every_value_once() {
        let marker = Arc::new(());
        {
            let mut storage = EnumStorage::<Slot<Opaque, String>>::default();
            storage.insert_archetype(ArchetypeIndex(0), None);
            let mut values = slots(&marker, 80);
            let expected: Vec<_> = values.iter().map(|slot| describe_owned(slot).0).collect();
            // Safety: the storage takes the elements, so the vec only frees its buffer.
            unsafe {
                storage.extend_memcopy_raw(
                    ArchetypeIndex(0),
                    values.as_ptr().cast::<u8>(),
                    values.len(),
                );
                values.set_len(0);
            }
            let held = |storage: &EnumStorage<Slot<Opaque, String>>| -> Vec<usize> {
                storage
                    .get(ArchetypeIndex(0))
                    .unwrap()
                    .iter()
                    .map(|view| describe(view).0)
                    .collect()
            };
            assert_eq!(held(&storage), expected);
            assert_eq!(Arc::strong_count(&marker), 1 + 20);

            storage.pack(0);
            assert!(storage.buffer(ArchetypeIndex(0)).unwrap().is_split());
            assert_eq!(held(&storage), expected);

            let mut model = expected;
            while model.len() > 10 {
                model.swap_remove(3);
                storage.swap_remove(ArchetypeIndex(0), ComponentIndex(3));
            }
            assert_eq!(held(&storage), model);
            assert_eq!(Arc::strong_count(&marker), 1 + model.iter().sum::<usize>());
        }
        assert_eq!(
            Arc::strong_count(&marker),
            1,
            "a value was leaked or dropped twice"
        );
    }
}
