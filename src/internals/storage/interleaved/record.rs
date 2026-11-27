//! A description of the records of an interleaved group: where each component sits inside one
//! record, and how much space is left over.
//!
//! Records are laid out like a `repr(C)` tuple, so they contain padding: gaps between components,
//! so that each one is aligned, and at the end, so that the next record is. [`RecordLayout`] makes
//! that space visible, both as numbers (`unused_bytes`, `utilization`) and as a diagram
//! (`Display`). It also says where a further component would fit without growing the record
//! ([`RecordLayout::fit`]), which is the groundwork for adding a component to existing records
//! in place.
//!
//! [`place`] and [`place_sorted`] decide where components go. The storage uses one of them when
//! it is installed, and the inspection methods use them to say what the layout will be before
//! that.

use std::fmt;

/// Places components in a record in the order they are given, like a `repr(C)` tuple.
///
/// `fields` holds the size and alignment of each component. Returns each component's offset in
/// the record, in the same order as `fields`, then the size of the record (the distance between
/// two records) and its alignment.
pub(super) fn place(fields: &[(usize, usize)]) -> (Vec<usize>, usize, usize) {
    place_in_order(fields, 0..fields.len())
}

/// Like [`place`], but the most aligned component goes first, which leaves no padding between
/// components, and so the least padding overall. Components of equal alignment stay in the order
/// they were given in.
///
/// A component's size is a multiple of its alignment, so after components which are at
/// least as aligned as it, it starts at an aligned offset with nothing in between. The only
/// padding left is at the end of the record, where the size is rounded up to the largest
/// alignment so that the next record is aligned. That can't be avoided, and since the
/// record can't be smaller than its components, this layout is a smallest one.
///
/// The offsets are still reported in the order of `fields`.
pub(super) fn place_sorted(fields: &[(usize, usize)]) -> (Vec<usize>, usize, usize) {
    let mut order: Vec<usize> = (0..fields.len()).collect();
    // The sort is stable, so equally aligned components keep their declared order.
    order.sort_by_key(|&i| std::cmp::Reverse(fields[i].1));
    place_in_order(fields, order)
}

fn place_in_order(
    fields: &[(usize, usize)],
    order: impl IntoIterator<Item = usize>,
) -> (Vec<usize>, usize, usize) {
    let mut cursor = 0usize;
    let mut align = 1usize;
    let mut offsets = vec![0; fields.len()];
    for i in order {
        let (size, field_align) = fields[i];
        let offset = cursor.next_multiple_of(field_align);
        offsets[i] = offset;
        cursor = offset + size;
        align = align.max(field_align);
    }
    (offsets, cursor.next_multiple_of(align), align)
}

/// A component in a record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordField {
    /// The name of the component type, from [`std::any::type_name`].
    pub name: &'static str,
    /// Where the component starts, in bytes from the start of the record.
    pub offset: usize,
    /// The size of the component.
    pub size: usize,
    /// The alignment of the component.
    pub align: usize,
}

/// Why a stretch of a record is unused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaddingKind {
    /// The space comes before a component, which needs to start at an aligned offset. The number
    /// is the index of that component in [`RecordLayout::fields`].
    BeforeField(usize),
    /// The space is at the end of the record, which is padded so that the next one is aligned.
    Trailing,
}

/// A stretch of a record which no component uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Padding {
    /// Where it starts, in bytes from the start of the record.
    pub offset: usize,
    /// How many bytes long it is.
    pub len: usize,
    /// Why it is there.
    pub kind: PaddingKind,
}

/// The layout of the records of an interleaved group.
///
/// It is returned by `InterleavedStorage::record_layout` and `InterleavedLayout::record_layout`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordLayout {
    /// The components in a record, in the order they are in memory.
    pub fields: Vec<RecordField>,
    /// The size of a record: the distance in bytes between the same component of two entities.
    pub stride: usize,
    /// The alignment of a record, which is the largest alignment of its components.
    pub align: usize,
}

impl RecordLayout {
    pub(super) fn new(mut fields: Vec<RecordField>, stride: usize, align: usize) -> Self {
        // A zero-sized component comes before what it shares an offset with.
        fields.sort_by_key(|field| (field.offset, field.size));
        Self {
            fields,
            stride,
            align,
        }
    }

    pub(super) fn with_placing(
        fields: &[super::FieldInfo],
        offsets: &[usize],
        stride: usize,
        align: usize,
    ) -> Self {
        let placed = fields
            .iter()
            .zip(offsets)
            .map(|(field, &offset)| field.at(offset))
            .collect();
        Self::new(placed, stride, align)
    }

    /// The number of bytes of a record which hold components.
    pub fn used_bytes(&self) -> usize {
        self.fields.iter().map(|field| field.size).sum()
    }

    /// The number of bytes of a record which hold nothing.
    pub fn unused_bytes(&self) -> usize {
        self.stride - self.used_bytes()
    }

    /// The fraction of a record which holds components, between 0 and 1. A record without any
    /// size is entirely used.
    pub fn utilization(&self) -> f64 {
        if self.stride == 0 {
            1.0
        } else {
            self.used_bytes() as f64 / self.stride as f64
        }
    }

    /// The unused stretches of a record, in order.
    pub fn padding(&self) -> Vec<Padding> {
        let mut padding = Vec::new();
        let mut cursor = 0;
        for (index, field) in self.fields.iter().enumerate() {
            if field.offset > cursor {
                padding.push(Padding {
                    offset: cursor,
                    len: field.offset - cursor,
                    kind: PaddingKind::BeforeField(index),
                });
            }
            cursor = cursor.max(field.offset + field.size);
        }
        if self.stride > cursor {
            padding.push(Padding {
                offset: cursor,
                len: self.stride - cursor,
                kind: PaddingKind::Trailing,
            });
        }
        padding
    }

    /// Finds where a component of the given size and alignment could go without making the
    /// record any bigger, and returns its offset.
    ///
    /// The alignment must be a power of two. A component which has no size fits anywhere. One
    /// which is more aligned than the record does not fit, even if there is space, because the
    /// records are only aligned to [`align`](Self::align).
    pub fn fit(&self, size: usize, align: usize) -> Option<usize> {
        if size == 0 {
            return Some(0);
        }
        if align > self.align {
            return None;
        }
        self.padding().into_iter().find_map(|gap| {
            let start = gap.offset.next_multiple_of(align.max(1));
            (start + size <= gap.offset + gap.len).then_some(start)
        })
    }
}

/// The character standing for a component in a map of the bytes of a record.
fn symbol(index: usize) -> char {
    const SYMBOLS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    SYMBOLS[index % SYMBOLS.len()] as char
}

impl fmt::Display for RecordLayout {
    /// Lists the components and the unused space between them. The alternate form (`{:#}`)
    /// adds a map with one character per byte: a component's number, or `.` for unused space.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}-byte record, align {}: {} bytes used, {} unused ({:.0}% used)",
            self.stride,
            self.align,
            self.used_bytes(),
            self.unused_bytes(),
            self.utilization() * 100.0,
        )?;

        let mut padding = self.padding().into_iter().peekable();
        let mut rows = Vec::new();
        for (index, field) in self.fields.iter().enumerate() {
            while let Some(gap) = padding.next_if(|gap| gap.kind == PaddingKind::BeforeField(index))
            {
                rows.push((gap.offset, gap.offset + gap.len, None));
            }
            rows.push((
                field.offset,
                field.offset + field.size,
                Some((index, field)),
            ));
        }
        rows.extend(padding.map(|gap| (gap.offset, gap.offset + gap.len, None)));

        for (start, end, field) in rows {
            match field {
                Some((index, field)) => {
                    write!(
                        f,
                        "\n  #{index} [{start:>4}, {end:>4})  {}  (size {}, align {})",
                        field.name, field.size, field.align
                    )?
                }
                None => {
                    write!(
                        f,
                        "\n     [{start:>4}, {end:>4})  unused, {} bytes",
                        end - start
                    )?
                }
            }
        }

        if f.alternate() {
            const SHOWN: usize = 128;
            let mut map = vec!['.'; self.stride.min(SHOWN)];
            for (index, field) in self.fields.iter().enumerate() {
                let end = (field.offset + field.size).min(SHOWN);
                if let Some(bytes) = map.get_mut(field.offset..end) {
                    bytes.fill(symbol(index));
                }
            }
            let more = if self.stride > SHOWN { "..." } else { "" };
            write!(
                f,
                "\n  bytes: {}{more}",
                map.into_iter().collect::<String>()
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use super::*;

    /// A layout of fields with the given sizes and alignments, placed in order.
    fn layout(fields: &[(&'static str, usize, usize)]) -> RecordLayout {
        let specs: Vec<(usize, usize)> = fields.iter().map(|f| (f.1, f.2)).collect();
        let (offsets, stride, align) = place(&specs);
        let fields = fields
            .iter()
            .zip(offsets)
            .map(|(&(name, size, align), offset)| {
                RecordField {
                    name,
                    offset,
                    size,
                    align,
                }
            })
            .collect();
        RecordLayout::new(fields, stride, align)
    }

    // `u8`, `u64`, `u16`: the example from the documentation
    const ABC: [(&str, usize, usize); 3] = [("A", 1, 1), ("B", 8, 8), ("C", 2, 2)];

    #[test]
    fn place_lays_fields_out_like_a_repr_c_tuple() {
        let declared = place;
        assert_eq!(declared(&[(1, 1), (8, 8), (2, 2)]), (vec![0, 8, 16], 24, 8));
        assert_eq!(declared(&[(8, 8), (2, 2), (1, 1)]), (vec![0, 8, 10], 16, 8));
        assert_eq!(declared(&[(1, 1), (1, 1)]), (vec![0, 1], 2, 1));
        assert_eq!(declared(&[(3, 1), (4, 4)]), (vec![0, 4], 8, 4));
    }

    #[test]
    fn place_handles_zero_sized_and_empty_records() {
        for place in [place, place_sorted] {
            assert_eq!(place(&[]), (vec![], 0, 1));
            assert_eq!(place(&[(0, 1), (0, 1)]), (vec![0, 0], 0, 1));
        }
        // a zero-sized field of high alignment still aligns the record
        assert_eq!(place(&[(1, 1), (0, 16)]), (vec![0, 16], 16, 16));
        // sorted, it comes first, at offset 0, and the byte follows it at the same offset
        assert_eq!(place_sorted(&[(1, 1), (0, 16)]), (vec![0, 0], 16, 16));
    }

    #[test]
    fn sorted_placement_puts_the_most_aligned_first_and_reports_offsets_in_input_order() {
        let sorted = place_sorted;
        // `u8`, `u64`, `u16` become `u64`, `u16`, `u8`: 11 bytes of data in 16, not 24
        assert_eq!(sorted(&[(1, 1), (8, 8), (2, 2)]), (vec![10, 0, 8], 16, 8));
        // equally aligned components keep the order they were declared in
        assert_eq!(
            sorted(&[(4, 4), (1, 1), (4, 4), (8, 8)]),
            (vec![8, 16, 12, 0], 24, 8)
        );
        // already sorted: no change
        assert_eq!(
            sorted(&[(8, 8), (2, 2), (1, 1)]),
            place(&[(8, 8), (2, 2), (1, 1)])
        );
    }

    /// Whatever the components, a sorted record has no padding between them, and is as small as
    /// any record of them could be.
    #[test]
    fn sorted_placement_is_as_small_as_possible() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for _ in 0..2000 {
            let fields: Vec<(usize, usize)> = (0..next(9))
                .map(|_| {
                    let align = 1usize << next(7);
                    // a size is always a multiple of the alignment
                    (align * next(5) as usize, align)
                })
                .collect();
            let sum: usize = fields.iter().map(|f| f.0).sum();
            let align = fields.iter().map(|f| f.1).max().unwrap_or(1);

            let (offsets, stride, record_align) = place_sorted(&fields);
            assert_eq!(record_align, align);
            // the smallest a record of these can be: the data, rounded up to the alignment
            assert_eq!(stride, sum.next_multiple_of(align), "{fields:?}");

            // so there is no padding between components, and none at all but at the end
            let mut spans: Vec<(usize, usize)> = offsets
                .iter()
                .zip(&fields)
                .map(|(&offset, &(size, field_align))| {
                    assert_eq!(offset % field_align, 0, "{fields:?}");
                    (offset, offset + size)
                })
                .collect();
            spans.sort_unstable();
            let mut end = 0;
            for (start, stop) in spans {
                assert_eq!(start, end, "gap in {fields:?}");
                end = stop;
            }
            assert_eq!(end, sum);

            // and it is never bigger than leaving the components where they were declared
            let (_, declared, _) = place(&fields);
            assert!(stride <= declared, "{fields:?}");
        }
    }

    #[test]
    fn padding_is_found_between_fields_and_at_the_end() {
        let layout = layout(&ABC);
        assert_eq!(
            layout.padding(),
            [
                Padding {
                    offset: 1,
                    len: 7,
                    kind: PaddingKind::BeforeField(1)
                },
                Padding {
                    offset: 18,
                    len: 6,
                    kind: PaddingKind::Trailing
                },
            ]
        );
        assert_eq!(layout.used_bytes(), 11);
        assert_eq!(layout.unused_bytes(), 13);
        assert!((layout.utilization() - 11.0 / 24.0).abs() < 1e-9);
    }

    #[test]
    fn a_tight_record_has_no_padding() {
        let layout = layout(&[("U", 8, 8), ("V", 4, 4), ("W", 4, 4)]);
        assert!(layout.padding().is_empty());
        assert_eq!(layout.unused_bytes(), 0);
        assert_eq!(layout.utilization(), 1.0);
    }

    #[test]
    fn empty_and_zero_sized_records_are_fully_used() {
        for fields in [&[][..], &[("Z", 0, 1)][..]] {
            let layout = layout(fields);
            assert_eq!(layout.stride, 0);
            assert!(layout.padding().is_empty());
            assert_eq!(layout.utilization(), 1.0);
        }
    }

    #[test]
    fn padding_adds_up_to_the_unused_bytes() {
        for fields in [
            &ABC[..],
            &[("A", 1, 1), ("B", 2, 2), ("C", 4, 4), ("D", 8, 8)][..],
            &[("A", 24, 8), ("B", 1, 1), ("C", 64, 64)][..],
            &[("A", 5, 1), ("Z", 0, 8), ("B", 1, 1)][..],
        ] {
            let layout = layout(fields);
            let padding: usize = layout.padding().iter().map(|p| p.len).sum();
            assert_eq!(padding, layout.unused_bytes(), "{layout}");
            // the gaps and the fields do not overlap and stay inside the record
            let mut end = 0;
            for gap in layout.padding() {
                assert!(gap.offset >= end && gap.len > 0);
                end = gap.offset + gap.len;
                assert!(end <= layout.stride);
            }
        }
    }

    #[test]
    fn fit_finds_room_for_a_new_component() {
        let layout = layout(&ABC);
        // the 7 bytes after `A` can hold anything small enough, at an aligned offset
        assert_eq!(layout.fit(2, 2), Some(2));
        assert_eq!(layout.fit(4, 4), Some(4));
        assert_eq!(layout.fit(7, 1), Some(1));
        assert_eq!(layout.fit(3, 1), Some(1));
        // there is no room for 8 aligned bytes: offset 8 is taken, and the end has 6 bytes
        assert_eq!(layout.fit(8, 8), None);
        assert_eq!(layout.fit(8, 1), None);
        // more aligned than the record
        assert_eq!(layout.fit(1, 16), None);
        // zero-sized components fit anywhere
        assert_eq!(layout.fit(0, 64), Some(0));
    }

    #[test]
    fn fit_uses_the_end_of_the_record() {
        // `u64` then `u8`: seven unused bytes at the end, and none before
        let l = layout(&[("B", 8, 8), ("A", 1, 1)]);
        assert_eq!(l.padding().len(), 1);
        assert_eq!(l.fit(4, 4), Some(12));
        assert_eq!(l.fit(7, 1), Some(9));
        assert_eq!(l.fit(8, 1), None);
        let l1 = layout(&[("B", 8, 8), ("A", 1, 1), ("C", 4, 4)]);
        assert_eq!(l.stride, l1.stride);
        let l2 = layout(&[("B", 8, 8), ("A", 1, 1), ("C", 7, 1)]);
        assert_eq!(l.stride, l2.stride);
        let l3 = layout(&[("B", 8, 8), ("A", 1, 1), ("C", 8, 1)]);
        assert!(l.stride < l3.stride);
    }

    #[test]
    fn display_of_a_large_record_truncates_the_map() {
        let layout = layout(&[("Big", 200, 8)]);
        let text = format!("{layout:#}");
        assert!(text.ends_with(&format!("{}...", "0".repeat(128))));
    }

    #[test]
    fn display_lists_the_fields_and_the_gaps() {
        let layout = layout(&ABC);
        let expected = "\
24-byte record, align 8: 11 bytes used, 13 unused (46% used)
  #0 [   0,    1)  A  (size 1, align 1)
     [   1,    8)  unused, 7 bytes
  #1 [   8,   16)  B  (size 8, align 8)
  #2 [  16,   18)  C  (size 2, align 2)
     [  18,   24)  unused, 6 bytes";
        assert_eq!(layout.to_string(), expected);

        let with_map = format!("{layout:#}");
        assert!(with_map.starts_with(expected));
        assert!(
            with_map.ends_with("\n  bytes: 0.......1111111122......"),
            "{with_map}"
        );
    }

    #[test]
    fn display_memory_usage() {
        let abc: [(&str, usize, usize); 3] = [("A", 1, 1), ("B", 8, 8), ("C", 2, 2)];
        let l0 = layout(&abc);
        println!("{l0:#}");
        println!();
        let abc: [(&str, usize, usize); 3] = [("B", 8, 8), ("C", 2, 2), ("A", 1, 1)];
        let l1 = layout(&abc);
        println!("{l1:#}");
        assert!(l1.unused_bytes() <= l0.unused_bytes());
        assert!(l1.stride <= l0.stride);
    }
}
