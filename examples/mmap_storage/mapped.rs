//! An array layout whose elements live in a memory-mapped file.
//!
//! [`MappedArray`] implements [`ElementLayout`] and [`ArrayLayout`] and nothing else from legion:
//! the storage is the stock [`PackingStorage`], so this is what a user can write today. It is
//! unix-only, and declares the two libc functions it needs rather than depend on a crate.
//!
//! ```text
//! file:  | header (32 bytes, padded to the alignment of T) | T T T T T .. spare room .. |
//!          magic, element size, element alignment, len        ^ the array legion reads
//! ```
//!
//! - **Growing keeps the elements where they are.** The file is extended and mapped again, so the
//!   data is neither copied nor moved: the kernel maps the same pages at the new address.
//! - **Elements are [`Pod`].** They live in a file, so they cannot own memory (`String`, `Box`),
//!   and need not be dropped.
//! - **A file can be adopted.** A layout created while a [file is named](with_file) opens that
//!   file if it exists, and has the elements which are in it. Without a name the layout spills to
//!   an anonymous file in the temporary directory, which is removed at once and so is gone when
//!   the layout is: that is a storage which is not limited by memory.
//!
//! # Where the existing traits fall short
//!
//! - `ElementLayout::empty()` is the only way a storage makes a layout, and it takes nothing, so a
//!   layout cannot be told which file it is for. [`with_file`] works around it with a thread-local
//!   which `empty()` reads, and `empty()` cannot report an error either: it panics.
//! - `PackingStorage` counts the elements it was given, and cannot know about the ones a layout
//!   adopted. Reading and appending to an adopted archetype is fine, but removing more elements
//!   than were appended since trips its count.
//! - `ElementLayout` has no way to flush, which is what makes the data durable.

use std::{
    cell::RefCell,
    ffi::{c_int, c_void},
    fs::{File, OpenOptions},
    io,
    marker::PhantomData,
    mem::{align_of, size_of},
    os::unix::io::AsRawFd,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};

use legion::internals::storage::{
    archetype::ArchetypeIndex,
    packed::{ArrayLayout, ElementLayout, PackingStorage},
    Epoch, UnknownComponentStorage,
};

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

// The same on Linux and macOS.
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;

/// A type which can live in a file: plain data.
///
/// # Safety
/// The type must have no pointers or references, no `Drop` glue, a layout which does not change
/// (`repr(C)` or a primitive), and every bit pattern of its size must be a valid value, since
/// the bytes come from a file which may have been written by anyone.
pub unsafe trait Pod: Copy + Send + Sync + 'static {}

// Safety: primitives, which have no padding and are valid for any bit pattern.
unsafe impl Pod for () {}
unsafe impl Pod for u8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for f64 {}
// Safety: an array of plain data is plain data.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

const MAGIC: u64 = u64::from_le_bytes(*b"LEGIONMP");

/// The start of every file.
#[repr(C)]
struct Header {
    magic: u64,
    size: u64,
    align: u64,
    len: u64,
}

/// A mapping is page aligned, which is as much as any element is asked to be.
const MAX_ALIGN: usize = 4096;

/// Where the elements start in the file.
fn data_offset<T>() -> usize {
    size_of::<Header>().next_multiple_of(align_of::<T>())
}

/// The length of a file with room for `capacity` elements.
fn file_len<T>(capacity: usize) -> usize {
    capacity
        .checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.checked_add(data_offset::<T>()))
        .expect("mapped array capacity overflow")
}

/// A shared mapping of a whole file, unmapped on drop.
struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
}

impl Mapping {
    fn new(file: &File, len: usize) -> io::Result<Self> {
        // Safety: the arguments are valid for `mmap`, and the result is checked.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr.addr() == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: NonNull::new(ptr.cast()).expect("mmap returned null"),
            len,
        })
    }

    fn header(&self) -> *mut Header {
        // The mapping starts on a page boundary, which is aligned for a `Header`.
        #[allow(clippy::cast_ptr_alignment)]
        let header = self.ptr.as_ptr().cast::<Header>();
        header
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // Safety: `ptr` and `len` are what `mmap` returned and was given.
        unsafe { munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}

thread_local! {
    static NEXT_FILE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// Calls `f`, during which the next [`MappedArray`] made on this thread is for the file `path`.
///
/// This is how a storage, which makes its layouts through `ElementLayout::empty()`, is told which
/// file an archetype is stored in.
pub fn with_file<R>(path: impl Into<PathBuf>, f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            NEXT_FILE.with(|next| *next.borrow_mut() = None);
        }
    }

    NEXT_FILE.with(|next| *next.borrow_mut() = Some(path.into()));
    let _reset = Reset;
    f()
}

/// A [`PackingStorage`] of components kept in mapped files.
pub type MappedStorage<T> = PackingStorage<MappedArray<T>, T>;

/// Adds an archetype to `storage`, whose elements are in the file `dir/name-archetype.col`. If the
/// file exists, the archetype has the elements which are in it.
pub fn insert_archetype_in(
    storage: &mut dyn UnknownComponentStorage,
    dir: &Path,
    name: &str,
    archetype: ArchetypeIndex,
) {
    let path = dir.join(format!("{name}-{}.col", archetype.0));
    with_file(path, || storage.insert_archetype(archetype, None));
}

/// The elements of one archetype, in a file mapped into memory.
pub struct MappedArray<T: Pod> {
    /// Where the file is, or is to be created. `None` is an anonymous file.
    path: Option<PathBuf>,
    /// The file, once there is one.
    file: Option<File>,
    /// All of the file, once there is one.
    map: Option<Mapping>,
    /// The number of elements the file has room for.
    cap: usize,
    len: usize,
    _marker: PhantomData<T>,
}

// Safety: the mapping is memory this array owns, and only touches through `&mut self` or to read.
unsafe impl<T: Pod> Send for MappedArray<T> {}
unsafe impl<T: Pod> Sync for MappedArray<T> {}

impl<T: Pod> MappedArray<T> {
    fn new(path: Option<PathBuf>) -> Self {
        assert!(
            align_of::<T>() <= MAX_ALIGN,
            "elements may not be aligned to more than a page"
        );
        let mut array = Self {
            path,
            file: None,
            map: None,
            // A zero-sized element needs no room, so it never has to grow.
            cap: if size_of::<T>() == 0 { usize::MAX } else { 0 },
            len: 0,
            _marker: PhantomData,
        };
        if size_of::<T>() != 0 {
            if let Some(path) = array.path.clone() {
                array
                    .adopt(&path)
                    .unwrap_or_else(|error| panic!("cannot use the mapped file: {error}"));
            }
        }
        array
    }

    /// Opens the file at `path`, if there is one, and takes the elements which are in it.
    fn adopt(&mut self, path: &Path) -> io::Result<()> {
        let file = match OpenOptions::new().read(true).write(true).open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        let file_len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        if file_len == 0 {
            // A file which was emptied: it is ours, and has no header yet.
            self.file = Some(file);
            return Ok(());
        }

        let invalid = |why: String| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {why}", path.display()),
            )
        };
        if file_len < data_offset::<T>() {
            return Err(invalid("too short to have a header".into()));
        }
        let map = Mapping::new(&file, file_len)?;
        // Safety: the file is at least a header long, and the mapping is page aligned.
        let header = unsafe { map.header().read() };
        if header.magic != MAGIC {
            return Err(invalid("not a mapped array".into()));
        }
        if header.size != size_of::<T>() as u64 || header.align != align_of::<T>() as u64 {
            return Err(invalid(format!(
                "element size {} and alignment {} do not match those of {} ({} and {})",
                header.size,
                header.align,
                std::any::type_name::<T>(),
                size_of::<T>(),
                align_of::<T>(),
            )));
        }
        let cap = (file_len - data_offset::<T>()) / size_of::<T>();
        let len = usize::try_from(header.len).map_err(io::Error::other)?;
        if len > cap {
            return Err(invalid("longer than the file".into()));
        }

        self.file = Some(file);
        self.map = Some(map);
        self.cap = cap;
        self.len = len;
        Ok(())
    }

    fn create_file(&self) -> io::Result<File> {
        match &self.path {
            Some(path) => {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(path)
            }
            None => {
                static COUNTER: AtomicU64 = AtomicU64::new(0);
                let path = std::env::temp_dir().join(format!(
                    "legion-mmap-{}-{}.col",
                    std::process::id(),
                    COUNTER.fetch_add(1, Ordering::Relaxed)
                ));
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                // The mapping and the open file keep it alive: nothing is left behind.
                std::fs::remove_file(&path)?;
                Ok(file)
            }
        }
    }

    /// Extends the file to have room for `new_capacity` elements, and maps it again.
    fn grow(&mut self, new_capacity: usize) -> io::Result<()> {
        let total = file_len::<T>(new_capacity);
        let file = match self.file.take() {
            Some(file) => file,
            None => self.create_file()?,
        };
        file.set_len(total as u64)?;
        // Mapping the file again leaves the elements where they are in the file.
        self.map = None;
        let map = Mapping::new(&file, total)?;
        // A new file is zeros: give it a header.
        // Safety: the file is at least a header long, and the mapping is page aligned.
        unsafe {
            if map.header().read().magic != MAGIC {
                map.header().write(Header {
                    magic: MAGIC,
                    size: size_of::<T>() as u64,
                    align: align_of::<T>() as u64,
                    len: self.len as u64,
                });
            }
        }
        self.file = Some(file);
        self.map = Some(map);
        self.cap = new_capacity;
        Ok(())
    }

    fn set_len(&mut self, len: usize) {
        self.len = len;
        if let Some(map) = &self.map {
            // Safety: the header is in the mapping, and nothing else writes it.
            unsafe { (*map.header()).len = len as u64 };
        }
    }
}

// Safety:
// - the elements are `len` initialised, aligned values at `data_offset` in a mapping which this
//   array owns, and which only changes through `&mut self`;
// - elements are plain data, so moving them is copying, and none is ever dropped or duplicated.
unsafe impl<T: Pod> ElementLayout for MappedArray<T> {
    type Item = T;

    fn empty() -> Self {
        Self::new(NEXT_FILE.with(|next| next.borrow_mut().take()))
    }

    fn len(&self) -> usize {
        self.len
    }

    fn ensure_capacity(&mut self, _epoch: Epoch, space: usize) {
        if self.cap - self.len >= space {
            return;
        }
        let new_capacity = self
            .len
            .checked_mul(2)
            .and_then(|doubled| doubled.checked_add(space))
            .expect("mapped array capacity overflow");
        self.grow(new_capacity)
            .unwrap_or_else(|error| panic!("cannot grow the mapped file: {error}"));
    }

    fn swap_remove(&mut self, _epoch: Epoch, index: usize) -> T {
        assert!(index < self.len, "index out of bounds");
        let (ptr, len) = self.as_raw_slice();
        // Safety: the first `len` elements are initialised, and `index < len`.
        let value = unsafe {
            let item = ptr.as_ptr().add(index);
            let value = item.read();
            item.write(ptr.as_ptr().add(len - 1).read());
            value
        };
        self.set_len(len - 1);
        value
    }

    unsafe fn reset_after_move_out(&mut self) {
        self.len = 0;
        self.map = None;
        if let Some(file) = self.file.take() {
            file.set_len(0)
                .unwrap_or_else(|error| panic!("cannot empty the mapped file: {error}"));
        }
        self.cap = if size_of::<T>() == 0 { usize::MAX } else { 0 };
    }
}

// Safety: see the `ElementLayout` impl; `extend_memcopy` appends to the same array.
unsafe impl<T: Pod> ArrayLayout for MappedArray<T> {
    fn as_raw_slice(&self) -> (NonNull<T>, usize) {
        match &self.map {
            // Safety: the data is inside the mapping, which is at least `file_len(cap)` long.
            Some(map) => {
                (
                    unsafe { map.ptr.add(data_offset::<T>()) }.cast::<T>(),
                    self.len,
                )
            }
            None => (NonNull::dangling(), self.len),
        }
    }

    unsafe fn extend_memcopy(&mut self, epoch: Epoch, ptr: *const T, count: usize) {
        self.ensure_capacity(epoch, count);
        let (dst, len) = self.as_raw_slice();
        // Safety: there is room for `count` more elements, and the caller guarantees the source.
        unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_ptr().add(len), count) };
        self.set_len(len + count);
    }
}
