use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};

use super::image::Whole;

#[derive(Debug)]
pub(super) enum Buffer<T> {
    Heap(Vec<T>),
    #[cfg(not(target_family = "wasm"))]
    Mapped(Mapped<T>),
}

#[cfg(not(target_family = "wasm"))]
#[derive(Debug)]
pub(super) struct Mapped<T> {
    map: memmap2::MmapMut,
    len: usize,
    item: std::marker::PhantomData<T>,
}

impl<T: Whole> Buffer<T> {
    pub(super) fn zeroed(len: usize) -> Self {
        // glibc keeps freed blocks of up to 32 MB in the thread that freed them
        #[cfg(not(target_family = "wasm"))]
        const LEAST_MAPPED_BYTES: usize = 2 << 20;
        #[cfg(not(target_family = "wasm"))]
        if len.saturating_mul(size_of::<T>()) >= LEAST_MAPPED_BYTES {
            let map = memmap2::MmapMut::map_anon(len * size_of::<T>());
            let map = map.expect("memory for samples");
            // linux without huge pages refuses the advice, the mapping works all the same
            #[cfg(target_os = "linux")]
            let _ = map.advise(memmap2::Advice::HugePage);
            return Buffer::Mapped(Mapped {
                map,
                len,
                item: std::marker::PhantomData,
            });
        }
        Buffer::Heap(vec![T::default(); len])
    }
}

impl<T> Buffer<T> {
    // SAFETY: the caller's types have one layout, and every value of T is one of U.
    pub(super) unsafe fn cast<U>(self) -> Buffer<U> {
        const { assert!(size_of::<T>() == size_of::<U>() && align_of::<T>() == align_of::<U>()) };
        match self {
            Buffer::Heap(v) => {
                let mut v = ManuallyDrop::new(v);
                // SAFETY: same layout and allocation; the original is not dropped.
                Buffer::Heap(unsafe {
                    Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity())
                })
            }
            #[cfg(not(target_family = "wasm"))]
            Buffer::Mapped(Mapped { map, len, .. }) => Buffer::Mapped(Mapped {
                map,
                len,
                item: std::marker::PhantomData,
            }),
        }
    }
}

impl<T: Copy> Buffer<T> {
    pub(super) fn into_vec(self) -> Vec<T> {
        match self {
            Buffer::Heap(v) => v,
            #[cfg(not(target_family = "wasm"))]
            Buffer::Mapped(_) => self.to_vec(),
        }
    }
}

impl<T> From<Vec<T>> for Buffer<T> {
    fn from(v: Vec<T>) -> Self {
        Buffer::Heap(v)
    }
}

impl<T> FromIterator<T> for Buffer<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        Buffer::Heap(items.into_iter().collect())
    }
}

impl<T: Copy> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        Buffer::Heap(self.to_vec())
    }
}

impl<T> Deref for Buffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Buffer::Heap(v) => v,
            // SAFETY: the mapping has `len` items, starts at a page and began as zeros, which
            // are samples of value 0.
            #[cfg(not(target_family = "wasm"))]
            Buffer::Mapped(m) => unsafe {
                std::slice::from_raw_parts(m.map.as_ptr().cast(), m.len)
            },
        }
    }
}

impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Buffer::Heap(v) => v,
            // SAFETY: as above, and the mapping is borrowed whole.
            #[cfg(not(target_family = "wasm"))]
            Buffer::Mapped(m) => unsafe {
                std::slice::from_raw_parts_mut(m.map.as_mut_ptr().cast(), m.len)
            },
        }
    }
}
