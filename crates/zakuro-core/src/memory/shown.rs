//! the view recompiled code reaches memory thru w/o asking (see recomp_abi::view), kept like the cpu's page tables
//! a page the GPU drew that guest memory doesn't have yet stays shut there, reading it faults and comes to Memory::let_code_read
//! stores ask a byte per page first, they never get to one the emu wants to hear about

use std::ops::RangeInclusive;

use recomp_abi::view::{Object, View};
use zakuro_common::memory_map::*;

/// what's at a page of the view
/// nothing, touching it faults
const NOTHING: u32 = 0;
/// zeros of its own, the code touched it w/ nothing mapped there
const ZEROS: u32 = 1;
/// else the object's page number, times 4, plus this
const SHOWS: u32 = 2;
/// plus this while it's shut
const SHUT: u32 = 1;

pub(super) const LAST_PAGE: usize = PAGE_TABLE_ENTRIES - 1;

/// the page tables it follows, see Memory
#[derive(Clone, Copy)]
pub(super) struct Tables<'a> {
    pub object: &'a Object,
    pub read: &'a [*mut u8],
    pub write: &'a [*mut u8],
    pub cpu_read: &'a [*mut u8],
    pub cpu_write: &'a [*mut u8],
}

impl Tables<'_> {
    /// what a page of the view should have
    fn wants(&self, page: usize) -> u32 {
        let read = self.read[page];
        if read.is_null() {
            return NOTHING;
        }
        let offset = read as usize - self.object.as_ptr() as usize;
        (offset >> PAGE_BITS) as u32 * 4 + SHOWS + if self.cpu_read[page].is_null() { SHUT } else { 0 }
    }

    /// do reads and writes of the cpu's both go straight to the page
    fn plain(&self, page: usize) -> bool {
        !self.cpu_write[page].is_null() && self.cpu_write[page] == self.cpu_read[page]
    }

    /// can a store starting in the page go right there, it may cross into the next one
    fn takes_stores(&self, page: usize) -> bool {
        let next = page + 1;
        page < LAST_PAGE && self.plain(page) && (self.plain(next) || (self.read[next].is_null() && self.write[next].is_null()))
    }
}

pub(super) struct Shown {
    view: View,
    /// what's at each page
    pages: Vec<u32>,
    /// can stores to each page go right there
    writable: Vec<u8>,
}

impl Shown {
    /// w/ nothing in it, none when this computer can't
    pub fn new() -> Option<Shown> {
        let view = View::new()?;
        Some(Shown { view, pages: vec![NOTHING; PAGE_TABLE_ENTRIES], writable: vec![0; PAGE_TABLE_ENTRIES] })
    }

    /// where the code finds it, the byte at guest addr 0 and the byte per page
    pub fn pointers(&self) -> (*mut u8, *const u8) {
        (self.view.base(), self.writable.as_ptr())
    }

    /// has pages follow the tables, which changed there
    pub fn update(&mut self, tables: Tables, pages: RangeInclusive<usize>) {
        let (first, last) = (*pages.start(), (*pages.end()).min(LAST_PAGE));
        let mut page = first;
        while page <= last {
            let (wants, has) = (tables.wants(page), self.pages[page]);
            if wants == has || (wants == NOTHING && has == ZEROS) {
                page += 1;
                continue;
            }
            let address = (page as u32) << PAGE_BITS;
            // the ones after it that go the same way go w/ it
            let run = |along: &dyn Fn(usize, u32, u32) -> bool| {
                (1..=last - page).take_while(|&i| along(i, tables.wants(page + i), self.pages[page + i])).count() + 1
            };
            if wants == NOTHING {
                let count = run(&|_, wants, has| wants == NOTHING && has != NOTHING);
                self.view.hide(address, count * PAGE_SIZE as usize);
                self.pages[page..page + count].fill(NOTHING);
                page += count;
            } else if wants / 2 == has / 2 {
                let count = run(&|_, next, had| next / 2 == had / 2 && next != had && next & SHUT == wants & SHUT);
                let len = count * PAGE_SIZE as usize;
                match wants & SHUT {
                    0 => self.view.open(address, len),
                    _ => self.view.close(address, len),
                }
                for page in &mut self.pages[page..page + count] {
                    *page ^= SHUT;
                }
                page += count;
            } else {
                let count = run(&|i, next, had| next / 4 == wants / 4 + i as u32 && next != NOTHING && next / 2 != had / 2);
                let offset = (wants / 4) as usize * PAGE_SIZE as usize;
                let shown = self.view.show(address, tables.object, offset, count * PAGE_SIZE as usize);
                assert!(shown, "the system won't show {count} pages at 0x{address:08X} to recompiled code");
                for (i, page) in self.pages[page..page + count].iter_mut().enumerate() {
                    *page = (wants / 4 + i as u32) * 4 + SHOWS;
                }
                // the ones that should be shut are next, open for now
                if (page..page + count).all(|page| self.pages[page] == tables.wants(page)) {
                    page += count;
                }
            }
        }
        for page in first.saturating_sub(1)..=last {
            self.writable[page] = tables.takes_stores(page) as u8;
        }
    }

    /// same for one page where only what the cpu writes changed
    pub fn update_writable(&mut self, tables: Tables, page: usize) {
        for page in page.saturating_sub(1)..=page {
            self.writable[page] = tables.takes_stores(page) as u8;
        }
    }

    /// zeros at a page w/ nothing mapped, the code touched it
    pub fn fill(&mut self, page: usize) {
        self.view.fill((page as u32) << PAGE_BITS);
        self.pages[page] = ZEROS;
    }

    /// forgets the zeros, whatever the code left there w/ them
    pub fn drop_zeros(&mut self) {
        for page in 0..PAGE_TABLE_ENTRIES {
            if self.pages[page] == ZEROS {
                self.view.hide((page as u32) << PAGE_BITS, PAGE_SIZE as usize);
                self.pages[page] = NOTHING;
            }
        }
    }

    /// opens a shut page whatever the tables say, till they change
    pub fn force_open(&mut self, page: usize) {
        if self.pages[page] >= SHOWS && self.pages[page] & SHUT != 0 {
            self.view.open((page as u32) << PAGE_BITS, PAGE_SIZE as usize);
            self.pages[page] ^= SHUT;
        }
    }

    /// the first page that isn't like the tables want it
    #[cfg(test)]
    pub fn astray(&self, tables: Tables) -> Option<usize> {
        (0..PAGE_TABLE_ENTRIES).find(|&page| {
            let (wants, has) = (tables.wants(page), self.pages[page]);
            (wants != has && (wants, has) != (NOTHING, ZEROS)) || self.writable[page] != tables.takes_stores(page) as u8
        })
    }
}
