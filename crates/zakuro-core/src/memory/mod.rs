//! virtual memory, the guest page table, and the [Bus] the cpu talks to

pub mod config;
pub mod physical;
mod shown;

use std::collections::{BTreeMap, HashMap};

use zakuro_common::memory_map::*;
use zakuro_common::VAddr;
use zakuro_cpu::Bus;

pub use physical::{MemoryRegion, PhysicalBlock, PhysicalMemory};
use shown::{Shown, Tables, LAST_PAGE};

bitflags::bitflags! {
    /// page permissions as svcQueryMemory reports them
    #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct Permission: u32 {
        const READ = 1;
        const WRITE = 2;
        const EXECUTE = 4;
    }
}

impl Permission {
    pub const RW: Permission = Permission::READ.union(Permission::WRITE);
    pub const RX: Permission = Permission::READ.union(Permission::EXECUTE);
}

/// MemoryState as the kernel reports it thru svcQueryMemory
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u32)]
pub enum MemoryState {
    Free = 0,
    Reserved = 1,
    Io = 2,
    Static = 3,
    Code = 4,
    Private = 5,
    Shared = 6,
    Continuous = 7,
    Aliased = 8,
    Alias = 9,
    AliasCode = 10,
    Locked = 11,
}

/// one contiguous virtual mapping
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Mapping {
    pub base: VAddr,
    pub size: u32,
    pub paddr: u32,
    pub permission: Permission,
    pub state: MemoryState,
}

/// what svcQueryMemory hands back
#[derive(Debug, Clone, Copy)]
pub struct MemoryInfo {
    pub base: VAddr,
    pub size: u32,
    pub permission: u32,
    pub state: u32,
}

pub struct Memory {
    pub phys: PhysicalMemory,

    /// host ptr per 4 KiB page, null when unmapped
    read_table: Vec<*mut u8>,
    write_table: Vec<*mut u8>,
    /// same for cpu reads (recompiled code reads it too) but null over pages the host GPU drew that guest memory doesn't have yet
    /// so a cpu read there asks first, see guard_cpu_reads
    cpu_read_table: Vec<*mut u8>,
    /// the bytes of those pages the GPU drew, start to end, apart and in order
    /// pages are shared, a buffer's first and last w/ whatever the title keeps next to it, which the cpu reads w/o waiting
    guards: BTreeMap<VAddr, VAddr>,
    /// same for cpu writes (recompiled code makes them too), null over pages the host GPU drew that guest memory doesn't have yet
    /// so the drawing hits memory b4 a cpu write there, see guard_cpu_writes
    cpu_write_table: Vec<*mut u8>,
    /// the bytes of those, as guards
    write_guards: BTreeMap<VAddr, VAddr>,
    /// both as recompiled code that takes a view sees them, once there's some
    shown: Option<Box<Shown>>,
    /// shut pages of it that opened for just one read (of what's next to the GPU's drawing) and how many times, since the last read guard
    peeked: zakuro_common::hash::IntMap<u32, u32>,
    /// how the GPU's drawing comes down for such a read or write while the cpu runs
    gpu_sync: Option<GpuSync>,

    /// mappings by base addr, for svcQueryMemory and unmapping
    mappings: BTreeMap<VAddr, Mapping>,

    /// accesses to unmapped addrs, deduped so one bad loop doesn't make a gigabyte of log
    faults: BTreeMap<VAddr, u32>,
    /// accesses to unmapped pages so far, all of them
    faulted: u64,

    /// while a loop's watched for changing nothing, what each byte the cpu wrote held b4 its first write, see crate::idle
    write_log: Option<Box<WriteLog>>,

    /// physical pages smth keeps a copy of (the textures the GPU decoded) by page number, each w/ the watch it's been unwritten since
    /// the cpu writes them the slow way thru any addr mapping them, and the first write of anything ends the watch, see watch_physical
    watched: zakuro_common::hash::IntMap<u32, u64>,
    /// watches so far
    watches: u64,
}

/// what the cpu's writes wrote over, byte by byte
#[derive(Default)]
struct WriteLog {
    old: HashMap<VAddr, u8>,
    /// it wrote more than we keep, too much for a polling loop
    overflowed: bool,
    /// every write kept however many, so all can be undone, for a loop turn run on the side, see crate::spin
    all: bool,
}

/// max bytes a write log keeps
const MOST_LOGGED: usize = 1024;

/// what writes back the host GPU's drawing over a range for a cpu read or write waiting on it
/// the system sets it to its GPU while the cpu runs, when nothing else holds the GPU
#[derive(Debug, Clone, Copy)]
pub struct GpuSync {
    pub gpu: *mut (),
    pub linear_base: u32,
    /// # Safety
    ///
    /// gpu must point at what the func takes it for, nothing else holds it while it runs
    pub sync: unsafe fn(gpu: *mut (), linear_base: u32, memory: &mut Memory, addr: VAddr, len: u32),
    /// same for a cpu write, which gets every buffer the GPU drew there written back, depth or color
    ///
    /// # Safety
    ///
    /// same as sync
    pub sync_write: unsafe fn(gpu: *mut (), linear_base: u32, memory: &mut Memory, addr: VAddr, len: u32),
}

// safe bc the page table ptrs all point into allocations owned by phys, which lives in the same struct and never reallocates
// nothing hands them out, and the GPU sync's only gets followed while the system that set it runs the cpu
unsafe impl Send for Memory {}

/// what a saved state keeps of the memory map, the memory's bytes aside
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MapState {
    mappings: Vec<Mapping>,
    /// each mapped page and the physical pages its reads and writes go to, NO_PAGE where they go nowhere
    pages: Vec<(u32, u32, u32)>,
    allocated: Vec<bool>,
    regions: [(u32, u32); 3],
}

/// a page reading or writing nothing
const NO_PAGE: u32 = u32::MAX;

/// a memory's page tables as the view follows them, w/ the view itself still free to change
macro_rules! tables {
    ($memory:ident) => {
        Tables {
            object: $memory.phys.object(),
            read: &$memory.read_table,
            write: &$memory.write_table,
            cpu_read: &$memory.cpu_read_table,
            cpu_write: &$memory.cpu_write_table,
        }
    };
}

impl Memory {
    /// the memory map as a saved state keeps it
    pub fn save_map(&self) -> MapState {
        let paddr = |pointer: *mut u8| if pointer.is_null() { NO_PAGE } else { self.phys.paddr_of(pointer).unwrap_or(NO_PAGE) };
        let pages = (0..PAGE_TABLE_ENTRIES)
            .filter(|&page| !self.read_table[page].is_null() || !self.write_table[page].is_null())
            .map(|page| (page as u32, paddr(self.read_table[page]), paddr(self.write_table[page])))
            .collect();
        let (allocated, regions) = self.phys.allocation();
        MapState { mappings: self.mappings.values().copied().collect(), pages, allocated, regions }
    }

    /// the memory map as a saved state had it, nothing the GPU drew held back from the cpu
    pub fn load_map(&mut self, state: MapState) -> Result<(), String> {
        let loaded = self.load_tables(state);
        self.peeked.clear();
        if let Some(shown) = &mut self.shown {
            shown.drop_zeros();
        }
        self.show(0..=LAST_PAGE);
        loaded
    }

    fn load_tables(&mut self, state: MapState) -> Result<(), String> {
        if !self.phys.set_allocation(state.allocated, state.regions) {
            return Err("the console's memory is not the size the state has".into());
        }
        for table in [&mut self.read_table, &mut self.write_table, &mut self.cpu_read_table, &mut self.cpu_write_table] {
            table.fill(std::ptr::null_mut());
        }
        self.guards.clear();
        self.write_guards.clear();
        self.watched.clear();
        self.gpu_sync = None;
        self.faults.clear();
        for (page, read, write) in state.pages {
            let page = page as usize;
            if page >= PAGE_TABLE_ENTRIES {
                return Err("a page of the state is past the memory map".into());
            }
            for (paddr, tables) in [(read, [0, 2]), (write, [1, 3])] {
                if paddr == NO_PAGE {
                    continue;
                }
                let Some(host) = self.phys.host_slice_mut(paddr, PAGE_SIZE) else {
                    return Err(format!("the state maps a page to 0x{paddr:08X}, where there is no memory"));
                };
                let pointer = host.as_mut_ptr();
                for table in tables {
                    [&mut self.read_table, &mut self.write_table, &mut self.cpu_read_table, &mut self.cpu_write_table][table][page] = pointer;
                }
            }
        }
        self.mappings = state.mappings.into_iter().map(|mapping| (mapping.base, mapping)).collect();
        Ok(())
    }

    pub fn new(new3ds: bool, app_bytes: u32) -> Memory {
        Memory {
            phys: PhysicalMemory::new(new3ds, app_bytes),
            read_table: vec![std::ptr::null_mut(); PAGE_TABLE_ENTRIES],
            write_table: vec![std::ptr::null_mut(); PAGE_TABLE_ENTRIES],
            cpu_read_table: vec![std::ptr::null_mut(); PAGE_TABLE_ENTRIES],
            guards: BTreeMap::new(),
            cpu_write_table: vec![std::ptr::null_mut(); PAGE_TABLE_ENTRIES],
            write_guards: BTreeMap::new(),
            shown: None,
            peeked: zakuro_common::hash::IntMap::default(),
            gpu_sync: None,
            mappings: BTreeMap::new(),
            faults: BTreeMap::new(),
            faulted: 0,
            write_log: None,
            watched: zakuro_common::hash::IntMap::default(),
            watches: 0,
        }
    }

    /// watches the physical pages under a range for writes from now on (the cpu's thru every addr mapping them)
    /// and gives what unchanged_physical takes to tell if one came since
    /// the GPU keeps decoded textures this way instead of rereading them every command list to see if they changed
    pub fn watch_physical(&mut self, paddr: u32, len: u32) -> u64 {
        self.watches += 1;
        let watch = self.watches;
        for page in physical_pages(paddr, len) {
            if let std::collections::hash_map::Entry::Vacant(entry) = self.watched.entry(page) {
                entry.insert(watch);
                for vaddr in aliases(&self.mappings, page) {
                    let index = (vaddr >> PAGE_BITS) as usize;
                    self.cpu_write_table[index] = std::ptr::null_mut();
                    if let Some(shown) = &mut self.shown {
                        shown.update_writable(tables!(self), index);
                    }
                }
            }
        }
        watch
    }

    /// did nothing write the physical pages under a range since watch_physical gave watch
    pub fn unchanged_physical(&self, paddr: u32, len: u32, watch: u64) -> bool {
        physical_pages(paddr, len).all(|page| self.watched.get(&page).is_some_and(|&since| since <= watch))
    }

    /// smth wrote the physical pages under a range, ending their watches
    pub(crate) fn wrote_physical(&mut self, paddr: u32, len: u32) {
        if self.watched.is_empty() {
            return;
        }
        for page in physical_pages(paddr, len) {
            if self.watched.remove(&page).is_some() {
                for vaddr in aliases(&self.mappings, page) {
                    let index = (vaddr >> PAGE_BITS) as usize;
                    if !guarded_page(&self.write_guards, index) {
                        self.cpu_write_table[index] = self.write_table[index];
                        if let Some(shown) = &mut self.shown {
                            shown.update_writable(tables!(self), index);
                        }
                    }
                }
            }
        }
    }

    /// smth wrote the page a virtual addr falls in
    fn wrote_page(&mut self, vaddr: VAddr) {
        if self.watched.is_empty() {
            return;
        }
        let pointer = self.write_table[(vaddr >> PAGE_BITS) as usize];
        if let Some(paddr) = (!pointer.is_null()).then(|| self.phys.paddr_of(pointer)).flatten() {
            self.wrote_physical(paddr, 1);
        }
    }

    /// is the physical page behind a virtual one watched
    fn watched_page(&self, index: usize) -> bool {
        let pointer = self.write_table[index];
        !self.watched.is_empty()
            && !pointer.is_null()
            && self.phys.paddr_of(pointer).is_some_and(|paddr| self.watched.contains_key(&(paddr >> PAGE_BITS)))
    }

    /// starts noting what the cpu's writes overwrite, forgetting what was noted b4
    pub(crate) fn log_writes(&mut self) {
        self.write_log = Some(Box::default());
    }

    pub(crate) fn stop_logging_writes(&mut self) {
        self.write_log = None;
    }

    /// starts noting what every cpu write overwrites however many, forgetting the old notes, see undo_writes
    pub(crate) fn log_all_writes(&mut self) {
        self.write_log = Some(Box::new(WriteLog { all: true, ..WriteLog::default() }));
    }

    /// are the cpu's writes being noted, for a watched loop or a turn run on the side
    pub(crate) fn logging_writes(&self) -> bool {
        self.write_log.is_some()
    }

    /// puts back what the cpu's writes since log_all_writes overwrote, the emulator's way, and keeps noting from there
    pub(crate) fn undo_writes(&mut self) {
        let Some(log) = self.write_log.take() else { return };
        for (&addr, &old) in &log.old {
            self.write_bytes(addr, &[old]);
        }
        self.log_all_writes();
    }

    /// bytes the cpu wrote since the log started, w/ what each held b4
    pub(crate) fn logged_old(&self) -> Vec<(VAddr, u8)> {
        self.write_log.as_ref().map_or_else(Vec::new, |log| log.old.iter().map(|(&addr, &old)| (addr, old)).collect())
    }

    /// did the cpu write anything since the log started
    #[inline]
    pub(crate) fn logged_any(&self) -> bool {
        self.write_log.as_ref().is_some_and(|log| !log.old.is_empty())
    }

    /// what the cpu overwrote at addr since the log started, if it did
    pub(crate) fn logged_old_at(&self, addr: VAddr) -> Option<u8> {
        self.write_log.as_ref().and_then(|log| log.old.get(&addr).copied())
    }

    /// accesses to unmapped pages so far
    pub(crate) fn faulted(&self) -> u64 {
        self.faulted
    }

    /// does every byte the cpu wrote since log_writes hold its old value again, except those in skip
    pub(crate) fn writes_undone(&mut self, skip: std::ops::Range<VAddr>) -> bool {
        let Some(log) = self.write_log.take() else { return false };
        let undone = !log.overflowed
            && log.old.iter().all(|(&addr, &old)| {
                let mut now = [0u8];
                skip.contains(&addr) || {
                    self.read_bytes(addr, &mut now);
                    now[0] == old
                }
            });
        self.write_log = Some(log);
        undone
    }

    /// notes what a cpu write is about to overwrite
    #[cold]
    fn note_write(&mut self, addr: VAddr, len: usize) {
        let mut old = [0u8; 4];
        self.read_bytes(addr, &mut old[..len]);
        let Some(log) = &mut self.write_log else { return };
        for (offset, byte) in old[..len].iter().enumerate() {
            if log.old.len() >= MOST_LOGGED && !log.all {
                log.overflowed = true;
                return;
            }
            log.old.entry(addr.wrapping_add(offset as u32)).or_insert(*byte);
        }
    }

    /// maps size bytes of physical memory at vaddr
    pub fn map(
        &mut self,
        vaddr: VAddr,
        paddr: u32,
        size: u32,
        permission: Permission,
        state: MemoryState,
    ) {
        // services hand out blocks sized to their contents not to a page, so round up instead of refusing
        let vaddr = vaddr & !PAGE_MASK;
        let size = (size + PAGE_MASK) & !PAGE_MASK;

        for page in 0..size / PAGE_SIZE {
            let page_vaddr = vaddr + page * PAGE_SIZE;
            let page_paddr = paddr + page * PAGE_SIZE;
            let Some(host) = self.phys.host_slice_mut(page_paddr, PAGE_SIZE) else {
                log::error!("map: no physical memory at 0x{page_paddr:08X}");
                continue;
            };
            let ptr = host.as_mut_ptr();
            let index = (page_vaddr >> PAGE_BITS) as usize;
            if permission.contains(Permission::READ) {
                self.read_table[index] = ptr;
                if !guarded_page(&self.guards, index) {
                    self.cpu_read_table[index] = ptr;
                }
            }
            if permission.contains(Permission::WRITE) {
                self.write_table[index] = ptr;
                if !guarded_page(&self.write_guards, index) && !self.watched.contains_key(&(page_paddr >> PAGE_BITS)) {
                    self.cpu_write_table[index] = ptr;
                }
            }
        }
        self.show_range(vaddr, size);

        self.mappings.insert(
            vaddr,
            Mapping {
                base: vaddr,
                size,
                paddr,
                permission,
                state,
            },
        );
    }

    /// maps the physical pages behind source at destination too, so both addrs name the same memory
    pub fn mirror(&mut self, destination: VAddr, source: VAddr, size: u32) -> bool {
        let size = (size + PAGE_MASK) & !PAGE_MASK;
        let mut done = 0;
        while done < size {
            let from = source + done;
            let Some(mapping) = self.mapping_at(from).copied() else {
                log::warn!("mirror: source 0x{from:08X} is not mapped");
                return false;
            };
            let offset = from - mapping.base;
            let chunk = (mapping.size - offset).min(size - done);
            self.map(
                destination + done,
                mapping.paddr + offset,
                chunk,
                mapping.permission | Permission::RW,
                MemoryState::Alias,
            );
            done += chunk;
        }
        true
    }

    pub fn unmap(&mut self, vaddr: VAddr, size: u32) {
        for page in 0..size / PAGE_SIZE {
            let index = ((vaddr + page * PAGE_SIZE) >> PAGE_BITS) as usize;
            self.read_table[index] = std::ptr::null_mut();
            self.write_table[index] = std::ptr::null_mut();
            self.cpu_read_table[index] = std::ptr::null_mut();
            self.cpu_write_table[index] = std::ptr::null_mut();
        }
        self.show_range(vaddr, size);
        // a mapping the range only partly covers keeps the rest at the pages behind it, so freeing them later frees the right ones
        let end = vaddr as u64 + size as u64;
        let touched: Vec<Mapping> = self
            .mappings
            .values()
            .filter(|m| (m.base as u64) < end && (vaddr as u64) < m.base as u64 + m.size as u64)
            .copied()
            .collect();
        for m in touched {
            self.mappings.remove(&m.base);
            if m.base < vaddr {
                self.mappings.insert(m.base, Mapping { size: vaddr - m.base, ..m });
            }
            let m_end = m.base as u64 + m.size as u64;
            if m_end > end {
                let base = end as u32;
                self.mappings.insert(
                    base,
                    Mapping { base, size: (m_end - end) as u32, paddr: m.paddr + (base - m.base), ..m },
                );
            }
        }
    }

    pub fn mapping_at(&self, vaddr: VAddr) -> Option<&Mapping> {
        self.mappings
            .range(..=vaddr)
            .next_back()
            .map(|(_, m)| m)
            .filter(|m| vaddr < m.base.wrapping_add(m.size))
    }

    /// svcQueryMemory, describes the mapping holding vaddr or the free gap it sits in
    pub fn query(&self, vaddr: VAddr) -> MemoryInfo {
        if let Some(m) = self.mapping_at(vaddr) {
            return MemoryInfo {
                base: m.base,
                size: m.size,
                permission: m.permission.bits(),
                state: m.state as u32,
            };
        }

        // report the free gap between the mappings around it, what allocators walking the address space expect
        let start = self
            .mappings
            .range(..=vaddr)
            .next_back()
            .map(|(_, m)| m.base.wrapping_add(m.size))
            .unwrap_or(0);
        let end = self
            .mappings
            .range(vaddr..)
            .next()
            .map(|(&base, _)| base)
            .unwrap_or(0xFFFF_F000);

        MemoryInfo {
            base: start,
            size: end.wrapping_sub(start),
            permission: 0,
            state: MemoryState::Free as u32,
        }
    }

    pub fn mappings(&self) -> impl Iterator<Item = &Mapping> {
        self.mappings.values()
    }

    /// writes a word to any mapped page whatever its permissions say
    pub fn write32_privileged(&mut self, vaddr: VAddr, value: u32) -> bool {
        for address in [vaddr, vaddr.wrapping_add(3)] {
            let pointer = self.read_table[(address >> PAGE_BITS) as usize];
            if let Some(paddr) = (!pointer.is_null()).then(|| self.phys.paddr_of(pointer)).flatten() {
                self.wrote_physical(paddr, 1);
            }
        }
        let offset = (vaddr & PAGE_MASK) as usize;
        if offset > PAGE_SIZE as usize - 4 {
            // straddles a page, fall back to the byte path which resolves each page on its own
            let bytes = value.to_le_bytes();
            for (i, byte) in bytes.iter().enumerate() {
                let address = vaddr.wrapping_add(i as u32);
                let ptr = self.read_table[(address >> PAGE_BITS) as usize];
                if ptr.is_null() {
                    return false;
                }
                // safe bc a non null entry points at a live PAGE_SIZE slice
                unsafe { *ptr.add((address & PAGE_MASK) as usize) = *byte };
            }
            return true;
        }

        let ptr = self.read_table[(vaddr >> PAGE_BITS) as usize];
        if ptr.is_null() {
            return false;
        }
        // safe, same as above and the offset is inside the page
        unsafe {
            std::ptr::copy_nonoverlapping(value.to_le_bytes().as_ptr(), ptr.add(offset), 4);
        }
        true
    }

    /// can instrs be fetched from vaddr
    pub fn is_executable(&self, vaddr: VAddr) -> bool {
        !self.read_table[(vaddr >> PAGE_BITS) as usize].is_null()
    }

    /// is every page in the range mapped and readable
    pub fn is_readable(&self, vaddr: VAddr, size: u32) -> bool {
        (0..size.div_ceil(PAGE_SIZE)).all(|page| {
            let index = ((vaddr.wrapping_add(page * PAGE_SIZE)) >> PAGE_BITS) as usize;
            !self.read_table[index].is_null()
        })
    }

    /// is every page in the range mapped and writable
    pub fn is_writable(&self, vaddr: VAddr, size: u32) -> bool {
        (0..size.div_ceil(PAGE_SIZE)).all(|page| {
            let index = ((vaddr.wrapping_add(page * PAGE_SIZE)) >> PAGE_BITS) as usize;
            !self.write_table[index].is_null()
        })
    }

    // bulk access

    /// copies a block of guest memory out page by page so it can straddle mappings, unmapped pages read as zero
    pub fn read_bytes(&mut self, vaddr: VAddr, out: &mut [u8]) {
        let mut done = 0usize;
        while done < out.len() {
            let addr = vaddr.wrapping_add(done as u32);
            let offset = (addr & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE as usize - offset).min(out.len() - done);
            match self.page_read(addr) {
                Some(page) => out[done..done + chunk]
                    .copy_from_slice(&page[offset..offset + chunk]),
                None => {
                    self.note_fault(addr);
                    out[done..done + chunk].fill(0);
                }
            }
            done += chunk;
        }
    }

    pub fn write_bytes(&mut self, vaddr: VAddr, data: &[u8]) {
        let mut done = 0usize;
        while done < data.len() {
            let addr = vaddr.wrapping_add(done as u32);
            let offset = (addr & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE as usize - offset).min(data.len() - done);
            match self.page_write(addr) {
                Some(page) => {
                    page[offset..offset + chunk].copy_from_slice(&data[done..done + chunk]);
                    self.wrote_page(addr);
                }
                None => self.note_fault(addr),
            }
            done += chunk;
        }
    }

    /// writes straight to physical memory, skipping the page table and its permissions
    pub fn write_physical(&mut self, paddr: u32, data: &[u8]) -> bool {
        self.wrote_physical(paddr, data.len() as u32);
        match self.phys.host_slice_mut(paddr, data.len() as u32) {
            Some(slice) => {
                slice.copy_from_slice(data);
                true
            }
            None => {
                log::error!(
                    "write of {} bytes to unbacked physical address 0x{paddr:08X}",
                    data.len()
                );
                false
            }
        }
    }

    /// reads straight from physical memory, zeroes where nothing backs it
    pub fn read_physical(&mut self, paddr: u32, out: &mut [u8]) -> bool {
        match self.phys.host_slice_mut(paddr, out.len() as u32) {
            Some(slice) => {
                out.copy_from_slice(slice);
                true
            }
            None => {
                out.fill(0);
                false
            }
        }
    }

    /// zeroes a physical range, for BSS and fresh pages
    pub fn zero_physical(&mut self, paddr: u32, size: u32) -> bool {
        self.wrote_physical(paddr, size);
        match self.phys.host_slice_mut(paddr, size) {
            Some(slice) => {
                slice.fill(0);
                true
            }
            None => {
                log::error!("zeroing unbacked physical address 0x{paddr:08X}");
                false
            }
        }
    }

    /// reads a NUL terminated ASCII string, capped so a corrupt ptr can't make us read forever
    pub fn read_cstring(&mut self, vaddr: VAddr, max: usize) -> String {
        let mut bytes = Vec::new();
        for i in 0..max {
            let b = self.read8(vaddr.wrapping_add(i as u32));
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[inline(always)]
    fn page_read(&self, addr: VAddr) -> Option<&[u8]> {
        let ptr = self.read_table[(addr >> PAGE_BITS) as usize];
        if ptr.is_null() {
            return None;
        }
        // safe bc map installed every non null entry from a live slice of phys exactly PAGE_SIZE long
        Some(unsafe { std::slice::from_raw_parts(ptr, PAGE_SIZE as usize) })
    }

    #[inline(always)]
    fn page_write(&mut self, addr: VAddr) -> Option<&mut [u8]> {
        let ptr = self.write_table[(addr >> PAGE_BITS) as usize];
        if ptr.is_null() {
            return None;
        }
        // safe, same as above and &mut self means no other borrow is live
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, PAGE_SIZE as usize) })
    }

    /// the read and write page tables (host ptr per 4 KiB page or null) for code reading memory w/o the bus,
    /// the cpu's ones, for recompiled code
    pub fn page_tables(&self) -> (*const *mut u8, *const *mut u8) {
        (self.cpu_read_table.as_ptr(), self.cpu_write_table.as_ptr())
    }

    /// the host GPU drew over a range, guest memory only gets it when asked, so cpu reads there ask first
    /// games read what the GPU drew, Ocarina of Time 3D reads the depth where the sun is to decide on its lens flare
    /// the rest of a page the range shares gets read the slow way while guarded, w/o asking
    pub fn guard_cpu_reads(&mut self, vaddr: VAddr, len: u32) {
        add_guard(&mut self.guards, &mut self.cpu_read_table, vaddr, len);
        self.peeked.clear();
        self.show_range(vaddr, len);
    }

    /// the host GPU drew over a range, guest memory only gets it when asked, so cpu writes there get it written back first
    /// on the console the drawing hit memory at once and a title can put smth else where a finished buffer was
    /// Tomodachi Life puts its objects there, the late writeback would have trashed them
    pub fn guard_cpu_writes(&mut self, vaddr: VAddr, len: u32) {
        add_guard(&mut self.write_guards, &mut self.cpu_write_table, vaddr, len);
        self.show_range(vaddr, len);
    }

    /// how the cpu's reads of what the GPU drew come down from now on
    ///
    /// # Safety
    ///
    /// sync.gpu must stay what sync.sync and sync.sync_write take it for, and nothing else may hold it
    /// till clear_gpu_sync, cpu reads and writes follow it
    pub unsafe fn set_gpu_sync(&mut self, sync: GpuSync) {
        self.gpu_sync = Some(sync);
    }

    /// the cpu stopped running, its reads and writes where the GPU drew see memory as is
    pub fn clear_gpu_sync(&mut self) {
        self.gpu_sync = None;
    }

    /// the page a cpu read of len bytes falls in, after what the GPU drew there came down
    #[inline(always)]
    fn cpu_page_read(&mut self, addr: VAddr, len: u32) -> Option<&[u8]> {
        let ptr = self.cpu_read_table[(addr >> PAGE_BITS) as usize];
        if ptr.is_null() {
            return self.cpu_page_read_guarded(addr, len);
        }
        // safe like page_read, the cpu's table holds the same ptrs
        Some(unsafe { std::slice::from_raw_parts(ptr, PAGE_SIZE as usize) })
    }

    #[cold]
    fn cpu_page_read_guarded(&mut self, addr: VAddr, len: u32) -> Option<&[u8]> {
        self.unguard(addr, len);
        self.page_read(addr)
    }

    /// has the GPU write back what it drew where a cpu read lands, the whole of each guarded range there
    /// and lets the cpu read pages w/ no guards left, w/o a sync (outside the cpu) they stay guarded
    fn unguard(&mut self, addr: VAddr, len: u32) {
        let Some(sync) = self.gpu_sync else { return };
        for (from, to) in take_guards(&mut self.guards, addr, len) {
            // safe bc the system set it while it runs the cpu, the only thing reading thru this
            recomp_abi::fpu::normally(|| unsafe { (sync.sync)(sync.gpu, sync.linear_base, self, from, to - from) });
            for index in (from >> PAGE_BITS) as usize..=((to - 1) >> PAGE_BITS) as usize {
                if !guarded_page(&self.guards, index) {
                    self.cpu_read_table[index] = self.read_table[index];
                }
            }
            self.show_range(from, to - from);
        }
    }

    /// recompiled code is reading a page shut in its view (or w/ nothing mapped there), at addr
    /// after this it can, or just this once when that's the answer (once says if it may be), see recomp_abi::view::Fault
    pub fn let_code_read(&mut self, addr: VAddr, once: bool) -> bool {
        /// max bytes one of its reads takes, a vector reg's
        const REACH: u32 = 32;
        /// reads next to what the GPU drew that go w/o it, on each page, past them getting it costs less
        const PEEKS: u32 = 64;
        let index = (addr >> PAGE_BITS) as usize;
        if self.read_table[index].is_null() {
            self.note_fault(addr);
            if let Some(shown) = &mut self.shown {
                shown.fill(index);
            }
            return false;
        }
        self.unguard(addr, REACH.min(PAGE_SIZE - (addr & PAGE_MASK)));
        if !self.cpu_read_table[index].is_null() {
            return false;
        }
        // smth else on the page is still guarded
        let peeks = self.peeked.entry(index as u32).or_insert(0);
        if once && *peeks < PEEKS {
            *peeks += 1;
            return true;
        }
        self.unguard(addr & !PAGE_MASK, PAGE_SIZE);
        if self.cpu_read_table[index].is_null() {
            // no GPU to ask, memory as is
            if let Some(shown) = &mut self.shown {
                shown.force_open(index);
            }
        }
        false
    }

    /// where recompiled code that takes a view finds memory, made the first time (see recomp_abi::Context's view and writable)
    /// it stays put, none when this computer can't
    pub fn view(&mut self) -> Option<(*mut u8, *const u8)> {
        if self.shown.is_none() {
            self.shown = Some(Box::new(Shown::new()?));
            self.show(0..=LAST_PAGE);
        }
        self.shown.as_ref().map(|shown| shown.pointers())
    }

    /// has the view follow the page tables, which changed over some pages
    #[inline]
    fn show(&mut self, pages: std::ops::RangeInclusive<usize>) {
        if let Some(shown) = &mut self.shown {
            shown.update(tables!(self), pages);
        }
    }

    /// same over some bytes
    #[inline]
    fn show_range(&mut self, vaddr: VAddr, len: u32) {
        if len > 0 {
            self.show((vaddr >> PAGE_BITS) as usize..=(vaddr.saturating_add(len - 1) >> PAGE_BITS) as usize);
        }
    }

    /// the page a cpu write of len bytes falls in, after what the GPU drew there came down
    #[inline(always)]
    fn cpu_page_write(&mut self, addr: VAddr, len: u32) -> Option<&mut [u8]> {
        let ptr = self.cpu_write_table[(addr >> PAGE_BITS) as usize];
        if ptr.is_null() {
            return self.cpu_page_write_guarded(addr, len);
        }
        // safe like page_write, the cpu's table holds the same ptrs
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, PAGE_SIZE as usize) })
    }

    #[cold]
    fn cpu_page_write_guarded(&mut self, addr: VAddr, len: u32) -> Option<&mut [u8]> {
        self.wrote_page(addr);
        self.unguard_writes(addr, len);
        self.page_write(addr)
    }

    /// has the GPU write back what it drew where a cpu write lands, like unguard does for reads, b4 the write hits
    fn unguard_writes(&mut self, addr: VAddr, len: u32) {
        let Some(sync) = self.gpu_sync else { return };
        for (from, to) in take_guards(&mut self.write_guards, addr, len) {
            // safe, same as in unguard
            recomp_abi::fpu::normally(|| unsafe { (sync.sync_write)(sync.gpu, sync.linear_base, self, from, to - from) });
            for index in (from >> PAGE_BITS) as usize..=((to - 1) >> PAGE_BITS) as usize {
                if !guarded_page(&self.write_guards, index) && !self.watched_page(index) {
                    self.cpu_write_table[index] = self.write_table[index];
                }
            }
            self.show_range(from, to - from);
        }
    }

    /// the word at addr when a cpu read there would just read it, word on one page w/ no guard
    pub fn plain_read32(&self, addr: VAddr) -> Option<u32> {
        let offset = (addr & PAGE_MASK) as usize;
        let ptr = self.cpu_read_table[(addr >> PAGE_BITS) as usize];
        if offset > PAGE_SIZE as usize - 4 || ptr.is_null() {
            return None;
        }
        // safe like cpu_page_read, a non null entry is a whole page
        let page = unsafe { std::slice::from_raw_parts(ptr, PAGE_SIZE as usize) };
        Some(u32::from_le_bytes([page[offset], page[offset + 1], page[offset + 2], page[offset + 3]]))
    }

    /// a word of guest memory as anything but the cpu reads it, GPU drawing or not
    pub fn peek32(&mut self, addr: VAddr) -> u32 {
        let mut buf = [0u8; 4];
        self.read_bytes(addr, &mut buf);
        u32::from_le_bytes(buf)
    }

    fn note_fault(&mut self, addr: VAddr) {
        self.faulted += 1;
        let page = addr & !PAGE_MASK;
        let count = self.faults.entry(page).or_insert(0);
        *count += 1;
        if *count == 1 {
            log::warn!("access to unmapped guest address 0x{addr:08X}");
        }
    }

    /// unmapped pages touched so far, for the diagnostics overlay
    pub fn fault_summary(&self) -> Vec<(VAddr, u32)> {
        self.faults.iter().map(|(&a, &c)| (a, c)).collect()
    }
}

// the cpu facing bus

/// adds a range to the guarded ones (one range out of those it overlaps) and pulls its pages from the cpu's table
/// buffers packed end to end stay apart, touching one doesn't write back the other
fn add_guard(guards: &mut BTreeMap<VAddr, VAddr>, table: &mut [*mut u8], vaddr: VAddr, len: u32) {
    let (mut start, mut end) = (vaddr, vaddr.saturating_add(len));
    if start >= end {
        return;
    }
    let joined: Vec<(VAddr, VAddr)> =
        guards.range(..end).rev().take_while(|(_, &to)| to > start).map(|(&from, &to)| (from, to)).collect();
    for (from, to) in joined {
        guards.remove(&from);
        (start, end) = (start.min(from), end.max(to));
    }
    guards.insert(start, end);
    let pages = (vaddr >> PAGE_BITS) as usize..=((vaddr.saturating_add(len - 1)) >> PAGE_BITS) as usize;
    table[pages].fill(std::ptr::null_mut());
}

/// physical page numbers a range covers
fn physical_pages(paddr: u32, len: u32) -> std::ops::RangeInclusive<u32> {
    (paddr >> PAGE_BITS)..=(paddr.saturating_add(len.max(1) - 1) >> PAGE_BITS)
}

/// virtual addrs of a physical page, one per mapping of it
fn aliases(mappings: &BTreeMap<VAddr, Mapping>, page: u32) -> impl Iterator<Item = VAddr> + '_ {
    let paddr = page << PAGE_BITS;
    mappings
        .values()
        .filter(move |mapping| paddr.wrapping_sub(mapping.paddr) < mapping.size)
        .map(move |mapping| mapping.base + (paddr - mapping.paddr))
}

/// is any of a page still guarded
fn guarded_page(guards: &BTreeMap<VAddr, VAddr>, index: usize) -> bool {
    let start = (index as u32) << PAGE_BITS;
    let end = start.wrapping_add(PAGE_SIZE);
    // the ranges are apart, only the last one starting b4 the page's end can reach into it
    guards.range(..end).next_back().is_some_and(|(_, &to)| to > start)
}

/// the guarded ranges an access of len bytes at addr lands in, unguarded now
fn take_guards(guards: &mut BTreeMap<VAddr, VAddr>, addr: VAddr, len: u32) -> Vec<(VAddr, VAddr)> {
    let end = addr.saturating_add(len.max(1));
    let hit: Vec<(VAddr, VAddr)> =
        guards.range(..end).rev().take_while(|(_, &to)| to > addr).map(|(&from, &to)| (from, to)).collect();
    for (from, _) in &hit {
        guards.remove(from);
    }
    hit
}

impl Bus for Memory {
    #[inline(always)]
    fn read8(&mut self, addr: u32) -> u8 {
        match self.cpu_page_read(addr, 1) {
            Some(page) => page[(addr & PAGE_MASK) as usize],
            None => {
                self.note_fault(addr);
                0
            }
        }
    }

    #[inline(always)]
    fn read16(&mut self, addr: u32) -> u16 {
        let offset = (addr & PAGE_MASK) as usize;
        if offset <= PAGE_SIZE as usize - 2 {
            match self.cpu_page_read(addr, 2) {
                Some(page) => u16::from_le_bytes([page[offset], page[offset + 1]]),
                None => {
                    self.note_fault(addr);
                    0
                }
            }
        } else {
            // straddles a page boundary
            self.unguard(addr, 2);
            let mut buf = [0u8; 2];
            self.read_bytes(addr, &mut buf);
            u16::from_le_bytes(buf)
        }
    }

    #[inline(always)]
    fn read32(&mut self, addr: u32) -> u32 {
        let offset = (addr & PAGE_MASK) as usize;
        if offset <= PAGE_SIZE as usize - 4 {
            match self.cpu_page_read(addr, 4) {
                Some(page) => u32::from_le_bytes([
                    page[offset],
                    page[offset + 1],
                    page[offset + 2],
                    page[offset + 3],
                ]),
                None => {
                    self.note_fault(addr);
                    0
                }
            }
        } else {
            self.unguard(addr, 4);
            let mut buf = [0u8; 4];
            self.read_bytes(addr, &mut buf);
            u32::from_le_bytes(buf)
        }
    }

    #[inline(always)]
    fn write8(&mut self, addr: u32, value: u8) {
        if self.write_log.is_some() {
            self.note_write(addr, 1);
        }
        match self.cpu_page_write(addr, 1) {
            Some(page) => page[(addr & PAGE_MASK) as usize] = value,
            None => self.note_fault(addr),
        }
    }

    #[inline(always)]
    fn write16(&mut self, addr: u32, value: u16) {
        if self.write_log.is_some() {
            self.note_write(addr, 2);
        }
        let offset = (addr & PAGE_MASK) as usize;
        if offset <= PAGE_SIZE as usize - 2 {
            match self.cpu_page_write(addr, 2) {
                Some(page) => page[offset..offset + 2].copy_from_slice(&value.to_le_bytes()),
                None => self.note_fault(addr),
            }
        } else {
            self.unguard_writes(addr, 2);
            self.write_bytes(addr, &value.to_le_bytes());
        }
    }

    #[inline(always)]
    fn write32(&mut self, addr: u32, value: u32) {
        if self.write_log.is_some() {
            self.note_write(addr, 4);
        }
        let offset = (addr & PAGE_MASK) as usize;
        if offset <= PAGE_SIZE as usize - 4 {
            match self.cpu_page_write(addr, 4) {
                Some(page) => page[offset..offset + 4].copy_from_slice(&value.to_le_bytes()),
                None => self.note_fault(addr),
            }
        } else {
            self.unguard_writes(addr, 4);
            self.write_bytes(addr, &value.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a GPU that writes back 0xAB over what it's asked for, counting
    struct Drawn {
        asked: u32,
    }

    unsafe fn write_back(gpu: *mut (), _linear_base: u32, memory: &mut Memory, addr: VAddr, len: u32) {
        let drawn = unsafe { &mut *(gpu as *mut Drawn) };
        drawn.asked += 1;
        memory.write_bytes(addr, &vec![0xAB; len as usize]);
    }

    /// a cpu read where the GPU drew gets it written back first, once for the whole guarded range
    /// while the emu's own reads and the cpu's w/ no GPU to ask see memory as is
    #[test]
    fn the_cpu_reads_what_the_gpu_drew() {
        let mut memory = Memory::new(false, 0x0400_0000);
        let block = memory.phys.allocate(MemoryRegion::Application, 0x3000).unwrap();
        memory.map(0x1F00_0000, block.addr, 0x3000, Permission::RW, MemoryState::Private);
        memory.guard_cpu_reads(0x1F00_1000, 0x2000);
        assert_eq!(memory.read32(0x1F00_1000), 0);

        let mut drawn = Drawn { asked: 0 };
        let gpu = &mut drawn as *mut Drawn as *mut ();
        // safe bc drawn outlives the reads below, the only users
        unsafe { memory.set_gpu_sync(GpuSync { gpu, linear_base: 0, sync: write_back, sync_write: write_back }) };
        let mut bytes = [0u8; 4];
        memory.read_bytes(0x1F00_1000, &mut bytes);
        assert_eq!(bytes, [0; 4]);
        assert_eq!(memory.read32(0x1F00_0000), 0);
        assert_eq!(drawn.asked, 0);

        assert_eq!(memory.read32(0x1F00_2004), 0xABAB_ABAB);
        assert_eq!(memory.read8(0x1F00_1000), 0xAB);
        assert_eq!(drawn.asked, 1);
        // till the GPU draws there again
        memory.guard_cpu_reads(0x1F00_1000, 4);
        assert_eq!(memory.read16(0x1F00_1002), 0xABAB);
        assert_eq!(drawn.asked, 2);
        // a page the GPU drew only part of, the title keeping its own stuff next to it, the cpu reads that w/o waiting
        memory.write32(0x1F00_2000, 0x1234_5678);
        memory.guard_cpu_reads(0x1F00_2800, 0x100);
        assert_eq!(memory.read32(0x1F00_2000), 0x1234_5678);
        assert_eq!(drawn.asked, 2);
        assert_eq!(memory.read32(0x1F00_28FC), 0xABAB_ABAB);
        assert_eq!(drawn.asked, 3);
        // a read starting b4 a range and ending in it asks too
        memory.guard_cpu_reads(0x1F00_2808, 0x10);
        assert_eq!(memory.read32(0x1F00_2806), 0xABAB_ABAB);
        assert_eq!(drawn.asked, 4);
        // end to end buffers stay apart
        memory.guard_cpu_reads(0x1F00_1000, 0x800);
        memory.guard_cpu_reads(0x1F00_1800, 0x800);
        memory.read32(0x1F00_1C00);
        assert_eq!(drawn.asked, 5);
        assert_eq!(memory.guards.len(), 1);
        // and mapping a page again keeps what's guarded on it
        memory.map(0x1F00_1000, block.addr + 0x1000, 0x1000, Permission::RW, MemoryState::Private);
        memory.read32(0x1F00_1000);
        assert_eq!(drawn.asked, 6);
        memory.clear_gpu_sync();
    }

    /// a cpu write where the GPU drew gets the drawing written back first, once for the whole guarded range
    /// so the write lands on top, reads and writes elsewhere go on as is
    #[test]
    fn the_cpu_writes_over_what_the_gpu_drew() {
        let mut memory = Memory::new(false, 0x0400_0000);
        let block = memory.phys.allocate(MemoryRegion::Application, 0x3000).unwrap();
        memory.map(0x1F00_0000, block.addr, 0x3000, Permission::RW, MemoryState::Private);
        memory.guard_cpu_writes(0x1F00_1000, 0x2000);

        let mut drawn = Drawn { asked: 0 };
        let gpu = &mut drawn as *mut Drawn as *mut ();
        // safe bc drawn outlives the writes below, the only users
        unsafe { memory.set_gpu_sync(GpuSync { gpu, linear_base: 0, sync: write_back, sync_write: write_back }) };
        assert_eq!(memory.read32(0x1F00_1000), 0);
        memory.write32(0x1F00_0FFC, 1);
        assert_eq!(drawn.asked, 0);

        memory.write8(0x1F00_1004, 0x12);
        assert_eq!(drawn.asked, 1);
        assert_eq!(memory.read32(0x1F00_1004), 0xABAB_AB12);
        memory.write16(0x1F00_2FFE, 0x3456);
        assert_eq!(drawn.asked, 1);
        assert_eq!(memory.read32(0x1F00_2FFC), 0x3456_ABAB);
        // a write from the page b4 reaching into a range asks too
        memory.guard_cpu_writes(0x1F00_1000, 0x10);
        memory.write32(0x1F00_0FFE, 0x7788_9900);
        assert_eq!(drawn.asked, 2);
        assert_eq!(memory.read32(0x1F00_1000), 0xABAB_7788);
        // and a remapped page keeps it
        memory.guard_cpu_writes(0x1F00_2000, 4);
        memory.map(0x1F00_2000, block.addr + 0x2000, 0x1000, Permission::RW, MemoryState::Private);
        memory.write8(0x1F00_2000, 0);
        assert_eq!(drawn.asked, 3);
        assert_eq!(memory.read32(0x1F00_2000), 0xABAB_AB00);
        memory.clear_gpu_sync();
    }

    /// a watched range stays unchanged till smth writes it
    /// the cpu thru any addr mapping it (incl mappings made after the watch), a service, or a physical write
    /// writes next to it leave it alone, and the cpu writes the pages fast again after
    #[test]
    fn a_watch_ends_at_any_write_over_it() {
        let mut memory = Memory::new(false, 0x0400_0000);
        let block = memory.phys.allocate(MemoryRegion::Application, 0x3000).unwrap();
        memory.map(0x1400_0000, block.addr, 0x3000, Permission::RW, MemoryState::Private);
        memory.map(0x0800_0000, block.addr, 0x3000, Permission::RW, MemoryState::Alias);
        let texture = (block.addr + 0x1000, 0x1000);
        let writes: [(&str, fn(&mut Memory, u32)); 6] = [
            ("the CPU", |memory, _| memory.write32(0x1400_1010, 1)),
            ("the CPU through an alias", |memory, _| memory.write8(0x0800_1FFF, 1)),
            ("a service", |memory, _| memory.write_bytes(0x1400_0FFE, &[1, 2, 3])),
            ("physical memory", |memory, paddr| _ = memory.write_physical(paddr + 0x1800, &[1])),
            ("zeroing", |memory, paddr| _ = memory.zero_physical(paddr + 0x1000, 4)),
            ("the CPU through a later mapping", |memory, _| {
                memory.mirror(0x0900_0000, 0x1400_0000, 0x3000);
                memory.write16(0x0900_1002, 1);
            }),
        ];
        for (what, write) in writes {
            let watch = memory.watch_physical(texture.0, texture.1);
            // next to it
            memory.write32(0x1400_0000, 1);
            memory.write32(0x1400_2000, 1);
            assert!(memory.unchanged_physical(texture.0, texture.1, watch), "{what}: a write beside it");
            write(&mut memory, block.addr);
            assert!(!memory.unchanged_physical(texture.0, texture.1, watch), "{what}");
            assert!(!memory.cpu_write_table[0x14001].is_null(), "{what}: the CPU writes the page fast again");
        }
    }

    /// recompiled code reading the words at some addrs thru its view, w/ its faults going where Zakuro has them
    fn code_reads(memory: &mut Memory, addresses: &[u32]) -> Vec<u32> {
        struct Reads<'a> {
            memory: *mut Memory,
            addresses: &'a [u32],
            read: Vec<u32>,
        }

        unsafe extern "C" fn code(ctx: *mut recomp_abi::Context) -> u32 {
            // safe bc user is the Reads below, and what the view has shut faults
            unsafe {
                let reads = &mut *((*ctx).user as *mut Reads);
                for &address in reads.addresses {
                    let word = ((*ctx).view.add(address as usize) as *const u32).read_unaligned();
                    reads.read.push(std::hint::black_box(word));
                }
            }
            0
        }

        unsafe fn fault(user: *mut std::ffi::c_void, address: u32, once: bool) -> bool {
            // safe, same, the code's stopped at the read
            unsafe { (*(*(user as *mut Reads)).memory).let_code_read(address, once) }
        }

        let (view, writable) = memory.view().unwrap();
        let mut reads = Reads { memory, addresses, read: Vec::new() };
        // safe bc zeros and nulls are fine, the code looks at view and user
        let mut ctx: recomp_abi::Context = unsafe { std::mem::zeroed() };
        let user = &raw mut reads as *mut std::ffi::c_void;
        (ctx.view, ctx.writable, ctx.user) = (view, writable, user);
        // safe, same as in code and fault
        unsafe { recomp_abi::view::run(code, &mut ctx, view, fault, user) };
        reads.read
    }

    /// recompiled code's reads thru its view get what the GPU drew, and don't bother it for what's next to that
    #[test]
    fn recompiled_code_reads_what_the_gpu_drew() {
        if !recomp_abi::view::works() {
            return;
        }
        let mut memory = Memory::new(false, 0x0400_0000);
        let block = memory.phys.allocate(MemoryRegion::Application, 0x3000).unwrap();
        memory.view().unwrap();
        memory.map(0x1F00_0000, block.addr, 0x3000, Permission::RW, MemoryState::Private);
        memory.write32(0x1F00_1FF0, 0x1234_5678);
        memory.guard_cpu_reads(0x1F00_1000, 0x800);
        // no GPU to ask yet
        assert_eq!(code_reads(&mut memory, &[0x1F00_1000, 0x1F00_1FF0]), [0, 0x1234_5678]);
        memory.guard_cpu_reads(0x1F00_1000, 0x800);

        let mut drawn = Drawn { asked: 0 };
        let gpu = &mut drawn as *mut Drawn as *mut ();
        // safe bc drawn outlives the reads below, the only users
        unsafe { memory.set_gpu_sync(GpuSync { gpu, linear_base: 0, sync: write_back, sync_write: write_back }) };
        let once = cfg!(target_arch = "x86_64");
        assert_eq!(code_reads(&mut memory, &[0x1F00_0000, 0x1F00_1FF0, 0x1F00_1FF0]), [0, 0x1234_5678, 0x1234_5678]);
        assert_eq!(drawn.asked, if once { 0 } else { 1 });
        memory.guard_cpu_reads(0x1F00_1000, 0x800);
        drawn.asked = 0;
        assert_eq!(code_reads(&mut memory, &[0x1F00_1010, 0x1F00_17FC, 0x1F00_1800]), [0xABAB_ABAB, 0xABAB_ABAB, 0]);
        assert_eq!(drawn.asked, 1);
        // into it from the page b4
        memory.guard_cpu_reads(0x1F00_1000, 0x800);
        assert_eq!(code_reads(&mut memory, &[0x1F00_0FFE]), [0xABAB_0000]);
        assert_eq!(drawn.asked, 2);
        // so many reads next to it that having it there is cheaper
        memory.guard_cpu_reads(0x1F00_1000, 0x800);
        assert_eq!(code_reads(&mut memory, &[0x1F00_1FF0; 200]), [0x1234_5678; 200]);
        assert_eq!(drawn.asked, 3);
        // nothing there reads zeros, like the interpreter has it, and it's no news the next time
        let faulted = memory.faulted();
        assert_eq!(code_reads(&mut memory, &[0x0000_0010, 0x0000_0014, 0x1F00_3000]), [0; 3]);
        assert_eq!(memory.faulted(), faulted + 2);
        memory.clear_gpu_sync();
    }

    /// whatever happens to the page tables, the view recompiled code gets has the same
    #[test]
    fn the_view_follows_the_page_tables() {
        const PAGES: u32 = 24;
        const PLACES: [u32; 3] = [0x0800_0000, 0x1400_0000, 0x1FF8_0000 - 8 * PAGE_SIZE];
        if !recomp_abi::view::works() {
            return;
        }
        let mut memory = Memory::new(false, 0x0400_0000);
        let block = memory.phys.allocate(MemoryRegion::Application, PAGES * PAGE_SIZE).unwrap();
        // smth's there b4 the view too
        memory.map(PLACES[1], block.addr, PAGES * PAGE_SIZE, Permission::RW, MemoryState::Continuous);
        let (view, writable) = memory.view().unwrap();
        let mut drawn = Drawn { asked: 0 };
        let gpu = &mut drawn as *mut Drawn as *mut ();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 32) as u32) % below
        };
        let mut saved = memory.save_map();
        for step in 0..3000u32 {
            // safe bc drawn outlives them all
            unsafe { memory.set_gpu_sync(GpuSync { gpu, linear_base: 0, sync: write_back, sync_write: write_back }) };
            let page = random(PAGES);
            let size = (1 + random(PAGES - page)) * PAGE_SIZE;
            let (offset, place) = (page * PAGE_SIZE, PLACES[random(3) as usize]);
            let (at, len) = (place + offset + random(PAGE_SIZE), 1 + random(3 * PAGE_SIZE));
            let len = len.min(place + PAGES * PAGE_SIZE - at);
            let permission = [Permission::RW, Permission::RW, Permission::RX, Permission::READ][random(4) as usize];
            match random(12) {
                0 | 1 => memory.map(place + offset, block.addr + random(PAGES - size / PAGE_SIZE + 1) * PAGE_SIZE, size, permission, MemoryState::Private),
                2 => memory.unmap(place + offset, size),
                3 | 4 => memory.guard_cpu_reads(at, len),
                5 => memory.guard_cpu_writes(at, len),
                6 | 7 => _ = memory.watch_physical(block.addr + offset, size),
                8 => memory.write32(at, step),
                9 => _ = memory.read32(at),
                10 => _ = memory.write_physical(block.addr + offset, &step.to_le_bytes()),
                _ if step % 64 == 0 => {
                    let now = memory.save_map();
                    memory.load_map(std::mem::replace(&mut saved, now)).unwrap();
                }
                _ => _ = code_reads(&mut memory, &[at]),
            }
            if step % 16 == 0 {
                let astray = memory.shown.as_ref().unwrap().astray(tables!(memory));
                assert_eq!(astray, None, "after step {step}");
            }
            // what the code can read w/o asking is what's there, and a store that goes there right away lands in it
            for page in (place >> PAGE_BITS)..(place >> PAGE_BITS) + PAGES {
                let table = memory.cpu_read_table[page as usize];
                if table.is_null() {
                    continue;
                }
                // safe bc the page is open in the view and whole in the table
                unsafe {
                    let shown = view.add((page as usize) << PAGE_BITS);
                    assert_eq!((shown as *const u64).read_volatile(), (table as *const u64).read_volatile(), "page {page:X} after step {step}");
                    if *writable.add(page as usize) != 0 {
                        (shown as *mut u32).add(3).write_volatile(step);
                        assert_eq!((table as *const u32).add(3).read_volatile(), step);
                    }
                }
            }
        }
        assert!(drawn.asked > 100);
        memory.clear_gpu_sync();
    }
}
