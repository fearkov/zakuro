//! physical memory and the FCRAM page allocator

use std::ops::{Deref, DerefMut};

use recomp_abi::view::Object;
use zakuro_common::memory_map::*;

/// which of the kernel's three FCRAM regions an allocation comes from
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MemoryRegion {
    Application,
    System,
    Base,
}

/// a contiguous run of physical pages
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PhysicalBlock {
    pub addr: u32,
    pub size: u32,
}

/// one of the console's memories, a stretch of the object that holds them all
pub struct Store {
    at: *mut u8,
    len: usize,
}

// safe bc the object it's in lives next to it, and it's the only way in there like a boxed slice
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

impl Deref for Store {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // safe, same, whole and written since the object was made
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl DerefMut for Store {
    fn deref_mut(&mut self) -> &mut [u8] {
        // safe, same
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}

/// backing store for all physical memory the cpu can reach
pub struct PhysicalMemory {
    pub fcram: Store,
    pub vram: Store,
    pub dsp_ram: Store,
    /// AXI WRAM
    pub axi_wram: Store,
    /// what they're all in, recompiled code's view of memory shows pages of it
    object: Object,

    /// a bit per FCRAM page, set when allocated
    allocated: Vec<bool>,
    /// region bounds as page indices into allocated
    regions: [(u32, u32); 3],
}

impl PhysicalMemory {
    /// app_bytes comes from the exheader's system mode, the rest of FCRAM splits into SYSTEM and BASE like the retail kernel does
    pub fn new(new3ds: bool, app_bytes: u32) -> PhysicalMemory {
        let total = fcram_size(new3ds);
        let app = app_bytes.min(total);
        // retail old 3DS gives SYSTEM 32 MiB and BASE the rest, the new 3DS's extra 128 MiB all goes to the app region when the title asks
        let system = (total - app).min(32 * 1024 * 1024);
        let base = total - app - system;

        let pages = (total / PAGE_SIZE) as usize;
        let app_pages = app / PAGE_SIZE;
        let system_pages = system / PAGE_SIZE;
        let base_pages = base / PAGE_SIZE;

        // FCRAM first, so its huge pages are the linear heap's too
        let object = Object::new((total + VRAM_SIZE + DSP_RAM_SIZE + AXI_WRAM_SIZE) as usize);
        let mut from = 0;
        let mut store = |size: u32| {
            // safe, they add up to the object
            let store = Store { at: unsafe { object.as_ptr().add(from) }, len: size as usize };
            from += size as usize;
            store
        };
        PhysicalMemory {
            fcram: store(total),
            vram: store(VRAM_SIZE),
            dsp_ram: store(DSP_RAM_SIZE),
            axi_wram: store(AXI_WRAM_SIZE),
            object,
            allocated: vec![false; pages],
            regions: [
                (0, app_pages),
                (app_pages, system_pages),
                (app_pages + system_pages, base_pages),
            ],
        }
    }

    /// the kernel's readonly config page at the start of AXI WRAM
    pub fn config_mem_mut(&mut self) -> &mut [u8] {
        let offset = (CONFIG_MEM_VADDR - AXI_WRAM_PADDR) as usize;
        &mut self.axi_wram[offset..offset + CONFIG_MEM_SIZE as usize]
    }

    /// the page the kernel keeps updating w/ time, battery and wifi state
    pub fn shared_page_mut(&mut self) -> &mut [u8] {
        let offset = (SHARED_PAGE_VADDR - AXI_WRAM_PADDR) as usize;
        &mut self.axi_wram[offset..offset + SHARED_PAGE_SIZE as usize]
    }

    fn region_pages(&self, region: MemoryRegion) -> (u32, u32) {
        self.regions[match region {
            MemoryRegion::Application => 0,
            MemoryRegion::System => 1,
            MemoryRegion::Base => 2,
        }]
    }

    pub fn region_size(&self, region: MemoryRegion) -> u32 {
        self.region_pages(region).1 * PAGE_SIZE
    }

    pub fn region_used(&self, region: MemoryRegion) -> u32 {
        let (start, count) = self.region_pages(region);
        let used = self.allocated[start as usize..(start + count) as usize]
            .iter()
            .filter(|&&a| a)
            .count();
        used as u32 * PAGE_SIZE
    }

    pub fn region_free(&self, region: MemoryRegion) -> u32 {
        self.region_size(region) - self.region_used(region)
    }

    /// allocates size bytes of physically contiguous FCRAM
    pub fn allocate(&mut self, region: MemoryRegion, size: u32) -> Option<PhysicalBlock> {
        let needed = (align_up(size, PAGE_SIZE) / PAGE_SIZE) as usize;
        if needed == 0 {
            return Some(PhysicalBlock {
                addr: FCRAM_PADDR,
                size: 0,
            });
        }

        let (start, count) = self.region_pages(region);
        let (start, count) = (start as usize, count as usize);

        let mut run = 0usize;
        for i in start..start + count {
            if self.allocated[i] {
                run = 0;
                continue;
            }
            run += 1;
            if run == needed {
                let first = i + 1 - needed;
                for page in &mut self.allocated[first..first + needed] {
                    *page = true;
                }
                return Some(PhysicalBlock {
                    addr: FCRAM_PADDR + (first as u32 * PAGE_SIZE),
                    size: needed as u32 * PAGE_SIZE,
                });
            }
        }
        None
    }

    /// allocates size bytes of physically contiguous FCRAM from the region's top, where the kernel puts a process's code, stack and heap
    /// the bottom stays for the linear heap, so it hands out the same addrs as the console (cheats count on that)
    pub fn allocate_top(&mut self, region: MemoryRegion, size: u32) -> Option<PhysicalBlock> {
        let needed = (align_up(size, PAGE_SIZE) / PAGE_SIZE) as usize;
        if needed == 0 {
            return Some(PhysicalBlock {
                addr: FCRAM_PADDR,
                size: 0,
            });
        }

        let (start, count) = self.region_pages(region);
        let (start, count) = (start as usize, count as usize);

        let mut run = 0usize;
        for i in (start..start + count).rev() {
            if self.allocated[i] {
                run = 0;
                continue;
            }
            run += 1;
            if run == needed {
                for page in &mut self.allocated[i..i + needed] {
                    *page = true;
                }
                return Some(PhysicalBlock {
                    addr: FCRAM_PADDR + (i as u32 * PAGE_SIZE),
                    size: needed as u32 * PAGE_SIZE,
                });
            }
        }
        None
    }

    pub fn free(&mut self, block: PhysicalBlock) {
        let first = ((block.addr - FCRAM_PADDR) / PAGE_SIZE) as usize;
        let count = (block.size / PAGE_SIZE) as usize;
        let end = (first + count).min(self.allocated.len());
        for page in &mut self.allocated[first..end] {
            *page = false;
        }
    }

    /// the physical addr a host ptr into one of the memories stands for, like the page tables hold it
    pub fn paddr_of(&self, pointer: *const u8) -> Option<u32> {
        [
            (VRAM_PADDR, &self.vram),
            (DSP_RAM_PADDR, &self.dsp_ram),
            (AXI_WRAM_PADDR, &self.axi_wram),
            (FCRAM_PADDR, &self.fcram),
        ]
        .into_iter()
        .find_map(|(base, store)| {
            let offset = (pointer as usize).wrapping_sub(store.as_ptr() as usize);
            (offset < store.len()).then(|| base + offset as u32)
        })
    }

    /// the object holding all of it
    pub fn object(&self) -> &Object {
        &self.object
    }

    /// which pages are allocated and how the regions split them, for a saved state
    pub fn allocation(&self) -> (Vec<bool>, [(u32, u32); 3]) {
        (self.allocated.clone(), self.regions)
    }

    /// the allocation a saved state had, false when it doesn't fit
    pub fn set_allocation(&mut self, allocated: Vec<bool>, regions: [(u32, u32); 3]) -> bool {
        if allocated.len() != self.allocated.len() {
            return false;
        }
        self.allocated = allocated;
        self.regions = regions;
        true
    }

    pub fn host_slice_mut(&mut self, paddr: u32, size: u32) -> Option<&mut [u8]> {
        let (base, store): (u32, &mut Store) = match paddr {
            p if (VRAM_PADDR..VRAM_PADDR + VRAM_SIZE).contains(&p) => (VRAM_PADDR, &mut self.vram),
            p if (DSP_RAM_PADDR..DSP_RAM_PADDR + DSP_RAM_SIZE).contains(&p) => {
                (DSP_RAM_PADDR, &mut self.dsp_ram)
            }
            p if (AXI_WRAM_PADDR..AXI_WRAM_PADDR + AXI_WRAM_SIZE).contains(&p) => {
                (AXI_WRAM_PADDR, &mut self.axi_wram)
            }
            p if p >= FCRAM_PADDR => (FCRAM_PADDR, &mut self.fcram),
            _ => return None,
        };
        let offset = (paddr - base) as usize;
        let end = offset.checked_add(size as usize)?;
        store.get_mut(offset..end)
    }
}

#[inline]
const fn align_up(value: u32, align: u32) -> u32 {
    (value + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_contiguously_and_frees() {
        let mut phys = PhysicalMemory::new(false, 64 * 1024 * 1024);
        let a = phys.allocate(MemoryRegion::Application, 0x4000).unwrap();
        let b = phys.allocate(MemoryRegion::Application, 0x1000).unwrap();
        assert_eq!(a.addr, FCRAM_PADDR);
        assert_eq!(a.size, 0x4000);
        assert_eq!(b.addr, FCRAM_PADDR + 0x4000);

        assert_eq!(phys.region_used(MemoryRegion::Application), 0x5000);
        phys.free(a);
        assert_eq!(phys.region_used(MemoryRegion::Application), 0x1000);

        // the freed hole gets reused
        let c = phys.allocate(MemoryRegion::Application, 0x2000).unwrap();
        assert_eq!(c.addr, FCRAM_PADDR);
    }

    #[test]
    fn the_top_and_the_bottom_fill_toward_each_other() {
        let mut phys = PhysicalMemory::new(false, 0x8000);
        let code = phys.allocate_top(MemoryRegion::Application, 0x2000).unwrap();
        let heap = phys.allocate_top(MemoryRegion::Application, 0x3000).unwrap();
        assert_eq!(code.addr, FCRAM_PADDR + 0x6000);
        assert_eq!(heap.addr, FCRAM_PADDR + 0x3000);
        // the linear heap still starts where the region does
        let linear = phys.allocate(MemoryRegion::Application, 0x1000).unwrap();
        assert_eq!(linear.addr, FCRAM_PADDR);
        assert!(phys.allocate_top(MemoryRegion::Application, 0x3000).is_none());
        assert_eq!(phys.allocate_top(MemoryRegion::Application, 0x2000).unwrap().addr, FCRAM_PADDR + 0x1000);
    }

    #[test]
    fn refuses_to_overcommit() {
        let mut phys = PhysicalMemory::new(false, 0x4000);
        assert!(phys.allocate(MemoryRegion::Application, 0x4000).is_some());
        assert!(phys.allocate(MemoryRegion::Application, 0x1000).is_none());
    }

    #[test]
    fn regions_do_not_overlap() {
        let phys = PhysicalMemory::new(false, 64 * 1024 * 1024);
        assert_eq!(phys.region_size(MemoryRegion::Application), 64 << 20);
        assert_eq!(phys.region_size(MemoryRegion::System), 32 << 20);
        assert_eq!(phys.region_size(MemoryRegion::Base), 32 << 20);
    }
}
