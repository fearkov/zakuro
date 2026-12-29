//! unpacks a zip, bc wine has no tar and the one Git for Windows brings can't read them

use std::io::Read;
use std::path::{Component, Path};

/// little endian numbers in the archive, none past its end
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn u16(&self, at: usize) -> Option<usize> {
        Some(u16::from_le_bytes(self.0.get(at..at + 2)?.try_into().ok()?) as usize)
    }

    fn u32(&self, at: usize) -> Option<usize> {
        Some(u32::from_le_bytes(self.0.get(at..at + 4)?.try_into().ok()?) as usize)
    }
}

/// a file in the archive, or a folder when its name ends in a slash
struct Entry<'a> {
    name: &'a str,
    deflated: bool,
    data: &'a [u8],
    size: usize,
}

/// what the archive's directory lists, none when it's no zip or one w/ things Zig's don't have
fn entries(zip: &[u8]) -> Option<Vec<Entry<'_>>> {
    let bytes = Bytes(zip);
    // the end record comes last, only a comment of up to 64 KiB can follow it
    let last = zip.len().checked_sub(22)?;
    let end = (last.saturating_sub(0xFFFF)..=last).rev().find(|&at| bytes.u32(at) == Some(0x0605_4B50))?;
    let (count, mut at) = (bytes.u16(end + 10)?, bytes.u32(end + 16)?);
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if bytes.u32(at)? != 0x0201_4B50 {
            return None;
        }
        let deflated = match bytes.u16(at + 10)? {
            0 => false,
            8 => true,
            _ => return None,
        };
        let (packed, size) = (bytes.u32(at + 20)?, bytes.u32(at + 24)?);
        let (name, extra, comment) = (bytes.u16(at + 28)?, bytes.u16(at + 30)?, bytes.u16(at + 32)?);
        let local = bytes.u32(at + 42)?;
        // the file's own header has its name and extras again, w/ lengths of their own
        let data = local + 30 + bytes.u16(local + 26)? + bytes.u16(local + 28)?;
        entries.push(Entry {
            name: std::str::from_utf8(zip.get(at + 46..at + 46 + name)?).ok()?,
            deflated,
            data: zip.get(data..data + packed)?,
            size,
        });
        at += 46 + name + extra + comment;
    }
    Some(entries)
}

/// unpacks the zip at archive into dir, which has to be there
pub fn unzip(archive: &Path, dir: &Path) -> Result<(), String> {
    let zip = std::fs::read(archive).map_err(|error| error.to_string())?;
    for entry in entries(&zip).ok_or("it is not a zip Zakuro can read")? {
        let name = Path::new(entry.name);
        // no climbing out of dir
        if !name.components().all(|part| matches!(part, Component::Normal(_))) {
            return Err(format!("it has a file at {}", entry.name));
        }
        let path = dir.join(name);
        let failed = |error: std::io::Error| format!("{}: {error}", path.display());
        if entry.name.ends_with('/') {
            std::fs::create_dir_all(&path).map_err(failed)?;
            continue;
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        if !entry.deflated {
            std::fs::write(&path, entry.data).map_err(failed)?;
            continue;
        }
        let mut data = Vec::with_capacity(entry.size);
        flate2::read::DeflateDecoder::new(entry.data).take(entry.size as u64 + 1).read_to_end(&mut data).map_err(failed)?;
        if data.len() != entry.size {
            return Err(format!("{} came out the wrong size", entry.name));
        }
        std::fs::write(&path, data).map_err(failed)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// a zip of files, the ones w/ true deflated
    fn zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let (mut out, mut directory) = (Vec::new(), Vec::new());
        for (name, data, deflated) in files {
            let packed = if *deflated {
                let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::best());
                encoder.write_all(data).unwrap();
                encoder.finish().unwrap()
            } else {
                data.to_vec()
            };
            let method = if *deflated { 8u16 } else { 0 };
            let sizes = [packed.len() as u32, data.len() as u32].map(u32::to_le_bytes).concat();
            let local = out.len() as u32;
            // the local header gets an extra field the directory's copy hasn't, like real ones do
            out.extend([&b"PK\x03\x04"[..], &[20, 0, 0, 0], &method.to_le_bytes(), &[0; 8], &sizes].concat());
            out.extend([&(name.len() as u16).to_le_bytes()[..], &3u16.to_le_bytes(), name.as_bytes(), b"xyz", &packed].concat());
            directory.extend([&b"PK\x01\x02"[..], &[20, 0, 20, 0, 0, 0], &method.to_le_bytes(), &[0; 8], &sizes].concat());
            directory.extend([&(name.len() as u16).to_le_bytes()[..], &[0; 12], &local.to_le_bytes(), name.as_bytes()].concat());
        }
        let (count, start) = ((files.len() as u16).to_le_bytes(), out.len() as u32);
        out.extend(&directory);
        out.extend([&b"PK\x05\x06"[..], &[0; 4], &count, &count, &(directory.len() as u32).to_le_bytes(), &start.to_le_bytes(), &[2, 0], b"hi"].concat());
        out
    }

    fn unpacked(test: &str, zip: &[u8]) -> (std::path::PathBuf, Result<(), String>) {
        let dir = std::env::temp_dir().join(format!("zakuro-unzip-{}-{test}", std::process::id()));
        std::fs::create_dir_all(dir.join("out")).unwrap();
        std::fs::write(dir.join("a.zip"), zip).unwrap();
        let result = unzip(&dir.join("a.zip"), &dir.join("out"));
        (dir, result)
    }

    #[test]
    fn files_and_folders_come_out_as_they_went_in() {
        let long = b"zig ".repeat(50_000);
        let (dir, result) = unpacked("good", &zip(&[("a/", b"", false), ("a/b/long.txt", &long, true), ("a/short", b"hey", false), ("top", b"", true)]));
        result.unwrap();
        let read = |name: &str| std::fs::read(dir.join("out").join(name)).unwrap();
        assert!(read("a/b/long.txt") == long);
        assert_eq!(read("a/short"), b"hey");
        assert_eq!(read("top"), b"");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_outside_the_folder_and_a_broken_zip_are_turned_down() {
        for name in ["../up", "a/../../up", "/root"] {
            let (dir, result) = unpacked("climbs", &zip(&[(name, b"x", false)]));
            assert!(result.unwrap_err().contains("it has a file at"), "{name}");
            assert!(!dir.join("up").exists());
            std::fs::remove_dir_all(dir).unwrap();
        }
        let whole = zip(&[("a", b"abcabcabc", true)]);
        for broken in [&whole[..10], &whole[4..], b""] {
            let (dir, result) = unpacked("broken", broken);
            assert!(result.is_err());
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}
