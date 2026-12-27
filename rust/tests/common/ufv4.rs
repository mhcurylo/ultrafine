//! Stores as 0.4.x wrote them: `index.ufv` of version 4 from one of version 5.

use std::fs;
use std::path::Path;

use ultrafine_vec::disk::checksum::write_checksums;
use ultrafine_vec::disk::manifest::{
    delta_dir_name, gen_dir_name, read_manifest, write_manifest_atomic,
};
use ultrafine_vec::simd::rows::{GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, code_offset, zp_offset};

const HEADER: usize = 44;
/// Zeros after the header of version 5.
const PAD: usize = 20;
const TILE: usize = 16;

/// The version of an `index.ufv`.
pub fn version(ufv: &[u8]) -> u32 {
    u32::from_le_bytes(ufv[8..12].try_into().unwrap())
}

/// The version 4 file with the rows of the version 5 file `v5`. Codes, zero points and steps are
/// three columns of tiles of 16 docs, codes with their top bit flipped, the last tile padded with
/// zeros and steps of 1.
pub fn to_version_4(v5: &[u8]) -> Vec<u8> {
    assert_eq!(version(v5), 5);
    let n_blocks = u32::from_le_bytes(v5[16..20].try_into().unwrap()) as usize / 32;
    let n = u64::from_le_bytes(v5[20..28].try_into().unwrap()) as usize;
    let ng = n_blocks.div_ceil(GROUP_BLOCKS);
    let (codes, rest) = v5[HEADER + PAD..].split_at(n * ng * GROUP_CODES);
    let (metas, rest) = rest.split_at(n * ng * GROUP_METAS * 2);
    let tiles = n.div_ceil(TILE);
    let mut out = v5[..HEADER].to_vec();
    out[8..12].copy_from_slice(&4u32.to_le_bytes());
    out[32..36].copy_from_slice(&(TILE as u32).to_le_bytes());
    for t in 0..tiles {
        for b in 0..n_blocks {
            // Codes `4g..4g + 4` of 4 docs lie together.
            for lanes in (0..TILE).step_by(4) {
                for g in 0..8 {
                    for d in (t * TILE + lanes..).take(4) {
                        for i in 4 * g..4 * g + 4 {
                            let at = d * ng * GROUP_CODES + code_offset(b, i);
                            out.push(if d < n { codes[at] ^ 0x80 } else { 0 });
                        }
                    }
                }
            }
        }
    }
    for (at, pad) in [(0, 0u16), (GROUP_BLOCKS, 1)] {
        for t in 0..tiles {
            for b in 0..n_blocks {
                for d in (t * TILE..).take(TILE) {
                    let m = 2 * (d * ng * GROUP_METAS + zp_offset(b) + at);
                    match metas.get(m..m + 2) {
                        Some(v) if d < n => out.extend_from_slice(v),
                        _ => out.extend_from_slice(&pad.to_le_bytes()),
                    }
                }
            }
        }
    }
    out.extend_from_slice(&rest[..rest.len() - 4]);
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

/// Rewrite the closed store `dir` as 0.4.x would have written it; with `main_only`, as this
/// version leaves such a store after a checkpoint that wrote a chunk.
pub fn age_store(dir: &Path, main_only: bool) {
    let mut m = read_manifest(dir).unwrap();
    let chunks = m.chunks.iter().map(|&c| delta_dir_name(c));
    let chunks = chunks.filter(|_| !main_only);
    for name in std::iter::once(gen_dir_name(m.main_gen)).chain(chunks) {
        let seg = dir.join(name);
        let ufv = seg.join("index.ufv");
        if ufv.exists() {
            fs::write(&ufv, to_version_4(&fs::read(&ufv).unwrap())).unwrap();
            write_checksums(&seg).unwrap();
        }
    }
    if !main_only {
        m.format_version = 2;
        write_manifest_atomic(dir, &m).unwrap();
    }
}
