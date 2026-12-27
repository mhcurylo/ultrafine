//! `UFW1` frame encoding and decoding.
//!
//! Header (version 4): `"UFW1" | u32 version | u64 gen_id | u64 salt | u32 crc32`; the CRC covers
//! every byte before it. Version 3 ends after `gen_id` and has no salt. Its frames are read, and
//! appended to a file that has them; a new file is always version 4.
//!
//! Frame: `u32 body_len | u8 op_tag | u64 seq | u64 durable_seq | op payload | u32 crc32`,
//! little-endian; `body_len` counts from `op_tag` to the end of the payload, the CRC covers the
//! salt and then every byte of the frame before it. Within one file `seq` grows by one per frame.
//!
//! The salt is random, so bytes that a caller chose (a `doc_id`, a payload) do not pass for a
//! frame. Each CRC depends on the salt and its own frame only: a frame after a damaged one can
//! still be checked.
//!
//! `durable_seq` is the highest seq a completed sync covered when the frame was written. A power
//! loss can persist any subset of the bytes written since the last sync, so an intact frame after
//! a damaged one does not by itself prove damage to synced data; one whose `durable_seq` reaches
//! the damaged frame does.

use crate::error::{Result, UltrafineError};
use crate::record_id::RecordId;
use crate::sparse::SparseVector;

pub const WAL_MAGIC: &[u8; 4] = b"UFW1";
pub const WAL_VERSION: u32 = 4;
pub const WAL_HEADER_LEN: usize = 28;
const UNSALTED_VERSION: u32 = 3;
const UNSALTED_HEADER_LEN: usize = 16;
/// `op_tag`, `seq` and `durable_seq`.
const BODY_HEAD_LEN: usize = 1 + 8 + 8;
/// Length of the shortest frame (`Clear`).
pub(super) const MIN_FRAME_LEN: usize = 4 + BODY_HEAD_LEN + 4;
const OP_UPSERT: u8 = 1;
const OP_DELETE: u8 = 2;
const OP_UPDATE_PAYLOAD: u8 = 3;
const OP_CLEAR: u8 = 4;
/// High bit of `op_tag`: this frame is the last of one API call's batch. Replay
/// keeps whole calls only, so a crash never recovers a torn multi-record call.
pub(super) const CALL_END: u8 = 0x80;

/// The vector inside a `WalOp::Upsert` frame: the quantized unit codes (`i16` in
/// `[-S_REF, S_REF]`, unpadded) and the Q20.20 `L2` norm, exactly as stored. Floats are
/// quantized before they are logged, so replay is integer-only and never depends on the
/// float-to-integer rule of the build that replays it.
#[derive(Debug, Clone, PartialEq)]
pub struct WalVector {
    pub codes: Vec<i16>,
    pub norm_q20: u64,
}

impl WalVector {
    /// Unpadded vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.codes.len()
    }
}

/// Concrete WAL mutation record persisted in `wal_<gen>.bin`.
#[derive(Debug, Clone, PartialEq)]
pub enum WalOp {
    Upsert {
        id: RecordId,
        doc_id: Option<String>,
        vec: WalVector,
        payload_json: Vec<u8>,
        /// `(u32 nnz, nnz × u32 dim, nnz × u16 weight)`; `None` and an empty vector are both
        /// `nnz = 0`, which reads back as `None`.
        sparse: Option<SparseVector>,
    },
    Delete {
        id: RecordId,
    },
    UpdatePayload {
        id: RecordId,
        payload_json: Vec<u8>,
    },
    Clear,
}

/// A valid header: what reading and appending the frames after it takes.
#[derive(Debug, Clone)]
pub(super) struct WalHeader {
    pub(super) gen_id: u64,
    /// Bytes before the first frame.
    pub(super) len: usize,
    /// The CRC32 state every frame starts from: the salt, or nothing in a version 3 file.
    salted: crc32fast::Hasher,
}

impl WalHeader {
    /// A header of the current version with a random salt, and its bytes.
    pub(super) fn fresh(gen_id: u64) -> (Self, [u8; WAL_HEADER_LEN]) {
        let (a, b) = uuid::Uuid::new_v4().as_u64_pair();
        let salt = (a ^ b).to_le_bytes();
        let mut bytes = [0u8; WAL_HEADER_LEN];
        bytes[..4].copy_from_slice(WAL_MAGIC);
        bytes[4..8].copy_from_slice(&WAL_VERSION.to_le_bytes());
        bytes[8..16].copy_from_slice(&gen_id.to_le_bytes());
        bytes[16..24].copy_from_slice(&salt);
        let crc = crc32fast::hash(&bytes[..24]);
        bytes[24..].copy_from_slice(&crc.to_le_bytes());
        (Self::new(gen_id, WAL_HEADER_LEN, &salt), bytes)
    }

    fn new(gen_id: u64, len: usize, salt: &[u8]) -> Self {
        let mut salted = crc32fast::Hasher::new();
        salted.update(salt);
        Self {
            gen_id,
            len,
            salted,
        }
    }

    /// The header at the start of `file`, the bytes of a whole WAL or at least its first
    /// [`WAL_HEADER_LEN`].
    ///
    /// # Errors
    /// `CorruptWal` when it is incomplete or damaged, or has another magic or version. A header is
    /// synced before a manifest names its file, so no crash leaves an incomplete one.
    pub(super) fn parse(file: &[u8]) -> Result<Self> {
        let bad = |why: &str| UltrafineError::CorruptWal(format!("WAL header: {why}"));
        let truncated = || bad("the file ends inside it");
        let fixed: &[u8; UNSALTED_HEADER_LEN] = file.first_chunk().ok_or_else(truncated)?;
        let version = u32::from_le_bytes(fixed[4..8].try_into().unwrap());
        let gen_id = u64::from_le_bytes(fixed[8..].try_into().unwrap());
        if &fixed[..4] != WAL_MAGIC || ![UNSALTED_VERSION, WAL_VERSION].contains(&version) {
            return Err(bad("magic/version mismatch"));
        }
        if version == UNSALTED_VERSION {
            return Ok(Self::new(gen_id, UNSALTED_HEADER_LEN, &[]));
        }
        let whole: &[u8; WAL_HEADER_LEN] = file.first_chunk().ok_or_else(truncated)?;
        if crc32fast::hash(&whole[..24]).to_le_bytes() != whole[24..] {
            return Err(bad("CRC32 mismatch"));
        }
        Ok(Self::new(gen_id, WAL_HEADER_LEN, &whole[16..24]))
    }

    /// The CRC32 of a frame whose bytes before the CRC are `covered`.
    fn frame_crc(&self, covered: &[u8]) -> u32 {
        let mut h = self.salted.clone();
        h.update(covered);
        h.finalize()
    }
}

fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    let len = bytes.len() as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
}

pub(super) fn frame_len(op: &WalOp) -> usize {
    const BASE: usize = MIN_FRAME_LEN;
    const ID: usize = 16;
    match op {
        WalOp::Upsert {
            id: _,
            doc_id,
            vec,
            payload_json,
            sparse,
        } => {
            let sparse_len = 4 + sparse.as_ref().map_or(0, |v| v.nnz() * 6);
            let doc_id_len = doc_id.as_ref().map_or(0, |d| 4 + d.len());
            // u32 dim + u64 norm_q20 + i16 codes
            let vec_bytes = 4 + 8 + vec.codes.len() * 2;
            BASE + ID + 1 + doc_id_len + vec_bytes + 4 + payload_json.len() + sparse_len
        }
        WalOp::Delete { id: _ } => BASE + ID,
        WalOp::UpdatePayload {
            id: _,
            payload_json,
        } => BASE + ID + 4 + payload_json.len(),
        WalOp::Clear => BASE,
    }
}

/// Whether every frame's body, and so every length inside it, fits its `u32` prefix.
///
/// # Errors
/// `InvalidParameter`, naming its record, for the first that does not.
pub(crate) fn check_frame_lens(ops: &[WalOp]) -> Result<()> {
    ops.iter().try_for_each(|op| match op {
        WalOp::Upsert { id, .. } | WalOp::Delete { id } | WalOp::UpdatePayload { id, .. } => {
            crate::disk::durable::frame_len_u32(frame_len(op) - 8, *id).map(drop)
        }
        WalOp::Clear => Ok(()),
    })
}

/// Append the frame of `op` for the file of `header`. Pre: `op` passes [`check_frame_lens`].
pub(super) fn encode_frame_into(
    dst: &mut Vec<u8>,
    header: &WalHeader,
    seq: u64,
    durable_seq: u64,
    op: &WalOp,
    call_end: bool,
) {
    debug_assert!(durable_seq < seq);
    let expected_len = frame_len(op);
    dst.reserve(expected_len);
    let start = dst.len();
    dst.extend_from_slice(&0u32.to_le_bytes());
    let body_start = dst.len();

    let tag = match op {
        WalOp::Upsert { .. } => OP_UPSERT,
        WalOp::Delete { .. } => OP_DELETE,
        WalOp::UpdatePayload { .. } => OP_UPDATE_PAYLOAD,
        WalOp::Clear => OP_CLEAR,
    };
    dst.push(if call_end { tag | CALL_END } else { tag });
    dst.extend_from_slice(&seq.to_le_bytes());
    dst.extend_from_slice(&durable_seq.to_le_bytes());

    match op {
        WalOp::Upsert {
            id,
            doc_id,
            vec,
            payload_json,
            sparse,
        } => {
            dst.extend_from_slice(&id.to_le_bytes());
            match doc_id {
                Some(did) => {
                    dst.push(1);
                    push_len_bytes(dst, did.as_bytes());
                }
                None => dst.push(0),
            }
            let dim = vec.codes.len() as u32;
            dst.extend_from_slice(&dim.to_le_bytes());
            dst.extend_from_slice(&vec.norm_q20.to_le_bytes());
            for &x in &vec.codes {
                dst.extend_from_slice(&x.to_le_bytes());
            }
            push_len_bytes(dst, payload_json);
            let nnz = sparse.as_ref().map_or(0, SparseVector::nnz);
            dst.extend_from_slice(&(nnz as u32).to_le_bytes());
            if let Some(v) = sparse {
                for &d in v.indices() {
                    dst.extend_from_slice(&d.to_le_bytes());
                }
                for &w in v.weights() {
                    dst.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        WalOp::Delete { id } => {
            dst.extend_from_slice(&id.to_le_bytes());
        }
        WalOp::UpdatePayload { id, payload_json } => {
            dst.extend_from_slice(&id.to_le_bytes());
            push_len_bytes(dst, payload_json);
        }
        WalOp::Clear => {}
    }

    let body_len = (dst.len() - body_start) as u32;
    dst[start..start + 4].copy_from_slice(&body_len.to_le_bytes());
    let crc = header.frame_crc(&dst[start..]);
    dst.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(dst.len() - start, expected_len);
}

/// The fixed fields of a frame that fits in the bytes it was parsed from; its CRC is unchecked.
pub(super) struct FrameHead {
    body_len: usize,
    pub(super) tag: u8,
    pub(super) seq: u64,
    pub(super) durable_seq: u64,
}

impl FrameHead {
    /// `None` when `bytes`, from the frame's first byte to the end of the file, cannot hold the
    /// frame, or its length is below the minimum (zero fill reads as 0).
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < MIN_FRAME_LEN {
            return None;
        }
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let body_len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        (BODY_HEAD_LEN..=bytes.len() - 8)
            .contains(&body_len)
            .then(|| Self {
                body_len,
                tag: bytes[4],
                seq: u64_at(5),
                durable_seq: u64_at(13),
            })
    }

    /// Bytes of the whole frame.
    pub(super) fn frame_len(&self) -> usize {
        4 + self.body_len + 4
    }

    /// Whether the CRC of the frame starting at `bytes[0]` in the file of `header` matches.
    pub(super) fn crc_ok(&self, header: &WalHeader, bytes: &[u8]) -> bool {
        let (covered, crc) = bytes[..self.frame_len()].split_at(4 + self.body_len);
        header.frame_crc(covered).to_le_bytes() == crc
    }

    /// The op payload of the frame starting at `bytes[0]`.
    pub(super) fn payload<'a>(&self, bytes: &'a [u8]) -> &'a [u8] {
        &bytes[4 + BODY_HEAD_LEN..4 + self.body_len]
    }

    pub(super) fn known_tag(&self) -> bool {
        matches!(self.tag & !CALL_END, OP_UPSERT..=OP_CLEAR)
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| UltrafineError::CorruptWal("truncated WAL op payload".to_string()))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_id(&mut self) -> Result<RecordId> {
        let b = self.read_exact(16)?;
        Ok(RecordId::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_len_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_u32()? as usize;
        self.read_exact(len)
    }

    fn read_string(&mut self) -> Result<String> {
        let raw = self.read_len_bytes()?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| UltrafineError::CorruptWal(format!("invalid UTF-8 in WAL string: {e}")))
    }
}

pub(super) fn decode_op(tag: u8, payload: &[u8]) -> Result<WalOp> {
    let mut c = Cursor::new(payload);
    let op = match tag {
        OP_UPSERT => {
            let id = c.read_id()?;
            let doc_id = match c.read_u8()? {
                0 => None,
                1 => Some(c.read_string()?),
                flag => {
                    return Err(UltrafineError::CorruptWal(format!(
                        "invalid WAL doc_id flag {flag}"
                    )));
                }
            };
            let dim = c.read_u32()? as usize;
            let norm_q20 = u64::from_le_bytes(c.read_exact(8)?.try_into().unwrap());
            let raw = c.read_exact(dim.saturating_mul(2))?;
            let codes = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
            let vec = WalVector { codes, norm_q20 };
            let payload_json = c.read_len_bytes()?.to_vec();
            let nnz = c.read_u32()? as usize;
            let sparse = if nnz > 0 {
                let dims_raw = c.read_exact(nnz.saturating_mul(4))?;
                let ws_raw = c.read_exact(nnz.saturating_mul(2))?;
                let dims: Vec<u32> = dims_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                let ws: Vec<u16> = ws_raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                if !SparseVector::check_canonical(&dims, &ws) {
                    return Err(UltrafineError::CorruptWal(
                        "non-canonical sparse vector in WAL upsert".to_string(),
                    ));
                }
                Some(SparseVector::from_canonical(dims, ws))
            } else {
                None
            };
            WalOp::Upsert {
                id,
                doc_id,
                vec,
                payload_json,
                sparse,
            }
        }
        OP_DELETE => WalOp::Delete { id: c.read_id()? },
        OP_UPDATE_PAYLOAD => WalOp::UpdatePayload {
            id: c.read_id()?,
            payload_json: c.read_len_bytes()?.to_vec(),
        },
        OP_CLEAR => WalOp::Clear,
        other => {
            return Err(UltrafineError::CorruptWal(format!(
                "unknown WAL op_tag {other}"
            )));
        }
    };
    if c.pos != payload.len() {
        return Err(UltrafineError::CorruptWal(
            "trailing bytes in WAL op payload".to_string(),
        ));
    }
    Ok(op)
}
