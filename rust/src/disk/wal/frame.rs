//! `UFW1` frame encoding and decoding.

use crate::error::{Result, UltrafineError};
use crate::sparse::SparseVector;

pub const WAL_MAGIC: &[u8; 4] = b"UFW1";
pub const WAL_VERSION: u32 = 1;
pub const WAL_HEADER_LEN: usize = 16;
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
        id: String,
        doc_id: Option<String>,
        vec: WalVector,
        payload_json: Vec<u8>,
        /// Optional tail `(u32 nnz ≥ 1, nnz × u32 dim, nnz × u16 weight)`; frames without it
        /// are byte-identical to the sparse-free format.
        sparse: Option<SparseVector>,
    },
    Delete {
        id: String,
    },
    UpdatePayload {
        id: String,
        payload_json: Vec<u8>,
    },
    Clear,
}


pub(super) fn wal_header(gen_id: u64) -> [u8; WAL_HEADER_LEN] {
    let mut hdr = [0u8; WAL_HEADER_LEN];
    hdr[0..4].copy_from_slice(WAL_MAGIC);
    hdr[4..8].copy_from_slice(&WAL_VERSION.to_le_bytes());
    hdr[8..16].copy_from_slice(&gen_id.to_le_bytes());
    hdr
}

fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    let len = bytes.len() as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
}

pub(super) fn estimate_frame_len(op: &WalOp) -> usize {
    // 4-byte body_len + 1-byte op_tag + 8-byte seq + 4-byte crc32
    const BASE: usize = 4 + 1 + 8 + 4;
    match op {
        WalOp::Upsert {
            id,
            doc_id,
            vec,
            payload_json,
            sparse,
        } => {
            let sparse_len = sparse.as_ref().map_or(0, |v| 4 + v.nnz() * 6);
            let doc_id_len = doc_id.as_ref().map_or(0, |d| 4 + d.len());
            // u32 dim + u64 norm_q20 + i16 codes
            let vec_bytes = 4 + 8 + vec.codes.len() * 2;
            BASE + 4 + id.len() + 1 + doc_id_len + vec_bytes + 4 + payload_json.len() + sparse_len
        }
        WalOp::Delete { id } => BASE + 4 + id.len(),
        WalOp::UpdatePayload { id, payload_json } => BASE + 4 + id.len() + 4 + payload_json.len(),
        WalOp::Clear => BASE,
    }
}

pub(super) fn encode_frame_into(dst: &mut Vec<u8>, seq: u64, op: &WalOp, call_end: bool) {
    let expected_len = estimate_frame_len(op);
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

    match op {
        WalOp::Upsert {
            id,
            doc_id,
            vec,
            payload_json,
            sparse,
        } => {
            push_len_bytes(dst, id.as_bytes());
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
            if let Some(v) = sparse {
                dst.extend_from_slice(&(v.nnz() as u32).to_le_bytes());
                for &d in v.indices() {
                    dst.extend_from_slice(&d.to_le_bytes());
                }
                for &w in v.weights() {
                    dst.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        WalOp::Delete { id } => {
            push_len_bytes(dst, id.as_bytes());
        }
        WalOp::UpdatePayload { id, payload_json } => {
            push_len_bytes(dst, id.as_bytes());
            push_len_bytes(dst, payload_json);
        }
        WalOp::Clear => {}
    }

    let body_len = (dst.len() - body_start) as u32;
    dst[start..start + 4].copy_from_slice(&body_len.to_le_bytes());
    let crc = crc32fast::hash(&dst[start..]);
    dst.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(dst.len() - start, expected_len);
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
            let id = c.read_string()?;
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
            let sparse = if c.pos < payload.len() {
                let nnz = c.read_u32()? as usize;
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
                if nnz == 0 || !SparseVector::check_canonical(&dims, &ws) {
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
        OP_DELETE => WalOp::Delete {
            id: c.read_string()?,
        },
        OP_UPDATE_PAYLOAD => WalOp::UpdatePayload {
            id: c.read_string()?,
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
