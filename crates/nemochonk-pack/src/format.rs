use serde::{Deserialize, Serialize};

pub const NCHONK_MAGIC: [u8; 8] = *b"NCHONK01";
pub const NCHONK_VERSION: u32 = 2;
pub const ALIGN: u64 = 64;

pub const NUM_MOE_LAYERS: usize = 28;
pub const NUM_EXPERTS: usize = 512;
pub const HOT_PER_LAYER: usize = 157;
#[allow(dead_code)]
pub const COLD_PER_LAYER: usize = NUM_EXPERTS - HOT_PER_LAYER;

pub const MOE_LAYER_INDICES: [usize; NUM_MOE_LAYERS] = [
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57,
    59, 61, 64, 66,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum ColdLayout {
    RowMajorVnni = 0,
    ColTiledZeroSkip = 1,
    Fwht64LloydMax = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Tier {
    Vram = 0,
    RamCold = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum NchonkDtype {
    F32 = 0,
    F16 = 2,
    Q8_0 = 3,
    Mxfp4 = 5,
    Q2_25Vnni = 6,
    Q2_25ColTiled = 7,
    Fwht64LmVnni = 8,
    Fwht64LmColTiled = 9,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NchonkHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub cold_layout: u32,
    pub hot_per_layer: u32,
    pub cold_per_layer: u32,
    pub num_moe_layers: u32,
    pub num_experts: u32,
    pub num_entries: u64,
    pub routing_table_offset: u64,
    pub routing_table_bytes: u64,
    pub dir_offset: u64,
    pub dir_bytes: u64,
    pub data_offset: u64,
    pub total_bytes: u64,
    pub vram_weight_bytes: u64,
    pub ram_cold_bytes: u64,
    pub lm_head_is_q8: u32,
    pub reserved: [u32; 5],
}

impl NchonkHeader {
    pub const SIZE: usize = std::mem::size_of::<Self>();

    pub fn to_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self as *const Self as *const u8, Self::SIZE) }
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut h = std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), h.as_mut_ptr() as *mut u8, Self::SIZE);
            let h = h.assume_init();
            if h.magic != NCHONK_MAGIC || h.version != NCHONK_VERSION {
                return None;
            }
            Some(h)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: NchonkDtype,
    pub tier: Tier,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    /// For MXFP4/Q2_25 tensors stored as [packed, scales], byte length of packed section.
    pub packed_bytes: u64,
    /// For expert tensors, slot index inside VRAM hot bank (`0..157`) or RAM cold bank (`0..355`).
    pub slot: Option<u16>,
}

#[inline]
pub fn align_up(x: u64, a: u64) -> u64 {
    (x + a - 1) & !(a - 1)
}

pub fn moe_layer_pos(layer_idx: usize) -> Option<usize> {
    MOE_LAYER_INDICES.iter().position(|&l| l == layer_idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_size_is_64b_multiple() {
        assert_eq!(NchonkHeader::SIZE % 64, 0);
        assert_eq!(NchonkHeader::SIZE, 128);
    }
}
