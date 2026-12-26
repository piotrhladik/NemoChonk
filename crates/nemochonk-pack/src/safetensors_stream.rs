use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum StError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid safetensors header: {0}")]
    InvalidHeader(String),
}

#[derive(Clone, Debug, Deserialize)]
pub struct StTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafetensorsShard {
    mmap: Mmap,
    data_start: usize,
    pub tensors: HashMap<String, StTensorMeta>,
}

impl SafetensorsShard {
    pub fn open(path: &Path) -> Result<Self, StError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(StError::InvalidHeader("file shorter than 8 bytes".into()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > mmap.len() {
            return Err(StError::InvalidHeader(format!(
                "header len {hdr_len} exceeds file len {}",
                mmap.len()
            )));
        }
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..8 + hdr_len])?;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let meta: StTensorMeta = serde_json::from_value(v)?;
            tensors.insert(k, meta);
        }
        Ok(Self {
            mmap,
            data_start: 8 + hdr_len,
            tensors,
        })
    }

    pub fn tensor_bytes(&self, meta: &StTensorMeta) -> &[u8] {
        let s = self.data_start + meta.data_offsets[0];
        let e = self.data_start + meta.data_offsets[1];
        &self.mmap[s..e]
    }
}
