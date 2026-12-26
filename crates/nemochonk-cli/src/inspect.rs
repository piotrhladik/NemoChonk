use nemochonk_engine::{
    ffi::{NUM_EXPERTS, NUM_MOE_LAYERS},
    loader::NchonkHeader,
};
use std::{fs::File, io::Read, path::Path};

pub(crate) fn valid(h: &NchonkHeader, len: u64) -> bool {
    h.total_bytes == len
        && h.data_offset >= NchonkHeader::SIZE as u64
        && h.num_experts as usize == NUM_EXPERTS
        && h.num_moe_layers as usize == NUM_MOE_LAYERS
        && h.hot_per_layer.checked_add(h.cold_per_layer) == Some(h.num_experts)
        && h.routing_table_bytes == (NUM_EXPERTS * NUM_MOE_LAYERS * 2) as u64
        && h.data_offset <= h.routing_table_offset
        && h.routing_table_offset
            .checked_add(h.routing_table_bytes)
            .is_some_and(|end| end <= h.dir_offset)
        && h.dir_bytes > 0
        && h.dir_offset.checked_add(h.dir_bytes) == Some(len)
        && h.vram_weight_bytes
            .checked_add(h.ram_cold_bytes)
            .is_some_and(|n| n <= h.routing_table_offset - h.data_offset)
}

pub fn run(path: &Path, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let mut buf = [0; NchonkHeader::SIZE];
    f.read_exact(&mut buf)?;
    let h = NchonkHeader::from_bytes(&buf).ok_or("invalid pack magic/version")?;
    if !valid(&h, f.metadata()?.len()) {
        return Err("invalid pack length, sections or expert counts".into());
    }
    let margin = |flag: &str, bytes: u64| -> Result<Option<i128>, Box<dyn std::error::Error>> {
        if !args.iter().any(|a| a == flag) {
            return Ok(None);
        }
        let mib = crate::get_arg(args, flag)
            .ok_or("missing MiB budget")?
            .parse::<u64>()?;
        Ok(Some(i128::from(mib) * 1048576 - i128::from(bytes)))
    };
    let bank = h.cold_bank_bytes() as u64;
    let ram = margin("--ram-mib", bank)?;
    let gpu = margin("--vram-mib", h.vram_weight_bytes)?;
    println!(
        "{}",
        serde_json::json!({
            "version":h.version,"pack_bytes":h.total_bytes,"moe_layers":h.num_moe_layers,
            "hot_per_layer":h.hot_per_layer,"cold_per_layer":h.cold_per_layer,
            "vram_tier_file_bytes":h.vram_weight_bytes,"ram_tier_file_bytes":h.ram_cold_bytes,
            "cpu_bank_bytes":bank,"ram_minus_bank_bytes":ram,"vram_minus_file_tier_bytes":gpu,
            "scope":"header only, excludes runtime allocations, transformations and driver overhead"
        })
    );
    Ok(())
}

#[test]
fn malformed_sections_are_rejected() {
    let mut b = [0; NchonkHeader::SIZE];
    b[..8].copy_from_slice(b"NCHONK01");
    b[8] = 2;
    let mut h = NchonkHeader::from_bytes(&b).unwrap();
    h.num_experts = 512;
    h.num_moe_layers = 28;
    h.hot_per_layer = 157;
    h.cold_per_layer = 355;
    h.data_offset = 128;
    h.routing_table_offset = 256;
    h.routing_table_bytes = 28672;
    h.dir_offset = 28928;
    h.dir_bytes = 64;
    h.total_bytes = 28992;
    assert!(valid(&h, 28992));
    assert_eq!(h.cold_bank_bytes(), 17588551680);
    assert!(!valid(&h, 28991));
    h.dir_bytes = u64::MAX;
    assert!(!valid(&h, 28992));
}
