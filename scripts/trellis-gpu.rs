use std::time::Instant;
#[link(name = "trellis_viterbi")]
extern "C" {
    fn init(x: *const f32, levels: *const f32, groups: i32) -> i32;
    fn sync_run(groups: i32) -> i32;
    fn finish(b: *mut u8) -> i32;
}
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    fn SetThreadPriority(thread: isize, priority: i32) -> i32;
}
fn main() {
    const GROUPS: i32 = 49152;
    let data: Vec<f32> = (0..GROUPS as u32 * 64)
        .map(|i| (i.wrapping_mul(2654435761) as i32 as f32) * 1e-9)
        .collect();
    let lut: [f32; 256] = std::array::from_fn(|i| {
        let a = ((i * 0x7a00) & 65535) >> 10;
        let b = ((i * 0xbd00) & 65535) >> 10;
        (a + b) as f32 / 20. - 3.15
    });
    unsafe {
        assert_ne!(SetThreadAffinityMask(GetCurrentThread(), 1), 0);
        assert_ne!(SetThreadPriority(GetCurrentThread(), 1), 0);
        assert_eq!(init(data.as_ptr(), lut.as_ptr(), GROUPS), 0);
        assert_eq!(sync_run(GROUPS), 0);
        let mut times = [0.; 9];
        for t in &mut times {
            assert_eq!(sync_run(0), 0);
            let start = Instant::now();
            assert_eq!(sync_run(GROUPS), 0);
            *t = start.elapsed().as_secs_f64() * 1000.;
        }
        let mut bytes = [0u8; 16];
        assert_eq!(finish(bytes.as_mut_ptr()), 0);
        let mut cost = [0f32; 64];
        let mut anchor = 0;
        for pass in 0..2 {
            if pass == 1 {
                cost.fill(1e30);
                cost[anchor] = 0.;
            }
            for &x in &data[..64] {
                cost = std::array::from_fn(|node| {
                    (0..4)
                        .map(|j| {
                            let s = 4 * node + j;
                            let d = x - lut[s];
                            d.mul_add(d, cost[s % 64])
                        })
                        .fold(1e30f32, f32::min)
                });
            }
            if pass == 0 {
                anchor = (0..64)
                    .min_by(|&i, &j| cost[i].total_cmp(&cost[j]))
                    .unwrap();
            }
        }
        let mut err = 0f32;
        for t in 0..64 {
            let w = bytes[t / 4] as usize + 256 * bytes[(t / 4 + 1) % 16] as usize;
            let d = data[t] - lut[(w >> (2 * (t % 4))) & 255];
            err = d.mul_add(d, err);
        }
        assert_eq!(err, cost[anchor]);
        println!("[measured] K2 L8 synthetic two-pass Viterbi + traceback, 3145728 coefficients, first-block scalar cost exact, ms={times:?}");
        times.sort_by(f64::total_cmp);
        println!("[estimate] median_ms={} cold_only_312x28_minutes={} excludes quantization preprocessing, I/O, hot encoding, verification",times[4],times[4]*312.*28.*2./60000.);
    }
}
