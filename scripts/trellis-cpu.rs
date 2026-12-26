// Standalone CPU diagnostic. Compile with rustc -O -C target-cpu=native.
use std::{
    arch::x86_64::*,
    hint::black_box,
    sync::{Arc, Barrier},
    time::Instant,
};
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
}
const N: usize = 49152 * 20;
const R: usize = 13;
fn taps(l: usize) -> (i16, i16) {
    if l == 8 {
        (0x7a00, 0xbd00u16 as i16)
    } else {
        (0x41c0, 0x41c0)
    }
}
unsafe fn decode<const L: usize>(ptr: *const u8, tab: __m512i) -> __m512i {
    let b = _mm_loadu_si128(ptr.cast());
    let a = _mm512_broadcast_i32x4(b);
    let shift = _mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);
    let mut x = _mm512_and_si512(
        _mm512_srlv_epi32(a, shift),
        _mm512_set_epi32(
            0x03030303, 0x03030303, 0x03030303, 0x03030303, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f,
            0x0f0f0f0f, 0x3f3f3f3f, 0x3f3f3f3f, 0x3f3f3f3f, 0x3f3f3f3f, -1, -1, -1, -1,
        ),
    );
    if L == 0 {
        return _mm512_shuffle_epi8(tab, _mm512_and_si512(x, _mm512_set1_epi8(3)));
    }
    let adj = _mm512_broadcast_i32x4(_mm_alignr_epi8::<1>(b, b));
    let (a0, a1) = taps(L);
    // Individual 16-bit products. Discard overflow before extracting the top six bits.
    let mul = |v: __m512i| {
        _mm512_add_epi16(
            _mm512_srli_epi16::<10>(_mm512_mullo_epi16(v, _mm512_set1_epi16(a0))),
            _mm512_srli_epi16::<10>(_mm512_mullo_epi16(v, _mm512_set1_epi16(a1))),
        )
    };
    let byte_mask = _mm512_set1_epi32(0x00ff00ff);
    let left = _mm512_sllv_epi32(
        _mm512_and_si512(adj, byte_mask),
        _mm512_sub_epi32(_mm512_set1_epi32(8), shift),
    );
    let right = _mm512_sllv_epi32(
        _mm512_and_si512(_mm512_srli_epi16::<8>(adj), byte_mask),
        _mm512_sub_epi32(_mm512_set1_epi32(8), shift),
    );
    let lo = mul(_mm512_or_si512(_mm512_and_si512(x, byte_mask), left));
    let hi = mul(_mm512_or_si512(_mm512_srli_epi16::<8>(x), right));
    x = _mm512_or_si512(lo, _mm512_slli_epi16::<8>(hi));
    let inv = _mm512_sub_epi8(_mm512_set1_epi8(126), x);
    let val = _mm512_permutexvar_epi8(_mm512_min_epu8(x, inv), tab);
    _mm512_mask_sub_epi8(
        val,
        _mm512_cmpgt_epi8_mask(x, _mm512_set1_epi8(63)),
        _mm512_setzero_si512(),
        val,
    )
}
unsafe fn run<const L: usize>(bar: Arc<Barrier>, tid: usize) -> Vec<f64> {
    assert_ne!(
        SetThreadAffinityMask(GetCurrentThread(), 1 << (2 * tid + 2)),
        0
    );
    let bytes: Vec<u8> = (0..N * 16)
        .map(|i| (i.wrapping_mul(2654435761) >> 16) as u8)
        .collect();
    let table: [i8; 64] = std::array::from_fn(|i| {
        if L == 0 {
            [0, 7, 13, 20][i % 4]
        } else {
            i as i8 - 63
        }
    });
    let tab = _mm512_loadu_si512(table.as_ptr().cast());
    let act = _mm512_set1_epi8(3);
    for b in bytes.chunks_exact(16).take(1000) {
        let out: [i8; 64] = std::mem::transmute(decode::<L>(b.as_ptr(), tab));
        for i in 0..64 {
            let j = i % 16;
            let v = ((b[j] as usize | ((b[(j + 1) % 16] as usize) << 8)) >> (2 * (i / 16)))
                & ((1 << L.max(2)) - 1);
            let (a, c) = taps(L);
            let z = (((v * a as u16 as usize) & 65535) >> 10)
                + (((v * c as u16 as usize) & 65535) >> 10);
            assert_eq!(
                out[i],
                if L == 0 {
                    table[v]
                } else if z <= 63 {
                    table[z]
                } else {
                    -table[126 - z]
                }
            );
        }
    }
    let mut times = vec![];
    for _ in 0..R {
        bar.wait();
        let start = Instant::now();
        let mut acc = _mm512_setzero_si512();
        for b in black_box(&bytes).chunks_exact(16) {
            let w = decode::<L>(b.as_ptr(), tab);
            let u = if L == 0 {
                w
            } else {
                _mm512_xor_si512(w, _mm512_set1_epi8(-128))
            };
            acc = _mm512_dpbusd_epi32(acc, u, act)
        }
        black_box(acc);
        times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    times
}
fn bench<const L: usize>() {
    let b = Arc::new(Barrier::new(5));
    let workers: Vec<_> = (0..5)
        .map(|i| {
            let b = b.clone();
            std::thread::spawn(move || unsafe { run::<L>(b, i) })
        })
        .collect();
    let mut t = [0f64; R];
    for w in workers {
        for (i, v) in w.join().unwrap().iter().enumerate() {
            t[i] = t[i].max(*v)
        }
    }
    let mut x = t[1..].to_vec();
    x.sort_by(f64::total_cmp);
    println!("[measured] L={L} groups={} scalar_equal=true min_ms={} median_ms={} max_ms={} raw_ms={t:?}",5*N,x[0],(x[5]+x[6])/2.,x[11]);
}
fn main() {
    assert!(is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512vnni"));
    bench::<0>();
    bench::<8>();
    bench::<10>();
}
