//! MD5 (RFC 1321) for the STREAMINFO signature, written for a short dependency chain.
//!
//! MD5 is one long chain of dependent operations, so its speed is set by the latency from the word `b` of one round
//! to the next. Following the tricks collected in <https://github.com/animetosho/md5-optimisation> (MIT/Apache-2.0):
//! - G rounds: `G(b, c, d) = (d & b) | (!d & c)`; the two parts never share a bit, so the OR is an addition and
//!   `!d & c` can be added to `a` before `b` is known; `b` then only goes through one AND before joining `a`.
//! - All rounds add the message word and round constant to `a` first (off the critical path).
//!
//! LLVM would reassociate these sums and move the round constant behind the `b` term, back onto the critical path;
//! an empty `asm!` (`opaque`, no instruction) pins the part computed before `b`. Everything else is plain Rust.
//! Checked against the RFC 1321 test vectors and, in the tests, against the `md-5` crate on random data.

/// Incremental MD5.
#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    /// Bytes hashed so far (the length goes into the padding).
    length: u64,
    /// A partial block waiting for more input.
    buffer: [u8; 64],
    buffered: usize,
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5 {
    pub fn new() -> Self {
        Self { state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476], length: 0, buffer: [0; 64], buffered: 0 }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        if self.buffered > 0 {
            let take = (64 - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered < 64 {
                return;
            }
            let block = self.buffer;
            compress(&mut self.state, &block);
            self.buffered = 0;
        }
        let mut blocks = data.chunks_exact(64);
        for block in &mut blocks {
            compress(&mut self.state, block.try_into().expect("64 bytes"));
        }
        let rest = blocks.remainder();
        self.buffer[..rest.len()].copy_from_slice(rest);
        self.buffered = rest.len();
    }

    pub fn finalize(mut self) -> [u8; 16] {
        let bits = self.length.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        // Pad to 56 bytes mod 64, then the length in bits (little endian).
        let pad_len = if self.buffered < 56 { 56 - self.buffered } else { 120 - self.buffered };
        let length = self.length;
        self.update(&pad[..pad_len]);
        self.update(&bits.to_le_bytes());
        self.length = length;
        debug_assert_eq!(self.buffered, 0);
        let mut out = [0u8; 16];
        for (o, s) in out.chunks_exact_mut(4).zip(self.state) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// MD5 of `data` in one call.
    #[cfg(test)]
    pub fn digest(data: &[u8]) -> [u8; 16] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

/// Round constants: `floor(abs(sin(i + 1)) * 2^32)`.
const K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

/// Returns `x` unchanged, but the compiler cannot see through it: the sum computed so far stays as it is instead
/// of being reassociated with the terms that depend on `b`. Generates no instruction.
#[inline(always)]
fn opaque(x: u32) -> u32 {
    let mut x = x;
    // SAFETY: an empty instruction template (only a comment naming the register); the value stays where it is.
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        core::arch::asm!("/* {0:e} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("/* {0:w} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    #[cfg(target_arch = "arm")]
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

#[inline(always)]
fn f_round(a: u32, b: u32, c: u32, d: u32, mk: u32, s: u32) -> u32 {
    // F(b, c, d) = d ^ (b & (c ^ d)): `c ^ d` is ready before `b`.
    let a = opaque(a.wrapping_add(mk));
    a.wrapping_add(d ^ (b & (c ^ d))).rotate_left(s).wrapping_add(b)
}

#[inline(always)]
fn g_round(a: u32, b: u32, c: u32, d: u32, mk: u32, s: u32) -> u32 {
    // G(b, c, d) = (d & b) + (!d & c): add the part without `b` first.
    let a = opaque(a.wrapping_add(mk).wrapping_add(!d & c));
    a.wrapping_add(d & b).rotate_left(s).wrapping_add(b)
}

#[inline(always)]
fn h_round(a: u32, b: u32, c: u32, d: u32, mk: u32, s: u32) -> u32 {
    let a = opaque(a.wrapping_add(mk));
    a.wrapping_add(b ^ (c ^ d)).rotate_left(s).wrapping_add(b)
}

#[inline(always)]
fn i_round(a: u32, b: u32, c: u32, d: u32, mk: u32, s: u32) -> u32 {
    // I(b, c, d) = c ^ (b | !d).
    let a = opaque(a.wrapping_add(mk));
    a.wrapping_add(c ^ (b | !d)).rotate_left(s).wrapping_add(b)
}

fn compress(state: &mut [u32; 4], block: &[u8; 64]) {
    let mut m = [0u32; 16];
    for (w, b) in m.iter_mut().zip(block.chunks_exact(4)) {
        *w = u32::from_le_bytes(b.try_into().expect("4 bytes"));
    }
    let [mut a, mut b, mut c, mut d] = *state;
    macro_rules! four {
        ($f:ident, $i:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr) => {
            a = $f(a, b, c, d, m[$x0].wrapping_add(K[$i]), $s0);
            d = $f(d, a, b, c, m[$x1].wrapping_add(K[$i + 1]), $s1);
            c = $f(c, d, a, b, m[$x2].wrapping_add(K[$i + 2]), $s2);
            b = $f(b, c, d, a, m[$x3].wrapping_add(K[$i + 3]), $s3);
        };
    }
    four!(f_round, 0, 0, 1, 2, 3, 7, 12, 17, 22);
    four!(f_round, 4, 4, 5, 6, 7, 7, 12, 17, 22);
    four!(f_round, 8, 8, 9, 10, 11, 7, 12, 17, 22);
    four!(f_round, 12, 12, 13, 14, 15, 7, 12, 17, 22);
    four!(g_round, 16, 1, 6, 11, 0, 5, 9, 14, 20);
    four!(g_round, 20, 5, 10, 15, 4, 5, 9, 14, 20);
    four!(g_round, 24, 9, 14, 3, 8, 5, 9, 14, 20);
    four!(g_round, 28, 13, 2, 7, 12, 5, 9, 14, 20);
    four!(h_round, 32, 5, 8, 11, 14, 4, 11, 16, 23);
    four!(h_round, 36, 1, 4, 7, 10, 4, 11, 16, 23);
    four!(h_round, 40, 13, 0, 3, 6, 4, 11, 16, 23);
    four!(h_round, 44, 9, 12, 15, 2, 4, 11, 16, 23);
    four!(i_round, 48, 0, 7, 14, 5, 6, 10, 15, 21);
    four!(i_round, 52, 12, 3, 10, 1, 6, 10, 15, 21);
    four!(i_round, 56, 8, 15, 6, 13, 6, 10, 15, 21);
    four!(i_round, 60, 4, 11, 2, 9, 6, 10, 15, 21);
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

#[cfg(test)]
mod tests {
    use super::Md5;

    fn hex(d: [u8; 16]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn rfc1321_vectors() {
        let cases: [(&str, &str); 7] = [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            ("abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"),
            ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", "d174ab98d277d9f5a5611c2c9f419d9f"),
            (
                "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
        ];
        for (input, want) in cases {
            assert_eq!(hex(Md5::digest(input.as_bytes())), want, "{input:?}");
        }
    }

    /// Every length around the block and padding boundaries, fed whole and in uneven pieces.
    #[test]
    fn matches_md5_crate() {
        use md5::Digest;
        let mut x = 0x1234_5678_9abc_def0u64;
        let data: Vec<u8> = (0..5000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        for len in (0..300).chain([511, 512, 513, 1000, 4095, 4096, 4097, 5000]) {
            let want: [u8; 16] = md5::Md5::digest(&data[..len]).into();
            assert_eq!(Md5::digest(&data[..len]), want, "length {len}");
            for piece in [1usize, 3, 63, 64, 65, 200] {
                let mut h = Md5::new();
                for chunk in data[..len].chunks(piece) {
                    h.update(chunk);
                }
                assert_eq!(h.finalize(), want, "length {len}, pieces of {piece}");
            }
        }
    }
}
