//! Bit-identical reimplementation of the pieces of numpy's PCG64 bit generator
//! and its bounded-uint32 sampler that `Generator.integers(0, c, size=...,
//! dtype=np.int32)` uses, verified against numpy 2.4.6
//! (numpy/random/src/pcg64/pcg64.h, numpy/random/src/distributions/distributions.c,
//! numpy/random/_bounded_integers.pyx.in, numpy/random/_generator.pyx).
//!
//! Assumptions specific to this call site (all true for `rng.integers(0, c,
//! size=(n_boot, c), dtype=np.int32)` as used by `condition.score._boot_knn_mean`):
//! - `low = 0`, so the sampler's `off` is always 0 and is not represented here.
//! - `Generator.integers` hard-codes `_masked = False`
//!   (numpy/random/_generator.pyx), so the unmasked Lemire path is the only
//!   one implemented -- not the masked/rejection path RandomState.randint uses.
//! - The bit generator is PCG64 (not PCG64DXSM); `rng.bit_generator.state`
//!   for PCG64 is `{'bit_generator': 'PCG64', 'state': {'state': int, 'inc':
//!   int}, 'has_uint32': int, 'uinteger': int}`, with `state`/`inc` the full
//!   128-bit LCG state/increment (`numpy/random/_pcg64.pyx`, `state` property).

/// `PCG_DEFAULT_MULTIPLIER_128` (pcg64.h): high 64 bits
/// `2549297995355413924`, low 64 bits `4865540595714422341`.
const MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// One PCG64 stream: the 128-bit LCG state/increment plus the `next_uint32`
/// buffering state (`pcg64_state` in pcg64.h: `has_uint32`/`uinteger`).
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    pub fn from_state(state: u128, inc: u128, has_uint32: bool, uinteger: u32) -> Self {
        Pcg64 { state, inc, has_uint32, uinteger }
    }

    /// `state`, `inc`, `has_uint32`, `uinteger` as numpy's `PCG64.state` dict
    /// would report them (128-bit state/inc as two u64 halves each).
    pub fn export(&self) -> (u128, u128, bool, u32) {
        (self.state, self.inc, self.has_uint32, self.uinteger)
    }

    /// `pcg_setseq_128_xsl_rr_64_random_r`: advance the 128-bit LCG
    /// (`state = state * MULT + inc mod 2^128`), THEN output XSL-RR
    /// (`rotr64(hi ^ lo, hi >> 58)`) on the newly advanced state --
    /// numpy's PCG64 advances before it outputs, never the other way round.
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    /// `pcg64_next32`: a `next_uint64` is split into two 32-bit halves --
    /// the low half is returned immediately, the high half is buffered
    /// (`has_uint32`/`uinteger`) and handed out on the following call before
    /// any further advance happens.
    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }

    /// `buffered_bounded_lemire_uint32` from distributions.c, specialised to
    /// `off = 0`: returns a value in `[0, rng]` inclusive (so for
    /// `rng.integers(0, c, dtype=np.int32)`, call with `rng = c - 1`).
    ///
    /// Mirrors `random_bounded_uint32_fill`'s dispatch: `rng == 0` returns 0
    /// and consumes NO random state at all (matches numpy exactly -- a draw
    /// with `c == 1` never touches the generator); `rng == 0xFFFFFFFF` can't
    /// be represented by Lemire's `rng + 1` (would overflow to 0), so numpy
    /// falls back to a bare `next_uint32`.
    #[inline]
    pub fn bounded_u32(&mut self, rng: u32) -> u32 {
        if rng == 0 {
            return 0;
        }
        if rng == 0xFFFF_FFFF {
            return self.next_u32();
        }
        let rng_excl = rng + 1;
        let mut m = (self.next_u32() as u64) * (rng_excl as u64);
        let mut leftover = (m & 0xFFFF_FFFF) as u32;
        if leftover < rng_excl {
            // `rng_excl` is a simple upper bound for the exact threshold
            // (distributions.c comment, kept verbatim).
            let threshold = (u32::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u32() as u64) * (rng_excl as u64);
                leftover = (m & 0xFFFF_FFFF) as u32;
            }
        }
        (m >> 32) as u32
    }
}
