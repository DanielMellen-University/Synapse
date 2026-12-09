#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn state(self) -> u64 {
        self.0
    }

    pub(crate) fn index(&mut self, upper: usize) -> usize {
        let upper = upper as u64;
        // Discard the short residue range to keep every index equally likely.
        let cutoff = upper.wrapping_neg() % upper;
        loop {
            let value = self.next_u64();
            if value >= cutoff {
                return (value % upper) as usize;
            }
        }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^ (bits >> 31)
    }
}
