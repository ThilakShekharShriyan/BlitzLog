//! Bloom filters for fast message ID lookups.
//!
//! A Bloom filter is a space-efficient probabilistic data structure
//! that can quickly tell if an element is definitely NOT in a set,
//! or POSSIBLY in a set (with configurable false positive rate).
//!
//! This is useful for quickly skipping chunks that definitely don't
//! contain a given message ID, avoiding expensive decompression.

use siphasher::sip::SipHasher13;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

/// Default false positive rate (1%)
const DEFAULT_FP_RATE: f64 = 0.01;

/// Bloom filter for fast membership testing
pub struct BloomFilter {
    /// Bit array stored as u64 words
    bits: Vec<AtomicU64>,
    /// Number of hash functions
    num_hashes: u32,
    /// Size in bits
    size_bits: usize,
    /// Number of elements inserted
    count: usize,
}

impl Clone for BloomFilter {
    fn clone(&self) -> Self {
        let bits = self.bits.iter()
            .map(|a| AtomicU64::new(a.load(Ordering::Relaxed)))
            .collect();
        Self {
            bits,
            num_hashes: self.num_hashes,
            size_bits: self.size_bits,
            count: self.count,
        }
    }
}

impl BloomFilter {
    /// Create a new Bloom filter with expected capacity and false positive rate
    pub fn new(expected_items: usize, fp_rate: f64) -> Self {
        let fp_rate = fp_rate.max(0.0001).min(0.5);

        // Calculate optimal size: m = -n*ln(p) / (ln(2)^2)
        let ln2_sq = std::f64::consts::LN_2 * std::f64::consts::LN_2;
        let size_bits = (-(expected_items as f64) * fp_rate.ln() / ln2_sq).ceil() as usize;
        let size_bits = size_bits.max(64);

        // Calculate optimal number of hash functions: k = (m/n) * ln(2)
        let num_hashes = ((size_bits as f64 / expected_items as f64) * std::f64::consts::LN_2)
            .ceil() as u32;
        let num_hashes = num_hashes.max(1).min(20);

        // Round up to u64 words
        let num_words = (size_bits + 63) / 64;
        let bits = (0..num_words).map(|_| AtomicU64::new(0)).collect();

        Self {
            bits,
            num_hashes,
            size_bits,
            count: 0,
        }
    }

    /// Create with default false positive rate (1%)
    pub fn with_capacity(expected_items: usize) -> Self {
        Self::new(expected_items, DEFAULT_FP_RATE)
    }

    /// Create from raw bits (for deserialization)
    pub fn from_raw(bits: Vec<u64>, num_hashes: u32, size_bits: usize, count: usize) -> Self {
        let atomic_bits = bits.into_iter().map(AtomicU64::new).collect();
        Self {
            bits: atomic_bits,
            num_hashes,
            size_bits,
            count,
        }
    }

    /// Insert an item into the filter
    pub fn insert<T: Hash>(&mut self, item: &T) {
        let (h1, h2) = self.hash_pair(item);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            let word_idx = index / 64;
            let bit_idx = index % 64;
            self.bits[word_idx].fetch_or(1 << bit_idx, Ordering::Relaxed);
        }

        self.count += 1;
    }

    /// Insert a u64 value (optimized path)
    pub fn insert_u64(&mut self, value: u64) {
        let (h1, h2) = self.hash_pair_u64(value);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            let word_idx = index / 64;
            let bit_idx = index % 64;
            self.bits[word_idx].fetch_or(1 << bit_idx, Ordering::Relaxed);
        }

        self.count += 1;
    }

    /// Check if an item might be in the filter
    /// Returns false if definitely not present, true if possibly present
    pub fn might_contain<T: Hash>(&self, item: &T) -> bool {
        let (h1, h2) = self.hash_pair(item);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            let word_idx = index / 64;
            let bit_idx = index % 64;
            let word = self.bits[word_idx].load(Ordering::Relaxed);
            if (word >> bit_idx) & 1 == 0 {
                return false;
            }
        }

        true
    }

    /// Check if a u64 value might be in the filter (optimized path)
    pub fn might_contain_u64(&self, value: u64) -> bool {
        let (h1, h2) = self.hash_pair_u64(value);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            let word_idx = index / 64;
            let bit_idx = index % 64;
            let word = self.bits[word_idx].load(Ordering::Relaxed);
            if (word >> bit_idx) & 1 == 0 {
                return false;
            }
        }

        true
    }

    /// Get the number of items inserted
    pub fn count(&self) -> usize {
        self.count
    }

    /// Get the size in bits
    pub fn size_bits(&self) -> usize {
        self.size_bits
    }

    /// Get the size in bytes
    pub fn size_bytes(&self) -> usize {
        self.bits.len() * 8
    }

    /// Get the number of hash functions
    pub fn num_hashes(&self) -> u32 {
        self.num_hashes
    }

    /// Estimate current false positive rate
    pub fn estimated_fp_rate(&self) -> f64 {
        // FP rate ≈ (1 - e^(-k*n/m))^k
        let k = self.num_hashes as f64;
        let n = self.count as f64;
        let m = self.size_bits as f64;

        (1.0 - (-k * n / m).exp()).powf(k)
    }

    /// Clear the filter
    pub fn clear(&mut self) {
        for word in &self.bits {
            word.store(0, Ordering::Relaxed);
        }
        self.count = 0;
    }

    /// Merge another filter into this one (union)
    pub fn merge(&mut self, other: &BloomFilter) {
        assert_eq!(self.size_bits, other.size_bits);
        assert_eq!(self.num_hashes, other.num_hashes);

        for (a, b) in self.bits.iter().zip(other.bits.iter()) {
            let combined = a.load(Ordering::Relaxed) | b.load(Ordering::Relaxed);
            a.store(combined, Ordering::Relaxed);
        }

        self.count += other.count;
    }

    /// Export raw bits for serialization
    pub fn to_raw(&self) -> (Vec<u64>, u32, usize, usize) {
        let bits: Vec<u64> = self.bits.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        (bits, self.num_hashes, self.size_bits, self.count)
    }

    // Double hashing: h(i) = h1 + i * h2
    fn get_index(&self, h1: u64, h2: u64, i: u32) -> usize {
        let hash = h1.wrapping_add((i as u64).wrapping_mul(h2));
        (hash as usize) % self.size_bits
    }

    fn hash_pair<T: Hash>(&self, item: &T) -> (u64, u64) {
        let mut h1 = SipHasher13::new_with_keys(0, 0);
        item.hash(&mut h1);
        let hash1 = h1.finish();

        let mut h2 = SipHasher13::new_with_keys(1, 1);
        item.hash(&mut h2);
        let hash2 = h2.finish();

        (hash1, hash2)
    }

    fn hash_pair_u64(&self, value: u64) -> (u64, u64) {
        let mut h1 = SipHasher13::new_with_keys(0, 0);
        value.hash(&mut h1);
        let hash1 = h1.finish();

        let mut h2 = SipHasher13::new_with_keys(1, 1);
        value.hash(&mut h2);
        let hash2 = h2.finish();

        (hash1, hash2)
    }
}

impl std::fmt::Debug for BloomFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BloomFilter")
            .field("size_bits", &self.size_bits)
            .field("num_hashes", &self.num_hashes)
            .field("count", &self.count)
            .field("estimated_fp_rate", &self.estimated_fp_rate())
            .finish()
    }
}

/// Counting Bloom filter that supports deletion
pub struct CountingBloomFilter {
    /// Counter array (4 bits per counter)
    counters: Vec<AtomicU64>,
    /// Number of hash functions
    num_hashes: u32,
    /// Size (number of counters)
    size: usize,
    /// Number of elements inserted
    count: usize,
}

impl CountingBloomFilter {
    /// Create a new counting Bloom filter
    pub fn new(expected_items: usize, fp_rate: f64) -> Self {
        let fp_rate = fp_rate.max(0.0001).min(0.5);

        let ln2_sq = std::f64::consts::LN_2 * std::f64::consts::LN_2;
        let size = (-(expected_items as f64) * fp_rate.ln() / ln2_sq).ceil() as usize;
        let size = size.max(16);

        let num_hashes = ((size as f64 / expected_items as f64) * std::f64::consts::LN_2)
            .ceil() as u32;
        let num_hashes = num_hashes.max(1).min(20);

        // 16 counters per u64 (4 bits each)
        let num_words = (size + 15) / 16;
        let counters = (0..num_words).map(|_| AtomicU64::new(0)).collect();

        Self {
            counters,
            num_hashes,
            size,
            count: 0,
        }
    }

    /// Insert an item
    pub fn insert<T: Hash>(&mut self, item: &T) {
        let (h1, h2) = self.hash_pair(item);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            self.increment_counter(index);
        }

        self.count += 1;
    }

    /// Remove an item
    pub fn remove<T: Hash>(&mut self, item: &T) {
        let (h1, h2) = self.hash_pair(item);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            self.decrement_counter(index);
        }

        self.count = self.count.saturating_sub(1);
    }

    /// Check if an item might be present
    pub fn might_contain<T: Hash>(&self, item: &T) -> bool {
        let (h1, h2) = self.hash_pair(item);

        for i in 0..self.num_hashes {
            let index = self.get_index(h1, h2, i);
            if self.get_counter(index) == 0 {
                return false;
            }
        }

        true
    }

    fn get_index(&self, h1: u64, h2: u64, i: u32) -> usize {
        let hash = h1.wrapping_add((i as u64).wrapping_mul(h2));
        (hash as usize) % self.size
    }

    fn get_counter(&self, index: usize) -> u8 {
        let word_idx = index / 16;
        let counter_idx = (index % 16) * 4;
        let word = self.counters[word_idx].load(Ordering::Relaxed);
        ((word >> counter_idx) & 0xF) as u8
    }

    fn increment_counter(&self, index: usize) {
        let word_idx = index / 16;
        let counter_idx = (index % 16) * 4;

        loop {
            let old = self.counters[word_idx].load(Ordering::Relaxed);
            let counter = ((old >> counter_idx) & 0xF) as u8;

            if counter == 15 {
                return; // Saturated
            }

            let mask = 0xF << counter_idx;
            let new = (old & !mask) | (((counter + 1) as u64) << counter_idx);

            if self.counters[word_idx]
                .compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }

    fn decrement_counter(&self, index: usize) {
        let word_idx = index / 16;
        let counter_idx = (index % 16) * 4;

        loop {
            let old = self.counters[word_idx].load(Ordering::Relaxed);
            let counter = ((old >> counter_idx) & 0xF) as u8;

            if counter == 0 {
                return;
            }

            let mask = 0xF << counter_idx;
            let new = (old & !mask) | (((counter - 1) as u64) << counter_idx);

            if self.counters[word_idx]
                .compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }

    fn hash_pair<T: Hash>(&self, item: &T) -> (u64, u64) {
        let mut h1 = SipHasher13::new_with_keys(0, 0);
        item.hash(&mut h1);
        let hash1 = h1.finish();

        let mut h2 = SipHasher13::new_with_keys(1, 1);
        item.hash(&mut h2);
        let hash2 = h2.finish();

        (hash1, hash2)
    }

    /// Get count
    pub fn count(&self) -> usize {
        self.count
    }
}

/// Blocked Bloom filter for better cache performance
pub struct BlockedBloomFilter {
    /// Blocks (each block fits in a cache line)
    blocks: Vec<u64>,
    /// Number of blocks
    num_blocks: usize,
    /// Bits per block (512 = 64 bytes = cache line)
    bits_per_block: usize,
    /// Number of hash functions per block
    num_hashes: u32,
    /// Count
    count: usize,
}

impl BlockedBloomFilter {
    /// Create a new blocked Bloom filter
    pub fn new(expected_items: usize, fp_rate: f64) -> Self {
        let fp_rate = fp_rate.max(0.0001).min(0.5);

        // 512 bits per block (8 u64s = 64 bytes = cache line)
        let bits_per_block = 512;
        let words_per_block = bits_per_block / 64;

        // Calculate total bits needed
        let ln2_sq = std::f64::consts::LN_2 * std::f64::consts::LN_2;
        let total_bits = (-(expected_items as f64) * fp_rate.ln() / ln2_sq).ceil() as usize;

        let num_blocks = (total_bits + bits_per_block - 1) / bits_per_block;
        let num_blocks = num_blocks.max(1);

        // Hashes per block (we only probe within a single block)
        let avg_items_per_block = (expected_items + num_blocks - 1) / num_blocks;
        let num_hashes = ((bits_per_block as f64 / avg_items_per_block as f64)
            * std::f64::consts::LN_2)
            .ceil() as u32;
        let num_hashes = num_hashes.max(1).min(8);

        let blocks = vec![0u64; num_blocks * words_per_block];

        Self {
            blocks,
            num_blocks,
            bits_per_block,
            num_hashes,
            count: 0,
        }
    }

    /// Insert an item
    pub fn insert<T: Hash>(&mut self, item: &T) {
        let (block_idx, h2) = self.hash_to_block(item);
        let block_start = block_idx * 8;

        for i in 0..self.num_hashes {
            let bit_idx = (h2.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15))) as usize
                % self.bits_per_block;
            let word_offset = bit_idx / 64;
            let bit_offset = bit_idx % 64;
            self.blocks[block_start + word_offset] |= 1 << bit_offset;
        }

        self.count += 1;
    }

    /// Check if an item might be present
    pub fn might_contain<T: Hash>(&self, item: &T) -> bool {
        let (block_idx, h2) = self.hash_to_block(item);
        let block_start = block_idx * 8;

        for i in 0..self.num_hashes {
            let bit_idx = (h2.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15))) as usize
                % self.bits_per_block;
            let word_offset = bit_idx / 64;
            let bit_offset = bit_idx % 64;
            if (self.blocks[block_start + word_offset] >> bit_offset) & 1 == 0 {
                return false;
            }
        }

        true
    }

    fn hash_to_block<T: Hash>(&self, item: &T) -> (usize, u64) {
        let mut hasher = SipHasher13::new_with_keys(0, 0);
        item.hash(&mut hasher);
        let hash = hasher.finish();

        let block_idx = (hash as usize) % self.num_blocks;
        let h2 = hash.rotate_right(32);

        (block_idx, h2)
    }

    /// Get count
    pub fn count(&self) -> usize {
        self.count
    }

    /// Get size in bytes
    pub fn size_bytes(&self) -> usize {
        self.blocks.len() * 8
    }
}

/// Per-chunk Bloom filter index for message ID lookups
pub struct ChunkBloomIndex {
    /// Bloom filters by chunk ID
    filters: Vec<(u64, BloomFilter)>,
}

impl ChunkBloomIndex {
    /// Create a new chunk Bloom index
    pub fn new() -> Self {
        Self {
            filters: Vec::new(),
        }
    }

    /// Add a Bloom filter for a chunk
    pub fn add_chunk(&mut self, chunk_id: u64, filter: BloomFilter) {
        self.filters.push((chunk_id, filter));
    }

    /// Create and add a filter for a chunk's message IDs
    pub fn add_chunk_from_ids(&mut self, chunk_id: u64, message_ids: &[u64]) {
        let mut filter = BloomFilter::with_capacity(message_ids.len().max(1));
        for id in message_ids {
            filter.insert_u64(*id);
        }
        self.add_chunk(chunk_id, filter);
    }

    /// Find chunks that might contain a message ID
    pub fn find_candidate_chunks(&self, message_id: u64) -> Vec<u64> {
        self.filters
            .iter()
            .filter(|(_, filter)| filter.might_contain_u64(message_id))
            .map(|(chunk_id, _)| *chunk_id)
            .collect()
    }

    /// Get number of indexed chunks
    pub fn chunk_count(&self) -> usize {
        self.filters.len()
    }

    /// Get total memory usage
    pub fn memory_usage(&self) -> usize {
        self.filters.iter().map(|(_, f)| f.size_bytes()).sum()
    }
}

impl Default for ChunkBloomIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bloom_filter_basic() {
        let mut bf = BloomFilter::with_capacity(1000);

        // Insert some values
        for i in 0..100 {
            bf.insert(&i);
        }

        // Check inserted values
        for i in 0..100 {
            assert!(bf.might_contain(&i), "Should contain {}", i);
        }

        // Check some non-inserted values (some false positives are expected)
        let mut false_positives = 0;
        for i in 1000..2000 {
            if bf.might_contain(&i) {
                false_positives += 1;
            }
        }

        // With 1% FP rate, we expect ~10 false positives in 1000 checks
        assert!(false_positives < 50, "Too many false positives: {}", false_positives);
    }

    #[test]
    fn test_bloom_filter_u64() {
        let mut bf = BloomFilter::with_capacity(100);

        for i in 0u64..50 {
            bf.insert_u64(i);
        }

        for i in 0u64..50 {
            assert!(bf.might_contain_u64(i));
        }
    }

    #[test]
    fn test_bloom_filter_fp_rate() {
        // Test with lower FP rate
        let mut bf = BloomFilter::new(1000, 0.001); // 0.1%

        for i in 0..1000 {
            bf.insert(&i);
        }

        let mut false_positives = 0;
        for i in 10000..20000 {
            if bf.might_contain(&i) {
                false_positives += 1;
            }
        }

        // With 0.1% FP rate, expect ~10 false positives in 10000 checks
        assert!(false_positives < 50);
    }

    #[test]
    fn test_bloom_filter_merge() {
        let mut bf1 = BloomFilter::with_capacity(100);
        let mut bf2 = BloomFilter::with_capacity(100);

        for i in 0..50 {
            bf1.insert(&i);
        }
        for i in 50..100 {
            bf2.insert(&i);
        }

        bf1.merge(&bf2);

        for i in 0..100 {
            assert!(bf1.might_contain(&i));
        }
    }

    #[test]
    fn test_counting_bloom_filter() {
        let mut cbf = CountingBloomFilter::new(100, 0.01);

        cbf.insert(&42);
        cbf.insert(&42);
        cbf.insert(&43);

        assert!(cbf.might_contain(&42));
        assert!(cbf.might_contain(&43));
        assert!(!cbf.might_contain(&44));

        cbf.remove(&42);
        assert!(cbf.might_contain(&42)); // Still there (inserted twice)

        cbf.remove(&42);
        assert!(!cbf.might_contain(&42)); // Now gone
    }

    #[test]
    fn test_blocked_bloom_filter() {
        let mut bbf = BlockedBloomFilter::new(1000, 0.01);

        for i in 0..500 {
            bbf.insert(&i);
        }

        for i in 0..500 {
            assert!(bbf.might_contain(&i));
        }

        // Check false positive rate - should be reasonably low
        // (allowing for some variance in blocked bloom filters)
        let mut fps = 0;
        for i in 5000..6000 {
            if bbf.might_contain(&i) {
                fps += 1;
            }
        }
        // Allow up to 10% FP rate (blocked bloom filters have slightly higher FP)
        assert!(fps < 100, "Too many false positives: {}", fps);
    }

    #[test]
    fn test_chunk_bloom_index() {
        let mut index = ChunkBloomIndex::new();

        // Add some chunks
        index.add_chunk_from_ids(1, &[100, 101, 102, 103]);
        index.add_chunk_from_ids(2, &[200, 201, 202, 203]);
        index.add_chunk_from_ids(3, &[300, 301, 302, 303]);

        // Find candidates
        let candidates = index.find_candidate_chunks(101);
        assert!(candidates.contains(&1));
        assert!(!candidates.contains(&2));
        assert!(!candidates.contains(&3));

        let candidates = index.find_candidate_chunks(202);
        assert!(candidates.contains(&2));
    }

    #[test]
    fn test_bloom_filter_serialization() {
        let mut bf = BloomFilter::with_capacity(100);
        for i in 0..50 {
            bf.insert(&i);
        }

        let (bits, num_hashes, size_bits, count) = bf.to_raw();

        let bf2 = BloomFilter::from_raw(bits, num_hashes, size_bits, count);

        for i in 0..50 {
            assert!(bf2.might_contain(&i));
        }
    }
}
