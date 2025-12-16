//! SIMD-accelerated query engine for BlitzLog
//!
//! This module provides high-performance filtering and scanning operations
//! using SIMD intrinsics where available, with scalar fallbacks.
//!
//! # Architecture
//!
//! The query engine processes data in three stages:
//! 1. **Chunk filtering**: Skip entire chunks using header metadata
//! 2. **SIMD scanning**: Process 4-8 values at a time with vector operations
//! 3. **Scalar tail**: Handle remaining elements that don't fill a vector
//!
//! # SIMD Support
//!
//! - **x86_64 with AVX2**: Process 4 x u64 values at a time
//! - **Fallback**: Scalar processing for other architectures

use std::sync::Arc;
use crate::codecs::LogLevel;
use crate::storage::{Chunk, LogEntry, LogStore};
use serde::{Deserialize, Serialize};

// ============================================================================
// Query Types
// ============================================================================

/// A query against the log store
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Query {
    /// Start of time range (inclusive)
    #[serde(default)]
    pub time_start: Option<u64>,
    
    /// End of time range (inclusive)
    #[serde(default)]
    pub time_end: Option<u64>,
    
    /// Filter by log levels
    #[serde(default)]
    pub levels: Vec<u8>,
    
    /// Filter by message IDs
    #[serde(default)]
    pub message_ids: Vec<u32>,
    
    /// Maximum number of results to return
    #[serde(default)]
    pub limit: Option<usize>,
    
    /// Offset for pagination
    #[serde(default)]
    pub offset: Option<usize>,
}

impl Query {
    /// Creates a new query with default settings (match all)
    pub fn new() -> Self {
        Self {
            time_start: None,
            time_end: None,
            levels: Vec::new(),
            message_ids: Vec::new(),
            limit: None,
            offset: None,
        }
    }

    /// Sets the time range
    pub fn time_range(mut self, start: u64, end: u64) -> Self {
        self.time_start = Some(start);
        self.time_end = Some(end);
        self
    }

    /// Adds a log level filter
    pub fn level(mut self, level: LogLevel) -> Self {
        self.levels.push(level as u8);
        self
    }

    /// Sets the result limit
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Sets the offset for pagination
    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = Some(offset);
        self
    }
}

impl Default for Query {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of a query execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    /// Matching log entries
    pub entries: Vec<QueryResultEntry>,
    
    /// Total number of matches (before limit/offset)
    pub total_matches: usize,
    
    /// Number of chunks scanned
    pub chunks_scanned: usize,
    
    /// Number of chunks skipped via header filtering
    pub chunks_skipped: usize,
    
    /// Query execution time in microseconds
    pub execution_time_us: u64,
}

/// A single entry in the query result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResultEntry {
    pub timestamp: u64,
    pub level: u8,
    pub message_id: u32,
}

impl From<&LogEntry> for QueryResultEntry {
    fn from(entry: &LogEntry) -> Self {
        Self {
            timestamp: entry.timestamp,
            level: entry.level as u8,
            message_id: entry.message_id,
        }
    }
}

// ============================================================================
// SIMD Timestamp Filtering
// ============================================================================

/// Filter mask indicating which entries passed the filter (1 = pass, 0 = fail)
pub type FilterMask = Vec<u8>;

/// Filters timestamps using SIMD instructions (AVX2 on x86_64).
///
/// Returns a bitmask where 1 indicates the timestamp is in range.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub fn simd_filter_timestamps_in_range(
    timestamps: &[u64],
    start: u64,
    end: u64,
    mask_out: &mut FilterMask,
) {
    use std::arch::x86_64::*;

    mask_out.clear();
    mask_out.resize(timestamps.len(), 0);

    if start > end || timestamps.is_empty() {
        return;
    }

    let len = timestamps.len();
    let mut i = 0;

    unsafe {
        // Broadcast start and end values to all lanes
        let start_v = _mm256_set1_epi64x(start as i64);
        let end_v = _mm256_set1_epi64x(end as i64);
        let one = _mm256_set1_epi64x(1);

        // Process 4 u64 values at a time
        while i + 4 <= len {
            let ptr = timestamps.as_ptr().add(i) as *const __m256i;
            let vals = _mm256_loadu_si256(ptr);

            // Compare: vals >= start  =>  vals > (start - 1)
            // We need to handle the case where start = 0
            let ge_start = if start == 0 {
                _mm256_set1_epi64x(-1) // All true
            } else {
                let start_minus_1 = _mm256_sub_epi64(start_v, one);
                _mm256_cmpgt_epi64(vals, start_minus_1)
            };

            // Compare: vals <= end  =>  (end + 1) > vals
            // Handle overflow: if end == u64::MAX, all values pass
            let le_end = if end == u64::MAX {
                _mm256_set1_epi64x(-1) // All true
            } else {
                let end_plus_1 = _mm256_add_epi64(end_v, one);
                _mm256_cmpgt_epi64(end_plus_1, vals)
            };

            // Combine conditions
            let in_range = _mm256_and_si256(ge_start, le_end);

            // Extract bitmask (each bit represents one 64-bit lane)
            let bitmask = _mm256_movemask_pd(std::mem::transmute(in_range)) as u8;

            // Set mask values
            for j in 0..4 {
                if (bitmask & (1 << j)) != 0 {
                    mask_out[i + j] = 1;
                }
            }

            i += 4;
        }
    }

    // Scalar tail
    while i < len {
        if timestamps[i] >= start && timestamps[i] <= end {
            mask_out[i] = 1;
        }
        i += 1;
    }
}

/// Scalar fallback for timestamp filtering
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub fn simd_filter_timestamps_in_range(
    timestamps: &[u64],
    start: u64,
    end: u64,
    mask_out: &mut FilterMask,
) {
    scalar_filter_timestamps_in_range(timestamps, start, end, mask_out);
}

/// Scalar timestamp filtering (always available)
pub fn scalar_filter_timestamps_in_range(
    timestamps: &[u64],
    start: u64,
    end: u64,
    mask_out: &mut FilterMask,
) {
    mask_out.clear();
    mask_out.resize(timestamps.len(), 0);

    for (i, &ts) in timestamps.iter().enumerate() {
        if ts >= start && ts <= end {
            mask_out[i] = 1;
        }
    }
}

/// Filters log levels against a set of allowed levels
pub fn filter_levels(
    levels: &[LogLevel],
    allowed: &[LogLevel],
    mask_out: &mut FilterMask,
) {
    mask_out.clear();
    mask_out.resize(levels.len(), 0);

    if allowed.is_empty() {
        // No filter = accept all
        mask_out.fill(1);
        return;
    }

    // Build a bitmask of allowed levels for O(1) lookup
    let mut allowed_mask: u8 = 0;
    for &level in allowed {
        allowed_mask |= 1 << (level as u8);
    }

    for (i, &level) in levels.iter().enumerate() {
        if (allowed_mask & (1 << (level as u8))) != 0 {
            mask_out[i] = 1;
        }
    }
}

/// Combines two filter masks with AND operation
pub fn combine_masks_and(mask_a: &FilterMask, mask_b: &FilterMask, out: &mut FilterMask) {
    out.clear();
    let len = mask_a.len().min(mask_b.len());
    out.reserve(len);

    // SIMD-friendly loop (compiler should auto-vectorize)
    for i in 0..len {
        out.push(mask_a[i] & mask_b[i]);
    }
}

/// Counts the number of 1s in a mask
pub fn count_matches(mask: &FilterMask) -> usize {
    mask.iter().filter(|&&b| b == 1).count()
}

/// Extracts indices where mask is 1
pub fn extract_matching_indices(mask: &FilterMask) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &b)| if b == 1 { Some(i) } else { None })
        .collect()
}

// ============================================================================
// Query Executor
// ============================================================================

/// Executes queries against the log store
pub struct QueryExecutor<'a> {
    store: &'a LogStore,
}

impl<'a> QueryExecutor<'a> {
    /// Creates a new query executor
    pub fn new(store: &'a LogStore) -> Self {
        Self { store }
    }

    /// Executes a query and returns the results
    pub fn execute(&self, query: &Query) -> QueryResult {
        let start_time = std::time::Instant::now();

        let time_start = query.time_start.unwrap_or(0);
        let time_end = query.time_end.unwrap_or(u64::MAX);

        // Convert level filter
        let level_filter: Vec<LogLevel> = query
            .levels
            .iter()
            .filter_map(|&l| LogLevel::from_u8(l))
            .collect();

        let chunks = self.store.get_chunks();
        let mut all_entries = Vec::new();
        let mut chunks_scanned = 0;
        let mut chunks_skipped = 0;

        // Reusable buffers for filtering
        let mut time_mask = FilterMask::new();
        let mut level_mask = FilterMask::new();
        let mut combined_mask = FilterMask::new();

        for chunk in &chunks {
            // Stage 1: Header-based filtering
            if !chunk.header.overlaps_time_range(time_start, time_end) {
                chunks_skipped += 1;
                continue;
            }

            // Check level filter against chunk's level bitmap
            if !level_filter.is_empty() {
                let mut has_matching_level = false;
                for &level in &level_filter {
                    if chunk.header.contains_level(level) {
                        has_matching_level = true;
                        break;
                    }
                }
                if !has_matching_level {
                    chunks_skipped += 1;
                    continue;
                }
            }

            chunks_scanned += 1;

            // Stage 2: Decode and filter within chunk
            let timestamps = match chunk.decode_timestamps() {
                Ok(ts) => ts,
                Err(_) => continue,
            };

            let levels = chunk.decode_levels();

            // Apply timestamp filter
            simd_filter_timestamps_in_range(&timestamps, time_start, time_end, &mut time_mask);

            // Apply level filter
            filter_levels(&levels, &level_filter, &mut level_mask);

            // Combine masks
            combine_masks_and(&time_mask, &level_mask, &mut combined_mask);

            // Extract matching entries
            let entries = match chunk.read_entries() {
                Ok(e) => e,
                Err(_) => continue,
            };

            for (i, &matched) in combined_mask.iter().enumerate() {
                if matched == 1 {
                    // Apply message ID filter if present
                    if !query.message_ids.is_empty() {
                        if !query.message_ids.contains(&entries[i].message_id) {
                            continue;
                        }
                    }
                    all_entries.push(QueryResultEntry::from(&entries[i]));
                }
            }
        }

        let total_matches = all_entries.len();

        // Apply offset and limit
        let offset = query.offset.unwrap_or(0);
        let limit = query.limit.unwrap_or(all_entries.len());

        let entries: Vec<QueryResultEntry> = all_entries
            .into_iter()
            .skip(offset)
            .take(limit)
            .collect();

        let execution_time = start_time.elapsed();

        QueryResult {
            entries,
            total_matches,
            chunks_scanned,
            chunks_skipped,
            execution_time_us: execution_time.as_micros() as u64,
        }
    }

    /// Executes a time range query (optimized path)
    pub fn query_time_range(&self, start: u64, end: u64, limit: usize) -> QueryResult {
        let query = Query::new().time_range(start, end).limit(limit);
        self.execute(&query)
    }

    /// Counts entries matching a query without returning them
    pub fn count(&self, query: &Query) -> usize {
        // Create a query without limit to get the full count
        let mut count_query = query.clone();
        count_query.limit = None;
        count_query.offset = None;
        
        self.execute(&count_query).total_matches
    }
}

// ============================================================================
// Parallel Query Support
// ============================================================================

/// Processes chunks in parallel using a thread pool
#[cfg(feature = "std")]
pub fn parallel_scan_chunks(
    chunks: &[Arc<Chunk>],
    time_start: u64,
    time_end: u64,
    level_filter: &[LogLevel],
    num_threads: usize,
) -> Vec<QueryResultEntry> {
    use std::sync::mpsc;
    use std::thread;

    if chunks.is_empty() {
        return Vec::new();
    }

    let (tx, rx) = mpsc::channel();
    let chunk_per_thread = (chunks.len() + num_threads - 1) / num_threads;

    let level_filter = level_filter.to_vec();

    let handles: Vec<_> = chunks
        .chunks(chunk_per_thread)
        .map(|chunk_slice| {
            let tx = tx.clone();
            let chunks: Vec<Arc<Chunk>> = chunk_slice.to_vec();
            let levels = level_filter.clone();

            thread::spawn(move || {
                let mut results = Vec::new();
                let mut time_mask = FilterMask::new();
                let mut level_mask = FilterMask::new();
                let mut combined_mask = FilterMask::new();

                for chunk in chunks {
                    if !chunk.header.overlaps_time_range(time_start, time_end) {
                        continue;
                    }

                    let timestamps = match chunk.decode_timestamps() {
                        Ok(ts) => ts,
                        Err(_) => continue,
                    };

                    let decoded_levels = chunk.decode_levels();
                    
                    simd_filter_timestamps_in_range(
                        &timestamps,
                        time_start,
                        time_end,
                        &mut time_mask,
                    );
                    filter_levels(&decoded_levels, &levels, &mut level_mask);
                    combine_masks_and(&time_mask, &level_mask, &mut combined_mask);

                    if let Ok(entries) = chunk.read_entries() {
                        for (i, &matched) in combined_mask.iter().enumerate() {
                            if matched == 1 {
                                results.push(QueryResultEntry::from(&entries[i]));
                            }
                        }
                    }
                }

                tx.send(results).ok();
            })
        })
        .collect();

    drop(tx); // Close the sender so rx.iter() terminates

    let mut all_results = Vec::new();
    for partial in rx {
        all_results.extend(partial);
    }

    // Wait for all threads to complete
    for handle in handles {
        handle.join().ok();
    }

    all_results
}

// ============================================================================
// Aggregation Functions
// ============================================================================

/// Count of entries by log level
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LevelCounts {
    pub trace: u64,
    pub debug: u64,
    pub info: u64,
    pub warn: u64,
    pub error: u64,
    pub fatal: u64,
}

/// Counts entries by log level across all entries
pub fn count_by_level(entries: &[QueryResultEntry]) -> LevelCounts {
    let mut counts = LevelCounts::default();

    for entry in entries {
        match entry.level {
            0 => counts.trace += 1,
            1 => counts.debug += 1,
            2 => counts.info += 1,
            3 => counts.warn += 1,
            4 => counts.error += 1,
            5 => counts.fatal += 1,
            _ => {}
        }
    }

    counts
}

/// Time bucket for histogram aggregation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeBucket {
    pub start: u64,
    pub end: u64,
    pub count: u64,
}

/// Creates a histogram of entries over time
pub fn histogram_by_time(entries: &[QueryResultEntry], bucket_size: u64) -> Vec<TimeBucket> {
    if entries.is_empty() || bucket_size == 0 {
        return Vec::new();
    }

    let min_ts = entries.iter().map(|e| e.timestamp).min().unwrap_or(0);
    let max_ts = entries.iter().map(|e| e.timestamp).max().unwrap_or(0);

    let num_buckets = ((max_ts - min_ts) / bucket_size + 1) as usize;
    let mut buckets: Vec<TimeBucket> = (0..num_buckets)
        .map(|i| {
            let start = min_ts + (i as u64) * bucket_size;
            TimeBucket {
                start,
                end: start + bucket_size - 1,
                count: 0,
            }
        })
        .collect();

    for entry in entries {
        let bucket_idx = ((entry.timestamp - min_ts) / bucket_size) as usize;
        if bucket_idx < buckets.len() {
            buckets[bucket_idx].count += 1;
        }
    }

    buckets
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::LogEntry;

    fn create_test_store() -> LogStore {
        let store = LogStore::new();
        
        let entries: Vec<LogEntry> = (0..100)
            .map(|i| LogEntry::new(1000 + i * 10, LogLevel::Info, i as u32))
            .collect();
        
        store.append(&entries).unwrap();
        store.flush();
        
        // Add some warn/error entries
        let mixed_entries = vec![
            LogEntry::new(2000, LogLevel::Warn, 100),
            LogEntry::new(2010, LogLevel::Error, 101),
            LogEntry::new(2020, LogLevel::Info, 102),
        ];
        store.append(&mixed_entries).unwrap();
        store.flush();
        
        store
    }

    #[test]
    fn test_scalar_timestamp_filter() {
        let timestamps: Vec<u64> = (0..100).map(|i| i * 10).collect();
        let mut mask = FilterMask::new();
        
        scalar_filter_timestamps_in_range(&timestamps, 200, 500, &mut mask);
        
        // Timestamps 200, 210, ..., 500 should match (31 values)
        let matches = count_matches(&mask);
        assert_eq!(matches, 31);
    }

    #[test]
    fn test_simd_timestamp_filter() {
        let timestamps: Vec<u64> = (0..1000).map(|i| i * 10).collect();
        let mut mask = FilterMask::new();
        
        simd_filter_timestamps_in_range(&timestamps, 1000, 5000, &mut mask);
        
        // Timestamps 1000, 1010, ..., 5000 should match
        let matches = count_matches(&mask);
        assert_eq!(matches, 401);
    }

    #[test]
    fn test_level_filter() {
        let levels = vec![
            LogLevel::Info,
            LogLevel::Warn,
            LogLevel::Error,
            LogLevel::Info,
            LogLevel::Debug,
        ];
        let mut mask = FilterMask::new();
        
        filter_levels(&levels, &[LogLevel::Warn, LogLevel::Error], &mut mask);
        
        let indices = extract_matching_indices(&mask);
        assert_eq!(indices, vec![1, 2]);
    }

    #[test]
    fn test_combine_masks() {
        let mask_a: FilterMask = vec![1, 1, 0, 1, 0];
        let mask_b: FilterMask = vec![1, 0, 0, 1, 1];
        let mut combined = FilterMask::new();
        
        combine_masks_and(&mask_a, &mask_b, &mut combined);
        
        assert_eq!(combined, vec![1, 0, 0, 1, 0]);
    }

    #[test]
    fn test_query_executor_basic() {
        let store = create_test_store();
        let executor = QueryExecutor::new(&store);
        
        let query = Query::new().time_range(1000, 1500);
        let result = executor.execute(&query);
        
        assert!(result.entries.len() > 0);
        assert!(result.chunks_scanned > 0);
    }

    #[test]
    fn test_query_executor_level_filter() {
        let store = create_test_store();
        let executor = QueryExecutor::new(&store);
        
        let query = Query::new().level(LogLevel::Error);
        let result = executor.execute(&query);
        
        for entry in &result.entries {
            assert_eq!(entry.level, LogLevel::Error as u8);
        }
    }

    #[test]
    fn test_query_limit_offset() {
        let store = create_test_store();
        let executor = QueryExecutor::new(&store);
        
        let query = Query::new().limit(10).offset(5);
        let result = executor.execute(&query);
        
        assert!(result.entries.len() <= 10);
    }

    #[test]
    fn test_count_by_level() {
        let entries = vec![
            QueryResultEntry { timestamp: 1000, level: 2, message_id: 1 },
            QueryResultEntry { timestamp: 1001, level: 3, message_id: 2 },
            QueryResultEntry { timestamp: 1002, level: 2, message_id: 3 },
            QueryResultEntry { timestamp: 1003, level: 4, message_id: 4 },
        ];
        
        let counts = count_by_level(&entries);
        
        assert_eq!(counts.info, 2);
        assert_eq!(counts.warn, 1);
        assert_eq!(counts.error, 1);
    }

    #[test]
    fn test_histogram_by_time() {
        let entries: Vec<QueryResultEntry> = (0..100)
            .map(|i| QueryResultEntry {
                timestamp: 1000 + i * 10,
                level: 2,
                message_id: i as u32,
            })
            .collect();
        
        let buckets = histogram_by_time(&entries, 100);
        
        assert!(buckets.len() > 0);
        let total: u64 = buckets.iter().map(|b| b.count).sum();
        assert_eq!(total, 100);
    }
}
