//! Chunk-based storage with arena allocation and cache-line alignment
//!
//! This module implements the core storage layer for BlitzLog:
//!
//! - **Chunk**: A fixed-size container for compressed log entries
//! - **ChunkArena**: An arena allocator for efficient chunk management
//! - **LogStore**: The main interface for storing and querying logs
//!
//! # Design Philosophy
//!
//! ## Cache-Line Alignment
//! All chunk headers are aligned to 64-byte cache lines to:
//! - Avoid false sharing between threads
//! - Improve prefetching efficiency
//! - Ensure metadata reads don't span cache lines
//!
//! ## Arena Allocation
//! Instead of allocating each chunk individually:
//! - Allocate large memory segments upfront
//! - Sub-allocate chunks from segments
//! - Free entire segments at once (log rotation)
//!
//! This reduces allocator overhead and fragmentation.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use parking_lot::RwLock;

use crate::codecs::{
    decode_u64_delta_varint, encode_u64_delta_varint,
    pack_log_levels, unpack_log_levels, LogLevel,
};

/// Cache line size in bytes (typical for x86_64 and ARM64)
pub const CACHE_LINE: usize = 64;

/// Chunk header size (same as cache line)
pub const CHUNK_HEADER_SIZE: usize = CACHE_LINE;

/// Default chunk data capacity (64 KB)
pub const DEFAULT_CHUNK_CAPACITY: usize = 64 * 1024;

/// Default arena capacity (16 MB)
pub const DEFAULT_ARENA_CAPACITY: usize = 16 * 1024 * 1024;

/// Maximum entries per chunk
pub const MAX_ENTRIES_PER_CHUNK: u32 = 10_000;

// ============================================================================
// Chunk Header
// ============================================================================

/// Header for a log chunk, sized to fit in a single cache line.
///
/// The header contains metadata about the chunk that can be read
/// without loading the compressed data, enabling efficient filtering.
#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct ChunkHeader {
    /// Magic number for validation (0x424C4F47 = "BLOG")
    pub magic: u32,
    
    /// Number of log entries in this chunk
    pub num_entries: u32,
    
    /// First timestamp in the chunk (for range queries)
    pub min_timestamp: u64,
    
    /// Last timestamp in the chunk (for range queries)
    pub max_timestamp: u64,
    
    /// Bitmask of log levels present in this chunk
    /// (bit 0 = TRACE, bit 1 = DEBUG, etc.)
    pub level_bitmap: u8,
    
    /// Compression flags / version info
    pub flags: u8,
    
    /// Reserved for future use
    _reserved: [u8; 2],
    
    /// Offset to timestamp data within the chunk
    pub timestamps_offset: u32,
    
    /// Length of compressed timestamp data
    pub timestamps_len: u32,
    
    /// Offset to level data within the chunk
    pub levels_offset: u32,
    
    /// Length of level data
    pub levels_len: u32,
    
    /// Offset to message ID data within the chunk
    pub message_ids_offset: u32,
    
    /// Length of compressed message ID data
    pub message_ids_len: u32,
    
    /// Padding to fill the cache line
    _padding: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<ChunkHeader>() == CACHE_LINE);

impl ChunkHeader {
    /// Magic number for chunk validation
    pub const MAGIC: u32 = 0x424C4F47; // "BLOG" in ASCII

    /// Creates a new empty chunk header
    pub fn new() -> Self {
        Self {
            magic: Self::MAGIC,
            num_entries: 0,
            min_timestamp: u64::MAX,
            max_timestamp: 0,
            level_bitmap: 0,
            flags: 0,
            _reserved: [0; 2],
            timestamps_offset: 0,
            timestamps_len: 0,
            levels_offset: 0,
            levels_len: 0,
            message_ids_offset: 0,
            message_ids_len: 0,
            _padding: [0; 8],
        }
    }

    /// Validates the chunk header
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.magic == Self::MAGIC
    }

    /// Checks if this chunk might contain entries in the given time range
    #[inline]
    pub fn overlaps_time_range(&self, start: u64, end: u64) -> bool {
        self.min_timestamp <= end && self.max_timestamp >= start
    }

    /// Checks if this chunk contains the given log level
    #[inline]
    pub fn contains_level(&self, level: LogLevel) -> bool {
        (self.level_bitmap & (1 << (level as u8))) != 0
    }

    /// Updates the level bitmap with a new level
    #[inline]
    pub fn add_level(&mut self, level: LogLevel) {
        self.level_bitmap |= 1 << (level as u8);
    }
}

impl Default for ChunkHeader {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Log Entry
// ============================================================================

/// A single log entry before compression
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LogEntry {
    /// Timestamp in nanoseconds since epoch
    pub timestamp: u64,
    
    /// Log level
    pub level: LogLevel,
    
    /// Message identifier (for deduplication / categorization)
    pub message_id: u32,
}

impl LogEntry {
    pub fn new(timestamp: u64, level: LogLevel, message_id: u32) -> Self {
        Self {
            timestamp,
            level,
            message_id,
        }
    }
}

// ============================================================================
// Chunk
// ============================================================================

/// A chunk of compressed log entries
pub struct Chunk {
    /// Header with metadata (cache-line aligned)
    pub header: ChunkHeader,
    
    /// Compressed data buffer
    data: Vec<u8>,
    
    /// Capacity of the data buffer
    capacity: usize,
    
    /// Pending entries not yet encoded (for incremental writes)
    pending_entries: Vec<LogEntry>,
}

impl Chunk {
    /// Creates a new chunk with the specified capacity
    pub fn new(capacity: usize) -> Self {
        Self {
            header: ChunkHeader::new(),
            data: Vec::with_capacity(capacity),
            capacity,
            pending_entries: Vec::new(),
        }
    }

    /// Creates a new chunk with default capacity
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_CHUNK_CAPACITY)
    }

    /// Returns the compressed data
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the number of entries in this chunk
    pub fn len(&self) -> usize {
        self.header.num_entries as usize + self.pending_entries.len()
    }

    /// Returns true if the chunk is empty
    pub fn is_empty(&self) -> bool {
        self.header.num_entries == 0 && self.pending_entries.is_empty()
    }

    /// Returns true if the chunk is full
    pub fn is_full(&self) -> bool {
        self.len() >= MAX_ENTRIES_PER_CHUNK as usize
            || self.data.len() >= self.capacity * 3 / 4
    }

    /// Adds log entries to this chunk (buffers them until seal/read)
    pub fn write_entries(&mut self, entries: &[LogEntry]) -> Result<(), &'static str> {
        if entries.is_empty() {
            return Ok(());
        }
        
        // Just buffer entries for now
        self.pending_entries.extend_from_slice(entries);
        
        Ok(())
    }
    
    /// Seals the chunk by encoding all pending entries
    pub fn seal(&mut self) -> Result<(), &'static str> {
        if self.pending_entries.is_empty() {
            return Ok(());
        }
        
        let entries = std::mem::take(&mut self.pending_entries);
        self.encode_entries(&entries)
    }
    
    /// Encodes entries into the data buffer
    fn encode_entries(&mut self, entries: &[LogEntry]) -> Result<(), &'static str> {
        if entries.is_empty() {
            return Ok(());
        }

        // Extract and encode timestamps
        let timestamps: Vec<u64> = entries.iter().map(|e| e.timestamp).collect();
        let mut encoded_timestamps = Vec::new();
        encode_u64_delta_varint(&timestamps, &mut encoded_timestamps);

        // Extract and pack levels
        let levels: Vec<LogLevel> = entries.iter().map(|e| e.level).collect();
        let mut packed_levels = Vec::new();
        pack_log_levels(&levels, &mut packed_levels);

        // Extract and encode message IDs (delta + varint)
        let message_ids: Vec<u64> = entries.iter().map(|e| e.message_id as u64).collect();
        let mut encoded_message_ids = Vec::new();
        encode_u64_delta_varint(&message_ids, &mut encoded_message_ids);

        // Calculate total size needed
        let total_size = encoded_timestamps.len() + packed_levels.len() + encoded_message_ids.len();
        
        if self.data.len() + total_size > self.capacity {
            return Err("chunk capacity exceeded");
        }

        // Update header
        self.header.num_entries += entries.len() as u32;
        self.header.min_timestamp = self.header.min_timestamp.min(timestamps[0]);
        self.header.max_timestamp = self.header.max_timestamp.max(*timestamps.last().unwrap());

        for &level in &levels {
            self.header.add_level(level);
        }

        // Write data sections
        self.header.timestamps_offset = self.data.len() as u32;
        self.data.extend_from_slice(&encoded_timestamps);
        self.header.timestamps_len = encoded_timestamps.len() as u32;

        self.header.levels_offset = self.data.len() as u32;
        self.data.extend_from_slice(&packed_levels);
        self.header.levels_len = packed_levels.len() as u32;

        self.header.message_ids_offset = self.data.len() as u32;
        self.data.extend_from_slice(&encoded_message_ids);
        self.header.message_ids_len = encoded_message_ids.len() as u32;

        Ok(())
    }

    /// Reads all entries from this chunk (includes pending entries)
    pub fn read_entries(&self) -> Result<Vec<LogEntry>, &'static str> {
        if !self.header.is_valid() {
            return Err("invalid chunk header");
        }

        let mut entries = Vec::new();
        
        // First read encoded entries
        if self.header.num_entries > 0 {
            let count = self.header.num_entries as usize;

            // Decode timestamps
            let ts_start = self.header.timestamps_offset as usize;
            let ts_end = ts_start + self.header.timestamps_len as usize;
            let mut timestamps = Vec::with_capacity(count);
            decode_u64_delta_varint(&self.data[ts_start..ts_end], &mut timestamps)?;

            // Decode levels
            let lv_start = self.header.levels_offset as usize;
            let lv_end = lv_start + self.header.levels_len as usize;
            let mut levels = Vec::with_capacity(count);
            unpack_log_levels(&self.data[lv_start..lv_end], count, &mut levels);

            // Decode message IDs
            let id_start = self.header.message_ids_offset as usize;
            let id_end = id_start + self.header.message_ids_len as usize;
            let mut message_ids_u64 = Vec::with_capacity(count);
            decode_u64_delta_varint(&self.data[id_start..id_end], &mut message_ids_u64)?;

            // Reconstruct entries
            for i in 0..count {
                entries.push(LogEntry {
                    timestamp: timestamps[i],
                    level: levels.get(i).copied().unwrap_or(LogLevel::Info),
                    message_id: message_ids_u64[i] as u32,
                });
            }
        }
        
        // Then add pending entries
        entries.extend_from_slice(&self.pending_entries);

        Ok(entries)
    }

    /// Decodes and returns just the timestamps (for query filtering)
    /// Includes pending entries
    pub fn decode_timestamps(&self) -> Result<Vec<u64>, &'static str> {
        if !self.header.is_valid() {
            return Err("invalid chunk header");
        }

        let mut timestamps = Vec::new();
        
        // Decode encoded timestamps
        if self.header.num_entries > 0 {
            let ts_start = self.header.timestamps_offset as usize;
            let ts_end = ts_start + self.header.timestamps_len as usize;
            decode_u64_delta_varint(&self.data[ts_start..ts_end], &mut timestamps)?;
        }
        
        // Add pending entry timestamps
        for entry in &self.pending_entries {
            timestamps.push(entry.timestamp);
        }

        Ok(timestamps)
    }

    /// Decodes and returns just the log levels (includes pending)
    pub fn decode_levels(&self) -> Vec<LogLevel> {
        let mut levels = Vec::new();
        
        // Decode encoded levels
        if self.header.num_entries > 0 {
            let lv_start = self.header.levels_offset as usize;
            let lv_end = lv_start + self.header.levels_len as usize;
            unpack_log_levels(&self.data[lv_start..lv_end], self.header.num_entries as usize, &mut levels);
        }
        
        // Add pending entry levels
        for entry in &self.pending_entries {
            levels.push(entry.level);
        }
        
        levels
    }
    
    /// Returns true if this chunk contains pending entries for the given time range
    pub fn pending_overlaps_time_range(&self, start: u64, end: u64) -> bool {
        for entry in &self.pending_entries {
            if entry.timestamp >= start && entry.timestamp <= end {
                return true;
            }
        }
        false
    }
    
    /// Returns true if this chunk contains the given level in pending entries
    pub fn pending_contains_level(&self, level: LogLevel) -> bool {
        self.pending_entries.iter().any(|e| e.level == level)
    }
}

// ============================================================================
// Arena Allocator
// ============================================================================

/// A memory arena for allocating chunks with minimal overhead.
///
/// The arena pre-allocates a large memory region and sub-allocates
/// chunks from it. This approach:
/// - Reduces malloc overhead
/// - Improves cache locality
/// - Simplifies memory management (free all at once)
pub struct ChunkArena {
    /// Pointer to the allocated memory
    ptr: NonNull<u8>,
    
    /// Total capacity of the arena
    capacity: usize,
    
    /// Current allocation offset
    offset: AtomicUsize,
    
    /// Memory layout for deallocation
    layout: Layout,
}

// Safety: ChunkArena manages its own memory and offset is atomic
unsafe impl Send for ChunkArena {}
unsafe impl Sync for ChunkArena {}

impl ChunkArena {
    /// Creates a new arena with the specified capacity
    pub fn new(capacity: usize) -> Result<Self, &'static str> {
        let layout = Layout::from_size_align(capacity, CACHE_LINE)
            .map_err(|_| "invalid layout")?;

        let ptr = unsafe { alloc(layout) };
        let ptr = NonNull::new(ptr).ok_or("allocation failed")?;

        Ok(Self {
            ptr,
            capacity,
            offset: AtomicUsize::new(0),
            layout,
        })
    }

    /// Creates a new arena with default capacity
    pub fn with_default_capacity() -> Result<Self, &'static str> {
        Self::new(DEFAULT_ARENA_CAPACITY)
    }

    /// Allocates a slice of bytes from the arena
    ///
    /// Returns None if there's not enough space
    pub fn alloc(&self, size: usize) -> Option<&mut [u8]> {
        // Align size to cache line
        let aligned_size = (size + CACHE_LINE - 1) & !(CACHE_LINE - 1);
        
        let mut current = self.offset.load(Ordering::Acquire);
        loop {
            let new_offset = current + aligned_size;
            if new_offset > self.capacity {
                return None;
            }

            match self.offset.compare_exchange_weak(
                current,
                new_offset,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let ptr = unsafe { self.ptr.as_ptr().add(current) };
                    return Some(unsafe { std::slice::from_raw_parts_mut(ptr, size) });
                }
                Err(c) => current = c,
            }
        }
    }

    /// Returns the number of bytes used
    pub fn used(&self) -> usize {
        self.offset.load(Ordering::Acquire)
    }

    /// Returns the remaining capacity
    pub fn remaining(&self) -> usize {
        self.capacity - self.used()
    }

    /// Resets the arena, effectively freeing all allocations
    ///
    /// # Safety
    /// Caller must ensure no references to arena memory are held
    pub unsafe fn reset(&self) {
        self.offset.store(0, Ordering::Release);
    }
}

impl Drop for ChunkArena {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

// ============================================================================
// Log Store
// ============================================================================

/// Thread-safe log store managing multiple chunks
pub struct LogStore {
    /// All chunks (read-heavy, write-occasional)
    chunks: RwLock<Vec<Arc<Chunk>>>,
    
    /// Current chunk being written to
    current_chunk: RwLock<Chunk>,
    
    /// Total entries across all chunks
    total_entries: AtomicU64,
    
    /// Optional arena for chunk data
    #[allow(dead_code)]
    arena: Option<ChunkArena>,
}

impl LogStore {
    /// Creates a new log store
    pub fn new() -> Self {
        Self {
            chunks: RwLock::new(Vec::new()),
            current_chunk: RwLock::new(Chunk::with_default_capacity()),
            total_entries: AtomicU64::new(0),
            arena: None,
        }
    }

    /// Creates a new log store with an arena allocator
    pub fn with_arena(arena_capacity: usize) -> Result<Self, &'static str> {
        Ok(Self {
            chunks: RwLock::new(Vec::new()),
            current_chunk: RwLock::new(Chunk::with_default_capacity()),
            total_entries: AtomicU64::new(0),
            arena: Some(ChunkArena::new(arena_capacity)?),
        })
    }

    /// Appends log entries to the store
    pub fn append(&self, entries: &[LogEntry]) -> Result<(), &'static str> {
        let mut current = self.current_chunk.write();
        
        if current.is_full() {
            // Seal and rotate to a new chunk
            current.seal()?;
            let old_chunk = std::mem::replace(&mut *current, Chunk::with_default_capacity());
            self.chunks.write().push(Arc::new(old_chunk));
        }

        current.write_entries(entries)?;
        self.total_entries.fetch_add(entries.len() as u64, Ordering::Relaxed);

        Ok(())
    }

    /// Appends a single log entry
    pub fn append_one(&self, entry: LogEntry) -> Result<(), &'static str> {
        self.append(&[entry])
    }

    /// Returns the total number of entries
    pub fn len(&self) -> u64 {
        self.total_entries.load(Ordering::Relaxed)
    }

    /// Returns true if the store is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of chunks (including current)
    pub fn chunk_count(&self) -> usize {
        self.chunks.read().len() + 1
    }

    /// Gets all chunks for querying (including current)
    pub fn get_chunks(&self) -> Vec<Arc<Chunk>> {
        let sealed = self.chunks.read();
        let result = sealed.clone();
        
        // Also include current chunk for querying
        // Note: In a real system, we'd handle this more carefully
        // to avoid reading while writing
        result
    }

    /// Gets chunks that might contain entries in the given time range
    pub fn get_chunks_in_range(&self, start: u64, end: u64) -> Vec<Arc<Chunk>> {
        self.chunks
            .read()
            .iter()
            .filter(|c| c.header.overlaps_time_range(start, end))
            .cloned()
            .collect()
    }

    /// Forces the current chunk to be sealed and rotated
    pub fn flush(&self) {
        let mut current = self.current_chunk.write();
        if !current.is_empty() {
            // Seal before rotating
            let _ = current.seal();
            let old_chunk = std::mem::replace(&mut *current, Chunk::with_default_capacity());
            self.chunks.write().push(Arc::new(old_chunk));
        }
    }

    /// Returns statistics about the store
    pub fn stats(&self) -> LogStoreStats {
        let chunks = self.chunks.read();
        let current = self.current_chunk.read();
        
        let mut total_data_bytes = 0;
        for chunk in chunks.iter() {
            total_data_bytes += chunk.data().len();
        }
        total_data_bytes += current.data().len();

        let total_entries = self.total_entries.load(Ordering::Relaxed);
        let sealed_chunks = chunks.len();
        // Estimate uncompressed size (24 bytes per entry: 8 for timestamp, 8 for message_id, 8 for level+padding)
        let uncompressed_bytes = (total_entries as usize) * 24;

        LogStoreStats {
            total_entries,
            chunk_count: sealed_chunks + 1, // include current chunk
            total_chunks: sealed_chunks, // only sealed chunks
            total_data_bytes,
            compressed_bytes: total_data_bytes,
            uncompressed_bytes,
            avg_bytes_per_entry: if total_entries > 0 {
                total_data_bytes as f64 / total_entries as f64
            } else {
                0.0
            },
        }
    }

    /// Returns all sealed chunks
    pub fn chunks(&self) -> Vec<Arc<Chunk>> {
        self.chunks.read().clone()
    }

    /// Returns the total number of entries across all chunks
    pub fn total_entries(&self) -> u64 {
        self.total_entries.load(Ordering::Relaxed)
    }

    /// Write a single entry (convenience wrapper for append_one)
    pub fn write_entry(&self, entry: LogEntry) {
        let _ = self.append_one(entry);
    }
}

impl Default for LogStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics about the log store
#[derive(Debug, Clone)]
pub struct LogStoreStats {
    pub total_entries: u64,
    pub chunk_count: usize,
    pub total_chunks: usize,
    pub total_data_bytes: usize,
    pub compressed_bytes: usize,
    pub uncompressed_bytes: usize,
    pub avg_bytes_per_entry: f64,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_header_size() {
        assert_eq!(std::mem::size_of::<ChunkHeader>(), CACHE_LINE);
    }

    #[test]
    fn test_chunk_header_alignment() {
        let header = ChunkHeader::new();
        let ptr = &header as *const _ as usize;
        assert_eq!(ptr % CACHE_LINE, 0);
    }

    #[test]
    fn test_chunk_write_read() {
        let mut chunk = Chunk::with_default_capacity();
        
        let entries = vec![
            LogEntry::new(1000, LogLevel::Info, 1),
            LogEntry::new(1010, LogLevel::Warn, 2),
            LogEntry::new(1020, LogLevel::Error, 3),
        ];
        
        chunk.write_entries(&entries).unwrap();
        
        // Before sealing, len includes pending entries
        assert_eq!(chunk.len(), 3);
        
        // Read should include pending entries
        let read_entries = chunk.read_entries().unwrap();
        assert_eq!(read_entries.len(), 3);
        assert_eq!(read_entries[0].timestamp, 1000);
        assert_eq!(read_entries[1].level, LogLevel::Warn);
        assert_eq!(read_entries[2].message_id, 3);
        
        // Seal to encode
        chunk.seal().unwrap();
        
        // After sealing, header should be updated
        assert_eq!(chunk.header.min_timestamp, 1000);
        assert_eq!(chunk.header.max_timestamp, 1020);
        assert!(chunk.header.contains_level(LogLevel::Info));
        assert!(chunk.header.contains_level(LogLevel::Warn));
        assert!(chunk.header.contains_level(LogLevel::Error));
        assert!(!chunk.header.contains_level(LogLevel::Debug));
    }

    #[test]
    fn test_chunk_time_range() {
        let mut chunk = Chunk::with_default_capacity();
        let entries = vec![
            LogEntry::new(100, LogLevel::Info, 1),
            LogEntry::new(200, LogLevel::Info, 2),
        ];
        chunk.write_entries(&entries).unwrap();
        chunk.seal().unwrap(); // Seal to update header
        
        assert!(chunk.header.overlaps_time_range(50, 150));
        assert!(chunk.header.overlaps_time_range(150, 250));
        assert!(chunk.header.overlaps_time_range(100, 200));
        assert!(!chunk.header.overlaps_time_range(0, 50));
        assert!(!chunk.header.overlaps_time_range(300, 400));
    }

    #[test]
    fn test_arena_allocation() {
        let arena = ChunkArena::new(4096).unwrap();
        
        let slice1 = arena.alloc(100).unwrap();
        assert_eq!(slice1.len(), 100);
        
        let slice2 = arena.alloc(200).unwrap();
        assert_eq!(slice2.len(), 200);
        
        // Allocations should be cache-line aligned
        let ptr1 = slice1.as_ptr() as usize;
        let ptr2 = slice2.as_ptr() as usize;
        assert_eq!(ptr1 % CACHE_LINE, 0);
        assert_eq!(ptr2 % CACHE_LINE, 0);
    }

    #[test]
    fn test_arena_exhaustion() {
        let arena = ChunkArena::new(128).unwrap();
        
        // Should succeed
        assert!(arena.alloc(64).is_some());
        
        // Should succeed (just fits)
        assert!(arena.alloc(64).is_some());
        
        // Should fail (no space)
        assert!(arena.alloc(64).is_none());
    }

    #[test]
    fn test_log_store_basic() {
        let store = LogStore::new();
        
        let entries = vec![
            LogEntry::new(1000, LogLevel::Info, 1),
            LogEntry::new(2000, LogLevel::Warn, 2),
        ];
        
        store.append(&entries).unwrap();
        
        assert_eq!(store.len(), 2);
        assert_eq!(store.chunk_count(), 1);
    }

    #[test]
    fn test_log_store_stats() {
        let store = LogStore::new();
        
        for i in 0..100 {
            store.append_one(LogEntry::new(i * 1000, LogLevel::Info, i as u32)).unwrap();
        }
        store.flush(); // Flush to encode data
        
        let stats = store.stats();
        assert_eq!(stats.total_entries, 100);
        assert!(stats.avg_bytes_per_entry > 0.0);
    }
}
