//! Persistent storage using memory-mapped files.
//!
//! This module provides durable, mmap-based storage for log chunks.
//! Data is persisted to disk and can survive process restarts.

use crate::storage::CHUNK_HEADER_SIZE;
use memmap2::{MmapMut, MmapOptions};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use thiserror::Error;

/// Errors that can occur in persistent storage operations.
#[derive(Error, Debug)]
pub enum PersistentStorageError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Corruption detected: {0}")]
    Corruption(String),
    #[error("Invalid magic number")]
    InvalidMagic,
    #[error("Version mismatch: expected {expected}, found {found}")]
    VersionMismatch { expected: u32, found: u32 },
    #[error("Chunk not found: {0}")]
    ChunkNotFound(u64),
    #[error("Storage full")]
    StorageFull,
}

/// Result type for persistent storage operations.
pub type Result<T> = std::result::Result<T, PersistentStorageError>;

/// Magic number for BlitzLog files
const MAGIC: [u8; 8] = *b"BLITZLOG";

/// Current file format version
const VERSION: u32 = 1;

/// File header size (must be page-aligned for mmap efficiency)
const FILE_HEADER_SIZE: usize = 4096;

/// Default chunk file size (64 MB)
const DEFAULT_CHUNK_FILE_SIZE: usize = 64 * 1024 * 1024;

/// Maximum number of chunks per file
const MAX_CHUNKS_PER_FILE: usize = 1024;

/// File header structure
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct FileHeader {
    /// Magic number
    pub magic: [u8; 8],
    /// Format version
    pub version: u32,
    /// Number of chunks in this file
    pub chunk_count: u32,
    /// Offset to first chunk
    pub first_chunk_offset: u64,
    /// Total bytes used
    pub bytes_used: u64,
    /// CRC32 of header (excluding this field)
    pub header_crc: u32,
    /// Reserved for future use
    _reserved: [u8; 28],
}

impl FileHeader {
    fn new() -> Self {
        Self {
            magic: MAGIC,
            version: VERSION,
            chunk_count: 0,
            first_chunk_offset: FILE_HEADER_SIZE as u64,
            bytes_used: FILE_HEADER_SIZE as u64,
            header_crc: 0,
            _reserved: [0; 28],
        }
    }

    fn compute_crc(&self) -> u32 {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self as *const _ as *const u8,
                std::mem::size_of::<Self>() - 32, // Exclude CRC and reserved
            )
        };
        crc32fast::hash(bytes)
    }

    fn validate(&self) -> Result<()> {
        if self.magic != MAGIC {
            return Err(PersistentStorageError::InvalidMagic);
        }
        if self.version != VERSION {
            return Err(PersistentStorageError::VersionMismatch {
                expected: VERSION,
                found: self.version,
            });
        }
        let expected_crc = self.compute_crc();
        if self.header_crc != expected_crc {
            return Err(PersistentStorageError::Corruption(
                "Header CRC mismatch".to_string(),
            ));
        }
        Ok(())
    }

    fn to_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(self as *const _ as *const u8, std::mem::size_of::<Self>())
                .to_vec()
        }
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < std::mem::size_of::<Self>() {
            return None;
        }
        let header: Self = unsafe { std::ptr::read(bytes.as_ptr() as *const Self) };
        Some(header)
    }
}

/// Chunk index entry for fast lookups
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChunkIndex {
    /// Chunk ID
    pub chunk_id: u64,
    /// File offset
    pub offset: u64,
    /// Compressed size
    pub size: u32,
    /// Min timestamp in chunk
    pub min_timestamp: u64,
    /// Max timestamp in chunk
    pub max_timestamp: u64,
    /// Entry count
    pub entry_count: u32,
}

/// Chunk header for persistent storage
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct ChunkHeader {
    /// Magic bytes
    pub magic: [u8; 4],
    /// Version
    pub version: u8,
    /// Entry count
    pub entry_count: u32,
    /// Minimum timestamp
    pub min_timestamp: u64,
    /// Maximum timestamp
    pub max_timestamp: u64,
    /// Level bitmap
    pub level_bitmap: u8,
    /// Timestamps offset
    pub timestamps_offset: u32,
    /// Timestamps length
    pub timestamps_len: u32,
    /// Levels offset
    pub levels_offset: u32,
    /// Levels length
    pub levels_len: u32,
    /// Message IDs offset
    pub message_ids_offset: u32,
    /// Message IDs length
    pub message_ids_len: u32,
    /// Padding
    pub _padding: [u8; 6],
}

/// A single persistent storage file
pub struct PersistentFile {
    /// File path
    path: PathBuf,
    /// File handle
    file: File,
    /// Memory map
    mmap: Option<MmapMut>,
    /// File header
    header: FileHeader,
    /// Chunk indices
    indices: Vec<ChunkIndex>,
}

impl PersistentFile {
    /// Create a new persistent file
    pub fn create(path: impl AsRef<Path>, size: usize) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        // Create and size the file
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;

        file.set_len(size as u64)?;

        // Create memory map
        let mmap = unsafe { MmapOptions::new().len(size).map_mut(&file)? };

        let mut pf = Self {
            path,
            file,
            mmap: Some(mmap),
            header: FileHeader::new(),
            indices: Vec::new(),
        };

        // Write initial header
        pf.write_header()?;

        Ok(pf)
    }

    /// Open an existing persistent file
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        let file = OpenOptions::new().read(true).write(true).open(&path)?;

        let metadata = file.metadata()?;
        let size = metadata.len() as usize;

        let mmap = unsafe { MmapOptions::new().len(size).map_mut(&file)? };

        // Read header
        let header =
            FileHeader::from_bytes(&mmap[..std::mem::size_of::<FileHeader>()]).ok_or_else(
                || PersistentStorageError::Corruption("Invalid header".to_string()),
            )?;

        header.validate()?;

        // Read chunk indices
        let mut indices = Vec::with_capacity(header.chunk_count as usize);
        let index_offset = std::mem::size_of::<FileHeader>();
        let index_size = std::mem::size_of::<ChunkIndex>();

        for i in 0..header.chunk_count as usize {
            let offset = index_offset + i * index_size;
            if offset + index_size <= mmap.len() {
                let index: ChunkIndex =
                    unsafe { std::ptr::read(mmap[offset..].as_ptr() as *const ChunkIndex) };
                indices.push(index);
            }
        }

        Ok(Self {
            path,
            file,
            mmap: Some(mmap),
            header,
            indices,
        })
    }

    /// Write a chunk to the file
    pub fn write_chunk(
        &mut self,
        chunk_id: u64,
        header: &ChunkHeader,
        data: &[u8],
    ) -> Result<ChunkIndex> {
        let mmap = self.mmap.as_mut().ok_or_else(|| {
            PersistentStorageError::Corruption("Mmap not available".to_string())
        })?;

        let total_size = CHUNK_HEADER_SIZE + data.len();
        let offset = self.header.bytes_used as usize;

        if offset + total_size > mmap.len() {
            return Err(PersistentStorageError::StorageFull);
        }

        // Write chunk header
        let header_bytes = unsafe {
            std::slice::from_raw_parts(header as *const _ as *const u8, CHUNK_HEADER_SIZE)
        };
        mmap[offset..offset + CHUNK_HEADER_SIZE].copy_from_slice(header_bytes);

        // Write chunk data
        mmap[offset + CHUNK_HEADER_SIZE..offset + total_size].copy_from_slice(data);

        // Create index entry
        let index = ChunkIndex {
            chunk_id,
            offset: offset as u64,
            size: total_size as u32,
            min_timestamp: header.min_timestamp,
            max_timestamp: header.max_timestamp,
            entry_count: header.entry_count,
        };

        // Update header
        self.header.chunk_count += 1;
        self.header.bytes_used += total_size as u64;

        // Write index
        let index_offset =
            std::mem::size_of::<FileHeader>() + self.indices.len() * std::mem::size_of::<ChunkIndex>();
        let index_bytes = unsafe {
            std::slice::from_raw_parts(&index as *const _ as *const u8, std::mem::size_of::<ChunkIndex>())
        };
        mmap[index_offset..index_offset + std::mem::size_of::<ChunkIndex>()].copy_from_slice(index_bytes);

        self.indices.push(index);
        self.write_header()?;

        Ok(index)
    }

    /// Read a chunk from the file
    pub fn read_chunk(&self, chunk_id: u64) -> Result<(ChunkHeader, Vec<u8>)> {
        let index = self
            .indices
            .iter()
            .find(|i| i.chunk_id == chunk_id)
            .ok_or(PersistentStorageError::ChunkNotFound(chunk_id))?;

        let mmap = self.mmap.as_ref().ok_or_else(|| {
            PersistentStorageError::Corruption("Mmap not available".to_string())
        })?;

        let offset = index.offset as usize;
        let size = index.size as usize;

        if offset + size > mmap.len() {
            return Err(PersistentStorageError::Corruption(
                "Chunk extends beyond file".to_string(),
            ));
        }

        // Read header
        let header: ChunkHeader =
            unsafe { std::ptr::read(mmap[offset..].as_ptr() as *const ChunkHeader) };

        // Read data
        let data = mmap[offset + CHUNK_HEADER_SIZE..offset + size].to_vec();

        Ok((header, data))
    }

    /// Sync changes to disk
    pub fn sync(&self) -> Result<()> {
        if let Some(mmap) = &self.mmap {
            mmap.flush()?;
        }
        self.file.sync_all()?;
        Ok(())
    }

    fn write_header(&mut self) -> Result<()> {
        self.header.header_crc = self.header.compute_crc();

        if let Some(mmap) = &mut self.mmap {
            let header_bytes = self.header.to_bytes();
            mmap[..header_bytes.len()].copy_from_slice(&header_bytes);
        }
        Ok(())
    }

    /// Get the file path
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Get chunk count
    pub fn chunk_count(&self) -> usize {
        self.indices.len()
    }

    /// Get bytes used
    pub fn bytes_used(&self) -> u64 {
        self.header.bytes_used
    }

    /// Iterate over chunk indices
    pub fn indices(&self) -> &[ChunkIndex] {
        &self.indices
    }
}

impl Drop for PersistentFile {
    fn drop(&mut self) {
        // Ensure data is synced on drop
        let _ = self.sync();
    }
}

/// Persistent storage manager
///
/// Manages multiple storage files and provides a unified interface
/// for reading and writing chunks.
pub struct PersistentStore {
    /// Base directory for storage files
    base_dir: PathBuf,
    /// Active files
    files: RwLock<Vec<Arc<RwLock<PersistentFile>>>>,
    /// Chunk ID to file mapping
    chunk_map: RwLock<HashMap<u64, usize>>,
    /// Next chunk ID
    next_chunk_id: AtomicU64,
    /// Default file size
    file_size: usize,
}

impl PersistentStore {
    /// Create a new persistent store
    pub fn new(base_dir: impl AsRef<Path>) -> Result<Self> {
        let base_dir = base_dir.as_ref().to_path_buf();
        fs::create_dir_all(&base_dir)?;

        let store = Self {
            base_dir,
            files: RwLock::new(Vec::new()),
            chunk_map: RwLock::new(HashMap::new()),
            next_chunk_id: AtomicU64::new(0),
            file_size: DEFAULT_CHUNK_FILE_SIZE,
        };

        // Load existing files
        store.load_existing_files()?;

        Ok(store)
    }

    /// Create with custom file size
    pub fn with_file_size(base_dir: impl AsRef<Path>, file_size: usize) -> Result<Self> {
        let mut store = Self::new(base_dir)?;
        store.file_size = file_size;
        Ok(store)
    }

    fn load_existing_files(&self) -> Result<()> {
        let entries = fs::read_dir(&self.base_dir)?;

        for entry in entries {
            let entry = entry?;
            let path = entry.path();

            if path.extension().map_or(false, |e| e == "blitz") {
                match PersistentFile::open(&path) {
                    Ok(pf) => {
                        // Update chunk map and next ID
                        let file_idx = self.files.read().len();
                        for index in pf.indices() {
                            self.chunk_map.write().insert(index.chunk_id, file_idx);
                            let next = self.next_chunk_id.load(Ordering::Relaxed);
                            if index.chunk_id >= next {
                                self.next_chunk_id
                                    .store(index.chunk_id + 1, Ordering::Relaxed);
                            }
                        }
                        self.files.write().push(Arc::new(RwLock::new(pf)));
                    }
                    Err(e) => {
                        tracing::warn!("Failed to load file {:?}: {}", path, e);
                    }
                }
            }
        }

        Ok(())
    }

    fn create_new_file(&self) -> Result<Arc<RwLock<PersistentFile>>> {
        let file_num = self.files.read().len();
        let path = self.base_dir.join(format!("chunk_{:08}.blitz", file_num));
        let pf = PersistentFile::create(&path, self.file_size)?;
        let pf = Arc::new(RwLock::new(pf));
        self.files.write().push(pf.clone());
        Ok(pf)
    }

    fn get_or_create_active_file(&self) -> Result<Arc<RwLock<PersistentFile>>> {
        let files = self.files.read();
        if let Some(last) = files.last() {
            let pf = last.read();
            if pf.chunk_count() < MAX_CHUNKS_PER_FILE
                && pf.bytes_used() < (self.file_size as u64 * 9 / 10)
            {
                return Ok(last.clone());
            }
        }
        drop(files);
        self.create_new_file()
    }

    /// Write a chunk to persistent storage
    pub fn write_chunk(&self, header: &ChunkHeader, data: &[u8]) -> Result<u64> {
        let chunk_id = self.next_chunk_id.fetch_add(1, Ordering::SeqCst);
        let file = self.get_or_create_active_file()?;
        let file_idx = self.files.read().len() - 1;

        file.write().write_chunk(chunk_id, header, data)?;
        self.chunk_map.write().insert(chunk_id, file_idx);

        Ok(chunk_id)
    }

    /// Read a chunk from persistent storage
    pub fn read_chunk(&self, chunk_id: u64) -> Result<(ChunkHeader, Vec<u8>)> {
        let file_idx = *self
            .chunk_map
            .read()
            .get(&chunk_id)
            .ok_or(PersistentStorageError::ChunkNotFound(chunk_id))?;

        let files = self.files.read();
        let file = files
            .get(file_idx)
            .ok_or(PersistentStorageError::ChunkNotFound(chunk_id))?;

        let result = file.read().read_chunk(chunk_id);
        result
    }

    /// Get all chunk indices
    pub fn get_all_indices(&self) -> Vec<ChunkIndex> {
        let files = self.files.read();
        let mut indices = Vec::new();
        for file in files.iter() {
            indices.extend_from_slice(file.read().indices());
        }
        indices
    }

    /// Sync all files to disk
    pub fn sync(&self) -> Result<()> {
        for file in self.files.read().iter() {
            file.read().sync()?;
        }
        Ok(())
    }

    /// Get total storage size
    pub fn total_size(&self) -> u64 {
        self.files
            .read()
            .iter()
            .map(|f| f.read().bytes_used())
            .sum()
    }

    /// Get chunk count
    pub fn chunk_count(&self) -> usize {
        self.chunk_map.read().len()
    }

    /// Get the base directory
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_file_header() {
        let header = FileHeader::new();
        assert_eq!(header.magic, MAGIC);
        assert_eq!(header.version, VERSION);

        let bytes = header.to_bytes();
        let restored = FileHeader::from_bytes(&bytes).unwrap();
        assert_eq!(restored.magic, header.magic);
        assert_eq!(restored.version, header.version);
    }

    #[test]
    fn test_persistent_file_create() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.blitz");

        let pf = PersistentFile::create(&path, 1024 * 1024).unwrap();
        assert_eq!(pf.chunk_count(), 0);
        drop(pf);

        // Reopen
        let pf = PersistentFile::open(&path).unwrap();
        assert_eq!(pf.chunk_count(), 0);
    }

    #[test]
    fn test_persistent_file_write_read() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.blitz");

        let mut pf = PersistentFile::create(&path, 1024 * 1024).unwrap();

        let header = ChunkHeader {
            magic: *b"BLTZ",
            version: 1,
            entry_count: 10,
            min_timestamp: 1000,
            max_timestamp: 2000,
            level_bitmap: 0xFF,
            timestamps_offset: 0,
            timestamps_len: 100,
            levels_offset: 100,
            levels_len: 50,
            message_ids_offset: 150,
            message_ids_len: 100,
            _padding: [0; 6],
        };

        let data = vec![0u8; 250];
        let index = pf.write_chunk(1, &header, &data).unwrap();
        assert_eq!(index.chunk_id, 1);
        assert_eq!(index.entry_count, 10);

        let (read_header, read_data) = pf.read_chunk(1).unwrap();
        assert_eq!(read_header.entry_count, header.entry_count);
        assert_eq!(read_data.len(), data.len());
    }

    #[test]
    fn test_persistent_store() {
        let dir = tempdir().unwrap();
        let store = PersistentStore::new(dir.path()).unwrap();

        let header = ChunkHeader {
            magic: *b"BLTZ",
            version: 1,
            entry_count: 5,
            min_timestamp: 100,
            max_timestamp: 500,
            level_bitmap: 0x0F,
            timestamps_offset: 0,
            timestamps_len: 50,
            levels_offset: 50,
            levels_len: 25,
            message_ids_offset: 75,
            message_ids_len: 50,
            _padding: [0; 6],
        };

        let data = vec![42u8; 125];
        let chunk_id = store.write_chunk(&header, &data).unwrap();

        let (read_header, read_data) = store.read_chunk(chunk_id).unwrap();
        assert_eq!(read_header.entry_count, 5);
        assert_eq!(read_data, data);

        assert_eq!(store.chunk_count(), 1);
    }

    #[test]
    fn test_persistent_store_reload() {
        let dir = tempdir().unwrap();

        // Create and write
        {
            let store = PersistentStore::new(dir.path()).unwrap();

            let header = ChunkHeader {
                magic: *b"BLTZ",
                version: 1,
                entry_count: 3,
                min_timestamp: 0,
                max_timestamp: 100,
                level_bitmap: 0x01,
                timestamps_offset: 0,
                timestamps_len: 30,
                levels_offset: 30,
                levels_len: 15,
                message_ids_offset: 45,
                message_ids_len: 30,
                _padding: [0; 6],
            };

            let data = vec![1u8; 75];
            store.write_chunk(&header, &data).unwrap();
            store.sync().unwrap();
        }

        // Reopen and verify
        {
            let store = PersistentStore::new(dir.path()).unwrap();
            assert_eq!(store.chunk_count(), 1);

            let indices = store.get_all_indices();
            assert_eq!(indices.len(), 1);
            assert_eq!(indices[0].entry_count, 3);
        }
    }
}
