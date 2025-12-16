//! Write-Ahead Log (WAL) for durability.
//!
//! The WAL ensures that all writes are persisted to disk before being
//! acknowledged. This provides durability guarantees - even if the process
//! crashes, committed writes can be recovered.
//!
//! ## Format
//!
//! Each WAL entry has the following format:
//! ```text
//! +--------+--------+--------+--------+--------+
//! | Length | SeqNum | Type   | Data   | CRC32  |
//! | 4B     | 8B     | 1B     | Var    | 4B     |
//! +--------+--------+--------+--------+--------+
//! ```

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

/// WAL-related errors
#[derive(Error, Debug)]
pub enum WalError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Corruption detected at offset {offset}: {message}")]
    Corruption { offset: u64, message: String },
    #[error("CRC mismatch at offset {offset}")]
    CrcMismatch { offset: u64 },
    #[error("Incomplete entry at offset {offset}")]
    IncompleteEntry { offset: u64 },
    #[error("Invalid entry type: {0}")]
    InvalidEntryType(u8),
    #[error("Sequence number mismatch: expected {expected}, got {got}")]
    SequenceMismatch { expected: u64, got: u64 },
}

/// Result type for WAL operations
pub type Result<T> = std::result::Result<T, WalError>;

/// WAL entry types
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryType {
    /// A log entry write
    Write = 1,
    /// Chunk seal/finalize
    Seal = 2,
    /// Checkpoint marker
    Checkpoint = 3,
    /// Truncation marker
    Truncate = 4,
}

impl TryFrom<u8> for EntryType {
    type Error = WalError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(EntryType::Write),
            2 => Ok(EntryType::Seal),
            3 => Ok(EntryType::Checkpoint),
            4 => Ok(EntryType::Truncate),
            _ => Err(WalError::InvalidEntryType(value)),
        }
    }
}

/// WAL entry header size
const ENTRY_HEADER_SIZE: usize = 4 + 8 + 1; // length + seqnum + type

/// WAL entry footer size (CRC)
const ENTRY_FOOTER_SIZE: usize = 4;

/// Minimum entry size
const MIN_ENTRY_SIZE: usize = ENTRY_HEADER_SIZE + ENTRY_FOOTER_SIZE;

/// Default segment size (16 MB)
const DEFAULT_SEGMENT_SIZE: u64 = 16 * 1024 * 1024;

/// WAL entry
#[derive(Debug, Clone)]
pub struct WalEntry {
    /// Sequence number
    pub sequence: u64,
    /// Entry type
    pub entry_type: EntryType,
    /// Entry data
    pub data: Vec<u8>,
}

impl WalEntry {
    /// Create a new WAL entry
    pub fn new(sequence: u64, entry_type: EntryType, data: Vec<u8>) -> Self {
        Self {
            sequence,
            entry_type,
            data,
        }
    }

    /// Serialize entry to bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_len = MIN_ENTRY_SIZE + self.data.len();
        let mut buf = Vec::with_capacity(total_len);

        // Length (excluding length field itself)
        let payload_len = (total_len - 4) as u32;
        buf.extend_from_slice(&payload_len.to_le_bytes());

        // Sequence number
        buf.extend_from_slice(&self.sequence.to_le_bytes());

        // Entry type
        buf.push(self.entry_type as u8);

        // Data
        buf.extend_from_slice(&self.data);

        // CRC32 of everything after length
        let crc = crc32fast::hash(&buf[4..]);
        buf.extend_from_slice(&crc.to_le_bytes());

        buf
    }

    /// Deserialize entry from bytes
    pub fn from_bytes(bytes: &[u8], offset: u64) -> Result<(Self, usize)> {
        if bytes.len() < MIN_ENTRY_SIZE {
            return Err(WalError::IncompleteEntry { offset });
        }

        // Read length
        let length = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let total_len = length + 4;

        if bytes.len() < total_len {
            return Err(WalError::IncompleteEntry { offset });
        }

        // Verify CRC
        let crc_offset = total_len - 4;
        let stored_crc = u32::from_le_bytes(bytes[crc_offset..total_len].try_into().unwrap());
        let computed_crc = crc32fast::hash(&bytes[4..crc_offset]);

        if stored_crc != computed_crc {
            return Err(WalError::CrcMismatch { offset });
        }

        // Read sequence number
        let sequence = u64::from_le_bytes(bytes[4..12].try_into().unwrap());

        // Read entry type
        let entry_type = EntryType::try_from(bytes[12])?;

        // Read data
        let data_len = length - 8 - 1 - 4; // seqnum + type + crc
        let data = bytes[13..13 + data_len].to_vec();

        Ok((
            Self {
                sequence,
                entry_type,
                data,
            },
            total_len,
        ))
    }
}

/// A single WAL segment file
struct WalSegment {
    /// Segment ID
    id: u64,
    /// File path
    path: PathBuf,
    /// File handle
    file: BufWriter<File>,
    /// Current size
    size: u64,
}

impl WalSegment {
    fn create(dir: &Path, id: u64) -> Result<Self> {
        let path = dir.join(format!("wal_{:016x}.log", id));
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        Ok(Self {
            id,
            path,
            file: BufWriter::new(file),
            size: 0,
        })
    }

    fn open_for_append(path: PathBuf, id: u64) -> Result<Self> {
        let file = OpenOptions::new().append(true).open(&path)?;
        let size = file.metadata()?.len();
        Ok(Self {
            id,
            path,
            file: BufWriter::new(file),
            size,
        })
    }

    fn write(&mut self, entry: &WalEntry) -> Result<()> {
        let bytes = entry.to_bytes();
        self.file.write_all(&bytes)?;
        self.size += bytes.len() as u64;
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.file.flush()?;
        self.file.get_ref().sync_all()?;
        Ok(())
    }
}

/// Write-Ahead Log
pub struct Wal {
    /// Directory for WAL files
    dir: PathBuf,
    /// Active segment
    active: Mutex<Option<WalSegment>>,
    /// Next sequence number
    next_sequence: AtomicU64,
    /// Maximum segment size
    max_segment_size: u64,
    /// Last synced sequence
    last_synced: AtomicU64,
    /// Checkpoint sequence (entries before this can be discarded)
    checkpoint_sequence: AtomicU64,
}

impl Wal {
    /// Create a new WAL
    pub fn new(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let wal = Self {
            dir,
            active: Mutex::new(None),
            next_sequence: AtomicU64::new(1),
            max_segment_size: DEFAULT_SEGMENT_SIZE,
            last_synced: AtomicU64::new(0),
            checkpoint_sequence: AtomicU64::new(0),
        };

        // Recover and find next sequence
        wal.recover()?;

        Ok(wal)
    }

    /// Create with custom segment size
    pub fn with_segment_size(dir: impl AsRef<Path>, segment_size: u64) -> Result<Self> {
        let mut wal = Self::new(dir)?;
        wal.max_segment_size = segment_size;
        Ok(wal)
    }

    /// Recover from existing WAL files
    fn recover(&self) -> Result<()> {
        let mut max_seq = 0u64;
        let mut segments = Vec::new();

        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.extension().map_or(false, |e| e == "log") {
                if let Some(name) = path.file_stem().and_then(|s| s.to_str()) {
                    if let Some(id_str) = name.strip_prefix("wal_") {
                        if let Ok(id) = u64::from_str_radix(id_str, 16) {
                            segments.push((id, path));
                        }
                    }
                }
            }
        }

        segments.sort_by_key(|(id, _)| *id);

        // Read all entries to find max sequence
        for (_, path) in &segments {
            let file = File::open(path)?;
            let mut reader = BufReader::new(file);
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf)?;

            let mut offset = 0;
            while offset < buf.len() {
                match WalEntry::from_bytes(&buf[offset..], offset as u64) {
                    Ok((entry, len)) => {
                        max_seq = max_seq.max(entry.sequence);
                        offset += len;
                    }
                    Err(WalError::IncompleteEntry { .. }) => break,
                    Err(e) => {
                        tracing::warn!("WAL corruption at offset {}: {}", offset, e);
                        break;
                    }
                }
            }
        }

        self.next_sequence.store(max_seq + 1, Ordering::SeqCst);

        // Open last segment for appending if it exists
        if let Some((id, path)) = segments.last() {
            let segment = WalSegment::open_for_append(path.clone(), *id)?;
            *self.active.lock() = Some(segment);
        }

        Ok(())
    }

    fn ensure_segment(&self) -> Result<()> {
        let mut active = self.active.lock();

        let needs_new = match &*active {
            None => true,
            Some(seg) => seg.size >= self.max_segment_size,
        };

        if needs_new {
            // Sync and close current segment
            if let Some(mut seg) = active.take() {
                seg.sync()?;
            }

            // Create new segment
            let id = self.next_sequence.load(Ordering::SeqCst);
            let seg = WalSegment::create(&self.dir, id)?;
            *active = Some(seg);
        }

        Ok(())
    }

    /// Append a write entry
    pub fn append_write(&self, data: Vec<u8>) -> Result<u64> {
        self.append_entry(EntryType::Write, data)
    }

    /// Append a seal entry
    pub fn append_seal(&self, chunk_id: u64) -> Result<u64> {
        let data = chunk_id.to_le_bytes().to_vec();
        self.append_entry(EntryType::Seal, data)
    }

    /// Append a checkpoint entry
    pub fn append_checkpoint(&self) -> Result<u64> {
        let seq = self.append_entry(EntryType::Checkpoint, Vec::new())?;
        self.checkpoint_sequence.store(seq, Ordering::SeqCst);
        Ok(seq)
    }

    fn append_entry(&self, entry_type: EntryType, data: Vec<u8>) -> Result<u64> {
        self.ensure_segment()?;

        let sequence = self.next_sequence.fetch_add(1, Ordering::SeqCst);
        let entry = WalEntry::new(sequence, entry_type, data);

        let mut active = self.active.lock();
        if let Some(seg) = active.as_mut() {
            seg.write(&entry)?;
        }

        Ok(sequence)
    }

    /// Sync WAL to disk
    pub fn sync(&self) -> Result<u64> {
        let mut active = self.active.lock();
        if let Some(seg) = active.as_mut() {
            seg.sync()?;
        }

        let seq = self.next_sequence.load(Ordering::SeqCst) - 1;
        self.last_synced.store(seq, Ordering::SeqCst);
        Ok(seq)
    }

    /// Get the last synced sequence number
    pub fn last_synced_sequence(&self) -> u64 {
        self.last_synced.load(Ordering::SeqCst)
    }

    /// Get the next sequence number
    pub fn next_sequence(&self) -> u64 {
        self.next_sequence.load(Ordering::SeqCst)
    }

    /// Read all entries from WAL
    pub fn read_all(&self) -> Result<Vec<WalEntry>> {
        let mut entries = Vec::new();
        let mut segments = Vec::new();

        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.extension().map_or(false, |e| e == "log") {
                if let Some(name) = path.file_stem().and_then(|s| s.to_str()) {
                    if let Some(id_str) = name.strip_prefix("wal_") {
                        if let Ok(id) = u64::from_str_radix(id_str, 16) {
                            segments.push((id, path));
                        }
                    }
                }
            }
        }

        segments.sort_by_key(|(id, _)| *id);

        for (_, path) in segments {
            let file = File::open(&path)?;
            let mut reader = BufReader::new(file);
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf)?;

            let mut offset = 0;
            while offset < buf.len() {
                match WalEntry::from_bytes(&buf[offset..], offset as u64) {
                    Ok((entry, len)) => {
                        entries.push(entry);
                        offset += len;
                    }
                    Err(WalError::IncompleteEntry { .. }) => break,
                    Err(e) => {
                        tracing::warn!("WAL read error at offset {}: {}", offset, e);
                        break;
                    }
                }
            }
        }

        Ok(entries)
    }

    /// Read entries after a specific sequence number
    pub fn read_after(&self, after_sequence: u64) -> Result<Vec<WalEntry>> {
        let all = self.read_all()?;
        Ok(all
            .into_iter()
            .filter(|e| e.sequence > after_sequence)
            .collect())
    }

    /// Truncate WAL up to checkpoint
    pub fn truncate_to_checkpoint(&self) -> Result<usize> {
        let checkpoint = self.checkpoint_sequence.load(Ordering::SeqCst);
        if checkpoint == 0 {
            return Ok(0);
        }

        let mut removed = 0;
        let mut segments = Vec::new();

        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.extension().map_or(false, |e| e == "log") {
                if let Some(name) = path.file_stem().and_then(|s| s.to_str()) {
                    if let Some(id_str) = name.strip_prefix("wal_") {
                        if let Ok(id) = u64::from_str_radix(id_str, 16) {
                            segments.push((id, path));
                        }
                    }
                }
            }
        }

        segments.sort_by_key(|(id, _)| *id);

        // Keep the last segment (active) and any that contain entries after checkpoint
        for (id, path) in segments {
            // Check if this segment contains only entries before checkpoint
            let file = File::open(&path)?;
            let mut reader = BufReader::new(file);
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf)?;

            let mut max_seq = 0u64;
            let mut offset = 0;
            while offset < buf.len() {
                match WalEntry::from_bytes(&buf[offset..], offset as u64) {
                    Ok((entry, len)) => {
                        max_seq = max_seq.max(entry.sequence);
                        offset += len;
                    }
                    Err(_) => break,
                }
            }

            // Don't remove active segment
            let is_active = self
                .active
                .lock()
                .as_ref()
                .map_or(false, |s| s.id == id);

            if !is_active && max_seq < checkpoint {
                fs::remove_file(&path)?;
                removed += 1;
            }
        }

        Ok(removed)
    }

    /// Get directory path
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

/// WAL entry iterator for streaming recovery
pub struct WalIterator {
    files: VecDeque<PathBuf>,
    current_buf: Vec<u8>,
    current_offset: usize,
    file_offset: u64,
}

impl WalIterator {
    /// Create a new WAL iterator
    pub fn new(dir: &Path) -> Result<Self> {
        let mut files = Vec::new();

        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.extension().map_or(false, |e| e == "log") {
                files.push(path);
            }
        }

        files.sort();

        Ok(Self {
            files: files.into(),
            current_buf: Vec::new(),
            current_offset: 0,
            file_offset: 0,
        })
    }

    fn load_next_file(&mut self) -> Result<bool> {
        if let Some(path) = self.files.pop_front() {
            let mut file = File::open(&path)?;
            self.current_buf.clear();
            file.read_to_end(&mut self.current_buf)?;
            self.current_offset = 0;
            self.file_offset = 0;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

impl Iterator for WalIterator {
    type Item = Result<WalEntry>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.current_offset >= self.current_buf.len() {
                match self.load_next_file() {
                    Ok(true) => continue,
                    Ok(false) => return None,
                    Err(e) => return Some(Err(e)),
                }
            }

            match WalEntry::from_bytes(
                &self.current_buf[self.current_offset..],
                self.file_offset,
            ) {
                Ok((entry, len)) => {
                    self.current_offset += len;
                    self.file_offset += len as u64;
                    return Some(Ok(entry));
                }
                Err(WalError::IncompleteEntry { .. }) => {
                    // Not enough data in current file, try next file
                    self.current_offset = self.current_buf.len(); // Mark as exhausted
                    match self.load_next_file() {
                        Ok(true) => continue,
                        Ok(false) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                Err(e) => {
                    // For other errors like CRC mismatch, skip to next file
                    self.current_offset = self.current_buf.len();
                    return Some(Err(e));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};
    use tempfile::tempdir;

    #[test]
    fn test_wal_entry_serialization() {
        let entry = WalEntry::new(42, EntryType::Write, vec![1, 2, 3, 4, 5]);
        let bytes = entry.to_bytes();

        let (decoded, len) = WalEntry::from_bytes(&bytes, 0).unwrap();
        assert_eq!(decoded.sequence, 42);
        assert_eq!(decoded.entry_type, EntryType::Write);
        assert_eq!(decoded.data, vec![1, 2, 3, 4, 5]);
        assert_eq!(len, bytes.len());
    }

    #[test]
    fn test_wal_basic() {
        let dir = tempdir().unwrap();
        let wal = Wal::new(dir.path()).unwrap();

        let seq1 = wal.append_write(vec![1, 2, 3]).unwrap();
        let seq2 = wal.append_write(vec![4, 5, 6]).unwrap();
        let seq3 = wal.append_seal(100).unwrap();

        assert_eq!(seq1, 1);
        assert_eq!(seq2, 2);
        assert_eq!(seq3, 3);

        wal.sync().unwrap();

        let entries = wal.read_all().unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].entry_type, EntryType::Write);
        assert_eq!(entries[2].entry_type, EntryType::Seal);
    }

    #[test]
    fn test_wal_recovery() {
        let dir = tempdir().unwrap();

        // Write some entries
        {
            let wal = Wal::new(dir.path()).unwrap();
            wal.append_write(vec![1]).unwrap();
            wal.append_write(vec![2]).unwrap();
            wal.append_write(vec![3]).unwrap();
            wal.sync().unwrap();
        }

        // Recover
        {
            let wal = Wal::new(dir.path()).unwrap();
            assert_eq!(wal.next_sequence(), 4);

            let entries = wal.read_all().unwrap();
            assert_eq!(entries.len(), 3);
        }
    }

    #[test]
    fn test_wal_checkpoint() {
        let dir = tempdir().unwrap();
        let wal = Wal::with_segment_size(dir.path(), 1024).unwrap();

        // Write entries
        for i in 0..10 {
            wal.append_write(vec![i as u8]).unwrap();
        }

        // Checkpoint
        let cp_seq = wal.append_checkpoint().unwrap();
        wal.sync().unwrap();

        // Write more
        wal.append_write(vec![100]).unwrap();
        wal.sync().unwrap();

        // Read after checkpoint
        let after = wal.read_after(cp_seq).unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].data, vec![100]);
    }

    #[test]
    fn test_wal_iterator() {
        let dir = tempdir().unwrap();

        // Write entries
        {
            let wal = Wal::new(dir.path()).unwrap();
            for i in 0..5 {
                wal.append_write(vec![i]).unwrap();
            }
            wal.sync().unwrap();
        }

        // Iterate
        let iter = WalIterator::new(dir.path()).unwrap();
        let entries: Vec<_> = iter.collect();

        assert_eq!(entries.len(), 5);
        for (i, result) in entries.iter().enumerate() {
            let entry = result.as_ref().unwrap();
            assert_eq!(entry.data, vec![i as u8]);
        }
    }

    #[test]
    fn test_wal_corruption_detection() {
        let dir = tempdir().unwrap();

        // Write entry
        {
            let wal = Wal::new(dir.path()).unwrap();
            wal.append_write(vec![1, 2, 3]).unwrap();
            wal.sync().unwrap();
        }

        // Corrupt the file
        let mut path = None;
        for entry in fs::read_dir(dir.path()).unwrap() {
            let entry = entry.unwrap();
            if entry.path().extension().map_or(false, |e| e == "log") {
                path = Some(entry.path());
                break;
            }
        }

        if let Some(p) = path {
            let mut file = OpenOptions::new().write(true).open(&p).unwrap();
            file.seek(SeekFrom::Start(10)).unwrap();
            file.write_all(&[0xFF, 0xFF]).unwrap();
        }

        // Try to read - should detect corruption
        let iter = WalIterator::new(dir.path()).unwrap();
        let entries: Vec<_> = iter.collect();
        assert!(entries.iter().any(|r| r.is_err()));
    }
}
