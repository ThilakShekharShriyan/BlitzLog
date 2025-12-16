//! BlitzLog - A high-performance, compressed log store
//!
//! BlitzLog is designed for fast log ingestion and querying with:
//!
//! - **Efficient encoding**: Delta + varint encoding for timestamps and IDs
//! - **Cache-optimized storage**: 64-byte aligned chunk headers
//! - **SIMD-accelerated queries**: Process 4-8 values at a time
//! - **Flexible serving**: Both sync and async server implementations
//!
//! # Quick Start
//!
//! ```rust
//! use blitzlog::storage::{LogStore, LogEntry};
//! use blitzlog::codecs::LogLevel;
//! use blitzlog::query::{Query, QueryExecutor};
//!
//! // Create a log store
//! let store = LogStore::new();
//!
//! // Append entries
//! let entries = vec![
//!     LogEntry::new(1000, LogLevel::Info, 1),
//!     LogEntry::new(2000, LogLevel::Warn, 2),
//!     LogEntry::new(3000, LogLevel::Error, 3),
//! ];
//! store.append(&entries).unwrap();
//!
//! // Query the store
//! let executor = QueryExecutor::new(&store);
//! let query = Query::new()
//!     .time_range(0, 5000)
//!     .level(LogLevel::Error);
//! let result = executor.execute(&query);
//!
//! println!("Found {} matching entries", result.total_matches);
//! ```
//!
//! # Architecture
//!
//! ## Storage Layer
//!
//! Logs are stored in compressed chunks with cache-line aligned headers:
//!
//! ```text
//! +------------------+
//! | ChunkHeader (64B)|  <- Aligned to cache line
//! +------------------+
//! | Timestamps       |  <- Delta + varint encoded
//! +------------------+
//! | Levels           |  <- Bit-packed (3 bits each)
//! +------------------+
//! | Message IDs      |  <- Delta + varint encoded
//! +------------------+
//! ```
//!
//! ## Query Engine
//!
//! Three-stage filtering:
//! 1. Skip entire chunks using header metadata
//! 2. SIMD-accelerated scanning within chunks
//! 3. Scalar processing for remaining elements
//!
//! ## Concurrency Models
//!
//! Two server implementations demonstrate different trade-offs:
//!
//! - **Sync server**: Thread-per-connection, simple, predictable
//! - **Async server**: Tokio + Axum, scales to many connections
//!
//! ## Advanced Features
//!
//! - **Persistent storage**: Memory-mapped files for durable storage
//! - **Write-ahead log**: Durability guarantees with WAL
//! - **Bloom filters**: Fast message ID lookups
//! - **gRPC API**: High-performance RPC interface
//! - **Distributed mode**: Raft consensus for replication
//! - **Full-text search**: Inverted index for log messages

// Core modules
pub mod codecs;
pub mod query;
pub mod storage;

// Advanced modules
pub mod bloom;
pub mod distributed;
pub mod grpc;
pub mod persistent;
pub mod search;
pub mod wal;

// Re-export commonly used types
pub use codecs::LogLevel;
pub use query::{Query, QueryExecutor, QueryResult};
pub use storage::{Chunk, ChunkHeader, LogEntry, LogStore};

// Re-export advanced types
pub use bloom::{BloomFilter, ChunkBloomIndex};
pub use distributed::{RaftCluster, RaftConfig, RaftEngine};
pub use grpc::{BlitzLogGrpcService, GrpcServer, GrpcServerConfig};
pub use persistent::{PersistentFile, PersistentStore};
pub use search::{InvertedIndex, SearchEngine, SearchResult};
pub use wal::{Wal, WalEntry};

/// Version information
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns version information as a formatted string
pub fn version_info() -> String {
    format!(
        "BlitzLog v{}\n\
         A high-performance, compressed log store",
        VERSION
    )
}
