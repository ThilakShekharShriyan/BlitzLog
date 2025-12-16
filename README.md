# BlitzLog

<p align="center">
  <strong>⚡ A high-performance, compressed log store written in Rust ⚡</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#api">API</a> •
  <a href="#benchmarks">Benchmarks</a>
</p>

---

BlitzLog is a blazingly fast, memory-efficient log storage engine designed for high-throughput logging systems. It combines cutting-edge compression techniques with SIMD-accelerated queries to deliver exceptional performance while maintaining durability guarantees.

## Why BlitzLog?

- 🚀 **Blazing Fast**: Process 100M+ log entries per second with SIMD acceleration
- 📦 **Compact Storage**: 4-8x compression with delta + varint encoding
- 🔍 **Instant Queries**: Sub-millisecond query latency on millions of entries
- 💾 **Durable**: Write-ahead logging ensures no data loss
- 🌐 **Distributed**: Built-in Raft consensus for horizontal scaling
- 🔎 **Full-Text Search**: Inverted index with BM25 ranking

## Features

### Core Features
- **Efficient Encoding**: Delta + varint encoding for timestamps and IDs achieves 4-8x compression
- **Cache-Optimized Storage**: 64-byte aligned chunk headers for optimal cache line usage
- **SIMD-Accelerated Queries**: Process 4-8 values at a time using AVX2 intrinsics
- **Flexible Serving**: Both synchronous (thread-per-connection) and asynchronous (Tokio + Axum) servers
- **Arena Allocation**: Minimizes malloc overhead and fragmentation
- **Comprehensive Benchmarks**: Criterion benchmarks for encoding, decoding, and queries

### Advanced Features
- **Persistent Storage**: Memory-mapped file-based storage for efficient I/O
- **Write-Ahead Log (WAL)**: Durability guarantees with CRC32 checksums and crash recovery
- **Bloom Filters**: Probabilistic data structure for fast message ID lookups
- **gRPC API**: High-performance RPC interface with Protocol Buffers
- **Raft Consensus**: Distributed mode with leader election and log replication
- **Full-Text Search**: Inverted index with tokenization, BM25 ranking, and fuzzy matching

## Architecture

### Data Layout

Logs are stored in compressed chunks:

```
+------------------+
| ChunkHeader (64B)|  <- Aligned to cache line
+------------------+
| Timestamps       |  <- Delta + varint encoded
+------------------+
| Levels           |  <- Bit-packed (3 bits each)
+------------------+
| Message IDs      |  <- Delta + varint encoded
+------------------+
```

### Query Pipeline

Three-stage filtering for maximum performance:

1. **Chunk Filtering**: Skip entire chunks using header metadata (time range, level bitmap)
2. **SIMD Scanning**: Process 4 u64 values at a time with branchless comparisons
3. **Scalar Tail**: Handle remaining elements that don't fill a SIMD register

### Concurrency Models

Two server implementations for different use cases:

| Feature | Sync Server | Async Server |
|---------|-------------|--------------|
| Model | Thread-per-connection | Tokio + Axum |
| Best For | CPU-bound, low concurrency | I/O-bound, high concurrency |
| Complexity | Simple | More complex |
| Port | 8080 | 8081 |

## Quick Start

### Prerequisites

- Rust 1.70+ (for SIMD intrinsics)
- Cargo (comes with Rust)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/blitzlog.git
cd blitzlog

# Build in release mode
cargo build --release

# Run tests
cargo test
```

### Build

```bash
cargo build --release
```

### Run the Async Server

```bash
cargo run --release --bin blitzlog_server_async
```

### Run the Sync Server

```bash
cargo run --release --bin blitzlog_server_sync
```

### CLI Usage

```bash
# Show help
cargo run --bin blitzlog -- --help

# Run benchmarks
cargo run --bin blitzlog -- bench --all --entries 100000

# Query with the CLI
cargo run --bin blitzlog -- query --from 0 --to 1000000000000 --level ERROR --limit 10

# Generate test data
cargo run --bin blitzlog -- ingest --generate 100000
```

## API Endpoints

Both servers expose the same HTTP API:

| Endpoint     | Method | Description               | Example |
|----------    |--------|-------------      |---------|
| `/health`    | GET    | Health check      | Returns `{"status": "ok"}` |
| `/stats`     | GET    | Store statistics  | Entry count, chunk count, compression ratio |
| `/query`     | GET    | Query logs with URL params | Filter by time, level, limit |
| `/query`     | POST   | Query logs with JSON body | Complex queries with multiple filters |
| `/ingest`    | POST   | Ingest log entries | Batch insert log entries |
| `/histogram` | GET    | Get time-based histogram | Bucketed entry counts |
| `/flush`     | POST   | Force flush current chunk | Persist buffered entries |

### Query Examples

```bash
# Query by time range
curl "http://localhost:8081/query?from=1000&to=2000&limit=100"

# Query by log level
curl "http://localhost:8081/query?level=ERROR,WARN&limit=50"

# Query with JSON body
curl -X POST http://localhost:8081/query \
  -H "Content-Type: application/json" \
  -d '{"time_start": 1000, "time_end": 2000, "levels": [4, 5], "limit": 100}'

# Ingest logs
curl -X POST http://localhost:8081/ingest \
  -H "Content-Type: application/json" \
  -d '{"entries": [{"timestamp": 1234567890, "level": "INFO", "message_id": 42}]}'
```

## Benchmarks

Run all benchmarks:

```bash
cargo bench
```

Run specific benchmark:

```bash
# Encoding/decoding benchmarks
cargo bench --bench encode_decode

# Query benchmarks
cargo bench --bench query
```

### Expected Performance

On a modern CPU (e.g., Apple M1, Intel 12th gen):

| Operation | Throughput | Latency |
|-----------|-----------|---------|
| Delta+varint encode | 50-100M entries/sec | ~10-20ns/entry |
| Delta+varint decode | 30-50M entries/sec | ~20-30ns/entry |
| SIMD timestamp filter | 100-200M entries/sec | ~5-10ns/entry |
| Full query (1M entries) | - | 5-10ms |
| Bloom filter lookup | 10M+ ops/sec | ~100ns |
| WAL append | 1M+ entries/sec | ~1μs/entry |
| Full-text search | 100K+ docs/sec | <1ms |

## Profiling

### Using perf (Linux)

```bash
# Build with debug symbols
cargo build --release

# Profile the server under load
perf record -g ./target/release/blitzlog_server_sync

# Generate flamegraph
perf script | stackcollapse-perf | flamegraph > flame.svg
```

### Using Instruments (macOS)

```bash
# Profile with Instruments
xcrun xctrace record --template "Time Profiler" \
  --launch ./target/release/blitzlog_server_async
```

## Code Structure

```
blitzlog/
├── Cargo.toml              # Project configuration
├── build.rs                # Build script for protobuf compilation
├── proto/
│   └── blitzlog.proto      # gRPC service definitions
├── benches/
│   ├── encode_decode.rs    # Codec benchmarks
│   └── query.rs            # Query benchmarks
└── src/
    ├── lib.rs              # Library entry point
    ├── codecs.rs           # Delta + varint + bit-packing (no_std friendly)
    ├── storage.rs          # Chunk format, arena allocator, alignment
    ├── query.rs            # SIMD scan & filter
    ├── persistent.rs       # Memory-mapped persistent storage
    ├── wal.rs              # Write-ahead log for durability
    ├── bloom.rs            # Bloom filters for fast lookups
    ├── grpc.rs             # gRPC API server
    ├── distributed.rs      # Raft consensus implementation
    ├── search.rs           # Full-text search with inverted index
    ├── server_sync.rs      # Thread-per-connection TCP server
    ├── server_async.rs     # Tokio + Axum async server
    └── cli.rs              # Command-line interface
```

## Module Overview

| Module | Description | Key Types |
|--------|-------------|-----------|
| `codecs` | Compression algorithms | `encode_varint_u64`, `encode_u64_delta_varint`, `pack_log_levels` |
| `storage` | Chunk-based log storage | `LogStore`, `Chunk`, `ChunkHeader`, `Arena` |
| `query` | Query execution engine | `Query`, `QueryExecutor`, `QueryResult`, `FilterMask` |
| `persistent` | Mmap-based persistence | `PersistentFile`, `PersistentStore`, `FileHeader` |
| `wal` | Write-ahead logging | `Wal`, `WalEntry`, `WalIterator`, `WalSegment` |
| `bloom` | Probabilistic filters | `BloomFilter`, `BlockedBloomFilter`, `ChunkBloomIndex` |
| `grpc` | gRPC server | `BlitzLogGrpcService`, `GrpcServer`, `GrpcState` |
| `distributed` | Raft consensus | `RaftEngine`, `RaftCluster`, `RaftLogEntry` |
| `search` | Full-text search | `SearchEngine`, `InvertedIndex`, `Tokenizer`, `Query` |

## Design Decisions

### Why Delta Encoding?

Log timestamps are typically monotonically increasing with small intervals. Delta encoding transforms:
- `[1000000, 1000100, 1000150, 1000300]` into
- `[1000000, 100, 50, 150]`

The deltas are much smaller and compress better with varint encoding.

### Why Cache Line Alignment?

- Modern CPUs fetch memory in 64-byte cache lines
- Misaligned access can cause two cache line fetches instead of one
- Aligned headers avoid false sharing in concurrent access
- Prefetching works more effectively

### Why SIMD?

Processing 4 timestamps at once with AVX2:
- Eliminates branch mispredictions
- Better instruction-level parallelism
- ~3-4x throughput improvement over scalar code

### Why Both Sync and Async?

Each model has trade-offs:

**Sync (thread-per-connection)**:
- Simpler mental model
- No async overhead for CPU-bound work
- Better for low-connection scenarios

**Async (Tokio)**:
- Scales to thousands of connections
- Better resource utilization when I/O-bound
- Integrates with async ecosystem

## Testing

BlitzLog has comprehensive test coverage across all modules:

```bash
# Run all tests
cargo test

# Run tests with output
cargo test -- --nocapture

# Run specific module tests
cargo test bloom::tests
cargo test wal::tests
cargo test distributed::tests
```

**Test Coverage:**
- 69 unit tests in the core library
- 3 server integration tests
- 4 documentation tests
- Tests for all major components: storage, WAL, bloom filters, Raft, search

## Future Work

- [x] Persistent storage (mmap-based)
- [x] Write-ahead log for durability
- [x] Bloom filters for message ID lookups
- [x] gRPC API
- [x] Distributed mode with Raft consensus
- [x] Full-text search with inverted index
- [ ] Compression with zstd/lz4 for cold storage
- [ ] Time-series optimizations (downsampling, rollups)
- [ ] Metrics and observability (Prometheus, OpenTelemetry)
- [ ] Multi-tenancy support
- [ ] S3/GCS backend for tiered storage

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  Made with ❤️ and 🦀 Rust
</p>
