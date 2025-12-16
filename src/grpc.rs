//! gRPC API server using Tonic.
//!
//! This module provides a gRPC interface to BlitzLog, enabling
//! high-performance, typed RPC communication with clients.

use crate::codecs::LogLevel as StorageLogLevel;
use crate::query::parallel_scan_chunks;
use crate::storage::{LogEntry as StorageLogEntry, LogStore};
use parking_lot::RwLock;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tonic::Status;

// Include the generated protobuf code
pub mod proto {
    // We'll manually define the types since build.rs generates at compile time
    // In a real build, this would be: tonic::include_proto!("blitzlog");

    use serde::{Deserialize, Serialize};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[repr(i32)]
    pub enum LogLevel {
        Trace = 0,
        Debug = 1,
        Info = 2,
        Warn = 3,
        Error = 4,
        Fatal = 5,
    }

    impl From<i32> for LogLevel {
        fn from(v: i32) -> Self {
            match v {
                0 => LogLevel::Trace,
                1 => LogLevel::Debug,
                2 => LogLevel::Info,
                3 => LogLevel::Warn,
                4 => LogLevel::Error,
                5 => LogLevel::Fatal,
                _ => LogLevel::Info,
            }
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct LogEntry {
        pub timestamp: u64,
        pub level: LogLevel,
        pub message_id: u64,
        pub message: String,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct IngestRequest {
        pub entries: Vec<LogEntry>,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct IngestResponse {
        pub success: bool,
        pub entries_written: u64,
        pub error: String,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct QueryRequest {
        pub time_start: Option<u64>,
        pub time_end: Option<u64>,
        pub levels: Vec<i32>,
        pub message_id: Option<u64>,
        pub text_query: Option<String>,
        pub limit: u32,
        pub offset: u32,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct QueryResponse {
        pub entries: Vec<LogEntry>,
        pub total_scanned: u64,
        pub total_matched: u64,
        pub query_time_ms: f64,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct StatsRequest {}

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct StatsResponse {
        pub total_entries: u64,
        pub total_chunks: u64,
        pub compressed_bytes: u64,
        pub uncompressed_bytes: u64,
        pub compression_ratio: f64,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct HistogramRequest {
        pub time_start: u64,
        pub time_end: u64,
        pub buckets: u32,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct HistogramBucket {
        pub start_time: u64,
        pub end_time: u64,
        pub count: u64,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct HistogramResponse {
        pub buckets: Vec<HistogramBucket>,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct HealthRequest {}

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct HealthResponse {
        pub healthy: bool,
        pub version: String,
        pub uptime_seconds: u64,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct FlushRequest {}

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct FlushResponse {
        pub success: bool,
    }
}

use proto::*;

/// Convert storage log level to proto log level
#[allow(dead_code)]
fn to_proto_level(level: StorageLogLevel) -> LogLevel {
    match level {
        StorageLogLevel::Trace => LogLevel::Trace,
        StorageLogLevel::Debug => LogLevel::Debug,
        StorageLogLevel::Info => LogLevel::Info,
        StorageLogLevel::Warn => LogLevel::Warn,
        StorageLogLevel::Error => LogLevel::Error,
        StorageLogLevel::Fatal => LogLevel::Fatal,
    }
}

/// Convert u8 level to proto log level
fn level_u8_to_proto(level: u8) -> LogLevel {
    match level {
        0 => LogLevel::Trace,
        1 => LogLevel::Debug,
        2 => LogLevel::Info,
        3 => LogLevel::Warn,
        4 => LogLevel::Error,
        5 => LogLevel::Fatal,
        _ => LogLevel::Info,
    }
}

/// Convert proto log level to storage log level
fn from_proto_level(level: LogLevel) -> StorageLogLevel {
    match level {
        LogLevel::Trace => StorageLogLevel::Trace,
        LogLevel::Debug => StorageLogLevel::Debug,
        LogLevel::Info => StorageLogLevel::Info,
        LogLevel::Warn => StorageLogLevel::Warn,
        LogLevel::Error => StorageLogLevel::Error,
        LogLevel::Fatal => StorageLogLevel::Fatal,
    }
}

/// Shared application state
pub struct GrpcState {
    /// Log store
    pub store: Arc<RwLock<LogStore>>,
    /// Number of threads for parallel queries
    pub num_threads: usize,
    /// Start time
    pub start_time: Instant,
}

impl GrpcState {
    /// Create new gRPC state
    pub fn new(store: Arc<RwLock<LogStore>>) -> Self {
        Self {
            store,
            num_threads: 4,
            start_time: Instant::now(),
        }
    }
}

/// gRPC service implementation
pub struct BlitzLogGrpcService {
    state: Arc<GrpcState>,
}

impl BlitzLogGrpcService {
    /// Create a new gRPC service
    pub fn new(state: Arc<GrpcState>) -> Self {
        Self { state }
    }

    /// Handle ingest request
    pub async fn ingest(&self, request: IngestRequest) -> Result<IngestResponse, Status> {
        let entries: Vec<StorageLogEntry> = request
            .entries
            .into_iter()
            .map(|e| StorageLogEntry {
                timestamp: e.timestamp,
                level: from_proto_level(e.level),
                message_id: e.message_id as u32,
            })
            .collect();

        let count = entries.len();

        {
            let store = self.state.store.read();
            for entry in entries {
                store.write_entry(entry);
            }
        }

        Ok(IngestResponse {
            success: true,
            entries_written: count as u64,
            error: String::new(),
        })
    }

    /// Handle query request
    pub async fn query(&self, request: QueryRequest) -> Result<QueryResponse, Status> {
        let start = Instant::now();

        let store = self.state.store.read();
        let chunks = store.chunks();

        // Build level filter
        let levels: Vec<StorageLogLevel> = if request.levels.is_empty() {
            Vec::new()
        } else {
            request
                .levels
                .iter()
                .map(|&l| from_proto_level(LogLevel::from(l)))
                .collect()
        };

        let total_entries = store.total_entries();
        drop(store); // Release the lock before parallel scan

        // Execute query using the free function
        let time_start = request.time_start.unwrap_or(0);
        let time_end = request.time_end.unwrap_or(u64::MAX);
        let results = parallel_scan_chunks(
            &chunks,
            time_start,
            time_end,
            &levels,
            self.state.num_threads,
        );

        let total_matched = results.len();

        // Apply offset and limit
        let offset = request.offset as usize;
        let limit = if request.limit == 0 {
            1000
        } else {
            request.limit as usize
        };

        let entries: Vec<LogEntry> = results
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|e| LogEntry {
                timestamp: e.timestamp,
                level: level_u8_to_proto(e.level),
                message_id: e.message_id as u64,
                message: String::new(),
            })
            .collect();

        let query_time_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(QueryResponse {
            entries,
            total_scanned: total_entries,
            total_matched: total_matched as u64,
            query_time_ms,
        })
    }

    /// Handle stats request
    pub async fn get_stats(&self, _request: StatsRequest) -> Result<StatsResponse, Status> {
        let store = self.state.store.read();
        let stats = store.stats();

        let compression_ratio = if stats.compressed_bytes > 0 {
            stats.uncompressed_bytes as f64 / stats.compressed_bytes as f64
        } else {
            1.0
        };

        Ok(StatsResponse {
            total_entries: stats.total_entries as u64,
            total_chunks: stats.total_chunks as u64,
            compressed_bytes: stats.compressed_bytes as u64,
            uncompressed_bytes: stats.uncompressed_bytes as u64,
            compression_ratio,
        })
    }

    /// Handle histogram request
    pub async fn get_histogram(
        &self,
        request: HistogramRequest,
    ) -> Result<HistogramResponse, Status> {
        let store = self.state.store.read();
        let chunks = store.chunks();

        let buckets = request.buckets.max(1) as usize;
        let time_range = request.time_end.saturating_sub(request.time_start);
        let bucket_size = time_range / buckets as u64;

        let mut histogram: Vec<u64> = vec![0; buckets];

        // Scan all entries and bucket them
        for chunk in &chunks {
            if let Ok(entries) = chunk.read_entries() {
                for entry in entries {
                    if entry.timestamp >= request.time_start && entry.timestamp < request.time_end {
                        let bucket_idx =
                            ((entry.timestamp - request.time_start) / bucket_size.max(1)) as usize;
                        if bucket_idx < buckets {
                            histogram[bucket_idx] += 1;
                        }
                    }
                }
            }
        }

        let result: Vec<HistogramBucket> = histogram
            .into_iter()
            .enumerate()
            .map(|(i, count)| HistogramBucket {
                start_time: request.time_start + (i as u64 * bucket_size),
                end_time: request.time_start + ((i + 1) as u64 * bucket_size),
                count,
            })
            .collect();

        Ok(HistogramResponse { buckets: result })
    }

    /// Handle health check
    pub async fn health_check(&self, _request: HealthRequest) -> Result<HealthResponse, Status> {
        let uptime = self.state.start_time.elapsed().as_secs();

        Ok(HealthResponse {
            healthy: true,
            version: env!("CARGO_PKG_VERSION").to_string(),
            uptime_seconds: uptime,
        })
    }

    /// Handle flush request
    pub async fn flush(&self, _request: FlushRequest) -> Result<FlushResponse, Status> {
        let mut store = self.state.store.write();
        store.flush();

        Ok(FlushResponse { success: true })
    }
}

/// gRPC server configuration
#[derive(Debug, Clone)]
pub struct GrpcServerConfig {
    /// Listen address
    pub addr: SocketAddr,
    /// Maximum message size (bytes)
    pub max_message_size: usize,
    /// Request timeout
    pub timeout: Duration,
}

impl Default for GrpcServerConfig {
    fn default() -> Self {
        Self {
            addr: "0.0.0.0:50051".parse().unwrap(),
            max_message_size: 16 * 1024 * 1024, // 16 MB
            timeout: Duration::from_secs(30),
        }
    }
}

/// Simple gRPC server runner
pub struct GrpcServer {
    config: GrpcServerConfig,
    state: Arc<GrpcState>,
}

impl GrpcServer {
    /// Create a new gRPC server
    pub fn new(config: GrpcServerConfig, store: Arc<RwLock<LogStore>>) -> Self {
        let state = Arc::new(GrpcState::new(store));
        Self { config, state }
    }

    /// Create with default config
    pub fn with_store(store: Arc<RwLock<LogStore>>) -> Self {
        Self::new(GrpcServerConfig::default(), store)
    }

    /// Get the service for use with a custom server setup
    pub fn service(&self) -> BlitzLogGrpcService {
        BlitzLogGrpcService::new(self.state.clone())
    }

    /// Get the listen address
    pub fn addr(&self) -> SocketAddr {
        self.config.addr
    }
}

/// Trait for gRPC service (to allow mocking in tests)
#[async_trait::async_trait]
pub trait BlitzLogService: Send + Sync {
    async fn ingest(&self, request: IngestRequest) -> Result<IngestResponse, Status>;
    async fn query(&self, request: QueryRequest) -> Result<QueryResponse, Status>;
    async fn get_stats(&self, request: StatsRequest) -> Result<StatsResponse, Status>;
    async fn get_histogram(&self, request: HistogramRequest) -> Result<HistogramResponse, Status>;
    async fn health_check(&self, request: HealthRequest) -> Result<HealthResponse, Status>;
    async fn flush(&self, request: FlushRequest) -> Result<FlushResponse, Status>;
}

#[async_trait::async_trait]
impl BlitzLogService for BlitzLogGrpcService {
    async fn ingest(&self, request: IngestRequest) -> Result<IngestResponse, Status> {
        self.ingest(request).await
    }

    async fn query(&self, request: QueryRequest) -> Result<QueryResponse, Status> {
        self.query(request).await
    }

    async fn get_stats(&self, request: StatsRequest) -> Result<StatsResponse, Status> {
        self.get_stats(request).await
    }

    async fn get_histogram(&self, request: HistogramRequest) -> Result<HistogramResponse, Status> {
        self.get_histogram(request).await
    }

    async fn health_check(&self, request: HealthRequest) -> Result<HealthResponse, Status> {
        self.health_check(request).await
    }

    async fn flush(&self, request: FlushRequest) -> Result<FlushResponse, Status> {
        self.flush(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_state() -> Arc<GrpcState> {
        let store = Arc::new(RwLock::new(LogStore::new()));
        Arc::new(GrpcState::new(store))
    }

    #[tokio::test]
    async fn test_grpc_ingest() {
        let state = create_test_state();
        let service = BlitzLogGrpcService::new(state.clone());

        let request = IngestRequest {
            entries: vec![
                LogEntry {
                    timestamp: 1000,
                    level: LogLevel::Info,
                    message_id: 1,
                    message: "test".to_string(),
                },
                LogEntry {
                    timestamp: 2000,
                    level: LogLevel::Error,
                    message_id: 2,
                    message: "error".to_string(),
                },
            ],
        };

        let response = service.ingest(request).await.unwrap();
        assert!(response.success);
        assert_eq!(response.entries_written, 2);
    }

    #[tokio::test]
    async fn test_grpc_query() {
        let state = create_test_state();
        let service = BlitzLogGrpcService::new(state.clone());

        // Ingest some data
        let ingest_request = IngestRequest {
            entries: (0..100)
                .map(|i| LogEntry {
                    timestamp: i * 100,
                    level: if i % 2 == 0 {
                        LogLevel::Info
                    } else {
                        LogLevel::Error
                    },
                    message_id: i,
                    message: format!("msg {}", i),
                })
                .collect(),
        };
        service.ingest(ingest_request).await.unwrap();

        // Flush to create chunks
        service.flush(FlushRequest {}).await.unwrap();

        // Query
        let query_request = QueryRequest {
            time_start: Some(0),
            time_end: Some(5000),
            limit: 50,
            ..Default::default()
        };

        let response = service.query(query_request).await.unwrap();
        assert!(response.entries.len() <= 50);
    }

    #[tokio::test]
    async fn test_grpc_stats() {
        let state = create_test_state();
        let service = BlitzLogGrpcService::new(state.clone());

        let response = service.get_stats(StatsRequest {}).await.unwrap();
        assert_eq!(response.total_entries, 0);
        assert_eq!(response.total_chunks, 0);
    }

    #[tokio::test]
    async fn test_grpc_health() {
        let state = create_test_state();
        let service = BlitzLogGrpcService::new(state.clone());

        let response = service.health_check(HealthRequest {}).await.unwrap();
        assert!(response.healthy);
        assert!(!response.version.is_empty());
    }

    #[tokio::test]
    async fn test_grpc_histogram() {
        let state = create_test_state();
        let service = BlitzLogGrpcService::new(state.clone());

        // Ingest some data
        let ingest_request = IngestRequest {
            entries: (0..100)
                .map(|i| LogEntry {
                    timestamp: i * 100,
                    level: LogLevel::Info,
                    message_id: i,
                    message: String::new(),
                })
                .collect(),
        };
        service.ingest(ingest_request).await.unwrap();
        service.flush(FlushRequest {}).await.unwrap();

        // Get histogram
        let request = HistogramRequest {
            time_start: 0,
            time_end: 10000,
            buckets: 10,
        };

        let response = service.get_histogram(request).await.unwrap();
        assert_eq!(response.buckets.len(), 10);
    }
}
