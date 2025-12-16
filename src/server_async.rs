//! Asynchronous HTTP server for BlitzLog using Tokio + Axum
//!
//! This is a modern async implementation that demonstrates when
//! async I/O shines: many concurrent connections, I/O-bound workloads,
//! and integration with the async ecosystem.
//!
//! # Design
//!
//! - Non-blocking I/O with Tokio runtime
//! - Axum web framework for ergonomic routing
//! - Tower middleware for logging, CORS, etc.
//! - Shared state via Arc
//!
//! # When to use async
//!
//! - High concurrency (thousands of connections)
//! - I/O-bound workloads (waiting on network, disk)
//! - Integration with async libraries
//! - Need for fine-grained cancellation

use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Query as AxumQuery, State},
    http::StatusCode,
    response::Json,
    routing::{get, post},
    Router,
};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::{info, Level};
use tracing_subscriber::FmtSubscriber;

use blitzlog::codecs::LogLevel;
use blitzlog::query::{count_by_level, histogram_by_time, LevelCounts, Query, QueryExecutor, TimeBucket};
use blitzlog::storage::{LogEntry, LogStore};

// ============================================================================
// Application State
// ============================================================================

/// Shared application state
#[derive(Clone)]
struct AppState {
    store: Arc<LogStore>,
    start_time: Instant,
}

impl AppState {
    fn new(store: Arc<LogStore>) -> Self {
        Self {
            store,
            start_time: Instant::now(),
        }
    }
}

// ============================================================================
// API Types
// ============================================================================

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: String,
    uptime_secs: u64,
}

#[derive(Debug, Serialize)]
struct StatsResponse {
    total_entries: u64,
    chunk_count: usize,
    total_bytes: usize,
    avg_bytes_per_entry: f64,
    uptime_secs: u64,
}

#[derive(Debug, Deserialize)]
struct QueryParams {
    #[serde(default)]
    from: Option<u64>,
    #[serde(default)]
    to: Option<u64>,
    #[serde(default)]
    level: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
}

#[derive(Debug, Serialize)]
struct QueryResponse {
    entries: Vec<EntryResponse>,
    total_matches: usize,
    chunks_scanned: usize,
    chunks_skipped: usize,
    execution_time_us: u64,
}

#[derive(Debug, Serialize)]
struct EntryResponse {
    timestamp: u64,
    level: String,
    message_id: u32,
}

#[derive(Debug, Deserialize)]
struct IngestRequest {
    entries: Vec<IngestEntry>,
}

#[derive(Debug, Deserialize)]
struct IngestEntry {
    timestamp: u64,
    level: String,
    message_id: u32,
}

#[derive(Debug, Serialize)]
struct IngestResponse {
    ingested: usize,
}

#[derive(Debug, Deserialize)]
struct HistogramParams {
    #[serde(default)]
    from: Option<u64>,
    #[serde(default)]
    to: Option<u64>,
    #[serde(default = "default_bucket_size")]
    bucket_size: u64,
}

fn default_bucket_size() -> u64 {
    60_000_000_000 // 1 minute in nanoseconds
}

#[derive(Debug, Serialize)]
struct HistogramResponse {
    buckets: Vec<TimeBucket>,
    level_counts: LevelCounts,
    total_entries: usize,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: String,
}

// ============================================================================
// Utility Functions
// ============================================================================

fn level_to_string(level: u8) -> String {
    match level {
        0 => "TRACE".to_string(),
        1 => "DEBUG".to_string(),
        2 => "INFO".to_string(),
        3 => "WARN".to_string(),
        4 => "ERROR".to_string(),
        5 => "FATAL".to_string(),
        _ => format!("UNKNOWN({})", level),
    }
}

fn string_to_level(s: &str) -> Option<LogLevel> {
    match s.to_uppercase().as_str() {
        "TRACE" | "0" => Some(LogLevel::Trace),
        "DEBUG" | "1" => Some(LogLevel::Debug),
        "INFO" | "2" => Some(LogLevel::Info),
        "WARN" | "WARNING" | "3" => Some(LogLevel::Warn),
        "ERROR" | "4" => Some(LogLevel::Error),
        "FATAL" | "5" => Some(LogLevel::Fatal),
        _ => None,
    }
}

// ============================================================================
// Handlers
// ============================================================================

/// GET /health - Health check endpoint
async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        uptime_secs: state.start_time.elapsed().as_secs(),
    })
}

/// GET /stats - Store statistics
async fn stats_handler(State(state): State<AppState>) -> Json<StatsResponse> {
    let stats = state.store.stats();
    Json(StatsResponse {
        total_entries: stats.total_entries,
        chunk_count: stats.chunk_count,
        total_bytes: stats.total_data_bytes,
        avg_bytes_per_entry: stats.avg_bytes_per_entry,
        uptime_secs: state.start_time.elapsed().as_secs(),
    })
}

/// GET /query - Query logs with URL parameters
async fn query_get_handler(
    State(state): State<AppState>,
    AxumQuery(params): AxumQuery<QueryParams>,
) -> Json<QueryResponse> {
    let mut query = Query::new();

    if let Some(from) = params.from {
        query.time_start = Some(from);
    }
    if let Some(to) = params.to {
        query.time_end = Some(to);
    }
    if let Some(level_str) = &params.level {
        // Support comma-separated levels
        for level_name in level_str.split(',') {
            if let Some(level) = string_to_level(level_name.trim()) {
                query.levels.push(level as u8);
            }
        }
    }
    query.limit = params.limit;
    query.offset = params.offset;

    let executor = QueryExecutor::new(&state.store);
    let result = executor.execute(&query);

    let entries: Vec<EntryResponse> = result
        .entries
        .iter()
        .map(|e| EntryResponse {
            timestamp: e.timestamp,
            level: level_to_string(e.level),
            message_id: e.message_id,
        })
        .collect();

    Json(QueryResponse {
        entries,
        total_matches: result.total_matches,
        chunks_scanned: result.chunks_scanned,
        chunks_skipped: result.chunks_skipped,
        execution_time_us: result.execution_time_us,
    })
}

/// POST /query - Query logs with JSON body
async fn query_post_handler(
    State(state): State<AppState>,
    Json(query): Json<Query>,
) -> Json<QueryResponse> {
    let executor = QueryExecutor::new(&state.store);
    let result = executor.execute(&query);

    let entries: Vec<EntryResponse> = result
        .entries
        .iter()
        .map(|e| EntryResponse {
            timestamp: e.timestamp,
            level: level_to_string(e.level),
            message_id: e.message_id,
        })
        .collect();

    Json(QueryResponse {
        entries,
        total_matches: result.total_matches,
        chunks_scanned: result.chunks_scanned,
        chunks_skipped: result.chunks_skipped,
        execution_time_us: result.execution_time_us,
    })
}

/// POST /ingest - Ingest log entries
async fn ingest_handler(
    State(state): State<AppState>,
    Json(request): Json<IngestRequest>,
) -> Result<Json<IngestResponse>, (StatusCode, Json<ErrorResponse>)> {
    let entries: Vec<LogEntry> = request
        .entries
        .iter()
        .map(|e| {
            let level = string_to_level(&e.level).unwrap_or(LogLevel::Info);
            LogEntry::new(e.timestamp, level, e.message_id)
        })
        .collect();

    let count = entries.len();

    match state.store.append(&entries) {
        Ok(()) => Ok(Json(IngestResponse { ingested: count })),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )),
    }
}

/// GET /histogram - Get log distribution over time
async fn histogram_handler(
    State(state): State<AppState>,
    AxumQuery(params): AxumQuery<HistogramParams>,
) -> Json<HistogramResponse> {
    let mut query = Query::new();
    if let Some(from) = params.from {
        query.time_start = Some(from);
    }
    if let Some(to) = params.to {
        query.time_end = Some(to);
    }

    let executor = QueryExecutor::new(&state.store);
    let result = executor.execute(&query);

    let buckets = histogram_by_time(&result.entries, params.bucket_size);
    let level_counts = count_by_level(&result.entries);

    Json(HistogramResponse {
        buckets,
        level_counts,
        total_entries: result.total_matches,
    })
}

/// GET /flush - Force flush current chunk
async fn flush_handler(State(state): State<AppState>) -> Json<StatsResponse> {
    state.store.flush();
    let stats = state.store.stats();
    Json(StatsResponse {
        total_entries: stats.total_entries,
        chunk_count: stats.chunk_count,
        total_bytes: stats.total_data_bytes,
        avg_bytes_per_entry: stats.avg_bytes_per_entry,
        uptime_secs: state.start_time.elapsed().as_secs(),
    })
}

// ============================================================================
// Server Setup
// ============================================================================

/// Creates the Axum router with all routes
fn create_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/stats", get(stats_handler))
        .route("/query", get(query_get_handler).post(query_post_handler))
        .route("/ingest", post(ingest_handler))
        .route("/histogram", get(histogram_handler))
        .route("/flush", post(flush_handler))
        .layer(TraceLayer::new_for_http())
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// Runs the async server
async fn run_server(bind_addr: &str, store: Arc<LogStore>) -> std::io::Result<()> {
    let state = AppState::new(store);
    let app = create_router(state);

    let listener = TcpListener::bind(bind_addr).await?;
    info!("BlitzLog async server listening on {}", bind_addr);

    axum::serve(listener, app).await?;
    Ok(())
}

// ============================================================================
// Main
// ============================================================================

#[tokio::main]
async fn main() {
    // Initialize tracing
    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");

    println!("BlitzLog Asynchronous Server");
    println!("============================");

    // Create a log store with sample data
    let store = Arc::new(LogStore::new());

    // Generate sample data
    info!("Generating sample log data...");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;

    for batch in 0..100 {
        let entries: Vec<LogEntry> = (0..1000)
            .map(|i| {
                let level = match (batch + i) % 10 {
                    0 => LogLevel::Error,
                    1 | 2 => LogLevel::Warn,
                    _ => LogLevel::Info,
                };
                LogEntry::new(
                    now + (batch * 1000 + i) * 1_000_000,
                    level,
                    (batch * 1000 + i) as u32,
                )
            })
            .collect();
        store.append(&entries).unwrap();
    }
    store.flush();

    let stats = store.stats();
    info!(
        "Loaded {} entries in {} chunks",
        stats.total_entries, stats.chunk_count
    );
    info!("Average bytes per entry: {:.2}", stats.avg_bytes_per_entry);

    println!();
    println!("Endpoints:");
    println!("  GET  /health              - Health check");
    println!("  GET  /stats               - Store statistics");
    println!("  GET  /query?from=&to=     - Query logs");
    println!("  POST /query               - Query with JSON body");
    println!("  POST /ingest              - Ingest log entries");
    println!("  GET  /histogram?bucket=   - Time histogram");
    println!("  POST /flush               - Flush current chunk");
    println!();

    let bind_addr = "127.0.0.1:8081";
    if let Err(e) = run_server(bind_addr, store).await {
        eprintln!("Server error: {}", e);
        std::process::exit(1);
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    fn create_test_app() -> Router {
        let store = Arc::new(LogStore::new());
        
        // Add some test data
        let entries = vec![
            LogEntry::new(1000, LogLevel::Info, 1),
            LogEntry::new(2000, LogLevel::Warn, 2),
            LogEntry::new(3000, LogLevel::Error, 3),
        ];
        store.append(&entries).unwrap();
        store.flush();

        let state = AppState::new(store);
        create_router(state)
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let app = create_test_app();

        let response = app
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_stats_endpoint() {
        let app = create_test_app();

        let response = app
            .oneshot(Request::builder().uri("/stats").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_query_endpoint() {
        let app = create_test_app();

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/query?from=0&to=5000&limit=10")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }
}
