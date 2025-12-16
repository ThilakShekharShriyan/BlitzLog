//! Synchronous, thread-per-connection HTTP server for BlitzLog
//!
//! This is a bare-metal implementation using std::net and OS threads.
//! It demonstrates when a simple threading model can be sufficient
//! and serves as a baseline for comparing against async alternatives.
//!
//! # Design
//!
//! - One thread per connection (simple, predictable)
//! - Thread pool to limit concurrent connections
//! - Minimal HTTP parsing (good enough for the API)
//! - Shared LogStore via Arc
//!
//! # When to use this model
//!
//! - Low to medium concurrency (< 1000 concurrent connections)
//! - CPU-bound workloads where async overhead isn't justified
//! - Simple deployments where fewer dependencies are preferred

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use threadpool::ThreadPool;

use blitzlog::codecs::LogLevel;
use blitzlog::query::{Query, QueryExecutor, QueryResult};
use blitzlog::storage::{LogEntry, LogStore};

/// Server configuration
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address to bind to
    pub bind_addr: String,
    
    /// Number of worker threads
    pub num_workers: usize,
    
    /// Read timeout for connections
    pub read_timeout: Duration,
    
    /// Write timeout for connections
    pub write_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_string(),
            num_workers: num_cpus(),
            read_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(30),
        }
    }
}

/// Returns the number of CPUs available
fn num_cpus() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// The synchronous server
pub struct SyncServer {
    config: ServerConfig,
    store: Arc<LogStore>,
}

impl SyncServer {
    /// Creates a new server with the given config and log store
    pub fn new(config: ServerConfig, store: Arc<LogStore>) -> Self {
        Self { config, store }
    }

    /// Creates a new server with default config
    pub fn with_store(store: Arc<LogStore>) -> Self {
        Self::new(ServerConfig::default(), store)
    }

    /// Runs the server (blocking)
    pub fn run(&self) -> std::io::Result<()> {
        let listener = TcpListener::bind(&self.config.bind_addr)?;
        println!(
            "BlitzLog sync server listening on {}",
            self.config.bind_addr
        );
        println!("Using {} worker threads", self.config.num_workers);

        let pool = ThreadPool::new(self.config.num_workers);
        let store = Arc::clone(&self.store);
        let config = self.config.clone();

        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let store = Arc::clone(&store);
                    let config = config.clone();
                    
                    pool.execute(move || {
                        if let Err(e) = handle_connection(stream, &store, &config) {
                            eprintln!("Connection error: {}", e);
                        }
                    });
                }
                Err(e) => {
                    eprintln!("Accept error: {}", e);
                }
            }
        }

        Ok(())
    }
}

/// Handles a single HTTP connection
fn handle_connection(
    mut stream: TcpStream,
    store: &LogStore,
    config: &ServerConfig,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(config.read_timeout))?;
    stream.set_write_timeout(Some(config.write_timeout))?;

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;

    // Parse request line: "GET /path HTTP/1.1"
    let parts: Vec<&str> = request_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return send_response(&mut stream, 400, "Bad Request", "Invalid request line");
    }

    let method = parts[0];
    let path = parts[1];

    // Read headers (we mostly ignore them for simplicity)
    let mut content_length = 0;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header)?;
        if header.trim().is_empty() {
            break;
        }
        if header.to_lowercase().starts_with("content-length:") {
            if let Some(len_str) = header.split(':').nth(1) {
                content_length = len_str.trim().parse().unwrap_or(0);
            }
        }
    }

    // Read body if present
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        std::io::Read::read_exact(&mut reader, &mut body)?;
    }

    // Route the request
    match (method, path) {
        ("GET", "/health") => {
            send_json_response(&mut stream, 200, r#"{"status":"ok"}"#)
        }
        ("GET", "/stats") => {
            let stats = store.stats();
            let json = format!(
                r#"{{"total_entries":{},"chunk_count":{},"total_bytes":{},"avg_bytes_per_entry":{:.2}}}"#,
                stats.total_entries,
                stats.chunk_count,
                stats.total_data_bytes,
                stats.avg_bytes_per_entry
            );
            send_json_response(&mut stream, 200, &json)
        }
        ("GET", path) if path.starts_with("/query") => {
            handle_query(&mut stream, store, path)
        }
        ("POST", "/query") => {
            handle_query_post(&mut stream, store, &body)
        }
        ("POST", "/ingest") => {
            handle_ingest(&mut stream, store, &body)
        }
        _ => {
            send_response(&mut stream, 404, "Not Found", "Unknown endpoint")
        }
    }
}

/// Handles GET /query?from=...&to=...&level=...
fn handle_query(
    stream: &mut TcpStream,
    store: &LogStore,
    path: &str,
) -> std::io::Result<()> {
    let start_time = Instant::now();
    
    // Parse query parameters
    let mut query = Query::new();
    
    if let Some(query_string) = path.split('?').nth(1) {
        for param in query_string.split('&') {
            let mut kv = param.splitn(2, '=');
            if let (Some(key), Some(value)) = (kv.next(), kv.next()) {
                match key {
                    "from" | "time_start" => {
                        if let Ok(v) = value.parse() {
                            query.time_start = Some(v);
                        }
                    }
                    "to" | "time_end" => {
                        if let Ok(v) = value.parse() {
                            query.time_end = Some(v);
                        }
                    }
                    "level" => {
                        if let Ok(v) = value.parse::<u8>() {
                            query.levels.push(v);
                        }
                    }
                    "limit" => {
                        if let Ok(v) = value.parse() {
                            query.limit = Some(v);
                        }
                    }
                    "offset" => {
                        if let Ok(v) = value.parse() {
                            query.offset = Some(v);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let executor = QueryExecutor::new(store);
    let result = executor.execute(&query);
    let elapsed = start_time.elapsed();

    let json = format_query_result(&result, elapsed);
    send_json_response(stream, 200, &json)
}

/// Handles POST /query with JSON body
fn handle_query_post(
    stream: &mut TcpStream,
    store: &LogStore,
    body: &[u8],
) -> std::io::Result<()> {
    let start_time = Instant::now();
    
    let query: Query = match serde_json::from_slice(body) {
        Ok(q) => q,
        Err(e) => {
            return send_response(stream, 400, "Bad Request", &format!("Invalid JSON: {}", e));
        }
    };

    let executor = QueryExecutor::new(store);
    let result = executor.execute(&query);
    let elapsed = start_time.elapsed();

    let json = format_query_result(&result, elapsed);
    send_json_response(stream, 200, &json)
}

/// Handles POST /ingest with JSON body
fn handle_ingest(
    stream: &mut TcpStream,
    store: &LogStore,
    body: &[u8],
) -> std::io::Result<()> {
    #[derive(serde::Deserialize)]
    struct IngestRequest {
        entries: Vec<IngestEntry>,
    }
    
    #[derive(serde::Deserialize)]
    struct IngestEntry {
        timestamp: u64,
        level: u8,
        message_id: u32,
    }

    let request: IngestRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return send_response(stream, 400, "Bad Request", &format!("Invalid JSON: {}", e));
        }
    };

    let entries: Vec<LogEntry> = request
        .entries
        .iter()
        .map(|e| {
            LogEntry::new(
                e.timestamp,
                LogLevel::from_u8(e.level).unwrap_or(LogLevel::Info),
                e.message_id,
            )
        })
        .collect();

    match store.append(&entries) {
        Ok(()) => {
            let json = format!(r#"{{"ingested":{}}}"#, entries.len());
            send_json_response(stream, 200, &json)
        }
        Err(e) => {
            send_response(stream, 500, "Internal Server Error", e)
        }
    }
}

/// Formats a query result as JSON
fn format_query_result(result: &QueryResult, elapsed: Duration) -> String {
    let entries_json: Vec<String> = result
        .entries
        .iter()
        .map(|e| {
            format!(
                r#"{{"timestamp":{},"level":{},"message_id":{}}}"#,
                e.timestamp, e.level, e.message_id
            )
        })
        .collect();

    format!(
        r#"{{"entries":[{}],"total_matches":{},"chunks_scanned":{},"chunks_skipped":{},"execution_time_us":{},"server_time_us":{}}}"#,
        entries_json.join(","),
        result.total_matches,
        result.chunks_scanned,
        result.chunks_skipped,
        result.execution_time_us,
        elapsed.as_micros()
    )
}

/// Sends an HTTP response
fn send_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    let response = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: text/plain\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        status,
        reason,
        body.len(),
        body
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

/// Sends a JSON HTTP response
fn send_json_response(stream: &mut TcpStream, status: u16, json: &str) -> std::io::Result<()> {
    let response = format!(
        "HTTP/1.1 {} OK\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        status,
        json.len(),
        json
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    println!("BlitzLog Synchronous Server");
    println!("===========================");
    
    // Create a log store with some sample data
    let store = Arc::new(LogStore::new());
    
    // Generate sample data
    println!("Generating sample log data...");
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
                LogEntry::new(now + (batch * 1000 + i) * 1_000_000, level, (batch * 1000 + i) as u32)
            })
            .collect();
        store.append(&entries).unwrap();
    }
    store.flush();
    
    let stats = store.stats();
    println!("Loaded {} entries in {} chunks", stats.total_entries, stats.chunk_count);
    println!("Average bytes per entry: {:.2}", stats.avg_bytes_per_entry);
    println!();
    
    // Start the server
    let config = ServerConfig {
        bind_addr: "127.0.0.1:8080".to_string(),
        ..Default::default()
    };
    
    let server = SyncServer::new(config, store);
    
    println!("Endpoints:");
    println!("  GET  /health           - Health check");
    println!("  GET  /stats            - Store statistics");
    println!("  GET  /query?from=&to=  - Query logs");
    println!("  POST /query            - Query with JSON body");
    println!("  POST /ingest           - Ingest log entries");
    println!();
    
    if let Err(e) = server.run() {
        eprintln!("Server error: {}", e);
        std::process::exit(1);
    }
}
