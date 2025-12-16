//! BlitzLog CLI - Command-line interface for log ingestion and querying
//!
//! # Usage
//!
//! ```bash
//! # Start the sync server
//! blitzlog server --mode sync --port 8080
//!
//! # Start the async server
//! blitzlog server --mode async --port 8081
//!
//! # Ingest logs from stdin
//! cat logs.json | blitzlog ingest --stdin
//!
//! # Query logs
//! blitzlog query --from 1000 --to 2000 --level ERROR
//!
//! # Run benchmarks
//! blitzlog bench --entries 100000
//! ```

use std::io::{self, BufRead};
use std::time::Instant;

use clap::{Parser, Subcommand};

use blitzlog::codecs::LogLevel;
use blitzlog::query::{Query, QueryExecutor};
use blitzlog::storage::{LogEntry, LogStore};

#[derive(Parser)]
#[command(name = "blitzlog")]
#[command(author = "BlitzLog Team")]
#[command(version = env!("CARGO_PKG_VERSION"))]
#[command(about = "A high-performance, compressed log store", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the BlitzLog server
    Server {
        /// Server mode: sync or async
        #[arg(short, long, default_value = "async")]
        mode: String,

        /// Port to listen on
        #[arg(short, long, default_value = "8080")]
        port: u16,

        /// Host to bind to
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Number of worker threads (sync mode only)
        #[arg(short, long)]
        workers: Option<usize>,
    },

    /// Ingest log entries
    Ingest {
        /// Read from stdin
        #[arg(long)]
        stdin: bool,

        /// Input file path
        #[arg(short, long)]
        file: Option<String>,

        /// Generate random test data
        #[arg(long)]
        generate: Option<usize>,
    },

    /// Query log entries
    Query {
        /// Start timestamp
        #[arg(long)]
        from: Option<u64>,

        /// End timestamp
        #[arg(long)]
        to: Option<u64>,

        /// Filter by log level (TRACE, DEBUG, INFO, WARN, ERROR, FATAL)
        #[arg(short, long)]
        level: Option<String>,

        /// Maximum results to return
        #[arg(long, default_value = "100")]
        limit: usize,

        /// Output format: json or table
        #[arg(short, long, default_value = "table")]
        format: String,
    },

    /// Run performance benchmarks
    Bench {
        /// Number of entries to benchmark with
        #[arg(short, long, default_value = "100000")]
        entries: usize,

        /// Run encoding benchmark
        #[arg(long)]
        encode: bool,

        /// Run query benchmark
        #[arg(long)]
        query: bool,

        /// Run all benchmarks
        #[arg(long)]
        all: bool,
    },

    /// Display store statistics
    Stats,

    /// Show version and build info
    Info,
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Server {
            mode,
            port,
            host,
            workers,
        } => {
            run_server(&mode, &host, port, workers);
        }
        Commands::Ingest {
            stdin,
            file,
            generate,
        } => {
            run_ingest(stdin, file, generate);
        }
        Commands::Query {
            from,
            to,
            level,
            limit,
            format,
        } => {
            run_query(from, to, level, limit, &format);
        }
        Commands::Bench {
            entries,
            encode,
            query,
            all,
        } => {
            run_bench(entries, encode, query, all);
        }
        Commands::Stats => {
            run_stats();
        }
        Commands::Info => {
            println!("{}", blitzlog::version_info());
            println!();
            println!("Features:");
            println!("  - Delta + varint encoding for timestamps");
            println!("  - Cache-line aligned chunk headers (64 bytes)");
            println!("  - SIMD-accelerated query filtering");
            println!("  - Thread-per-connection sync server");
            println!("  - Tokio + Axum async server");
        }
    }
}

fn run_server(mode: &str, host: &str, port: u16, _workers: Option<usize>) {
    let bind_addr = format!("{}:{}", host, port);

    match mode {
        "sync" => {
            println!("Starting sync server on {}...", bind_addr);
            println!("Use `cargo run --bin blitzlog_server_sync` for full functionality");
        }
        "async" => {
            println!("Starting async server on {}...", bind_addr);
            println!("Use `cargo run --bin blitzlog_server_async` for full functionality");
        }
        _ => {
            eprintln!("Unknown mode: {}. Use 'sync' or 'async'", mode);
            std::process::exit(1);
        }
    }
}

fn run_ingest(stdin: bool, file: Option<String>, generate: Option<usize>) {
    let store = LogStore::new();

    if let Some(count) = generate {
        println!("Generating {} random log entries...", count);
        let start = Instant::now();

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;

        for batch in 0..(count / 1000).max(1) {
            let entries: Vec<LogEntry> = (0..1000.min(count - batch * 1000))
                .map(|i| {
                    let idx = batch * 1000 + i;
                    let level = match idx % 10 {
                        0 => LogLevel::Error,
                        1 | 2 => LogLevel::Warn,
                        8 => LogLevel::Debug,
                        9 => LogLevel::Trace,
                        _ => LogLevel::Info,
                    };
                    LogEntry::new(now + idx as u64 * 1_000_000, level, idx as u32)
                })
                .collect();
            store.append(&entries).unwrap();
        }

        let elapsed = start.elapsed();
        let stats = store.stats();

        println!("Generated {} entries in {:?}", count, elapsed);
        println!(
            "Throughput: {:.0} entries/sec",
            count as f64 / elapsed.as_secs_f64()
        );
        println!("Chunks: {}", stats.chunk_count);
        println!("Total bytes: {}", stats.total_data_bytes);
        println!(
            "Avg bytes/entry: {:.2}",
            stats.avg_bytes_per_entry
        );
    } else if stdin {
        println!("Reading from stdin (JSON format, one entry per line)...");
        let stdin = io::stdin();
        let mut count = 0;

        for line in stdin.lock().lines() {
            if let Ok(line) = line {
                // Parse JSON entry
                if let Ok(entry) = parse_json_entry(&line) {
                    store.append_one(entry).unwrap();
                    count += 1;
                }
            }
        }

        println!("Ingested {} entries", count);
    } else if let Some(path) = file {
        println!("Reading from file: {}", path);
        // File reading would go here
        eprintln!("File reading not implemented yet");
    } else {
        eprintln!("Specify --stdin, --file, or --generate");
        std::process::exit(1);
    }
}

fn parse_json_entry(line: &str) -> Result<LogEntry, &'static str> {
    #[derive(serde::Deserialize)]
    struct JsonEntry {
        timestamp: u64,
        level: String,
        message_id: u32,
    }

    let parsed: JsonEntry = serde_json::from_str(line).map_err(|_| "invalid JSON")?;

    let level = match parsed.level.to_uppercase().as_str() {
        "TRACE" => LogLevel::Trace,
        "DEBUG" => LogLevel::Debug,
        "INFO" => LogLevel::Info,
        "WARN" | "WARNING" => LogLevel::Warn,
        "ERROR" => LogLevel::Error,
        "FATAL" => LogLevel::Fatal,
        _ => LogLevel::Info,
    };

    Ok(LogEntry::new(parsed.timestamp, level, parsed.message_id))
}

fn run_query(
    from: Option<u64>,
    to: Option<u64>,
    level: Option<String>,
    limit: usize,
    format: &str,
) {
    // Create a demo store with sample data
    let store = create_demo_store();

    let mut query = Query::new();
    if let Some(f) = from {
        query.time_start = Some(f);
    }
    if let Some(t) = to {
        query.time_end = Some(t);
    }
    if let Some(l) = level {
        let level_val = match l.to_uppercase().as_str() {
            "TRACE" => 0,
            "DEBUG" => 1,
            "INFO" => 2,
            "WARN" => 3,
            "ERROR" => 4,
            "FATAL" => 5,
            _ => 2,
        };
        query.levels.push(level_val);
    }
    query.limit = Some(limit);

    let executor = QueryExecutor::new(&store);
    let start = Instant::now();
    let result = executor.execute(&query);
    let elapsed = start.elapsed();

    match format {
        "json" => {
            let json = serde_json::to_string_pretty(&result).unwrap();
            println!("{}", json);
        }
        _ => {
            println!("Query Results");
            println!("=============");
            println!(
                "Total matches: {} (showing {})",
                result.total_matches,
                result.entries.len()
            );
            println!(
                "Chunks: {} scanned, {} skipped",
                result.chunks_scanned, result.chunks_skipped
            );
            println!("Execution time: {} µs", result.execution_time_us);
            println!("Client time: {:?}", elapsed);
            println!();

            if !result.entries.is_empty() {
                println!("{:<20} {:<8} {:<12}", "TIMESTAMP", "LEVEL", "MESSAGE_ID");
                println!("{}", "-".repeat(42));

                for entry in &result.entries {
                    let level_str = match entry.level {
                        0 => "TRACE",
                        1 => "DEBUG",
                        2 => "INFO",
                        3 => "WARN",
                        4 => "ERROR",
                        5 => "FATAL",
                        _ => "???",
                    };
                    println!("{:<20} {:<8} {:<12}", entry.timestamp, level_str, entry.message_id);
                }
            }
        }
    }
}

fn run_bench(entries: usize, encode: bool, query: bool, all: bool) {
    let run_encode = encode || all || (!encode && !query);
    let run_query = query || all;

    println!("BlitzLog Benchmark");
    println!("==================");
    println!("Entries: {}", entries);
    println!();

    // Generate test data
    let timestamps: Vec<u64> = (0..entries as u64).map(|i| 1_000_000 + i * 100).collect();

    if run_encode {
        println!("Encoding Benchmark");
        println!("------------------");

        // Delta + varint encoding
        let start = Instant::now();
        let mut encoded = Vec::with_capacity(entries * 2);
        blitzlog::codecs::encode_u64_delta_varint(&timestamps, &mut encoded);
        let encode_time = start.elapsed();

        println!("Delta+varint encode: {:?}", encode_time);
        println!(
            "  Throughput: {:.2} M entries/sec",
            entries as f64 / encode_time.as_secs_f64() / 1_000_000.0
        );
        println!(
            "  Compression: {} bytes -> {} bytes ({:.1}x)",
            entries * 8,
            encoded.len(),
            (entries * 8) as f64 / encoded.len() as f64
        );

        // Decoding
        let start = Instant::now();
        let mut decoded = Vec::with_capacity(entries);
        blitzlog::codecs::decode_u64_delta_varint(&encoded, &mut decoded).unwrap();
        let decode_time = start.elapsed();

        println!("Delta+varint decode: {:?}", decode_time);
        println!(
            "  Throughput: {:.2} M entries/sec",
            entries as f64 / decode_time.as_secs_f64() / 1_000_000.0
        );
        println!();
    }

    if run_query {
        println!("Query Benchmark");
        println!("---------------");

        // Create store with data
        let store = LogStore::new();
        let now = 1_000_000_000_000u64;

        let gen_start = Instant::now();
        for batch in 0..(entries / 1000).max(1) {
            let batch_entries: Vec<LogEntry> = (0..1000.min(entries - batch * 1000))
                .map(|i| {
                    let idx = batch * 1000 + i;
                    LogEntry::new(now + idx as u64 * 1000, LogLevel::Info, idx as u32)
                })
                .collect();
            store.append(&batch_entries).unwrap();
        }
        store.flush();
        println!("Data generation: {:?}", gen_start.elapsed());

        // Full scan query
        let executor = QueryExecutor::new(&store);
        let query = Query::new();

        let start = Instant::now();
        let result = executor.execute(&query);
        let full_scan_time = start.elapsed();

        println!("Full scan query: {:?}", full_scan_time);
        println!("  Entries scanned: {}", result.total_matches);
        println!("  Chunks scanned: {}", result.chunks_scanned);

        // Range query (middle 10%)
        let range_start = now + (entries as u64 * 1000 * 45 / 100);
        let range_end = now + (entries as u64 * 1000 * 55 / 100);
        let range_query = Query::new().time_range(range_start, range_end);

        let start = Instant::now();
        let result = executor.execute(&range_query);
        let range_time = start.elapsed();

        println!("10% range query: {:?}", range_time);
        println!("  Entries matched: {}", result.total_matches);
        println!("  Chunks skipped: {}", result.chunks_skipped);
        println!();
    }
}

fn run_stats() {
    let store = create_demo_store();
    let stats = store.stats();

    println!("Log Store Statistics");
    println!("====================");
    println!("Total entries: {}", stats.total_entries);
    println!("Chunk count: {}", stats.chunk_count);
    println!("Total data bytes: {}", stats.total_data_bytes);
    println!("Avg bytes/entry: {:.2}", stats.avg_bytes_per_entry);
}

fn create_demo_store() -> LogStore {
    let store = LogStore::new();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;

    for batch in 0..10 {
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
    store
}
