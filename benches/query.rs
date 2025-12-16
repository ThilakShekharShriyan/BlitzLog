//! Criterion benchmarks for BlitzLog query operations
//!
//! Run with: cargo bench --bench query

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::sync::Arc;

use blitzlog::codecs::LogLevel;
use blitzlog::query::*;
use blitzlog::storage::{Chunk, LogEntry, LogStore};

/// Creates a log store with the specified number of entries
fn create_store(entry_count: usize) -> LogStore {
    let store = LogStore::new();
    let base_timestamp = 1_000_000_000_000u64;

    for batch in 0..(entry_count / 1000).max(1) {
        let entries: Vec<LogEntry> = (0..1000.min(entry_count - batch * 1000))
            .map(|i| {
                let idx = batch * 1000 + i;
                let level = match idx % 20 {
                    0 => LogLevel::Error,
                    1..=3 => LogLevel::Warn,
                    4..=5 => LogLevel::Debug,
                    _ => LogLevel::Info,
                };
                LogEntry::new(
                    base_timestamp + idx as u64 * 1_000_000,
                    level,
                    idx as u32,
                )
            })
            .collect();
        store.append(&entries).unwrap();
    }
    store.flush();
    store
}

/// Benchmark SIMD timestamp filtering
fn bench_simd_timestamp_filter(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_timestamp_filter");

    for size in [1_000, 10_000, 100_000, 1_000_000].iter() {
        let timestamps: Vec<u64> = (0..*size).map(|i| i as u64 * 1000).collect();
        let start = (*size as u64 * 1000) / 4;
        let end = (*size as u64 * 1000) * 3 / 4;

        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(
            BenchmarkId::new("50%_selectivity", size),
            &timestamps,
            |b, timestamps| {
                let mut mask = FilterMask::with_capacity(timestamps.len());
                b.iter(|| {
                    simd_filter_timestamps_in_range(
                        black_box(timestamps),
                        black_box(start),
                        black_box(end),
                        &mut mask,
                    );
                    black_box(&mask);
                });
            },
        );

        // Low selectivity (10%)
        let start_low = (*size as u64 * 1000) * 45 / 100;
        let end_low = (*size as u64 * 1000) * 55 / 100;
        group.bench_with_input(
            BenchmarkId::new("10%_selectivity", size),
            &timestamps,
            |b, timestamps| {
                let mut mask = FilterMask::with_capacity(timestamps.len());
                b.iter(|| {
                    simd_filter_timestamps_in_range(
                        black_box(timestamps),
                        black_box(start_low),
                        black_box(end_low),
                        &mut mask,
                    );
                    black_box(&mask);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark scalar timestamp filtering for comparison
fn bench_scalar_timestamp_filter(c: &mut Criterion) {
    let mut group = c.benchmark_group("scalar_timestamp_filter");

    for size in [1_000, 10_000, 100_000].iter() {
        let timestamps: Vec<u64> = (0..*size).map(|i| i as u64 * 1000).collect();
        let start = (*size as u64 * 1000) / 4;
        let end = (*size as u64 * 1000) * 3 / 4;

        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            &timestamps,
            |b, timestamps| {
                let mut mask = FilterMask::with_capacity(timestamps.len());
                b.iter(|| {
                    scalar_filter_timestamps_in_range(
                        black_box(timestamps),
                        black_box(start),
                        black_box(end),
                        &mut mask,
                    );
                    black_box(&mask);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark log level filtering
fn bench_level_filter(c: &mut Criterion) {
    let mut group = c.benchmark_group("level_filter");

    for size in [1_000, 10_000, 100_000].iter() {
        let levels: Vec<LogLevel> = (0..*size)
            .map(|i| match i % 20 {
                0 => LogLevel::Error,
                1..=3 => LogLevel::Warn,
                4..=5 => LogLevel::Debug,
                _ => LogLevel::Info,
            })
            .collect();

        group.throughput(Throughput::Elements(*size as u64));

        // Single level filter
        group.bench_with_input(
            BenchmarkId::new("single_level", size),
            &levels,
            |b, levels| {
                let mut mask = FilterMask::with_capacity(levels.len());
                let allowed = vec![LogLevel::Error];
                b.iter(|| {
                    filter_levels(black_box(levels), black_box(&allowed), &mut mask);
                    black_box(&mask);
                });
            },
        );

        // Multiple level filter
        group.bench_with_input(
            BenchmarkId::new("multi_level", size),
            &levels,
            |b, levels| {
                let mut mask = FilterMask::with_capacity(levels.len());
                let allowed = vec![LogLevel::Warn, LogLevel::Error];
                b.iter(|| {
                    filter_levels(black_box(levels), black_box(&allowed), &mut mask);
                    black_box(&mask);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark mask combining operations
fn bench_mask_combine(c: &mut Criterion) {
    let mut group = c.benchmark_group("mask_combine");

    for size in [1_000, 10_000, 100_000, 1_000_000].iter() {
        // Create two random-ish masks
        let mask_a: FilterMask = (0..*size).map(|i| ((i * 7) % 2) as u8).collect();
        let mask_b: FilterMask = (0..*size).map(|i| ((i * 11 + 3) % 2) as u8).collect();

        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            &(&mask_a, &mask_b),
            |b, (mask_a, mask_b)| {
                let mut combined = FilterMask::with_capacity(mask_a.len());
                b.iter(|| {
                    combine_masks_and(black_box(mask_a), black_box(mask_b), &mut combined);
                    black_box(&combined);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark full query execution
fn bench_query_execution(c: &mut Criterion) {
    let mut group = c.benchmark_group("query_execution");

    for size in [10_000, 100_000, 1_000_000].iter() {
        let store = create_store(*size);
        let executor = QueryExecutor::new(&store);

        // Full scan query
        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(
            BenchmarkId::new("full_scan", size),
            &executor,
            |b, executor| {
                let query = Query::new();
                b.iter(|| {
                    let result = executor.execute(black_box(&query));
                    black_box(result);
                });
            },
        );

        // Time range query (50% selectivity)
        let base = 1_000_000_000_000u64;
        let mid = base + (*size as u64 * 1_000_000) / 2;
        group.bench_with_input(
            BenchmarkId::new("time_range_50%", size),
            &executor,
            |b, executor| {
                let query = Query::new().time_range(base, mid);
                b.iter(|| {
                    let result = executor.execute(black_box(&query));
                    black_box(result);
                });
            },
        );

        // Time range query (10% selectivity)
        let start_10 = base + (*size as u64 * 1_000_000) * 45 / 100;
        let end_10 = base + (*size as u64 * 1_000_000) * 55 / 100;
        group.bench_with_input(
            BenchmarkId::new("time_range_10%", size),
            &executor,
            |b, executor| {
                let query = Query::new().time_range(start_10, end_10);
                b.iter(|| {
                    let result = executor.execute(black_box(&query));
                    black_box(result);
                });
            },
        );

        // Level filter (ERROR only, ~5% selectivity)
        group.bench_with_input(
            BenchmarkId::new("level_error", size),
            &executor,
            |b, executor| {
                let query = Query::new().level(LogLevel::Error);
                b.iter(|| {
                    let result = executor.execute(black_box(&query));
                    black_box(result);
                });
            },
        );

        // Combined filter (time range + level)
        group.bench_with_input(
            BenchmarkId::new("combined_filter", size),
            &executor,
            |b, executor| {
                let query = Query::new()
                    .time_range(start_10, end_10)
                    .level(LogLevel::Error);
                b.iter(|| {
                    let result = executor.execute(black_box(&query));
                    black_box(result);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark chunk-level operations
fn bench_chunk_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("chunk_operations");

    // Create a chunk with data
    let mut chunk = Chunk::with_default_capacity();
    let entries: Vec<LogEntry> = (0..5000)
        .map(|i| {
            let level = match i % 20 {
                0 => LogLevel::Error,
                1..=3 => LogLevel::Warn,
                _ => LogLevel::Info,
            };
            LogEntry::new(1_000_000 + i as u64 * 1000, level, i as u32)
        })
        .collect();
    chunk.write_entries(&entries).unwrap();

    group.throughput(Throughput::Elements(5000));

    group.bench_function("decode_timestamps", |b| {
        b.iter(|| {
            let timestamps = chunk.decode_timestamps().unwrap();
            black_box(timestamps);
        });
    });

    group.bench_function("decode_levels", |b| {
        b.iter(|| {
            let levels = chunk.decode_levels();
            black_box(levels);
        });
    });

    group.bench_function("read_entries", |b| {
        b.iter(|| {
            let entries = chunk.read_entries().unwrap();
            black_box(entries);
        });
    });

    group.finish();
}

/// Benchmark aggregation operations
fn bench_aggregation(c: &mut Criterion) {
    let mut group = c.benchmark_group("aggregation");

    for size in [1_000, 10_000, 100_000].iter() {
        let entries: Vec<QueryResultEntry> = (0..*size)
            .map(|i| QueryResultEntry {
                timestamp: 1_000_000 + i as u64 * 1000,
                level: (i % 6) as u8,
                message_id: i as u32,
            })
            .collect();

        group.throughput(Throughput::Elements(*size as u64));

        group.bench_with_input(
            BenchmarkId::new("count_by_level", size),
            &entries,
            |b, entries| {
                b.iter(|| {
                    let counts = count_by_level(black_box(entries));
                    black_box(counts);
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("histogram", size),
            &entries,
            |b, entries| {
                b.iter(|| {
                    let histogram = histogram_by_time(black_box(entries), 10_000_000);
                    black_box(histogram);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark parallel scanning
fn bench_parallel_scan(c: &mut Criterion) {
    let mut group = c.benchmark_group("parallel_scan");
    group.sample_size(20); // Fewer samples for slower benchmarks

    let store = create_store(1_000_000);
    let chunks: Vec<Arc<Chunk>> = store.get_chunks();
    let base = 1_000_000_000_000u64;

    for num_threads in [1, 2, 4, 8].iter() {
        if *num_threads > std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) {
            continue;
        }

        group.throughput(Throughput::Elements(1_000_000));
        group.bench_with_input(
            BenchmarkId::new("threads", num_threads),
            &(&chunks, *num_threads),
            |b, (chunks, threads)| {
                b.iter(|| {
                    let results = parallel_scan_chunks(
                        black_box(chunks),
                        base,
                        base + 500_000_000_000,
                        &[],
                        *threads,
                    );
                    black_box(results);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_simd_timestamp_filter,
    bench_scalar_timestamp_filter,
    bench_level_filter,
    bench_mask_combine,
    bench_query_execution,
    bench_chunk_operations,
    bench_aggregation,
    bench_parallel_scan,
);

criterion_main!(benches);
