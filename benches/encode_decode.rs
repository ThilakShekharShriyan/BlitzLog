//! Criterion benchmarks for BlitzLog codec operations
//!
//! Run with: cargo bench --bench encode_decode

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use blitzlog::codecs::*;

/// Benchmark delta + varint encoding
fn bench_encode_delta_varint(c: &mut Criterion) {
    let mut group = c.benchmark_group("encode_delta_varint");

    for size in [1_000, 10_000, 100_000, 1_000_000].iter() {
        // Generate monotonically increasing timestamps (common case)
        let data: Vec<u64> = (0..*size).map(|i| 1_000_000_000 + i as u64 * 100).collect();

        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(BenchmarkId::new("monotonic", size), &data, |b, data| {
            let mut encoded = Vec::with_capacity(data.len() * 2);
            b.iter(|| {
                encoded.clear();
                encode_u64_delta_varint(black_box(data), &mut encoded);
                black_box(&encoded);
            });
        });
    }

    // Benchmark with random-ish data (worse case for delta encoding)
    let random_data: Vec<u64> = (0..100_000)
        .map(|i| {
            let base = i as u64 * 1000;
            let jitter = ((i * 7 + 13) % 500) as u64;
            base + jitter
        })
        .collect();

    group.throughput(Throughput::Elements(100_000));
    group.bench_with_input(
        BenchmarkId::new("with_jitter", 100_000),
        &random_data,
        |b, data| {
            let mut encoded = Vec::with_capacity(data.len() * 2);
            b.iter(|| {
                encoded.clear();
                encode_u64_delta_varint(black_box(data), &mut encoded);
                black_box(&encoded);
            });
        },
    );

    group.finish();
}

/// Benchmark delta + varint decoding
fn bench_decode_delta_varint(c: &mut Criterion) {
    let mut group = c.benchmark_group("decode_delta_varint");

    for size in [1_000, 10_000, 100_000, 1_000_000].iter() {
        let data: Vec<u64> = (0..*size).map(|i| 1_000_000_000 + i as u64 * 100).collect();
        let mut encoded = Vec::with_capacity(data.len() * 2);
        encode_u64_delta_varint(&data, &mut encoded);

        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &encoded, |b, encoded| {
            let mut decoded = Vec::with_capacity(*size as usize);
            b.iter(|| {
                decoded.clear();
                decode_u64_delta_varint(black_box(encoded), &mut decoded).unwrap();
                black_box(&decoded);
            });
        });
    }

    group.finish();
}

/// Benchmark raw varint encoding (without delta)
fn bench_varint_encode(c: &mut Criterion) {
    let mut group = c.benchmark_group("varint_encode");

    // Small values (1-2 bytes each)
    let small_values: Vec<u64> = (0..100_000).map(|i| i as u64 % 16384).collect();
    group.throughput(Throughput::Elements(100_000));
    group.bench_with_input(
        BenchmarkId::new("small", 100_000),
        &small_values,
        |b, data| {
            let mut encoded = Vec::with_capacity(data.len() * 3);
            b.iter(|| {
                encoded.clear();
                for &x in data {
                    encode_varint_u64(black_box(x), &mut encoded);
                }
                black_box(&encoded);
            });
        },
    );

    // Large values (8-10 bytes each)
    let large_values: Vec<u64> = (0..100_000)
        .map(|i| u64::MAX - i as u64 * 1000)
        .collect();
    group.throughput(Throughput::Elements(100_000));
    group.bench_with_input(
        BenchmarkId::new("large", 100_000),
        &large_values,
        |b, data| {
            let mut encoded = Vec::with_capacity(data.len() * 10);
            b.iter(|| {
                encoded.clear();
                for &x in data {
                    encode_varint_u64(black_box(x), &mut encoded);
                }
                black_box(&encoded);
            });
        },
    );

    group.finish();
}

/// Benchmark log level bit-packing
fn bench_log_level_packing(c: &mut Criterion) {
    let mut group = c.benchmark_group("log_level_packing");

    let levels: Vec<LogLevel> = (0..100_000)
        .map(|i| match i % 6 {
            0 => LogLevel::Trace,
            1 => LogLevel::Debug,
            2 => LogLevel::Info,
            3 => LogLevel::Warn,
            4 => LogLevel::Error,
            _ => LogLevel::Fatal,
        })
        .collect();

    group.throughput(Throughput::Elements(100_000));

    group.bench_function("pack", |b| {
        let mut packed = Vec::with_capacity(50_000);
        b.iter(|| {
            packed.clear();
            pack_log_levels(black_box(&levels), &mut packed);
            black_box(&packed);
        });
    });

    // Prepare packed data for unpack benchmark
    let mut packed = Vec::new();
    pack_log_levels(&levels, &mut packed);

    group.bench_function("unpack", |b| {
        let mut unpacked = Vec::with_capacity(100_000);
        b.iter(|| {
            unpacked.clear();
            unpack_log_levels(black_box(&packed), 100_000, &mut unpacked);
            black_box(&unpacked);
        });
    });

    group.finish();
}

/// Benchmark fixed-width bit-packing
fn bench_fixed_width_packing(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixed_width_packing");

    // 4-bit values (like log levels, small enums)
    let values_4bit: Vec<u32> = (0..100_000).map(|i| (i % 16) as u32).collect();

    group.throughput(Throughput::Elements(100_000));

    group.bench_function("pack_4bit", |b| {
        let mut packed = Vec::with_capacity(50_000);
        b.iter(|| {
            packed.clear();
            pack_fixed_width(black_box(&values_4bit), 4, &mut packed);
            black_box(&packed);
        });
    });

    let mut packed_4bit = Vec::new();
    pack_fixed_width(&values_4bit, 4, &mut packed_4bit);

    group.bench_function("unpack_4bit", |b| {
        let mut unpacked = Vec::with_capacity(100_000);
        b.iter(|| {
            unpacked.clear();
            unpack_fixed_width(black_box(&packed_4bit), 4, 100_000, &mut unpacked);
            black_box(&unpacked);
        });
    });

    // 12-bit values (like message IDs with limited range)
    let values_12bit: Vec<u32> = (0..100_000).map(|i| (i % 4096) as u32).collect();

    group.bench_function("pack_12bit", |b| {
        let mut packed = Vec::with_capacity(150_000);
        b.iter(|| {
            packed.clear();
            pack_fixed_width(black_box(&values_12bit), 12, &mut packed);
            black_box(&packed);
        });
    });

    let mut packed_12bit = Vec::new();
    pack_fixed_width(&values_12bit, 12, &mut packed_12bit);

    group.bench_function("unpack_12bit", |b| {
        let mut unpacked = Vec::with_capacity(100_000);
        b.iter(|| {
            unpacked.clear();
            unpack_fixed_width(black_box(&packed_12bit), 12, 100_000, &mut unpacked);
            black_box(&unpacked);
        });
    });

    group.finish();
}

/// Benchmark length-prefixed encoding
fn bench_length_prefixed(c: &mut Criterion) {
    let mut group = c.benchmark_group("length_prefixed");

    // Various message sizes
    for size in [32, 256, 1024, 4096].iter() {
        let data: Vec<u8> = (0..*size).map(|i| (i % 256) as u8).collect();

        group.throughput(Throughput::Bytes(*size as u64));
        group.bench_with_input(BenchmarkId::new("encode", size), &data, |b, data| {
            let mut encoded = Vec::with_capacity(data.len() + 10);
            b.iter(|| {
                encoded.clear();
                encode_length_prefixed(black_box(data), &mut encoded);
                black_box(&encoded);
            });
        });

        let mut encoded = Vec::new();
        encode_length_prefixed(&data, &mut encoded);

        group.bench_with_input(BenchmarkId::new("decode", size), &encoded, |b, encoded| {
            b.iter(|| {
                let (decoded, _) = decode_length_prefixed(black_box(encoded)).unwrap();
                black_box(decoded);
            });
        });
    }

    group.finish();
}

/// Benchmark compression ratio for different data patterns
fn bench_compression_ratio(c: &mut Criterion) {
    let mut group = c.benchmark_group("compression_ratio");

    // Monotonic timestamps (best case)
    let monotonic: Vec<u64> = (0..100_000).map(|i| i as u64 * 1000).collect();
    let mut encoded_monotonic = Vec::new();
    encode_u64_delta_varint(&monotonic, &mut encoded_monotonic);
    
    // Report compression ratio in benchmark name
    let ratio_monotonic = (monotonic.len() * 8) as f64 / encoded_monotonic.len() as f64;
    
    group.bench_function(
        format!("monotonic_ratio_{:.1}x", ratio_monotonic),
        |b| {
            let mut buf = Vec::with_capacity(100_000);
            b.iter(|| {
                buf.clear();
                encode_u64_delta_varint(black_box(&monotonic), &mut buf);
            });
        },
    );

    // Constant delta (timestamps at regular intervals)
    let constant_delta: Vec<u64> = (0..100_000).map(|i| 1_000_000 + i as u64 * 50).collect();
    let mut encoded_constant = Vec::new();
    encode_u64_delta_varint(&constant_delta, &mut encoded_constant);
    let ratio_constant = (constant_delta.len() * 8) as f64 / encoded_constant.len() as f64;
    
    group.bench_function(
        format!("constant_delta_ratio_{:.1}x", ratio_constant),
        |b| {
            let mut buf = Vec::with_capacity(100_000);
            b.iter(|| {
                buf.clear();
                encode_u64_delta_varint(black_box(&constant_delta), &mut buf);
            });
        },
    );

    // Variable delta (more realistic)
    let variable_delta: Vec<u64> = (0..100_000)
        .map(|i| {
            let base = i as u64 * 1000;
            let jitter = ((i * 17 + 31) % 500) as u64;
            1_000_000_000 + base + jitter
        })
        .collect();
    let mut encoded_variable = Vec::new();
    encode_u64_delta_varint(&variable_delta, &mut encoded_variable);
    let ratio_variable = (variable_delta.len() * 8) as f64 / encoded_variable.len() as f64;
    
    group.bench_function(
        format!("variable_delta_ratio_{:.1}x", ratio_variable),
        |b| {
            let mut buf = Vec::with_capacity(100_000);
            b.iter(|| {
                buf.clear();
                encode_u64_delta_varint(black_box(&variable_delta), &mut buf);
            });
        },
    );

    group.finish();
}

criterion_group!(
    benches,
    bench_encode_delta_varint,
    bench_decode_delta_varint,
    bench_varint_encode,
    bench_log_level_packing,
    bench_fixed_width_packing,
    bench_length_prefixed,
    bench_compression_ratio,
);

criterion_main!(benches);
