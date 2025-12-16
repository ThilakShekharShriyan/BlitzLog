//! Delta + Varint + Bit-packing codecs for BlitzLog
//!
//! This module provides high-performance encoding and decoding functions
//! for log data. It uses delta encoding combined with variable-length integers
//! (varint) to achieve excellent compression ratios for monotonic sequences
//! like timestamps.
//!
//! # Design Principles
//!
//! - **no_std compatible**: Core functions work without heap allocation
//! - **Zero-copy where possible**: Uses borrowed slices to avoid allocations
//! - **Cache-friendly**: Sequential memory access patterns
//!
//! # Encoding Scheme
//!
//! ## Varint Encoding
//! Uses 7 bits per byte with MSB as continuation flag:
//! - If MSB = 1: more bytes follow
//! - If MSB = 0: this is the last byte
//!
//! ## Delta Encoding
//! Instead of storing absolute values, stores differences from previous value:
//! - Original: [100, 110, 115, 130]
//! - Deltas:   [100,  10,   5,  15]
//!
//! This dramatically reduces the size of monotonically increasing sequences.

#![cfg_attr(feature = "no_std", no_std)]

#[cfg(feature = "no_std")]
extern crate alloc;

#[cfg(feature = "no_std")]
use alloc::vec::Vec;

/// Maximum bytes needed to encode a u64 as varint (ceil(64/7) = 10)
pub const MAX_VARINT_LEN_U64: usize = 10;

/// Maximum bytes needed to encode a u32 as varint (ceil(32/7) = 5)
pub const MAX_VARINT_LEN_U32: usize = 5;

// ============================================================================
// Varint Encoding/Decoding
// ============================================================================

/// Encodes a u64 value as a varint, appending bytes to the output buffer.
///
/// # Arguments
/// * `value` - The value to encode
/// * `out` - The output buffer to append encoded bytes to
///
/// # Example
/// ```
/// use blitzlog::codecs::encode_varint_u64;
/// let mut buf = Vec::new();
/// encode_varint_u64(300, &mut buf);
/// assert_eq!(buf, vec![0xAC, 0x02]); // 300 = 0b100101100 -> [0xAC, 0x02]
/// ```
#[inline]
pub fn encode_varint_u64(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value as u8) & 0x7F) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Encodes a u64 value as a varint into a fixed-size buffer.
///
/// Returns the number of bytes written.
///
/// # Safety
/// The buffer must have at least `MAX_VARINT_LEN_U64` (10) bytes available.
#[inline]
pub fn encode_varint_u64_to_slice(mut value: u64, out: &mut [u8]) -> usize {
    let mut i = 0;
    while value >= 0x80 {
        out[i] = ((value as u8) & 0x7F) | 0x80;
        value >>= 7;
        i += 1;
    }
    out[i] = value as u8;
    i + 1
}

/// Decodes a varint-encoded u64 from the input slice.
///
/// # Returns
/// * `Ok((value, bytes_consumed))` - Successfully decoded value and byte count
/// * `Err(message)` - Decoding error (incomplete or too long)
///
/// # Example
/// ```
/// use blitzlog::codecs::decode_varint_u64;
/// let buf = [0xAC, 0x02];
/// let (value, consumed) = decode_varint_u64(&buf).unwrap();
/// assert_eq!(value, 300);
/// assert_eq!(consumed, 2);
/// ```
#[inline]
pub fn decode_varint_u64(input: &[u8]) -> Result<(u64, usize), &'static str> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    
    for (i, &byte) in input.iter().enumerate() {
        if shift >= 64 {
            return Err("varint too long: exceeds 64 bits");
        }
        
        let bits = (byte & 0x7F) as u64;
        result |= bits << shift;
        
        if (byte & 0x80) == 0 {
            return Ok((result, i + 1));
        }
        
        shift += 7;
    }
    
    Err("incomplete varint: unexpected end of input")
}

/// Encodes a u32 value as a varint, appending bytes to the output buffer.
#[inline]
pub fn encode_varint_u32(mut value: u32, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value as u8) & 0x7F) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Decodes a varint-encoded u32 from the input slice.
#[inline]
pub fn decode_varint_u32(input: &[u8]) -> Result<(u32, usize), &'static str> {
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    
    for (i, &byte) in input.iter().enumerate() {
        if shift >= 35 {
            return Err("varint too long for u32");
        }
        
        let bits = (byte & 0x7F) as u32;
        result |= bits << shift;
        
        if (byte & 0x80) == 0 {
            return Ok((result, i + 1));
        }
        
        shift += 7;
    }
    
    Err("incomplete varint")
}

// ============================================================================
// Delta + Varint Encoding/Decoding
// ============================================================================

/// Encodes a slice of u64 values using delta + varint encoding.
///
/// This is optimal for monotonically increasing sequences like timestamps,
/// where deltas between consecutive values are typically small.
///
/// # Arguments
/// * `input` - The slice of u64 values to encode
/// * `output` - The output buffer to append encoded bytes to
///
/// # Example
/// ```
/// use blitzlog::codecs::{encode_u64_delta_varint, decode_u64_delta_varint};
/// let timestamps = vec![1000, 1010, 1015, 1030];
/// let mut encoded = Vec::new();
/// encode_u64_delta_varint(&timestamps, &mut encoded);
///
/// let mut decoded = Vec::new();
/// decode_u64_delta_varint(&encoded, &mut decoded).unwrap();
/// assert_eq!(timestamps, decoded);
/// ```
pub fn encode_u64_delta_varint(input: &[u64], output: &mut Vec<u8>) {
    let mut prev: u64 = 0;
    
    for &value in input {
        // Use wrapping_sub to handle potential (rare) decreasing values
        let delta = value.wrapping_sub(prev);
        encode_varint_u64(delta, output);
        prev = value;
    }
}

/// Decodes delta + varint encoded data back to u64 values.
///
/// # Arguments
/// * `input` - The encoded byte slice
/// * `output` - The output buffer to append decoded values to
///
/// # Returns
/// * `Ok(())` - Successfully decoded all values
/// * `Err(message)` - Decoding error
pub fn decode_u64_delta_varint(input: &[u8], output: &mut Vec<u64>) -> Result<(), &'static str> {
    let mut offset = 0;
    let mut prev: u64 = 0;
    
    while offset < input.len() {
        let (delta, consumed) = decode_varint_u64(&input[offset..])?;
        offset += consumed;
        
        let value = prev.wrapping_add(delta);
        output.push(value);
        prev = value;
    }
    
    Ok(())
}

/// Decodes exactly `count` values from delta + varint encoded data.
///
/// This is useful when you know the expected number of entries and want
/// to avoid reading past the intended data.
pub fn decode_u64_delta_varint_n(
    input: &[u8],
    count: usize,
    output: &mut Vec<u64>,
) -> Result<usize, &'static str> {
    let mut offset = 0;
    let mut prev: u64 = 0;
    
    for _ in 0..count {
        if offset >= input.len() {
            return Err("not enough data for expected count");
        }
        
        let (delta, consumed) = decode_varint_u64(&input[offset..])?;
        offset += consumed;
        
        let value = prev.wrapping_add(delta);
        output.push(value);
        prev = value;
    }
    
    Ok(offset)
}

// ============================================================================
// Signed Varint (ZigZag encoding)
// ============================================================================

/// Encodes a signed i64 using ZigZag encoding + varint.
///
/// ZigZag encoding maps negative numbers to positive ones so that
/// small negative numbers also produce small encoded values:
/// - 0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, 2 -> 4, ...
#[inline]
pub fn encode_varint_i64(value: i64, out: &mut Vec<u8>) {
    let encoded = ((value << 1) ^ (value >> 63)) as u64;
    encode_varint_u64(encoded, out);
}

/// Decodes a ZigZag + varint encoded i64.
#[inline]
pub fn decode_varint_i64(input: &[u8]) -> Result<(i64, usize), &'static str> {
    let (encoded, consumed) = decode_varint_u64(input)?;
    let decoded = ((encoded >> 1) as i64) ^ -((encoded & 1) as i64);
    Ok((decoded, consumed))
}

// ============================================================================
// Bit-Packing for Small Values
// ============================================================================

/// Log levels that can be efficiently bit-packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum LogLevel {
    Trace = 0,
    Debug = 1,
    Info = 2,
    Warn = 3,
    Error = 4,
    Fatal = 5,
}

impl LogLevel {
    /// Converts a u8 to LogLevel, returning None for invalid values.
    #[inline]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(LogLevel::Trace),
            1 => Some(LogLevel::Debug),
            2 => Some(LogLevel::Info),
            3 => Some(LogLevel::Warn),
            4 => Some(LogLevel::Error),
            5 => Some(LogLevel::Fatal),
            _ => None,
        }
    }
    
    /// Returns the bit width needed to represent all log levels (3 bits).
    #[inline]
    pub const fn bit_width() -> u32 {
        3 // Can represent 0-7, we only need 0-5
    }
}

/// Packs log levels (3 bits each) into a byte buffer.
///
/// Each byte holds 2 log levels (2 * 3 = 6 bits used, 2 bits wasted).
/// For better packing, we could use 8 levels per 3 bytes, but this
/// is simpler and still very efficient.
pub fn pack_log_levels(levels: &[LogLevel], output: &mut Vec<u8>) {
    let mut i = 0;
    
    while i + 1 < levels.len() {
        let packed = (levels[i] as u8) | ((levels[i + 1] as u8) << 3);
        output.push(packed);
        i += 2;
    }
    
    // Handle odd-length input
    if i < levels.len() {
        output.push(levels[i] as u8);
    }
}

/// Unpacks log levels from a byte buffer.
pub fn unpack_log_levels(input: &[u8], count: usize, output: &mut Vec<LogLevel>) {
    let mut remaining = count;
    
    for &byte in input {
        if remaining == 0 {
            break;
        }
        
        // First level (bits 0-2)
        if let Some(level) = LogLevel::from_u8(byte & 0x07) {
            output.push(level);
            remaining -= 1;
        }
        
        if remaining == 0 {
            break;
        }
        
        // Second level (bits 3-5)
        if let Some(level) = LogLevel::from_u8((byte >> 3) & 0x07) {
            output.push(level);
            remaining -= 1;
        }
    }
}

// ============================================================================
// Generic Bit-Packing for Fixed-Width Integers
// ============================================================================

/// Packs values with a fixed bit width into a byte buffer.
///
/// # Arguments
/// * `values` - Values to pack (must all fit in `bit_width` bits)
/// * `bit_width` - Number of bits per value (1-32)
/// * `output` - Output buffer
///
/// # Panics
/// Panics if `bit_width` is 0 or > 32.
pub fn pack_fixed_width(values: &[u32], bit_width: u32, output: &mut Vec<u8>) {
    assert!(bit_width > 0 && bit_width <= 32, "bit_width must be 1-32");
    
    let mut bit_buffer: u64 = 0;
    let mut bits_in_buffer: u32 = 0;
    
    for &value in values {
        debug_assert!(value < (1u32 << bit_width), "value exceeds bit_width");
        
        bit_buffer |= (value as u64) << bits_in_buffer;
        bits_in_buffer += bit_width;
        
        while bits_in_buffer >= 8 {
            output.push(bit_buffer as u8);
            bit_buffer >>= 8;
            bits_in_buffer -= 8;
        }
    }
    
    // Flush remaining bits
    if bits_in_buffer > 0 {
        output.push(bit_buffer as u8);
    }
}

/// Unpacks values with a fixed bit width from a byte buffer.
pub fn unpack_fixed_width(
    input: &[u8],
    bit_width: u32,
    count: usize,
    output: &mut Vec<u32>,
) {
    assert!(bit_width > 0 && bit_width <= 32, "bit_width must be 1-32");
    
    let mask = (1u64 << bit_width) - 1;
    let mut bit_buffer: u64 = 0;
    let mut bits_in_buffer: u32 = 0;
    let mut byte_idx = 0;
    let mut values_read = 0;
    
    while values_read < count {
        // Load more bytes into buffer
        while bits_in_buffer < bit_width && byte_idx < input.len() {
            bit_buffer |= (input[byte_idx] as u64) << bits_in_buffer;
            bits_in_buffer += 8;
            byte_idx += 1;
        }
        
        if bits_in_buffer < bit_width {
            break; // Not enough data
        }
        
        output.push((bit_buffer & mask) as u32);
        bit_buffer >>= bit_width;
        bits_in_buffer -= bit_width;
        values_read += 1;
    }
}

// ============================================================================
// Frame/Length-Prefixed Encoding
// ============================================================================

/// Encodes a byte slice with a length prefix (varint).
///
/// Format: [length as varint][data bytes]
pub fn encode_length_prefixed(data: &[u8], output: &mut Vec<u8>) {
    encode_varint_u64(data.len() as u64, output);
    output.extend_from_slice(data);
}

/// Decodes a length-prefixed byte slice.
///
/// Returns the slice and total bytes consumed.
pub fn decode_length_prefixed(input: &[u8]) -> Result<(&[u8], usize), &'static str> {
    let (len, header_size) = decode_varint_u64(input)?;
    let len = len as usize;
    
    if input.len() < header_size + len {
        return Err("not enough data for length-prefixed slice");
    }
    
    Ok((&input[header_size..header_size + len], header_size + len))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_varint_u64_basic() {
        let test_values: Vec<u64> = vec![
            0, 1, 127, 128, 255, 256, 16383, 16384,
            u32::MAX as u64, u64::MAX,
        ];
        
        for &value in &test_values {
            let mut encoded = Vec::new();
            encode_varint_u64(value, &mut encoded);
            
            let (decoded, consumed) = decode_varint_u64(&encoded).unwrap();
            assert_eq!(decoded, value, "roundtrip failed for {}", value);
            assert_eq!(consumed, encoded.len());
        }
    }

    #[test]
    fn test_varint_sizes() {
        // 1-byte values (0-127)
        let mut buf = Vec::new();
        encode_varint_u64(127, &mut buf);
        assert_eq!(buf.len(), 1);
        
        // 2-byte values (128-16383)
        buf.clear();
        encode_varint_u64(128, &mut buf);
        assert_eq!(buf.len(), 2);
        
        buf.clear();
        encode_varint_u64(16383, &mut buf);
        assert_eq!(buf.len(), 2);
        
        // 3-byte values
        buf.clear();
        encode_varint_u64(16384, &mut buf);
        assert_eq!(buf.len(), 3);
    }

    #[test]
    fn test_delta_varint_monotonic() {
        // Monotonically increasing timestamps
        let timestamps: Vec<u64> = (0..1000).map(|i| 1_000_000 + i * 100).collect();
        
        let mut encoded = Vec::new();
        encode_u64_delta_varint(&timestamps, &mut encoded);
        
        // Should be much smaller than raw encoding
        assert!(encoded.len() < timestamps.len() * 8);
        
        let mut decoded = Vec::new();
        decode_u64_delta_varint(&encoded, &mut decoded).unwrap();
        assert_eq!(decoded, timestamps);
    }

    #[test]
    fn test_delta_varint_empty() {
        let input: Vec<u64> = vec![];
        let mut encoded = Vec::new();
        encode_u64_delta_varint(&input, &mut encoded);
        assert!(encoded.is_empty());
        
        let mut decoded = Vec::new();
        decode_u64_delta_varint(&encoded, &mut decoded).unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_zigzag_encoding() {
        let test_values: Vec<i64> = vec![0, -1, 1, -2, 2, -1000, 1000, i64::MIN, i64::MAX];
        
        for &value in &test_values {
            let mut encoded = Vec::new();
            encode_varint_i64(value, &mut encoded);
            
            let (decoded, _) = decode_varint_i64(&encoded).unwrap();
            assert_eq!(decoded, value, "zigzag roundtrip failed for {}", value);
        }
    }

    #[test]
    fn test_log_level_packing() {
        let levels = vec![
            LogLevel::Info,
            LogLevel::Warn,
            LogLevel::Error,
            LogLevel::Debug,
            LogLevel::Trace,
        ];
        
        let mut packed = Vec::new();
        pack_log_levels(&levels, &mut packed);
        
        let mut unpacked = Vec::new();
        unpack_log_levels(&packed, levels.len(), &mut unpacked);
        
        assert_eq!(levels, unpacked);
    }

    #[test]
    fn test_fixed_width_packing() {
        // Pack 4-bit values
        let values: Vec<u32> = vec![0, 5, 10, 15, 3, 7];
        
        let mut packed = Vec::new();
        pack_fixed_width(&values, 4, &mut packed);
        
        // 6 values * 4 bits = 24 bits = 3 bytes
        assert_eq!(packed.len(), 3);
        
        let mut unpacked = Vec::new();
        unpack_fixed_width(&packed, 4, values.len(), &mut unpacked);
        
        assert_eq!(values, unpacked);
    }

    #[test]
    fn test_length_prefixed() {
        let data = b"Hello, BlitzLog!";
        
        let mut encoded = Vec::new();
        encode_length_prefixed(data, &mut encoded);
        
        let (decoded, consumed) = decode_length_prefixed(&encoded).unwrap();
        assert_eq!(decoded, data);
        assert_eq!(consumed, encoded.len());
    }
}
