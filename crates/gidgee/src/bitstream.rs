//! FNV-1a 32-bit hashing, checked byte alignment, variable bit-rate tables,
//! big-endian bitstream packing/unpacking, and quaternion drop-largest helpers.

use crate::types::{GidgeeError, DROPPED_COMPONENT_FLOAT_BIT};
use glam::Quat;
use mulga::{quat_from_positive_w, QuatExt, ScalarExt};

/// Upstream ACL v2.1+ 25-entry variable bit-rate table (`acl::k_bit_rate_num_bits`).
///
/// Index `0` is constant (`0` bits in animated stream); indices `1..=23` use `1..=23`
/// bits per component; index `24` stores raw 32-bit IEEE-754 `f32` values (`32` bits).
pub const K_BIT_RATE_NUM_BITS: [u8; 25] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32,
];

/// Highest valid bit-rate index (`24` -> raw 32-bit float).
pub const K_HIGHEST_BIT_RATE: u8 = 24;

/// 5-bit segment format value representing raw 32-bit float (`31`) in transform `format_per_track_data`.
pub const K_SEGMENT_RAW_BITS_MARKER: u8 = 31;

/// Computes ACL's 32-bit FNV-1a hash (`offset_basis = 0x811c9dc5`, `prime = 0x01000193`).
#[must_use]
#[inline]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut acc: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < bytes.len() {
        acc ^= u32::from(bytes[i]);
        acc = acc.wrapping_mul(0x0100_0193);
        i += 1;
    }
    acc
}

/// Aligns `value` upward to a power-of-two `align`, returning `None` on overflow.
#[must_use]
#[inline]
pub const fn align_to(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Returns `true` when `bit_rate == 0` (constant within segment/track).
#[must_use]
#[inline]
pub const fn is_constant_bit_rate(bit_rate: u8) -> bool {
    bit_rate == 0
}

/// Returns `true` when `bit_rate == 24` (raw 32-bit `f32`).
#[must_use]
#[inline]
pub const fn is_raw_bit_rate(bit_rate: u8) -> bool {
    bit_rate == K_HIGHEST_BIT_RATE
}

/// Maps a bit-rate index (`0..=24`) to the 5-bit value stored in transform `format_per_track_data`.
///
/// ACL v2.1+ stores `num_bits` (`0..=23`) directly and remaps raw rate `24` (`32` bits) to `31`.
#[must_use]
#[inline]
pub const fn bit_rate_to_segment_format_bits(bit_rate: u8) -> u8 {
    if bit_rate >= K_HIGHEST_BIT_RATE {
        K_SEGMENT_RAW_BITS_MARKER
    } else {
        K_BIT_RATE_NUM_BITS[bit_rate as usize]
    }
}

/// Maps a 5-bit transform segment format value (`0..=23` or `31`) to actual bit count (`0..=23` or `32`).
#[must_use]
#[inline]
pub const fn segment_format_bits_to_num_bits(format_bits: u8) -> Option<u8> {
    match format_bits {
        0..=23 => Some(format_bits),
        K_SEGMENT_RAW_BITS_MARKER => Some(32),
        _ => None,
    }
}

/// Quantizes `normalized` in `[0.0, 1.0]` into an `num_bits`-wide unsigned integer (`1..=23`)
/// using RTM symmetric rounding (`mulga::ScalarExt::round_symmetric`).
#[must_use]
#[inline]
pub fn pack_scalar_unsigned(normalized: f32, num_bits: u8) -> u32 {
    debug_assert!((1..=23).contains(&num_bits));
    let max_val = (1_u32 << u32::from(num_bits)) - 1;
    #[allow(clippy::cast_precision_loss)]
    let scaled = normalized.clamp(0.0, 1.0) * (max_val as f32);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rounded = scaled.round_symmetric() as u32;
    rounded.min(max_val)
}

/// Precomputed `1.0 / ((1 << num_bits) - 1)` reciprocals for `num_bits` in `0..=23`,
/// eliminating per-component floating-point divisions during quantized track unpacking.
#[allow(clippy::cast_precision_loss)]
const K_INV_MAX_VAL: [f32; 32] = [
    0.0,
    1.0 / ((1_u32 << 1) - 1) as f32,
    1.0 / ((1_u32 << 2) - 1) as f32,
    1.0 / ((1_u32 << 3) - 1) as f32,
    1.0 / ((1_u32 << 4) - 1) as f32,
    1.0 / ((1_u32 << 5) - 1) as f32,
    1.0 / ((1_u32 << 6) - 1) as f32,
    1.0 / ((1_u32 << 7) - 1) as f32,
    1.0 / ((1_u32 << 8) - 1) as f32,
    1.0 / ((1_u32 << 9) - 1) as f32,
    1.0 / ((1_u32 << 10) - 1) as f32,
    1.0 / ((1_u32 << 11) - 1) as f32,
    1.0 / ((1_u32 << 12) - 1) as f32,
    1.0 / ((1_u32 << 13) - 1) as f32,
    1.0 / ((1_u32 << 14) - 1) as f32,
    1.0 / ((1_u32 << 15) - 1) as f32,
    1.0 / ((1_u32 << 16) - 1) as f32,
    1.0 / ((1_u32 << 17) - 1) as f32,
    1.0 / ((1_u32 << 18) - 1) as f32,
    1.0 / ((1_u32 << 19) - 1) as f32,
    1.0 / ((1_u32 << 20) - 1) as f32,
    1.0 / ((1_u32 << 21) - 1) as f32,
    1.0 / ((1_u32 << 22) - 1) as f32,
    1.0 / ((1_u32 << 23) - 1) as f32,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];

/// Dequantizes a `num_bits`-wide unsigned integer (`1..=23`) back into `[0.0, 1.0]`.
#[must_use]
#[inline]
pub fn unpack_scalar_unsigned(quantized: u32, num_bits: u8) -> f32 {
    debug_assert!((1..=23).contains(&num_bits));
    #[allow(clippy::cast_precision_loss)]
    {
        (quantized as f32) * K_INV_MAX_VAL[(num_bits as usize) & 31]
    }
}

/// Quantizes a signed `value` in `[-1.0, 1.0]` into `num_bits` (`1..=23`).
#[must_use]
#[inline]
pub fn pack_scalar_signed(value: f32, num_bits: u8) -> u32 {
    pack_scalar_unsigned((value.clamp(-1.0, 1.0) * 0.5) + 0.5, num_bits)
}

/// Dequantizes a `num_bits` integer (`1..=23`) into `[-1.0, 1.0]`.
#[must_use]
#[inline]
pub fn unpack_scalar_signed(quantized: u32, num_bits: u8) -> f32 {
    (unpack_scalar_unsigned(quantized, num_bits) * 2.0) - 1.0
}

/// Encodes dropped quaternion lane index (`x=0, y=1, z=2, w=3`) using ACL v2.2.0's
/// `(component + 1) & 3` mapping (`w -> 0, x -> 1, y -> 2, z -> 3`).
#[must_use]
#[inline]
pub const fn encode_dropped_component(component: u8) -> u8 {
    (component.wrapping_add(1)) & 3
}

/// Decodes ACL v2.2.0's 2-bit dropped quaternion code back into lane index (`0..=3`).
#[must_use]
#[inline]
pub const fn decode_dropped_component(encoded: u8) -> u8 {
    (encoded.wrapping_add(3)) & 3
}

/// Reconstructs a unit [`Quat`] from its 3 kept components and the dropped component index (`0..=3`),
/// using `mulga::quat_from_positive_w` for NaN-free hemisphere recovery.
#[must_use]
#[inline]
pub fn quat_restore_dropped(k0: f32, k1: f32, k2: f32, component: u8) -> Quat {
    let pos_w = quat_from_positive_w(glam::Vec3::new(k0, k1, k2));
    let dropped = pos_w.w;
    match component & 3 {
        0 => Quat::from_xyzw(dropped, k0, k1, k2),
        1 => Quat::from_xyzw(k0, dropped, k1, k2),
        2 => Quat::from_xyzw(k0, k1, dropped, k2),
        _ => Quat::from_xyzw(k0, k1, k2, dropped),
    }
}

/// Normalizes `q` safely in `#![no_std]`, returning [`Quat::IDENTITY`] for zero, subnormal,
/// or non-finite (`NaN` / `Inf`) quaternions so downstream bit-packing never sees `NaN`.
#[must_use]
#[inline]
pub fn safe_unit_quat(q: Quat) -> Quat {
    if q.is_finite() {
        let l2 = q.length_squared();
        if l2.is_finite() && l2 > 1.0e-20 {
            return mulga::QuatExt::normalize_deterministic(q);
        }
    }
    Quat::IDENTITY
}

/// Decomposes a unit [`Quat`] for a known dropped component index (`0..=3`), flipping hemisphere
/// sign so the dropped lane is non-negative and returning the 3 kept lanes in ascending order.
#[must_use]
#[inline]
pub fn quat_extract_kept_lanes(q: Quat, component: u8) -> [f32; 3] {
    let qn = safe_unit_quat(q);
    let arr = qn.to_array();
    let idx = (component & 3) as usize;
    let sign = if arr[idx].is_sign_negative() {
        -1.0
    } else {
        1.0
    };
    let s = [arr[0] * sign, arr[1] * sign, arr[2] * sign, arr[3] * sign];
    match idx {
        0 => [s[1], s[2], s[3]],
        1 => [s[0], s[2], s[3]],
        2 => [s[0], s[1], s[3]],
        _ => [s[0], s[1], s[2]],
    }
}

/// Packs a constant/full drop-largest quaternion into 3 raw `u32` words with ACL's bit-30 index
/// (`x` bit 30 holds `encoded & 1`, `y` bit 30 holds `(encoded >> 1) & 1`).
#[must_use]
#[inline]
pub fn pack_quat_drop_largest_words(q: Quat) -> [u32; 3] {
    let qn = safe_unit_quat(q);
    let a = qn.to_array();
    let mut best_comp: u8 = 3;
    let mut best_abs = a[3].abs();
    for (i, &val) in a.iter().enumerate().take(3) {
        if val.abs() > best_abs {
            best_abs = val.abs();
            #[allow(clippy::cast_possible_truncation)]
            {
                best_comp = i as u8;
            }
        }
    }
    let kept = quat_extract_kept_lanes(qn, best_comp);
    let enc = encode_dropped_component(best_comp);
    // Keeping `|kept[i]| <= cos(pi/4) < 0.7072` guarantees IEEE-754 exponent < 127,
    // so bit 30 is always 0 on normalized kept lanes before ORing the dropped code.
    let mut xb = kept[0].to_bits() & !DROPPED_COMPONENT_FLOAT_BIT;
    let mut yb = kept[1].to_bits() & !DROPPED_COMPONENT_FLOAT_BIT;
    let zb = kept[2].to_bits();
    if (enc & 1) != 0 {
        xb |= DROPPED_COMPONENT_FLOAT_BIT;
    }
    if (enc & 2) != 0 {
        yb |= DROPPED_COMPONENT_FLOAT_BIT;
    }
    [xb, yb, zb]
}

/// Unpacks 3 `u32` words encoded with [`pack_quat_drop_largest_words`] (or `quatf_drop_w` when `is_drop_largest` is `false`).
#[must_use]
#[inline]
pub fn unpack_quat_constant_words(xb: u32, yb: u32, zb: u32, is_drop_largest: bool) -> Quat {
    if is_drop_largest {
        let enc_lo = u8::from((xb & DROPPED_COMPONENT_FLOAT_BIT) != 0);
        let enc_hi = u8::from((yb & DROPPED_COMPONENT_FLOAT_BIT) != 0) << 1;
        let comp = decode_dropped_component(enc_lo | enc_hi);
        let k0 = f32::from_bits(xb & !DROPPED_COMPONENT_FLOAT_BIT);
        let k1 = f32::from_bits(yb & !DROPPED_COMPONENT_FLOAT_BIT);
        let k2 = f32::from_bits(zb);
        quat_restore_dropped(k0, k1, k2, comp)
    } else {
        let k0 = f32::from_bits(xb);
        let k1 = f32::from_bits(yb);
        let k2 = f32::from_bits(zb);
        quat_from_positive_w(glam::Vec3::new(k0, k1, k2))
    }
}

/// Packs a positive-W quaternion into 3 `u32` words (`[x, y, z]`) using `mulga::QuatExt::ensure_positive_w`.
#[must_use]
#[inline]
pub fn pack_quat_drop_w_words(q: Quat) -> [u32; 3] {
    let qp = safe_unit_quat(q).ensure_positive_w();
    [qp.x.to_bits(), qp.y.to_bits(), qp.z.to_bits()]
}

/// Reads `num_bits` (`0..=23`) in big-endian bit order starting at `bit_offset` in `buf`.
///
/// Uses a single unaligned 4-byte `u32::from_be_bytes` fast path when `byte_offset + 4 <= buf.len()`
/// and a checked byte-by-byte tail path near the end of unpadded buffers.
///
/// # Errors
/// Returns [`GidgeeError::CorruptedHeader`] if `bit_offset + num_bits` exceeds `buf.len() * 8`.
#[inline]
pub fn read_bits_be_u32(buf: &[u8], bit_offset: usize, num_bits: u8) -> Result<u32, GidgeeError> {
    if num_bits == 0 {
        return Ok(0);
    }
    debug_assert!(num_bits <= 23);
    let n = usize::from(num_bits);
    let end_bit = bit_offset
        .checked_add(n)
        .ok_or(GidgeeError::CorruptedHeader("bitstream offset overflow"))?;
    let total_bits = buf
        .len()
        .checked_mul(8)
        .ok_or(GidgeeError::CorruptedHeader(
            "bitstream buffer bit length overflow",
        ))?;
    if end_bit > total_bits {
        return Err(GidgeeError::CorruptedHeader("bitstream read out of bounds"));
    }

    let byte_idx = bit_offset >> 3;
    let sub_off = bit_offset & 7;
    if let Some(chunk) = buf.get(byte_idx..byte_idx + 4) {
        let word = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let shift = 32 - n - sub_off;
        let mask = (1_u32 << n) - 1;
        Ok((word >> shift) & mask)
    } else {
        let mut val = 0_u32;
        for i in 0..n {
            let bo = bit_offset + i;
            let b = buf.get(bo >> 3).copied().unwrap_or(0);
            let bit = (b >> (7 - (bo & 7))) & 1;
            val = (val << 1) | u32::from(bit);
        }
        Ok(val)
    }
}

/// Reads a raw 32-bit big-endian IEEE-754 `f32` starting at arbitrary `bit_offset` in `buf`.
///
/// # Errors
/// Returns [`GidgeeError::CorruptedHeader`] if `bit_offset + 32` exceeds `buf.len() * 8`.
#[inline]
pub fn read_raw_f32_be(buf: &[u8], bit_offset: usize) -> Result<f32, GidgeeError> {
    let end_bit = bit_offset
        .checked_add(32)
        .ok_or(GidgeeError::CorruptedHeader("raw f32 bit offset overflow"))?;
    let total_bits = buf
        .len()
        .checked_mul(8)
        .ok_or(GidgeeError::CorruptedHeader(
            "bitstream buffer bit length overflow",
        ))?;
    if end_bit > total_bits {
        return Err(GidgeeError::CorruptedHeader(
            "raw f32 bitstream read out of bounds",
        ));
    }

    let byte_idx = bit_offset >> 3;
    let sub_off = bit_offset & 7;
    if let Some(chunk) = buf.get(byte_idx..byte_idx + 8) {
        let word = u64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let shift = 64 - 32 - sub_off;
        #[allow(clippy::cast_possible_truncation)]
        let bits = ((word >> shift) & 0xFFFF_FFFF) as u32;
        Ok(f32::from_bits(bits))
    } else if let (0, Some(chunk)) = (sub_off, buf.get(byte_idx..byte_idx + 4)) {
        Ok(f32::from_bits(u32::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
        ])))
    } else {
        let mut bits = 0_u32;
        for i in 0..32 {
            let bo = bit_offset + i;
            let b = buf.get(bo >> 3).copied().unwrap_or(0);
            let bit = (b >> (7 - (bo & 7))) & 1;
            bits = (bits << 1) | u32::from(bit);
        }
        Ok(f32::from_bits(bits))
    }
}

/// Writes `num_bits` (`0..=23`) in big-endian bit order at `bit_offset` into `buf`.
#[inline]
pub fn write_bits_be_u32(buf: &mut [u8], bit_offset: usize, value: u32, num_bits: u8) {
    if num_bits == 0 {
        return;
    }
    let n = usize::from(num_bits);
    let byte_idx = bit_offset >> 3;
    let sub_off = bit_offset & 7;
    if let Some(chunk) = buf.get_mut(byte_idx..byte_idx + 8) {
        let mask = (1_u64 << n) - 1;
        let shift = 64 - sub_off - n;
        let mut word = u64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        word = (word & !(mask << shift)) | ((u64::from(value) & mask) << shift);
        chunk.copy_from_slice(&word.to_be_bytes());
    } else {
        for i in 0..n {
            let bo = bit_offset + i;
            let b_idx = bo >> 3;
            let bit_idx = 7 - (bo & 7);
            let bit = (value >> (n - 1 - i)) & 1;
            if bit != 0 {
                buf[b_idx] |= 1_u8 << bit_idx;
            }
        }
    }
}

/// Writes a raw 32-bit IEEE-754 `f32` in big-endian bit order at `bit_offset` into `buf`.
#[inline]
pub fn write_raw_f32_be(buf: &mut [u8], bit_offset: usize, value: f32) {
    let bits = value.to_bits();
    let byte_idx = bit_offset >> 3;
    let sub_off = bit_offset & 7;
    if let Some(chunk) = buf.get_mut(byte_idx..byte_idx + 8) {
        let mask = 0xFFFF_FFFF_u64;
        let shift = 64 - sub_off - 32;
        let mut word = u64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        word = (word & !(mask << shift)) | (u64::from(bits) << shift);
        chunk.copy_from_slice(&word.to_be_bytes());
    } else if sub_off == 0 {
        if let Some(chunk) = buf.get_mut(byte_idx..byte_idx + 4) {
            chunk.copy_from_slice(&bits.to_be_bytes());
        }
    } else {
        for i in 0..32 {
            let bo = bit_offset + i;
            let b_idx = bo >> 3;
            let bit_idx = 7 - (bo & 7);
            let bit = (bits >> (31 - i)) & 1;
            if bit != 0 {
                buf[b_idx] |= 1_u8 << bit_idx;
            }
        }
    }
}

/// Reads a little-endian `u32` from `buf` at `offset`.
///
/// # Errors
/// Returns [`GidgeeError::CorruptedHeader`] if `offset` exceeds `buf`.
#[inline]
pub fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, GidgeeError> {
    let s = buf
        .get(offset..offset + 4)
        .ok_or(GidgeeError::CorruptedHeader(
            "u32 header read out of bounds",
        ))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Reads a little-endian `u16` from `buf` at `offset`.
///
/// # Errors
/// Returns [`GidgeeError::CorruptedHeader`] if `offset` exceeds `buf`.
#[inline]
pub fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, GidgeeError> {
    let s = buf
        .get(offset..offset + 2)
        .ok_or(GidgeeError::CorruptedHeader(
            "u16 header read out of bounds",
        ))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

/// Reads a little-endian `f32` from `buf` at `offset`.
///
/// # Errors
/// Returns [`GidgeeError::CorruptedHeader`] if `offset` exceeds `buf`.
#[inline]
pub fn read_f32_le(buf: &[u8], offset: usize) -> Result<f32, GidgeeError> {
    Ok(f32::from_bits(read_u32_le(buf, offset)?))
}
