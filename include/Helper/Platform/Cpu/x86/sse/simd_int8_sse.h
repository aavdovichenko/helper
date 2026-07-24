#pragma once

#include "simd_int_sse.h"

#define PLATFORM_CPU_FEATURE_INT8x16

namespace Platform
{

namespace Cpu
{

template<>
struct SseSimdIntType<int8_t> : public BaseSseSimdIntType<int8_t, SseSimdIntType<int8_t>>
{
  using BaseSseSimdIntType<int8_t, SseSimdIntType<int8_t>>::BaseSseSimdIntType;

  static SseSimdIntType<int8_t> populate(int8_t value);
  static inline SseSimdIntType<int8_t> create(int8_t v0, int8_t v1, int8_t v2, int8_t v3, int8_t v4, int8_t v5, int8_t v6, int8_t v7,
    int8_t v8, int8_t v9, int8_t v10, int8_t v11, int8_t v12, int8_t v13, int8_t v14, int8_t v15);

  template<uint8_t countLo, int8_t lo, int8_t hi> static SseSimdIntType<int8_t> createWith2Runs();

  SseSimdIntType<int8_t> operator+(SseSimdIntType<int8_t> other) const;
  SseSimdIntType<int8_t> operator-(SseSimdIntType<int8_t> other) const;
  SseSimdIntType<int8_t>& operator+=(SseSimdIntType<int8_t> other);
  SseSimdIntType<int8_t>& operator-=(SseSimdIntType<int8_t> other);

  SseSimdIntType<int8_t> operator<<(int count) const;

  SseSimdIntConditionType<int8_t> operator==(const SseSimdIntType<int8_t>& other) const;
  SseSimdIntConditionType<int8_t> operator<(const SseSimdIntType<int8_t>& other) const;
  SseSimdIntConditionType<int8_t> operator>(const SseSimdIntType<int8_t>& other) const;
};

template<>
struct SIMD<int8_t, 16> : public SseIntSimd<int8_t>
{
  static SseSimdIntType<int8_t> populate(int8_t value);
  template <int8_t value> static SseSimdIntType<int8_t> populate();
  static SseSimdIntType<int8_t> counter();

  static inline Type min(ParamType a, ParamType b);
  static inline Type max(ParamType a, ParamType b);

  static inline Type carryUnsafeLeftShift(ParamType value, int count);

  template<uint8_t count, int8_t padding = 0>
  static inline Type shiftItemsLeft(Type value);
  template<uint8_t count>
  static inline Type shiftItemsLeft(Type value, Type carry);

  template<bool dstAligned, bool srcAligned>
  static inline void transpose(int8_t* dst, size_t dstStride, const int8_t* src, size_t srcStride);

  template<int dstStride = 1>
  static inline void transpose2x8x8(Type* dst, Type w0, Type w1, Type w2, Type w3, Type w4, Type w5, Type w6, Type w7);

  static inline Type create4BitLookupTable(int8_t v0, int8_t v1, int8_t v2, int8_t v3, int8_t v4, int8_t v5, int8_t v6, int8_t v7,
    int8_t v8, int8_t v9, int8_t v10, int8_t v11, int8_t v12, int8_t v13, int8_t v14, int8_t v15);
#ifdef PLATFORM_CPU_FEATURE_SSSE3
  static inline Type lookup4BitKeyValues(Type keys, Type table);
#endif
};

// SseSimdIntType<int8_t>

inline SseSimdIntType<int8_t> SseSimdIntType<int8_t>::populate(int8_t value)
{
  return _mm_set1_epi8(value);
}

inline SseSimdIntType<int8_t> SseSimdIntType<int8_t>::create(int8_t v0, int8_t v1, int8_t v2, int8_t v3, int8_t v4, int8_t v5, int8_t v6, int8_t v7, int8_t v8, int8_t v9, int8_t v10, int8_t v11, int8_t v12, int8_t v13, int8_t v14, int8_t v15)
{
  return SseSimdIntType<int8_t>(_mm_setr_epi8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15));
}

template<uint8_t n, int8_t l, int8_t r>
inline SseSimdIntType<int8_t> SseSimdIntType<int8_t>::createWith2Runs()
{
  static_assert(n > 0 && n < 16, "invalid value");
  return _mm_setr_epi8(0 < n ? l : r, 1 < n ? l : r, 2 < n ? l : r, 3 < n ? l : r, 4 < n ? l : r, 5 < n ? l : r, 6 < n ? l : r, 7 < n ? l : r,
    8 < n ? l : r, 9 < n ? l : r, 10 < n ? l : r, 11 < n ? l : r, 12 < n ? l : r, 13 < n ? l : r, 14 < n ? l : r, 15 < n ? l : r);
}

inline SseSimdIntType<int8_t> SseSimdIntType<int8_t>::operator+(SseSimdIntType<int8_t> other) const
{
  return _mm_add_epi8(value, other.value);
}

inline SseSimdIntType<int8_t> SseSimdIntType<int8_t>::operator-(SseSimdIntType<int8_t> other) const
{
  return _mm_sub_epi8(value, other.value);
}

inline SseSimdIntType<int8_t>& SseSimdIntType<int8_t>::operator+=(SseSimdIntType<int8_t> other)
{
  value = _mm_add_epi8(value, other.value);
  return *this;
}

inline SseSimdIntType<int8_t>& SseSimdIntType<int8_t>::operator-=(SseSimdIntType<int8_t> other)
{
  value = _mm_sub_epi8(value, other.value);
  return *this;
}

inline SseSimdIntType<int8_t> SseSimdIntType<int8_t>::operator<<(int count) const
{
  return SseSimdIntType<int8_t>::fromNativeType(_mm_and_si128(_mm_slli_epi16(value, count), _mm_set1_epi8((uint8_t)0xff << count)));
}

inline SseSimdIntConditionType<int8_t> SseSimdIntType<int8_t>::operator==(const SseSimdIntType<int8_t>& other) const
{
  return SseSimdIntConditionType<int8_t>::fromNativeType(_mm_cmpeq_epi8(value, other.value));
}

inline SseSimdIntConditionType<int8_t> SseSimdIntType<int8_t>::operator<(const SseSimdIntType<int8_t>& other) const
{
  return SseSimdIntConditionType<int8_t>::fromNativeType(_mm_cmplt_epi8(value, other.value));
}

inline SseSimdIntConditionType<int8_t> SseSimdIntType<int8_t>::operator>(const SseSimdIntType<int8_t>& other) const
{
  return SseSimdIntConditionType<int8_t>::fromNativeType(_mm_cmpgt_epi8(value, other.value));
}

// SIMD<int8_t, 16>

inline SseSimdIntType<int8_t> SIMD<int8_t, 16>::populate(int8_t value)
{
  return _mm_set1_epi8(value);
}

template<int8_t value>
inline SseSimdIntType<int8_t> SIMD<int8_t, 16>::populate()
{
  return SseSimdIntType<int8_t>{_mm_set1_epi8(value)};
}

inline SseSimdIntType<int8_t> SIMD<int8_t, 16>::counter()
{
  return SseSimdIntType<int8_t>{_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)};
}

inline SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::min(ParamType a, ParamType b)
{
#ifdef PLATFORM_CPU_FEATURE_SSE41
  return Type{_mm_min_epi8(a, b)};
#else
  __m128i cmp = _mm_cmplt_epi8(a, b);
  return Type{_mm_add_epi8(_mm_and_si128(cmp, a), _mm_andnot_si128(cmp, b))};
#endif
}

inline SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::max(ParamType a, ParamType b)
{
#ifdef PLATFORM_CPU_FEATURE_SSE41
  return Type{_mm_max_epi8(a, b)};
#else
  __m128i cmp = _mm_cmpgt_epi8(a, b);
  return Type{_mm_add_epi8(_mm_and_si128(cmp, a), _mm_andnot_si128(cmp, b))};
#endif
}

inline SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::carryUnsafeLeftShift(ParamType value, int count)
{
  return Type{_mm_slli_epi16(value.value, count)};
}

template<uint8_t count, int8_t padding>
#ifdef PLATFORM_COMPILER_MSVC
__forceinline // workaround for msvc inlining issue for that function
#else
inline
#endif
SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::shiftItemsLeft(Type value)
{
  static_assert(count < 16, "invalid value");
  __m128i shifted = _mm_slli_si128(value.value, count);
  return padding == 0 ? shifted : _mm_or_si128(shifted, Type::createWith2Runs<count, padding, 0>().value);
}

template<uint8_t count>
#ifdef PLATFORM_COMPILER_MSVC
__forceinline // workaround for msvc inlining issue for that function
#else
inline
#endif
SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::shiftItemsLeft(Type value, Type carry)
{
  static_assert(count < 16, "invalid value");
  __m128i mask = Type::createWith2Runs<16 - count, 0, -1>().value;
  __m128i c = _mm_srli_si128(_mm_and_si128(carry.value, mask), 16 - count);
  return _mm_or_si128(shiftItemsLeft<count>(value).value, c);
}

template<bool dstAligned, bool srcAligned>
inline void SIMD<int8_t, 16>::transpose(int8_t* dst, size_t dstStride, const int8_t* src, size_t srcStride)
{
  Type w0 = load<srcAligned>(src + 0 * srcStride), w1 = load<srcAligned>(src + 1 * srcStride);
  Type w2 = load<srcAligned>(src + 2 * srcStride), w3 = load<srcAligned>(src + 3 * srcStride);
  Type w4 = load<srcAligned>(src + 4 * srcStride), w5 = load<srcAligned>(src + 5 * srcStride);
  Type w6 = load<srcAligned>(src + 6 * srcStride), w7 = load<srcAligned>(src + 7 * srcStride);
  Type w8 = load<srcAligned>(src + 8 * srcStride), w9 = load<srcAligned>(src + 9 * srcStride);
  Type wA = load<srcAligned>(src + 10 * srcStride), wB = load<srcAligned>(src + 11 * srcStride);
  Type wC = load<srcAligned>(src + 12 * srcStride), wD = load<srcAligned>(src + 13 * srcStride);
  Type wE = load<srcAligned>(src + 14 * srcStride), wF = load<srcAligned>(src + 15 * srcStride);

  transposeSseInt8(w0.value, w1.value, w2.value, w3.value, w4.value, w5.value, w6.value, w7.value, w8.value, w9.value, wA.value, wB.value, wC.value, wD.value, wE.value, wF.value);

  w0.store<dstAligned>(dst + 0 * dstStride); w1.store<dstAligned>(dst + 1 * dstStride);
  w2.store<dstAligned>(dst + 2 * dstStride); w3.store<dstAligned>(dst + 3 * dstStride);
  w4.store<dstAligned>(dst + 4 * dstStride); w5.store<dstAligned>(dst + 5 * dstStride);
  w6.store<dstAligned>(dst + 6 * dstStride); w7.store<dstAligned>(dst + 7 * dstStride);
  w8.store<dstAligned>(dst + 8 * dstStride); w9.store<dstAligned>(dst + 9 * dstStride);
  wA.store<dstAligned>(dst + 10 * dstStride); wB.store<dstAligned>(dst + 11 * dstStride);
  wC.store<dstAligned>(dst + 12 * dstStride); wD.store<dstAligned>(dst + 13 * dstStride);
  wE.store<dstAligned>(dst + 14 * dstStride); wF.store<dstAligned>(dst + 15 * dstStride);
}

template<int dstStride>
inline void SIMD<int8_t, 16>::transpose2x8x8(Type* dst, Type w0, Type w1, Type w2, Type w3, Type w4, Type w5, Type w6, Type w7)
{
  // 00 01 02 03 04 05 06 07 | 08 09 0A 0B 0C 0D 0E 0F
  // 10 11 12 13 14 15 16 17 | 18 19 1A 1B 1C 1D 1E 1F
  // 20 21 22 23 24 25 26 27 | 28 29 2A 2B 2C 2D 2E 2F
  // 30 31 32 33 34 35 36 37 | 38 39 3A 3B 3C 3D 3E 3F
  // 40 41 42 43 44 45 46 47 | 48 49 4A 4B 4C 4D 4E 4F
  // 50 51 52 53 54 55 56 57 | 58 59 5A 5B 5C 5D 5E 5F
  // 60 61 62 63 64 65 66 67 | 68 69 6A 6B 6C 6D 6E 6F
  // 70 71 72 73 74 75 76 77 | 78 79 7A 7B 7C 7D 7E 7F

  __m128i tmp0 = _mm_unpacklo_epi8(w0, w1); // 00 10 01 11 02 12 03 13 | 04 14 05 15 06 16 07 17
  __m128i tmp1 = _mm_unpackhi_epi8(w0, w1); // 08 18 09 19 0A 1A 0B 1B | 0C 1C 0D 1D 0E 1E 0F 1F
  __m128i tmp2 = _mm_unpacklo_epi8(w2, w3); // 20 30 21 31 22 32 23 33 | 24 34 25 35 26 36 27 37
  __m128i tmp3 = _mm_unpackhi_epi8(w2, w3); // 28 38 29 39 2A 3A 2B 3B | 2C 3C 2D 3D 2E 3E 2F 3F
  __m128i tmp4 = _mm_unpacklo_epi8(w4, w5); // 40 50 41 51 42 52 43 53 | 44 54 45 55 46 56 47 57
  __m128i tmp5 = _mm_unpackhi_epi8(w4, w5); // 48 58 49 59 4A 5A 4B 5B | 4C 5C 4D 5D 4E 5E 4F 5F
  __m128i tmp6 = _mm_unpacklo_epi8(w6, w7); // 60 70 61 71 62 72 63 73 | 64 74 65 75 66 76 67 77
  __m128i tmp7 = _mm_unpackhi_epi8(w6, w7); // 68 78 69 79 6A 7A 6B 7B | 6C 7C 6D 7D 6E 7E 6F 7F

  w0 = _mm_unpacklo_epi16(tmp0, tmp2); // 00 10 20 30 01 11 21 31 | 02 12 22 32 03 13 23 33
  w1 = _mm_unpackhi_epi16(tmp0, tmp2); // 04 14 24 34 05 15 25 35 | 06 16 26 36 07 17 27 37
  w2 = _mm_unpacklo_epi16(tmp1, tmp3); // 08 18 28 38 09 19 29 39 | 0A 1A 2A 3A 0B 1B 2B 3B
  w3 = _mm_unpackhi_epi16(tmp1, tmp3); // 0C 1C 2C 3C 0D 1D 2D 3D | 0E 1E 2E 3E 0F 1F 2F 3F
  w4 = _mm_unpacklo_epi16(tmp4, tmp6); // 40 50 60 70 41 51 61 71 | 42 52 62 72 43 53 63 73
  w5 = _mm_unpackhi_epi16(tmp4, tmp6); // 44 54 64 74 45 55 65 75 | 46 56 66 76 47 57 67 77
  w6 = _mm_unpacklo_epi16(tmp5, tmp7); // 48 58 68 78 49 59 69 79 | 4A 5A 6A 7A 4B 5B 6B 7B
  w7 = _mm_unpackhi_epi16(tmp5, tmp7); // 4C 5C 6C 7C 4D 5D 6D 7D | 4E 5E 6E 7E 4F 5F 6F 7F

  tmp0 = _mm_unpacklo_epi32(w0, w4); // 00 10 20 30 40 50 60 70 | 01 11 21 31 41 51 61 71
  tmp1 = _mm_unpackhi_epi32(w0, w4); // 02 12 22 32 42 52 62 72 | 03 13 23 33 43 53 63 73
  tmp2 = _mm_unpacklo_epi32(w1, w5); // 04 14 24 34 44 54 64 74 | 05 15 25 35 45 55 65 75
  tmp3 = _mm_unpackhi_epi32(w1, w5); // 06 16 26 36 46 56 66 76 | 07 17 27 37 47 57 67 77
  tmp4 = _mm_unpacklo_epi32(w2, w6); // 08 18 28 38 48 58 68 78 | 09 19 29 39 49 59 69 79
  tmp5 = _mm_unpackhi_epi32(w2, w6); // 0A 1A 2A 3A 4A 5A 6A 7A | 0B 1B 2B 3B 4B 5B 6B 7B
  tmp6 = _mm_unpacklo_epi32(w3, w7); // 0C 1C 2C 3C 4C 5C 6C 7C | 0D 1D 2D 3D 4D 5D 6D 7D
  tmp7 = _mm_unpackhi_epi32(w3, w7); // 0E 1E 2E 3E 4E 5E 6E 7E | 0F 1F 2F 3F 4F 5F 6F 7F

  dst[0 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp0), _mm_castsi128_pd(tmp4), 0x0)); // 00 10 20 30 40 50 60 70 | 08 18 28 38 48 58 68 78
  dst[1 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp0), _mm_castsi128_pd(tmp4), 0x3)); // 01 11 21 31 41 51 61 71 | 09 19 29 39 49 59 69 79
  dst[2 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp1), _mm_castsi128_pd(tmp5), 0x0)); // 02 12 22 32 42 52 62 72 | 0A 1A 2A 3A 4A 5A 6A 7A
  dst[3 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp1), _mm_castsi128_pd(tmp5), 0x3)); // 03 13 23 33 43 53 63 73 | 0B 1B 2B 3B 4B 5B 6B 7B
  dst[4 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp2), _mm_castsi128_pd(tmp6), 0x0)); // 04 14 24 34 44 54 64 74 | 0C 1C 2C 3C 4C 5C 6C 7C
  dst[5 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp2), _mm_castsi128_pd(tmp6), 0x3)); // 05 15 25 35 45 55 65 75 | 0D 1D 2D 3D 4D 5D 6D 7D
  dst[6 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp3), _mm_castsi128_pd(tmp7), 0x0)); // 06 16 26 36 46 56 66 76 | 0E 1E 2E 3E 4E 5E 6E 7E
  dst[7 * dstStride] = _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(tmp3), _mm_castsi128_pd(tmp7), 0x3)); // 07 17 27 37 47 57 67 77 | 0F 1F 2F 3F 4F 5F 6F 7F
}

#ifdef PLATFORM_COMPILER_MSVC
__forceinline // workaround for msvc inlining issue for that function
#else
inline
#endif
SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::create4BitLookupTable(int8_t v0, int8_t v1, int8_t v2, int8_t v3, int8_t v4, int8_t v5, int8_t v6, int8_t v7, int8_t v8, int8_t v9, int8_t v10, int8_t v11, int8_t v12, int8_t v13, int8_t v14, int8_t v15)
{
  return _mm_setr_epi8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
}

#ifdef PLATFORM_CPU_FEATURE_SSSE3
#ifdef PLATFORM_COMPILER_MSVC
__forceinline // workaround for msvc inlining issue for that function
#else
inline
#endif
SIMD<int8_t, 16>::Type SIMD<int8_t, 16>::lookup4BitKeyValues(Type keys, Type table)
{
  return _mm_shuffle_epi8(table.value, keys.value);
}
#endif

}

}
