/*
 * MVKMetalFXWire.h
 *
 * Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MVK_METALFX_WIRE_H
#define MVK_METALFX_WIRE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_FEATURE_CRC32) && defined(__has_include)
#   if __has_include(<arm_acle.h>)
#       include <arm_acle.h>
#       define MVK_METALFX_HAVE_HW_CRC32 1
#   endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Standard vk.xml-marshaled command-stream & host-control wire protocol between
 * dlss/ (independent x86_64 PE NGX-Vulkan provider) and MoltenVK.
 *
 * All non-dispatchable VkImageView handles cross winevulkan's PE <-> Unix thunk
 * boundary inside standard VkDescriptorImageInfo entries written to a 33-set
 * interop descriptor pool (32 eval bank sets + 1 control set, bindings
 * 0x4D564B00..0x4D564B02).
 *
 * 24 KiB persistently mapped sentinel UBO layout:
 *   Region A [0 .. 8192):      32 CPU-written eval staging banks (bank * 256, 256 B each)
 *   Region B [8192 .. 16384):  Dedicated host-only control mailbox (64 B MVKMetalFXControlPacket)
 *   Region C [16384 .. 24576): 32 vkCmdUpdateBuffer sink slots (16384 + bank * 256, 192 B each)
 */

#define MVK_METALFX_MAGIC_LO              0x58464C544D4B564DULL /* "MVKMTLFX" */
#define MVK_METALFX_EVAL_MAGIC_HI         0x3156544B5053534CULL /* "LSSPKTV1" */
#define MVK_METALFX_CTRL_MAGIC_HI         0x31564C5254434C44ULL /* "DLCTRLV1" */
#define MVK_METALFX_WIRE_VERSION          1u

#define MVK_METALFX_BINDING_UNIFORM       0x4D564B00u
#define MVK_METALFX_BINDING_SAMPLED       0x4D564B01u
#define MVK_METALFX_BINDING_STORAGE       0x4D564B02u

#define MVK_METALFX_BANK_COUNT            32u
#define MVK_METALFX_BANK_STRIDE           256u
#define MVK_METALFX_EVAL_REGION_OFFSET    0u
#define MVK_METALFX_CTRL_REGION_OFFSET    8192u
#define MVK_METALFX_CMD_REGION_OFFSET     16384u
#define MVK_METALFX_SENTINEL_BYTES        24576u

#define MVK_METALFX_SLOT_COLOR            0u
#define MVK_METALFX_SLOT_OUTPUT           1u
#define MVK_METALFX_SLOT_DEPTH            2u
#define MVK_METALFX_SLOT_MOTION           3u
#define MVK_METALFX_SLOT_EXPOSURE         4u
#define MVK_METALFX_SLOT_REACTIVE         5u
#define MVK_METALFX_SLOT_TRANSPARENCY     6u
#define MVK_METALFX_SLOT_RESERVED         7u
#define MVK_METALFX_SLOT_COUNT            8u

#define MVK_METALFX_INVALID_VIEW_SLOT     0xFFFFFFFFu

/* Wire opcodes */
#define MVK_METALFX_OPCODE_EVAL_TEMPORAL  1u
#define MVK_METALFX_OPCODE_RELEASE_FEAT   2u
#define MVK_METALFX_OPCODE_SHUTDOWN_DEV   3u

/* Public NGX DLSS feature creation flag bits (matching public NGX SDK) */
#define MVK_NGX_DLSS_FLAG_IS_HDR          (1u << 0)
#define MVK_NGX_DLSS_FLAG_MV_LOW_RES      (1u << 1)
#define MVK_NGX_DLSS_FLAG_MV_JITTERED     (1u << 2)
#define MVK_NGX_DLSS_FLAG_DEPTH_INVERTED  (1u << 3)
#define MVK_NGX_DLSS_FLAG_DO_SHARPENING   (1u << 5)
#define MVK_NGX_DLSS_FLAG_AUTO_EXPOSURE   (1u << 6)

/* Per-evaluation packetFlags bits */
#define MVK_METALFX_PKT_FLAG_RESET              (1u << 0)
#define MVK_METALFX_PKT_FLAG_OUTPUT_SUBRECTS    (1u << 1)
#define MVK_METALFX_PKT_FLAG_EXPOSURE_BUFFER    (1u << 2)
#define MVK_METALFX_PKT_FLAG_DYNAMIC_RESOLUTION (1u << 3)
#define MVK_METALFX_PKT_FLAG_INVERT_X_AXIS      (1u << 4) /* Reserved: NGX debug indicator overlay only (unwired) */
#define MVK_METALFX_PKT_FLAG_INVERT_Y_AXIS      (1u << 5) /* Reserved: NGX debug indicator overlay only (unwired) */

/* Slot presence flags */
#define MVK_METALFX_SLOT_PRESENT_IMAGE    (1u << 0)
#define MVK_METALFX_SLOT_PRESENT_RW       (1u << 1)
#define MVK_METALFX_SLOT_PRESENT_BUFFER   (1u << 2)

/*
 * Generational view registry token (POD; decouples MVKCmdMetalFX.h from MVKMetalFXManager.h).
 * Monotonic 64-bit generation prevents ABA wraparound across recycled registry slots.
 */
typedef struct MVKMetalFXViewToken {
	uint64_t gen;
	uint32_t slotIndex;
	uint32_t pad;
} MVKMetalFXViewToken;

typedef struct MVKMetalFXSubresourceInfo {
	uint16_t baseLayer;
	uint8_t  baseMip;
	uint8_t  present;
} MVKMetalFXSubresourceInfo;

typedef struct MVKMetalFXPacket {
	uint64_t magicLo;
	uint64_t magicHi;
	uint32_t version;
	uint32_t opcode;
	uint32_t featureID;
	uint32_t bankIndex;
	uint64_t seq;
	uint32_t featureCreateFlags;
	uint32_t packetFlags;
	uint32_t renderWidth;
	uint32_t renderHeight;
	uint32_t outputWidth;
	uint32_t outputHeight;
	float    jitterOffsetX;
	float    jitterOffsetY;
	float    mvScaleX;
	float    mvScaleY;
	float    preExposure;
	float    exposureScale;
	float    sharpness;
	uint32_t perfQualityValue;
	uint32_t colorOffsetX;
	uint32_t colorOffsetY;
	uint32_t depthOffsetX;
	uint32_t depthOffsetY;
	uint32_t mvOffsetX;
	uint32_t mvOffsetY;
	uint32_t reactiveOffsetX;
	uint32_t reactiveOffsetY;
	uint32_t outputOffsetX;
	uint32_t outputOffsetY;
	MVKMetalFXSubresourceInfo slots[MVK_METALFX_SLOT_COUNT];
	uint32_t crc32c;
	uint32_t reserved[5];
} MVKMetalFXPacket;

typedef struct MVKMetalFXControlPacket {
	uint64_t magicLo;
	uint64_t magicHi;
	uint32_t version;
	uint32_t opcode;
	uint32_t featureID;
	uint32_t flags;
	uint64_t seq;
	uint32_t crc32c;
	uint32_t pad[5];
} MVKMetalFXControlPacket;

#if defined(__cplusplus)
static_assert(sizeof(MVKMetalFXViewToken) == 16, "MVKMetalFXViewToken must be 16 bytes");
static_assert(offsetof(MVKMetalFXViewToken, gen) == 0, "MVKMetalFXViewToken::gen offset must be 0");
static_assert(offsetof(MVKMetalFXViewToken, slotIndex) == 8, "MVKMetalFXViewToken::slotIndex offset must be 8");
static_assert(sizeof(MVKMetalFXSubresourceInfo) == 4, "MVKMetalFXSubresourceInfo must be 4 bytes");
static_assert(sizeof(MVKMetalFXPacket) == 192, "MVKMetalFXPacket must be 192 bytes");
static_assert(offsetof(MVKMetalFXPacket, crc32c) == 168, "MVKMetalFXPacket::crc32c offset must be 168");
static_assert(sizeof(MVKMetalFXControlPacket) == 64, "MVKMetalFXControlPacket must be 64 bytes");
static_assert(offsetof(MVKMetalFXControlPacket, crc32c) == 40, "MVKMetalFXControlPacket::crc32c offset must be 40");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(MVKMetalFXViewToken) == 16, "MVKMetalFXViewToken must be 16 bytes");
_Static_assert(offsetof(MVKMetalFXViewToken, gen) == 0, "MVKMetalFXViewToken::gen offset must be 0");
_Static_assert(offsetof(MVKMetalFXViewToken, slotIndex) == 8, "MVKMetalFXViewToken::slotIndex offset must be 8");
_Static_assert(sizeof(MVKMetalFXSubresourceInfo) == 4, "MVKMetalFXSubresourceInfo must be 4 bytes");
_Static_assert(sizeof(MVKMetalFXPacket) == 192, "MVKMetalFXPacket must be 192 bytes");
_Static_assert(offsetof(MVKMetalFXPacket, crc32c) == 168, "MVKMetalFXPacket::crc32c offset must be 168");
_Static_assert(sizeof(MVKMetalFXControlPacket) == 64, "MVKMetalFXControlPacket must be 64 bytes");
_Static_assert(offsetof(MVKMetalFXControlPacket, crc32c) == 40, "MVKMetalFXControlPacket::crc32c offset must be 40");
#endif

/* Unaligned-safe check for the 16-byte MetalFX evaluation packet header magic. */
static inline int mvkMetalFXHasEvalMagic(const void* pData) {
	uint64_t magics[2];
	memcpy(magics, pData, sizeof(magics));
	return (magics[0] == MVK_METALFX_MAGIC_LO && magics[1] == MVK_METALFX_EVAL_MAGIC_HI) ? 1 : 0;
}

/* Castagnoli CRC-32C (polynomial 0x82F63B78, reflected; 0xE3069283 on "123456789"). */
static inline uint32_t mvkMetalFXCRC32C(const void* data, size_t len) {
	const uint8_t* bytes = (const uint8_t*)data;
	uint32_t crc = 0xFFFFFFFFu;
#if defined(MVK_METALFX_HAVE_HW_CRC32)
	while (len >= 8u) {
		uint64_t w;
		memcpy(&w, bytes, sizeof(w));
		crc = __crc32cd(crc, w);
		bytes += 8u;
		len -= 8u;
	}
	while (len > 0u) {
		crc = __crc32cb(crc, *bytes++);
		--len;
	}
#else
	static const uint32_t kCrc32cTable[256] = {
		0x00000000u, 0xF26B8303u, 0xE13B70F7u, 0x1350F3F4u, 0xC79A971Fu, 0x35F1141Cu, 0x26A1E7E8u, 0xD4CA64EBu,
		0x8AD958CFu, 0x78B2DBCCu, 0x6BE22838u, 0x9989AB3Bu, 0x4D43CFD0u, 0xBF284CD3u, 0xAC78BF27u, 0x5E133C24u,
		0x105EC76Fu, 0xE235446Cu, 0xF165B798u, 0x030E349Bu, 0xD7C45070u, 0x25AFD373u, 0x36FF2087u, 0xC494A384u,
		0x9A879FA0u, 0x68EC1CA3u, 0x7BBCEF57u, 0x89D76C54u, 0x5D1D08BFu, 0xAF768BBCu, 0xBC267848u, 0x4E4DFB4Bu,
		0x20BD8EDEu, 0xD2D60DDDu, 0xC186FE29u, 0x33ED7D2Au, 0xE72719C1u, 0x154C9AC2u, 0x061C6936u, 0xF477EA35u,
		0xAA64D611u, 0x580F5512u, 0x4B5FA6E6u, 0xB93425E5u, 0x6DFE410Eu, 0x9F95C20Du, 0x8CC531F9u, 0x7EAEB2FAu,
		0x30E349B1u, 0xC288CAB2u, 0xD1D83946u, 0x23B3BA45u, 0xF779DEAEu, 0x05125DADu, 0x1642AE59u, 0xE4292D5Au,
		0xBA3A117Eu, 0x4851927Du, 0x5B016189u, 0xA96AE28Au, 0x7DA08661u, 0x8FCB0562u, 0x9C9BF696u, 0x6EF07595u,
		0x417B1DBCu, 0xB3109EBFu, 0xA0406D4Bu, 0x522BEE48u, 0x86E18AA3u, 0x748A09A0u, 0x67DAFA54u, 0x95B17957u,
		0xCBA24573u, 0x39C9C670u, 0x2A993584u, 0xD8F2B687u, 0x0C38D26Cu, 0xFE53516Fu, 0xED03A29Bu, 0x1F682198u,
		0x5125DAD3u, 0xA34E59D0u, 0xB01EAA24u, 0x42752927u, 0x96BF4DCCu, 0x64D4CECFu, 0x77843D3Bu, 0x85EFBE38u,
		0xDBFC821Cu, 0x2997011Fu, 0x3AC7F2EBu, 0xC8AC71E8u, 0x1C661503u, 0xEE0D9600u, 0xFD5D65F4u, 0x0F36E6F7u,
		0x61C69362u, 0x93AD1061u, 0x80FDE395u, 0x72966096u, 0xA65C047Du, 0x5437877Eu, 0x4767748Au, 0xB50CF789u,
		0xEB1FCBADu, 0x197448AEu, 0x0A24BB5Au, 0xF84F3859u, 0x2C855CB2u, 0xDEEEDFB1u, 0xCDBE2C45u, 0x3FD5AF46u,
		0x7198540Du, 0x83F3D70Eu, 0x90A324FAu, 0x62C8A7F9u, 0xB602C312u, 0x44694011u, 0x5739B3E5u, 0xA55230E6u,
		0xFB410CC2u, 0x092A8FC1u, 0x1A7A7C35u, 0xE811FF36u, 0x3CDB9BDDu, 0xCEB018DEu, 0xDDE0EB2Au, 0x2F8B6829u,
		0x82F63B78u, 0x709DB87Bu, 0x63CD4B8Fu, 0x91A6C88Cu, 0x456CAC67u, 0xB7072F64u, 0xA457DC90u, 0x563C5F93u,
		0x082F63B7u, 0xFA44E0B4u, 0xE9141340u, 0x1B7F9043u, 0xCFB5F4A8u, 0x3DDE77ABu, 0x2E8E845Fu, 0xDCE5075Cu,
		0x92A8FC17u, 0x60C37F14u, 0x73938CE0u, 0x81F80FE3u, 0x55326B08u, 0xA759E80Bu, 0xB4091BFFu, 0x466298FCu,
		0x1871A4D8u, 0xEA1A27DBu, 0xF94AD42Fu, 0x0B21572Cu, 0xDFEB33C7u, 0x2D80B0C4u, 0x3ED04330u, 0xCCBBC033u,
		0xA24BB5A6u, 0x502036A5u, 0x4370C551u, 0xB11B4652u, 0x65D122B9u, 0x97BAA1BAu, 0x84EA524Eu, 0x7681D14Du,
		0x2892ED69u, 0xDAF96E6Au, 0xC9A99D9Eu, 0x3BC21E9Du, 0xEF087A76u, 0x1D63F975u, 0x0E330A81u, 0xFC588982u,
		0xB21572C9u, 0x407EF1CAu, 0x532E023Eu, 0xA145813Du, 0x758FE5D6u, 0x87E466D5u, 0x94B49521u, 0x66DF1622u,
		0x38CC2A06u, 0xCAA7A905u, 0xD9F75AF1u, 0x2B9CD9F2u, 0xFF56BD19u, 0x0D3D3E1Au, 0x1E6DCDEEu, 0xEC064EEDu,
		0xC38D26C4u, 0x31E6A5C7u, 0x22B65633u, 0xD0DDD530u, 0x0417B1DBu, 0xF67C32D8u, 0xE52CC12Cu, 0x1747422Fu,
		0x49547E0Bu, 0xBB3FFD08u, 0xA86F0EFCu, 0x5A048DFFu, 0x8ECEE914u, 0x7CA56A17u, 0x6FF599E3u, 0x9D9E1AE0u,
		0xD3D3E1ABu, 0x21B862A8u, 0x32E8915Cu, 0xC083125Fu, 0x144976B4u, 0xE622F5B7u, 0xF5720643u, 0x07198540u,
		0x590AB964u, 0xAB613A67u, 0xB831C993u, 0x4A5A4A90u, 0x9E902E7Bu, 0x6CFBAD78u, 0x7FAB5E8Cu, 0x8DC0DD8Fu,
		0xE330A81Au, 0x115B2B19u, 0x020BD8EDu, 0xF0605BEEu, 0x24AA3F05u, 0xD6C1BC06u, 0xC5914FF2u, 0x37FACCF1u,
		0x69E9F0D5u, 0x9B8273D6u, 0x88D28022u, 0x7AB90321u, 0xAE7367CAu, 0x5C18E4C9u, 0x4F48173Du, 0xBD23943Eu,
		0xF36E6F75u, 0x0105EC76u, 0x12551F82u, 0xE03E9C81u, 0x34F4F86Au, 0xC69F7B69u, 0xD5CF889Du, 0x27A40B9Eu,
		0x79B737BAu, 0x8BDCB4B9u, 0x988C474Du, 0x6AE7C44Eu, 0xBE2DA0A5u, 0x4C4623A6u, 0x5F16D052u, 0xAD7D5351u
	};
	for (size_t i = 0; i < len; ++i) {
		crc = (crc >> 8) ^ kCrc32cTable[(crc ^ bytes[i]) & 0xFFu];
	}
#endif
	return ~crc;
}

#ifdef __cplusplus
}
#endif

#endif /* MVK_METALFX_WIRE_H */
