/*
 * MVKCommand.h
 *
 * Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)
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

// Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
#pragma once


#include "MVKFoundation.h"
#include "MVKObjectPool.h"

class MVKCommandBuffer;
class MVKCommandEncoder;
class MVKCommandPool;
struct MVKVulkanGraphicsCommandEncoderState;
struct MVKVulkanSharedCommandEncoderState;


#pragma mark -
#pragma mark MVKCommandTypePool

/** A pool of MVKCommand instances of a particular type. */
template <class T>
class MVKCommandTypePool : public MVKObjectPool<T> {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return nullptr; }

	/**
	 * Returns the specified command to the front of this pool (LIFO) so subsequent recording
	 * reuses cache-warm command nodes without dirtying a cold _tail node.
	 * Leaves MVKObjectPool::returnObject() (FIFO) untouched for pools such as MVKMTLBufferAllocationPool.
	 */
	void returnCommandLIFO(T* obj) {
		if ( !obj ) { return; }

		if (this->_isPooling) {
			obj->_next = this->_head;
			if ( !this->_head ) { this->_tail = obj; }
			this->_head = obj;
			this->_counts.resident++;
		} else {
			this->destroyObject(obj);
		}
	}

	MVKCommandTypePool(bool isPooling = true) : MVKObjectPool<T>(isPooling) {}

protected:
	T* newObject() override { return new T(); }

};


#pragma mark -
#pragma mark MVKCommand

/**
 * Coarse command identity for encode-time LOOK-AHEAD over a recorded command chain (the
 * indirect-count draw prep hoist, MVKCmdDraw.mm mvkPlanIndirectCountPrep). Only the commands
 * that scan needs to recognise carry a kind: the state a count draw's ICB build depends on
 * (graphics pipeline, index buffer, dynamic topology / polygon / provoking-vertex), the count
 * draws themselves, and every command that ends the scannable region of a render pass. Every
 * other command reports Other and is skipped by the scan. Add a kind ONLY when a scan needs it —
 * this is not a general RTTI substitute.
 */
enum MVKCommandKind : uint8_t {
	kMVKCommandKindOther = 0,
	kMVKCommandKindBindGraphicsPipeline,
	kMVKCommandKindBindIndexBuffer,
	kMVKCommandKindSetPrimitiveTopology,
	kMVKCommandKindSetPolygonMode,
	kMVKCommandKindSetProvokingVertexMode,
	kMVKCommandKindDrawIndirectCount,
	kMVKCommandKindDrawIndexedIndirectCount,
	kMVKCommandKindBeginRendering,
	kMVKCommandKindBeginRenderPass,
	kMVKCommandKindNextSubpass,
	kMVKCommandKindEndRendering,
	kMVKCommandKindEndRenderPass,
	kMVKCommandKindExecuteCommands,
	kMVKCommandKindWriteTimestamp,
	kMVKCommandKindComputeWork,
	kMVKCommandKindBlitWork,
	kMVKCommandKindASWork,
	kMVKCommandKindDrawIndirect,
	kMVKCommandKindDrawIndexedIndirect,
	kMVKCommandKindDrawMeshTasksIndirectCount,
	kMVKCommandKindClearAttachments,
	kMVKCommandKindTransformFeedbackRestart,
	kMVKCommandKindRenderingAttachmentMap,
	/**
	 * vkCmdPipelineBarrier / vkCmdSetEvent / vkCmdResetEvent / vkCmdWaitEvents — the four commands
	 * MVKCmdDraw.mm's hoist look-ahead stops at.
	 *
	 * ⚠ THE NAME OVERSTATES IT, and this list is NOT a claim about where these are legal.
	 * `vk.xml`'s renderpass= attribute: vkCmdPipelineBarrier "both", vkCmdWaitEvents "both",
	 * but vkCmdSetEvent "outside" and vkCmdResetEvent "outside"
	 * (External/Vulkan-Headers/registry/vk.xml:15316 for vkCmdSetEvent). Two of the four can never
	 * occur inside a render pass at all; naming them here is deliberately conservative — a stop set
	 * that is too wide costs a hoist, one that is too narrow is a correctness bug.
	 */
	kMVKCommandKindSyncInsidePass,
	kMVKCommandKindRenderPassDisqualifying,
};

/**
 * Single-virtual-call classifier used by sequential dynamic rendering pass coalescing
 * to inspect commands in the gap between vkCmdEndRendering and the next vkCmdBeginRendering.
 * Fail-closed default is Stop.
 */
enum class MVKCoalesceGapRole : uint8_t {
	Stop = 0,
	Safe,
	CheckRestart,
	Barrier,
	BeginRendering,
};

/**
 * Coarse command role for subpass pre-raster GS compute hoisting.
 * Kept strictly separate from MVKCommandKind so non-GS recording keeps kMVKCommandKindOther's
 * predicted-false fast path in MVKCommandBuffer::addCommand() with zero per-draw overhead.
 */
enum MVKGSHoistCmdOp : uint8_t {
	kMVKGSHoistCmdOther = 0,
	kMVKGSHoistCmdDraw,
	kMVKGSHoistCmdDrawIndexed,
	kMVKGSHoistCmdStateUpdate,
	kMVKGSHoistCmdDescriptorBufferUpdate,
};

/** Dirty bits returned by MVKCommand::applyToGSHoistShadow() for fine-grained compute invalidation. */
enum MVKGSHoistDirtyBits : uint8_t {
	kMVKGSHoistDirtyNone      = 0u,
	kMVKGSHoistDirtyDescSets  = 1u << 0,
	kMVKGSHoistDirtyPushConst = 1u << 1,
	kMVKGSHoistDirtyDynOff    = 1u << 2,
	kMVKGSHoistDirtyBufSize   = 1u << 3,
	kMVKGSHoistDirtySwizzle   = 1u << 4,
	kMVKGSHoistDirtySampRec   = 1u << 5,
	kMVKGSHoistDirtyAll       = 0x3Fu,
};

/**
 * Returns whether this kind STRUCTURALLY ends a subpass or a render pass instance.
 *
 * when an encode-time temporary-buffer allocation is refused inside a render pass, the
 * encoder skips every remaining command in that pass — except these three. Skipping them would
 * leave the pass instance open, so the skip would never end and every later command in the
 * command buffer would be dropped too. MVKCmdDraw.mm's hoist look-ahead already switches on
 * exactly this triple; this names it once so the two cannot drift apart.
 */
static inline bool mvkIsSubpassStructuralKind(MVKCommandKind kind) {
	return kind == kMVKCommandKindNextSubpass ||
		   kind == kMVKCommandKindEndRendering ||
		   kind == kMVKCommandKindEndRenderPass;
}

/**
 * Abstract class that represents a Vulkan command.
 *
 * To allow command contents to be populated in a standard way, all concrete
 * subclasses must support a public member function of the following form:
 *
 *     VkResult setContent(MVKCommandBuffer* cmdBuff, ...);
 */
class MVKCommand : public MVKBaseObject, public MVKLinkableMixin<MVKCommand> {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return nullptr; }

	/** Encodes this command on the specified command encoder. */
	virtual void encode(MVKCommandEncoder* cmdEncoder) = 0;

	/** The coarse command identity used by encode-time look-ahead scans (see MVKCommandKind). */
	virtual MVKCommandKind getKind() const { return kMVKCommandKindOther; }
	virtual MVKCoalesceGapRole getRenderPassCoalesceGapRole() const { return MVKCoalesceGapRole::Stop; }
	virtual bool isPipelineBarrier() const { return false; }
	virtual bool isTimestampPassSafeState() const { return false; }
	virtual bool provablyConsolidatesIntoOpenCompute(MVKCommandEncoder* cmdEncoder) { (void)cmdEncoder; return false; }
	virtual bool allowsEndTimestampLookAhead(VkDeviceSize mtlCopyBufferAlignment) const { (void)mtlCopyBufferAlignment; return true; }
	virtual bool encodesMetalRenderDraw() const { return false; }
	virtual bool encodesMetalMeshDraw() const { return false; }
	virtual bool mayRestartMetalRenderPass() const { return false; }
	virtual MVKArrayRef<const MVKCommandBuffer*const> getSecondaryCommandBuffers() const { return {}; }
	virtual bool isHostDeferredQueryCopy() const { return false; }
	/**
	 * Recording-time hint set on subpass-starting commands when at least one indirect/count draw is
	 * recorded inside that subpass, allowing mvkPlanIndirectCountPrep to skip direct-only subpasses in O(1).
	 * Base defaults to true (conservative fail-safe for any non-overriding command class).
	 */
	virtual bool hasHoistCandidate() const { return true; }
	virtual void setHasHoistCandidate(bool has) { (void)has; }
	/**
	 * Recording-time hint set on subpass-starting commands when a geometry pipeline has been
	 * bound for or inside that subpass (0 ns fast bailout in mvkPlanSubpassGSPrep on non-GS passes).
	 */
	virtual bool hasGSHoistCandidate() const { return false; }
	virtual void setHasGSHoistCandidate(bool has) { (void)has; }
	virtual MVKGSHoistCmdOp getGSHoistCmdOp() const { return kMVKGSHoistCmdOther; }
	virtual uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
										 MVKVulkanSharedCommandEncoderState& shared,
										 bool& outIbUnknown,
										 bool& outPushDescMutated,
										 bool& outXfbActive) const {
		(void)vk; (void)shared; (void)outIbUnknown; (void)outPushDescMutated; (void)outXfbActive;
		return kMVKGSHoistDirtyNone;
	}

protected:
	friend MVKCommandBuffer;

	// Returns the command type pool used by this command, from the command pool.
	// This function is overridden in each concrete subclass declaration, but the implementation of
	// this function in each subclass is automatically generated in the MVKCommandPool implementation.
	virtual MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) = 0;
};


#pragma mark -
#pragma mark MVKSingleValueCommand

/** Abstract class of a simple Vulkan command that simply holds a single value to encode. */
template <typename Tv>
class MVKSingleValueCommand : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff, Tv value) {
		_value = value;
		return VK_SUCCESS;
	}

	/** The recorded value (read by encode-time look-ahead scans). */
	Tv getValue() const { return _value; }

protected:
	Tv _value;
};

