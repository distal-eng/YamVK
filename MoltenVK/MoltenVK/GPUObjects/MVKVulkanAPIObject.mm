/*
 * MVKVulkanAPIObject.mm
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
#include "MVKVulkanAPIObject.h"
#include <mutex>

using namespace std;

// 64-way cache-line-striped lock protecting MVKVulkanAPIObject::_debugName without
// increasing instance size (MVKPipelineLayout is static_assert-pinned to 192 bytes).
// Callers never hold a stripe lock across [oldName release], propagateDebugName(), or
// other.copyDebugName(), so hash collisions between two objects cannot deadlock.
static mutex& getDebugNameStripeLock(const MVKVulkanAPIObject* obj) {
	static mutex sLocks[64];
	return sLocks[(reinterpret_cast<uintptr_t>(obj) >> 6) & 63];
}


#pragma mark -
#pragma mark MVKVulkanAPIObject

NSString* MVKVulkanAPIObject::getDebugName() {
	return [copyDebugName() autorelease];
}

NSString* MVKVulkanAPIObject::copyDebugName() const {
	lock_guard<mutex> lock(getDebugNameStripeLock(this));
	return [_debugName retain];
}

bool MVKVulkanAPIObject::hasDebugName() const {
	lock_guard<mutex> lock(getDebugNameStripeLock(this));
	return _debugName.length > 0;
}

VkResult MVKVulkanAPIObject::setDebugName(const char* pObjectName) {
	if (pObjectName) {
		NSString* newName = [[NSString alloc] initWithUTF8String: pObjectName];	// retained
		NSString* oldName = nil;
		{
			lock_guard<mutex> lock(getDebugNameStripeLock(this));
			oldName = _debugName;
			_debugName = newName;
		}
		[oldName release];
		propagateDebugName();
	}
	return VK_SUCCESS;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-method-access"
void MVKVulkanAPIObject::setMetalObjectLabel(id mtlObj, NSString* label) {
	if ( !label ) { return; }

	// If debug mode is enabled, append the object address.
	if (getMVKConfig().debugMode) {
		[mtlObj setLabel: [label stringByAppendingFormat: @" (%p)", mtlObj]];
	} else {
		[mtlObj setLabel: label];
	}
}
#pragma clang diagnostic pop

void MVKVulkanAPIObject::setMetalObjectDebugLabel(id mtlObj) {
	NSString* label = copyDebugName();
	if (label) {
		setMetalObjectLabel(mtlObj, label);
		[label release];
	}
}

MVKVulkanAPIObject* MVKVulkanAPIObject::getMVKVulkanAPIObject(VkDebugReportObjectTypeEXT objType, uint64_t object) {
	void* pVkObj = (void*)object;
	switch (objType) {
		case VK_DEBUG_REPORT_OBJECT_TYPE_INSTANCE_EXT:
		case VK_DEBUG_REPORT_OBJECT_TYPE_PHYSICAL_DEVICE_EXT:
		case VK_DEBUG_REPORT_OBJECT_TYPE_DEVICE_EXT:
		case VK_DEBUG_REPORT_OBJECT_TYPE_QUEUE_EXT:
		case VK_DEBUG_REPORT_OBJECT_TYPE_COMMAND_BUFFER_EXT:
			return MVKDispatchableVulkanAPIObject::getDispatchableObject(pVkObj);
		// Pool subobjects need to have no-op destructors so they don't get to have fancy things like name storage
		case VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_SET_EXT:
			return nullptr;
		default:
			return (MVKVulkanAPIObject*)pVkObj;
	}
}

MVKVulkanAPIObject* MVKVulkanAPIObject::getMVKVulkanAPIObject(VkObjectType objType, uint64_t objectHandle) {
	void* pVkObj = (void*)objectHandle;
	switch (objType) {
		case VK_OBJECT_TYPE_INSTANCE:
		case VK_OBJECT_TYPE_PHYSICAL_DEVICE:
		case VK_OBJECT_TYPE_DEVICE:
		case VK_OBJECT_TYPE_QUEUE:
		case VK_OBJECT_TYPE_COMMAND_BUFFER:
			return MVKDispatchableVulkanAPIObject::getDispatchableObject(pVkObj);
		// Pool subobjects need to have no-op destructors so they don't get to have fancy things like name storage
		case VK_OBJECT_TYPE_DESCRIPTOR_SET:
			return nullptr;
		default:
			return (MVKVulkanAPIObject*)pVkObj;
	}
}

MVKVulkanAPIObject::MVKVulkanAPIObject(const MVKVulkanAPIObject& other) {
	_debugName = other.copyDebugName();
}

MVKVulkanAPIObject& MVKVulkanAPIObject::operator=(const MVKVulkanAPIObject& other) {
	if (this == &other) { return *this; }
	NSString* newName = other.copyDebugName();
	NSString* oldName = nil;
	{
		lock_guard<mutex> lock(getDebugNameStripeLock(this));
		oldName = _debugName;
		_debugName = newName;
	}
	[oldName release];
	return *this;
}

MVKVulkanAPIObject::~MVKVulkanAPIObject() {
	[_debugName release];
}
