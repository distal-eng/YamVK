/*
 * MVKPersistentBinaryArchiveCache.h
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

#pragma once

#include "MVKPipeline.h"
#include "MVKTestKnobs.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#import <Metal/Metal.h>

class MVKDevice;

/**
 * Refcounted owner of the per-device scratch session directory (`<cacheRoot>/tmp/s.<pid>.<rand64>/`)
 * and its exclusive `session.lock` file descriptor. Co-owned by cache State and every live
 * cloned-shard handle so backing CoW clones remain valid and cleanly unlinked even if a late
 * timed-out compilation outlives VkDevice teardown.
 */
struct MVKPersistSessionDir {
	int tmpDirFd = -1;
	int sessionDirFd = -1;
	int sessionLockFd = -1;
	std::string sessionDirName;
	std::string sessionDirPath;

	MVKPersistSessionDir() = default;
	MVKPersistSessionDir(const MVKPersistSessionDir&) = delete;
	MVKPersistSessionDir& operator=(const MVKPersistSessionDir&) = delete;
	~MVKPersistSessionDir();
};

/**
 * Refcounted owner of one verified 0400 private CoW clone (`live.<seq>.mtlarc`) opened by Metal.
 * Releases its retained MTLBinaryArchive strictly BEFORE unlinking the backing clone file while
 * keeping `sessionDir` alive until unlink finishes.
 */
struct MVKPersistShardClone {
	std::shared_ptr<MVKPersistSessionDir> sessionDir;
	std::string cloneName;
	id<MTLBinaryArchive> archive = nil;		// +1 retained
	uint8_t sha256[32] = {};
	uint64_t byteSize = 0;

	MVKPersistShardClone() = default;
	MVKPersistShardClone(const MVKPersistShardClone&) = delete;
	MVKPersistShardClone& operator=(const MVKPersistShardClone&) = delete;
	~MVKPersistShardClone();
};

/**
 * Immutable snapshot of verified on-disk shards loaded for one storage domain (`General` or `RT`).
 * Probed lock-free via `mtlArchivesArray` without acquiring any cache or device lock.
 */
struct MVKImmutableShardSnapshot {
	std::shared_ptr<MVKPersistSessionDir> sessionDir;
	std::vector<std::shared_ptr<MVKPersistShardClone>> shards;
	NSArray<id<MTLBinaryArchive>>* mtlArchivesArray = nil;		// +1 retained
	mutable std::atomic<bool> anyHit{false};
	uint64_t sealEpoch = 0;

	MVKImmutableShardSnapshot() = default;
	MVKImmutableShardSnapshot(const MVKImmutableShardSnapshot&) = delete;
	MVKImmutableShardSnapshot& operator=(const MVKImmutableShardSnapshot&) = delete;
	~MVKImmutableShardSnapshot();
};

/**
 * Auxiliary per-device persistent Metal binary archive cache.
 *
 * Strictly auxiliary to application VkPipelineCache objects:
 * - Zero disk I/O during VkDevice construction; lazily and sequentially hydrates on the Vulkan API
 *   caller thread on first non-FAIL_ON_COMPILE miss.
 * - Maintains isolated General and RT storage domains backed by content-addressed SHA-256-verified
 *   immutable shards and Seal-Once delta rotation.
 * - Leaves VkPipelineCache serialization format and schema version unchanged.
 */
class MVKPersistentBinaryArchiveCache {
public:
	struct State;

	/**
	 * Unlocked lookup snapshot for one storage domain, safe to probe from the caller thread
	 * or an asynchronous compilation worker without holding any raw MVKDevice* pointer.
	 */
	struct DomainSnapshot {
		std::shared_ptr<const MVKImmutableShardSnapshot> immutableShards;
		MVKBinaryArchiveSnapshot deltaSnap;
		std::shared_ptr<State> state;
		MVKPersistDomain domain = MVKPersistDomain::General;
		uint64_t sealEpoch = 0;

		DomainSnapshot() = default;
		DomainSnapshot(const DomainSnapshot&) = delete;
		DomainSnapshot& operator=(const DomainSnapshot&) = delete;
		DomainSnapshot(DomainSnapshot&&) noexcept = default;
		DomainSnapshot& operator=(DomainSnapshot&&) noexcept = default;
		~DomainSnapshot() { release(); }

		void release() {
			deltaSnap.release();
			immutableShards.reset();
			state.reset();
			sealEpoch = 0;
		}

		bool hasArchives() const {
			if (immutableShards && immutableShards->mtlArchivesArray &&
				immutableShards->mtlArchivesArray.count > 0) {
				return true;
			}
			return static_cast<bool>(deltaSnap);
		}
	};

	/**
	 * Creates a new auxiliary persistent archive cache if enabled by configuration, environment
	 * overrides, and platform cache-root availability; otherwise returns nullptr.
	 * Performs zero filesystem I/O.
	 */
	static MVKPersistentBinaryArchiveCache* createIfEnabled(MVKDevice* device,
															const uint8_t pipelineCacheUUID[VK_UUID_SIZE]);

	/** Returns whether single-flight lazy hydration has completed on this device. */
	bool isHydrated() const;

	/**
	 * Captures an unlocked lookup snapshot for `domain`.
	 * When `!failOnCompileRequired`, performs lazy single-flight sequential disk hydration on the
	 * calling Vulkan API thread before returning. When `failOnCompileRequired` is true, never
	 * triggers cold disk hydration and returns an empty snapshot if unhydrated or if
	 * `directMSLLibraryWithoutAppCache` is set.
	 */
	DomainSnapshot snapshotForLookup(MVKPersistDomain domain,
									 bool failOnCompileRequired,
									 bool directMSLLibraryWithoutAppCache);

	/**
	 * Lock-free / leaf-lock FailOnBinaryArchiveMiss probes against `snap` (always resets
	 * `desc.binaryArchives = nil` before returning). Safe on any thread without device locks.
	 */
	static id<MTLRenderPipelineState> probeRenderPipeline(id<MTLDevice> mtlDev,
														  MTLRenderPipelineDescriptor* desc,
														  const DomainSnapshot& snap);

	static id<MTLRenderPipelineState> probeMeshPipeline(id<MTLDevice> mtlDev,
														MTLMeshRenderPipelineDescriptor* desc,
														const DomainSnapshot& snap);

	static id<MTLComputePipelineState> probeComputePipeline(id<MTLDevice> mtlDev,
															MTLComputePipelineDescriptor* desc,
															const DomainSnapshot& snap);

	/** Enqueues best-effort asynchronous post-compile recording onto the cache serial I/O queue. */
	void enqueueRecordRender(MVKPersistDomain domain, MTLRenderPipelineDescriptor* desc, uint64_t observedSealEpoch);
	void enqueueRecordMesh(MVKPersistDomain domain, MTLMeshRenderPipelineDescriptor* desc, uint64_t observedSealEpoch);
	void enqueueRecordCompute(MVKPersistDomain domain, MTLComputePipelineDescriptor* desc, uint64_t observedSealEpoch);

#if MVK_ENABLE_TEST_KNOBS
	/** Records an application VkPipelineCache hit for test-only observability logs. */
	void noteAppHit(MVKPersistDomain domain);
#else
	void noteAppHit(MVKPersistDomain) {}
#endif

	/**
	 * Performs bounded shutdown drain (flushing pending unsealed deltas and warm LRU updates
	 * within the shutdown ceiling) and deletes this instance. Called once from ~MVKDevice().
	 */
	void shutdownAndDestroy();

private:
	explicit MVKPersistentBinaryArchiveCache(std::shared_ptr<State> state);
	~MVKPersistentBinaryArchiveCache() = default;

	void ensureHydratedOnce();

	std::shared_ptr<State> _state;
};
