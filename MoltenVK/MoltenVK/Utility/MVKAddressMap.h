/*
 * MVKAddressMap.h
 *
 * Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)
 * Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
 * SPDX-License-Identifier: Apache-2.0
 *
 * Contains portions adapted from KhronosGroup/MoltenVK PR #1967 (AntarticCoder, TheApplePieGod) under Apache-2.0.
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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <vector>

/**
 * Maintains a mapping from memory address ranges as keys to arbitrary pointer values.
 *
 * This data structure is thread-safe, and tuned for the access pattern of buffer
 * device addresses: ranges are added and removed at buffer bind/destroy frequency,
 * but queried on every acceleration structure build, potentially from many
 * command-recording threads at once, and consecutive queries overwhelmingly
 * resolve into the same buffer.
 *
 * Repeat lookups are served lock-free from a per-thread cache of the last hit,
 * validated against a global mutation generation. Other lookups take a shared
 * lock and run in O(log n + k); mutations take an exclusive lock and are O(n).
 *
 * The map can be queried with any address within an inserted range, and all such
 * addresses map to the same value. Overlapping (aliased) ranges are permitted;
 * a query returns one of the ranges containing the address.
 */
class MVKAddressMap
{
public:

    /** A key-value entry for the map (fits in one 64-byte cache line). */
    struct Entry
    {
        uint64_t baseAddress = 0;
        uint64_t size = 0;

        void* value = nullptr;
        const void* mtlBuffer = nullptr;
        const void* mtlHeap = nullptr;
        uint64_t mtlBufOffset = 0;
        uint64_t mtlBufLength = 0;
        bool isPlacementSparse = false;
    };
    static_assert(sizeof(Entry) == 64, "MVKAddressMap::Entry must fit in one 64-byte cache line.");

public:

    /** Adds an entry to the map. Thread-safe. */
    void addEntry(const Entry& entry);

    /** Removes the entry whose value and base address match. Thread-safe. */
    void removeEntry(const Entry& entry);

    /**
     * Queries the map with an arbitrary address, and returns true if a containing
     * range exists, setting outEntry to that entry. Thread-safe.
     */
    bool getEntry(uint64_t addr, Entry& outEntry) const;

    /**
     * Queries the map with an arbitrary address, and returns true if a containing
     * range exists, setting outValue to that entry's value. Thread-safe.
     */
    bool getValue(uint64_t addr, void*& outValue) const;

    /**
     * Returns the current monotonic map generation (drawn from a process-wide non-zero
     * pool; 0 indicates a map that has never been mutated). Lock-free.
     */
    uint64_t generation() const { return _generation.load(std::memory_order_acquire); }

    /**
     * Visits containing entries for `addr` while holding the map's shared lock.
     * Stops early and returns true as soon as `fn(const Entry&)` returns true;
     * returns false if no containing entry satisfied `fn`. Thread-safe.
     */
    template<typename Fn>
    bool withEntrySharedLocked(uint64_t addr, Fn&& fn) const {
        uint64_t ignoredGen = 0;
        return withEntrySharedLockedWithGen(addr, ignoredGen, std::forward<Fn>(fn));
    }

    /**
     * Visits containing entries for `addr` while holding the map's shared lock, also
     * capturing the exact `_generation` observed inside `_lock` into `outGen` (snapshot
     * generation invariant). Thread-safe.
     */
    template<typename Fn>
    bool withEntrySharedLockedWithGen(uint64_t addr, uint64_t& outGen, Fn&& fn) const {
        std::shared_lock<std::shared_mutex> lock(_lock);
        outGen = _generation.load(std::memory_order_relaxed);
        auto pos = std::upper_bound(_bases.begin(), _bases.end(), addr);
        for (auto it = pos; it != _bases.begin();) {
            --it;
            size_t idx = it - _bases.begin();
            if (_maxEnd[idx] <= addr) { break; }
            const Entry& e = _entries[idx];
            if (addr >= e.baseAddress && addr - e.baseAddress < e.size) {
                if (fn(e)) { return true; }
            }
        }
        return false;
    }

    /**
     * Scans all containing entries for `addr` under the shared lock and returns the
     * maximum remaining byte count `e.size - (addr - e.baseAddress)` (0 on miss).
     * Never dereferences `Entry::value`. Thread-safe.
     */
    uint64_t resolveMaxRemainingBytes(uint64_t addr) const;

    /**
     * Removes every entry whose `mtlBuffer` matches `mtlBuffer` under the exclusive
     * lock and bumps the generation. Thread-safe.
     */
    void removeEntriesByBackingBuffer(const void* mtlBuffer);

    /**
     * Removes every entry whose `mtlHeap` matches `mtlHeap` under the exclusive lock,
     * invoking `onRemoved(const Entry&)` for each removed entry INSIDE `_lock` (allowing
     * callers to retain fallback `e.mtlBuffer` pointers before pointer recycling),
     * and bumps the generation if any entry was removed. Thread-safe.
     */
    template<typename OnRemovedFn>
    void removeEntriesByBackingHeap(const void* mtlHeap, OnRemovedFn&& onRemoved) {
        if (!mtlHeap) { return; }
        std::unique_lock<std::shared_mutex> lock(_lock);
        size_t writeIdx = 0;
        size_t firstRemoved = _entries.size();
        for (size_t i = 0; i < _entries.size(); ++i) {
            if (_entries[i].mtlHeap == mtlHeap) {
                if (firstRemoved == _entries.size()) { firstRemoved = i; }
                onRemoved(_entries[i]);
            } else {
                if (writeIdx != i) {
                    _entries[writeIdx] = _entries[i];
                    _bases[writeIdx] = _bases[i];
                }
                ++writeIdx;
            }
        }
        if (writeIdx != _entries.size()) {
            _entries.resize(writeIdx);
            _bases.resize(writeIdx);
            rebuildMaxEnd(firstRemoved);
            bumpGeneration();
        }
    }

    /**
     * The number of entries currently in the map. Thread-safe.
     *
     * Exists for MVK_ADDRMAP_TEST_OBS_SIZE (see ray-tracing validation): the registry-size invariant — every
     * tracked buffer address is untracked again — needs the count to be readable from outside
     * the driver. Not on any hot path.
     */
    size_t size() const;

private:

    // The recent hits of each thread, validated against the generation at which
    // they were cached. Four ways cover the buffers one acceleration structure
    // build cycles through (vertex, index, transform, scratch). Generations are
    // drawn from a process-wide pool, so a stale cache can never validate
    // against a different (or reincarnated) map.
    struct Cache {
        const MVKAddressMap* map;
        uint64_t gen;
        Entry entry;
    };
    static constexpr size_t kCacheWays = 4;
    static thread_local Cache _tlCache[kCacheWays];
    static thread_local uint8_t _tlCacheNext;

    bool getEntrySlow(uint64_t addr, Entry& outEntry) const;
    void rebuildMaxEnd(size_t fromIdx);
    void bumpGeneration();

    // _bases duplicates Entry::baseAddress as a dense sorted key array, so the
    // binary search touches 16 keys per (128 B) cache line instead of whole
    // entries. _maxEnd[i] is the maximum of (baseAddress + size) over entries
    // [0..i], which bounds how far back a containment query must scan when
    // ranges overlap (typically not at all).
    std::vector<uint64_t> _bases;
    std::vector<Entry> _entries;
    std::vector<uint64_t> _maxEnd;
    std::atomic<uint64_t> _generation = 0;
    alignas(128) mutable std::shared_mutex _lock;
};
