/*
 * MVKAddressMap.cpp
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

#include "MVKAddressMap.h"
#include <algorithm>

thread_local MVKAddressMap::Cache MVKAddressMap::_tlCache[MVKAddressMap::kCacheWays] = {};
thread_local uint8_t MVKAddressMap::_tlCacheNext = 0;

// Generations are unique across all maps and all time, so a thread's cached
// (map, generation) pair can only validate if that exact map is unchanged
// since the entry was cached. Zero is reserved as the never-valid generation.
static std::atomic<uint64_t> _mvkAddressMapGenPool = 1;

void MVKAddressMap::bumpGeneration() {
    _generation.store(_mvkAddressMapGenPool.fetch_add(1, std::memory_order_relaxed),
                      std::memory_order_release);
}

void MVKAddressMap::rebuildMaxEnd(size_t fromIdx) {
    _maxEnd.resize(_entries.size());
    uint64_t runningMax = fromIdx > 0 ? _maxEnd[fromIdx - 1] : 0;
    for (size_t i = fromIdx; i < _entries.size(); i++) {
        runningMax = std::max(runningMax, _entries[i].baseAddress + _entries[i].size);
        _maxEnd[i] = runningMax;
    }
}

void MVKAddressMap::addEntry(const Entry& entry) {
    std::unique_lock lock(_lock);

    auto pos = std::upper_bound(_bases.begin(), _bases.end(), entry.baseAddress);
    size_t idx = pos - _bases.begin();
    _bases.insert(pos, entry.baseAddress);
    _entries.insert(_entries.begin() + idx, entry);
    rebuildMaxEnd(idx);
    bumpGeneration();
}

void MVKAddressMap::removeEntry(const Entry& entry) {
    std::unique_lock lock(_lock);

    auto found = std::find_if(_entries.begin(), _entries.end(),
                              [&entry](const Entry& e) { return e.value == entry.value && e.baseAddress == entry.baseAddress; });
    if (found == _entries.end()) { return; }

    size_t idx = found - _entries.begin();
    _entries.erase(found);
    _bases.erase(_bases.begin() + idx);
    rebuildMaxEnd(idx);
    bumpGeneration();
}

bool MVKAddressMap::getEntry(uint64_t addr, Entry& outEntry) const {
    // Fast path: if this thread's last hit is from this map at the current
    // generation and covers addr, it is still valid, because any mutation
    // would have changed the generation. No lock is taken.
    uint64_t gen = _generation.load(std::memory_order_acquire);
    for (const Cache& c : _tlCache) {
        if (c.map == this && c.gen == gen &&
            addr >= c.entry.baseAddress && addr - c.entry.baseAddress < c.entry.size) {
            outEntry = c.entry;
            return true;
        }
    }
    return getEntrySlow(addr, outEntry);
}

bool MVKAddressMap::getEntrySlow(uint64_t addr, Entry& outEntry) const {
    std::shared_lock lock(_lock);

    auto pos = std::upper_bound(_bases.begin(), _bases.end(), addr);
    // Scan back through candidates whose range could still cover addr. With
    // non-overlapping ranges this inspects exactly one entry.
    for (auto it = pos; it != _bases.begin();) {
        --it;
        size_t idx = it - _bases.begin();
        if (_maxEnd[idx] <= addr) { return false; }
        const Entry& e = _entries[idx];
        if (addr >= e.baseAddress && addr < e.baseAddress + e.size) {
            outEntry = e;
            // Generation is stable while the shared lock is held.
            _tlCache[_tlCacheNext] = { this, _generation.load(std::memory_order_relaxed), e };
            _tlCacheNext = (_tlCacheNext + 1) % kCacheWays;
            return true;
        }
    }
    return false;
}

bool MVKAddressMap::getValue(uint64_t addr, void*& outValue) const {
    Entry entry;
    if (getEntry(addr, entry)) {
        outValue = entry.value;
        return true;
    }
    return false;
}

size_t MVKAddressMap::size() const {
    std::shared_lock<std::shared_mutex> lock(_lock);
    return _entries.size();
}

uint64_t MVKAddressMap::resolveMaxRemainingBytes(uint64_t addr) const {
    std::shared_lock<std::shared_mutex> lock(_lock);
    uint64_t bestRem = 0;
    auto pos = std::upper_bound(_bases.begin(), _bases.end(), addr);
    for (auto it = pos; it != _bases.begin();) {
        --it;
        size_t idx = it - _bases.begin();
        if (_maxEnd[idx] <= addr) { break; }
        const Entry& e = _entries[idx];
        if (addr >= e.baseAddress && addr - e.baseAddress < e.size) {
            const uint64_t rem = e.size - (addr - e.baseAddress);
            if (rem > bestRem) { bestRem = rem; }
        }
    }
    return bestRem;
}

void MVKAddressMap::removeEntriesByBackingBuffer(const void* mtlBuffer) {
    if (!mtlBuffer) { return; }
    std::unique_lock<std::shared_mutex> lock(_lock);
    size_t writeIdx = 0;
    size_t firstRemoved = _entries.size();
    for (size_t i = 0; i < _entries.size(); ++i) {
        if (_entries[i].mtlBuffer == mtlBuffer) {
            if (firstRemoved == _entries.size()) { firstRemoved = i; }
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
