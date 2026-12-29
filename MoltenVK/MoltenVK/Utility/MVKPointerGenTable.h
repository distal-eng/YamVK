/*
 * MVKPointerGenTable.h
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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

/**
 * An insert-only open-addressing hash table keyed by pointer identity, with O(1)
 * whole-table reset via a generation counter.
 *
 * Purpose-built for MVKUseResourceHelper's per-encoder useResource dedup, where
 * std::unordered_map allocated one node per new resource and freed every node again at
 * each Metal-encoder begin (clear()) — measured at ~3.6% of on-CPU frame time plus a
 * share of malloc's 13.1% in descriptor-heavy titles.
 * Here clear() bumps the generation instead: a slot whose tag mismatches is free for
 * reuse, so steady state performs zero allocation and clear() frees nothing.
 *
 * Generation tagging is only sound because the table is insert-only within a generation:
 * a lookup may stop probing at the first non-current-generation slot because every slot
 * between a key's home and its actual slot was current-generation when the key was
 * inserted, and live slots can never turn stale before the next clear().
 *
 * KeyType must be a pointer(-like) type compared by identity. ValueType must be trivially
 * copyable. On a hit, lookupOrAdd leaves the stored value unmodified (the same contract
 * as unordered_map::emplace). Not thread-safe — single encode thread, like the map it
 * replaces. Value pointers are invalidated by the next lookupOrAdd (growth may rehash).
 */
template <typename KeyType, typename ValueType>
class MVKPointerGenTable {

	static_assert(sizeof(KeyType) == sizeof(uintptr_t), "KeyType must be pointer-sized");
	static_assert(std::is_trivially_copyable<ValueType>::value, "ValueType must be trivially copyable");

public:
	/** Returns {pointer to the value stored under key, whether this call inserted it}. */
	std::pair<ValueType*, bool> lookupOrAdd(KeyType key, ValueType value) {
		if ((uint64_t)_count * 4 >= (uint64_t)_capacity * 3) { grow(); }	// ≥75% load (or first use); lookups tolerate the early growth
		uint32_t mask = _capacity - 1;
		uint32_t i = slotIndex(key, mask);
		while (true) {
			Slot& s = _slots[i];
			if (s.gen != _gen) {			// empty or stale — claim it
				s.key = key;
				s.gen = _gen;
				s.value = value;
				_count++;
				return { &s.value, true };
			}
			if (s.key == key) { return { &s.value, false }; }
			i = (i + 1) & mask;
		}
	}

	/** Empties the table. O(1): stale slots are reclaimed lazily by later inserts. */
	void clear() {
		_count = 0;
		if (++_gen == 0) {					// uint32 wrap (~4G clears): really wipe
			if (_slots) { memset(_slots, 0, _capacity * sizeof(Slot)); }
			_gen = 1;
		}
	}

	/** The number of entries inserted since the last clear(). */
	uint32_t size() const { return _count; }

	/** Caller-owned 1-byte auxiliary flag stored in existing tail padding (0 B footprint growth). */
	bool auxFlag() const { return _auxFlag; }
	void setAuxFlag(bool v) { _auxFlag = v; }

	MVKPointerGenTable() {}
	MVKPointerGenTable(const MVKPointerGenTable&) = delete;
	MVKPointerGenTable& operator=(const MVKPointerGenTable&) = delete;
	~MVKPointerGenTable() { free(_slots); }

protected:
	struct Slot {
		KeyType key;
		uint32_t gen;
		ValueType value;
	};

	static uint32_t slotIndex(KeyType key, uint32_t mask) {
		uint64_t h = (uint64_t)((uintptr_t)key >> 4) * 0x9E3779B97F4A7C15ull;	// Fibonacci; low 4 bits are alignment zeros
		return (uint32_t)(h >> 32) & mask;
	}

	void grow() {
		uint32_t newCap = _capacity ? _capacity * 2 : kMVKPointerGenTableInitialCapacity;
		Slot* newSlots = (Slot*)calloc(newCap, sizeof(Slot));	// gen 0 == empty; _gen is never 0
		uint32_t mask = newCap - 1;
		for (uint32_t i = 0; i < _capacity; i++) {
			Slot& s = _slots[i];
			if (s.gen != _gen) { continue; }	// stale entries die at growth
			uint32_t j = slotIndex(s.key, mask);
			while (newSlots[j].gen == _gen) { j = (j + 1) & mask; }
			newSlots[j] = s;
		}
		free(_slots);
		_slots = newSlots;
		_capacity = newCap;
	}

	static constexpr uint32_t kMVKPointerGenTableInitialCapacity = 512;	// 8 KB of 16 B slots for pointer keys

	Slot* _slots = nullptr;
	uint32_t _capacity = 0;
	uint32_t _count = 0;
	uint32_t _gen = 1;
	bool _auxFlag = false;	// sits inside trailing 4 B alignment padding after _gen
};
