/*
 * nvngx_mvk.c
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

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvngx_mvk.h"

/* ==========================================================================
 * Global Synchronization & Loader-Lock-Safe Sibling D3DMetal Forwarder State
 * ========================================================================== */
static HMODULE          g_hSelf             = NULL;
static INIT_ONCE        g_initOnce          = INIT_ONCE_STATIC_INIT;
static INIT_ONCE        g_d3dMetalInitOnce  = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_globalLock;
static HMODULE          g_hD3DMetalNgx      = NULL;

static BOOL WINAPI mvk_init_once_cb(PINIT_ONCE once, PVOID param, PVOID* ctx) {
	(void)once;
	(void)param;
	(void)ctx;
	InitializeCriticalSection(&g_globalLock);
	return TRUE;
}

static void mvk_ensure_global_init(void) {
	InitOnceExecuteOnce(&g_initOnce, mvk_init_once_cb, NULL, NULL);
}

static HMODULE mvk_try_load_d3dmetal_module(const wchar_t* path) {
	if (!path || !path[0]) { return NULL; }
	HMODULE h = LoadLibraryW(path);
	if (!h) { return NULL; }
	/* Self-forward recursion guard: reject self or any DLL exporting NVSDK_NGX_VULKAN_Init. */
	if (h == g_hSelf || GetProcAddress(h, "NVSDK_NGX_VULKAN_Init") != NULL) {
		FreeLibrary(h);
		return NULL;
	}
	return h;
}

/* Executed strictly outside g_globalLock via InitOnceExecuteOnce (zero loader-lock AB-BA). */
static BOOL WINAPI mvk_d3dmetal_init_once_cb(PINIT_ONCE once, PVOID param, PVOID* ctx) {
	(void)once;
	(void)param;
	(void)ctx;
	HMODULE h = NULL;
	static const DWORD kMaxPath = 4096u;
	wchar_t* selfPath = (wchar_t*)HeapAlloc(GetProcessHeap(), 0, (size_t)kMaxPath * sizeof(wchar_t));
	if (selfPath) {
		DWORD n = GetModuleFileNameW(g_hSelf, selfPath, kMaxPath);
		if (n > 0u && n < kMaxPath) {
			wchar_t* slash = wcsrchr(selfPath, L'\\');
			if (!slash) { slash = wcsrchr(selfPath, L'/'); }
			if (slash) {
				static const wchar_t kSuffix[] = L"nvngx_d3dmetal.dll";
				const size_t dirLen = (size_t)(slash - selfPath) + 1u;
				const size_t sufLen = (sizeof(kSuffix) / sizeof(kSuffix[0])) - 1u;
				if (dirLen + sufLen < (size_t)kMaxPath) {
					wchar_t* candidate = (wchar_t*)HeapAlloc(
						GetProcessHeap(), 0, (dirLen + sufLen + 1u) * sizeof(wchar_t));
					if (candidate) {
						memcpy(candidate, selfPath, dirLen * sizeof(wchar_t));
						memcpy(candidate + dirLen, kSuffix, (sufLen + 1u) * sizeof(wchar_t));
						h = mvk_try_load_d3dmetal_module(candidate);
						HeapFree(GetProcessHeap(), 0, candidate);
					}
				}
			}
		}
		HeapFree(GetProcessHeap(), 0, selfPath);
	}
	if (!h) {
		h = mvk_try_load_d3dmetal_module(L"nvngx_d3dmetal.dll");
	}
	g_hD3DMetalNgx = h;
	return TRUE;
}

static HMODULE mvk_get_d3dmetal_ngx(void) {
	InitOnceExecuteOnce(&g_d3dMetalInitOnce, mvk_d3dmetal_init_once_cb, NULL, NULL);
	return g_hD3DMetalNgx;
}

static FARPROC mvk_resolve_d3dmetal_proc(const char* name) {
	HMODULE h = mvk_get_d3dmetal_ngx();
	return h ? GetProcAddress(h, name) : NULL;
}

/* Lock-free atomic proc cache using InterlockedCompareExchangePointer.
 * When fallbackName != NULL and primary lookup returns NULL (e.g., Apple GPTK nvngx.dll
 * omits D3D11/D3D12 alias exports whose MSVC x64 ABI matches the canonical symbol),
 * fall back to fallbackName. */
static void* mvk_resolve_cached_d3d_proc_ex(void* volatile* slot, const char* name, const char* fallbackName) {
	void* p = InterlockedCompareExchangePointer(slot, NULL, NULL);
	if (p == (void*)(uintptr_t)1) { return NULL; }
	if (!p) {
		FARPROC resolved = mvk_resolve_d3dmetal_proc(name);
		if (!resolved && fallbackName) {
			resolved = mvk_resolve_d3dmetal_proc(fallbackName);
		}
		void* store = resolved ? (void*)(uintptr_t)resolved : (void*)(uintptr_t)1;
		void* prev = InterlockedCompareExchangePointer(slot, store, NULL);
		p = prev ? prev : store;
		if (p == (void*)(uintptr_t)1) { return NULL; }
	}
	return p;
}

static void* mvk_resolve_cached_d3d_proc(void* volatile* slot, const char* name) {
	return mvk_resolve_cached_d3d_proc_ex(slot, name, NULL);
}

/* ==========================================================================
 * Unified Boolean Env Parser (Bit-Identical to MVKEnvironment.cpp)
 * Precedence: MVK_CONFIG_METALFX_UPSCALE_ENABLED > D3DM_ENABLE_METALFX > 1
 * ========================================================================== */
static int mvkAsciiCaseEquals(const char* a, size_t len, const char* lowerLit) {
	if (strlen(lowerLit) != len) { return 0; }
	for (size_t i = 0u; i < len; ++i) {
		unsigned char c = (unsigned char)a[i];
		if (c >= 'A' && c <= 'Z') { c = (unsigned char)(c - 'A' + 'a'); }
		if (c != (unsigned char)lowerLit[i]) { return 0; }
	}
	return 1;
}

static int mvkIsAsciiSpace(unsigned char c) {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

static int mvkParseMetalFXEnvBool(const char* s, int* outVal) {
	if (!s || !outVal) { return 0; }
	const char* start = s;
	while (*start && mvkIsAsciiSpace((unsigned char)*start)) { ++start; }
	const char* end = start + strlen(start);
	while (end > start && mvkIsAsciiSpace((unsigned char)end[-1])) { --end; }
	const size_t len = (size_t)(end - start);
	if (len == 0u) { return 0; }

	if (mvkAsciiCaseEquals(start, len, "0") ||
	    mvkAsciiCaseEquals(start, len, "false") ||
	    mvkAsciiCaseEquals(start, len, "no") ||
	    mvkAsciiCaseEquals(start, len, "off")) {
		*outVal = 0;
		return 1;
	}
	if (mvkAsciiCaseEquals(start, len, "1") ||
	    mvkAsciiCaseEquals(start, len, "true") ||
	    mvkAsciiCaseEquals(start, len, "yes") ||
	    mvkAsciiCaseEquals(start, len, "on")) {
		*outVal = 1;
		return 1;
	}

	char* numEnd = NULL;
	double d = strtod(start, &numEnd);
	if (numEnd != start) {
		while (numEnd < end && mvkIsAsciiSpace((unsigned char)*numEnd)) { ++numEnd; }
		if (numEnd == end) {
			*outVal = (d != 0.0) ? 1 : 0;
			return 1;
		}
	}
	return 0;
}

static int mvk_ngx_is_enabled(void) {
	char buf[128];
	DWORD n = GetEnvironmentVariableA("MVK_CONFIG_METALFX_UPSCALE_ENABLED", buf, sizeof(buf));
	if (n > 0u && n < sizeof(buf)) {
		int v = 1;
		if (mvkParseMetalFXEnvBool(buf, &v)) { return v; }
	}
	n = GetEnvironmentVariableA("D3DM_ENABLE_METALFX", buf, sizeof(buf));
	if (n > 0u && n < sizeof(buf)) {
		int v = 1;
		if (mvkParseMetalFXEnvBool(buf, &v)) { return v; }
	}
	return 1;
}

/* ==========================================================================
 * Thread-Safe Open-Addressing Key-Value Store (MSVC x64 17-Slot Vtable)
 * ========================================================================== */
typedef enum MvkValKind {
	MVK_VAL_EMPTY = 0,
	MVK_VAL_ULL   = 1,
	MVK_VAL_I     = 2,
	MVK_VAL_UI    = 3,
	MVK_VAL_F     = 4,
	MVK_VAL_D     = 5,
	MVK_VAL_PTR   = 6
} MvkValKind;

typedef struct MvkParamEntry {
	uint64_t   hash;
	char*      key;
	MvkValKind kind;
	union {
		unsigned long long ull;
		int                i;
		unsigned int       ui;
		float              f;
		double             d;
		void*              ptr;
	} v;
} MvkParamEntry;

typedef struct MvkNgxParams {
	NVSDK_NGX_Parameter base; /* Must sit at offset 0 for MSVC x64 vptr */
	SRWLOCK             lock;
	uint32_t            capacity;
	uint32_t            count;
	int                 isSingleton;
	MvkParamEntry*      entries;
} MvkNgxParams;

typedef struct MvkForeignParam {
	NVSDK_NGX_Parameter* ptr;
	int                  apiKind; /* 12 = D3D12, 11 = D3D11 */
	int                  isSingleton;
} MvkForeignParam;

/* Track owned Vulkan MvkNgxParams* and sibling D3DMetal NVSDK_NGX_Parameter* separately
 * so DestroyParameters never cross-frees or forwards unknown/post-shutdown pointers. */
static MvkNgxParams**   g_ownedParams    = NULL;
static size_t           g_ownedCount     = 0;
static size_t           g_ownedCap       = 0;
static MvkNgxParams*    g_singletonParam = NULL;
static MvkForeignParam* g_foreignParams  = NULL;
static size_t           g_foreignCount   = 0;
static size_t           g_foreignCap     = 0;

static void mvk_evict_foreign_param_locked(const NVSDK_NGX_Parameter* raw) {
	if (!raw) { return; }
	for (size_t i = 0u; i < g_foreignCount; ++i) {
		if (g_foreignParams[i].ptr == raw) {
			g_foreignParams[i] = g_foreignParams[g_foreignCount - 1u];
			g_foreignCount--;
			break;
		}
	}
}

static int mvk_register_owned_param_locked(MvkNgxParams* p) {
	/* Evict any stale foreign record on recycled heap address before publishing as owned. */
	mvk_evict_foreign_param_locked(&p->base);
	if (g_ownedCount == g_ownedCap) {
		size_t newCap = g_ownedCap ? (g_ownedCap * 2u) : 64u;
		MvkNgxParams** next = (MvkNgxParams**)HeapAlloc(
			GetProcessHeap(), HEAP_ZERO_MEMORY, newCap * sizeof(MvkNgxParams*));
		if (!next) {
			return 0;
		}
		if (g_ownedParams) {
			memcpy(next, g_ownedParams, g_ownedCount * sizeof(MvkNgxParams*));
			HeapFree(GetProcessHeap(), 0, g_ownedParams);
		}
		g_ownedParams = next;
		g_ownedCap = newCap;
	}
	g_ownedParams[g_ownedCount++] = p;
	return 1;
}

static int mvk_register_owned_param(MvkNgxParams* p) {
	mvk_ensure_global_init();
	EnterCriticalSection(&g_globalLock);
	int ok = mvk_register_owned_param_locked(p);
	LeaveCriticalSection(&g_globalLock);
	return ok;
}

static int mvk_unregister_owned_param(const NVSDK_NGX_Parameter* raw, int* outIsSingleton) {
	int found = 0;
	if (outIsSingleton) { *outIsSingleton = 0; }
	if (!raw) { return 0; }
	mvk_ensure_global_init();
	EnterCriticalSection(&g_globalLock);
	for (size_t i = 0u; i < g_ownedCount; ++i) {
		if ((const NVSDK_NGX_Parameter*)g_ownedParams[i] == raw) {
			found = 1;
			if (g_ownedParams[i]->isSingleton) {
				if (outIsSingleton) { *outIsSingleton = 1; }
			} else {
				g_ownedParams[i] = g_ownedParams[g_ownedCount - 1u];
				g_ownedCount--;
			}
			break;
		}
	}
	LeaveCriticalSection(&g_globalLock);
	return found;
}

static int mvk_register_foreign_param(NVSDK_NGX_Parameter* ptr, int apiKind, int isSingleton) {
	if (!ptr) { return 1; }
	mvk_ensure_global_init();
	EnterCriticalSection(&g_globalLock);
	/* Upsert by pointer so repeated GetParameters never grows unboundedly or shadows updates. */
	for (size_t i = 0u; i < g_foreignCount; ++i) {
		if (g_foreignParams[i].ptr == ptr) {
			g_foreignParams[i].apiKind = apiKind;
			g_foreignParams[i].isSingleton = isSingleton;
			LeaveCriticalSection(&g_globalLock);
			return 1;
		}
	}
	if (g_foreignCount == g_foreignCap) {
		size_t newCap = g_foreignCap ? (g_foreignCap * 2u) : 64u;
		MvkForeignParam* next = (MvkForeignParam*)HeapAlloc(
			GetProcessHeap(), HEAP_ZERO_MEMORY, newCap * sizeof(MvkForeignParam));
		if (!next) {
			LeaveCriticalSection(&g_globalLock);
			return 0;
		}
		if (g_foreignParams) {
			memcpy(next, g_foreignParams, g_foreignCount * sizeof(MvkForeignParam));
			HeapFree(GetProcessHeap(), 0, g_foreignParams);
		}
		g_foreignParams = next;
		g_foreignCap = newCap;
	}
	g_foreignParams[g_foreignCount].ptr         = ptr;
	g_foreignParams[g_foreignCount].apiKind     = apiKind;
	g_foreignParams[g_foreignCount].isSingleton = isSingleton;
	g_foreignCount++;
	LeaveCriticalSection(&g_globalLock);
	return 1;
}

static int mvk_unregister_foreign_param(const NVSDK_NGX_Parameter* raw, int* outApiKind, int* outIsSingleton) {
	int found = 0;
	if (outApiKind)     { *outApiKind = 0; }
	if (outIsSingleton) { *outIsSingleton = 0; }
	if (!raw) { return 0; }
	mvk_ensure_global_init();
	EnterCriticalSection(&g_globalLock);
	for (size_t i = 0u; i < g_foreignCount; ++i) {
		if (g_foreignParams[i].ptr == raw) {
			found = 1;
			if (outApiKind)     { *outApiKind = g_foreignParams[i].apiKind; }
			if (outIsSingleton) { *outIsSingleton = g_foreignParams[i].isSingleton; }
			if (!g_foreignParams[i].isSingleton) {
				g_foreignParams[i] = g_foreignParams[g_foreignCount - 1u];
				g_foreignCount--;
			}
			break;
		}
	}
	LeaveCriticalSection(&g_globalLock);
	return found;
}

static void mvk_purge_foreign_params_by_api(int apiKind) {
	mvk_ensure_global_init();
	EnterCriticalSection(&g_globalLock);
	size_t i = 0u;
	while (i < g_foreignCount) {
		if (g_foreignParams[i].apiKind == apiKind) {
			g_foreignParams[i] = g_foreignParams[g_foreignCount - 1u];
			g_foreignCount--;
		} else {
			++i;
		}
	}
	LeaveCriticalSection(&g_globalLock);
}

static unsigned char mvk_ascii_tolower(unsigned char c) {
	return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + ('a' - 'A')) : c;
}

static uint64_t mvk_params_key_hash(const char* s) {
	uint64_t h = 14695981039346656037ULL;
	while (*s) {
		h ^= mvk_ascii_tolower((unsigned char)(*s++));
		h *= 1099511628211ULL;
	}
	return h ? h : 1ULL;
}

static int mvk_params_key_eq(const char* a, const char* b) {
	while (*a && *b) {
		if (mvk_ascii_tolower((unsigned char)*a) != mvk_ascii_tolower((unsigned char)*b)) {
			return 0;
		}
		++a;
		++b;
	}
	return (*a == '\0' && *b == '\0') ? 1 : 0;
}

static char* mvk_heap_strdup(const char* s) {
	size_t len = strlen(s) + 1u;
	char* copy = (char*)HeapAlloc(GetProcessHeap(), 0, len);
	if (copy) { memcpy(copy, s, len); }
	return copy;
}

static int mvk_params_grow_locked(MvkNgxParams* p, uint32_t newCap) {
	MvkParamEntry* next = (MvkParamEntry*)HeapAlloc(
		GetProcessHeap(), HEAP_ZERO_MEMORY, (size_t)newCap * sizeof(MvkParamEntry));
	if (!next) { return 0; }
	uint32_t mask = newCap - 1u;
	for (uint32_t i = 0u; i < p->capacity; ++i) {
		if (p->entries[i].kind != MVK_VAL_EMPTY && p->entries[i].key) {
			uint32_t idx = (uint32_t)p->entries[i].hash & mask;
			while (next[idx].kind != MVK_VAL_EMPTY) {
				idx = (idx + 1u) & mask;
			}
			next[idx] = p->entries[i];
		}
	}
	if (p->entries) {
		HeapFree(GetProcessHeap(), 0, p->entries);
	}
	p->entries = next;
	p->capacity = newCap;
	return 1;
}

static MvkParamEntry* mvk_params_upsert_locked(MvkNgxParams* p, const char* name) {
	if (!name) { return NULL; }
	if (p->capacity == 0u || (p->count + 1u) * 10u >= p->capacity * 7u) {
		uint32_t nextCap = p->capacity ? (p->capacity * 2u) : 64u;
		if (!mvk_params_grow_locked(p, nextCap)) { return NULL; }
	}
	uint64_t h = mvk_params_key_hash(name);
	uint32_t mask = p->capacity - 1u;
	uint32_t idx = (uint32_t)h & mask;
	while (p->entries[idx].kind != MVK_VAL_EMPTY) {
		if (p->entries[idx].hash == h && mvk_params_key_eq(p->entries[idx].key, name)) {
			return &p->entries[idx];
		}
		idx = (idx + 1u) & mask;
	}
	char* kcopy = mvk_heap_strdup(name);
	if (!kcopy) { return NULL; }
	p->entries[idx].hash = h;
	p->entries[idx].key = kcopy;
	p->count++;
	return &p->entries[idx];
}

static const MvkParamEntry* mvk_params_find_locked(const MvkNgxParams* p, const char* name) {
	if (!p || !name || p->capacity == 0u || !p->entries) { return NULL; }
	uint64_t h = mvk_params_key_hash(name);
	uint32_t mask = p->capacity - 1u;
	uint32_t idx = (uint32_t)h & mask;
	while (p->entries[idx].kind != MVK_VAL_EMPTY) {
		if (p->entries[idx].hash == h && mvk_params_key_eq(p->entries[idx].key, name)) {
			return &p->entries[idx];
		}
		idx = (idx + 1u) & mask;
	}
	return NULL;
}

static void mvk_set_i_locked(MvkNgxParams* p, const char* name, int val) {
	MvkParamEntry* e = mvk_params_upsert_locked(p, name);
	if (e) { e->kind = MVK_VAL_I; e->v.i = val; }
}

static void mvk_set_ui_locked(MvkNgxParams* p, const char* name, unsigned int val) {
	MvkParamEntry* e = mvk_params_upsert_locked(p, name);
	if (e) { e->kind = MVK_VAL_UI; e->v.ui = val; }
}

static void mvk_set_ptr_locked(MvkNgxParams* p, const char* name, void* val) {
	MvkParamEntry* e = mvk_params_upsert_locked(p, name);
	if (e) { e->kind = MVK_VAL_PTR; e->v.ptr = val; }
}

static void mvk_populate_default_capabilities_locked(MvkNgxParams* p);

/* Vtable method implementations (ms_abi) */
static void MVK_MS_ABI mvk_vtbl_SetVoidPointer(NVSDK_NGX_Parameter* self, const char* name, void* val) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name) { return; }
	AcquireSRWLockExclusive(&p->lock);
	mvk_set_ptr_locked(p, name, val);
	ReleaseSRWLockExclusive(&p->lock);
}

static void MVK_MS_ABI mvk_vtbl_SetD3d12Resource(NVSDK_NGX_Parameter* self, const char* name, ID3D12Resource* val) {
	mvk_vtbl_SetVoidPointer(self, name, (void*)val);
}

static void MVK_MS_ABI mvk_vtbl_SetD3d11Resource(NVSDK_NGX_Parameter* self, const char* name, ID3D11Resource* val) {
	mvk_vtbl_SetVoidPointer(self, name, (void*)val);
}

static void MVK_MS_ABI mvk_vtbl_SetI(NVSDK_NGX_Parameter* self, const char* name, int val) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name) { return; }
	AcquireSRWLockExclusive(&p->lock);
	mvk_set_i_locked(p, name, val);
	ReleaseSRWLockExclusive(&p->lock);
}

static void MVK_MS_ABI mvk_vtbl_SetUI(NVSDK_NGX_Parameter* self, const char* name, unsigned int val) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name) { return; }
	AcquireSRWLockExclusive(&p->lock);
	mvk_set_ui_locked(p, name, val);
	ReleaseSRWLockExclusive(&p->lock);
}

static void MVK_MS_ABI mvk_vtbl_SetD(NVSDK_NGX_Parameter* self, const char* name, double val) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name) { return; }
	AcquireSRWLockExclusive(&p->lock);
	MvkParamEntry* e = mvk_params_upsert_locked(p, name);
	if (e) { e->kind = MVK_VAL_D; e->v.d = val; }
	ReleaseSRWLockExclusive(&p->lock);
}

static void MVK_MS_ABI mvk_vtbl_SetF(NVSDK_NGX_Parameter* self, const char* name, float val) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name) { return; }
	AcquireSRWLockExclusive(&p->lock);
	MvkParamEntry* e = mvk_params_upsert_locked(p, name);
	if (e) { e->kind = MVK_VAL_F; e->v.f = val; }
	ReleaseSRWLockExclusive(&p->lock);
}

static void MVK_MS_ABI mvk_vtbl_SetULL(NVSDK_NGX_Parameter* self, const char* name, unsigned long long val) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name) { return; }
	AcquireSRWLockExclusive(&p->lock);
	MvkParamEntry* e = mvk_params_upsert_locked(p, name);
	if (e) { e->kind = MVK_VAL_ULL; e->v.ull = val; }
	ReleaseSRWLockExclusive(&p->lock);
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetVoidPointer(const NVSDK_NGX_Parameter* self, const char* name, void** outVal) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name || !outVal) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	NVSDK_NGX_Result res = NVSDK_NGX_Result_FAIL_InvalidParameter;
	AcquireSRWLockShared(&p->lock);
	const MvkParamEntry* e = mvk_params_find_locked(p, name);
	if (e) {
		if (e->kind == MVK_VAL_PTR) { *outVal = e->v.ptr; res = NVSDK_NGX_Result_Success; }
		else if (e->kind == MVK_VAL_ULL) { *outVal = (void*)(uintptr_t)e->v.ull; res = NVSDK_NGX_Result_Success; }
	}
	ReleaseSRWLockShared(&p->lock);
	return res;
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetD3d12Resource(const NVSDK_NGX_Parameter* self, const char* name, ID3D12Resource** outVal) {
	return mvk_vtbl_GetVoidPointer(self, name, (void**)outVal);
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetD3d11Resource(const NVSDK_NGX_Parameter* self, const char* name, ID3D11Resource** outVal) {
	return mvk_vtbl_GetVoidPointer(self, name, (void**)outVal);
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetI(const NVSDK_NGX_Parameter* self, const char* name, int* outVal) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name || !outVal) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	NVSDK_NGX_Result res = NVSDK_NGX_Result_FAIL_InvalidParameter;
	AcquireSRWLockShared(&p->lock);
	const MvkParamEntry* e = mvk_params_find_locked(p, name);
	if (e) {
		switch (e->kind) {
			case MVK_VAL_I:   *outVal = e->v.i; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_UI:  *outVal = (int)e->v.ui; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_ULL: *outVal = (int)e->v.ull; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_F:
			case MVK_VAL_D: {
				double d = (e->kind == MVK_VAL_F) ? (double)e->v.f : e->v.d;
				/* Exact power-of-two bounds [-2^31, 2^31) prevent C11 6.3.1.4 conversion UB. */
				if (isfinite(d) && d >= -0x1p31 && d < 0x1p31) {
					*outVal = (int)d;
					res = NVSDK_NGX_Result_Success;
				}
				break;
			}
			default: break;
		}
	}
	ReleaseSRWLockShared(&p->lock);
	return res;
}

/* Preserves (unsigned int)e->v.i coercion (including bit-31 signed flag masks like IsInvalid). */
static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetUI(const NVSDK_NGX_Parameter* self, const char* name, unsigned int* outVal) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name || !outVal) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	NVSDK_NGX_Result res = NVSDK_NGX_Result_FAIL_InvalidParameter;
	AcquireSRWLockShared(&p->lock);
	const MvkParamEntry* e = mvk_params_find_locked(p, name);
	if (e) {
		switch (e->kind) {
			case MVK_VAL_UI:  *outVal = e->v.ui; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_I:   *outVal = (unsigned int)e->v.i; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_ULL: *outVal = (unsigned int)e->v.ull; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_F:
			case MVK_VAL_D: {
				double d = (e->kind == MVK_VAL_F) ? (double)e->v.f : e->v.d;
				/* Exact power-of-two bounds [0, 2^32) prevent C11 6.3.1.4 conversion UB. */
				if (isfinite(d) && d >= 0.0 && d < 0x1p32) {
					*outVal = (unsigned int)d;
					res = NVSDK_NGX_Result_Success;
				}
				break;
			}
			default: break;
		}
	}
	ReleaseSRWLockShared(&p->lock);
	return res;
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetD(const NVSDK_NGX_Parameter* self, const char* name, double* outVal) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name || !outVal) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	NVSDK_NGX_Result res = NVSDK_NGX_Result_FAIL_InvalidParameter;
	AcquireSRWLockShared(&p->lock);
	const MvkParamEntry* e = mvk_params_find_locked(p, name);
	if (e) {
		switch (e->kind) {
			case MVK_VAL_D:   *outVal = e->v.d; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_F:   *outVal = (double)e->v.f; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_I:   *outVal = (double)e->v.i; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_UI:  *outVal = (double)e->v.ui; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_ULL: *outVal = (double)e->v.ull; res = NVSDK_NGX_Result_Success; break;
			default: break;
		}
	}
	ReleaseSRWLockShared(&p->lock);
	return res;
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetF(const NVSDK_NGX_Parameter* self, const char* name, float* outVal) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name || !outVal) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	NVSDK_NGX_Result res = NVSDK_NGX_Result_FAIL_InvalidParameter;
	AcquireSRWLockShared(&p->lock);
	const MvkParamEntry* e = mvk_params_find_locked(p, name);
	if (e) {
		switch (e->kind) {
			case MVK_VAL_F:   *outVal = e->v.f; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_D:   *outVal = (float)e->v.d; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_I:   *outVal = (float)e->v.i; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_UI:  *outVal = (float)e->v.ui; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_ULL: *outVal = (float)e->v.ull; res = NVSDK_NGX_Result_Success; break;
			default: break;
		}
	}
	ReleaseSRWLockShared(&p->lock);
	return res;
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_vtbl_GetULL(const NVSDK_NGX_Parameter* self, const char* name, unsigned long long* outVal) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p || !name || !outVal) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	NVSDK_NGX_Result res = NVSDK_NGX_Result_FAIL_InvalidParameter;
	AcquireSRWLockShared(&p->lock);
	const MvkParamEntry* e = mvk_params_find_locked(p, name);
	if (e) {
		switch (e->kind) {
			case MVK_VAL_ULL: *outVal = e->v.ull; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_UI:  *outVal = (unsigned long long)e->v.ui; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_I:   *outVal = (unsigned long long)(long long)e->v.i; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_PTR: *outVal = (unsigned long long)(uintptr_t)e->v.ptr; res = NVSDK_NGX_Result_Success; break;
			case MVK_VAL_F:
			case MVK_VAL_D: {
				double d = (e->kind == MVK_VAL_F) ? (double)e->v.f : e->v.d;
				/* Exact power-of-two bounds [0, 2^64) prevent C11 6.3.1.4 conversion UB. */
				if (isfinite(d) && d >= 0.0 && d < 0x1p64) {
					*outVal = (unsigned long long)d;
					res = NVSDK_NGX_Result_Success;
				}
				break;
			}
			default: break;
		}
	}
	ReleaseSRWLockShared(&p->lock);
	return res;
}

/* Holds exclusive p->lock continuously across clear + capability repopulation. */
static void MVK_MS_ABI mvk_vtbl_Reset(NVSDK_NGX_Parameter* self) {
	MvkNgxParams* p = (MvkNgxParams*)self;
	if (!p) { return; }
	AcquireSRWLockExclusive(&p->lock);
	for (uint32_t i = 0u; i < p->capacity; ++i) {
		if (p->entries[i].key) {
			HeapFree(GetProcessHeap(), 0, p->entries[i].key);
			p->entries[i].key = NULL;
		}
		p->entries[i].kind = MVK_VAL_EMPTY;
		p->entries[i].hash = 0u;
	}
	p->count = 0u;
	mvk_populate_default_capabilities_locked(p);
	ReleaseSRWLockExclusive(&p->lock);
}

static const NVSDK_NGX_Parameter_Vtbl g_mvkParamVtbl = {
	mvk_vtbl_SetVoidPointer,
	mvk_vtbl_SetD3d12Resource,
	mvk_vtbl_SetD3d11Resource,
	mvk_vtbl_SetI,
	mvk_vtbl_SetUI,
	mvk_vtbl_SetD,
	mvk_vtbl_SetF,
	mvk_vtbl_SetULL,
	mvk_vtbl_GetVoidPointer,
	mvk_vtbl_GetD3d12Resource,
	mvk_vtbl_GetD3d11Resource,
	mvk_vtbl_GetI,
	mvk_vtbl_GetUI,
	mvk_vtbl_GetD,
	mvk_vtbl_GetF,
	mvk_vtbl_GetULL,
	mvk_vtbl_Reset
};

/* ==========================================================================
 * DLSS Optimal Settings & Stats Callbacks (ms_abi)
 * ========================================================================== */
static uint32_t mvk_align_even_clamped(double v, uint32_t maxDim) {
	if (maxDim <= 32u) { return maxDim; }
	uint32_t r = (uint32_t)(v + 0.5);
	r &= ~1u;
	if (r < 32u) { r = 32u; }
	if (r > maxDim) { r = maxDim; }
	return r;
}

static uint32_t mvk_align_even_ceil_clamped(double v, uint32_t maxDim) {
	if (maxDim <= 32u) { return maxDim; }
	if (v <= 32.0) { return 32u; }
	uint32_t r = ((uint32_t)ceil(v) + 1u) & ~1u;
	if (r < 32u) { r = 32u; }
	if (r > maxDim) { r = maxDim; }
	return r;
}

/* Exact integer ceiling-to-even 1/3 scaling guarantees (float)outDim / r <= 3.0f across [32..65536]. */
static uint32_t mvk_ultra_perf_dim(uint32_t outDim, uint32_t maxDim) {
	if (maxDim <= 32u) { return maxDim; }
	uint32_t r = (((outDim + 2u) / 3u) + 1u) & ~1u;
	if (r < 32u) { r = 32u; }
	if (r > maxDim) { r = maxDim; }
	return r;
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_dlss_optimal_settings_cb(NVSDK_NGX_Parameter* params) {
	if (!params || !params->vtbl) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	if (!mvk_ngx_is_enabled()) {
		/* Leave read-only input "Width"/"Height" untouched; zero output/dynamic keys. */
		params->vtbl->SetUI(params, NVSDK_NGX_Parameter_OutWidth, 0u);
		params->vtbl->SetUI(params, NVSDK_NGX_Parameter_OutHeight, 0u);
		params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, 0u);
		params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, 0u);
		params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, 0u);
		params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, 0u);
		return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
	}

	unsigned int outW = 0u, outH = 0u;
	int pq = (int)NVSDK_NGX_PerfQuality_Value_Balanced;
	params->vtbl->GetUI(params, NVSDK_NGX_Parameter_Width, &outW);
	params->vtbl->GetUI(params, NVSDK_NGX_Parameter_Height, &outH);
	if (params->vtbl->GetI(params, NVSDK_NGX_Parameter_PerfQualityValue, &pq) != NVSDK_NGX_Result_Success) {
		unsigned int upq = 0u;
		if (params->vtbl->GetUI(params, NVSDK_NGX_Parameter_PerfQualityValue, &upq) == NVSDK_NGX_Result_Success) {
			pq = (int)upq;
		}
	}

	if (outW == 0u || outH == 0u || outW > 65536u || outH > 65536u) {
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}

	double scale = 1.0 / 1.7; /* Balanced default */
	int isDLAA = 0;
	switch (pq) {
		case NVSDK_NGX_PerfQuality_Value_UltraPerformance: scale = 1.0 / 3.0; break;
		case NVSDK_NGX_PerfQuality_Value_MaxPerf:          scale = 0.5;       break;
		case NVSDK_NGX_PerfQuality_Value_Balanced:         scale = 1.0 / 1.7; break;
		case NVSDK_NGX_PerfQuality_Value_MaxQuality:       scale = 1.0 / 1.5; break;
		case NVSDK_NGX_PerfQuality_Value_UltraQuality:     scale = 1.0 / 1.3; break;
		case NVSDK_NGX_PerfQuality_Value_DLAA:             scale = 1.0; isDLAA = 1; break;
		default:                                           scale = 1.0 / 1.5; break;
	}

	uint32_t optW = 0u, optH = 0u, minW = 0u, minH = 0u;
	if (isDLAA) {
		optW = outW;
		optH = outH;
		minW = outW;
		minH = outH;
	} else if (pq == NVSDK_NGX_PerfQuality_Value_UltraPerformance) {
		optW = mvk_ultra_perf_dim(outW, outW);
		optH = mvk_ultra_perf_dim(outH, outH);
		minW = mvk_ultra_perf_dim(outW, optW);
		minH = mvk_ultra_perf_dim(outH, optH);
	} else {
		optW = mvk_align_even_clamped((double)outW * scale, outW);
		optH = mvk_align_even_clamped((double)outH * scale, outH);
		minW = mvk_align_even_ceil_clamped((double)outW * 0.5, optW);
		minH = mvk_align_even_ceil_clamped((double)outH * 0.5, optH);
	}
	uint32_t maxW = outW;
	uint32_t maxH = outH;

	/* NEVER overwrite read-only input "Width" / "Height". */
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_OutWidth, optW);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_OutHeight, optH);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, maxW);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, maxH);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, minW);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, minH);
	params->vtbl->SetF(params, NVSDK_NGX_Parameter_Sharpness, 0.0f);
	return NVSDK_NGX_Result_Success;
}

static NVSDK_NGX_Result MVK_MS_ABI mvk_dlss_get_stats_cb(NVSDK_NGX_Parameter* params) {
	if (!params || !params->vtbl) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	params->vtbl->SetULL(params, NVSDK_NGX_Parameter_SizeInBytes, 0ULL);
	params->vtbl->SetULL(params, NVSDK_NGX_Parameter_VRAMAllocatedBytes, 0ULL);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_OptLevel, 0u);
	params->vtbl->SetUI(params, NVSDK_NGX_Parameter_IsDevSnippetBranch, 0u);
	params->vtbl->SetUI(params, NVSDK_NGX_EParameter_OptLevel, 0u);
	params->vtbl->SetUI(params, NVSDK_NGX_EParameter_IsDevSnippetBranch, 0u);
	return NVSDK_NGX_Result_Success;
}

static void mvk_populate_default_capabilities_locked(MvkNgxParams* p) {
	int avail = mvk_ngx_is_enabled() ? 1 : 0;
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_SuperSampling_Available, avail);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, 0);
	mvk_set_ui_locked(p, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, 535u);
	mvk_set_ui_locked(p, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, 0u);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult,
	                 avail ? (int)NVSDK_NGX_Result_Success : (int)NVSDK_NGX_Result_FAIL_FeatureNotSupported);
	mvk_set_ptr_locked(p, NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback,
	                   (void*)(uintptr_t)&mvk_dlss_optimal_settings_cb);
	mvk_set_ptr_locked(p, NVSDK_NGX_Parameter_DLSSGetStatsCallback,
	                   (void*)(uintptr_t)&mvk_dlss_get_stats_cb);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, 0);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult,
	                 (int)NVSDK_NGX_Result_FAIL_FeatureNotSupported);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_FrameGeneration_Available, 0);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_FrameGeneration_FeatureInitResult,
	                 (int)NVSDK_NGX_Result_FAIL_FeatureNotSupported);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_FrameInterpolation_Available, 0);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_FrameInterpolation_FeatureInitResult,
	                 (int)NVSDK_NGX_Result_FAIL_FeatureNotSupported);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_OpticalFlow_Available, 0);
	mvk_set_i_locked(p, NVSDK_NGX_Parameter_DeepDVC_Available, 0);
}

static void mvk_free_params_object(MvkNgxParams* p) {
	if (!p) { return; }
	if (p->entries) {
		for (uint32_t i = 0u; i < p->capacity; ++i) {
			if (p->entries[i].key) {
				HeapFree(GetProcessHeap(), 0, p->entries[i].key);
			}
		}
		HeapFree(GetProcessHeap(), 0, p->entries);
	}
	HeapFree(GetProcessHeap(), 0, p);
}

static MvkNgxParams* mvk_create_unregistered_params(int isSingleton) {
	MvkNgxParams* p = (MvkNgxParams*)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(MvkNgxParams));
	if (!p) { return NULL; }
	p->base.vtbl = &g_mvkParamVtbl;
	InitializeSRWLock(&p->lock);
	p->isSingleton = isSingleton;
	mvk_populate_default_capabilities_locked(p);
	return p;
}

static MvkNgxParams* mvk_alloc_params(int isSingleton) {
	MvkNgxParams* p = mvk_create_unregistered_params(isSingleton);
	if (!p) { return NULL; }
	if (!mvk_register_owned_param(p)) {
		mvk_free_params_object(p);
		return NULL;
	}
	return p;
}

/* ==========================================================================
 * Polymorphic NVSDK_NGX_Parameter_* C Exports (16 Functions)
 * ========================================================================== */
void MVK_MS_ABI NVSDK_NGX_Parameter_SetULL(NVSDK_NGX_Parameter* InParameter, const char* InName, unsigned long long InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetULL(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetF(NVSDK_NGX_Parameter* InParameter, const char* InName, float InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetF(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetD(NVSDK_NGX_Parameter* InParameter, const char* InName, double InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetD(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetUI(NVSDK_NGX_Parameter* InParameter, const char* InName, unsigned int InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetUI(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetI(NVSDK_NGX_Parameter* InParameter, const char* InName, int InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetI(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetD3d11Resource(NVSDK_NGX_Parameter* InParameter, const char* InName, ID3D11Resource* InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetD3d11Resource(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetD3d12Resource(NVSDK_NGX_Parameter* InParameter, const char* InName, ID3D12Resource* InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetD3d12Resource(InParameter, InName, InValue); }
}
void MVK_MS_ABI NVSDK_NGX_Parameter_SetVoidPointer(NVSDK_NGX_Parameter* InParameter, const char* InName, void* InValue) {
	if (InParameter && InParameter->vtbl) { InParameter->vtbl->SetVoidPointer(InParameter, InName, InValue); }
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetULL(const NVSDK_NGX_Parameter* InParameter, const char* InName, unsigned long long* OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetULL(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetF(const NVSDK_NGX_Parameter* InParameter, const char* InName, float* OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetF(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetD(const NVSDK_NGX_Parameter* InParameter, const char* InName, double* OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetD(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetUI(const NVSDK_NGX_Parameter* InParameter, const char* InName, unsigned int* OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetUI(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetI(const NVSDK_NGX_Parameter* InParameter, const char* InName, int* OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetI(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetD3d11Resource(const NVSDK_NGX_Parameter* InParameter, const char* InName, ID3D11Resource** OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetD3d11Resource(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetD3d12Resource(const NVSDK_NGX_Parameter* InParameter, const char* InName, ID3D12Resource** OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetD3d12Resource(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_Parameter_GetVoidPointer(const NVSDK_NGX_Parameter* InParameter, const char* InName, void** OutValue) {
	return (InParameter && InParameter->vtbl) ? InParameter->vtbl->GetVoidPointer(InParameter, InName, OutValue) : NVSDK_NGX_Result_FAIL_InvalidParameter;
}

/* ==========================================================================
 * NGX Core & OTA Update Stubs (7 Exports)
 * ========================================================================== */
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_UpdateFeature(const NVSDK_NGX_Application_Identifier* ApplicationId, const NVSDK_NGX_Feature FeatureID) {
	(void)ApplicationId;
	(void)FeatureID;
	return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_OTA_UPDATES_CheckForUpdate(const NVSDK_NGX_Application_Identifier* appId, const NVSDK_NGX_Feature feat, int* outAvail) {
	(void)appId; (void)feat;
	if (outAvail) { *outAvail = 0; }
	return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_OTA_UPDATES_GetPath(wchar_t* outPath, size_t maxCount) {
	if (outPath && maxCount > 0u) { outPath[0] = L'\0'; }
	return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_OTA_UPDATES_Install(const NVSDK_NGX_Application_Identifier* appId, const NVSDK_NGX_Feature feat) {
	(void)appId; (void)feat;
	return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_OTA_UPDATES_Register(const NVSDK_NGX_Application_Identifier* appId, const wchar_t* path) {
	(void)appId; (void)path;
	return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_OTA_UPDATES_Unregister(const NVSDK_NGX_Application_Identifier* appId) {
	(void)appId;
	return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_OTA_UPDATES_Update(const NVSDK_NGX_Application_Identifier* appId, const NVSDK_NGX_Feature feat) {
	(void)appId; (void)feat;
	return NVSDK_NGX_Result_Success;
}

/* ==========================================================================
 * Multi-VkDevice Interop Context, 33-Set Pool & Race-Free Lifetime
 * ========================================================================== */
typedef void     (VKAPI_PTR *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
typedef VkResult (VKAPI_PTR *PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
typedef void     (VKAPI_PTR *PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void*);
typedef void     (VKAPI_PTR *PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
typedef void     (VKAPI_PTR *PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void*);
typedef VkResult (VKAPI_PTR *PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR *PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
typedef void     (VKAPI_PTR *PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
typedef void     (VKAPI_PTR *PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
typedef void     (VKAPI_PTR *PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
typedef void     (VKAPI_PTR *PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
typedef void     (VKAPI_PTR *PFN_vkCmdUpdateBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*);

typedef struct MvkNgxDeviceCtx {
	VkInstance                          instance;
	VkPhysicalDevice                    physicalDevice;
	VkDevice                            device;
	PFN_vkCreateBuffer                  pfnCreateBuffer;
	PFN_vkDestroyBuffer                 pfnDestroyBuffer;
	PFN_vkGetBufferMemoryRequirements   pfnGetBufferMemoryRequirements;
	PFN_vkAllocateMemory                pfnAllocateMemory;
	PFN_vkFreeMemory                    pfnFreeMemory;
	PFN_vkBindBufferMemory              pfnBindBufferMemory;
	PFN_vkMapMemory                     pfnMapMemory;
	PFN_vkUnmapMemory                   pfnUnmapMemory;
	PFN_vkCreateDescriptorSetLayout     pfnCreateDescriptorSetLayout;
	PFN_vkDestroyDescriptorSetLayout    pfnDestroyDescriptorSetLayout;
	PFN_vkCreateDescriptorPool          pfnCreateDescriptorPool;
	PFN_vkDestroyDescriptorPool         pfnDestroyDescriptorPool;
	PFN_vkAllocateDescriptorSets        pfnAllocateDescriptorSets;
	PFN_vkUpdateDescriptorSets          pfnUpdateDescriptorSets;
	PFN_vkCmdUpdateBuffer               pfnCmdUpdateBuffer;

	VkBuffer                            sentinelBuf;
	VkDeviceMemory                      sentinelMem;
	uint8_t*                            sentinelMappedPtr;
	VkDescriptorSetLayout               sentinelDSL;
	VkDescriptorPool                    sentinelPool;
	VkDescriptorSet                     stagingSets[MVK_METALFX_BANK_COUNT];
	VkDescriptorSet                     ctrlSet;
	SRWLOCK                             bankLocks[MVK_METALFX_BANK_COUNT];
	SRWLOCK                             ctrlLock;
	SRWLOCK                             lifecycleLock;
	volatile LONG                       refCount;
	uint32_t                            initRefCount;
	int                                 closing;
	int                                 initialized;
	volatile LONG                       nextBank;
	volatile LONG64                     nextSeq;
	struct MvkNgxDeviceCtx*             next;
} MvkNgxDeviceCtx;

typedef struct MvkNgxFeatureHandle {
	NVSDK_NGX_Handle        publicHandle; /* Must sit at offset 0 */
	MvkNgxDeviceCtx*        ownerCtx;
	NVSDK_NGX_Feature       featureType;
	uint32_t                createFlags;
	uint32_t                enableOutputSubrects;
	uint32_t                targetWidth;
	uint32_t                targetHeight;
	uint32_t                renderWidth;
	uint32_t                renderHeight;
	uint32_t                perfQualityValue;
	float                   sharpness;
	struct MvkNgxFeatureHandle* next;
} MvkNgxFeatureHandle;

static MvkNgxDeviceCtx*     g_deviceList    = NULL;
static MvkNgxFeatureHandle* g_featureList   = NULL;
static volatile LONG        g_nextFeatId    = 0x100;
static int                  g_vkInitialized = 0;

static void mvk_release_device_ctx(MvkNgxDeviceCtx* ctx) {
	if (!ctx) { return; }
	if (InterlockedDecrement(&ctx->refCount) == 0) {
		HeapFree(GetProcessHeap(), 0, ctx);
	}
}

static MvkNgxFeatureHandle* mvk_unlink_features_for_ctx_locked(const MvkNgxDeviceCtx* ctx) {
	MvkNgxFeatureHandle* dead = NULL;
	MvkNgxFeatureHandle** fp = &g_featureList;
	while (*fp) {
		if ((*fp)->ownerCtx == ctx) {
			MvkNgxFeatureHandle* cur = *fp;
			*fp = cur->next;
			cur->next = dead;
			dead = cur;
		} else {
			fp = &(*fp)->next;
		}
	}
	return dead;
}

/* Abandons a stale dead-device context post-unlock with ZERO vkDestroy* calls on the dead VkDevice. */
static void mvk_abandon_stale_device_ctx(MvkNgxDeviceCtx* staleCtx, MvkNgxFeatureHandle* deadFeats) {
	while (deadFeats) {
		MvkNgxFeatureHandle* next = deadFeats->next;
		HeapFree(GetProcessHeap(), 0, deadFeats);
		deadFeats = next;
	}
	if (!staleCtx) { return; }
	AcquireSRWLockExclusive(&staleCtx->lifecycleLock);
	staleCtx->closing     = 1;
	staleCtx->initialized = 0;
	ReleaseSRWLockExclusive(&staleCtx->lifecycleLock);
	mvk_release_device_ctx(staleCtx);
}

/* Validates that a proc pointer resides in a committed executable code page (rejects legacy struct args). */
static int mvk_is_executable_code_ptr(const void* ptr) {
	if ((uintptr_t)ptr < (uintptr_t)0x10000u) {
		return 0;
	}
	MEMORY_BASIC_INFORMATION mbi;
	memset(&mbi, 0, sizeof(mbi));
	if (VirtualQuery(ptr, &mbi, sizeof(mbi)) == 0u) {
		return 0;
	}
	if (mbi.State != MEM_COMMIT) {
		return 0;
	}
	const DWORD execMask = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
	if ((mbi.Protect & execMask) == 0u) {
		return 0;
	}
	if ((mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0u) {
		return 0;
	}
	return 1;
}

/*
 * Sends a 64-byte host-only control packet via dedicated Region B [8192..16384)
 * and the 33rd descriptor set ctx->ctrlSet under ctx->ctrlLock.
 * Caller must hold ctx->lifecycleLock (shared for ReleaseFeature, exclusive for Shutdown1).
 */
static void mvk_send_control_packet(MvkNgxDeviceCtx* ctx, uint32_t opcode, uint32_t featureID) {
	if (!ctx || !ctx->initialized || !ctx->sentinelMappedPtr || !ctx->pfnUpdateDescriptorSets ||
	    ctx->sentinelBuf == VK_NULL_HANDLE || ctx->ctrlSet == VK_NULL_HANDLE) {
		return;
	}
	AcquireSRWLockExclusive(&ctx->ctrlLock);

	uint64_t seq = (uint64_t)InterlockedIncrement64(&ctx->nextSeq);
	if (seq == 0ULL) { seq = (uint64_t)InterlockedIncrement64(&ctx->nextSeq); }

	MVKMetalFXControlPacket ctrl;
	memset(&ctrl, 0, sizeof(ctrl));
	ctrl.magicLo   = MVK_METALFX_MAGIC_LO;
	ctrl.magicHi   = MVK_METALFX_CTRL_MAGIC_HI;
	ctrl.version   = MVK_METALFX_WIRE_VERSION;
	ctrl.opcode    = opcode;
	ctrl.featureID = featureID;
	ctrl.flags     = 0u;
	ctrl.seq       = seq;
	ctrl.crc32c    = mvkMetalFXCRC32C(&ctrl, offsetof(MVKMetalFXControlPacket, crc32c));

	const VkDeviceSize byteOffset = (VkDeviceSize)MVK_METALFX_CTRL_REGION_OFFSET;
	memcpy(ctx->sentinelMappedPtr + byteOffset, &ctrl, sizeof(ctrl));
	MemoryBarrier();

	VkDescriptorBufferInfo bufInfo;
	bufInfo.buffer = ctx->sentinelBuf;
	bufInfo.offset = byteOffset;
	bufInfo.range  = MVK_METALFX_BANK_STRIDE;

	VkWriteDescriptorSet write;
	memset(&write, 0, sizeof(write));
	write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	write.dstSet          = ctx->ctrlSet;
	write.dstBinding      = MVK_METALFX_BINDING_UNIFORM;
	write.dstArrayElement = 0u;
	write.descriptorCount = 1u;
	write.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	write.pBufferInfo     = &bufInfo;

	ctx->pfnUpdateDescriptorSets(ctx->device, 1u, &write, 0u, NULL);
	ReleaseSRWLockExclusive(&ctx->ctrlLock);
}

/* Destroys all Vulkan handles under exclusive lifecycleLock strictly outside g_globalLock. */
static void mvk_teardown_device_ctx(MvkNgxDeviceCtx* ctx) {
	if (!ctx) { return; }
	AcquireSRWLockExclusive(&ctx->lifecycleLock);
	ctx->closing = 1;
	if (ctx->initialized && ctx->ctrlSet != VK_NULL_HANDLE) {
		mvk_send_control_packet(ctx, MVK_METALFX_OPCODE_SHUTDOWN_DEV, 0u);
	}
	ctx->initialized = 0;

	if (ctx->sentinelPool != VK_NULL_HANDLE && ctx->pfnDestroyDescriptorPool) {
		ctx->pfnDestroyDescriptorPool(ctx->device, ctx->sentinelPool, NULL);
		ctx->sentinelPool = VK_NULL_HANDLE;
	}
	ctx->ctrlSet = VK_NULL_HANDLE;
	for (uint32_t b = 0u; b < MVK_METALFX_BANK_COUNT; ++b) {
		ctx->stagingSets[b] = VK_NULL_HANDLE;
	}
	if (ctx->sentinelDSL != VK_NULL_HANDLE && ctx->pfnDestroyDescriptorSetLayout) {
		ctx->pfnDestroyDescriptorSetLayout(ctx->device, ctx->sentinelDSL, NULL);
		ctx->sentinelDSL = VK_NULL_HANDLE;
	}
	if (ctx->sentinelMappedPtr && ctx->sentinelMem != VK_NULL_HANDLE && ctx->pfnUnmapMemory) {
		ctx->pfnUnmapMemory(ctx->device, ctx->sentinelMem);
		ctx->sentinelMappedPtr = NULL;
	}
	if (ctx->sentinelBuf != VK_NULL_HANDLE && ctx->pfnDestroyBuffer) {
		ctx->pfnDestroyBuffer(ctx->device, ctx->sentinelBuf, NULL);
		ctx->sentinelBuf = VK_NULL_HANDLE;
	}
	if (ctx->sentinelMem != VK_NULL_HANDLE && ctx->pfnFreeMemory) {
		ctx->pfnFreeMemory(ctx->device, ctx->sentinelMem, NULL);
		ctx->sentinelMem = VK_NULL_HANDLE;
	}
	ReleaseSRWLockExclusive(&ctx->lifecycleLock);
	mvk_release_device_ctx(ctx);
}

static NVSDK_NGX_Result mvk_vulkan_init_common(
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	PFN_vkGetInstanceProcAddr InGIPA,
	PFN_vkGetDeviceProcAddr InGDPA)
{
	mvk_ensure_global_init();
	if (!mvk_ngx_is_enabled()) {
		return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
	}
	if (!InDevice || !InPD) {
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}

	/* Fast check if this (VkDevice, VkInstance, VkPhysicalDevice) is already initialized,
	 * or unlink any stale dead-device ABA context matching only InDevice. */
	MvkNgxDeviceCtx*     staleCtx   = NULL;
	MvkNgxFeatureHandle* staleFeats = NULL;
	EnterCriticalSection(&g_globalLock);
	for (MvkNgxDeviceCtx** pp = &g_deviceList; *pp != NULL; ) {
		MvkNgxDeviceCtx* it = *pp;
		if (it->device == InDevice) {
			if (it->instance == InInstance && it->physicalDevice == InPD) {
				it->initRefCount++;
				g_vkInitialized = 1;
				LeaveCriticalSection(&g_globalLock);
				return NVSDK_NGX_Result_Success;
			}
			*pp = it->next;
			it->next = NULL;
			staleCtx = it;
			staleFeats = mvk_unlink_features_for_ctx_locked(it);
			if (!g_deviceList) { g_vkInitialized = 0; }
			break;
		}
		pp = &(*pp)->next;
	}
	LeaveCriticalSection(&g_globalLock);
	if (staleCtx || staleFeats) {
		mvk_abandon_stale_device_ctx(staleCtx, staleFeats);
	}

	/* Reject non-executable / sentinel / legacy struct pointers and fall back to vulkan-1.dll. */
	if (!mvk_is_executable_code_ptr((const void*)(uintptr_t)InGIPA)) { InGIPA = NULL; }
	if (!mvk_is_executable_code_ptr((const void*)(uintptr_t)InGDPA)) { InGDPA = NULL; }

	PFN_vkGetPhysicalDeviceMemoryProperties pfnGetMemProps = NULL;
	if (InGIPA) {
		pfnGetMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)(uintptr_t)InGIPA(
			InInstance, "vkGetPhysicalDeviceMemoryProperties");
	}
	HMODULE hVkLoader = NULL;
	if (!pfnGetMemProps || !InGDPA) {
		hVkLoader = GetModuleHandleW(L"vulkan-1.dll");
		if (!hVkLoader) { hVkLoader = LoadLibraryW(L"vulkan-1.dll"); }
		if (hVkLoader) {
			if (!pfnGetMemProps) {
				PFN_vkGetInstanceProcAddr fallbackGIPA =
					(PFN_vkGetInstanceProcAddr)(uintptr_t)GetProcAddress(hVkLoader, "vkGetInstanceProcAddr");
				if (fallbackGIPA) {
					InGIPA = fallbackGIPA;
					pfnGetMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)(uintptr_t)InGIPA(
						InInstance, "vkGetPhysicalDeviceMemoryProperties");
				}
				if (!pfnGetMemProps) {
					pfnGetMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)(uintptr_t)GetProcAddress(
						hVkLoader, "vkGetPhysicalDeviceMemoryProperties");
				}
			}
			if (!InGDPA) {
				if (InGIPA && InInstance) {
					InGDPA = (PFN_vkGetDeviceProcAddr)(uintptr_t)InGIPA(InInstance, "vkGetDeviceProcAddr");
				}
				if (!InGDPA) {
					InGDPA = (PFN_vkGetDeviceProcAddr)(uintptr_t)GetProcAddress(hVkLoader, "vkGetDeviceProcAddr");
				}
			}
		}
	}
	if (!InGDPA && InGIPA && InInstance) {
		InGDPA = (PFN_vkGetDeviceProcAddr)(uintptr_t)InGIPA(InInstance, "vkGetDeviceProcAddr");
	}
	if (!pfnGetMemProps || !InGDPA) {
		return NVSDK_NGX_Result_FAIL_PlatformError;
	}
	if (!InGDPA(InDevice, "vkCreateBuffer")) {
		if (!hVkLoader) {
			hVkLoader = GetModuleHandleW(L"vulkan-1.dll");
			if (!hVkLoader) { hVkLoader = LoadLibraryW(L"vulkan-1.dll"); }
		}
		if (hVkLoader) {
			PFN_vkGetDeviceProcAddr fallbackGDPA =
				(PFN_vkGetDeviceProcAddr)(uintptr_t)GetProcAddress(hVkLoader, "vkGetDeviceProcAddr");
			if (fallbackGDPA) { InGDPA = fallbackGDPA; }
		}
	}

	MvkNgxDeviceCtx* ctx = (MvkNgxDeviceCtx*)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(MvkNgxDeviceCtx));
	if (!ctx) {
		return NVSDK_NGX_Result_FAIL_OutOfGPUMemory;
	}
	ctx->instance       = InInstance;
	ctx->physicalDevice = InPD;
	ctx->device         = InDevice;
	ctx->refCount       = 1;
	ctx->initRefCount   = 1u;
	ctx->closing        = 0;
	ctx->initialized    = 0;
	InitializeSRWLock(&ctx->lifecycleLock);
	InitializeSRWLock(&ctx->ctrlLock);
	for (uint32_t b = 0u; b < MVK_METALFX_BANK_COUNT; ++b) {
		InitializeSRWLock(&ctx->bankLocks[b]);
	}

	#define LOAD_DEV_FN(field, name) \
		ctx->field = (PFN_##name)(uintptr_t)InGDPA(InDevice, #name); \
		if (!ctx->field) { mvk_teardown_device_ctx(ctx); return NVSDK_NGX_Result_FAIL_PlatformError; }

	LOAD_DEV_FN(pfnCreateBuffer,                vkCreateBuffer)
	LOAD_DEV_FN(pfnDestroyBuffer,               vkDestroyBuffer)
	LOAD_DEV_FN(pfnGetBufferMemoryRequirements, vkGetBufferMemoryRequirements)
	LOAD_DEV_FN(pfnAllocateMemory,              vkAllocateMemory)
	LOAD_DEV_FN(pfnFreeMemory,                  vkFreeMemory)
	LOAD_DEV_FN(pfnBindBufferMemory,            vkBindBufferMemory)
	LOAD_DEV_FN(pfnMapMemory,                   vkMapMemory)
	LOAD_DEV_FN(pfnUnmapMemory,                 vkUnmapMemory)
	LOAD_DEV_FN(pfnCreateDescriptorSetLayout,   vkCreateDescriptorSetLayout)
	LOAD_DEV_FN(pfnDestroyDescriptorSetLayout,  vkDestroyDescriptorSetLayout)
	LOAD_DEV_FN(pfnCreateDescriptorPool,        vkCreateDescriptorPool)
	LOAD_DEV_FN(pfnDestroyDescriptorPool,       vkDestroyDescriptorPool)
	LOAD_DEV_FN(pfnAllocateDescriptorSets,      vkAllocateDescriptorSets)
	LOAD_DEV_FN(pfnUpdateDescriptorSets,        vkUpdateDescriptorSets)
	LOAD_DEV_FN(pfnCmdUpdateBuffer,             vkCmdUpdateBuffer)
	#undef LOAD_DEV_FN

	/* 1. Allocate 24 KiB HOST_VISIBLE | HOST_COHERENT sentinel UBO (Regions A/B/C). */
	VkBufferCreateInfo bci;
	memset(&bci, 0, sizeof(bci));
	bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size        = MVK_METALFX_SENTINEL_BYTES;
	bci.usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
	bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (ctx->pfnCreateBuffer(InDevice, &bci, NULL, &ctx->sentinelBuf) != VK_SUCCESS) {
		mvk_teardown_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_OutOfGPUMemory;
	}

	VkMemoryRequirements memReq;
	memset(&memReq, 0, sizeof(memReq));
	ctx->pfnGetBufferMemoryRequirements(InDevice, ctx->sentinelBuf, &memReq);

	VkPhysicalDeviceMemoryProperties memProps;
	memset(&memProps, 0, sizeof(memProps));
	pfnGetMemProps(InPD, &memProps);

	uint32_t memTypeIdx = UINT32_MAX;
	const VkFlags reqProps = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	for (uint32_t i = 0u; i < memProps.memoryTypeCount; ++i) {
		if ((memReq.memoryTypeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & reqProps) == reqProps)) {
			memTypeIdx = i;
			break;
		}
	}
	if (memTypeIdx == UINT32_MAX) {
		mvk_teardown_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_OutOfGPUMemory;
	}

	VkMemoryAllocateInfo mai;
	memset(&mai, 0, sizeof(mai));
	mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	mai.allocationSize  = (memReq.size >= MVK_METALFX_SENTINEL_BYTES) ? memReq.size : MVK_METALFX_SENTINEL_BYTES;
	mai.memoryTypeIndex = memTypeIdx;
	if (ctx->pfnAllocateMemory(InDevice, &mai, NULL, &ctx->sentinelMem) != VK_SUCCESS ||
	    ctx->pfnBindBufferMemory(InDevice, ctx->sentinelBuf, ctx->sentinelMem, 0u) != VK_SUCCESS ||
	    ctx->pfnMapMemory(InDevice, ctx->sentinelMem, 0u, MVK_METALFX_SENTINEL_BYTES, 0u, (void**)&ctx->sentinelMappedPtr) != VK_SUCCESS) {
		mvk_teardown_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_OutOfGPUMemory;
	}
	memset(ctx->sentinelMappedPtr, 0, MVK_METALFX_SENTINEL_BYTES);

	/* 2. Create magic interop descriptor set layout (bindings 0x4D564B00..0x4D564B02). */
	VkDescriptorSetLayoutBinding bindings[3];
	memset(bindings, 0, sizeof(bindings));
	bindings[0].binding         = MVK_METALFX_BINDING_UNIFORM;
	bindings[0].descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	bindings[0].descriptorCount = 1u;
	bindings[0].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;

	bindings[1].binding         = MVK_METALFX_BINDING_SAMPLED;
	bindings[1].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
	bindings[1].descriptorCount = MVK_METALFX_SLOT_COUNT;
	bindings[1].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;

	bindings[2].binding         = MVK_METALFX_BINDING_STORAGE;
	bindings[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	bindings[2].descriptorCount = MVK_METALFX_SLOT_COUNT;
	bindings[2].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;

	VkDescriptorSetLayoutCreateInfo dslci;
	memset(&dslci, 0, sizeof(dslci));
	dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	dslci.bindingCount = 3u;
	dslci.pBindings    = bindings;
	if (ctx->pfnCreateDescriptorSetLayout(InDevice, &dslci, NULL, &ctx->sentinelDSL) != VK_SUCCESS) {
		mvk_teardown_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_PlatformError;
	}

	/* 3. Create 33-set descriptor pool (32 eval sets + 1 dedicated Region B ctrlSet). */
	const uint32_t totalSets = MVK_METALFX_BANK_COUNT + 1u;
	VkDescriptorPoolSize poolSizes[3];
	poolSizes[0].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	poolSizes[0].descriptorCount = totalSets;
	poolSizes[1].type            = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
	poolSizes[1].descriptorCount = totalSets * MVK_METALFX_SLOT_COUNT;
	poolSizes[2].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	poolSizes[2].descriptorCount = totalSets * MVK_METALFX_SLOT_COUNT;

	VkDescriptorPoolCreateInfo dpci;
	memset(&dpci, 0, sizeof(dpci));
	dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dpci.maxSets       = totalSets;
	dpci.poolSizeCount = 3u;
	dpci.pPoolSizes    = poolSizes;
	if (ctx->pfnCreateDescriptorPool(InDevice, &dpci, NULL, &ctx->sentinelPool) != VK_SUCCESS) {
		mvk_teardown_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_PlatformError;
	}

	VkDescriptorSetLayout layouts[MVK_METALFX_BANK_COUNT + 1u];
	VkDescriptorSet allocSets[MVK_METALFX_BANK_COUNT + 1u];
	memset(allocSets, 0, sizeof(allocSets));
	for (uint32_t b = 0u; b < totalSets; ++b) {
		layouts[b] = ctx->sentinelDSL;
	}
	VkDescriptorSetAllocateInfo dsai;
	memset(&dsai, 0, sizeof(dsai));
	dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	dsai.descriptorPool     = ctx->sentinelPool;
	dsai.descriptorSetCount = totalSets;
	dsai.pSetLayouts        = layouts;
	if (ctx->pfnAllocateDescriptorSets(InDevice, &dsai, allocSets) != VK_SUCCESS) {
		mvk_teardown_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_PlatformError;
	}
	for (uint32_t b = 0u; b < MVK_METALFX_BANK_COUNT; ++b) {
		ctx->stagingSets[b] = allocSets[b];
	}
	ctx->ctrlSet = allocSets[MVK_METALFX_BANK_COUNT];

	/* Stamp magic header (seq = 0) into Region A bank 0 before bootstrap write so the host driver
	 * confirms sentinelBuf without matching zero-initialized non-NGX UBOs. */
	MVKMetalFXPacket bootPkt;
	memset(&bootPkt, 0, sizeof(bootPkt));
	bootPkt.magicLo = MVK_METALFX_MAGIC_LO;
	bootPkt.magicHi = MVK_METALFX_EVAL_MAGIC_HI;
	bootPkt.version = MVK_METALFX_WIRE_VERSION;
	bootPkt.seq     = 0ULL;
	memcpy(ctx->sentinelMappedPtr + MVK_METALFX_EVAL_REGION_OFFSET, &bootPkt, sizeof(bootPkt));
	MemoryBarrier();

	VkDescriptorBufferInfo initBufInfo;
	initBufInfo.buffer = ctx->sentinelBuf;
	initBufInfo.offset = MVK_METALFX_EVAL_REGION_OFFSET;
	initBufInfo.range  = MVK_METALFX_BANK_STRIDE;
	VkWriteDescriptorSet initWrite;
	memset(&initWrite, 0, sizeof(initWrite));
	initWrite.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	initWrite.dstSet          = ctx->stagingSets[0];
	initWrite.dstBinding      = MVK_METALFX_BINDING_UNIFORM;
	initWrite.descriptorCount = 1u;
	initWrite.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	initWrite.pBufferInfo     = &initBufInfo;
	ctx->pfnUpdateDescriptorSets(InDevice, 1u, &initWrite, 0u, NULL);

	/* Publish under g_globalLock; if another thread raced for the same (VkDevice, VkInstance, VkPhysicalDevice),
	 * increment its initRefCount and tear down our loser cleanly. */
	MvkNgxDeviceCtx*     raceStaleCtx   = NULL;
	MvkNgxFeatureHandle* raceStaleFeats = NULL;
	EnterCriticalSection(&g_globalLock);
	for (MvkNgxDeviceCtx** pp = &g_deviceList; *pp != NULL; ) {
		MvkNgxDeviceCtx* it = *pp;
		if (it->device == InDevice) {
			if (it->instance == InInstance && it->physicalDevice == InPD) {
				it->initRefCount++;
				g_vkInitialized = 1;
				LeaveCriticalSection(&g_globalLock);
				/* ctx->initialized remains 0, so teardown skips SHUTDOWN_DEV and destroys only duplicate handles. */
				mvk_teardown_device_ctx(ctx);
				return NVSDK_NGX_Result_Success;
			}
			*pp = it->next;
			it->next = NULL;
			raceStaleCtx = it;
			raceStaleFeats = mvk_unlink_features_for_ctx_locked(it);
			break;
		}
		pp = &(*pp)->next;
	}
	ctx->initialized = 1;
	ctx->next        = g_deviceList;
	g_deviceList     = ctx;
	g_vkInitialized  = 1;
	LeaveCriticalSection(&g_globalLock);
	if (raceStaleCtx || raceStaleFeats) {
		mvk_abandon_stale_device_ctx(raceStaleCtx, raceStaleFeats);
	}
	return NVSDK_NGX_Result_Success;
}

/* ==========================================================================
 * NVSDK_NGX_VULKAN_* Exports (22 Functions)
 * Vulkan NGX Init ABI Table
 * ========================================================================== */
NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Init(
	unsigned long long InApplicationId,
	const wchar_t* InApplicationDataPath,
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	NVSDK_NGX_Version InSDKVersion)
{
	(void)InApplicationId; (void)InApplicationDataPath; (void)InSDKVersion;
	return mvk_vulkan_init_common(InInstance, InPD, InDevice, NULL, NULL);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Init_Ext(
	unsigned long long InApplicationId,
	const wchar_t* InApplicationDataPath,
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	NVSDK_NGX_Version InSDKVersion,
	const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
	(void)InApplicationId; (void)InApplicationDataPath; (void)InSDKVersion; (void)InFeatureInfo;
	return mvk_vulkan_init_common(InInstance, InPD, InDevice, NULL, NULL);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Init_Ext2(
	unsigned long long InApplicationId,
	const wchar_t* InApplicationDataPath,
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	PFN_vkGetInstanceProcAddr InGIPA,
	PFN_vkGetDeviceProcAddr InGDPA,
	NVSDK_NGX_Version InSDKVersion,
	const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
	(void)InApplicationId; (void)InApplicationDataPath; (void)InSDKVersion; (void)InFeatureInfo;
	return mvk_vulkan_init_common(InInstance, InPD, InDevice, InGIPA, InGDPA);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Init_ProjectID(
	const char* InProjectId,
	NVSDK_NGX_EngineType InEngineType,
	const char* InEngineVersion,
	const wchar_t* InApplicationDataPath,
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	NVSDK_NGX_Version InSDKVersion,
	const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
	(void)InProjectId; (void)InEngineType; (void)InEngineVersion; (void)InApplicationDataPath;
	(void)InSDKVersion; (void)InFeatureInfo;
	return mvk_vulkan_init_common(InInstance, InPD, InDevice, NULL, NULL);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Init_ProjectID_Ext(
	const char* InProjectId,
	NVSDK_NGX_EngineType InEngineType,
	const char* InEngineVersion,
	const wchar_t* InApplicationDataPath,
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	PFN_vkGetInstanceProcAddr InGIPA,
	PFN_vkGetDeviceProcAddr InGDPA,
	NVSDK_NGX_Version InSDKVersion,
	const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
	(void)InProjectId; (void)InEngineType; (void)InEngineVersion; (void)InApplicationDataPath;
	(void)InSDKVersion; (void)InFeatureInfo;
	return mvk_vulkan_init_common(InInstance, InPD, InDevice, InGIPA, InGDPA);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Init_with_ProjectID(
	const char* InProjectId,
	NVSDK_NGX_EngineType InEngineType,
	const char* InEngineVersion,
	const wchar_t* InApplicationDataPath,
	VkInstance InInstance,
	VkPhysicalDevice InPD,
	VkDevice InDevice,
	PFN_vkGetInstanceProcAddr InGIPA,
	PFN_vkGetDeviceProcAddr InGDPA,
	const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo,
	NVSDK_NGX_Version InSDKVersion)
{
	(void)InProjectId; (void)InEngineType; (void)InEngineVersion; (void)InApplicationDataPath;
	(void)InFeatureInfo; (void)InSDKVersion;
	return mvk_vulkan_init_common(InInstance, InPD, InDevice, InGIPA, InGDPA);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Shutdown1(VkDevice InDevice) {
	mvk_ensure_global_init();

	MvkNgxDeviceCtx*     deadCtxs       = NULL;
	MvkNgxFeatureHandle* deadFeats      = NULL;
	MvkNgxParams*        resetSingleton = NULL;

	EnterCriticalSection(&g_globalLock);
	if (!InDevice) {
		deadCtxs     = g_deviceList;
		g_deviceList = NULL;
	} else {
		MvkNgxDeviceCtx** pp = &g_deviceList;
		while (*pp) {
			if ((*pp)->device == InDevice) {
				if ((*pp)->initRefCount > 1u) {
					(*pp)->initRefCount--;
					LeaveCriticalSection(&g_globalLock);
					return NVSDK_NGX_Result_Success;
				}
				MvkNgxDeviceCtx* dead = *pp;
				*pp        = dead->next;
				dead->next = deadCtxs;
				deadCtxs   = dead;
				break;
			}
			pp = &(*pp)->next;
		}
	}

	/* Unlink any orphaned feature handles belonging to the detached device contexts. */
	for (MvkNgxDeviceCtx* c = deadCtxs; c != NULL; c = c->next) {
		MvkNgxFeatureHandle* cFeats = mvk_unlink_features_for_ctx_locked(c);
		while (cFeats) {
			MvkNgxFeatureHandle* next = cFeats->next;
			cFeats->next = deadFeats;
			deadFeats    = cFeats;
			cFeats       = next;
		}
	}

	if (!g_deviceList) {
		g_vkInitialized = 0;
		/* Keep g_singletonParam allocated to avoid UAF on retained pointers; reset post-unlock. */
		resetSingleton  = g_singletonParam;
	}
	LeaveCriticalSection(&g_globalLock);

	if (resetSingleton) {
		mvk_vtbl_Reset(&resetSingleton->base);
	}
	while (deadFeats) {
		MvkNgxFeatureHandle* next = deadFeats->next;
		HeapFree(GetProcessHeap(), 0, deadFeats);
		deadFeats = next;
	}
	while (deadCtxs) {
		MvkNgxDeviceCtx* next = deadCtxs->next;
		deadCtxs->next = NULL;
		mvk_teardown_device_ctx(deadCtxs);
		deadCtxs = next;
	}
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_Shutdown(void) {
	return NVSDK_NGX_VULKAN_Shutdown1(NULL);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_AllocateParameters(NVSDK_NGX_Parameter** OutParameters) {
	if (!OutParameters) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	MvkNgxParams* p = mvk_alloc_params(0);
	if (!p) { return NVSDK_NGX_Result_FAIL_OutOfGPUMemory; }
	*OutParameters = &p->base;
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_GetCapabilityParameters(NVSDK_NGX_Parameter** OutParameters) {
	return NVSDK_NGX_VULKAN_AllocateParameters(OutParameters);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_GetParameters(NVSDK_NGX_Parameter** OutParameters) {
	if (!OutParameters) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	mvk_ensure_global_init();

	EnterCriticalSection(&g_globalLock);
	MvkNgxParams* existing = g_singletonParam;
	LeaveCriticalSection(&g_globalLock);
	if (existing) {
		*OutParameters = &existing->base;
		return NVSDK_NGX_Result_Success;
	}

	MvkNgxParams* fresh = mvk_create_unregistered_params(1);
	if (!fresh) { return NVSDK_NGX_Result_FAIL_OutOfGPUMemory; }

	MvkNgxParams* chosen = NULL;
	EnterCriticalSection(&g_globalLock);
	if (g_singletonParam) {
		chosen = g_singletonParam;
	} else if (mvk_register_owned_param_locked(fresh)) {
		g_singletonParam = fresh;
		chosen = fresh;
		fresh = NULL;
	}
	LeaveCriticalSection(&g_globalLock);

	if (fresh) {
		mvk_free_params_object(fresh);
	}
	if (!chosen) {
		return NVSDK_NGX_Result_FAIL_OutOfGPUMemory;
	}
	*OutParameters = &chosen->base;
	return NVSDK_NGX_Result_Success;
}

static NVSDK_NGX_Result mvk_forward_sibling_destroy_param(int apiKind, NVSDK_NGX_Parameter* InParameters) {
	if (apiKind == 12) {
		static void* volatile s_cachedD12Destroy = NULL;
		void* fn = mvk_resolve_cached_d3d_proc(&s_cachedD12Destroy, "NVSDK_NGX_D3D12_DestroyParameters");
		if (fn) {
			return ((NVSDK_NGX_Result (MVK_MS_ABI *)(NVSDK_NGX_Parameter*))(uintptr_t)fn)(InParameters);
		}
	} else if (apiKind == 11) {
		static void* volatile s_cachedD11Destroy = NULL;
		void* fn = mvk_resolve_cached_d3d_proc(&s_cachedD11Destroy, "NVSDK_NGX_D3D11_DestroyParameters");
		if (fn) {
			return ((NVSDK_NGX_Result (MVK_MS_ABI *)(NVSDK_NGX_Parameter*))(uintptr_t)fn)(InParameters);
		}
	}
	return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
}

/* Strict ownership-checked DestroyParameters shared by VULKAN, D3D12, and D3D11 exports:
 * never forwards unknown, double-freed, or post-shutdown pointers across DLL boundaries. */
static NVSDK_NGX_Result mvk_destroy_parameters_common(NVSDK_NGX_Parameter* InParameters) {
	if (!InParameters) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	int isSingleton = 0;
	if (mvk_unregister_owned_param(InParameters, &isSingleton)) {
		if (!isSingleton) {
			mvk_free_params_object((MvkNgxParams*)InParameters);
		}
		return NVSDK_NGX_Result_Success;
	}
	int apiKind = 0;
	if (mvk_unregister_foreign_param(InParameters, &apiKind, &isSingleton)) {
		if (isSingleton) {
			return NVSDK_NGX_Result_Success;
		}
		return mvk_forward_sibling_destroy_param(apiKind, InParameters);
	}
	return NVSDK_NGX_Result_FAIL_InvalidParameter;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_DestroyParameters(NVSDK_NGX_Parameter* InParameters) {
	return mvk_destroy_parameters_common(InParameters);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_GetScratchBufferSize(
	NVSDK_NGX_Feature InFeatureId,
	const NVSDK_NGX_Parameter* InParameters,
	size_t* OutSizeInBytes)
{
	(void)InParameters;
	if (!OutSizeInBytes) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	*OutSizeInBytes = 0u;
	if (InFeatureId != NVSDK_NGX_Feature_SuperSampling || !mvk_ngx_is_enabled()) {
		return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
	}
	return NVSDK_NGX_Result_Success;
}

/* Single-lookup uint32 helper (GetUI already coerces MVK_VAL_I -> (unsigned int)e->v.i). */
static int mvk_param_get_u32_any(const NVSDK_NGX_Parameter* p, const char* k1, const char* k2, uint32_t* out) {
	unsigned int v = 0u;
	if (k1 && p->vtbl->GetUI(p, k1, &v) == NVSDK_NGX_Result_Success) { *out = v; return 1; }
	if (k2 && p->vtbl->GetUI(p, k2, &v) == NVSDK_NGX_Result_Success) { *out = v; return 1; }
	return 0;
}

static int mvk_param_get_f32_any(const NVSDK_NGX_Parameter* p, const char* k1, const char* k2, float* out) {
	float v = 0.0f;
	if (k1 && p->vtbl->GetF(p, k1, &v) == NVSDK_NGX_Result_Success && isfinite(v)) { *out = v; return 1; }
	if (k2 && p->vtbl->GetF(p, k2, &v) == NVSDK_NGX_Result_Success && isfinite(v)) { *out = v; return 1; }
	return 0;
}

static NVSDK_NGX_Resource_VK* mvk_param_get_vk_res(const NVSDK_NGX_Parameter* p, const char* k1, const char* k2) {
	void* ptr = NULL;
	if (k1 && p->vtbl->GetVoidPointer(p, k1, &ptr) == NVSDK_NGX_Result_Success) {
		/* Explicit NULL on canonical key k1 clears the resource; do not fall through to stale alias k2. */
		return (NVSDK_NGX_Resource_VK*)ptr;
	}
	if (k2 && p->vtbl->GetVoidPointer(p, k2, &ptr) == NVSDK_NGX_Result_Success) {
		return (NVSDK_NGX_Resource_VK*)ptr;
	}
	return NULL;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_CreateFeature1(
	VkDevice InDevice,
	VkCommandBuffer InCmdBuffer,
	NVSDK_NGX_Feature InFeatureID,
	NVSDK_NGX_Parameter* InParameters,
	NVSDK_NGX_Handle** OutHandle)
{
	(void)InCmdBuffer;
	if (!InParameters || !InParameters->vtbl || !OutHandle) {
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}
	if (InFeatureID != NVSDK_NGX_Feature_SuperSampling || !mvk_ngx_is_enabled()) {
		return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
	}

	uint32_t renderW = 0u, renderH = 0u, outW = 0u, outH = 0u;
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_Width,
	                      NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, &renderW);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_Height,
	                      NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, &renderH);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_OutWidth,
	                      "DLSS.Output.Subrect.Dimensions.Width", &outW);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_OutHeight,
	                      "DLSS.Output.Subrect.Dimensions.Height", &outH);
	if (renderW == 0u || renderH == 0u || outW == 0u || outH == 0u ||
	    renderW > 65536u || renderH > 65536u || outW > 65536u || outH > 65536u) {
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}

	uint32_t createFlags = 0u, enableOutSubrects = 0u;
	uint32_t pq = (uint32_t)NVSDK_NGX_PerfQuality_Value_Balanced;
	float sharpness = 0.0f;
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags,
	                      "Feature.Create.Flags", &createFlags);
	createFlags &= ~NVSDK_NGX_DLSS_Feature_Flags_IsInvalid;
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects,
	                      NULL, &enableOutSubrects);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_PerfQualityValue, NULL, &pq);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_Sharpness, NULL, &sharpness);
	if (!isfinite(sharpness)) { sharpness = 0.0f; }

	mvk_ensure_global_init();
	EnterCriticalSection(&g_globalLock);
	MvkNgxDeviceCtx* ctx = NULL;
	if (InDevice) {
		for (MvkNgxDeviceCtx* it = g_deviceList; it != NULL; it = it->next) {
			if (it->device == InDevice) { ctx = it; break; }
		}
	} else if (g_deviceList && !g_deviceList->next) {
		ctx = g_deviceList;
	} else if (g_deviceList && g_deviceList->next) {
		/* Multiple live VkDevices require explicit CreateFeature1 disambiguation. */
		LeaveCriticalSection(&g_globalLock);
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}
	if (!g_vkInitialized || !ctx) {
		LeaveCriticalSection(&g_globalLock);
		return NVSDK_NGX_Result_FAIL_NotInitialized;
	}

	MvkNgxFeatureHandle* fh = (MvkNgxFeatureHandle*)HeapAlloc(
		GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(MvkNgxFeatureHandle));
	if (!fh) {
		LeaveCriticalSection(&g_globalLock);
		return NVSDK_NGX_Result_FAIL_OutOfGPUMemory;
	}
	uint32_t id = (uint32_t)InterlockedIncrement(&g_nextFeatId);
	if (id == 0u) { id = (uint32_t)InterlockedIncrement(&g_nextFeatId); }
	fh->publicHandle.Id      = id;
	fh->ownerCtx             = ctx;
	fh->featureType          = InFeatureID;
	fh->createFlags          = createFlags;
	fh->enableOutputSubrects = (enableOutSubrects != 0u) ? 1u : 0u;
	fh->targetWidth          = outW;
	fh->targetHeight         = outH;
	fh->renderWidth          = renderW;
	fh->renderHeight         = renderH;
	fh->perfQualityValue     = pq;
	fh->sharpness            = sharpness;
	fh->next                 = g_featureList;
	g_featureList            = fh;
	*OutHandle               = &fh->publicHandle;
	LeaveCriticalSection(&g_globalLock);
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_CreateFeature(
	VkCommandBuffer InCmdBuffer,
	NVSDK_NGX_Feature InFeatureID,
	NVSDK_NGX_Parameter* InParameters,
	NVSDK_NGX_Handle** OutHandle)
{
	return NVSDK_NGX_VULKAN_CreateFeature1(NULL, InCmdBuffer, InFeatureID, InParameters, OutHandle);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_ReleaseFeature(NVSDK_NGX_Handle* InHandle) {
	if (!InHandle) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	mvk_ensure_global_init();

	EnterCriticalSection(&g_globalLock);
	MvkNgxFeatureHandle** pp = &g_featureList;
	MvkNgxFeatureHandle* found = NULL;
	while (*pp) {
		if (&(*pp)->publicHandle == InHandle || (*pp)->publicHandle.Id == InHandle->Id) {
			found = *pp;
			*pp = found->next;
			break;
		}
		pp = &(*pp)->next;
	}
	MvkNgxDeviceCtx* ctx = found ? found->ownerCtx : NULL;
	uint32_t featId = found ? found->publicHandle.Id : 0u;
	if (ctx) {
		InterlockedIncrement(&ctx->refCount);
	}
	LeaveCriticalSection(&g_globalLock);

	if (!found) {
		return NVSDK_NGX_Result_FAIL_FeatureNotFound;
	}
	HeapFree(GetProcessHeap(), 0, found);

	if (!ctx) {
		return NVSDK_NGX_Result_FAIL_NotInitialized;
	}

	AcquireSRWLockShared(&ctx->lifecycleLock);
	if (ctx->closing || !ctx->initialized) {
		ReleaseSRWLockShared(&ctx->lifecycleLock);
		mvk_release_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_NotInitialized;
	}
	mvk_send_control_packet(ctx, MVK_METALFX_OPCODE_RELEASE_FEAT, featId);
	ReleaseSRWLockShared(&ctx->lifecycleLock);
	mvk_release_device_ctx(ctx);
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_EvaluateFeature_C(
	VkCommandBuffer InCmdBuffer,
	const NVSDK_NGX_Handle* InFeatureHandle,
	const NVSDK_NGX_Parameter* InParameters,
	PFN_NVSDK_NGX_ProgressCallback_C InCallback)
{
	if (!InCmdBuffer || !InFeatureHandle || !InParameters || !InParameters->vtbl) {
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}
	mvk_ensure_global_init();

	EnterCriticalSection(&g_globalLock);
	MvkNgxFeatureHandle* fh = NULL;
	for (MvkNgxFeatureHandle* it = g_featureList; it != NULL; it = it->next) {
		if (&it->publicHandle == InFeatureHandle || it->publicHandle.Id == InFeatureHandle->Id) {
			fh = it;
			break;
		}
	}
	if (!fh || !fh->ownerCtx) {
		LeaveCriticalSection(&g_globalLock);
		return NVSDK_NGX_Result_FAIL_FeatureNotFound;
	}
	MvkNgxDeviceCtx* ctx = fh->ownerCtx;
	InterlockedIncrement(&ctx->refCount);
	uint32_t featId              = fh->publicHandle.Id;
	uint32_t createFlags         = fh->createFlags;
	uint32_t defEnableOutSubrect = fh->enableOutputSubrects;
	uint32_t defRenderW          = fh->renderWidth;
	uint32_t defRenderH          = fh->renderHeight;
	uint32_t outW                = fh->targetWidth;
	uint32_t outH                = fh->targetHeight;
	uint32_t pq                  = fh->perfQualityValue;
	float    sharpness           = fh->sharpness;
	LeaveCriticalSection(&g_globalLock);

	NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;

	const NVSDK_NGX_Resource_VK* resColor    = mvk_param_get_vk_res(InParameters, NVSDK_NGX_Parameter_Color, "DLSS.Input.Color");
	const NVSDK_NGX_Resource_VK* resOutput   = mvk_param_get_vk_res(InParameters, NVSDK_NGX_Parameter_Output, "DLSS.Output");
	const NVSDK_NGX_Resource_VK* resDepth    = mvk_param_get_vk_res(InParameters, NVSDK_NGX_Parameter_Depth, "DLSS.Input.Depth");
	const NVSDK_NGX_Resource_VK* resMotion   = mvk_param_get_vk_res(InParameters, NVSDK_NGX_Parameter_MotionVectors, "DLSS.Input.MV");
	const NVSDK_NGX_Resource_VK* resExposure = mvk_param_get_vk_res(InParameters, NVSDK_NGX_Parameter_ExposureTexture, "DLSS.Input.Exposure");
	const NVSDK_NGX_Resource_VK* resReactive = mvk_param_get_vk_res(InParameters,
	                                                                NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask,
	                                                                "BiasCurrentColorMask");
	uint32_t biasActive = 1u;
	if (mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Active, NULL, &biasActive) &&
	    biasActive == 0u) {
		resReactive = NULL;
	}
	if (resReactive && (resReactive->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW ||
	                    !resReactive->Resource.ImageViewInfo.ImageView ||
	                    (resReactive->Resource.ImageViewInfo.Width == 1u &&
	                     resReactive->Resource.ImageViewInfo.Height == 1u))) {
		resReactive = NULL;
	}
	const NVSDK_NGX_Resource_VK* resTransp = mvk_param_get_vk_res(InParameters, NVSDK_NGX_Parameter_TransparencyMask, NULL);
	if (resTransp && (resTransp->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW ||
	                  !resTransp->Resource.ImageViewInfo.ImageView)) {
		resTransp = NULL;
	}

	if (!resColor || !resOutput || !resDepth || !resMotion) {
		res = NVSDK_NGX_Result_FAIL_MissingInput;
		goto cleanup_ctx;
	}
	if (resColor->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW || !resColor->Resource.ImageViewInfo.ImageView ||
	    resOutput->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW || !resOutput->Resource.ImageViewInfo.ImageView ||
	    resDepth->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW || !resDepth->Resource.ImageViewInfo.ImageView ||
	    resMotion->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW || !resMotion->Resource.ImageViewInfo.ImageView) {
		res = NVSDK_NGX_Result_FAIL_InvalidParameter;
		goto cleanup_ctx;
	}

	uint32_t colorOffX = 0u, colorOffY = 0u;
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, NULL, &colorOffX);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, NULL, &colorOffY);

	uint32_t renderW = defRenderW;
	uint32_t renderH = defRenderH;
	uint32_t qW = 0u, qH = 0u;
	if (mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, NULL, &qW)) {
		if (qW > 65536u) { res = NVSDK_NGX_Result_FAIL_InvalidParameter; goto cleanup_ctx; }
		if (qW > 0u) { renderW = qW; }
	}
	if (mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, NULL, &qH)) {
		if (qH > 65536u) { res = NVSDK_NGX_Result_FAIL_InvalidParameter; goto cleanup_ctx; }
		if (qH > 0u) { renderH = qH; }
	}
	if (qW == 0u && resColor->Resource.ImageViewInfo.Width > colorOffX &&
	    renderW > resColor->Resource.ImageViewInfo.Width - colorOffX) {
		renderW = resColor->Resource.ImageViewInfo.Width - colorOffX;
	}
	if (qH == 0u && resColor->Resource.ImageViewInfo.Height > colorOffY &&
	    renderH > resColor->Resource.ImageViewInfo.Height - colorOffY) {
		renderH = resColor->Resource.ImageViewInfo.Height - colorOffY;
	}
	if (renderW == 0u || renderH == 0u || outW == 0u || outH == 0u ||
	    renderW > 65536u || renderH > 65536u || outW > 65536u || outH > 65536u) {
		res = NVSDK_NGX_Result_FAIL_InvalidParameter;
		goto cleanup_ctx;
	}

	float jitterX = 0.0f, jitterY = 0.0f, mvScaleX = 1.0f, mvScaleY = 1.0f;
	float preExposure = 1.0f, exposureScale = 1.0f;
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_Jitter_Offset_X, "DLSS.Jitter.Offset.X", &jitterX);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_Jitter_Offset_Y, "DLSS.Jitter.Offset.Y", &jitterY);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_MV_Scale_X, "DLSS.MV.Scale.X", &mvScaleX);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_MV_Scale_Y, "DLSS.MV.Scale.Y", &mvScaleY);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Pre_Exposure, "PreExposure", &preExposure);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, "ExposureScale", &exposureScale);
	mvk_param_get_f32_any(InParameters, NVSDK_NGX_Parameter_Sharpness, NULL, &sharpness);

	uint32_t resetVal = 0u, evalOutSubrects = 0u;
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_Reset, "DLSS.Reset", &resetVal);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects, NULL, &evalOutSubrects);

	MVKMetalFXPacket pkt;
	memset(&pkt, 0, sizeof(pkt));
	pkt.magicLo            = MVK_METALFX_MAGIC_LO;
	pkt.magicHi            = MVK_METALFX_EVAL_MAGIC_HI;
	pkt.version            = MVK_METALFX_WIRE_VERSION;
	pkt.opcode             = MVK_METALFX_OPCODE_EVAL_TEMPORAL;
	pkt.featureID          = featId;
	pkt.featureCreateFlags = createFlags;
	pkt.renderWidth        = renderW;
	pkt.renderHeight       = renderH;
	pkt.outputWidth        = outW;
	pkt.outputHeight       = outH;
	pkt.jitterOffsetX      = isfinite(jitterX) ? jitterX : 0.0f;
	pkt.jitterOffsetY      = isfinite(jitterY) ? jitterY : 0.0f;
	pkt.mvScaleX           = (isfinite(mvScaleX) && mvScaleX != 0.0f) ? mvScaleX : 1.0f;
	pkt.mvScaleY           = (isfinite(mvScaleY) && mvScaleY != 0.0f) ? mvScaleY : 1.0f;
	pkt.preExposure        = (isfinite(preExposure) && preExposure > 0.0f) ? preExposure : 1.0f;
	pkt.exposureScale      = (isfinite(exposureScale) && exposureScale > 0.0f) ? exposureScale : 1.0f;
	pkt.sharpness          = isfinite(sharpness) ? sharpness : 0.0f;
	pkt.perfQualityValue   = pq;

	if (resetVal) { pkt.packetFlags |= MVK_METALFX_PKT_FLAG_RESET; }
	if (renderW != defRenderW || renderH != defRenderH) {
		pkt.packetFlags |= MVK_METALFX_PKT_FLAG_DYNAMIC_RESOLUTION;
	}

	pkt.colorOffsetX = colorOffX;
	pkt.colorOffsetY = colorOffY;
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, NULL, &pkt.depthOffsetX);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, NULL, &pkt.depthOffsetY);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_MV_Subrect_Base_X, NULL, &pkt.mvOffsetX);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_MV_Subrect_Base_Y, NULL, &pkt.mvOffsetY);
	if (resReactive != NULL) {
		mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Subrect_Base_X,
		                      NULL, &pkt.reactiveOffsetX);
		mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Subrect_Base_Y,
		                      NULL, &pkt.reactiveOffsetY);
		if (resTransp != NULL) {
			uint32_t transpOffX = 0u, transpOffY = 0u;
			mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Translucency_Subrect_Base_X,
			                      NULL, &transpOffX);
			mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Translucency_Subrect_Base_Y,
			                      NULL, &transpOffY);
			/* Wire v1 carries one reactiveOffset pair; only combine SLOT_TRANSPARENCY with
			 * resReactive when transparency uses zero subrect offset. */
			if ((transpOffX | transpOffY) != 0u) {
				resTransp = NULL;
			}
		}
	} else if (resTransp != NULL) {
		mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Translucency_Subrect_Base_X,
		                      NULL, &pkt.reactiveOffsetX);
		mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Input_Translucency_Subrect_Base_Y,
		                      NULL, &pkt.reactiveOffsetY);
	}
	/* Always read Output.Subrect.Base.{X,Y}; set flag if create/eval enabled it or offset is non-zero. */
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, NULL, &pkt.outputOffsetX);
	mvk_param_get_u32_any(InParameters, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, NULL, &pkt.outputOffsetY);
	if (defEnableOutSubrect || evalOutSubrects || (pkt.outputOffsetX | pkt.outputOffsetY) != 0u) {
		pkt.packetFlags |= MVK_METALFX_PKT_FLAG_OUTPUT_SUBRECTS;
	}

	const NVSDK_NGX_Resource_VK* slotRes[MVK_METALFX_SLOT_COUNT] = {
		resColor, resOutput, resDepth, resMotion, resExposure, resReactive, resTransp, NULL
	};

	VkDescriptorImageInfo imgInfos[MVK_METALFX_SLOT_COUNT];
	VkWriteDescriptorSet writes[1 + MVK_METALFX_SLOT_COUNT];
	uint32_t writeCount = 0u;

	AcquireSRWLockShared(&ctx->lifecycleLock);
	if (ctx->closing || !ctx->initialized) {
		ReleaseSRWLockShared(&ctx->lifecycleLock);
		mvk_release_device_ctx(ctx);
		return NVSDK_NGX_Result_FAIL_NotInitialized;
	}

	uint32_t bank = ((uint32_t)InterlockedIncrement(&ctx->nextBank)) & (MVK_METALFX_BANK_COUNT - 1u);
	AcquireSRWLockExclusive(&ctx->bankLocks[bank]);

	uint64_t seq = (uint64_t)InterlockedIncrement64(&ctx->nextSeq);
	if (seq == 0ULL) { seq = (uint64_t)InterlockedIncrement64(&ctx->nextSeq); }
	pkt.bankIndex = bank;
	pkt.seq       = seq;

	/* Emit SAMPLED_IMAGE / STORAGE_IMAGE writes FIRST so even split-write layers stage all images
	 * before the MVK_METALFX_BINDING_UNIFORM commit write below. */
	for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
		const NVSDK_NGX_Resource_VK* r = slotRes[s];
		if (!r) { continue; }
		if (r->Type == NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER) {
			pkt.slots[s].present = MVK_METALFX_SLOT_PRESENT_BUFFER;
			if (s == MVK_METALFX_SLOT_EXPOSURE) {
				pkt.packetFlags |= MVK_METALFX_PKT_FLAG_EXPOSURE_BUFFER;
			}
			continue;
		}
		if (!r->Resource.ImageViewInfo.ImageView) { continue; }
		const uint32_t baseLayer = r->Resource.ImageViewInfo.SubresourceRange.baseArrayLayer;
		const uint32_t baseMip   = r->Resource.ImageViewInfo.SubresourceRange.baseMipLevel;
		pkt.slots[s].baseLayer = (baseLayer > 0xFFFFu) ? 0xFFFFu : (uint16_t)baseLayer;
		pkt.slots[s].baseMip   = (baseMip > 0xFFu) ? 0xFFu : (uint8_t)baseMip;
		pkt.slots[s].present   = MVK_METALFX_SLOT_PRESENT_IMAGE | (r->ReadWrite ? MVK_METALFX_SLOT_PRESENT_RW : 0u);

		/* VUID-VkWriteDescriptorSet-descriptorType-00339/00336: only bind STORAGE_IMAGE when output is ReadWrite. */
		const int isStorage = (s == MVK_METALFX_SLOT_OUTPUT) && (r->ReadWrite != 0);
		imgInfos[s].sampler     = VK_NULL_HANDLE;
		imgInfos[s].imageView   = r->Resource.ImageViewInfo.ImageView;
		imgInfos[s].imageLayout = isStorage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		memset(&writes[writeCount], 0, sizeof(VkWriteDescriptorSet));
		writes[writeCount].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[writeCount].dstSet          = ctx->stagingSets[bank];
		writes[writeCount].dstBinding      = isStorage ? MVK_METALFX_BINDING_STORAGE : MVK_METALFX_BINDING_SAMPLED;
		writes[writeCount].dstArrayElement = s;
		writes[writeCount].descriptorCount = 1u;
		writes[writeCount].descriptorType  = isStorage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		writes[writeCount].pImageInfo      = &imgInfos[s];
		writeCount++;
	}

	/* Uniform buffer descriptor commit write LAST (carries bankIndex + 64-bit seq in Region A). */
	VkDeviceSize bankByteOff = (VkDeviceSize)MVK_METALFX_EVAL_REGION_OFFSET + (VkDeviceSize)bank * MVK_METALFX_BANK_STRIDE;
	VkDescriptorBufferInfo uboInfo;
	uboInfo.buffer = ctx->sentinelBuf;
	uboInfo.offset = bankByteOff;
	uboInfo.range  = MVK_METALFX_BANK_STRIDE;

	memset(&writes[writeCount], 0, sizeof(VkWriteDescriptorSet));
	writes[writeCount].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[writeCount].dstSet          = ctx->stagingSets[bank];
	writes[writeCount].dstBinding      = MVK_METALFX_BINDING_UNIFORM;
	writes[writeCount].dstArrayElement = 0u;
	writes[writeCount].descriptorCount = 1u;
	writes[writeCount].descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	writes[writeCount].pBufferInfo     = &uboInfo;
	writeCount++;

	pkt.crc32c = mvkMetalFXCRC32C(&pkt, offsetof(MVKMetalFXPacket, crc32c));

	/* Stamp packet into Region A bank before vkUpdateDescriptorSets; record Region C vkCmdUpdateBuffer. */
	memcpy(ctx->sentinelMappedPtr + bankByteOff, &pkt, sizeof(pkt));
	MemoryBarrier();

	const VkDeviceSize cmdDstOffset = (VkDeviceSize)MVK_METALFX_CMD_REGION_OFFSET + (VkDeviceSize)bank * MVK_METALFX_BANK_STRIDE;
	ctx->pfnUpdateDescriptorSets(ctx->device, writeCount, writes, 0u, NULL);
	ctx->pfnCmdUpdateBuffer(InCmdBuffer, ctx->sentinelBuf, cmdDstOffset, sizeof(MVKMetalFXPacket), &pkt);

	ReleaseSRWLockExclusive(&ctx->bankLocks[bank]);
	ReleaseSRWLockShared(&ctx->lifecycleLock);
	mvk_release_device_ctx(ctx);

	/* Invoke InCallback strictly AFTER releasing ALL locks, with a 4-byte zeroed local. */
	if (InCallback) {
		union {
			uint32_t u32;
			bool     b;
		} cancel;
		cancel.u32 = 0u;
		InCallback(1.0f, &cancel.b);
	}
	return NVSDK_NGX_Result_Success;

cleanup_ctx:
	mvk_release_device_ctx(ctx);
	return res;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_EvaluateFeature(
	VkCommandBuffer InCmdBuffer,
	const NVSDK_NGX_Handle* InFeatureHandle,
	const NVSDK_NGX_Parameter* InParameters,
	void* InCallback)
{
	/*
	 * Official nvsdk_ngx_defs.h defines unsuffixed PFN_NVSDK_NGX_ProgressCallback as
	 * void (NVSDK_CONV *)(float, bool&) (C++ fn ptr, ABI-identical to _C's (float, bool*)
	 * on x64 ms_abi). Because DLSS SuperSampling never emits progress callbacks, ignore
	 * InCallback and forward NULL to NVSDK_NGX_VULKAN_EvaluateFeature_C.
	 */
	(void)InCallback;
	return NVSDK_NGX_VULKAN_EvaluateFeature_C(InCmdBuffer, InFeatureHandle, InParameters, NULL);
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_GetFeatureRequirements(
	VkInstance VulkanInstance,
	VkPhysicalDevice PhysicalDevice,
	const NVSDK_NGX_FeatureDiscoveryInfo* FeatureDiscoveryInfo,
	NVSDK_NGX_FeatureRequirement* OutSupported)
{
	(void)VulkanInstance; (void)PhysicalDevice;
	if (!FeatureDiscoveryInfo || !OutSupported) {
		return NVSDK_NGX_Result_FAIL_InvalidParameter;
	}
	memset(OutSupported, 0, sizeof(*OutSupported));
	static const char kMinOS[] = "10.0.19041";
	memcpy(OutSupported->MinOSVersion, kMinOS, sizeof(kMinOS));
	OutSupported->MinHWArchitecture = 0u;
	if (FeatureDiscoveryInfo->FeatureID == NVSDK_NGX_Feature_SuperSampling) {
		OutSupported->FeatureSupported = mvk_ngx_is_enabled()
			? NVSDK_NGX_FeatureSupportResult_Supported
			: NVSDK_NGX_FeatureSupportResult_AdapterUnsupported;
	} else {
		OutSupported->FeatureSupported = NVSDK_NGX_FeatureSupportResult_NotImplemented;
	}
	/* Official NGX contract: query succeeds and reports status via FeatureSupported bitmask. */
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(
	const NVSDK_NGX_FeatureDiscoveryInfo* FeatureDiscoveryInfo,
	uint32_t* OutExtensionCount,
	VkExtensionProperties** OutExtensionProperties)
{
	(void)FeatureDiscoveryInfo;
	if (!OutExtensionCount) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	*OutExtensionCount = 0u;
	if (OutExtensionProperties) { *OutExtensionProperties = NULL; }
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
	VkInstance Instance,
	VkPhysicalDevice PhysicalDevice,
	const NVSDK_NGX_FeatureDiscoveryInfo* FeatureDiscoveryInfo,
	uint32_t* OutExtensionCount,
	VkExtensionProperties** OutExtensionProperties)
{
	(void)Instance; (void)PhysicalDevice; (void)FeatureDiscoveryInfo;
	if (!OutExtensionCount) { return NVSDK_NGX_Result_FAIL_InvalidParameter; }
	*OutExtensionCount = 0u;
	if (OutExtensionProperties) { *OutExtensionProperties = NULL; }
	return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_VULKAN_RequiredExtensions(
	unsigned int* OutInstanceExtCount,
	const char*** OutInstanceExts,
	unsigned int* OutDeviceExtCount,
	const char*** OutDeviceExts)
{
	static const char* s_emptyExts[1] = { NULL };
	if (OutInstanceExtCount) { *OutInstanceExtCount = 0u; }
	if (OutInstanceExts)     { *OutInstanceExts = s_emptyExts; }
	if (OutDeviceExtCount)   { *OutDeviceExtCount = 0u; }
	if (OutDeviceExts)       { *OutDeviceExts = s_emptyExts; }
	return NVSDK_NGX_Result_Success;
}

/* ==========================================================================
 * Exact-Arity D3D12 & D3D11 Forwarders to Sibling nvngx_d3dmetal.dll
 * (18 Exports per API; Zero Stack Over-Read, Atomic Proc Caching)
 * ========================================================================== */
#define DEFINE_D3D_FWD1(sym) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t))(uintptr_t)fn)(a0); \
	}

#define DEFINE_D3D_FWD3(sym) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0, uintptr_t a1, uintptr_t a2) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)(a0, a1, a2); \
	}

#define DEFINE_D3D_FWD4(sym) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)(a0, a1, a2, a3); \
	}

#define DEFINE_D3D_FWD4_ALIAS(sym, fallbackSym) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc_ex(&s_cached, #sym, #fallbackSym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)(a0, a1, a2, a3); \
	}

#define DEFINE_D3D_FWD5(sym) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t a4) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)(a0, a1, a2, a3, a4); \
	}

#define DEFINE_D3D_FWD5_ALIAS(sym, fallbackSym) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t a4) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc_ex(&s_cached, #sym, #fallbackSym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)(a0, a1, a2, a3, a4); \
	}

#define DEFINE_D3D_FWD7(sym) \
	NVSDK_NGX_Result MVK_MS_ABI sym( \
		uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t a4, uintptr_t a5, uintptr_t a6) \
	{ \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)( \
			uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)( \
			a0, a1, a2, a3, a4, a5, a6); \
	}

#define DEFINE_D3D_FWD7_ALIAS(sym, fallbackSym) \
	NVSDK_NGX_Result MVK_MS_ABI sym( \
		uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t a4, uintptr_t a5, uintptr_t a6) \
	{ \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc_ex(&s_cached, #sym, #fallbackSym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)( \
			uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)( \
			a0, a1, a2, a3, a4, a5, a6); \
	}

/* Init_with_ProjectID orders (InFeatureInfo, InSDKVersion) whereas Init_ProjectID orders
 * (InSDKVersion, InFeatureInfo); swap tail args (a6, a5) when falling back to Init_ProjectID. */
#define DEFINE_D3D_FWD7_SWAP_TAIL_ALIAS(sym, fallbackSym) \
	NVSDK_NGX_Result MVK_MS_ABI sym( \
		uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t a4, uintptr_t a5, uintptr_t a6) \
	{ \
		static void* volatile s_primary = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_primary, #sym); \
		if (fn) { \
			return ((NVSDK_NGX_Result (MVK_MS_ABI *)( \
				uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)( \
				a0, a1, a2, a3, a4, a5, a6); \
		} \
		static void* volatile s_fallback = NULL; \
		fn = mvk_resolve_cached_d3d_proc(&s_fallback, #fallbackSym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		return ((NVSDK_NGX_Result (MVK_MS_ABI *)( \
			uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t))(uintptr_t)fn)( \
			a0, a1, a2, a3, a4, a6, a5); \
	}

#define DEFINE_D3D_SHUTDOWN0(sym, apiKindVal) \
	NVSDK_NGX_Result MVK_MS_ABI sym(void) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		NVSDK_NGX_Result r = ((NVSDK_NGX_Result (MVK_MS_ABI *)(void))(uintptr_t)fn)(); \
		mvk_purge_foreign_params_by_api(apiKindVal); \
		return r; \
	}

#define DEFINE_D3D_SHUTDOWN1(sym, apiKindVal) \
	NVSDK_NGX_Result MVK_MS_ABI sym(uintptr_t a0) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		NVSDK_NGX_Result r = ((NVSDK_NGX_Result (MVK_MS_ABI *)(uintptr_t))(uintptr_t)fn)(a0); \
		/* Purge foreign records for both NULL and non-NULL InDevice to prevent stale ABA forwarding. */ \
		mvk_purge_foreign_params_by_api(apiKindVal); \
		return r; \
	}

#define DEFINE_D3D_PARAM_ACQUIRE(sym, apiKindVal, isSingletonVal) \
	NVSDK_NGX_Result MVK_MS_ABI sym(NVSDK_NGX_Parameter** OutParameters) { \
		static void* volatile s_cached = NULL; \
		void* fn = mvk_resolve_cached_d3d_proc(&s_cached, #sym); \
		if (!fn) { return NVSDK_NGX_Result_FAIL_FeatureNotSupported; } \
		NVSDK_NGX_Result r = ((NVSDK_NGX_Result (MVK_MS_ABI *)(NVSDK_NGX_Parameter**))(uintptr_t)fn)(OutParameters); \
		if (r == NVSDK_NGX_Result_Success && OutParameters && *OutParameters) { \
			if (!mvk_register_foreign_param(*OutParameters, apiKindVal, isSingletonVal)) { \
				if (!(isSingletonVal)) { \
					(void)mvk_forward_sibling_destroy_param(apiKindVal, *OutParameters); \
				} \
				*OutParameters = NULL; \
				return NVSDK_NGX_Result_FAIL_OutOfGPUMemory; \
			} \
		} \
		return r; \
	}

DEFINE_D3D_FWD4(NVSDK_NGX_D3D12_Init)
DEFINE_D3D_FWD5(NVSDK_NGX_D3D12_Init_Ext)
DEFINE_D3D_FWD5_ALIAS(NVSDK_NGX_D3D12_Init_Ext2, NVSDK_NGX_D3D12_Init_Ext)
DEFINE_D3D_FWD7(NVSDK_NGX_D3D12_Init_ProjectID)
DEFINE_D3D_FWD7_ALIAS(NVSDK_NGX_D3D12_Init_ProjectID_Ext, NVSDK_NGX_D3D12_Init_ProjectID)
DEFINE_D3D_FWD7_SWAP_TAIL_ALIAS(NVSDK_NGX_D3D12_Init_with_ProjectID, NVSDK_NGX_D3D12_Init_ProjectID)
DEFINE_D3D_SHUTDOWN0(NVSDK_NGX_D3D12_Shutdown, 12)
DEFINE_D3D_SHUTDOWN1(NVSDK_NGX_D3D12_Shutdown1, 12)
DEFINE_D3D_PARAM_ACQUIRE(NVSDK_NGX_D3D12_AllocateParameters, 12, 0)
DEFINE_D3D_PARAM_ACQUIRE(NVSDK_NGX_D3D12_GetCapabilityParameters, 12, 0)
DEFINE_D3D_PARAM_ACQUIRE(NVSDK_NGX_D3D12_GetParameters, 12, 1)
DEFINE_D3D_FWD3(NVSDK_NGX_D3D12_GetScratchBufferSize)
DEFINE_D3D_FWD4(NVSDK_NGX_D3D12_CreateFeature)
DEFINE_D3D_FWD4(NVSDK_NGX_D3D12_EvaluateFeature)
DEFINE_D3D_FWD4_ALIAS(NVSDK_NGX_D3D12_EvaluateFeature_C, NVSDK_NGX_D3D12_EvaluateFeature)
DEFINE_D3D_FWD1(NVSDK_NGX_D3D12_ReleaseFeature)
DEFINE_D3D_FWD3(NVSDK_NGX_D3D12_GetFeatureRequirements)

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_D3D12_DestroyParameters(NVSDK_NGX_Parameter* InParameters) {
	return mvk_destroy_parameters_common(InParameters);
}

DEFINE_D3D_FWD4(NVSDK_NGX_D3D11_Init)
DEFINE_D3D_FWD5(NVSDK_NGX_D3D11_Init_Ext)
DEFINE_D3D_FWD5_ALIAS(NVSDK_NGX_D3D11_Init_Ext2, NVSDK_NGX_D3D11_Init_Ext)
DEFINE_D3D_FWD7(NVSDK_NGX_D3D11_Init_ProjectID)
DEFINE_D3D_FWD7_ALIAS(NVSDK_NGX_D3D11_Init_ProjectID_Ext, NVSDK_NGX_D3D11_Init_ProjectID)
DEFINE_D3D_FWD7_SWAP_TAIL_ALIAS(NVSDK_NGX_D3D11_Init_with_ProjectID, NVSDK_NGX_D3D11_Init_ProjectID)
DEFINE_D3D_SHUTDOWN0(NVSDK_NGX_D3D11_Shutdown, 11)
DEFINE_D3D_SHUTDOWN1(NVSDK_NGX_D3D11_Shutdown1, 11)
DEFINE_D3D_PARAM_ACQUIRE(NVSDK_NGX_D3D11_AllocateParameters, 11, 0)
DEFINE_D3D_PARAM_ACQUIRE(NVSDK_NGX_D3D11_GetCapabilityParameters, 11, 0)
DEFINE_D3D_PARAM_ACQUIRE(NVSDK_NGX_D3D11_GetParameters, 11, 1)
DEFINE_D3D_FWD3(NVSDK_NGX_D3D11_GetScratchBufferSize)
DEFINE_D3D_FWD4(NVSDK_NGX_D3D11_CreateFeature)
DEFINE_D3D_FWD4(NVSDK_NGX_D3D11_EvaluateFeature)
DEFINE_D3D_FWD4_ALIAS(NVSDK_NGX_D3D11_EvaluateFeature_C, NVSDK_NGX_D3D11_EvaluateFeature)
DEFINE_D3D_FWD1(NVSDK_NGX_D3D11_ReleaseFeature)
DEFINE_D3D_FWD3(NVSDK_NGX_D3D11_GetFeatureRequirements)

NVSDK_NGX_Result MVK_MS_ABI NVSDK_NGX_D3D11_DestroyParameters(NVSDK_NGX_Parameter* InParameters) {
	return mvk_destroy_parameters_common(InParameters);
}

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
	(void)lpvReserved;
	if (fdwReason == DLL_PROCESS_ATTACH) {
		g_hSelf = (HMODULE)hinstDLL;
		DisableThreadLibraryCalls(hinstDLL);
	}
	return TRUE;
}
