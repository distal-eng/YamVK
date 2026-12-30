/*
 * MVKPersistentBinaryArchiveCache.mm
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

#include "MVKPersistentBinaryArchiveCache.h"
#include "MVKDevice.h"
#include "MVKInstance.h"
#include "MVKOSExtensions.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/loader.h>
#include <mutex>
#include <poll.h>
#include <shared_mutex>
#include <string_view>
#include <sys/clonefile.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#import <Foundation/Foundation.h>


#pragma mark -
#pragma mark Platform Resource Caps & On-Disk Manifest ABI

static constexpr uint32_t kMVKPersistManifestMagic    = 0x4D564B50u;	// "MVKP"
static constexpr uint32_t kMVKPersistManifestVersion  = 1u;
static constexpr uint32_t kMVKPersistMaxShardsStorage = 8u;

#if MVK_MACOS
static constexpr uint32_t kMVKPersistEffectiveMaxShards     = 8u;
static constexpr uint64_t kMVKPersistMaxDomainBytes         = 192ull * 1024ull * 1024ull;
static constexpr uint64_t kMVKPersistMaxShardBytes          = 64ull * 1024ull * 1024ull;
static constexpr uint64_t kMVKPersistGlobalCacheBytes       = 1024ull * 1024ull * 1024ull;
static constexpr uint32_t kMVKPersistMaxAppDirs             = 32u;
static constexpr uint32_t kMVKPersistSealThresholdGeneral   = 1024u;
static constexpr uint32_t kMVKPersistSealThresholdRT        = 64u;
static constexpr uint32_t kMVKPersistMaxPendingRecordJobs   = 1024u;
#else
static constexpr uint32_t kMVKPersistEffectiveMaxShards     = 4u;
#if MVK_VISIONOS
static constexpr uint64_t kMVKPersistMaxCombinedBytes       = 64ull * 1024ull * 1024ull;
#else
static constexpr uint64_t kMVKPersistMaxCombinedBytes       = 48ull * 1024ull * 1024ull;
#endif
static constexpr uint64_t kMVKPersistMaxDomainBytes         = kMVKPersistMaxCombinedBytes;
static constexpr uint64_t kMVKPersistMaxShardBytes          = 16ull * 1024ull * 1024ull;
static constexpr uint64_t kMVKPersistGlobalCacheBytes       = kMVKPersistMaxCombinedBytes;
static constexpr uint32_t kMVKPersistMaxAppDirs             = 16u;
static constexpr uint32_t kMVKPersistSealThresholdGeneral   = 384u;
static constexpr uint32_t kMVKPersistSealThresholdRT        = 24u;
static constexpr uint32_t kMVKPersistMaxPendingRecordJobs   = 64u;
#endif

static constexpr uint32_t kMVKPersistShutdownDrainMs        = 2000u;
static constexpr uint32_t kMVKPersistShutdownSealExtendMs   = 3000u;
static constexpr time_t   kMVKPersistGCThrottleSec          = 600;
static constexpr time_t   kMVKPersistGCGraceSec             = 60;
static constexpr time_t   kMVKPersistWarmMtimeTouchSec      = 3600;
static constexpr time_t   kMVKPersistWarmManifestBumpSec    = 86400;
static constexpr uint64_t kMVKPersistWarmLruLagThreshold    = 64u;
static constexpr size_t   kMVKPersistStreamChunkBytes       = 65536u;

struct MVKPersistShardEntry {
	uint8_t  sha256[32];	// offset 0  (32 B)
	uint64_t byteSize;		// offset 32 (8 B)
	uint64_t lruSeq;		// offset 40 (8 B) — monotonic manifest-scoped sequence
};
static_assert(sizeof(MVKPersistShardEntry) == 48 && alignof(MVKPersistShardEntry) == 8, "Shard entry ABI");

struct MVKPersistManifestV1 {
	uint32_t             magic;					// offset 0   (4 B)
	uint32_t             version;				// offset 4   (4 B)
	uint32_t             totalBytes;			// offset 8   (4 B) == 880
	uint32_t             reserved0;				// offset 12  (4 B) == 0
	uint64_t             lruClock;				// offset 16  (8 B)
	uint8_t              pipelineCacheUUID[16];	// offset 24  (16 B)
	uint8_t              compatDigest[32];		// offset 40  (32 B)
	uint32_t             generalCount;			// offset 72  (4 B) <= 8
	uint32_t             rtCount;				// offset 76  (4 B) <= 8
	MVKPersistShardEntry general[8];			// offset 80  (384 B)
	MVKPersistShardEntry rt[8];					// offset 464 (384 B)
	uint8_t              manifestSha256[32];	// offset 848 (32 B) — CC_SHA256(bytes[0..848))
};
static_assert(sizeof(MVKPersistManifestV1) == 880, "Manifest size");
static_assert(offsetof(MVKPersistManifestV1, lruClock) == 16, "lruClock offset");
static_assert(offsetof(MVKPersistManifestV1, general) == 80, "general offset");
static_assert(offsetof(MVKPersistManifestV1, rt) == 464, "rt offset");
static_assert(offsetof(MVKPersistManifestV1, manifestSha256) == 848, "manifestSha256 offset");


#pragma mark -
#pragma mark Internal Helpers (POSIX, SHA-256, & Anti-Poisoning Digest)

static bool mvkPersistIsReadOnlyOrSpaceError(int err) {
	return err == EACCES || err == EROFS || err == EPERM || err == ENOSPC || err == EDQUOT;
}

static uint64_t mvkPersistRandom64() {
	uint64_t hi = static_cast<uint64_t>(arc4random());
	uint64_t lo = static_cast<uint64_t>(arc4random());
	return (hi << 32u) | lo;
}

static std::string mvkPersistHexEncode(const uint8_t* bytes, size_t len) {
	static constexpr char kHex[] = "0123456789abcdef";
	std::string out;
	out.resize(len * 2u);
	for (size_t i = 0; i < len; ++i) {
		out[i * 2u]      = kHex[(bytes[i] >> 4u) & 0x0Fu];
		out[i * 2u + 1u] = kHex[bytes[i] & 0x0Fu];
	}
	return out;
}

static std::string mvkPersistShardFilename(MVKPersistDomain domain, const uint8_t sha256[32]) {
	return std::string(domain == MVKPersistDomain::General ? "gen_" : "rt_") +
		   mvkPersistHexEncode(sha256, 32u) + ".mtlarc";
}

static bool mvkPersistIsAllZero(const uint8_t* p, size_t len) {
	for (size_t i = 0; i < len; ++i) {
		if (p[i] != 0) { return false; }
	}
	return true;
}

static void mvkPersistSha256UpdateBytes(CC_SHA256_CTX& ctx, const void* data, size_t len) {
	uint64_t len64 = static_cast<uint64_t>(len);
	CC_SHA256_Update(&ctx, &len64, sizeof(len64));
	const uint8_t* p = static_cast<const uint8_t*>(data);
	size_t rem = len;
	while (rem > 0) {
		CC_LONG chunk = static_cast<CC_LONG>(std::min<size_t>(rem, 0x40000000u));
		CC_SHA256_Update(&ctx, p, chunk);
		p += chunk;
		rem -= chunk;
	}
}

static void mvkPersistSha256UpdateStr(CC_SHA256_CTX& ctx, std::string_view sv) {
	mvkPersistSha256UpdateBytes(ctx, sv.data(), sv.size());
}

static void mvkPersistSha256UpdateU64(CC_SHA256_CTX& ctx, uint64_t v) {
	CC_SHA256_Update(&ctx, &v, sizeof(v));
}

static void mvkPersistSha256UpdateU32(CC_SHA256_CTX& ctx, uint32_t v) {
	CC_SHA256_Update(&ctx, &v, sizeof(v));
}

static void mvkPersistSha256UpdateU8(CC_SHA256_CTX& ctx, uint8_t v) {
	CC_SHA256_Update(&ctx, &v, sizeof(v));
}

// Extracts the 16-byte Mach-O LC_UUID and loaded slice cputype/cpusubtype of the MoltenVK binary
// with strict load_command bounds. Zero-initializes outputs if header/LC_UUID is unrecognized.
static void mvkGetLoadedImageIdentity(uint8_t outUuid[16], uint32_t& outCpuType, uint32_t& outCpuSubtype) {
	memset(outUuid, 0, 16u);
	outCpuType = 0u;
	outCpuSubtype = 0u;
	Dl_info dli{};
	if (!dladdr(reinterpret_cast<const void*>(&mvkGetLoadedImageIdentity), &dli) || !dli.dli_fbase) {
		return;
	}
	const auto* hdr = reinterpret_cast<const struct mach_header_64*>(dli.dli_fbase);
	if (hdr->magic != MH_MAGIC_64) { return; }
	outCpuType = static_cast<uint32_t>(hdr->cputype);
	outCpuSubtype = static_cast<uint32_t>(hdr->cpusubtype);
	const uint8_t* cmdBase = reinterpret_cast<const uint8_t*>(hdr + 1);
	uint32_t off = 0;
	for (uint32_t i = 0; i < hdr->ncmds; ++i) {
		if (off > hdr->sizeofcmds || hdr->sizeofcmds - off < sizeof(struct load_command)) { break; }
		const auto* lc = reinterpret_cast<const struct load_command*>(cmdBase + off);
		if (lc->cmdsize < sizeof(struct load_command) || lc->cmdsize > hdr->sizeofcmds - off) { break; }
		if (lc->cmd == LC_UUID && lc->cmdsize >= sizeof(struct uuid_command)) {
			const auto* uc = reinterpret_cast<const struct uuid_command*>(lc);
			memcpy(outUuid, uc->uuid, 16u);
			return;
		}
		off += lc->cmdsize;
	}
}

static std::string mvkPersistTrimAsciiWhitespace(std::string_view sv) {
	auto isWS = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
	size_t s = 0;
	size_t e = sv.size();
	while (s < e && isWS(static_cast<unsigned char>(sv[s]))) { ++s; }
	while (e > s && isWS(static_cast<unsigned char>(sv[e - 1u]))) { --e; }
	return std::string(sv.substr(s, e - s));
}

static bool mvkPersistIsDisabledDirToken(std::string_view sv) {
	if (sv.empty()) { return true; }
	std::string lower;
	lower.reserve(sv.size());
	for (char ch : sv) {
		unsigned char c = static_cast<unsigned char>(ch);
		if (c >= 'A' && c <= 'Z') { lower.push_back(static_cast<char>(c - 'A' + 'a')); }
		else                      { lower.push_back(ch); }
	}
	return lower == "0" || lower == "false" || lower == "off";
}

// Low-level POSIX full-write helper. MUST ONLY be called strictly outside all mutex/lock scopes.
static bool mvkPersistWriteAllFd(int fd, const void* buf, size_t len, int* pOutErrno = nullptr) {
	const uint8_t* p = static_cast<const uint8_t*>(buf);
	size_t rem = len;
	while (rem > 0) {
		ssize_t nw = write(fd, p, rem);
		if (nw < 0) {
			if (errno == EINTR) { continue; }
			if (pOutErrno) { *pOutErrno = errno; }
			return false;
		}
		if (nw == 0) {
			if (pOutErrno) { *pOutErrno = EIO; }
			return false;
		}
		p += static_cast<size_t>(nw);
		rem -= static_cast<size_t>(nw);
	}
	return true;
}

static bool mvkPersistReadExactFd(int fd, void* buf, size_t len) {
	uint8_t* p = static_cast<uint8_t*>(buf);
	size_t rem = len;
	while (rem > 0) {
		ssize_t nr = read(fd, p, rem);
		if (nr < 0) {
			if (errno == EINTR) { continue; }
			return false;
		}
		if (nr == 0) { return false; }
		p += static_cast<size_t>(nr);
		rem -= static_cast<size_t>(nr);
	}
	return true;
}

// Streams from srcFd into a newly created O_EXCL file in dstDirFd, verifying exact byte count.
// MUST ONLY be called strictly outside all mutex/lock scopes.
static bool mvkPersistCopyStreamFallback(int srcFd,
										 int dstDirFd,
										 const char* dstName,
										 uint64_t expectedSize,
										 bool& outWriteErr) {
	outWriteErr = false;
	if (lseek(srcFd, 0, SEEK_SET) != 0) { return false; }
	int dstFd = openat(dstDirFd, dstName, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (dstFd < 0) {
		if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
		return false;
	}
	std::vector<uint8_t> buf(kMVKPersistStreamChunkBytes);
	uint64_t totalWritten = 0;
	bool ok = true;
	while (true) {
		ssize_t nr = read(srcFd, buf.data(), buf.size());
		if (nr < 0) {
			if (errno == EINTR) { continue; }
			ok = false;
			break;
		}
		if (nr == 0) { break; }
		if (totalWritten + static_cast<uint64_t>(nr) > expectedSize) {
			ok = false;
			break;
		}
		int wErr = 0;
		if (!mvkPersistWriteAllFd(dstFd, buf.data(), static_cast<size_t>(nr), &wErr)) {
			if (mvkPersistIsReadOnlyOrSpaceError(wErr)) { outWriteErr = true; }
			ok = false;
			break;
		}
		totalWritten += static_cast<uint64_t>(nr);
	}
	close(dstFd);
	if (!ok || totalWritten != expectedSize) {
		unlinkat(dstDirFd, dstName, 0);
		return false;
	}
	return true;
}

static bool mvkPersistHashOpenFd(int fd, uint8_t outSha256[32], uint64_t& outBytes) {
	outBytes = 0;
	if (lseek(fd, 0, SEEK_SET) != 0) { return false; }
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	std::vector<uint8_t> buf(kMVKPersistStreamChunkBytes);
	while (true) {
		ssize_t nr = read(fd, buf.data(), buf.size());
		if (nr < 0) {
			if (errno == EINTR) { continue; }
			return false;
		}
		if (nr == 0) { break; }
		CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(nr));
		outBytes += static_cast<uint64_t>(nr);
	}
	CC_SHA256_Final(outSha256, &ctx);
	return true;
}

// Safely opens (or creates) <cacheRoot>:
// 1. Rejects any "." or ".." component.
// 2. Walks up to deepest existing ancestor, calls realpath() on it (tolerating /tmp -> /private/tmp).
// 3. Opens ancestor O_DIRECTORY | O_CLOEXEC, then steps trailing components using O_NOFOLLOW.
//    When !createIfMissing and trailing components remain, returns -1 with errno=ENOENT immediately.
static int mvkOpenOrCreateCacheRootDir(const std::string& path, bool createIfMissing, bool& outWriteErr) {
	outWriteErr = false;
	if (path.empty() || path[0] != '/') {
		errno = EINVAL;
		return -1;
	}
	// Reject "." or ".." components anywhere in path.
	{
		size_t pos = 0;
		while (pos < path.size()) {
			while (pos < path.size() && path[pos] == '/') { ++pos; }
			if (pos >= path.size()) { break; }
			size_t next = path.find('/', pos);
			std::string_view comp = (next == std::string::npos)
				? std::string_view(path).substr(pos)
				: std::string_view(path).substr(pos, next - pos);
			if (comp == "." || comp == "..") {
				errno = EINVAL;
				return -1;
			}
			pos = (next == std::string::npos) ? path.size() : (next + 1u);
		}
	}

	std::string cur;
	cur.reserve(path.size());
	for (char c : path) {
		if (c == '/' && !cur.empty() && cur.back() == '/') { continue; }
		cur.push_back(c);
	}
	while (cur.size() > 1u && cur.back() == '/') { cur.pop_back(); }

	std::vector<std::string> tail;
	struct stat st{};
	while (lstat(cur.c_str(), &st) != 0) {
		if (errno != ENOENT) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		if (!createIfMissing) {
			errno = ENOENT;
			return -1;
		}
		if (cur == "/") {
			errno = ENOENT;
			return -1;
		}
		size_t slash = cur.find_last_of('/');
		if (slash == std::string::npos) {
			errno = EINVAL;
			return -1;
		}
		std::string comp = cur.substr(slash + 1u);
		if (!comp.empty()) { tail.push_back(std::move(comp)); }
		cur.resize(slash == 0 ? 1u : slash);
	}

	// Never follow a symlink at <cacheRoot> itself (tail.empty()) or any user-owned (st_uid != 0)
	// intermediate symlink along existing prefixes, while still tolerating root-owned system
	// symlinks (/tmp -> /private/tmp, /var -> /private/var) strictly above the leaf.
	if (S_ISLNK(st.st_mode) && (tail.empty() || st.st_uid != 0)) {
		if (createIfMissing) { outWriteErr = true; }
		errno = ELOOP;
		return -1;
	}
	if (cur.size() > 1u) {
		size_t scanPos = 1u;
		while (scanPos < cur.size()) {
			size_t nextSlash = cur.find('/', scanPos);
			if (nextSlash == std::string::npos) { break; }
			std::string prefix = cur.substr(0, nextSlash);
			struct stat pst{};
			if (lstat(prefix.c_str(), &pst) == 0 && S_ISLNK(pst.st_mode) && pst.st_uid != 0) {
				if (createIfMissing) { outWriteErr = true; }
				errno = ELOOP;
				return -1;
			}
			scanPos = nextSlash + 1u;
		}
	}

	int dirFd = -1;
	if (cur == "/" || S_ISLNK(st.st_mode)) {
		char resolved[PATH_MAX] = {};
		if (!realpath(cur.c_str(), resolved)) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		dirFd = open(resolved, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	} else {
		size_t lastSlash = cur.find_last_of('/');
		std::string parent = (lastSlash == 0) ? "/" : cur.substr(0, lastSlash);
		std::string leaf = cur.substr(lastSlash + 1u);
		char resolvedParent[PATH_MAX] = {};
		if (!realpath(parent.c_str(), resolvedParent)) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		int parentFd = open(resolvedParent, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
		if (parentFd < 0) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		dirFd = openat(parentFd, leaf.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
		int savedErr = errno;
		close(parentFd);
		if (dirFd < 0) { errno = savedErr; }
	}
	if (dirFd < 0) {
		if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
		return -1;
	}
	if (fstat(dirFd, &st) != 0 || !S_ISDIR(st.st_mode)) {
		close(dirFd);
		errno = ENOTDIR;
		return -1;
	}

	const uid_t myUid = geteuid();
	for (auto it = tail.rbegin(); it != tail.rend(); ++it) {
		const std::string& comp = *it;
		bool created = false;
		if (mkdirat(dirFd, comp.c_str(), 0700) == 0) {
			created = true;
		} else if (errno != EEXIST) {
			int savedErr = errno;
			if (mvkPersistIsReadOnlyOrSpaceError(savedErr)) { outWriteErr = true; }
			close(dirFd);
			errno = savedErr;
			return -1;
		}
		int nextFd = openat(dirFd, comp.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
		if (nextFd < 0) {
			int savedErr = errno;
			if (mvkPersistIsReadOnlyOrSpaceError(savedErr)) { outWriteErr = true; }
			close(dirFd);
			errno = savedErr;
			return -1;
		}
		struct stat nst{};
		if (fstat(nextFd, &nst) != 0 || !S_ISDIR(nst.st_mode) || nst.st_uid != myUid) {
			close(nextFd);
			close(dirFd);
			errno = EPERM;
			return -1;
		}
		if (created) { (void)fchmod(nextFd, 0700); }
		close(dirFd);
		dirFd = nextFd;
	}

	if (createIfMissing) {
		if (fstat(dirFd, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != myUid) {
			close(dirFd);
			errno = EPERM;
			return -1;
		}
	}
	return dirFd;
}

static int mvkPersistOpenOrCreateSubdir(int parentFd, const char* name, bool createIfMissing, bool& outWriteErr) {
	outWriteErr = false;
	const uid_t myUid = geteuid();
	bool created = false;
	int fd = openat(parentFd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0) {
		if (errno != ENOENT || !createIfMissing) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		if (mkdirat(parentFd, name, 0700) == 0) {
			created = true;
		} else if (errno != EEXIST) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		fd = openat(parentFd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
		if (fd < 0) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
	}
	struct stat st{};
	if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != myUid) {
		close(fd);
		errno = EPERM;
		return -1;
	}
	if (created) { (void)fchmod(fd, 0700); }
	return fd;
}

// Darwin/APFS quirk: concurrent openat(dirFd, name, O_CREAT | ...) without O_EXCL can
// spuriously return ENOENT when two processes race to create the same file. Fast-path
// open existing, fall back to O_CREAT | O_EXCL, and retry on EEXIST/EINTR.
static int mvkPersistOpenOrCreateFileAt(int dirFd, const char* name, int extraFlags, mode_t mode) {
	const int baseFlags = extraFlags | O_NOFOLLOW | O_CLOEXEC;
	for (int attempt = 0; attempt < 8; ++attempt) {
		int fd = openat(dirFd, name, baseFlags);
		if (fd >= 0) { return fd; }
		if (errno == EINTR) { continue; }
		if (errno != ENOENT) { return -1; }
		fd = openat(dirFd, name, baseFlags | O_CREAT | O_EXCL, mode);
		if (fd >= 0) { return fd; }
		if (errno == EEXIST || errno == EINTR) { continue; }
		return -1;
	}
	errno = ENOENT;
	return -1;
}

// Acquires non-blocking shared flock on <appDir>/alive.lock with inode identity re-check (up to 3 retries).
static int mvkPersistAcquireAliveLockShared(int appDirFd, bool& outWriteErr) {
	outWriteErr = false;
	const uid_t myUid = geteuid();
	for (int attempt = 0; attempt < 3; ++attempt) {
		int fd = mvkPersistOpenOrCreateFileAt(appDirFd, "alive.lock", O_RDWR, 0600);
		if (fd < 0) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return -1;
		}
		if (flock(fd, LOCK_SH | LOCK_NB) != 0) {
			close(fd);
			continue;
		}
		struct stat fdSt{}, pathSt{};
		if (fstat(fd, &fdSt) == 0 &&
			fstatat(appDirFd, "alive.lock", &pathSt, AT_SYMLINK_NOFOLLOW) == 0 &&
			S_ISREG(fdSt.st_mode) && fdSt.st_uid == myUid &&
			fdSt.st_dev == pathSt.st_dev && fdSt.st_ino == pathSt.st_ino) {
			return fd;
		}
		close(fd);
	}
	return -1;
}

static bool mvkPersistTryFlockExclusiveBounded(int lockFd, uint32_t maxWaitMs) {
	if (flock(lockFd, LOCK_EX | LOCK_NB) == 0) { return true; }
	if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR) { return false; }
	if (maxWaitMs == 0) { return false; }
	auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(maxWaitMs);
	while (std::chrono::steady_clock::now() < deadline) {
		struct pollfd dummy{};
		(void)poll(&dummy, 0, 2);
		if (flock(lockFd, LOCK_EX | LOCK_NB) == 0) { return true; }
		if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR) { return false; }
	}
	return false;
}

// Unlinks all regular files inside a temporary directory and removes the directory itself.
static void mvkPersistRemoveEmptyOrFlatDir(int parentDirFd, const char* dirName, int openedDirFd) {
	if (openedDirFd >= 0) {
		int dupFd = dup(openedDirFd);
		if (dupFd >= 0) {
			DIR* d = fdopendir(dupFd);
			if (d) {
				rewinddir(d);
				while (struct dirent* ent = readdir(d)) {
					if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) { continue; }
					if (ent->d_type == DT_DIR) { continue; }
					(void)unlinkat(openedDirFd, ent->d_name, 0);
				}
				closedir(d);	// also closes dupFd
			} else {
				close(dupFd);
			}
		}
	}
	if (parentDirFd >= 0 && dirName && *dirName) {
		(void)unlinkat(parentDirFd, dirName, AT_REMOVEDIR);
	}
}

static bool mvkPersistValidateManifestEntries(const MVKPersistShardEntry entries[kMVKPersistMaxShardsStorage],
											  uint32_t count,
											  uint64_t lruClock) {
	if (count > kMVKPersistMaxShardsStorage) { return false; }
	for (uint32_t i = 0; i < count; ++i) {
		const auto& e = entries[i];
		if (mvkPersistIsAllZero(e.sha256, 32u)) { return false; }
		if (e.byteSize < 4u || e.byteSize > kMVKPersistMaxShardBytes) { return false; }
		if (e.lruSeq > lruClock) { return false; }
		for (uint32_t j = 0; j < i; ++j) {
			if (memcmp(e.sha256, entries[j].sha256, 32u) == 0) { return false; }
		}
	}
	// All unused tail slots must be strictly zero.
	static const MVKPersistShardEntry kZeroEntry{};
	for (uint32_t i = count; i < kMVKPersistMaxShardsStorage; ++i) {
		if (memcmp(&entries[i], &kZeroEntry, sizeof(MVKPersistShardEntry)) != 0) { return false; }
	}
	return true;
}

static void mvkPersistFinalizeManifest(MVKPersistManifestV1& m) {
	m.magic = kMVKPersistManifestMagic;
	m.version = kMVKPersistManifestVersion;
	m.totalBytes = sizeof(MVKPersistManifestV1);
	m.reserved0 = 0;
	static const MVKPersistShardEntry kZeroEntry{};
	for (uint32_t i = m.generalCount; i < kMVKPersistMaxShardsStorage; ++i) { m.general[i] = kZeroEntry; }
	for (uint32_t i = m.rtCount; i < kMVKPersistMaxShardsStorage; ++i) { m.rt[i] = kZeroEntry; }
	CC_SHA256(&m, static_cast<CC_LONG>(offsetof(MVKPersistManifestV1, manifestSha256)), m.manifestSha256);
}

static bool mvkReadManifest(int appDirFd,
							const uint8_t expectedUUID[16],
							const uint8_t expectedCompatDigest[32],
							MVKPersistManifestV1& outManifest,
							time_t& outMtime,
							bool& outCorruptRefused) {
	outManifest = {};
	outMtime = 0;
	outCorruptRefused = false;
	if (appDirFd < 0) { return false; }

	int fd = openat(appDirFd, "index_v1.bin", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
	if (fd < 0) {
		if (errno != ENOENT) { outCorruptRefused = true; }
		return false;
	}
	struct stat st{};
	bool statOk = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
				   st.st_uid == geteuid() && st.st_size == static_cast<off_t>(sizeof(MVKPersistManifestV1)));
	if (!statOk) {
		close(fd);
		outCorruptRefused = true;
		return false;
	}
	outMtime = st.st_mtime;

	MVKPersistManifestV1 m{};
	bool readOk = mvkPersistReadExactFd(fd, &m, sizeof(m));
	close(fd);
	if (!readOk) {
		outCorruptRefused = true;
		return false;
	}

	if (m.magic != kMVKPersistManifestMagic ||
		m.version != kMVKPersistManifestVersion ||
		m.totalBytes != sizeof(MVKPersistManifestV1) ||
		m.reserved0 != 0) {
		outCorruptRefused = true;
		return false;
	}

	uint8_t expectedSha[CC_SHA256_DIGEST_LENGTH] = {};
	CC_SHA256(&m, static_cast<CC_LONG>(offsetof(MVKPersistManifestV1, manifestSha256)), expectedSha);
	if (memcmp(expectedSha, m.manifestSha256, CC_SHA256_DIGEST_LENGTH) != 0) {
		outCorruptRefused = true;
		return false;
	}
	if (memcmp(m.pipelineCacheUUID, expectedUUID, 16u) != 0 ||
		memcmp(m.compatDigest, expectedCompatDigest, 32u) != 0) {
		outCorruptRefused = true;
		return false;
	}
	if (!mvkPersistValidateManifestEntries(m.general, m.generalCount, m.lruClock) ||
		!mvkPersistValidateManifestEntries(m.rt, m.rtCount, m.lruClock)) {
		outCorruptRefused = true;
		return false;
	}

	outManifest = m;
	return true;
}

// Atomically writes index_v1.bin under an already-held flock(index_v1.bin.lock).
// MUST ONLY be called strictly outside all in-process mutex scopes.
static bool mvkPersistWriteManifestAtomic(int appDirFd, const MVKPersistManifestV1& manifest, bool& outWriteErr) {
	outWriteErr = false;
	char tmpName[64];
	snprintf(tmpName, sizeof(tmpName), "index_v1.bin.tmp.%d.%016llx",
			 static_cast<int>(getpid()), static_cast<unsigned long long>(mvkPersistRandom64()));
	int fd = openat(appDirFd, tmpName, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0) {
		if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
		return false;
	}
	int wErr = 0;
	bool ok = mvkPersistWriteAllFd(fd, &manifest, sizeof(manifest), &wErr);
	close(fd);
	if (!ok) {
		if (mvkPersistIsReadOnlyOrSpaceError(wErr)) { outWriteErr = true; }
		unlinkat(appDirFd, tmpName, 0);
		return false;
	}
	if (renameat(appDirFd, tmpName, appDirFd, "index_v1.bin") != 0) {
		if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
		unlinkat(appDirFd, tmpName, 0);
		return false;
	}
	return true;
}

#if MVK_ENABLE_TEST_KNOBS
// Emits one structured observability record line to the configured obs file strictly outside all locks.
static void mvkPersistEmitObsRecord(const std::string& obsPath, const std::string& line) {
	if (obsPath.empty() || line.empty()) { return; }
	int fd = -1;
	do {
		fd = open(obsPath.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	} while (fd < 0 && errno == EINTR);
	if (fd >= 0) {
		(void)mvkPersistWriteAllFd(fd, line.data(), line.size());
		close(fd);
	}
}
#endif


#pragma mark -
#pragma mark Refcounted Session Directory, Shard Clone, & Snapshot Destructors

MVKPersistSessionDir::~MVKPersistSessionDir() {
	if (sessionDirFd >= 0) {
		mvkPersistRemoveEmptyOrFlatDir(tmpDirFd, sessionDirName.c_str(), sessionDirFd);
	}
	// Close sessionLockFd LAST so concurrent GC cannot observe an unlocked session.lock
	// while files are still being unlinked.
	if (sessionLockFd >= 0) {
		close(sessionLockFd);
		sessionLockFd = -1;
	}
	if (sessionDirFd >= 0) {
		close(sessionDirFd);
		sessionDirFd = -1;
	}
	if (tmpDirFd >= 0) {
		close(tmpDirFd);
		tmpDirFd = -1;
	}
}

MVKPersistShardClone::~MVKPersistShardClone() {
	// Strictly release MTLBinaryArchive BEFORE unlinking its 0400 backing CoW clone.
	if (archive) {
		@autoreleasepool {
			[archive release];
			archive = nil;
		}
	}
	if (sessionDir && sessionDir->sessionDirFd >= 0 && !cloneName.empty()) {
		(void)unlinkat(sessionDir->sessionDirFd, cloneName.c_str(), 0);
	}
	sessionDir.reset();
}

MVKImmutableShardSnapshot::~MVKImmutableShardSnapshot() {
	// Release NSArray (dropping its retain on each MTLBinaryArchive) strictly BEFORE clearing
	// shards (which drop the final archive retain and unlink each clone file).
	if (mtlArchivesArray) {
		@autoreleasepool {
			[mtlArchivesArray release];
			mtlArchivesArray = nil;
		}
	}
	shards.clear();
	sessionDir.reset();
}


#pragma mark -
#pragma mark Cache State & Async Record Job RAII

enum class MVKPersistHydrationState : uint8_t {
	NotStarted = 0,
	InProgress = 1,
	Done       = 2,
};

struct MVKPersistDomainState {
	std::shared_ptr<const MVKImmutableShardSnapshot> readOnlyShards;
	id<MTLBinaryArchive> deltaArchive = nil;	// +1 retained; detached & released on Seal-Once
	std::shared_ptr<MVKBinaryArchiveGate> deltaGate;
	uint32_t pendingAdds = 0;
	uint64_t shardSealEpoch = 0;
	uint64_t maxHydratedLruSeq = 0;
};

struct MVKPersistentBinaryArchiveCache::State {
	id<MTLDevice> mtlDevice = nil;		// +1 retained; released STRICTLY LAST in ~State()
	std::string cacheRootPath;
	std::string appDirName;
	uint8_t pipelineCacheUUID[16] = {};
	uint8_t compatDigest[32] = {};
#if MVK_ENABLE_TEST_KNOBS
	bool skipSha256 = false;
	bool noShardIsolation = false;
#endif

	// Single-flight hydration synchronization (unlocked across sequential hydrateFromDisk).
	std::mutex hydrationLock;
	std::condition_variable hydrationCV;
	MVKPersistHydrationState hydrationState MVK_GUARDED_BY(hydrationLock) = MVKPersistHydrationState::NotStarted;
	std::atomic<bool> hydrationComplete{false};

	// Leaf lock (~15 ns) protecting snapshot swaps, deltaArchive/deltaGate publish, and memPressureSrc.
	// Destroy replaced snapshots/archives strictly AFTER unlocking!
	std::mutex lock;
	MVKPersistDomainState domains[2] MVK_GUARDED_BY(lock);
#if !MVK_MACOS
	dispatch_source_t memPressureSrc MVK_GUARDED_BY(lock) = nil;
#endif

	// Atomic flags & backpressure counters.
	std::atomic<bool> writeDisabled{false};
	std::atomic<bool> shuttingDown{false};
	std::atomic<bool> abortLateWork{false};
	std::atomic<bool> underMemoryPressure{false};
	std::atomic<bool> activeSealInProgress{false};
	std::atomic<uint32_t> pendingRecordJobs{0};
	std::atomic<uint64_t> cloneSeq{0};

	// Serial I/O queue lazily initialized via std::call_once and released ONLY in ~State().
	std::once_flag ioQueueOnce;
	dispatch_queue_t ioQueue = nil;
	std::atomic<bool> ioQueueInitialized{false};

	// POSIX directory/lock handles (initialized during hydration or first flush on _ioQueue).
	// Held on hydration thread (before hydrationComplete) or serialized on _ioQueue thereafter.
	int rootDirFd = -1;
	int appDirFd = -1;
	int aliveLockFd = -1;
	std::shared_ptr<MVKPersistSessionDir> sessionDir;
	std::string cacheRootResolvedPath;
	std::atomic<int64_t> lastIndexMtime{0};
	std::atomic<int64_t> hydratedIndexMtime{0};
	std::atomic<uint64_t> lastManifestLruClock{0};

#if MVK_ENABLE_TEST_KNOBS
	std::string obsFilePath;
	std::atomic<uint64_t> obsAppHits{0};
	std::atomic<uint64_t> obsDevHits{0};
	std::atomic<uint64_t> obsDevMisses{0};
	std::atomic<uint64_t> obsGenRecorded{0};
	std::atomic<uint64_t> obsRTRecorded{0};
	std::atomic<uint64_t> obsHydratedGen{0};
	std::atomic<uint64_t> obsHydratedRT{0};
	std::atomic<uint64_t> obsSealedGen{0};
	std::atomic<uint64_t> obsSealedRT{0};
	std::atomic<uint64_t> obsCorruptRefused{0};
#endif

	~State();
};

MVKPersistentBinaryArchiveCache::State::~State() {
	// 1. Safety-net cancel & release mobile memory-pressure source if still armed.
#if !MVK_MACOS
	dispatch_source_t srcToCancel = nil;
	{
		std::lock_guard<std::mutex> lk(lock);
		srcToCancel = memPressureSrc;
		memPressureSrc = nil;
	}
	if (srcToCancel) {
		dispatch_source_cancel(srcToCancel);
		dispatch_release(srcToCancel);
	}
#endif

	// 2 & 3. Detach all immutable snapshots & residual delta archives under lock, release outside lock.
	std::shared_ptr<const MVKImmutableShardSnapshot> snaps[2];
	id<MTLBinaryArchive> deltas[2] = { nil, nil };
	std::shared_ptr<MVKBinaryArchiveGate> gates[2];
	{
		std::lock_guard<std::mutex> lk(lock);
		for (int i = 0; i < 2; ++i) {
			snaps[i] = std::move(domains[i].readOnlyShards);
			deltas[i] = domains[i].deltaArchive;
			domains[i].deltaArchive = nil;
			gates[i] = std::move(domains[i].deltaGate);
		}
	}
	@autoreleasepool {
		for (int i = 0; i < 2; ++i) {
			snaps[i].reset();
			if (deltas[i]) {
				[deltas[i] release];
				deltas[i] = nil;
			}
			gates[i].reset();
		}
	}

	// 4. Release session directory & close directory/lock file descriptors.
	sessionDir.reset();
	if (aliveLockFd >= 0) {
		close(aliveLockFd);
		aliveLockFd = -1;
	}
	if (appDirFd >= 0) {
		close(appDirFd);
		appDirFd = -1;
	}
	if (rootDirFd >= 0) {
		close(rootDirFd);
		rootDirFd = -1;
	}

	// 5. Release _ioQueue ONLY here in ~State().
	if (ioQueue) {
		dispatch_release(ioQueue);
		ioQueue = nil;
	}

	// 6. Release MTLDevice STRICTLY LAST.
	if (mtlDevice) {
		@autoreleasepool {
			[mtlDevice release];
			mtlDevice = nil;
		}
	}
}

enum class MVKPersistRecordKind : uint8_t {
	Render  = 0,
	Mesh    = 1,
	Compute = 2,
};

// C++ RAII wrapper for async recording jobs under -fno-objc-arc (zero bare ObjC block captures).
struct MVKPersistRecordJob {
	std::shared_ptr<MVKPersistentBinaryArchiveCache::State> state;
	id<MTLDevice> mtlDevice = nil;		// +1 retained
	id descCopy = nil;					// +1 retained deep [desc copy]
	MVKPersistDomain domain = MVKPersistDomain::General;
	MVKPersistRecordKind kind = MVKPersistRecordKind::Render;
	uint64_t observedSealEpoch = 0;

	MVKPersistRecordJob(std::shared_ptr<MVKPersistentBinaryArchiveCache::State> st,
						id<MTLDevice> dev,
						id desc,
						MVKPersistDomain dom,
						MVKPersistRecordKind k,
						uint64_t epoch)
		: state(std::move(st)),
		  mtlDevice([dev retain]),
		  descCopy(desc),
		  domain(dom),
		  kind(k),
		  observedSealEpoch(epoch) {}

	MVKPersistRecordJob(const MVKPersistRecordJob&) = delete;
	MVKPersistRecordJob& operator=(const MVKPersistRecordJob&) = delete;

	~MVKPersistRecordJob() {
		@autoreleasepool {
			if (descCopy) {
				if (mtlDevice) {
					@synchronized (mtlDevice) {
						[descCopy release];
					}
				} else {
					[descCopy release];
				}
				descCopy = nil;
			}
			if (mtlDevice) {
				[mtlDevice release];
				mtlDevice = nil;
			}
		}
	}
};

struct MVKPersistFlushWaiter {
	std::mutex mtx;
	std::condition_variable cv;
	bool done MVK_GUARDED_BY(mtx) = false;
};


#pragma mark -
#pragma mark Lazy Queue, Session Directory, & Verified Shard Clone Loading

static dispatch_queue_t mvkPersistEnsureIOQueue(const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st) {
	std::call_once(st->ioQueueOnce, [&]() {
		dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
		st->ioQueue = dispatch_queue_create("com.moltenvk.persist-binarch.io", attr);
		st->ioQueueInitialized.store(true, std::memory_order_release);
	});
	return st->ioQueue;
}

static bool mvkPersistEnsureSessionDir(const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st,
									   int rootDirFd,
									   bool& outWriteErr) {
	outWriteErr = false;
	if (st->sessionDir && st->sessionDir->sessionDirFd >= 0) { return true; }
	if (rootDirFd < 0) { return false; }

	int tmpFd = mvkPersistOpenOrCreateSubdir(rootDirFd, "tmp", /*createIfMissing=*/true, outWriteErr);
	if (tmpFd < 0) { return false; }

	char resolvedRoot[PATH_MAX] = {};
	if (st->cacheRootResolvedPath.empty()) {
		if (fcntl(rootDirFd, F_GETPATH, resolvedRoot) == 0 && resolvedRoot[0] == '/') {
			st->cacheRootResolvedPath.assign(resolvedRoot);
			while (st->cacheRootResolvedPath.size() > 1u && st->cacheRootResolvedPath.back() == '/') {
				st->cacheRootResolvedPath.pop_back();
			}
		} else {
			close(tmpFd);
			return false;
		}
	}

	auto sess = std::make_shared<MVKPersistSessionDir>();
	sess->tmpDirFd = tmpFd;

	for (int attempt = 0; attempt < 4; ++attempt) {
		char sName[64];
		snprintf(sName, sizeof(sName), "s.%d.%016llx",
				 static_cast<int>(getpid()), static_cast<unsigned long long>(mvkPersistRandom64()));
		if (mkdirat(tmpFd, sName, 0700) != 0) {
			if (errno == EEXIST) { continue; }
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			return false;
		}
		int sFd = openat(tmpFd, sName, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
		if (sFd < 0) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			(void)unlinkat(tmpFd, sName, AT_REMOVEDIR);
			return false;
		}
		struct stat sst{};
		if (fstat(sFd, &sst) != 0 || !S_ISDIR(sst.st_mode) || sst.st_uid != geteuid()) {
			close(sFd);
			(void)unlinkat(tmpFd, sName, AT_REMOVEDIR);
			return false;
		}
		(void)fchmod(sFd, 0700);
		int lockFd = openat(sFd, "session.lock",
							O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_EXLOCK | O_NONBLOCK, 0600);
		if (lockFd < 0) {
			if (mvkPersistIsReadOnlyOrSpaceError(errno)) { outWriteErr = true; }
			close(sFd);
			(void)unlinkat(tmpFd, sName, AT_REMOVEDIR);
			return false;
		}
		sess->sessionDirFd = sFd;
		sess->sessionLockFd = lockFd;
		sess->sessionDirName.assign(sName);
		sess->sessionDirPath = st->cacheRootResolvedPath + "/tmp/" + sess->sessionDirName;
		st->sessionDir = std::move(sess);
		return true;
	}
	return false;
}

static void mvkPersistQuarantineCorruptShard(int appDirFd,
											 const char* shardName,
											 dev_t expectedDev,
											 ino_t expectedIno) {
	if (appDirFd < 0 || !shardName || !*shardName) { return; }
	int lockFd = mvkPersistOpenOrCreateFileAt(appDirFd, "index_v1.bin.lock", O_RDWR, 0600);
	if (lockFd < 0) { return; }
	if (flock(lockFd, LOCK_EX | LOCK_NB) == 0) {
		struct stat curSt{};
		if (fstatat(appDirFd, shardName, &curSt, AT_SYMLINK_NOFOLLOW) == 0 &&
			curSt.st_dev == expectedDev && curSt.st_ino == expectedIno) {
			(void)unlinkat(appDirFd, shardName, 0);
		}
		flock(lockFd, LOCK_UN);
	}
	close(lockFd);
}

// Loads one verified shard through private 0400 fclonefileat (with ENOTSUP/EXDEV/EPERM fallback)
// and 64 KiB CC_SHA256 verification before passing the file URL to Metal.
// MUST ONLY be called strictly outside all in-process mutex scopes.
static std::shared_ptr<MVKPersistShardClone> mvkPersistLoadVerifiedShardClone(
	const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st,
	MVKPersistDomain domain,
	const MVKPersistShardEntry& entry) {

	if (st->appDirFd < 0 || !st->sessionDir || st->sessionDir->sessionDirFd < 0) { return nullptr; }
	if (entry.byteSize < 4u || entry.byteSize > kMVKPersistMaxShardBytes) { return nullptr; }

	std::string shardName = mvkPersistShardFilename(domain, entry.sha256);
	int srcFd = openat(st->appDirFd, shardName.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
	if (srcFd < 0) {
		// ENOENT: concurrent sibling eviction — silently skip without flagging corruption.
		// Non-ENOENT (e.g. ELOOP on planted symlink shard or EISDIR) counts as a corrupt refusal.
#if MVK_ENABLE_TEST_KNOBS
		if (errno != ENOENT) {
			st->obsCorruptRefused.fetch_add(1u, std::memory_order_relaxed);
		}
#endif
		return nullptr;
	}

	const uid_t myUid = geteuid();
	struct stat srcSt{};
	if (fstat(srcFd, &srcSt) != 0 || !S_ISREG(srcSt.st_mode) ||
		srcSt.st_uid != myUid || static_cast<uint64_t>(srcSt.st_size) != entry.byteSize) {
		dev_t dev = srcSt.st_dev;
		ino_t ino = srcSt.st_ino;
		bool hadReg = S_ISREG(srcSt.st_mode);
		close(srcFd);
#if MVK_ENABLE_TEST_KNOBS
		st->obsCorruptRefused.fetch_add(1u, std::memory_order_relaxed);
#endif
		if (hadReg && srcSt.st_uid == myUid) {
			mvkPersistQuarantineCorruptShard(st->appDirFd, shardName.c_str(), dev, ino);
		}
		return nullptr;
	}

	const dev_t srcDev = srcSt.st_dev;
	const ino_t srcIno = srcSt.st_ino;
	char cloneName[48];
	uint64_t seq = st->cloneSeq.fetch_add(1u, std::memory_order_relaxed);
	snprintf(cloneName, sizeof(cloneName), "live.%llu.mtlarc", static_cast<unsigned long long>(seq));

	int sessDirFd = st->sessionDir->sessionDirFd;
	bool cloned = (fclonefileat(srcFd, sessDirFd, cloneName, CLONE_NOFOLLOW) == 0);
	if (!cloned) {
		int cloneErr = errno;
		if (cloneErr == ENOTSUP || cloneErr == EXDEV || cloneErr == EPERM) {
			bool writeErr = false;
			cloned = mvkPersistCopyStreamFallback(srcFd, sessDirFd, cloneName, entry.byteSize, writeErr);
			if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		} else {
			if (mvkPersistIsReadOnlyOrSpaceError(cloneErr)) {
				st->writeDisabled.store(true, std::memory_order_release);
			}
			(void)unlinkat(sessDirFd, cloneName, 0);
		}
	}
	close(srcFd);
	if (!cloned) { return nullptr; }

	int cloneFd = openat(sessDirFd, cloneName, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
	if (cloneFd < 0) {
		(void)unlinkat(sessDirFd, cloneName, 0);
		return nullptr;
	}

	struct stat cloneSt{};
	if (fstat(cloneFd, &cloneSt) != 0 || !S_ISREG(cloneSt.st_mode) ||
		cloneSt.st_uid != myUid || cloneSt.st_nlink != 1 ||
		static_cast<uint64_t>(cloneSt.st_size) != entry.byteSize) {
		close(cloneFd);
		(void)unlinkat(sessDirFd, cloneName, 0);
		return nullptr;
	}
	(void)fchmod(cloneFd, 0400);

#if MVK_ENABLE_TEST_KNOBS
	const bool verifySha256 = !st->skipSha256;
#else
	constexpr bool verifySha256 = true;
#endif
	if (verifySha256) {
		uint8_t actualSha[CC_SHA256_DIGEST_LENGTH] = {};
		uint64_t hashedBytes = 0;
		bool hashOk = mvkPersistHashOpenFd(cloneFd, actualSha, hashedBytes) &&
					  (hashedBytes == entry.byteSize) &&
					  (memcmp(actualSha, entry.sha256, CC_SHA256_DIGEST_LENGTH) == 0);
		if (!hashOk) {
			close(cloneFd);
			(void)unlinkat(sessDirFd, cloneName, 0);
#if MVK_ENABLE_TEST_KNOBS
			st->obsCorruptRefused.fetch_add(1u, std::memory_order_relaxed);
#endif
			mvkPersistQuarantineCorruptShard(st->appDirFd, shardName.c_str(), srcDev, srcIno);
			return nullptr;
		}
	}
	close(cloneFd);

	std::string cloneFullPath = st->sessionDir->sessionDirPath + "/" + cloneName;
	id<MTLBinaryArchive> arch = nil;
	@autoreleasepool {
		NSString* nsPath = [NSString stringWithUTF8String: cloneFullPath.c_str()];
		NSURL* url = nsPath ? [NSURL fileURLWithPath: nsPath isDirectory: NO] : nil;
		if (url) {
			MTLBinaryArchiveDescriptor* baDesc = [MTLBinaryArchiveDescriptor new];
			baDesc.url = url;
			NSError* err = nil;
			arch = [st->mtlDevice newBinaryArchiveWithDescriptor: baDesc error: &err];	// +1 retained
			[baDesc release];
		}
	}
	if (!arch) {
		(void)unlinkat(sessDirFd, cloneName, 0);
		return nullptr;
	}

	auto clone = std::make_shared<MVKPersistShardClone>();
	clone->sessionDir = st->sessionDir;
	clone->cloneName.assign(cloneName);
	clone->archive = arch;
	memcpy(clone->sha256, entry.sha256, 32u);
	clone->byteSize = entry.byteSize;
	return clone;
}

static std::shared_ptr<const MVKImmutableShardSnapshot> mvkPersistBuildSnapshot(
	const std::shared_ptr<MVKPersistSessionDir>& sessionDir,
	std::vector<std::shared_ptr<MVKPersistShardClone>>&& shards,
	uint64_t sealEpoch) {

	auto snap = std::make_shared<MVKImmutableShardSnapshot>();
	snap->sessionDir = sessionDir;
	snap->shards = std::move(shards);
	snap->sealEpoch = sealEpoch;
	if (!snap->shards.empty()) {
		@autoreleasepool {
			NSMutableArray<id<MTLBinaryArchive>>* arr = [NSMutableArray arrayWithCapacity: snap->shards.size()];
			for (const auto& s : snap->shards) {
				if (s && s->archive) { [arr addObject: s->archive]; }
			}
			snap->mtlArchivesArray = [arr copy];	// +1 retained immutable NSArray
		}
	}
	return snap;
}


#pragma mark -
#pragma mark Seal-Once Publish, Maintenance, & Cross-App GC

static bool mvkPersistIsValidAppDirName(const char* name) {
	if (!name || !*name) { return false; }
	if (strcmp(name, "tmp") == 0 || name[0] == '.') { return false; }
	unsigned char c = static_cast<unsigned char>(name[0]);
	return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static void mvkPersistSweepUnreferencedShardsInAppDir(int appDirFd, const MVKPersistManifestV1& manifest) {
	if (appDirFd < 0) { return; }
	int dupFd = dup(appDirFd);
	if (dupFd < 0) { return; }
	DIR* d = fdopendir(dupFd);
	if (!d) {
		close(dupFd);
		return;
	}
	rewinddir(d);
	std::vector<std::string> liveNames;
	liveNames.reserve(manifest.generalCount + manifest.rtCount);
	for (uint32_t i = 0; i < manifest.generalCount; ++i) {
		liveNames.push_back(mvkPersistShardFilename(MVKPersistDomain::General, manifest.general[i].sha256));
	}
	for (uint32_t i = 0; i < manifest.rtCount; ++i) {
		liveNames.push_back(mvkPersistShardFilename(MVKPersistDomain::RT, manifest.rt[i].sha256));
	}

	const time_t now = time(nullptr);
	while (struct dirent* ent = readdir(d)) {
		const char* nm = ent->d_name;
		if (strcmp(nm, ".") == 0 || strcmp(nm, "..") == 0) { continue; }
		if (ent->d_type == DT_LNK || ent->d_type == DT_DIR) { continue; }

		if (strncmp(nm, "index_v1.bin.tmp.", 17) == 0) {
			struct stat st{};
			if (fstatat(appDirFd, nm, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode)) {
				if (now > st.st_mtime && (now - st.st_mtime) > kMVKPersistGCGraceSec) {
					(void)unlinkat(appDirFd, nm, 0);
				}
			}
			continue;
		}
		bool isGen = (strncmp(nm, "gen_", 4) == 0);
		bool isRT  = (strncmp(nm, "rt_", 3) == 0);
		if (!isGen && !isRT) { continue; }
		size_t nLen = strlen(nm);
		if (nLen < 7u || strcmp(nm + nLen - 7u, ".mtlarc") != 0) { continue; }

		bool referenced = false;
		for (const auto& ln : liveNames) {
			if (ln == nm) { referenced = true; break; }
		}
		if (!referenced) {
			(void)unlinkat(appDirFd, nm, 0);
		}
	}
	closedir(d);
}

static void mvkPersistRunMaintenanceOnIOQueue(const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st) {
	if (st->rootDirFd < 0 || st->writeDisabled.load(std::memory_order_acquire) ||
		st->abortLateWork.load(std::memory_order_acquire)) {
		return;
	}

	const time_t now = time(nullptr);
	struct stat stampSt{};
	if (fstatat(st->rootDirFd, ".gc.stamp", &stampSt, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(stampSt.st_mode)) {
		if (now >= stampSt.st_mtime && (now - stampSt.st_mtime) < kMVKPersistGCThrottleSec) {
			return;
		}
	}

	// Canonical cross-process flock order: .gc.lock -> alive.lock -> index_v1.bin.lock
	int gcLockFd = mvkPersistOpenOrCreateFileAt(st->rootDirFd, ".gc.lock", O_RDWR, 0600);
	if (gcLockFd < 0) { return; }
	if (flock(gcLockFd, LOCK_EX | LOCK_NB) != 0) {
		close(gcLockFd);
		return;
	}

	// Touch or create .gc.stamp.
	int stampFd = mvkPersistOpenOrCreateFileAt(st->rootDirFd, ".gc.stamp", O_RDWR, 0600);
	if (stampFd >= 0) {
		(void)futimens(stampFd, nullptr);
		close(stampFd);
	}

	// 1. Orphan session sweep under tmp/ (s.* and leftover .evict.*).
	bool dummyWriteErr = false;
	int tmpFd = mvkPersistOpenOrCreateSubdir(st->rootDirFd, "tmp", /*createIfMissing=*/false, dummyWriteErr);
	if (tmpFd >= 0) {
		int dupTmp = dup(tmpFd);
		if (dupTmp >= 0) {
			DIR* td = fdopendir(dupTmp);
			if (td) {
				rewinddir(td);
				while (struct dirent* ent = readdir(td)) {
					const char* nm = ent->d_name;
					if (strcmp(nm, ".") == 0 || strcmp(nm, "..") == 0) { continue; }
					if (ent->d_type == DT_LNK) { continue; }
					bool isSess = (strncmp(nm, "s.", 2) == 0);
					bool isEvict = (strncmp(nm, ".evict.", 7) == 0);
					if (!isSess && !isEvict) { continue; }
					if (st->sessionDir && st->sessionDir->sessionDirName == nm) { continue; }

					int subFd = openat(tmpFd, nm, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
					if (subFd < 0) { continue; }
					if (isSess) {
						int slFd = openat(subFd, "session.lock", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
						if (slFd >= 0) {
							bool acquired = false;
							if (flock(slFd, LOCK_EX | LOCK_NB) == 0) {
								struct stat fSt{}, pSt{};
								if (fstat(slFd, &fSt) == 0 &&
									fstatat(subFd, "session.lock", &pSt, AT_SYMLINK_NOFOLLOW) == 0 &&
									fSt.st_dev == pSt.st_dev && fSt.st_ino == pSt.st_ino) {
									acquired = true;
								}
							}
							if (acquired) {
								mvkPersistRemoveEmptyOrFlatDir(tmpFd, nm, subFd);
							}
							close(slFd);	// close lockFd LAST
						} else if (errno == ENOENT) {
							struct stat dirSt{};
							if (fstat(subFd, &dirSt) == 0 && now > dirSt.st_mtime &&
								(now - dirSt.st_mtime) > kMVKPersistGCGraceSec) {
								mvkPersistRemoveEmptyOrFlatDir(tmpFd, nm, subFd);
							}
						}
					} else {
						// Leftover .evict.* directory from an earlier crashed GC.
						mvkPersistRemoveEmptyOrFlatDir(tmpFd, nm, subFd);
					}
					close(subFd);
				}
				closedir(td);
			} else {
				close(dupTmp);
			}
		}
	}

	// 2. Cross-app LRU GC (enforce kMVKPersistMaxAppDirs and kMVKPersistGlobalCacheBytes).
	struct AppDirInfo {
		std::string name;
		time_t maxMtime = 0;
		uint64_t totalBytes = 0;
	};
	std::vector<AppDirInfo> dirs;
	uint64_t globalBytes = 0;

	int dupRoot = dup(st->rootDirFd);
	if (dupRoot >= 0) {
		DIR* rd = fdopendir(dupRoot);
		if (rd) {
			rewinddir(rd);
			while (struct dirent* ent = readdir(rd)) {
				const char* nm = ent->d_name;
				if (!mvkPersistIsValidAppDirName(nm)) { continue; }
				if (ent->d_type == DT_LNK) { continue; }

				int dFd = openat(st->rootDirFd, nm, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
				if (dFd < 0) { continue; }
				struct stat dSt{};
				if (fstat(dFd, &dSt) != 0 || !S_ISDIR(dSt.st_mode) || dSt.st_uid != geteuid()) {
					close(dFd);
					continue;
				}
				AppDirInfo info;
				info.name.assign(nm);
				info.maxMtime = dSt.st_mtime;

				int dupSub = dup(dFd);
				if (dupSub >= 0) {
					DIR* sd = fdopendir(dupSub);
					if (sd) {
						rewinddir(sd);
						while (struct dirent* fent = readdir(sd)) {
							if (strcmp(fent->d_name, ".") == 0 || strcmp(fent->d_name, "..") == 0) { continue; }
							struct stat fSt{};
							if (fstatat(dFd, fent->d_name, &fSt, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(fSt.st_mode)) {
								if (fSt.st_mtime > info.maxMtime) { info.maxMtime = fSt.st_mtime; }
								info.totalBytes += static_cast<uint64_t>(fSt.st_size);
							}
						}
						closedir(sd);
					} else {
						close(dupSub);
					}
				}
				close(dFd);
				globalBytes += info.totalBytes;
				dirs.push_back(std::move(info));
			}
			closedir(rd);
		} else {
			close(dupRoot);
		}
	}

	if ((dirs.size() > kMVKPersistMaxAppDirs || globalBytes > kMVKPersistGlobalCacheBytes) && tmpFd >= 0) {
		std::sort(dirs.begin(), dirs.end(), [](const AppDirInfo& a, const AppDirInfo& b) {
			if (a.maxMtime != b.maxMtime) { return a.maxMtime < b.maxMtime; }
			return a.totalBytes < b.totalBytes;
		});
		size_t remainingDirs = dirs.size();
		for (const auto& cand : dirs) {
			if (remainingDirs <= kMVKPersistMaxAppDirs && globalBytes <= kMVKPersistGlobalCacheBytes) { break; }
			if (cand.name == st->appDirName) { continue; }
			// Underflow-guarded grace check: skip directories touched in the last 60 seconds.
			if (now <= cand.maxMtime || (now - cand.maxMtime) <= kMVKPersistGCGraceSec) { continue; }

			int candFd = openat(st->rootDirFd, cand.name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
			if (candFd < 0) { continue; }

			// Open alive.lock and index_v1.bin.lock with O_CREAT so crashed half-created dirs are also reaped.
			int aLock = mvkPersistOpenOrCreateFileAt(candFd, "alive.lock", O_RDWR, 0600);
			if (aLock < 0) {
				close(candFd);
				continue;
			}
			if (flock(aLock, LOCK_EX | LOCK_NB) != 0) {
				close(aLock);
				close(candFd);
				continue;
			}
			int iLock = mvkPersistOpenOrCreateFileAt(candFd, "index_v1.bin.lock", O_RDWR, 0600);
			if (iLock < 0) {
				close(aLock);
				close(candFd);
				continue;
			}
			if (flock(iLock, LOCK_EX | LOCK_NB) != 0) {
				close(iLock);
				close(aLock);
				close(candFd);
				continue;
			}

			// Verify inode identity on both lockfiles before atomic move into tmp/.evict.*
			struct stat aFSt{}, aPSt{}, iFSt{}, iPSt{};
			bool locksValid = (fstat(aLock, &aFSt) == 0 &&
							   fstatat(candFd, "alive.lock", &aPSt, AT_SYMLINK_NOFOLLOW) == 0 &&
							   aFSt.st_dev == aPSt.st_dev && aFSt.st_ino == aPSt.st_ino &&
							   fstat(iLock, &iFSt) == 0 &&
							   fstatat(candFd, "index_v1.bin.lock", &iPSt, AT_SYMLINK_NOFOLLOW) == 0 &&
							   iFSt.st_dev == iPSt.st_dev && iFSt.st_ino == iPSt.st_ino);
			if (locksValid) {
				char evictName[64];
				snprintf(evictName, sizeof(evictName), ".evict.%d.%016llx",
						 static_cast<int>(getpid()), static_cast<unsigned long long>(mvkPersistRandom64()));
				if (renameat(st->rootDirFd, cand.name.c_str(), tmpFd, evictName) == 0) {
					mvkPersistRemoveEmptyOrFlatDir(tmpFd, evictName, candFd);
					if (remainingDirs > 0) { --remainingDirs; }
					globalBytes = (globalBytes > cand.totalBytes) ? (globalBytes - cand.totalBytes) : 0u;
				}
			}
			// Close lock FDs strictly LAST.
			close(candFd);
			close(iLock);
			close(aLock);
		}
	}

	if (tmpFd >= 0) { close(tmpFd); }
	flock(gcLockFd, LOCK_UN);
	close(gcLockFd);
}

static bool mvkPersistEnsureWritableDirsOnIOQueue(const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st) {
	if (st->writeDisabled.load(std::memory_order_acquire)) { return false; }
	bool writeErr = false;
	if (st->rootDirFd < 0) {
		int rFd = mvkOpenOrCreateCacheRootDir(st->cacheRootPath, /*createIfMissing=*/true, writeErr);
		if (rFd < 0) {
			if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
			return false;
		}
		st->rootDirFd = rFd;
	}
	if (st->appDirFd < 0) {
		int aFd = mvkPersistOpenOrCreateSubdir(st->rootDirFd, st->appDirName.c_str(), /*createIfMissing=*/true, writeErr);
		if (aFd < 0) {
			if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
			return false;
		}
		st->appDirFd = aFd;
	}
	if (st->aliveLockFd < 0) {
		int alFd = mvkPersistAcquireAliveLockShared(st->appDirFd, writeErr);
		if (alFd < 0) {
			if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
			return false;
		}
		st->aliveLockFd = alFd;
	}
	if (!mvkPersistEnsureSessionDir(st, st->rootDirFd, writeErr)) {
		if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		return false;
	}
	return true;
}

static void mvkPersistPruneMissingShards(int appDirFd,
										 MVKPersistDomain domain,
										 MVKPersistShardEntry entries[kMVKPersistMaxShardsStorage],
										 uint32_t& count) {
	uint32_t out = 0;
	for (uint32_t i = 0; i < count && i < kMVKPersistMaxShardsStorage; ++i) {
		std::string nm = mvkPersistShardFilename(domain, entries[i].sha256);
		struct stat st{};
		if (fstatat(appDirFd, nm.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode)) {
			if (out != i) { entries[out] = entries[i]; }
			++out;
		}
	}
	count = out;
}

static uint64_t mvkPersistSumDomainBytes(const MVKPersistShardEntry entries[kMVKPersistMaxShardsStorage], uint32_t count) {
	uint64_t sum = 0;
	for (uint32_t i = 0; i < count && i < kMVKPersistMaxShardsStorage; ++i) { sum += entries[i].byteSize; }
	return sum;
}

static void mvkPersistEvictDomainToLimits(MVKPersistShardEntry entries[kMVKPersistMaxShardsStorage],
										  uint32_t& count,
										  uint32_t maxShards,
										  uint64_t maxBytes,
										  const uint8_t* protectedSha) {
	while (count > maxShards || mvkPersistSumDomainBytes(entries, count) > maxBytes) {
		if (count <= 1u) { break; }
		uint32_t victim = count;
		for (uint32_t i = 0; i < count; ++i) {
			if (protectedSha && memcmp(entries[i].sha256, protectedSha, 32u) == 0) { continue; }
			if (victim == count ||
				entries[i].lruSeq < entries[victim].lruSeq ||
				(entries[i].lruSeq == entries[victim].lruSeq && entries[i].byteSize < entries[victim].byteSize)) {
				victim = i;
			}
		}
		if (victim == count) { break; }
		for (uint32_t i = victim + 1u; i < count; ++i) { entries[i - 1u] = entries[i]; }
		--count;
	}
}

#if !MVK_MACOS
static void mvkPersistEvictCombinedMobileCap(MVKPersistManifestV1& manifest,
											 MVKPersistDomain protectedDomain,
											 const uint8_t* protectedSha) {
	while (mvkPersistSumDomainBytes(manifest.general, manifest.generalCount) +
		   mvkPersistSumDomainBytes(manifest.rt, manifest.rtCount) > kMVKPersistMaxCombinedBytes) {
		int bestDom = -1;
		uint32_t bestIdx = 0;
		uint64_t bestSeq = UINT64_MAX;
		uint64_t bestSize = UINT64_MAX;
		for (int d = 0; d < 2; ++d) {
			auto* arr = (d == 0) ? manifest.general : manifest.rt;
			uint32_t cnt = (d == 0) ? manifest.generalCount : manifest.rtCount;
			for (uint32_t i = 0; i < cnt; ++i) {
				if (protectedSha && static_cast<int>(protectedDomain) == d &&
					memcmp(arr[i].sha256, protectedSha, 32u) == 0) {
					continue;
				}
				if (bestDom < 0 || arr[i].lruSeq < bestSeq ||
					(arr[i].lruSeq == bestSeq && arr[i].byteSize < bestSize)) {
					bestDom = d;
					bestIdx = i;
					bestSeq = arr[i].lruSeq;
					bestSize = arr[i].byteSize;
				}
			}
		}
		if (bestDom < 0) { break; }
		auto* arr = (bestDom == 0) ? manifest.general : manifest.rt;
		uint32_t& cnt = (bestDom == 0) ? manifest.generalCount : manifest.rtCount;
		for (uint32_t i = bestIdx + 1u; i < cnt; ++i) { arr[i - 1u] = arr[i]; }
		--cnt;
	}
}
#endif

// Seal-Once publish for one domain on _ioQueue.
// MUST ONLY be called on _ioQueue strictly outside all in-process mutex scopes.
static void mvkPersistSealAndPublishDomainOnIOQueue(
	const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st,
	MVKPersistDomain domain,
	bool isShutdown) {

	const size_t domIdx = static_cast<size_t>(domain);
	id<MTLBinaryArchive> detachedArchive = nil;
	std::shared_ptr<MVKBinaryArchiveGate> detachedGate;
	std::shared_ptr<const MVKImmutableShardSnapshot> prevSnap;
	uint32_t detachedAdds = 0;

	// Step A: Detach delta archive & gate under ~15 ns leaf State::lock.
	{
		std::lock_guard<std::mutex> lk(st->lock);
		auto& ds = st->domains[domIdx];
		if (!ds.deltaArchive || !ds.deltaGate || ds.pendingAdds == 0) { return; }
		detachedArchive = ds.deltaArchive;
		ds.deltaArchive = nil;
		detachedGate = std::move(ds.deltaGate);
		detachedAdds = ds.pendingAdds;
		ds.pendingAdds = 0;
		prevSnap = ds.readOnlyShards;
	}
	(void)detachedAdds;

	struct ActiveSealGuard {
		std::atomic<bool>& flag;
		explicit ActiveSealGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_release); }
		~ActiveSealGuard() { flag.store(false, std::memory_order_release); }
	} sealGuard(st->activeSealInProgress);

	// Helper to ensure detachedArchive & detachedGate are ALWAYS released on every exit path.
	auto releaseDetached = [&]() {
		if (detachedArchive) {
			@autoreleasepool {
				[detachedArchive release];
				detachedArchive = nil;
			}
		}
		detachedGate.reset();
	};

	if (st->writeDisabled.load(std::memory_order_acquire) ||
		st->abortLateWork.load(std::memory_order_acquire) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		releaseDetached();
		return;
	}

	// Step B: Ensure writable directories, drain Step-[2b] readers via exclusive ioLock, serialize ONCE,
	// and IMMEDIATELY release detachedArchive (Seal-Once law: zero post-rename reuse!).
	if (!mvkPersistEnsureWritableDirsOnIOQueue(st)) {
		releaseDetached();
		return;
	}

	char serName[64];
	snprintf(serName, sizeof(serName), "ser.%016llx.mtlarc", static_cast<unsigned long long>(mvkPersistRandom64()));
	std::string serFullPath = st->sessionDir->sessionDirPath + "/" + serName;

	BOOL serOK = NO;
	int serPosixErr = 0;
	@autoreleasepool {
		NSString* nsPath = [NSString stringWithUTF8String: serFullPath.c_str()];
		NSURL* serURL = nsPath ? [NSURL fileURLWithPath: nsPath isDirectory: NO] : nil;
		if (serURL) {
			NSError* err = nil;
			{
				std::lock_guard<MVKSharedMutex> ioLk(detachedGate->ioLock);
				detachedGate->serializedGeneration.store(
					detachedGate->addGeneration.load(std::memory_order_acquire) | 1ull,
					std::memory_order_release);
				serOK = [detachedArchive serializeToURL: serURL error: &err];
			}
			if (!serOK && err) {
				if ([err.domain isEqualToString: NSPOSIXErrorDomain]) {
					serPosixErr = static_cast<int>(err.code);
				} else if ([err.domain isEqualToString: NSCocoaErrorDomain]) {
					if (err.code == NSFileWriteNoPermissionError ||
						err.code == NSFileWriteVolumeReadOnlyError ||
						err.code == NSFileWriteOutOfSpaceError) {
						serPosixErr = EROFS;
					}
				}
			}
		}
	}
	// Release detachedArchive immediately after the single serializeToURL: call.
	releaseDetached();

	int sessDirFd = st->sessionDir->sessionDirFd;
	if (!serOK || st->abortLateWork.load(std::memory_order_acquire)) {
		(void)unlinkat(sessDirFd, serName, 0);
		if (serPosixErr != 0 && mvkPersistIsReadOnlyOrSpaceError(serPosixErr)) {
			st->writeDisabled.store(true, std::memory_order_release);
		}
		return;
	}

	// Compute SHA-256 and byteSize of the freshly serialized file via 64 KiB streaming read.
	uint8_t newSha[CC_SHA256_DIGEST_LENGTH] = {};
	uint64_t newSize = 0;
	{
		int serFd = openat(sessDirFd, serName, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
		if (serFd < 0) {
			(void)unlinkat(sessDirFd, serName, 0);
			return;
		}
		struct stat serSt{};
		bool ok = (fstat(serFd, &serSt) == 0 && S_ISREG(serSt.st_mode) &&
				   mvkPersistHashOpenFd(serFd, newSha, newSize));
		close(serFd);
		if (!ok || newSize < 4u || newSize > kMVKPersistMaxShardBytes) {
			(void)unlinkat(sessDirFd, serName, 0);
			return;
		}
	}

	// Step C: Atomic publish under flock(index_v1.bin.lock).
	int idxLockFd = mvkPersistOpenOrCreateFileAt(st->appDirFd, "index_v1.bin.lock", O_RDWR, 0600);
	if (idxLockFd < 0) {
		if (mvkPersistIsReadOnlyOrSpaceError(errno)) {
			st->writeDisabled.store(true, std::memory_order_release);
		}
		(void)unlinkat(sessDirFd, serName, 0);
		return;
	}
	if (!mvkPersistTryFlockExclusiveBounded(idxLockFd, isShutdown ? 500u : 150u)) {
		close(idxLockFd);
		(void)unlinkat(sessDirFd, serName, 0);
		return;
	}

	std::string newShardName = mvkPersistShardFilename(domain, newSha);
	if (renameat(sessDirFd, serName, st->appDirFd, newShardName.c_str()) != 0) {
		if (mvkPersistIsReadOnlyOrSpaceError(errno)) {
			st->writeDisabled.store(true, std::memory_order_release);
		}
		(void)unlinkat(sessDirFd, serName, 0);
		flock(idxLockFd, LOCK_UN);
		close(idxLockFd);
		return;
	}

	// Re-read current manifest under flock to preserve sibling shards (union).
	MVKPersistManifestV1 manifest{};
	time_t prevMtime = 0;
	bool prevCorrupt = false;
	if (!mvkReadManifest(st->appDirFd, st->pipelineCacheUUID, st->compatDigest, manifest, prevMtime, prevCorrupt)) {
		manifest = {};
		memcpy(manifest.pipelineCacheUUID, st->pipelineCacheUUID, 16u);
		memcpy(manifest.compatDigest, st->compatDigest, 32u);
	}
	mvkPersistPruneMissingShards(st->appDirFd, MVKPersistDomain::General, manifest.general, manifest.generalCount);
	mvkPersistPruneMissingShards(st->appDirFd, MVKPersistDomain::RT, manifest.rt, manifest.rtCount);

	uint64_t maxSeq = manifest.lruClock;
	for (uint32_t i = 0; i < manifest.generalCount; ++i) { maxSeq = std::max(maxSeq, manifest.general[i].lruSeq); }
	for (uint32_t i = 0; i < manifest.rtCount; ++i)      { maxSeq = std::max(maxSeq, manifest.rt[i].lruSeq); }
	manifest.lruClock = maxSeq + 1u;

	// Refresh lruSeq of previously loaded shards in this domain if any hit occurred during this session.
	MVKPersistShardEntry* domArr = (domain == MVKPersistDomain::General) ? manifest.general : manifest.rt;
	uint32_t& domCnt = (domain == MVKPersistDomain::General) ? manifest.generalCount : manifest.rtCount;
	if (prevSnap && prevSnap->anyHit.load(std::memory_order_relaxed)) {
		for (const auto& loaded : prevSnap->shards) {
			if (!loaded) { continue; }
			for (uint32_t i = 0; i < domCnt; ++i) {
				if (memcmp(domArr[i].sha256, loaded->sha256, 32u) == 0) {
					domArr[i].lruSeq = manifest.lruClock;
					break;
				}
			}
		}
	}

	// Insert or update the newly published shard.
	uint64_t newShardSeq = ++manifest.lruClock;
	bool updatedExisting = false;
	for (uint32_t i = 0; i < domCnt; ++i) {
		if (memcmp(domArr[i].sha256, newSha, 32u) == 0) {
			domArr[i].byteSize = newSize;
			domArr[i].lruSeq = newShardSeq;
			updatedExisting = true;
			break;
		}
	}
	if (!updatedExisting) {
		if (domCnt >= kMVKPersistMaxShardsStorage) {
			mvkPersistEvictDomainToLimits(domArr, domCnt, kMVKPersistMaxShardsStorage - 1u, kMVKPersistMaxDomainBytes, nullptr);
		}
		if (domCnt < kMVKPersistMaxShardsStorage) {
			auto& slot = domArr[domCnt++];
			memcpy(slot.sha256, newSha, 32u);
			slot.byteSize = newSize;
			slot.lruSeq = newShardSeq;
		}
	}

	// Enforce per-domain and (on mobile) combined byte/shard caps, preserving the new shard.
	mvkPersistEvictDomainToLimits(domArr, domCnt, kMVKPersistEffectiveMaxShards, kMVKPersistMaxDomainBytes, newSha);
#if !MVK_MACOS
	mvkPersistEvictCombinedMobileCap(manifest, domain, newSha);
#endif

	mvkPersistFinalizeManifest(manifest);
	bool writeErr = false;
	bool wroteManifest = mvkPersistWriteManifestAtomic(st->appDirFd, manifest, writeErr);
	if (writeErr) {
		st->writeDisabled.store(true, std::memory_order_release);
	}
	if (wroteManifest) {
		const int64_t nowTs = static_cast<int64_t>(time(nullptr));
		st->lastIndexMtime.store(nowTs, std::memory_order_release);
		st->hydratedIndexMtime.store(nowTs, std::memory_order_release);
		st->lastManifestLruClock.store(manifest.lruClock, std::memory_order_release);
		mvkPersistSweepUnreferencedShardsInAppDir(st->appDirFd, manifest);
#if MVK_ENABLE_TEST_KNOBS
		if (domain == MVKPersistDomain::General) { st->obsSealedGen.fetch_add(1u, std::memory_order_relaxed); }
		else                                     { st->obsSealedRT.fetch_add(1u, std::memory_order_relaxed); }
#endif
	}

	flock(idxLockFd, LOCK_UN);
	close(idxLockFd);

	if (!wroteManifest) { return; }

	// Step D (mid-session only): Synchronized immutable snapshot publish — retain strictly those
	// previously loaded shards whose sha256 survived in the newly written index_v1.bin, plus the
	// newly published shard cloned via the uniform 0400 fclonefileat path.
	if (!isShutdown && !st->shuttingDown.load(std::memory_order_acquire) &&
		!st->underMemoryPressure.load(std::memory_order_acquire)) {
		MVKPersistShardEntry newEntry{};
		memcpy(newEntry.sha256, newSha, 32u);
		newEntry.byteSize = newSize;
		newEntry.lruSeq = newShardSeq;

		std::shared_ptr<MVKPersistShardClone> newClone = mvkPersistLoadVerifiedShardClone(st, domain, newEntry);
		std::vector<std::shared_ptr<MVKPersistShardClone>> nextShards;
		nextShards.reserve(domCnt);
		if (prevSnap) {
			for (const auto& oldClone : prevSnap->shards) {
				if (!oldClone) { continue; }
				bool survived = false;
				for (uint32_t i = 0; i < domCnt; ++i) {
					if (memcmp(domArr[i].sha256, oldClone->sha256, 32u) == 0) {
						survived = true;
						break;
					}
				}
				if (survived && memcmp(oldClone->sha256, newSha, 32u) != 0) {
					nextShards.push_back(oldClone);
				}
			}
		}
		if (newClone) { nextShards.push_back(std::move(newClone)); }

		uint64_t nextEpoch = 0;
		{
			std::lock_guard<std::mutex> lk(st->lock);
			nextEpoch = ++st->domains[domIdx].shardSealEpoch;
		}
		auto nextSnap = mvkPersistBuildSnapshot(st->sessionDir, std::move(nextShards), nextEpoch);
		std::shared_ptr<const MVKImmutableShardSnapshot> replacedSnap;
		{
			std::lock_guard<std::mutex> lk(st->lock);
			if (!st->shuttingDown.load(std::memory_order_acquire) &&
				!st->underMemoryPressure.load(std::memory_order_acquire)) {
				replacedSnap = std::move(st->domains[domIdx].readOnlyShards);
				st->domains[domIdx].readOnlyShards = std::move(nextSnap);
			}
		}
		// Destroy replaced snapshot strictly outside State::lock.
		replacedSnap.reset();
	}

	// Step E: Throttled orphan sweep & cross-app LRU GC.
	mvkPersistRunMaintenanceOnIOQueue(st);
}

// 100%-warm session LRU refresh on shutdown when no new deltas were sealed.
static void mvkPersistRefreshWarmLRUOnIOQueue(const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st) {
	if (st->appDirFd < 0 || st->writeDisabled.load(std::memory_order_acquire) ||
		st->abortLateWork.load(std::memory_order_acquire)) {
		return;
	}
	std::shared_ptr<const MVKImmutableShardSnapshot> snaps[2];
	uint64_t maxHydratedSeq[2] = { 0, 0 };
	{
		std::lock_guard<std::mutex> lk(st->lock);
		for (int i = 0; i < 2; ++i) {
			snaps[i] = st->domains[i].readOnlyShards;
			maxHydratedSeq[i] = st->domains[i].maxHydratedLruSeq;
		}
	}
	bool anyHit = (snaps[0] && snaps[0]->anyHit.load(std::memory_order_relaxed)) ||
				  (snaps[1] && snaps[1]->anyHit.load(std::memory_order_relaxed));
	if (!anyHit) { return; }

	const int64_t now = static_cast<int64_t>(time(nullptr));
	const int64_t lastMtime = st->lastIndexMtime.load(std::memory_order_acquire);
	const int64_t hydMtime = st->hydratedIndexMtime.load(std::memory_order_acquire);
	const uint64_t lruClock = st->lastManifestLruClock.load(std::memory_order_acquire);
	const bool mtimeOld = (lastMtime > 0 && now > lastMtime &&
						   (now - lastMtime) > static_cast<int64_t>(kMVKPersistWarmMtimeTouchSec));
	const bool manifestVeryOld = (hydMtime > 0 && now > hydMtime &&
								  (now - hydMtime) > static_cast<int64_t>(kMVKPersistWarmManifestBumpSec));
	bool lagHigh = false;
	for (int i = 0; i < 2; ++i) {
		if (snaps[i] && snaps[i]->anyHit.load(std::memory_order_relaxed) &&
			lruClock > maxHydratedSeq[i] &&
			(lruClock - maxHydratedSeq[i]) > kMVKPersistWarmLruLagThreshold) {
			lagHigh = true;
		}
	}

	if (mtimeOld && !manifestVeryOld && !lagHigh) {
		(void)utimensat(st->appDirFd, "index_v1.bin", nullptr, AT_SYMLINK_NOFOLLOW);
		st->lastIndexMtime.store(now, std::memory_order_release);
		return;
	}
	if (!manifestVeryOld && !lagHigh) { return; }

	int idxLockFd = mvkPersistOpenOrCreateFileAt(st->appDirFd, "index_v1.bin.lock", O_RDWR, 0600);
	if (idxLockFd < 0) { return; }
	if (!mvkPersistTryFlockExclusiveBounded(idxLockFd, 50u)) {
		close(idxLockFd);
		return;
	}
	MVKPersistManifestV1 manifest{};
	time_t curMtime = 0;
	bool curCorrupt = false;
	if (mvkReadManifest(st->appDirFd, st->pipelineCacheUUID, st->compatDigest, manifest, curMtime, curCorrupt)) {
		++manifest.lruClock;
		bool changed = false;
		for (int d = 0; d < 2; ++d) {
			if (!snaps[d] || !snaps[d]->anyHit.load(std::memory_order_relaxed)) { continue; }
			auto* arr = (d == 0) ? manifest.general : manifest.rt;
			uint32_t cnt = (d == 0) ? manifest.generalCount : manifest.rtCount;
			for (const auto& loaded : snaps[d]->shards) {
				if (!loaded) { continue; }
				for (uint32_t i = 0; i < cnt; ++i) {
					if (memcmp(arr[i].sha256, loaded->sha256, 32u) == 0) {
						arr[i].lruSeq = manifest.lruClock;
						changed = true;
						break;
					}
				}
			}
		}
		if (changed) {
			mvkPersistFinalizeManifest(manifest);
			bool writeErr = false;
			if (mvkPersistWriteManifestAtomic(st->appDirFd, manifest, writeErr)) {
				const int64_t updatedNow = static_cast<int64_t>(time(nullptr));
				st->lastIndexMtime.store(updatedNow, std::memory_order_release);
				st->hydratedIndexMtime.store(updatedNow, std::memory_order_release);
				st->lastManifestLruClock.store(manifest.lruClock, std::memory_order_release);
			}
			if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		}
	}
	flock(idxLockFd, LOCK_UN);
	close(idxLockFd);
}


#pragma mark -
#pragma mark Probe & Record Execution Helpers

static bool mvkPersistProbeImmutableHit(id<MTLDevice> mtlDev,
										MVKPersistRecordKind kind,
										id desc,
										const std::shared_ptr<const MVKImmutableShardSnapshot>& snap) {
	if (!snap || !snap->mtlArchivesArray || snap->mtlArchivesArray.count == 0) { return false; }
	NSError* err = nil;
	if (kind == MVKPersistRecordKind::Render) {
		auto* rDesc = static_cast<MTLRenderPipelineDescriptor*>(desc);
		rDesc.binaryArchives = snap->mtlArchivesArray;
		id<MTLRenderPipelineState> ps = [mtlDev newRenderPipelineStateWithDescriptor: rDesc
																			 options: MTLPipelineOptionFailOnBinaryArchiveMiss
																		  reflection: nil
																			   error: &err];
		rDesc.binaryArchives = nil;
		if (ps) {
			@synchronized (mtlDev) { [ps release]; }
			return true;
		}
	} else if (kind == MVKPersistRecordKind::Mesh) {
		if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
			auto* mDesc = static_cast<MTLMeshRenderPipelineDescriptor*>(desc);
			mDesc.binaryArchives = snap->mtlArchivesArray;
			id<MTLRenderPipelineState> ps = [mtlDev newRenderPipelineStateWithMeshDescriptor: mDesc
																					 options: MTLPipelineOptionFailOnBinaryArchiveMiss
																				  reflection: nil
																					   error: &err];
			mDesc.binaryArchives = nil;
			if (ps) {
				@synchronized (mtlDev) { [ps release]; }
				return true;
			}
		}
	} else {
		auto* cDesc = static_cast<MTLComputePipelineDescriptor*>(desc);
		cDesc.binaryArchives = snap->mtlArchivesArray;
		id<MTLComputePipelineState> ps = [mtlDev newComputePipelineStateWithDescriptor: cDesc
																			   options: MTLPipelineOptionFailOnBinaryArchiveMiss
																			reflection: nil
																				 error: &err];
		cDesc.binaryArchives = nil;
		if (ps) {
			@synchronized (mtlDev) { [ps release]; }
			return true;
		}
	}
	return false;
}

static bool mvkPersistAddToDeltaArchiveLocked(id<MTLDevice> mtlDev,
											  id<MTLBinaryArchive> deltaArch,
											  const std::shared_ptr<MVKBinaryArchiveGate>& deltaGate,
											  MVKPersistRecordKind kind,
											  id desc) {
	std::lock_guard<MVKSharedMutex> ioLk(deltaGate->ioLock);
	const bool hasAdds = (deltaGate->addGeneration.load(std::memory_order_acquire) > 0);
	NSError* err = nil;

	if (kind == MVKPersistRecordKind::Render) {
		auto* rDesc = static_cast<MTLRenderPipelineDescriptor*>(desc);
		if (hasAdds) {
			rDesc.binaryArchives = @[ deltaArch ];
			id<MTLRenderPipelineState> hit = [mtlDev newRenderPipelineStateWithDescriptor: rDesc
																				  options: MTLPipelineOptionFailOnBinaryArchiveMiss
																			   reflection: nil
																					error: &err];
			rDesc.binaryArchives = nil;
			if (hit) {
				@synchronized (mtlDev) { [hit release]; }
				return false;
			}
		}
		rDesc.binaryArchives = nil;
		if ([deltaArch addRenderPipelineFunctionsWithDescriptor: rDesc error: &err]) {
			deltaGate->addGeneration.fetch_add(1u, std::memory_order_release);
			return true;
		}
	} else if (kind == MVKPersistRecordKind::Mesh) {
		if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
			auto* mDesc = static_cast<MTLMeshRenderPipelineDescriptor*>(desc);
			if (hasAdds) {
				mDesc.binaryArchives = @[ deltaArch ];
				id<MTLRenderPipelineState> hit = [mtlDev newRenderPipelineStateWithMeshDescriptor: mDesc
																						  options: MTLPipelineOptionFailOnBinaryArchiveMiss
																					   reflection: nil
																							error: &err];
				mDesc.binaryArchives = nil;
				if (hit) {
					@synchronized (mtlDev) { [hit release]; }
					return false;
				}
			}
			mDesc.binaryArchives = nil;
			if ([deltaArch addMeshRenderPipelineFunctionsWithDescriptor: mDesc error: &err]) {
				deltaGate->addGeneration.fetch_add(1u, std::memory_order_release);
				return true;
			}
		}
	} else {
		auto* cDesc = static_cast<MTLComputePipelineDescriptor*>(desc);
		if (hasAdds) {
			cDesc.binaryArchives = @[ deltaArch ];
			id<MTLComputePipelineState> hit = [mtlDev newComputePipelineStateWithDescriptor: cDesc
																					options: MTLPipelineOptionFailOnBinaryArchiveMiss
																				 reflection: nil
																					  error: &err];
			cDesc.binaryArchives = nil;
			if (hit) {
				@synchronized (mtlDev) { [hit release]; }
				return false;
			}
		}
		cDesc.binaryArchives = nil;
		if ([deltaArch addComputePipelineFunctionsWithDescriptor: cDesc error: &err]) {
			deltaGate->addGeneration.fetch_add(1u, std::memory_order_release);
			return true;
		}
	}
	return false;
}

static void mvkPersistExecuteRecordJobOnIOQueue(const std::shared_ptr<MVKPersistRecordJob>& job) {
	auto& st = job->state;
	struct PendingJobDecrement {
		std::atomic<uint32_t>& cnt;
		~PendingJobDecrement() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
	} decGuard{st->pendingRecordJobs};

	if (st->abortLateWork.load(std::memory_order_acquire) ||
		st->writeDisabled.load(std::memory_order_acquire) ||
		st->underMemoryPressure.load(std::memory_order_acquire) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		return;
	}

	const size_t domIdx = static_cast<size_t>(job->domain);
	std::shared_ptr<const MVKImmutableShardSnapshot> curSnap;
	uint64_t curEpoch = 0;
	id<MTLBinaryArchive> deltaArch = nil;
	std::shared_ptr<MVKBinaryArchiveGate> deltaGate;
	{
		std::lock_guard<std::mutex> lk(st->lock);
		auto& ds = st->domains[domIdx];
		curSnap = ds.readOnlyShards;
		curEpoch = ds.shardSealEpoch;
		if (ds.deltaArchive && ds.deltaGate) {
			deltaArch = [ds.deltaArchive retain];
			deltaGate = ds.deltaGate;
		}
	}

	// Re-probe immutable shards ONLY if a mid-session seal rotated shards since the job's lookup.
	if (curEpoch != job->observedSealEpoch && curSnap) {
		if (mvkPersistProbeImmutableHit(job->mtlDevice, job->kind, job->descCopy, curSnap)) {
			if (deltaArch) { [deltaArch release]; }
			return;
		}
	}
	curSnap.reset();

	// Lazily allocate _deltaArchive strictly outside State::lock, then publish under State::lock.
	if (!deltaArch) {
		id<MTLBinaryArchive> freshArch = nil;
		@autoreleasepool {
			MTLBinaryArchiveDescriptor* baDesc = [MTLBinaryArchiveDescriptor new];
			NSError* err = nil;
			freshArch = [job->mtlDevice newBinaryArchiveWithDescriptor: baDesc error: &err];	// +1 retained
			[baDesc release];
		}
		if (!freshArch) { return; }
		auto freshGate = std::make_shared<MVKBinaryArchiveGate>();
		id<MTLBinaryArchive> discardArch = nil;
		{
			std::lock_guard<std::mutex> lk(st->lock);
			if (st->abortLateWork.load(std::memory_order_acquire) ||
				st->underMemoryPressure.load(std::memory_order_acquire)) {
				discardArch = freshArch;
			} else if (st->domains[domIdx].deltaArchive && st->domains[domIdx].deltaGate) {
				discardArch = freshArch;
				deltaArch = [st->domains[domIdx].deltaArchive retain];
				deltaGate = st->domains[domIdx].deltaGate;
			} else {
				st->domains[domIdx].deltaArchive = freshArch;		// state owns +1
				st->domains[domIdx].deltaGate = freshGate;
				deltaArch = [freshArch retain];						// local +1 for this job
				deltaGate = std::move(freshGate);
			}
		}
		if (discardArch) {
			@autoreleasepool { [discardArch release]; }
			if (!deltaArch) { return; }
		}
	}

	bool added = mvkPersistAddToDeltaArchiveLocked(job->mtlDevice, deltaArch, deltaGate, job->kind, job->descCopy);
	[deltaArch release];
	deltaGate.reset();

	if (!added) { return; }

#if MVK_ENABLE_TEST_KNOBS
	if (job->domain == MVKPersistDomain::General) { st->obsGenRecorded.fetch_add(1u, std::memory_order_relaxed); }
	else                                          { st->obsRTRecorded.fetch_add(1u, std::memory_order_relaxed); }
#endif

	const uint32_t threshold = (job->domain == MVKPersistDomain::General)
		? kMVKPersistSealThresholdGeneral
		: kMVKPersistSealThresholdRT;
	bool shouldSeal = false;
	{
		std::lock_guard<std::mutex> lk(st->lock);
		auto& ds = st->domains[domIdx];
		if (ds.deltaArchive) {
			++ds.pendingAdds;
			shouldSeal = (ds.pendingAdds >= threshold);
		}
	}
	if (shouldSeal) {
		mvkPersistSealAndPublishDomainOnIOQueue(st, job->domain, /*isShutdown=*/false);
	}
}


#pragma mark -
#pragma mark MVKPersistentBinaryArchiveCache Public API

static void mvkPersistComputeCompatDigest(MVKDevice* device,
										  const uint8_t pipelineCacheUUID[VK_UUID_SIZE],
#if MVK_ENABLE_TEST_KNOBS
										  bool noShardIsolation,
#endif
										  uint8_t outDigest[32]) {
#if MVK_ENABLE_TEST_KNOBS
	if (noShardIsolation) {
		memset(outDigest, 0, 32u);
		return;
	}
#endif

	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	mvkPersistSha256UpdateStr(ctx, "mvk_compat_v1");

	// 1. Binary / build provenance.
	uint8_t lcUuid[16] = {};
	uint32_t cpuType = 0u;
	uint32_t cpuSubtype = 0u;
	mvkGetLoadedImageIdentity(lcUuid, cpuType, cpuSubtype);
	mvkPersistSha256UpdateBytes(ctx, lcUuid, sizeof(lcUuid));
	mvkPersistSha256UpdateStr(ctx, "");
	const MVKPhysicalDevice* physDev = device->getPhysicalDevice();
	mvkPersistSha256UpdateBytes(ctx, pipelineCacheUUID, VK_UUID_SIZE);

	// 2. OS, process architecture, and cross-SDK-clean Metal device identity.
	char osVer[128] = {};
	size_t osVerLen = sizeof(osVer) - 1u;
	if (sysctlbyname("kern.osversion", osVer, &osVerLen, nullptr, 0) == 0) {
		osVer[sizeof(osVer) - 1u] = '\0';
		mvkPersistSha256UpdateStr(ctx, osVer);
	} else {
		mvkPersistSha256UpdateStr(ctx, "");
	}
	mvkPersistSha256UpdateU32(ctx, cpuType);
	mvkPersistSha256UpdateU32(ctx, cpuSubtype);

	id<MTLDevice> mtlDevice = physDev->getMTLDevice();
	@autoreleasepool {
		const char* devName = (mtlDevice && mtlDevice.name) ? (mtlDevice.name.UTF8String ?: "") : "";
		mvkPersistSha256UpdateStr(ctx, devName);
		mvkPersistSha256UpdateU64(ctx, mtlDevice ? static_cast<uint64_t>(mtlDevice.registryID) : 0ull);
		mvkPersistSha256UpdateU8(ctx, (mtlDevice && mtlDevice.hasUnifiedMemory) ? 1u : 0u);

		const char* archName = "";
		if (@available(macOS 14.0, iOS 17.0, tvOS 17.0, visionOS 1.0, *)) {
			if (mtlDevice && [mtlDevice respondsToSelector: @selector(architecture)]) {
				MTLArchitecture* arch = mtlDevice.architecture;
				if (arch && arch.name && arch.name.UTF8String) {
					archName = arch.name.UTF8String;
				}
			}
		}
		mvkPersistSha256UpdateStr(ctx, archName);
	}
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(physDev->getMetalFeatures()->mslVersionEnum));

	// 3. Compile/ABI-affecting runtime config & per-VkDevice features.
	const MVKConfiguration& cfg = device->getMVKConfig();
	mvkPersistSha256UpdateU8(ctx, physDev->supportsDescriptorBuffer() ? 1u : 0u);
	mvkPersistSha256UpdateU8(ctx, (device->descriptorBufferState() != nullptr) ? 1u : 0u);
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.prefillMetalCommandBuffers));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.fastMathEnabled));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.useMetalArgumentBuffers));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.texture1DAs2D));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.shaderConversionFlipVertexY));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.useMetalPrivateAPI));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.emulateInt64Atomics));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.enableRobustBufferAccess));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.emulateSamplerReduction));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.emulateSamplerLodBias));
	mvkPersistSha256UpdateU32(ctx, static_cast<uint32_t>(cfg.forcePositionInvariant));
	mvkPersistSha256UpdateU8(ctx, device->robustBufferAccessByDefault() ? 1u : 0u);
	mvkPersistSha256UpdateU8(ctx, device->usesInlineUniformBlockMeta() ? 1u : 0u);
	mvkPersistSha256UpdateU8(ctx, mvkGetSafeSubgroupReduce() ? 1u : 0u);
	mvkPersistSha256UpdateU8(ctx, mvkGetSubgroupOpBarrier() ? 1u : 0u);
	mvkPersistSha256UpdateU32(ctx, mvkAtomic64LockCellsLog2());
	mvkPersistSha256UpdateU8(ctx, mvkAtomic64LockFreeUnsafe() ? 1u : 0u);

	// 4. Test-knob isolation so codegen-altering test arms never poison shipping shards.
#if MVK_ENABLE_TEST_KNOBS
	uint32_t knobBits = 0;
	if (mvkRobustBufferAccessForced())        { knobBits |= (1u << 0); }
	if (mvkRobustBufferAccessTestNoClamp())   { knobBits |= (1u << 1); }
	if (mvkGSTestUseInputTopologyRaster())    { knobBits |= (1u << 2); }
	if (mvkGSTestDisableDirectBind())         { knobBits |= (1u << 3); }
	if (mvkMeshTestNilNoOpFrag())             { knobBits |= (1u << 4); }
	if (mvkSamplerTestNoFCSpecialize())       { knobBits |= (1u << 5); }
	if (mvkSamplerTestNoReduceGather())       { knobBits |= (1u << 6); }
	if (mvkUBOTestNoDeviceDemote())           { knobBits |= (1u << 7); }
	if (mvkSamplerTestPoisonCacheOnCap())     { knobBits |= (1u << 8); }
	if (mvkPipeCacheTestFailGeneralAdd())     { knobBits |= (1u << 9); }
	mvkPersistSha256UpdateU32(ctx, knobBits);
#endif

	CC_SHA256_Final(outDigest, &ctx);
}

MVKPersistentBinaryArchiveCache* MVKPersistentBinaryArchiveCache::createIfEnabled(MVKDevice* device,
																				  const uint8_t pipelineCacheUUID[VK_UUID_SIZE]) {
	if (!device || !device->getPhysicalDevice() || !device->getPhysicalDevice()->getMTLDevice() || !pipelineCacheUUID) {
		return nullptr;
	}
	const MVKConfiguration& cfg = device->getMVKConfig();

	// Precedence 1 & 2: kill switches (zero disk I/O).
	if (cfg.disableBinaryArchives) { return nullptr; }
	if (!cfg.persistentPipelineCache) { return nullptr; }

	// Precedence 3 & 4: MVK_PERSISTENT_PIPELINE_CACHE_DIR override vs default Darwin cache root.
	std::string cacheRootPath;
	const char* envDir = getenv("MVK_PERSISTENT_PIPELINE_CACHE_DIR");
	if (envDir != nullptr) {
		std::string trimmed = mvkPersistTrimAsciiWhitespace(envDir);
		if (mvkPersistIsDisabledDirToken(trimmed)) { return nullptr; }
		if (trimmed[0] != '/') {
			char cwdBuf[PATH_MAX] = {};
			if (!getcwd(cwdBuf, sizeof(cwdBuf)) || cwdBuf[0] != '/') { return nullptr; }
			cacheRootPath = std::string(cwdBuf) + "/" + trimmed;
		} else {
			cacheRootPath = std::move(trimmed);
		}
	} else {
		std::string baseDir = mvkResolveDefaultDarwinCacheBaseDir();
		if (baseDir.empty()) { return nullptr; }
#if MVK_MACOS
		const std::string& bundleId = device->getInstance()->getAppCacheIdentity().bundleId;
		std::string sanitizedBid = mvkSanitizeCachePathComponent(bundleId, 64u, true);
		if (!sanitizedBid.empty()) {
			cacheRootPath = baseDir + "/" + sanitizedBid + "/MoltenVK/pipeline_cache_v1";
		} else {
			cacheRootPath = baseDir + "/MoltenVK/pipeline_cache_v1";
		}
#else
		cacheRootPath = baseDir + "/MoltenVK/pipeline_cache_v1";
#endif
	}

	while (cacheRootPath.size() > 1u && cacheRootPath.back() == '/') { cacheRootPath.pop_back(); }
	if (cacheRootPath.empty() || cacheRootPath.size() > static_cast<size_t>(PATH_MAX - 128)) {
		return nullptr;
	}

	auto st = std::make_shared<State>();
	st->mtlDevice = [device->getPhysicalDevice()->getMTLDevice() retain];
	st->cacheRootPath = std::move(cacheRootPath);
	memcpy(st->pipelineCacheUUID, pipelineCacheUUID, VK_UUID_SIZE);

#if MVK_ENABLE_TEST_KNOBS
	st->skipSha256 = mvkBinArchTestSkipSha256();
	st->noShardIsolation = mvkBinArchTestNoShardIsolation();
	if (const char* obs = mvkPersistentCacheObsFile()) {
		st->obsFilePath.assign(obs);
	}
	mvkPersistComputeCompatDigest(device, pipelineCacheUUID, st->noShardIsolation, st->compatDigest);
	if (st->noShardIsolation) {
		st->appDirName = "shared_unisolated";
	} else {
		const MVKAppCacheIdentity& appId = device->getInstance()->getAppCacheIdentity();
		std::string compatHash16 = mvkPersistHexEncode(st->compatDigest, 8u);
		st->appDirName = appId.appSlug + "_" + appId.appHash16 + "_" + compatHash16;
	}
#else
	mvkPersistComputeCompatDigest(device, pipelineCacheUUID, st->compatDigest);
	{
		const MVKAppCacheIdentity& appId = device->getInstance()->getAppCacheIdentity();
		std::string compatHash16 = mvkPersistHexEncode(st->compatDigest, 8u);
		st->appDirName = appId.appSlug + "_" + appId.appHash16 + "_" + compatHash16;
	}
#endif

	return new MVKPersistentBinaryArchiveCache(std::move(st));
}

MVKPersistentBinaryArchiveCache::MVKPersistentBinaryArchiveCache(std::shared_ptr<State> state)
	: _state(std::move(state)) {}

struct MVK_SCOPED_CAPABILITY MVKPersistUniqueLockCap {
	explicit MVKPersistUniqueLockCap(std::unique_lock<std::mutex>&, std::mutex& m) MVK_ACQUIRE(m) {}
	~MVKPersistUniqueLockCap() MVK_RELEASE() {}
	MVKPersistUniqueLockCap(const MVKPersistUniqueLockCap&) = delete;
	MVKPersistUniqueLockCap& operator=(const MVKPersistUniqueLockCap&) = delete;
};

void MVKPersistentBinaryArchiveCache::ensureHydratedOnce() {
	auto& st = _state;
	{
		std::unique_lock<std::mutex> hlk(st->hydrationLock);
		MVKPersistUniqueLockCap hcap(hlk, st->hydrationLock);
		if (st->hydrationState == MVKPersistHydrationState::Done) { return; }
		if (st->hydrationState == MVKPersistHydrationState::InProgress) {
			st->hydrationCV.wait(hlk, [&]() MVK_REQUIRES(st->hydrationLock) {
				return st->hydrationState == MVKPersistHydrationState::Done;
			});
			return;
		}
		st->hydrationState = MVKPersistHydrationState::InProgress;
	}

	// Unconditionally publish completion on every return path.
	struct HydrationScopeGuard {
		std::shared_ptr<State> st;
		~HydrationScopeGuard() {
			{
				std::lock_guard<std::mutex> hlk(st->hydrationLock);
				st->hydrationState = MVKPersistHydrationState::Done;
			}
			st->hydrationComplete.store(true, std::memory_order_release);
			st->hydrationCV.notify_all();
		}
	} doneGuard{st};

	if (st->shuttingDown.load(std::memory_order_acquire) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		return;
	}

	// Step 4: Read-only root open (ENOENT -> fast return, zero dir creation).
	bool writeErr = false;
	int rootFd = mvkOpenOrCreateCacheRootDir(st->cacheRootPath, /*createIfMissing=*/false, writeErr);
	if (rootFd < 0) {
		if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		return;
	}

	// Step 5: Read-only appDir open (ENOENT -> fast return, zero tmp/ creation).
	int appFd = mvkPersistOpenOrCreateSubdir(rootFd, st->appDirName.c_str(), /*createIfMissing=*/false, writeErr);
	if (appFd < 0) {
		if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		close(rootFd);
		return;
	}

	// Step 6: Acquire shared alive.lock.
	int aliveFd = mvkPersistAcquireAliveLockShared(appFd, writeErr);
	if (aliveFd < 0) {
		if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		close(appFd);
		close(rootFd);
		return;
	}

	st->rootDirFd = rootFd;
	st->appDirFd = appFd;
	st->aliveLockFd = aliveFd;

	// Step 7: Read & strictly validate 880-byte index_v1.bin.
	MVKPersistManifestV1 manifest{};
	time_t idxMtime = 0;
	bool corruptManifest = false;
	bool hasManifest = mvkReadManifest(appFd, st->pipelineCacheUUID, st->compatDigest, manifest, idxMtime, corruptManifest);
	if (corruptManifest) {
#if MVK_ENABLE_TEST_KNOBS
		st->obsCorruptRefused.fetch_add(1u, std::memory_order_relaxed);
#endif
	}
	if (!hasManifest || (manifest.generalCount == 0 && manifest.rtCount == 0)) {
		return;
	}
	st->hydratedIndexMtime.store(static_cast<int64_t>(idxMtime), std::memory_order_release);
	st->lastIndexMtime.store(static_cast<int64_t>(idxMtime), std::memory_order_release);
	st->lastManifestLruClock.store(manifest.lruClock, std::memory_order_release);

	// Step 8: Lazily create refcounted session dir (tmp/s.<pid>.<devRand64>/ + session.lock).
	if (!mvkPersistEnsureSessionDir(st, rootFd, writeErr)) {
		if (writeErr) { st->writeDisabled.store(true, std::memory_order_release); }
		return;
	}

	// Step 9: 100% sequential verified shard loading (fclonefileat + 0400 + 64 KiB CC_SHA256 + Metal load).
	std::vector<std::shared_ptr<MVKPersistShardClone>> loadedShards[2];
	uint64_t maxHydratedSeq[2] = { 0, 0 };
	for (int d = 0; d < 2; ++d) {
		MVKPersistDomain dom = (d == 0) ? MVKPersistDomain::General : MVKPersistDomain::RT;
		const MVKPersistShardEntry* entries = (d == 0) ? manifest.general : manifest.rt;
		uint32_t count = std::min(d == 0 ? manifest.generalCount : manifest.rtCount, kMVKPersistEffectiveMaxShards);
		loadedShards[d].reserve(count);
		for (uint32_t i = 0; i < count; ++i) {
			if (st->shuttingDown.load(std::memory_order_acquire) ||
				st->underMemoryPressure.load(std::memory_order_acquire)) {
				break;
			}
			auto clone = mvkPersistLoadVerifiedShardClone(st, dom, entries[i]);
			if (clone) {
				maxHydratedSeq[d] = std::max(maxHydratedSeq[d], entries[i].lruSeq);
				loadedShards[d].push_back(std::move(clone));
			}
		}
	}

	const size_t totalLoaded = loadedShards[0].size() + loadedShards[1].size();
#if MVK_ENABLE_TEST_KNOBS
	st->obsHydratedGen.store(loadedShards[0].size(), std::memory_order_relaxed);
	st->obsHydratedRT.store(loadedShards[1].size(), std::memory_order_relaxed);
#endif

	// Step 10: Build & publish immutable snapshots under leaf State::lock.
	std::shared_ptr<const MVKImmutableShardSnapshot> newSnaps[2];
	for (int d = 0; d < 2; ++d) {
		if (!loadedShards[d].empty()) {
			newSnaps[d] = mvkPersistBuildSnapshot(st->sessionDir, std::move(loadedShards[d]), 0u);
		}
	}
	std::shared_ptr<const MVKImmutableShardSnapshot> replaced[2];
	{
		std::lock_guard<std::mutex> lk(st->lock);
		if (!st->shuttingDown.load(std::memory_order_acquire) &&
			!st->underMemoryPressure.load(std::memory_order_acquire)) {
			for (int d = 0; d < 2; ++d) {
				replaced[d] = std::move(st->domains[d].readOnlyShards);
				st->domains[d].readOnlyShards = std::move(newSnaps[d]);
				st->domains[d].maxHydratedLruSeq = maxHydratedSeq[d];
			}
		} else {
			replaced[0] = std::move(newSnaps[0]);
			replaced[1] = std::move(newSnaps[1]);
		}
	}
	replaced[0].reset();
	replaced[1].reset();

	// Step 11: Warm index_v1.bin mtime touch when > 3600 s stale (preserve hydratedIndexMtime for > 86400 s bump).
	if (totalLoaded > 0 && !st->writeDisabled.load(std::memory_order_acquire)) {
		const time_t now = time(nullptr);
		if (idxMtime > 0 && now > idxMtime && (now - idxMtime) > kMVKPersistWarmMtimeTouchSec) {
			(void)utimensat(appFd, "index_v1.bin", nullptr, AT_SYMLINK_NOFOLLOW);
			st->lastIndexMtime.store(static_cast<int64_t>(now), std::memory_order_release);
		}
	}

	// Step 12: Mobile memory pressure source (NORMAL | WARN | CRITICAL), zero cancel-handler self-capture.
#if !MVK_MACOS
	if (!st->shuttingDown.load(std::memory_order_acquire)) {
		dispatch_queue_t q = mvkPersistEnsureIOQueue(st);
		dispatch_source_t src = dispatch_source_create(
			DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
			0,
			DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
			q);
		if (src) {
			std::weak_ptr<State> weakSt = st;
			dispatch_source_set_event_handler(src, ^{
				auto lockedSt = weakSt.lock();
				if (!lockedSt) { return; }
				unsigned long flags = dispatch_source_get_data(src);
				if ((flags & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) != 0ul) {
					lockedSt->underMemoryPressure.store(true, std::memory_order_release);
					std::shared_ptr<const MVKImmutableShardSnapshot> dropSnaps[2];
					id<MTLBinaryArchive> dropDeltas[2] = { nil, nil };
					std::shared_ptr<MVKBinaryArchiveGate> dropGates[2];
					{
						std::lock_guard<std::mutex> lk(lockedSt->lock);
						for (int i = 0; i < 2; ++i) {
							dropSnaps[i] = std::move(lockedSt->domains[i].readOnlyShards);
							dropDeltas[i] = lockedSt->domains[i].deltaArchive;
							lockedSt->domains[i].deltaArchive = nil;
							dropGates[i] = std::move(lockedSt->domains[i].deltaGate);
							lockedSt->domains[i].pendingAdds = 0;
						}
					}
					@autoreleasepool {
						for (int i = 0; i < 2; ++i) {
							dropSnaps[i].reset();
							if (dropDeltas[i]) { [dropDeltas[i] release]; }
							dropGates[i].reset();
						}
					}
				} else if ((flags & DISPATCH_MEMORYPRESSURE_NORMAL) != 0ul) {
					lockedSt->underMemoryPressure.store(false, std::memory_order_release);
				}
			});
			dispatch_resume(src);
			bool discard = false;
			{
				std::lock_guard<std::mutex> lk(st->lock);
				if (st->shuttingDown.load(std::memory_order_acquire) || st->memPressureSrc != nil) {
					discard = true;
				} else {
					st->memPressureSrc = src;
				}
			}
			if (discard) {
				dispatch_source_cancel(src);
				dispatch_release(src);
			}
		}
	}
#endif
}

bool MVKPersistentBinaryArchiveCache::isHydrated() const {
	return _state && _state->hydrationComplete.load(std::memory_order_acquire);
}

MVKPersistentBinaryArchiveCache::DomainSnapshot MVKPersistentBinaryArchiveCache::snapshotForLookup(
	MVKPersistDomain domain,
	bool failOnCompileRequired,
	bool directMSLLibraryWithoutAppCache) {

	DomainSnapshot out;
	if (!_state || _state->shuttingDown.load(std::memory_order_acquire) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		return out;
	}
	if (domain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd()) {
		return out;
	}

	if (!failOnCompileRequired) {
		if (__builtin_expect(!_state->hydrationComplete.load(std::memory_order_acquire), 0)) {
			ensureHydratedOnce();
		}
	} else {
		// FAIL_ON_PIPELINE_COMPILE_REQUIRED: NEVER trigger cold disk hydration, and skip if
		// direct precompiled MSL bypassed VkPipelineCache.
		if (directMSLLibraryWithoutAppCache || !_state->hydrationComplete.load(std::memory_order_acquire)) {
			return out;
		}
	}

	const size_t domIdx = static_cast<size_t>(domain);
	out.domain = domain;
	out.state = _state;
	{
		std::lock_guard<std::mutex> lk(_state->lock);
		const auto& ds = _state->domains[domIdx];
		out.immutableShards = ds.readOnlyShards;
		out.sealEpoch = ds.shardSealEpoch;
		if (ds.deltaArchive && ds.deltaGate) {
			out.deltaSnap.archive = [ds.deltaArchive retain];
			out.deltaSnap.gate = ds.deltaGate;
			out.deltaSnap.hasContent = (ds.deltaGate->addGeneration.load(std::memory_order_acquire) > 0);
		}
	}
	return out;
}

id<MTLRenderPipelineState> MVKPersistentBinaryArchiveCache::probeRenderPipeline(
	id<MTLDevice> mtlDev,
	MTLRenderPipelineDescriptor* desc,
	const DomainSnapshot& snap) {

	if (!mtlDev || !desc || !snap.hasArchives() || [MTLCaptureManager sharedCaptureManager].isCapturing) {
		return nil;
	}
	id<MTLRenderPipelineState> hitPS = nil;
	@autoreleasepool {
		NSError* err = nil;

		// Step [2a]: Lock-free immutable shards.
		if (snap.immutableShards && snap.immutableShards->mtlArchivesArray &&
			snap.immutableShards->mtlArchivesArray.count > 0) {
			desc.binaryArchives = snap.immutableShards->mtlArchivesArray;
			hitPS = [mtlDev newRenderPipelineStateWithDescriptor: desc
														 options: MTLPipelineOptionFailOnBinaryArchiveMiss
													  reflection: nil
														   error: &err];
			desc.binaryArchives = nil;
			if (hitPS) {
				snap.immutableShards->anyHit.store(true, std::memory_order_relaxed);
#if MVK_ENABLE_TEST_KNOBS
				if (snap.state) { snap.state->obsDevHits.fetch_add(1u, std::memory_order_relaxed); }
#endif
				return hitPS;
			}
		}

		// Step [2b]: Opportunistic in-session delta probe (strictly gated on addGeneration > 0 & unsealed).
		if (snap.deltaSnap &&
			snap.deltaSnap.gate->addGeneration.load(std::memory_order_acquire) > 0 &&
			snap.deltaSnap.gate->serializedGeneration.load(std::memory_order_acquire) == 0) {
			std::shared_lock<MVKSharedMutex> ioLk(snap.deltaSnap.gate->ioLock, std::try_to_lock);
			if (ioLk.owns_lock() &&
				snap.deltaSnap.gate->serializedGeneration.load(std::memory_order_acquire) == 0) {
				MVKSharedLockCapability ioCap(ioLk, snap.deltaSnap.gate->ioLock);
				desc.binaryArchives = @[ snap.deltaSnap.archive ];
				hitPS = [mtlDev newRenderPipelineStateWithDescriptor: desc
															 options: MTLPipelineOptionFailOnBinaryArchiveMiss
														  reflection: nil
															   error: &err];
				desc.binaryArchives = nil;
			}
			if (hitPS) {
#if MVK_ENABLE_TEST_KNOBS
				if (snap.state) { snap.state->obsDevHits.fetch_add(1u, std::memory_order_relaxed); }
#endif
				return hitPS;
			}
		}
	}

#if MVK_ENABLE_TEST_KNOBS
	if (snap.state) { snap.state->obsDevMisses.fetch_add(1u, std::memory_order_relaxed); }
#endif
	return nil;
}

id<MTLRenderPipelineState> MVKPersistentBinaryArchiveCache::probeMeshPipeline(
	id<MTLDevice> mtlDev,
	MTLMeshRenderPipelineDescriptor* desc,
	const DomainSnapshot& snap) {

	if (!mtlDev || !desc || !snap.hasArchives() || [MTLCaptureManager sharedCaptureManager].isCapturing) {
		return nil;
	}
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
		id<MTLRenderPipelineState> hitPS = nil;
		@autoreleasepool {
			NSError* err = nil;

			// Step [2a]: Lock-free immutable shards.
			if (snap.immutableShards && snap.immutableShards->mtlArchivesArray &&
				snap.immutableShards->mtlArchivesArray.count > 0) {
				desc.binaryArchives = snap.immutableShards->mtlArchivesArray;
				hitPS = [mtlDev newRenderPipelineStateWithMeshDescriptor: desc
																 options: MTLPipelineOptionFailOnBinaryArchiveMiss
															  reflection: nil
																   error: &err];
				desc.binaryArchives = nil;
				if (hitPS) {
					snap.immutableShards->anyHit.store(true, std::memory_order_relaxed);
#if MVK_ENABLE_TEST_KNOBS
					if (snap.state) { snap.state->obsDevHits.fetch_add(1u, std::memory_order_relaxed); }
#endif
					return hitPS;
				}
			}

			// Step [2b]: Opportunistic in-session delta probe (strictly unsealed).
			if (snap.deltaSnap &&
				snap.deltaSnap.gate->addGeneration.load(std::memory_order_acquire) > 0 &&
				snap.deltaSnap.gate->serializedGeneration.load(std::memory_order_acquire) == 0) {
				std::shared_lock<MVKSharedMutex> ioLk(snap.deltaSnap.gate->ioLock, std::try_to_lock);
				if (ioLk.owns_lock() &&
					snap.deltaSnap.gate->serializedGeneration.load(std::memory_order_acquire) == 0) {
					MVKSharedLockCapability ioCap(ioLk, snap.deltaSnap.gate->ioLock);
					desc.binaryArchives = @[ snap.deltaSnap.archive ];
					hitPS = [mtlDev newRenderPipelineStateWithMeshDescriptor: desc
																	 options: MTLPipelineOptionFailOnBinaryArchiveMiss
																  reflection: nil
																	   error: &err];
					desc.binaryArchives = nil;
				}
				if (hitPS) {
#if MVK_ENABLE_TEST_KNOBS
					if (snap.state) { snap.state->obsDevHits.fetch_add(1u, std::memory_order_relaxed); }
#endif
					return hitPS;
				}
			}
		}
	}

#if MVK_ENABLE_TEST_KNOBS
	if (snap.state) { snap.state->obsDevMisses.fetch_add(1u, std::memory_order_relaxed); }
#endif
	return nil;
}

id<MTLComputePipelineState> MVKPersistentBinaryArchiveCache::probeComputePipeline(
	id<MTLDevice> mtlDev,
	MTLComputePipelineDescriptor* desc,
	const DomainSnapshot& snap) {

	if (!mtlDev || !desc || !snap.hasArchives() || [MTLCaptureManager sharedCaptureManager].isCapturing) {
		return nil;
	}
	id<MTLComputePipelineState> hitPS = nil;
	@autoreleasepool {
		NSError* err = nil;

		// Step [2a]: Lock-free immutable shards.
		if (snap.immutableShards && snap.immutableShards->mtlArchivesArray &&
			snap.immutableShards->mtlArchivesArray.count > 0) {
			desc.binaryArchives = snap.immutableShards->mtlArchivesArray;
			hitPS = [mtlDev newComputePipelineStateWithDescriptor: desc
														  options: MTLPipelineOptionFailOnBinaryArchiveMiss
													   reflection: nil
															error: &err];
			desc.binaryArchives = nil;
			if (hitPS) {
				snap.immutableShards->anyHit.store(true, std::memory_order_relaxed);
#if MVK_ENABLE_TEST_KNOBS
				if (snap.state) { snap.state->obsDevHits.fetch_add(1u, std::memory_order_relaxed); }
#endif
				return hitPS;
			}
		}

		// Step [2b]: Opportunistic in-session delta probe (strictly unsealed).
		if (snap.deltaSnap &&
			snap.deltaSnap.gate->addGeneration.load(std::memory_order_acquire) > 0 &&
			snap.deltaSnap.gate->serializedGeneration.load(std::memory_order_acquire) == 0) {
			std::shared_lock<MVKSharedMutex> ioLk(snap.deltaSnap.gate->ioLock, std::try_to_lock);
			if (ioLk.owns_lock() &&
				snap.deltaSnap.gate->serializedGeneration.load(std::memory_order_acquire) == 0) {
				MVKSharedLockCapability ioCap(ioLk, snap.deltaSnap.gate->ioLock);
				desc.binaryArchives = @[ snap.deltaSnap.archive ];
				hitPS = [mtlDev newComputePipelineStateWithDescriptor: desc
															  options: MTLPipelineOptionFailOnBinaryArchiveMiss
														   reflection: nil
																error: &err];
				desc.binaryArchives = nil;
			}
			if (hitPS) {
#if MVK_ENABLE_TEST_KNOBS
				if (snap.state) { snap.state->obsDevHits.fetch_add(1u, std::memory_order_relaxed); }
#endif
				return hitPS;
			}
		}
	}

#if MVK_ENABLE_TEST_KNOBS
	if (snap.state) { snap.state->obsDevMisses.fetch_add(1u, std::memory_order_relaxed); }
#endif
	return nil;
}

static void mvkPersistEnqueueRecordImpl(const std::shared_ptr<MVKPersistentBinaryArchiveCache::State>& st,
										MVKPersistDomain domain,
										MVKPersistRecordKind kind,
										id descCopy,
										uint64_t observedSealEpoch) {
	if (!st || !descCopy) {
		if (descCopy) {
			@autoreleasepool { [descCopy release]; }
		}
		return;
	}
	// Require hydrationComplete == true so ensureHydratedOnce() strictly happens-before any
	// _ioQueue task touching POSIX directory/session handles (prevents capture-toggle races).
	if (!st->hydrationComplete.load(std::memory_order_acquire) ||
		st->writeDisabled.load(std::memory_order_acquire) ||
		st->shuttingDown.load(std::memory_order_acquire) ||
		st->underMemoryPressure.load(std::memory_order_acquire) ||
		(domain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd()) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		@autoreleasepool {
			@synchronized (st->mtlDevice) {
				[descCopy release];
			}
		}
		return;
	}

	uint32_t prev = st->pendingRecordJobs.fetch_add(1u, std::memory_order_acq_rel);
	if (prev >= kMVKPersistMaxPendingRecordJobs) {
		st->pendingRecordJobs.fetch_sub(1u, std::memory_order_acq_rel);
		@autoreleasepool {
			@synchronized (st->mtlDevice) {
				[descCopy release];
			}
		}
		return;
	}

	auto job = std::make_shared<MVKPersistRecordJob>(st, st->mtlDevice, descCopy, domain, kind, observedSealEpoch);
	dispatch_queue_t q = mvkPersistEnsureIOQueue(st);
	dispatch_async(q, ^{
		@autoreleasepool {
			mvkPersistExecuteRecordJobOnIOQueue(job);
		}
	});
}

void MVKPersistentBinaryArchiveCache::enqueueRecordRender(MVKPersistDomain domain,
														  MTLRenderPipelineDescriptor* desc,
														  uint64_t observedSealEpoch) {
	if (!_state || !desc) { return; }
	if (!_state->hydrationComplete.load(std::memory_order_acquire) ||
		_state->writeDisabled.load(std::memory_order_acquire) ||
		_state->shuttingDown.load(std::memory_order_acquire) ||
		_state->underMemoryPressure.load(std::memory_order_acquire) ||
		(domain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd()) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		return;
	}
	MTLRenderPipelineDescriptor* copy = [desc copy];
	if (!copy) { return; }
	copy.binaryArchives = nil;
	mvkPersistEnqueueRecordImpl(_state, domain, MVKPersistRecordKind::Render, copy, observedSealEpoch);
}

void MVKPersistentBinaryArchiveCache::enqueueRecordMesh(MVKPersistDomain domain,
														MTLMeshRenderPipelineDescriptor* desc,
														uint64_t observedSealEpoch) {
	if (!_state || !desc) { return; }
	if (!_state->hydrationComplete.load(std::memory_order_acquire) ||
		_state->writeDisabled.load(std::memory_order_acquire) ||
		_state->shuttingDown.load(std::memory_order_acquire) ||
		_state->underMemoryPressure.load(std::memory_order_acquire) ||
		(domain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd()) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		return;
	}
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
		MTLMeshRenderPipelineDescriptor* copy = [desc copy];
		if (!copy) { return; }
		copy.binaryArchives = nil;
		mvkPersistEnqueueRecordImpl(_state, domain, MVKPersistRecordKind::Mesh, copy, observedSealEpoch);
	}
}

void MVKPersistentBinaryArchiveCache::enqueueRecordCompute(MVKPersistDomain domain,
														   MTLComputePipelineDescriptor* desc,
														   uint64_t observedSealEpoch) {
	if (!_state || !desc) { return; }
	if (!_state->hydrationComplete.load(std::memory_order_acquire) ||
		_state->writeDisabled.load(std::memory_order_acquire) ||
		_state->shuttingDown.load(std::memory_order_acquire) ||
		_state->underMemoryPressure.load(std::memory_order_acquire) ||
		(domain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd()) ||
		[MTLCaptureManager sharedCaptureManager].isCapturing) {
		return;
	}
	MTLComputePipelineDescriptor* copy = [desc copy];
	if (!copy) { return; }
	copy.binaryArchives = nil;
	mvkPersistEnqueueRecordImpl(_state, domain, MVKPersistRecordKind::Compute, copy, observedSealEpoch);
}

#if MVK_ENABLE_TEST_KNOBS
void MVKPersistentBinaryArchiveCache::noteAppHit(MVKPersistDomain) {
	if (_state) {
		_state->obsAppHits.fetch_add(1u, std::memory_order_relaxed);
	}
}
#endif

void MVKPersistentBinaryArchiveCache::shutdownAndDestroy() {
	auto st = std::move(_state);
	if (st) {
		// Determine whether this device performed zero pending I/O work (0-PSO or fresh 100%-warm exit).
		const bool noPendingJobs = (st->pendingRecordJobs.load(std::memory_order_acquire) == 0);
		const bool ioInit = st->ioQueueInitialized.load(std::memory_order_acquire);
		const bool hydrated = st->hydrationComplete.load(std::memory_order_acquire);
		bool zeroWorkFastExit = false;
		if (noPendingJobs && !ioInit) {
			if (!hydrated) {
				zeroWorkFastExit = true;
			} else {
				bool hasPendingDelta = false;
				bool anyHit = false;
				bool lagHigh = false;
				const uint64_t lruClock = st->lastManifestLruClock.load(std::memory_order_acquire);
				{
					std::lock_guard<std::mutex> lk(st->lock);
					for (int i = 0; i < 2; ++i) {
						if (st->domains[i].pendingAdds > 0) { hasPendingDelta = true; }
						if (st->domains[i].readOnlyShards &&
							st->domains[i].readOnlyShards->anyHit.load(std::memory_order_relaxed)) {
							anyHit = true;
							if (lruClock > st->domains[i].maxHydratedLruSeq &&
								(lruClock - st->domains[i].maxHydratedLruSeq) > kMVKPersistWarmLruLagThreshold) {
								lagHigh = true;
							}
						}
					}
				}
				const int64_t now = static_cast<int64_t>(time(nullptr));
				const int64_t lastMtime = st->lastIndexMtime.load(std::memory_order_acquire);
				const int64_t hydMtime = st->hydratedIndexMtime.load(std::memory_order_acquire);
				const bool mtimeFresh = (lastMtime == 0) ||
										(now >= lastMtime && (now - lastMtime) <= static_cast<int64_t>(kMVKPersistWarmMtimeTouchSec));
				const bool manifestVeryOld = (hydMtime > 0 && now > hydMtime &&
											  (now - hydMtime) > static_cast<int64_t>(kMVKPersistWarmManifestBumpSec));
				const bool needsWarmRefresh = anyHit && (!mtimeFresh || manifestVeryOld || lagHigh);
				zeroWorkFastExit = (!hasPendingDelta && !needsWarmRefresh);
			}
		}

		st->shuttingDown.store(true, std::memory_order_release);

#if !MVK_MACOS
		dispatch_source_t srcToCancel = nil;
		{
			std::lock_guard<std::mutex> lk(st->lock);
			srcToCancel = st->memPressureSrc;
			st->memPressureSrc = nil;
		}
		if (srcToCancel) {
			dispatch_source_cancel(srcToCancel);
			dispatch_release(srcToCancel);
		}
#endif

		if (!zeroWorkFastExit) {
			auto waiter = std::make_shared<MVKPersistFlushWaiter>();
			dispatch_queue_t q = mvkPersistEnsureIOQueue(st);
			dispatch_async(q, ^{
				@autoreleasepool {
					// A flush that only reaches the queue after the bounded wait below gave up can no
					// longer be awaited, so it skips its seal / warm-LRU I/O; the waiter is still signaled.
					if ( !st->abortLateWork.load(std::memory_order_acquire) ) {
						bool sealedAny = false;
						{
							bool hasGen = false, hasRT = false;
							{
								std::lock_guard<std::mutex> lk(st->lock);
								hasGen = (st->domains[0].deltaArchive != nil && st->domains[0].pendingAdds > 0);
								hasRT  = (st->domains[1].deltaArchive != nil && st->domains[1].pendingAdds > 0);
							}
							if (hasGen) {
								mvkPersistSealAndPublishDomainOnIOQueue(st, MVKPersistDomain::General, /*isShutdown=*/true);
								sealedAny = true;
							}
							if (hasRT) {
								mvkPersistSealAndPublishDomainOnIOQueue(st, MVKPersistDomain::RT, /*isShutdown=*/true);
								sealedAny = true;
							}
						}
						if (!sealedAny) {
							mvkPersistRefreshWarmLRUOnIOQueue(st);
						}
					}
				}
				{
					std::lock_guard<std::mutex> wlk(waiter->mtx);
					waiter->done = true;
				}
				waiter->cv.notify_all();
			});

			bool completed = false;
			{
				std::unique_lock<std::mutex> wlk(waiter->mtx);
				completed = waiter->cv.wait_for(
					wlk,
					std::chrono::milliseconds(kMVKPersistShutdownDrainMs),
					[&]() MVK_REQUIRES(waiter->mtx) { return waiter->done; });
				if (!completed && st->activeSealInProgress.load(std::memory_order_acquire)) {
					completed = waiter->cv.wait_for(
						wlk,
						std::chrono::milliseconds(kMVKPersistShutdownSealExtendMs),
						[&]() MVK_REQUIRES(waiter->mtx) { return waiter->done; });
				}
			}
			if (!completed) {
				st->abortLateWork.store(true, std::memory_order_release);
			}
		}

#if MVK_ENABLE_TEST_KNOBS
		if (!st->obsFilePath.empty()) {
			char line[512];
			int n = snprintf(
				line, sizeof(line),
				"PERSIST app_hit=%llu dev_hit=%llu dev_miss=%llu gen_rec=%llu rt_rec=%llu "
				"hydrated_gen=%llu hydrated_rt=%llu sealed_gen=%llu sealed_rt=%llu "
				"corrupt_refused=%llu write_disabled=%d app_dir=%s\n",
				static_cast<unsigned long long>(st->obsAppHits.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsDevHits.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsDevMisses.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsGenRecorded.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsRTRecorded.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsHydratedGen.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsHydratedRT.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsSealedGen.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsSealedRT.load(std::memory_order_relaxed)),
				static_cast<unsigned long long>(st->obsCorruptRefused.load(std::memory_order_relaxed)),
				st->writeDisabled.load(std::memory_order_acquire) ? 1 : 0,
				st->appDirName.c_str());
			if (n > 0) {
				size_t len = static_cast<size_t>(std::min(n, static_cast<int>(sizeof(line) - 1u)));
				std::string rec(line, len);
				if (rec.empty() || rec.back() != '\n') { rec.push_back('\n'); }
				mvkPersistEmitObsRecord(st->obsFilePath, rec);
			}
		}
#endif
	}
	delete this;
}
