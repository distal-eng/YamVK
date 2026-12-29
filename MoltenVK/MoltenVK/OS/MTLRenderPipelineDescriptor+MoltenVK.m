/*
 * MTLRenderPipelineDescriptor+MoltenVK.m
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
#include "MTLRenderPipelineDescriptor+MoltenVK.h"
#include "MVKCommonEnvironment.h"
#include "mvk_datatypes.h"

#if MVK_USE_METAL_PRIVATE_API

// These properties aren't public yet.
@interface MTLRenderPipelineDescriptor ()

@property(nonatomic, readwrite) NSUInteger sampleMask;
@property(nonatomic, readwrite) float sampleCoverage;

- (BOOL)isLogicOperationEnabled;
- (void)setLogicOperationEnabled: (BOOL)enable;
- (MTLLogicOperation)logicOperation;
- (void)setLogicOperation: (MTLLogicOperation)op;

@end

@interface MTLMeshRenderPipelineDescriptor ()

@property(nonatomic, readwrite) NSUInteger sampleMask;

- (BOOL)isLogicOperationEnabled;
- (void)setLogicOperationEnabled: (BOOL)enable;
- (MTLLogicOperation)logicOperation;
- (void)setLogicOperation: (MTLLogicOperation)op;

@end
#endif

@implementation MTLRenderPipelineDescriptor (MoltenVK)

-(NSUInteger) sampleMaskMVK {
#if MVK_USE_METAL_PRIVATE_API
	if ( [self respondsToSelector: @selector(sampleMask)] ) { return self.sampleMask; }
#endif
	return 0xFFFFFFFFFFFFFFFFULL;
}

-(void) setSampleMaskMVK: (NSUInteger) mask {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector: @selector(setSampleMask:)]) { self.sampleMask = mask; }
#endif
}

- (BOOL)isLogicOperationEnabledMVK {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(isLogicOperationEnabled)]) {
		return [self isLogicOperationEnabled];
	}
#endif
	return NO;
}

- (void)setLogicOperationEnabledMVK: (BOOL)enable {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(setLogicOperationEnabled:)]) {
		[self setLogicOperationEnabled: enable];
	}
#endif
}

- (NSUInteger)logicOperationMVK {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(logicOperation)]) {
		return [self logicOperation];
	}
#endif
	return 2 /* MTLLogicOperationCopy */;
}

- (void)setLogicOperationMVK: (NSUInteger)op {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(setLogicOperation:)]) {
		[self setLogicOperation: (MTLLogicOperation)op];
	}
#endif
}

- (BOOL)supportsSampleMaskMVK {
#if MVK_USE_METAL_PRIVATE_API
	return [self respondsToSelector:@selector(setSampleMask:)];
#else
	return NO;
#endif
}

- (BOOL)supportsLogicOperationMVK {
#if MVK_USE_METAL_PRIVATE_API
	return [self respondsToSelector:@selector(setLogicOperationEnabled:)] &&
		   [self respondsToSelector:@selector(setLogicOperation:)];
#else
	return NO;
#endif
}

@end

@implementation MTLMeshRenderPipelineDescriptor (MoltenVK)

-(NSUInteger) sampleMaskMVK {
#if MVK_USE_METAL_PRIVATE_API
	if ( [self respondsToSelector: @selector(sampleMask)] ) { return self.sampleMask; }
#endif
	return 0xFFFFFFFFFFFFFFFFULL;
}

-(void) setSampleMaskMVK: (NSUInteger) mask {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector: @selector(setSampleMask:)]) { self.sampleMask = mask; }
#endif
}

- (BOOL)isLogicOperationEnabledMVK {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(isLogicOperationEnabled)]) {
		return [self isLogicOperationEnabled];
	}
#endif
	return NO;
}

- (void)setLogicOperationEnabledMVK: (BOOL)enable {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(setLogicOperationEnabled:)]) {
		[self setLogicOperationEnabled: enable];
	}
#endif
}

- (NSUInteger)logicOperationMVK {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(logicOperation)]) {
		return [self logicOperation];
	}
#endif
	return 2 /* MTLLogicOperationCopy */;
}

- (void)setLogicOperationMVK: (NSUInteger)op {
#if MVK_USE_METAL_PRIVATE_API
	if ([self respondsToSelector:@selector(setLogicOperation:)]) {
		[self setLogicOperation: (MTLLogicOperation)op];
	}
#endif
}

- (BOOL)supportsSampleMaskMVK {
#if MVK_USE_METAL_PRIVATE_API
	return [self respondsToSelector:@selector(setSampleMask:)];
#else
	return NO;
#endif
}

- (BOOL)supportsLogicOperationMVK {
#if MVK_USE_METAL_PRIVATE_API
	return [self respondsToSelector:@selector(setLogicOperationEnabled:)] &&
		   [self respondsToSelector:@selector(setLogicOperation:)];
#else
	return NO;
#endif
}

@end
