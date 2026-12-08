#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            // Headless VM runners without a Metal GPU (e.g., virtualized CI) still verify compilation.
            std::printf("test_smoke: no Metal device (compile-only pass)\n");
            return 0;
        }
        NSString* src = @"#include <metal_stdlib>\n"
                        @"using namespace metal;\n"
                        @"kernel void vec_add(device const float* a [[buffer(0)]],\n"
                        @"                    device const float* b [[buffer(1)]],\n"
                        @"                    device float* c       [[buffer(2)]],\n"
                        @"                    uint i [[thread_position_in_grid]]) {\n"
                        @"    c[i] = a[i] + b[i];\n"
                        @"}\n";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            std::fprintf(stderr, "shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"vec_add"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "pipeline failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        constexpr uint32_t N = 64;
        id<MTLBuffer> bufA = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        auto* a = static_cast<float*>([bufA contents]);
        auto* b = static_cast<float*>([bufB contents]);
        for (uint32_t i = 0; i < N; ++i) {
            a[i] = static_cast<float>(i);
            b[i] = static_cast<float>(2 * i + 1);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBuffer:bufC offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        auto* c = static_cast<float*>([bufC contents]);
        for (uint32_t i = 0; i < N; ++i) {
            float expected = static_cast<float>(3 * i + 1);
            if (std::fabs(c[i] - expected) > 1e-6f) {
                std::fprintf(stderr, "mismatch at %u: got %f expected %f\n", i, c[i], expected);
                return 1;
            }
        }
        std::printf("test_smoke: PASS on %s (%u elements)\n", [[dev name] UTF8String], N);
        return 0;
    }
}
