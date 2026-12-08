#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc > 1 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("qwen4-metal 0.1.0-bootstrap\n");
            return 0;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "qwen4-metal: no Metal device available\n");
            return 1;
        }
        std::printf("qwen4-metal: device=%s maxBufferLength=%lluMB unified=%s\n",
                    [[dev name] UTF8String],
                    static_cast<unsigned long long>([dev maxBufferLength] / (1024ULL * 1024ULL)),
                    [dev hasUnifiedMemory] ? "yes" : "no");
        return 0;
    }
}
