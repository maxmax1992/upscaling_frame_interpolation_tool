// vtenhance: AVAssetReader decode -> VideoToolbox frame-rate conversion (source res) -> MetalFX/Lanczos upscale
// -> hardware HEVC encode. Video only; enhance.py drives it (scene cuts, audio mux, metrics).
// Args via NSUserDefaults: -in F -out F.mov -srcNum 30 -srcDen 1 -dstNum 60 -dstDen 1 -width 3840 -height 2160
//   [-start SEC -duration SEC] [-cuts FILE (sorted source timestamps, in seconds, of frames starting a shot)] [-quality 0..1] [-frcQuality YES] [-scaler metalfx|lanczos]
#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalFX/MetalFX.h>

static void die(NSString *m) { fprintf(stderr, "vtenhance: %s\n", m.UTF8String); exit(1); }

int main(void) {
    @autoreleasepool {
        NSUserDefaults *a = NSUserDefaults.standardUserDefaults;
        NSString *inPath = [a stringForKey:@"in"], *outPath = [a stringForKey:@"out"];
        long srcNum = [a integerForKey:@"srcNum"], srcDen = [a integerForKey:@"srcDen"] ?: 1;
        long dstNum = [a integerForKey:@"dstNum"], dstDen = [a integerForKey:@"dstDen"] ?: 1;
        int W = (int)[a integerForKey:@"width"], H = (int)[a integerForKey:@"height"];
        double quality = [a objectForKey:@"quality"] ? [a doubleForKey:@"quality"] : 0.75;
        if (!inPath || !outPath || !srcNum || !dstNum || !W || !H) die(@"missing args");
        NSArray<NSString *> *cuts = [a stringForKey:@"cuts"] ? [[[NSString stringWithContentsOfFile:[a stringForKey:@"cuts"]
            encoding:NSUTF8StringEncoding error:nil] componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]
            filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"length > 0"]] : @[];

        // ---- decode straight to half-float RGBA, the only format the FRC processor takes
        const OSType fmt = kCVPixelFormatType_64RGBAHalf;
        AVURLAsset *asset = [AVURLAsset assetWithURL:[NSURL fileURLWithPath:inPath]];
        __block AVAssetTrack *track = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray *t, NSError *e) { track = t.firstObject; dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (!track) die(@"no video track");
        NSError *err = nil;
        AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&err];
        if ([a objectForKey:@"start"] || [a objectForKey:@"duration"])
            reader.timeRange = CMTimeRangeMake(CMTimeMakeWithSeconds([a doubleForKey:@"start"], 600000),
                [a objectForKey:@"duration"] ? CMTimeMakeWithSeconds([a doubleForKey:@"duration"], 600000) : kCMTimePositiveInfinity);
        AVAssetReaderTrackOutput *rout = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:@{
            (id)kCVPixelBufferPixelFormatTypeKey: @(fmt), (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES}];
        rout.alwaysCopiesSampleData = NO;
        [reader addOutput:rout];
        if (![reader startReading]) die(reader.error.description);
        CGSize sz = track.naturalSize; int w = sz.width, h = sz.height;

        // ---- frame-rate conversion session at source resolution
        VTFrameRateConversionConfiguration *cfg = [[VTFrameRateConversionConfiguration alloc] initWithFrameWidth:w frameHeight:h usePrecomputedFlow:NO
            qualityPrioritization:[a boolForKey:@"frcQuality"] ? VTFrameRateConversionConfigurationQualityPrioritizationQuality
                                                             : VTFrameRateConversionConfigurationQualityPrioritizationNormal
            revision:VTFrameRateConversionConfiguration.defaultRevision];
        VTFrameProcessor *frc = [VTFrameProcessor new];
        if (!cfg || ![frc startSessionWithConfiguration:cfg error:&err]) die([NSString stringWithFormat:@"FRC session: %@", err]);
        CVPixelBufferPoolRef mids = NULL;
        NSMutableDictionary *pa = [cfg.destinationPixelBufferAttributes mutableCopy];
        pa[(id)kCVPixelBufferWidthKey] = @(w); pa[(id)kCVPixelBufferHeightKey] = @(h); pa[(id)kCVPixelBufferPixelFormatTypeKey] = @(fmt);
        CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)pa, &mids);

        // ---- hardware HEVC writer
        [NSFileManager.defaultManager removeItemAtPath:outPath error:nil];
        AVAssetWriter *writer = [AVAssetWriter assetWriterWithURL:[NSURL fileURLWithPath:outPath] fileType:AVFileTypeQuickTimeMovie error:&err];
        if (!writer) die(err.description);
        NSDictionary *color = @{AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2};
        AVAssetWriterInput *vin = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:@{
            AVVideoCodecKey: AVVideoCodecTypeHEVC, AVVideoWidthKey: @(W), AVVideoHeightKey: @(H), AVVideoColorPropertiesKey: color,
            AVVideoCompressionPropertiesKey: @{AVVideoQualityKey: @(quality), AVVideoExpectedSourceFrameRateKey: @((double)dstNum / dstDen),
                                               AVVideoMaxKeyFrameIntervalDurationKey: @2, AVVideoAllowFrameReorderingKey: @YES}}];
        vin.expectsMediaDataInRealTime = NO;
        vin.mediaTimeScale = (CMTimeScale)dstNum;
        AVAssetWriterInputPixelBufferAdaptor *ad = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:vin
            sourcePixelBufferAttributes:@{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA), (id)kCVPixelBufferWidthKey: @(W),
                                          (id)kCVPixelBufferHeightKey: @(H), (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                                          (id)kCVPixelBufferMetalCompatibilityKey: @YES}];
        [writer addInput:vin];
        writer.movieFragmentInterval = CMTimeMake(10, 1);  // playable while still being written (and after a crash)
        if (![writer startWriting]) die(writer.error.description);
        [writer startSessionAtSourceTime:kCMTimeZero];

        // ---- upscale RGBA16F at source res -> BGRA8 at target res: MetalFX spatial (edge-adaptive, sharper) or MPS Lanczos
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CVMetalTextureCacheRef tc; CVMetalTextureCacheCreate(NULL, NULL, dev, NULL, &tc);
        MPSImageLanczosScale *lz = [[MPSImageLanczosScale alloc] initWithDevice:dev];
        id<MTLFXSpatialScaler> mfx = nil; id<MTLTexture> mfxOut = nil;
        if (![[a stringForKey:@"scaler"] isEqual:@"lanczos"]) {
            MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
            sd.inputWidth = w; sd.inputHeight = h; sd.outputWidth = W; sd.outputHeight = H;
            sd.colorTextureFormat = MTLPixelFormatRGBA16Float; sd.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
            sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;  // gamma-encoded SDR
            if (!(mfx = [sd newSpatialScalerWithDevice:dev])) die(@"MetalFX spatial scaler unavailable, use -scaler lanczos");
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
            td.usage = mfx.outputTextureUsage; td.storageMode = MTLStorageModePrivate;
            mfxOut = [dev newTextureWithDescriptor:td];  // MetalFX wants its own usage flags; blit into the encoder's buffer after
        }
        void (^emit)(CVPixelBufferRef, long) = ^(CVPixelBufferRef src, long g) {
            CVPixelBufferRef dst = NULL;
            while (!vin.readyForMoreMediaData) usleep(500);
            if (CVPixelBufferPoolCreatePixelBuffer(NULL, ad.pixelBufferPool, &dst)) die(@"no output buffer");
            CVMetalTextureRef ts, td;
            CVMetalTextureCacheCreateTextureFromImage(NULL, tc, src, NULL, MTLPixelFormatRGBA16Float, w, h, 0, &ts);
            CVMetalTextureCacheCreateTextureFromImage(NULL, tc, dst, NULL, MTLPixelFormatBGRA8Unorm, W, H, 0, &td);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (mfx) {
                mfx.colorTexture = CVMetalTextureGetTexture(ts); mfx.outputTexture = mfxOut;
                mfx.inputContentWidth = w; mfx.inputContentHeight = h;
                [mfx encodeToCommandBuffer:cb];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromTexture:mfxOut toTexture:CVMetalTextureGetTexture(td)];
                [bl endEncoding];
            } else
                [lz encodeToCommandBuffer:cb sourceTexture:CVMetalTextureGetTexture(ts) destinationTexture:CVMetalTextureGetTexture(td)];
            [cb commit]; [cb waitUntilCompleted];  // ponytail: sync per frame (~1 ms at 4K); overlap with FRC if GPU-bound
            CFRelease(ts); CFRelease(td);
            if (![ad appendPixelBuffer:dst withPresentationTime:CMTimeMake(g * dstDen, (int32_t)dstNum)]) die(writer.error.description);
            CVPixelBufferRelease(dst);
        };

        // ---- main loop: output frame g sits at source position g*num/den; interval i owns g with i <= g*num/den < i+1
        const long num = srcNum * dstDen, den = srcDen * dstNum;
        CMSampleBufferRef sb = [rout copyNextSampleBuffer];
        if (!sb) die(@"no frames");
        CVPixelBufferRef cur = CVPixelBufferRetain(CMSampleBufferGetImageBuffer(sb)), nxt;
        CFRelease(sb);
        long i = 0, g = 0, frcCalls = 0, lastFrc = -2; double t0 = CACurrentMediaTime(), tFrc = 0;
        NSUInteger ci = 0; const double half = 0.5 * srcDen / srcNum;  // cuts match a frame by timestamp, within half a frame
        for (; cur; i++) {
            sb = [rout copyNextSampleBuffer];
            nxt = sb ? CVPixelBufferRetain(CMSampleBufferGetImageBuffer(sb)) : NULL;
            double nxtT = sb ? CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb)) : 0;
            if (sb) CFRelease(sb);
            long end = ((i + 1) * den + num - 1) / num;       // first output frame of the next interval
            while (ci < cuts.count && cuts[ci].doubleValue < nxtT - half) ci++;
            BOOL interp = nxt && !(ci < cuts.count && cuts[ci].doubleValue < nxtT + half);  // never blend across a scene cut
            NSMutableArray<NSNumber *> *phases = [NSMutableArray array];
            NSMutableArray<VTFrameProcessorFrame *> *dsts = [NSMutableArray array];
            for (long k = g; interp && k < end; k++) {
                if (k * num == i * den) continue;  // real frame
                CVPixelBufferRef m; CVPixelBufferPoolCreatePixelBuffer(NULL, mids, &m);
                [phases addObject:@((float)(k * num - i * den) / den)];
                [dsts addObject:[[VTFrameProcessorFrame alloc] initWithBuffer:m presentationTimeStamp:CMTimeMake(k, (int32_t)dstNum)]];
                CVPixelBufferRelease(m);
            }
            if (phases.count) {
                VTFrameRateConversionParameters *p = [[VTFrameRateConversionParameters alloc]
                    initWithSourceFrame:[[VTFrameProcessorFrame alloc] initWithBuffer:cur presentationTimeStamp:CMTimeMake(i, 1)]
                              nextFrame:[[VTFrameProcessorFrame alloc] initWithBuffer:nxt presentationTimeStamp:CMTimeMake(i + 1, 1)]
                            opticalFlow:nil interpolationPhase:phases
                         submissionMode:lastFrc == i - 1 ? VTFrameRateConversionParametersSubmissionModeSequential  // after a skipped pair
                                                  : VTFrameRateConversionParametersSubmissionModeRandom      // its cache is stale
                      destinationFrames:dsts];
                double tf = CACurrentMediaTime();
                if (![frc processWithParameters:p error:&err]) die([NSString stringWithFormat:@"FRC: %@", err]);
                tFrc += CACurrentMediaTime() - tf; frcCalls++; lastFrc = i;
            }
            for (NSUInteger j = 0; g < end; g++) {
                long rem = g * num - i * den;  // phase = rem / den
                if (rem == 0 || !nxt) emit(cur, g);          // real frame, or hold the last frame
                else if (interp) emit(dsts[j++].buffer, g);
                else emit(2 * rem < den ? cur : nxt, g);     // cut: nearest real frame
                // ponytail: phase exactly 0.5 across a cut takes the new shot; the true cut may sit a frame either side
            }
            CVPixelBufferRelease(cur);
            cur = nxt;
            if ((i + 1) % 48 == 0)  // ~2 s of footage
                fprintf(stderr, "progress src=%ld out=%ld fps=%.1f frc_ms=%.1f\n", i + 1, g, g / (CACurrentMediaTime() - t0), 1000 * tFrc / MAX(frcCalls, 1));
        }
        if (reader.status == AVAssetReaderStatusFailed) die(reader.error.description);
        [frc endSession];
        [vin markAsFinished];
        [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (writer.status != AVAssetWriterStatusCompleted) die(writer.error.description);
        double dt = CACurrentMediaTime() - t0;
        fprintf(stderr, "done src=%ld out=%ld secs=%.1f fps=%.1f frc_ms=%.1f\n", i, g, dt, g / dt, 1000 * tFrc / MAX(frcCalls, 1));
    }
    return 0;
}
