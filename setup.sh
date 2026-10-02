#!/bin/bash
# Fetch models/binaries (macOS, ncnn-vulkan) and cut CC-licensed reference clips. Needs: ffmpeg (with libvmaf), uv.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tools samples/raw

if [ ! -x tools/rife/rife-ncnn-vulkan ]; then  # TNTwise fork: RIFE up to v4.26, used by REAL Video Enhancer
  curl -L -o /tmp/rife.zip https://github.com/TNTwise/rife-ncnn-vulkan/releases/download/20250112/macos.zip
  unzip -q /tmp/rife.zip -d /tmp/rife && mv /tmp/rife/macos tools/rife && rm -rf /tmp/rife /tmp/rife.zip
fi
if [ ! -x tools/realesrgan/realesrgan-ncnn-vulkan ]; then
  curl -L -o /tmp/esrgan.zip https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip
  unzip -q /tmp/esrgan.zip -d tools/realesrgan && rm /tmp/esrgan.zip
fi
if [ ! -f tools/realesrgan/models/2x_OpenProteus_Compact_i2_70K.param ]; then
  curl -L https://github.com/TNTwise/real-video-enhancer-models/releases/download/models/2x_OpenProteus_Compact_i2_70K.tar.gz \
    | tar xz --strip-components=1 -C tools/realesrgan/models
fi
chmod +x tools/rife/rife-ncnn-vulkan tools/realesrgan/realesrgan-ncnn-vulkan

# Reference clips (Blender open movies, CC-BY). BBB has a native 4K60 master = ground truth for 1080p30 -> 4K60.
cd samples
BBB=raw/bbb_sunflower_2160p_60fps_normal.mp4
TOS=raw/tears_of_steel_1080p.mov
[ -f $BBB ] || { curl -L -o $BBB.zip https://download.blender.org/demo/movies/BBB/$(basename $BBB).zip && unzip -q $BBB.zip -d raw && rm $BBB.zip; }
[ -f $TOS ] || { curl -L -o $TOS.zip https://download.blender.org/demo/movies/ToS/$(basename $TOS).zip && unzip -q $TOS.zip -d raw && rm $TOS.zip; }
C="-colorspace bt709 -color_primaries bt709 -color_trc bt709 -pix_fmt yuv420p"
# 7:11 flying squirrel glide: input = every 2nd frame at 1080p, truth = untouched 4K60
[ -f bbb_flying_1080p30.mp4 ] || ffmpeg -v error -ss 431 -i $BBB -t 10 -vf "fps=30,scale=1920:1080:flags=lanczos" \
  -c:v libx264 -crf 12 -preset slow $C -c:a aac -b:a 192k bbb_flying_1080p30.mp4
[ -f bbb_flying_2160p60_groundtruth.mp4 ] || ffmpeg -v error -ss 431 -i $BBB -t 10 -an -c:v libx264 -crf 14 -preset fast $C bbb_flying_2160p60_groundtruth.mp4
# 7:44 robot battle, 1920x800 scope @24fps: the real movie case (24 -> 60 = 2.5x), no ground truth
[ -f tos_robot_battle_1080p24.mp4 ] || ffmpeg -v error -ss 464 -i $TOS -t 10 -map 0:v:0 -map '0:a:0?' -c:v libx264 -crf 12 -preset slow $C \
  -c:a aac -b:a 192k tos_robot_battle_1080p24.mp4
echo "ready: uv run app.py  ->  http://localhost:8000"
