# renderer/render_video.py
import os
import argparse
import numpy as np
from moviepy import VideoClip, AudioFileClip
from PIL import Image

TARGET_SIZE = (512, 512)  # Unified mouth sprite resolution (can be changed)


def load_mouth_images():
    """
    Load mouth_0.png ~ mouth_4.png, resize them, and convert to RGB.
    """
    images = []
    for i in range(5):
        path = f"renderer/mouth_{i}.png"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")

        img = Image.open(path).convert("RGB")  # Drop the alpha channel
        img = img.resize(TARGET_SIZE, Image.BICUBIC)
        images.append(np.array(img).astype(np.uint8))
    return images


def make_frame_gen(visemes, mouth_imgs, fps):
    def frame_func(t):
        idx = int(t * fps)
        if idx >= len(visemes):
            idx = len(visemes) - 1

        v = visemes[idx]
        return mouth_imgs[v]

    return frame_func


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viseme", type=str, required=True)
    parser.add_argument("--audio", type=str, required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--output", type=str, default="out/output.mp4")
    args = parser.parse_args()

    visemes = np.load(args.viseme)
    duration = len(visemes) / args.fps

    print(f"[INFO] Loaded viseme sequence: {len(visemes)} frames")

    # Load and resize five mouth sprites
    mouth_imgs = load_mouth_images()

    # Build the frame generator
    frame_generator = make_frame_gen(visemes, mouth_imgs, args.fps)

    audio_clip = AudioFileClip(args.audio)

    print("[INFO] Building video clip...")
    video = VideoClip(frame_generator, duration=duration).with_audio(audio_clip)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print("[INFO] Rendering video...")
    video.write_videofile(
        args.output,
        fps=args.fps,
        codec="libx264",
        audio_codec="aac",
        bitrate="6000k"
    )

    print(f"[INFO] Saved video → {args.output}")


if __name__ == "__main__":
    main()
