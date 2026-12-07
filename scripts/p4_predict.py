"""Index a continuous video using an already selected checkpoint."""
import argparse
from taekwondo.predict import predict_video, save_result


def main():
    parser = argparse.ArgumentParser(description="긴 영상의 동작 구간 검색 인덱스를 생성한다.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--npz", required=True, help="원본 시각을 보존한 키포인트 NPZ")
    parser.add_argument("--video", default="", help="재생할 로컬 영상 경로")
    parser.add_argument("--video-id")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--min-duration", type=float, default=0.2)
    parser.add_argument("--merge-gap", type=float, default=0.0)
    args = parser.parse_args()
    result = predict_video(args.checkpoint, args.npz, video_path=args.video, video_id=args.video_id,
                           device=args.device, batch_size=args.batch_size, confidence=args.confidence,
                           min_duration_sec=args.min_duration, merge_gap_sec=args.merge_gap)
    save_result(result, args.output)
    print(f"Saved {len(result['segments'])} search intervals to {args.output}")


if __name__ == "__main__":
    main()
