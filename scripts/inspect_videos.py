"""Create timestamped contact sheets for source review, not automatic labels."""
import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def inspect(path, output, interval=3.0, width=320, columns=5, per_page=40):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count <= 0:
        raise ValueError(f"Invalid video metadata: {path}")
    duration = count / fps
    height = round(width * 9 / 16)
    output.mkdir(parents=True, exist_ok=True)
    records, frames = [], []
    index = 0
    while index * interval < duration:
        requested = index * interval
        cap.set(cv2.CAP_PROP_POS_MSEC, requested * 1000)
        ok, frame = cap.read()
        if ok:
            actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((width, height))
            tile = Image.new('RGB', (width, height + 28), '#101820')
            tile.paste(image, ((width - image.width)//2, (height-image.height)//2))
            ImageDraw.Draw(tile).text((8, height + 6), f'{actual:8.3f}s | #{index}', fill='white')
            frames.append(tile)
            records.append({'sample_index': index, 'requested_sec': requested, 'decoded_sec': actual})
        index += 1
    cap.release()
    for start in range(0, len(frames), per_page):
        batch = frames[start:start + per_page]
        canvas = Image.new('RGB', (columns*width, ((len(batch)+columns-1)//columns)*(height+28)), '#101820')
        for i,tile in enumerate(batch):
            canvas.paste(tile, ((i%columns)*width, (i//columns)*(height+28)))
        canvas.save(output / f'{path.stem}_page_{start//per_page+1:02d}.jpg', quality=90)
    meta = {'video':str(path),'fps':fps,'frames':count,'duration_sec':duration,'samples':records,
            'status':'contact_sheet_only; action labels require visual review'}
    (output / f'{path.stem}_review.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('videos',nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=Path('reports/source_review'))
    p.add_argument('--interval',type=float,default=3.0)
    args=p.parse_args()
    if args.interval<=0:p.error('--interval must be positive')
    for path in args.videos:
        meta=inspect(path,args.output/path.stem,args.interval)
        print(f'{path.name}: {meta["duration_sec"]:.1f}s, {len(meta["samples"])} sampled frames')


if __name__=='__main__':main()
