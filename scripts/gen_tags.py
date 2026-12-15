import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from M2F2_Det_API import M2F2Det_API    # noqa: E402

TAG_TEMPLATE = "The detector predicts this face is {}."


def gt_label(image_name):
    return 'real' if image_name.split('_')[0] == '5' else 'fake'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image-dir', default='utils/DDVQA_images/c23/test')
    ap.add_argument('--weights', default='./checkpoints/stage_1_ddvqa_aug/last.pth')
    ap.add_argument('--out', default='utils/DDVQA_tags/ddvqa_test_pred.json')
    ap.add_argument('--threshold', type=float, default=0.6)
    ap.add_argument('--exclude-prefixes', nargs='*', default=['2'],
                    help='file-name prefixes to drop (default: 2 = FaceShifter, dropped from test)')
    args = ap.parse_args()

    det = M2F2Det_API(weights=args.weights)
    tags = {}
    for fn in sorted(f for f in os.listdir(args.image_dir) if f.split('_')[0] not in set(args.exclude_prefixes)):
        _, prob = det.detect(os.path.join(args.image_dir, fn))
        tags[fn] = {'tag': 'fake' if prob >= args.threshold else 'real', 'prob': round(prob, 6), 'gt': gt_label(fn)}

    n = len(tags)
    wrong = [k for k, v in tags.items() if v['tag'] != v['gt']]
    real = [v for v in tags.values() if v['gt'] == 'real']
    fake = [v for v in tags.values() if v['gt'] == 'fake']
    print(f'threshold {args.threshold}: {n} images ({len(real)} real, {len(fake)} fake): detector accuracy {(n - len(wrong)) / n:.4f}, '
          f'error {len(wrong) / n:.4f} ({len(wrong)} wrong: '
          f'{sum(v["tag"] == "fake" for v in real)} real->fake, {sum(v["tag"] == "real" for v in fake)} fake->real)')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({'template': TAG_TEMPLATE, 'weights': args.weights, 'threshold': args.threshold, 'tags': tags}, open(args.out, 'w'), indent=1)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
