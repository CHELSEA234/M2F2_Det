import argparse
import json
import os

ANN = './DQ_FF++/total.json'
IMG = './utils/DDVQA_images/c23'             # unzipped c23.zip, with train/ and test/
JUDGE_Q = "Do the image looks real or fake?"


def label_of(image_id):
    return 'real' if image_id.split('_')[0] == '5' else 'fake'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', default=ANN)
    ap.add_argument('--image-root', default=IMG)
    ap.add_argument('--split-dir', default='utils/DDVQA_split/ddvqa')
    ap.add_argument('--eval-dir', default='utils/DDVQA_eval/ddvqa')
    ap.add_argument('--exclude-train', nargs='*', default=[], help='file-name prefixes to drop from train')
    ap.add_argument('--exclude-test', nargs='*', default=['2'],
                    help='file-name prefixes to drop from test (default: 2 = FaceShifter)')
    args = ap.parse_args()

    ann = json.load(open(args.ann))
    exclude = {'train': set(args.exclude_train), 'test': set(args.exclude_test)}
    split = {s: sorted(f[:-4] for f in os.listdir(os.path.join(args.image_root, s))
                       if f.split('_')[0] not in exclude[s]) for s in ('train', 'test')}
    print(f'excluding prefixes: train {sorted(exclude["train"])}, test {sorted(exclude["test"])}')
    for s, ids in split.items():
        missing = [i for i in ids if i not in ann]
        assert not missing, f'{s}: {len(missing)} images without annotations, e.g. {missing[:3]}'

    judge, full = [], []
    for img in split['train']:
        for idx, qa in sorted(ann[img].items(), key=lambda kv: int(kv[0])):
            judge.append({'id': f'{img}_{idx}', 'image': img + '.jpg', 'conversations': [
                {'from': 'human', 'value': f'<image>\n<deepfake>\n{JUDGE_Q}'},
                {'from': 'gpt', 'value': f'The image looks {label_of(img)}.'}]})
            for a, answer in enumerate(qa['answer']):
                full.append({'id': f'{img}_{idx}_{a}', 'image': img + '.jpg', 'conversations': [
                    {'from': 'human', 'value': f"<image>\n<deepfake>\n{qa['question'].strip()}"},
                    {'from': 'gpt', 'value': answer.strip()}]})

    os.makedirs(args.split_dir, exist_ok=True); os.makedirs(args.eval_dir, exist_ok=True)
    json.dump(judge, open(os.path.join(args.split_dir, 'train_judge_only.json'), 'w'), indent=1)
    json.dump(full, open(os.path.join(args.split_dir, 'train_full.json'), 'w'), indent=1)
    n_test = 0
    with open(os.path.join(args.eval_dir, 'test.jsonl'), 'w') as f:
        for img in split['test']:
            for idx, qa in sorted(ann[img].items(), key=lambda kv: int(kv[0])):
                f.write(json.dumps({f'{img}_{idx}': {'question': qa['question'].strip(), 'answer': qa['answer']}}) + '\n')
                n_test += 1
    print(f"train: {len(split['train'])} images -> stage 2 {len(judge)} samples, stage 3 {len(full)} samples; "
          f"test: {len(split['test'])} images, {n_test} QA")


if __name__ == '__main__':
    main()
