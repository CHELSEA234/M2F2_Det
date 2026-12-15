import argparse
import json
import os
import re

TAG_TEMPLATE = "The detector predicts this face is {}."
IMAGE_TOKEN, DEEPFAKE_TOKEN = "<image>", "<deepfake>"


def gt_label(image_name):
    return 'real' if image_name.split('_')[0] == '5' else 'fake'


def add_tag(value, tag):
    rest = value.replace(IMAGE_TOKEN, '').replace(DEEPFAKE_TOKEN, '').strip()
    tokens = [t for t in (IMAGE_TOKEN, DEEPFAKE_TOKEN) if t in value]
    return '\n'.join(tokens + [TAG_TEMPLATE.format(tag), rest])


def answer_verdicts(samples):
    votes = {}
    for x in samples:
        for t in x['conversations']:
            if t['from'] == 'gpt':
                m = re.search(r'\b(?:is|looks|be)\s+(real|fake)\b', t['value'].lower())
                if m:
                    votes.setdefault(x['image'], []).append(m.group(1))
    return {k: max(set(v), key=v.count) for k, v in votes.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split-dir', default='utils/DDVQA_split/ddvqa')
    ap.add_argument('--inputs', nargs='+', default=['train_judge_only.json', 'train_full.json'])
    ap.add_argument('--tag-source', default='utils/DDVQA_tags/ddvqa_train_pred.json',
                    help='gen_tags.py output on the train images')
    ap.add_argument('--tag-file', default='utils/DDVQA_tags/ddvqa_train_tags.json')
    args = ap.parse_args()

    data = {fn: json.load(open(os.path.join(args.split_dir, fn))) for fn in args.inputs}
    images = sorted({x['image'] for samples in data.values() for x in samples})
    src = json.load(open(args.tag_source))['tags']
    tags = {img: {'gt': gt_label(img), 'tag': src[img]['tag'], 'prob': src[img]['prob'],
                  'flipped': src[img]['tag'] != gt_label(img)} for img in images}
    flipped = {img for img in images if tags[img]['flipped']}; n_flip = len(flipped)

    verdicts = answer_verdicts([x for samples in data.values() for x in samples])
    disagree = [k for k, v in verdicts.items() if v != tags[k]['gt']]
    print(f'{len(images)} images; ground truth: {sum(t["gt"] == "real" for t in tags.values())} real, '
          f'{sum(t["gt"] == "fake" for t in tags.values())} fake; '
          f'{len(disagree)} disagree with the answer text (kept the file-name label): {disagree[:5]}')
    print(f'tags: detector {args.tag_source}; wrong {n_flip} images ({n_flip / len(images):.2%}): '
          f'{sum(tags[i]["gt"] == "real" for i in flipped)} real->fake, {sum(tags[i]["gt"] == "fake" for i in flipped)} fake->real')

    for fn, samples in data.items():
        out = []
        for x in samples:
            x = json.loads(json.dumps(x))
            first_human = next(t for t in x['conversations'] if t['from'] == 'human')
            first_human['value'] = add_tag(first_human['value'], tags[x['image']]['tag'])
            out.append(x)
        out_fn = os.path.join(args.split_dir, fn.replace('.json', '_tag.json'))
        json.dump(out, open(out_fn, 'w'), indent=1)
        print(f'wrote {out_fn}: {len(out)} samples; e.g. {json.dumps(out[0]["conversations"][0]["value"])}')

    os.makedirs(os.path.dirname(args.tag_file), exist_ok=True)
    json.dump({'source': args.tag_source, 'template': TAG_TEMPLATE, 'tags': tags},
              open(args.tag_file, 'w'), indent=1)
    print(f'wrote {args.tag_file}')


if __name__ == '__main__':
    main()
