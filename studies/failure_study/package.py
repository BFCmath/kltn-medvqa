"""Package a private, offline, single-file Kaggle kernel from the local study code."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variation', choices=['4b-instruct', '4b-thinking'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    slug = f'kltn-failure-vqarad-{args.variation}'
    folder = root / 'kaggle' / 'experiments' / slug
    folder.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).with_name('run.py').read_text()
    (folder / 'main.py').write_text(code + f'\n\nmain({args.variation!r})\n')
    metadata = dict(id=f'replace-me/{slug}', title=slug, code_file='main.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=True, enable_internet=False,
                    dataset_sources=['phandai/vqa-rad-craft'],
                    model_sources=[f'qwen-lm/qwen-3-vl/transformers/{args.variation}/1'],
                    kernel_sources=['hcmuser/kltn-build-wheels'], competition_sources=[])
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(folder)


if __name__ == '__main__':
    main()
