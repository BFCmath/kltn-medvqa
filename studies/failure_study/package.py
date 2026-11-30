"""Package a private, offline, single-file Kaggle kernel from the local study code."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variation', choices=['4b-instruct', '4b-thinking', 'medvlm-r1', 'medgemma', 'biomed-qwen2', 'pmcvqa-qwen3', 'pmcvqa-qwen3-grpo'])
    parser.add_argument('--dataset', choices=['vqarad', 'slake', 'drvd', 'medframe'], default='vqarad')
    parser.add_argument('--mode', choices=['all', 'baseline', 'internals', 'thinking-fixes', 'prefix-replay', 'mcq-fix', 'thinking-contrastive', 'thinking-caption', 'prefill-check', 'medical-core'], default='all')
    parser.add_argument('--edits', type=Path)
    parser.add_argument('--label', choices=['letter-neutral'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.mode == 'internals' and (args.variation != '4b-instruct' or args.dataset != 'vqarad'):
        parser.error('Internal calibration currently supports VQA-RAD Qwen Instruct')
    if args.mode in ('thinking-fixes', 'thinking-caption') and args.variation != '4b-thinking':
        parser.error('The attention and prompting modes require Qwen Thinking')
    if args.mode == 'thinking-contrastive' and args.variation not in ('4b-thinking', 'pmcvqa-qwen3'):
        parser.error('Cached Thinking contrastive decoding requires a staged Qwen3-VL Thinking checkpoint')
    if args.label and args.mode != 'prefix-replay':
        parser.error('--label is available for prefix replay only')
    if args.mode == 'medical-core' and (args.dataset != 'vqarad' or args.variation != 'pmcvqa-qwen3-grpo'):
        parser.error('The shortened medical grid targets VQA-RAD on the GRPO checkpoint')
    if args.mode == 'prefill-check' and args.dataset != 'vqarad':
        parser.error('Prefill diagnostics currently target the VQA-RAD prompts')
    if args.mode == 'mcq-fix' and args.dataset != 'drvd':
        parser.error('The multiple-choice fix currently targets DrVD-Bench CT panels')
    if args.mode == 'prefix-replay' and (args.dataset not in ('vqarad', 'drvd') or args.variation not in ('4b-thinking', 'pmcvqa-qwen3') or not args.edits):
        parser.error('Prefix replay requires Qwen Thinking, VQA-RAD or DrVD-Bench, and a reviewed --edits JSONL')
    edits = [json.loads(line) for line in args.edits.read_text().splitlines() if line.strip()] if args.edits else []
    if args.mode == 'prefix-replay' and not edits:
        parser.error('No reviewed edits to replay')
    slug = f'kltn-failure-{args.dataset}-{args.variation}'
    if args.mode in ('internals', 'thinking-fixes', 'prefix-replay', 'mcq-fix'):
        slug += '-' + args.mode
    if args.mode == 'thinking-contrastive':
        slug += '-contrastive'
    if args.mode == 'thinking-caption':
        slug += '-caption'
    if args.mode == 'prefill-check':
        suffix = '-prefill-check' if len(slug) + len('-prefill-check') <= 50 else '-check'
        slug += suffix
    if args.label == 'letter-neutral':
        slug = f'kltn-failure-{args.dataset}-{args.variation}-letter-neutral'
    if args.dataset == 'slake' and args.mode == 'all':
        slug += '-prompting'
    if len(slug) > 50:
        parser.error(f'Kaggle kernel titles must be at most 50 characters: {slug}')
    folder = root / 'kaggle' / 'experiments' / slug
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    runner = (source / 'run.py').read_text()
    interventions = (source / 'interventions.py').read_text()
    invocation = f'main({args.variation!r}, dataset={args.dataset!r}, mode={args.mode!r}, edits={edits!r})'
    multiple_choice = (source / 'multiple_choice.py').read_text()
    prefix_replay = (source / 'prefix_replay.py').read_text()
    (folder / 'main.py').write_text('\n\n'.join((runner, interventions, multiple_choice, prefix_replay, invocation)) + '\n')
    datasets = [{
        'vqarad': 'phandai/vqa-rad-craft', 'slake': 'nguyenan301/slake-medical-vqa',
        'drvd': 'tianhongzhou/drvd-bench', 'medframe': 'phandai/kltn-medframeqa-seed0',
    }[args.dataset]]
    models = []
    if args.variation == 'medvlm-r1':
        datasets.append('phandai/kltn-medvlm-r1-checkpoint')
    elif args.variation == 'medgemma':
        datasets.append('yelloworld/medgemma-1-5-4b-offline')
    elif args.variation == 'biomed-qwen2':
        datasets.append('hcmuser/kltn-biomed-qwen2-vl-2b')
    elif args.variation == 'pmcvqa-qwen3':
        datasets.append('biefsi/kltn-pmcvqa-qwen3-vl-2b')
    elif args.variation == 'pmcvqa-qwen3-grpo':
        datasets.append('hcmuser/kltn-pmcvqa-qwen3-vl-2b-grpo')
    else:
        models.append(f'qwen-lm/qwen-3-vl/transformers/{args.variation}/1')
    metadata = dict(id=f'replace-me/{slug}', title=slug, code_file='main.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=True, enable_internet=False,
                    dataset_sources=datasets, model_sources=models,
                    kernel_sources=['hcmuser/kltn-build-wheels'], competition_sources=[])
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(folder)


if __name__ == '__main__':
    main()
