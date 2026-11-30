"""Public-source subsets for the DrVD-Bench and MedFrameQA runner."""

import json
import random
import re


# These named sources are KiTS and Medical Segmentation Decathlon sub-datasets.
DRVD_PUBLIC_CT = {'kits', 'msd_liver', 'msd_lung', 'msd_pancreas', 'msd_hepaticvessel'}
MEDFRAME_SYSTEM = (
    "Answer the following multiple-choice question. Images are provided. "
    "Think step by step before answering. The last line must be Answer: X, "
    "where X is the letter of the selected option."
)


def read_drvd(path, seed, size):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    valid = [r for r in rows if r['task'] == 'lesion_eraser_identification'
             and r['modality'] == 'CT' and r['source'] in DRVD_PUBLIC_CT]
    valid.sort(key=lambda row: row['unique_id'])
    sampled = random.Random(seed).sample(valid, size)
    return len(valid), [dict(row, qid=row['unique_id'], img_name=row['image_paths']) for row in sampled]


def mcq_prompt(row, dataset):
    options = row['options']
    if dataset == 'medframe':
        options = [f'{chr(65 + index)}. {option}' for index, option in enumerate(options)]
        system = MEDFRAME_SYSTEM
        suffix = ''
    else:
        system = 'Only respond with one capital letter.'
        suffix = '\n\nPlease answer with a single letter (A-H) only.'
    question = f'Question: {row["question"]}\n\nOptions:\n' + '\n'.join(options) + suffix
    return system, question


def parse_mcq(text, dataset, options):
    pattern = r'(?:^|\n)\s*Answer:\s*([A-Z])\s*$' if dataset == 'medframe' else r'^\s*([A-Z])\s*$'
    match = re.search(pattern, text)
    if match and ord(match[1]) - ord('A') < len(options):
        return match[1]
    return None
