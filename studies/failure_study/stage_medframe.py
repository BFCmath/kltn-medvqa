"""Build a fixed MedFrameQA subset from the verified public release Parquet files."""

import argparse
import json
import random
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pyarrow.parquet as pq

from run import SAMPLE_SIZE, SEED


REVISION = '96083ae9405b2fdb687005c65902f2ee3d7c9f12'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    files = sorted(args.source.glob('MedFrameQA_full_with_images_part*.parquet'))
    if len(files) != 6:
        raise ValueError('Expected the six official MedFrameQA release parts')
    ids = {}
    for file in files:
        for row in pq.read_table(file, columns=['question_id']).to_pylist():
            if row['question_id'] in ids:
                raise ValueError(f'Duplicate question ID {row["question_id"]}')
            ids[row['question_id']] = file
    selected = random.Random(SEED).sample(sorted(ids), SAMPLE_SIZE)
    args.destination.mkdir(parents=True, exist_ok=True)
    selected_rows = {}
    frames = [f'image_{index}' for index in range(1, 6)]
    columns = ['question_id', 'video_id', 'question', 'options', 'correct_answer', 'modality', *frames]
    with ZipFile(args.destination / 'medframe-frames.zip', 'w', compression=ZIP_STORED) as archive:
        for file in files:
            file_ids = [item for item in selected if ids[item] == file]
            if not file_ids:
                continue
            for row in pq.read_table(file, columns=columns, filters=[('question_id', 'in', file_ids)]).to_pylist():
                qid = row.pop('question_id')
                row['qid'] = qid
                row['frames'] = []
                for column in frames:
                    frame = row.pop(column)
                    if frame and frame['bytes']:
                        name = f'{qid}/{column}'
                        archive.writestr(name, frame['bytes'])
                        row['frames'].append(name)
                if not row['frames']:
                    raise ValueError(f'No frames for {qid}')
                answer = row.pop('correct_answer')
                if answer in [chr(65 + index) for index in range(len(row['options']))]:
                    row['answer'] = answer
                elif answer in row['options']:
                    row['answer'] = chr(65 + row['options'].index(answer))
                else:
                    raise ValueError(f'Unmatched answer for {qid}: {answer}')
                row['img_name'] = row['video_id']
                selected_rows[qid] = row
    staging = {'eligible': len(ids), 'revision': REVISION, 'seed': SEED,
               'items': [selected_rows[qid] for qid in selected]}
    (args.destination / 'medframe-cohort.json').write_text(json.dumps(staging, indent=2))
    metadata = {'title': 'MedFrameQA fixed KLTN study subset', 'id': 'phandai/kltn-medframeqa-seed0',
                'licenses': [{'name': 'CC-BY-4.0'}]}
    (args.destination / 'dataset-metadata.json').write_text(json.dumps(metadata))
    (args.destination / 'SOURCE.txt').write_text(
        f'MedFrameQA by Wu et al. CC BY 4.0.\nhttps://huggingface.co/datasets/SuhaoYu1020/MedFrameQA\nRevision: {REVISION}\n')


if __name__ == '__main__':
    main()
