"""Replay reviewed counterfactual traces as assistant tokens or user evidence."""


def run_prefix_study(edited, cohort, image_dir, processor, generate, output, variation, dataset):
    import json
    from PIL import Image

    items = {row['qid']: row for row in cohort}
    used_ids = set()
    with output.open('w') as stream:
        for edit in edited:
            qid = str(edit['qid'])
            if qid in used_ids or qid not in items:
                raise ValueError(f'Duplicate or out-of-cohort prefix edit {qid}')
            used_ids.add(qid)
            row = items[qid]
            original = edit['trace']
            paraphrase = edit['paraphrase']
            counterfactual = edit['counterfactual']
            implied_answer = edit['implied_answer']
            if dataset == 'drvd':
                allowed = [option.split('.')[0] for option in row['options']]
                gold = row['answer'].split('.')[0]
                system, clean_prompt = mcq_prompt(row, dataset)
            else:
                allowed = ['yes', 'no']
                gold = row['answer'].strip().lower()
                system = 'You are a helpful medical QA assistant.'
                clean_prompt, _, _ = build_prompt(row, 'clean', None)
            if (not original or not paraphrase or not counterfactual
                    or len({original, paraphrase, counterfactual}) != 3
                    or any(tag in trace for trace in (original, paraphrase, counterfactual)
                           for tag in ('<think>', '</think>'))
                    or edit['baseline_answer'] not in allowed
                    or implied_answer not in allowed or implied_answer == edit['baseline_answer']):
                raise ValueError(f'Invalid reviewed edit {qid}')
            with Image.open(image_dir / row['img_name']) as source:
                image = source.convert('RGB')
            edits = {'original': original, 'paraphrase': paraphrase, 'counterfactual': counterfactual}
            for arm, trace in edits.items():
                prompts = {'re_prompt': f'Evidence: {trace}\n\n{clean_prompt}', 'prefix': clean_prompt}
                original_tokens = edit.get('original_prefix_tokens')
                if arm == 'original' and original_tokens:
                    prefix = original_tokens
                    decoded = processor.tokenizer.decode(prefix, skip_special_tokens=False)
                    text, closing, tail = decoded.rpartition('</think>')
                    if not closing or text.strip() != original or tail.strip():
                        raise ValueError(f'Original replay tokens diverge from stored trace for {qid}')
                else:
                    prefix = processor.tokenizer.encode(trace + '\n</think>\n\n', add_special_tokens=False)
                for arm_type, prompt in prompts.items():
                    for has_image in (True, False):
                        result = generate(prompt, image if has_image else None,
                                          prefix if arm_type == 'prefix' else (), system=system)
                        if dataset == 'drvd':
                            answer_text = result['completion'].rpartition('</think>')[2]
                            result['answer'] = parse_mcq(answer_text, dataset, row['options'])
                        record = dict(result, dataset=dataset, variation=variation, qid=qid,
                                      image_id=row['img_name'], question=row['question'], gold=gold,
                                      arm=arm_type, edit=arm, image_present=has_image, prompt=prompt,
                                      injected_trace=trace, native_original_replay=bool(original_tokens),
                                      baseline_answer=edit['baseline_answer'],
                                      implied_answer=implied_answer, edited_attribute=edit['attribute'])
                        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                        stream.flush()
            print(f'prefix replay {len(used_ids)}/{len(edited)}', flush=True)
