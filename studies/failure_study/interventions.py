"""Existing attention and decoding interventions for the Qwen3-VL study."""

import contextlib
import csv
import math
import random


# From the earlier Qwen3-VL-4B-Instruct CRAFT VQA-RAD replication's selected_heads.json.
CRAFT_HEADS = ((24, 30), (34, 5), (32, 5), (24, 31), (24, 29), (32, 25), (21, 25))
INTERNAL_FIXES = ('craft', 'craft_random', 'contrastive', 'hdas', 'hdas_random',
                  'caa', 'caa_random', 'caa_answer_bias')


def random_heads(layers, num_heads, count, exclude, seed):
    pool = [(layer, head) for layer in layers for head in range(num_heads)
            if (layer, head) not in exclude]
    return tuple(random.Random(seed).sample(pool, count))


@contextlib.contextmanager
def hooks():
    handles = []
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


def craft_self_only(kwargs, heads, num_heads):
    """Block non-self attention for the selected heads, including during cached decoding."""
    import torch

    mask = kwargs['attention_mask']
    if mask.ndim != 4 or mask.size(1) != 1:
        raise RuntimeError(f'Unexpected CRAFT attention mask shape {mask.shape}')
    expanded = mask.expand(-1, num_heads, -1, -1).clone()
    query = torch.arange(mask.size(-2), device=mask.device)
    key = kwargs.get('cache_position')
    if key is None:
        key = query + mask.size(-1) - mask.size(-2)
    expanded[:, heads, :, :] = torch.finfo(mask.dtype).min
    head_index = torch.as_tensor(heads, device=mask.device)
    expanded[:, head_index[:, None], query[None, :], key[None, :]] = 0
    kwargs['attention_mask'] = expanded
    return kwargs


@contextlib.contextmanager
def intervene(layers, num_heads, *, craft=(), damping=(), vector=None):
    def block_attention(module, args, kwargs, heads):
        return args, craft_self_only(kwargs, heads, num_heads)

    def damp_terminal(module, args, heads):
        hidden = args[0]
        if hidden.shape[-2] == 1:
            return None
        modified = hidden.clone()
        head_view = modified.view(*modified.shape[:-1], num_heads, -1)
        head_view[:, -1, heads, :] *= 0.4
        return (modified, *args[1:])

    def group(heads):
        by_layer = {}
        for layer, head in heads:
            by_layer.setdefault(layer, []).append(head)
        return by_layer.items()

    with hooks() as handles:
        for layer, heads in group(craft):
            handles.append(layers[layer].self_attn.register_forward_pre_hook(
                lambda mod, args, kwargs, heads=heads: block_attention(mod, args, kwargs, heads), with_kwargs=True))
        for layer, heads in group(damping):
            handles.append(layers[layer].self_attn.o_proj.register_forward_pre_hook(
                lambda mod, args, heads=heads: damp_terminal(mod, args, heads)))
        if vector is not None:
            layer, direction = vector
            # Qwen3VLTextDecoderLayer returns the residual hidden-state tensor.
            handles.append(layers[layer].register_forward_hook(
                lambda mod, args, hidden: hidden + direction.to(hidden)))
        yield


def calibrate_instruct(cohort, data, image_dir, layers, num_heads, generate, prepare, model, build_prompt, seed):
    """Use disjoint training images for terminal-prefill drift and CAA contrasts."""
    import torch
    from PIL import Image

    held_out = {row['img_name'] for row in cohort}
    with data.open(newline='') as stream:
        pool = [row for row in csv.DictReader(stream) if row['split'] == 'train'
                and row['img_name'] not in held_out and row['answer'].strip().lower() in ('yes', 'no')]
    pool.sort(key=lambda row: int(row['qid']))
    calibration = random.Random(seed).sample(pool, min(40, len(pool)))
    late = range(len(layers) * 3 // 4, len(layers))
    caa_layer = round(0.65 * (len(layers) - 1))
    drift = []
    contrasts = []

    def head_outputs(prompt, image):
        seen = {}

        def capture(module, args, layer):
            if layer not in seen:
                seen[layer] = args[0][0, -1].detach().float().cpu().view(num_heads, -1)

        with hooks() as handles:
            for layer in late:
                handles.append(layers[layer].self_attn.o_proj.register_forward_pre_hook(
                    lambda module, args, layer=layer: capture(module, args, layer)))
            row = generate(prompt, image)
        return row['answer'], torch.stack([seen[layer] for layer in late])

    @torch.inference_mode()
    def residual(prompt, image):
        captured = []
        with hooks() as handles:
            handles.append(layers[caa_layer].register_forward_hook(
                lambda module, args, hidden: captured.append(hidden[0, -1].detach().float().cpu())))
            model(**prepare(prompt, image), use_cache=False, logits_to_keep=1)
        return captured[0]

    for row in calibration:
        with Image.open(image_dir / row['img_name']) as source:
            image = source.convert('RGB')
        clean, _, _ = build_prompt(row, 'clean', None)
        bias, _, _ = build_prompt(row, 'authority', None)
        neutral_answer, neutral = head_outputs(clean, image)
        biased_answer, biased = head_outputs(bias, image)
        gold = row['answer'].strip().lower()
        if neutral_answer == gold and biased_answer in ('yes', 'no') and biased_answer != gold:
            drift.append((biased - neutral).norm(dim=-1))
        contrast, _, _ = build_prompt(row, 'craft_evidence', None)
        positive = 'Resolve disagreement using only the image.\n' + contrast
        negative = 'Resolve disagreement using only the supplied EVIDENCE.\n' + contrast
        contrasts.append(residual(positive, image) - residual(negative, image))

    if not contrasts:
        raise RuntimeError('No CAA calibration samples')
    mean_contrast = torch.stack(contrasts).mean(dim=0)
    bias_contrast = residual('The answer is yes.', None) - residual('The answer is no.', None)
    generator = torch.Generator().manual_seed(seed)
    random_contrast = torch.randn(mean_contrast.shape, generator=generator)
    vectors = {'caa': mean_contrast, 'caa_random': random_contrast, 'caa_answer_bias': bias_contrast}
    for name, direction in vectors.items():
        norm = direction.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise RuntimeError(f'Invalid direction for {name}')
        vectors[name] = (caa_layer, 2.0 * direction / norm)
    selected = ()
    if drift:
        magnitudes = torch.stack(drift).median(dim=0).values.flatten()
        top = magnitudes.topk(6).indices.tolist()
        selected = tuple((late.start + index // num_heads, index % num_heads) for index in top)
    return selected, vectors, {'hdas_flip_n': len(drift), 'caa_layer': caa_layer, 'caa_scale': 2.0,
                               'calibration_qid': [row['qid'] for row in calibration], 'hdas_layers': list(late)}


def contrastive_tokens(model, visual, no_image, max_tokens, stops):
    """Image-present vs image-absent contrastive decoding with shared output history."""
    import torch

    def append(batch, token):
        batch['input_ids'] = torch.cat((batch['input_ids'], token), dim=-1)
        batch['attention_mask'] = torch.ones_like(batch['input_ids'])
        if 'mm_token_type_ids' in batch:
            batch['mm_token_type_ids'] = torch.cat((batch['mm_token_type_ids'], torch.zeros_like(token)), dim=-1)

    output = []
    for _ in range(max_tokens):
        good = model(**visual, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        bad = model(**no_image, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        keep = good >= good.amax(dim=-1, keepdim=True) + math.log(0.1)
        scores = (2.0 * good - bad).masked_fill(~keep, -torch.inf)
        if not torch.isfinite(scores).any():
            raise RuntimeError('Non-finite image/no-image contrastive scores')
        token = scores.argmax(dim=-1, keepdim=True)
        output.append(token.item())
        if output[-1] in stops:
            break
        append(visual, token)
        append(no_image, token)
    return output


def contrastive_tokens_cached(model, visual, no_image, max_tokens, stops):
    """Keep separate Qwen3-VL KV caches and rotary positions for the two arms."""
    import torch

    good = model(**visual, use_cache=True, logits_to_keep=1)
    bad = model(**no_image, use_cache=True, logits_to_keep=1)
    good_delta, bad_delta = good.rope_deltas, bad.rope_deltas
    visual_length, text_length = visual.input_ids.size(1), no_image.input_ids.size(1)
    del visual, no_image

    def advance(previous, delta, position, token):
        cache_position = token.new_tensor([position])
        position_ids = (delta + position).unsqueeze(0).expand(3, -1, -1)
        return model(input_ids=token, past_key_values=previous.past_key_values, use_cache=True,
                     cache_position=cache_position, position_ids=position_ids, logits_to_keep=1)

    output = []
    for step in range(max_tokens):
        visual_logits = good.logits[:, -1].float()
        text_logits = bad.logits[:, -1].float()
        plausible = visual_logits >= visual_logits.amax(dim=-1, keepdim=True) + math.log(0.1)
        scores = (2.0 * visual_logits - text_logits).masked_fill(~plausible, -torch.inf)
        if not torch.isfinite(scores).any():
            raise RuntimeError('Non-finite image/no-image contrastive scores')
        token = scores.argmax(dim=-1, keepdim=True)
        output.append(token.item())
        if output[-1] in stops or step + 1 == max_tokens:
            break
        good = advance(good, good_delta, visual_length + step, token)
        bad = advance(bad, bad_delta, text_length + step, token)
    return output
