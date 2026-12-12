# Checkpoint inventory

Sizes are decimal GB (10⁹ bytes) of the weight files, excluding tokenizer, configuration, and source files. Sizes and license tags come from the [Hugging Face model API](https://huggingface.co/docs/hub/en/api), using `GET /api/models/<id>?blobs=true` and summing `siblings[].size` for the checkpoint shards. The links pin the revisions inspected. Use complete mounted snapshots and record the revision actually run.

| Exact Hugging Face repo | Weight GB | HF license tag | `trust_remote_code` |
|---|---:|---|---|
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | 8.876 | Apache-2.0 | No, native Transformers |
| [Qwen/Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking/tree/1de27d8c51f12e819435303b9e84c4e25ba8401e) | 8.876 | Apache-2.0 | No, native Transformers |
| [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | 17.534 | Apache-2.0 | No, native Transformers |
| [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) | 16.584 | Apache-2.0 | No, native Transformers |
| [ZJU-AI4H/Hulu-Med-4B](https://huggingface.co/ZJU-AI4H/Hulu-Med-4B/tree/caec06b4421e6ede4a1927155c7c25ffb92f1a5c) | 9.666 | Apache-2.0 | Yes, bundled custom model and processor |
| [OpenGVLab/InternVL3_5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B/tree/9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79) | 17.057 | Apache-2.0 | Yes, original format with `model.chat` |
| [wanglab/medsam-vit-base](https://huggingface.co/wanglab/medsam-vit-base/tree/de8488bca37bb1d4fb190f612c516126d739ce3b) | 0.375 | Apache-2.0 | No, native `SamModel` / `SamProcessor` |
| [OpenGVLab/InternVL3_5-4B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF/tree/6bd4487402110ef9889ba50eb7aefeb302526fed) | 9.465 | Apache-2.0 | No, native HF-format checkpoint in CRAFT's registry |
| [microsoft/llava-med-v1.5-mistral-7b](https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b/tree/91bb16c122001ddc9cf1fd36ce1dae09448943a2) | 15.133 | Apache-2.0 metadata | No dynamic HF code declared. The original checkpoint's model card uses Microsoft LLaVA-Med's own loader. |

The last two checkpoints are paper comparators outside the requested jobs. Weight size is separate from peak VRAM.
