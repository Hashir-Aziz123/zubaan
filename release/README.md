# Release checklist (Stage 6, chunk 7)

Everything here is prepared and checked locally. Nothing public happens without the author's go-ahead; each step below says what it publishes.

## 1. Docs site (GitHub Pages)

- Checked: `uv run mkdocs build --strict` passes. The `Docs` workflow (`.github/workflows/docs.yml`) builds the site on every push.
- **To publish:** on GitHub, Settings > Pages > Source: "GitHub Actions"; then Actions > Docs > Run workflow. The site appears at `https://hashir-aziz123.github.io/zubaan/`.

## 2. Hugging Face Hub

Decision (`docs/decisions.md`, 2026-12-03): two public model repositories, nothing else.

| Repository | Contents | Source |
| --- | --- | --- |
| `hashiraziz21/zubaan-qwen3-1.7b-urdu` | the Stage 4 model (safetensors, tokenizer, chat template), `README.md` from `release/hub/zubaan-qwen3-1.7b-urdu/` | notebook 14's output on Kaggle (`tuned/model/`) |
| `hashiraziz21/zubaan-qwen3-1.7b-urdu-GGUF` | `qwen3-1.7b-urdu-chat-Q8_0.gguf`, `-Q4_K_M.gguf`, `Modelfile` (from `Modelfile.chat`), `README.md` from `release/hub/zubaan-qwen3-1.7b-urdu-GGUF/` | the laptop, `outputs/adapted-export/` |

Not published: the training checkpoint repositories (they stay private), the Stage 3 model (it cannot answer with thinking on), the drafters (no measured speedup on a CPU; GPU speedups not claimed), and the generated chat data.

**To publish the GGUF repository** (laptop, after `hf auth login` with a write token):

```bash
hf repo create hashiraziz21/zubaan-qwen3-1.7b-urdu-GGUF --repo-type model
cp outputs/adapted-export/Modelfile.chat release/hub/zubaan-qwen3-1.7b-urdu-GGUF/Modelfile
hf upload hashiraziz21/zubaan-qwen3-1.7b-urdu-GGUF release/hub/zubaan-qwen3-1.7b-urdu-GGUF .
hf upload hashiraziz21/zubaan-qwen3-1.7b-urdu-GGUF outputs/adapted-export/qwen3-1.7b-urdu-chat-Q8_0.gguf
hf upload hashiraziz21/zubaan-qwen3-1.7b-urdu-GGUF outputs/adapted-export/qwen3-1.7b-urdu-chat-Q4_K_M.gguf
```

**To publish the float model** (a Kaggle notebook with notebook 14's output as input and the `HF_TOKEN` secret; about 3.5 GB):

```python
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
repo = "hashiraziz21/zubaan-qwen3-1.7b-urdu"
api.create_repo(repo, exist_ok=True)
api.upload_folder(folder_path=MODEL_DIR, repo_id=repo)  # MODEL_DIR: notebook 14's tuned/model
api.upload_file(path_or_fileobj=CARD, path_in_repo="README.md", repo_id=repo)  # the card below
```

The model card is `release/hub/zubaan-qwen3-1.7b-urdu/README.md` (add it to the notebook as a dataset or paste it into a cell).

## 3. PyPI (waiting for the author)

- Checked: `uv build` makes `zubaan-0.1.0` (sdist and wheel, with the chat-check prompts), and `twine check` passes.
- **To publish:** TestPyPI first, then PyPI:

```bash
uv build
uv publish --publish-url https://test.pypi.org/legacy/ --token <TestPyPI token>
uv pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ zubaan
uv publish --token <PyPI token>
```

## 4. Blog post

Draft: `release/blog-post.md`. Not published anywhere.
