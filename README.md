# ai-project-template

![CI](https://github.com/hasnain1241/ai-project-template/actions/workflows/ci.yml/badge.svg)

The starting point for every project in my AI engineering roadmap. It has a Python toolchain, CI, Docker, and a way to run GPU jobs as notebooks on Kaggle or Colab without running models locally.

**Use it:** click *Use this template* on GitHub (or `gh repo create NAME --template hasnain1241/ai-project-template`), then rename the `ai_template` package and the project name in `pyproject.toml`. Replace every section below that is marked *TEMPLATE*.

---

## Architecture
*TEMPLATE: diagram + one paragraph. What are the components, and what talks to what?*

```
src/ai_template/      package code (typed, tested)
  results.py          save_results(): run metrics + config + git SHA → results/*.json
notebooks/<job>/      one folder per GPU job
  <job>.py            the job, written as a percent-format script (reviewed, linted)
  <job>.ipynb         generated from <job>.py, runs on Kaggle / Colab
  kernel-metadata.json  for `kaggle kernels push`
scripts/py_to_ipynb.py  .py → .ipynb (CI fails if a notebook is stale)
results/              run outputs. Every reported number comes from here
```

## Quickstart

```bash
uv sync                      # install (Python 3.12, dev tools included)
uv run pre-commit install    # ruff, pyright, notebook sync on every commit
uv run pytest                # tests
docker build -t ai-template . && docker run --rm ai-template
```

Run a GPU job:

```bash
# Colab (Colab CLI, T4)
colab run --gpu T4 --timeout 0 --env my_hf_token="$my_hf_token" notebooks/smoke_gpu/smoke_gpu.py
# Kaggle (first time: attach the my_hf_token secret in the notebook's Add-ons → Secrets)
kaggle kernels push -p notebooks/smoke_gpu
kaggle kernels status muhammadhasnain334/ai-template-smoke-gpu
kaggle kernels output muhammadhasnain334/ai-template-smoke-gpu -p results/
```

After editing a job's `.py`, regenerate its notebook: `uv run python scripts/py_to_ipynb.py notebooks/*/*.py` (pre-commit does this for you).

## Benchmarks
*TEMPLATE: table of results. Every number links to its `results/*.json` and reports a 95% confidence interval where it is an estimate.*

## Cost
*TEMPLATE: GPU type, minutes and Colab units per run; GPU-seconds and $-equivalent per query, at a stated GPU price.*

## Failures
*TEMPLATE: link to FAILURES.md. Failure modes observed, and how each was handled.*

## Threat model
*TEMPLATE: required for anything that runs an agent.*

- **Reads:** what untrusted content can reach the model (web pages, PDFs, tool results)?
- **Writes:** what can it change (files, APIs, messages)?
- **Worst case:** what is the worst thing a prompt injection could make it do?
- **Mitigations:** what stops that (least-privilege tools, sandbox, approval gates)? Which test proves it?

## Results policy
No number appears in this README, a PR or a post unless it comes from a run file in `results/` (or the linked Hugging Face Hub dataset) produced by `save_results` or a notebook job.

## License
MIT
