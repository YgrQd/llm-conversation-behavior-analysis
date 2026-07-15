# GitHub Release Checklist

## Repository presentation

- [x] README states the research question, data scale, pipeline, key findings, limitations, and Quick Start.
- [x] README images render from relative repository paths.
- [x] Eight final figures use concise filenames, English labels, consistent styling, and high-resolution PNG.
- [x] Workflow diagram is available at `images/workflow/project_pipeline.png`.
- [ ] Replace `<repository-url>` in README after creating the GitHub repository.

## Paths, privacy, and secrets

- [x] Delivery `.py`, `.ipynb`, `.md`, `.json`, `.yaml`, and `.txt` files were scanned for local absolute paths and the local username.
- [x] No API key, access token, private email, or attachment path is required by the project.
- [x] Portfolio text samples redact email addresses and URLs and cap displayed text length.
- [ ] Review the upstream dataset license and privacy terms before publishing samples.
- [ ] Run a repository secret scanner before the first public push.

## Data and file size

- [x] Raw data are ignored except `data/raw/README.md`.
- [x] Full processed data are ignored except `data/processed/README.md` and `portfolio_samples/`.
- [x] Model weights, Hugging Face cache, checkpoints, `.npy`, `.pt`, `.bin`, and `.safetensors` are ignored.
- [ ] Run `git status --ignored` and confirm no large local artifact is staged.
- [ ] Run `git ls-files` after staging and inspect files larger than the intended GitHub limit.

## Notebooks and reproducibility

- [x] Five notebooks are ordered 01–05.
- [x] Each notebook starts with objective/input/method/output and ends with findings/limitations/transition.
- [x] Saved debug outputs and execution counters are removed.
- [x] Ordinary Python code cells pass syntax compilation.
- [x] Long BGE-M3 execution is delegated to `src/run_bge_m3_full.py`.
- [ ] Optionally execute notebooks in a clean environment before release; the full embedding pipeline is intentionally not rerun during every documentation build.

## Dependencies and licensing

- [x] `requirements.txt` contains only packages used by the final repository path.
- [x] MIT `LICENSE` exists.
- [x] `.gitignore` covers virtual environments, IDE files, caches, weights, checkpoints, and large datasets.

## Result integrity

- [x] README figures and numerical conclusions match final result CSVs.
- [x] BGE-M3 categories are called predicted topics rather than true or human-labeled categories.
- [x] Association is not described as causation.
- [x] No unverified classification accuracy is reported.
- [x] Full and deduplicated p-values, effect sizes, ORs, and pseudo R² match the final outputs.

## Manual release steps

- [ ] Install or enable the Git CLI; the current environment has no callable `git` executable and the local `.git` directory is only an empty placeholder.
- [ ] Remove the empty placeholder if necessary, then run `git init` and confirm `.gitignore` behavior with `git status --ignored`.
- [ ] Create the GitHub repository and set its final name/description.
- [ ] Add the remote URL and replace README's placeholder clone URL.
- [ ] Decide whether the small redacted text samples comply with the upstream license.
- [ ] Stage files, inspect the staged diff and file sizes, then create the release commit.
- [ ] Verify README rendering on GitHub after push.
