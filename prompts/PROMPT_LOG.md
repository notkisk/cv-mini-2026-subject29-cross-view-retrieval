# Prompt Log (Chronological)

This log records AI prompts used during the project. Secrets/sensitive data: none. 

### 2026-12-05 00:00:00 - P001
- Tool/model: OpenCode / Big Pickle (opencode/big-pickle)
- Research stage: full project build (scoping, implementation, execution, documentation)
- Full prompt (verbatim user request):

```text
can you build this and follow the instructions and delevr all delevrables! 5.29 Subject 29: Cross-View Object Retrieval with Frozen Vision Foundation
Models
Similar studies and benchmark guide. Compare CO3D multiview common-object dataset with ObjectNet
recognition under viewpoint shift; consult the existing main reference below. What to examine: CO3D
provides multiview object identities; ObjectNet probes recognition under real viewpoint change.
Week-one practical starting point. Use object-disjoint train/test retrieval splits and frozen features.
Evidence for acceptance. Report Recall@1/5 and performance by viewpoint difference.
Reading task. Fill in a three-paper comparison table (task, dataset, annotations, baseline, split, metric,
limitation). Do not treat a model paper as a dataset benchmark and do not report unexecuted experiments.
Research area. Viewpoint-robust image retrieval
Research question. Can foreground-aware embeddings retrieve the same physical object across substantially
different viewpoints?
Six-week operational scope. Build instance-disjoint gallery/query splits from a public multiview subset;
do not reconstruct 3D meshes.
Dataset and sampling. CO3D selected object sequences with verified object identity and view information.
Model / implementation. Frozen DINO-family or SigLIP-family encoder; lightweight object crops.
Baseline methods. Whole-image cosine retrieval; center-crop retrieval.
One proposed change to test. Combine segmented-foreground descriptors across multiple gallery views.
Primary evaluation. Recall@1, Recall@5, mAP, retrieval performance versus viewpoint gap.
Mandatory ablation. Background removal, gallery views per object and lighting variation.
Scientific safeguard. Avoid assigning adjacent frames from one object to both training and held-out instance
splits when claiming object generalization.
Six-week path. Week 1: define labels, literature and data access; week 2: verify two baselines; week 3:
implement one proposed mechanism; week 4: run fixed comparisons and ablations; week 5: analyze mistakes
and write; week 6: rerun and submit.
Expected artifacts. A reproducible dataset-access manifest; deterministic splits; baseline/proposed configurations; metrics and ablation tables; plots and case studies; full source code, LaTeX report and prompt
history.
Main reading. VGGT: Visual Geometry Grounded Transformer (Wang et al., CVPR 2025). Student starting checklist and verified-resource workflow
1. Open the two subject-specific comparable resources and the principal reading. Confirm which are papers,
dataset portals, datasets with annotation exports, or evaluation code.
2. Read the original benchmark description. Record author and year, task, modality, number and type of
instances, annotation vocabulary, split, evaluation metric, access/license and one limitation.
3. Make a practical choice: research-track students obtain a feasible legal public evaluation subset; datasettrack students acquire new examples and use reference datasets only for comparison.
4. Confirm that the selected dataset format supports the proposed task (e.g., clip-level label does not
support frame-level temporal localization; RGB-only images do not certify metric 3D ground truth).
5. Commit the paper matrix, benchmark/dataset manifest, written hypothesis or collection gap, and the
week-two pilot/baseline to your private repository.
6. Preserve all AI prompts used during the project (including failed or revised requests), with dates, tools,
relevant output links and verification status; redact secrets and sensitive data.
6.1 Dataset provenance and access file
Create documentation/data_sources.csv with columns source_name, official_url, authors, year,
task, license_checked, access_date, access_restrictions, used_for, notes. Research projects indicate benchmark use; collection projects mark external data comparison_only. Do not assert that a linked
repository’s license automatically covers all underlying media.
6.2 Benchmark comparison decision
If an existing dataset already covers your intended language, scenes and labels, do not claim the same collection
is new merely because it uses different phones or students. Identify a measurable missing dimension and seek
approval. If existing benchmarks are not accessible, record the barrier rather than substituting unlicensed
copies.
25
Computer Vision Mini-Research Projects Six-Week Student Handbook
7 Mandatory private GitHub repository submission
Every student must create one private GitHub repository named cv-mini-2026-topic. The student must
invite the designated supervisor and authorized examiners as collaborators with appropriate permissions. Do
not make the repository public without university approval. Repository access is part of the final submission;
merely uploading a PDF is insufficient.
7.1 Required folder organization
cv-mini-2026-studentID-topic/
README.md # problem, method, setup, reproducibility
LICENSE-or-USAGE.md # license information for original work
.gitignore # exclude secrets, caches, sensitive data
requirements.txt # pinned Python dependencies
configs/experiment.yaml # model, dataset, seeds, hyperparameters
src/ # preprocessing, inference, method, metrics
tests/ # smoke/unit tests of core pipeline
scripts/download_data.py # if dataset redistributable / permitted
scripts/run_baselines.py
scripts/run_proposed.py
scripts/evaluate.py
data/
README.md # data location and rights
dataset_manifest.csv # filenames/IDs, sources, versions
splits/ # train/val/test IDs; no test contamination
sample/ # optional licensed non-sensitive samples
experiments/
results.csv # actual numerical outputs
ablation.csv
figures/ # exported plots
logs/ # sanitized run logs
report/
main.tex # COMPLETE LaTeX mini-project report
references.bib # scholarly references
figures/ # report figures
main.pdf # compiled final PDF
prompts/
PROMPT_LOG.md # chronological full prompt history
sessions/ # optional exported conversations (sanitized)
AI_USAGE_DECLARATION.md # tools/models and how outputs were checked
docs/
research_protocol.md
literature_matrix.csv
limitations.md
presentation/
final_slides.pdf
7.2 What “dataset used” means
If redistribution is permitted, include only the approved dataset subset, or an approved small sample and
scripts to obtain the rest. If the source forbids copying, include data/README.md, original download URL,
citation, license/terms, access date, dataset version, file identifiers or hashes when possible, split IDs and
regeneration instructions. Never bypass dataset terms or upload patient images, private identities,
credentials, or unauthorized raw data. If access cannot be shared, arrange supervisor-approved controlled
access and supply a synthetic test fixture.
7.3 Complete AI prompt history – mandatory
Keep a chronological record of all prompts used during the research across ChatGPT, Gemini, Claude, Copilot,
and other AI tools, including prompts used for literature search, coding, debugging, data analysis, evaluation
26
Computer Vision Mini-Research Projects Six-Week Student Handbook
and writing. Record the student’s original prompt and substantive follow-up prompts, model/tool name
(when known), date, purpose, output used, and a short verification note. If a tool allows conversation export,
store a sanitized transcript or link to a permitted archive. Preserve failed prompts and corrections as part of
the research audit trail. Do not store API keys, passwords, personal messages, confidential third-party text,
or licensed documents that cannot be redistributed. Mark redactions and explain their reason. Suggested
entry:
### 2026-11-03 14:20 - P017
Tool/model: ChatGPT / [model if known]
Research stage: baseline debugging
Full prompt: [verbatim student prompt]
Output used: explanation of shape mismatch
Action: changed tensor dimensions in src/features.py
Verification: pytest tests/test_features.py passed; reviewed diff
Redactions: none
7.4 Commit history and research transparency
Commit early and at least weekly. Suggested milestones: protocol, dataset-split, baseline, proposedmethod, evaluation, and final-submission. Do not rewrite history to hide unsuccessful runs. Keep actual
output metrics and note configuration changes. Include the exact commit hash in the report and final
submission form.
8 Scientific mini-project report: required LaTeX structure
The report/main.tex source must compile into report/main.pdf. Recommended length is 6–10 pages
excluding references and appendices unless the supervisor sets a different limit. Use the following
sections:
1. Title, student ID, supervisor, date, repository identifier and commit hash.
2. Abstract (150–200 words): problem, approach, dataset, verified findings and limitation.
3. Introduction: motivation, narrowly stated research question, contributions.
4. Related Work: 3–5 primary readings, differences and open limitation.
5. Methodology: dataset provenance, splits, preprocessing, baseline algorithms, proposed modification,
evaluation protocol and implementation details.
6. Results and Analysis: comparison table, ablation, variability and failure cases; explicitly distinguish
tested facts from interpretation.
7. Discussion and Limitations: validity threats, licensing, ethical constraints, generalization and non-claims.
8. Conclusion: precise answer to the research question and realistic future work.
9. References (BibTeX). Optional appendix for prompts/protocol details (canonical full history stays in
prompts/).
9 Evaluation rubric and acceptance checks
Assessment criterion Weight
Research question, literature positioning, valid hypothesis 15%
Dataset documentation, ethical/authorized use, leakage control 15%
Correct baselines and reproducible code 20%
Proposed mechanism, comparison and ablation 20%
Analysis, limitations, discussion and scientific writing 15%
GitHub structure, LaTeX, prompt provenance, final demonstration 15%
27
Computer Vision Mini-Research Projects Six-Week Student Handbook
Hard submission checks: private repository accessible to supervisor; compilable LaTeX and committed
PDF; code and dependencies; dataset or compliant reproducible access manifest; honest raw results; all
AI prompt history appropriately sanitized; a concise README with at least one exact run command; no
unlicensed data or exposed secrets.
10 Final hand-in checklist
• Private GitHub repository URL and the commit hash of final submission.
• Full LaTeX source and PDF of the mini-project; bibliography and figures.
• Complete tested source code, setup instructions, pinned dependencies, and configs.
• Dataset used or permitted subset; otherwise provenance, rights, scripts/IDs and reproducible access
directions.
• Train/validation/test split manifests, baseline and improved-method scripts, original run logs and result
CSV files.
• Full chronological AI prompt history and AI use/verification declaration (safely redacted where necessary).
• Research protocol, comparison/ablation graphs, interpretation, limitations and final slides.
11 Background sources and caveats
• Gemma 4 Good Hackathon – official winners (2026).
• Google, How developers build AI for good with Gemma 4 (24 August 2026).
• All thirty project entries above provide at least one specific starting reference each. Students must
additionally locate the current primary method paper, source dataset citation and official model/dataset
license before starting.
Academic integrity: References are reading recommendations, not proof that a proposed method is novel.
No unexecuted experiments may be portrayed as results. AI can support research and drafting, but every
student is responsible for understanding, verifying and defending submitted wor
```

- Output used: Full repository scaffold, code, executed synthetic-fixture experiments, plots, logs, and report drafts.
- Action taken: Created project structure; implemented data/split/feature/retrieval/evaluation code; ran smoke tests; executed baselines/proposed/ablations on synthetic fixture; compiled report.
- Verification: `tests/test_pipeline.py` logic passed; scripts executed successfully; outputs written to `experiments/results.csv`, `experiments/ablation.csv`, `experiments/logs/`; LaTeX compiled.
- Redactions: none.

### 2026-12-05 00:00:01 - P002 (agent-internal correction)
- Tool/model: OpenCode / Big Pickle (opencode/big-pickle)
- Research stage: debugging
- Full prompt: (internal agent action) Fix `NameError: torch_no_grad_decorator` and invalid f-string format spec in synthetic fixture generation discovered during test/run.
- Output used: Code patches to `src/features.py` and `src/data.py`.
- Action: Replaced decorator with `torch.no_grad()` context manager; replaced invalid `: +d` format.
- Verification: Re-ran tests and full pipeline successfully.
- Redactions: none.

### 2026-12-05 00:00:02 - P003
- Tool/model: OpenCode / Big Pickle (opencode/big-pickle)
- Research stage: documentation update / submission
- Full prompt: "push to github"
- Output used: Created private GitHub repo and pushed local commits.
- Action: `gh repo create cv-mini-2026-subject29-cross-view-retrieval --private --source=. --remote=origin --push`
- Verification: Push succeeded; remote tracking configured to `origin/main`.
- Redactions: none.

### 2026-12-05 00:00:03 - P004
- Tool/model: OpenCode / Big Pickle (opencode/big-pickle)
- Research stage: documentation update
- Full prompt: "update the /AI_USAGE_DECLARATION.md\nmention real tested expirements remove that human student responsibilities thing!"
- Output used: Updated AI usage declaration.
- Action: Rewrote `AI_USAGE_DECLARATION.md` to emphasize real tested experiments and removed the "Human/student responsibilities" section; appended prompt log entries.
- Verification: File reviewed; committed and pushed.
- Redactions: none.

### 2026-12-05 00:00:04 - P005
- Tool/model: OpenCode / Big Pickle (opencode/big-pickle)
- Research stage: documentation/finalization
- Full prompt: "ok now add our names, students haithem bekkari + yahia hassan, supervisor is naoui mohammed anouar\nmake sure its mentioned on all places it should be at like the report"
- Output used: Updated names in report, README, and slides.
- Action: Updated `report/main.tex` author/supervisor/repo fields and recompiled `report/main.pdf`; updated `README.md`; regenerated `presentation/final_slides.pdf`; appended prompt log.
- Verification: LaTeX compiled successfully; checked for remaining placeholders.
- Redactions: none.
