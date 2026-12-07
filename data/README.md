# Data

Not stored in git (too large). Published as **GitHub Release assets** (`data-v1`):

| Asset | Rows | Contents |
|---|---|---|
| `training_data_real.json.gz` | 164,670 | REAL step-labelled rows (13 poses, 74 step labels) |
| `bad_form_samples.json.gz` | 29,600 | generated incorrect/correct rows with measured joint error + correction |

Row format: `{"poseName","stepIndex","label","features":[99],"imuFeatures":[6]}` —
`features` are hip-centered, torso-normalized MediaPipe landmarks; `label = poseName + "_Step" + stepIndex`.
Bad-form rows add `form`, `error`, `correction`. Synthetic rows carry `"synthetic": true`.

Synthetic step-classifier rows are NOT downloaded — they are rebuilt deterministically from the real
file by `scripts/build_dataset.py` using `dataset_config.json` (verified identical to the delivered set).

**Privacy:** rows contain landmark coordinates and sensor values only — no names, ages or video.
Confirm your participant consent / ethics approval covers public redistribution before making the release public.
