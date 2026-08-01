# Dataset access requests

Both datasets used or planned for this work are access-controlled and cannot be
downloaded programmatically. Each requires a human request from an institutional
address. Fill in the bracketed fields and send.

Track responses here:

| Dataset | Route | Requested on | Status |
|---|---|---|---|
| DAiSEE | Kaggle mirror | 2026-08-02 | **obtained** -- complete, 8571/8571 labelled clips matched |
| EngageNet | Email | | not yet sent |

---

## 1. DAiSEE -- obtained

Re-acquired from the public Kaggle mirror rather than the original request form,
which avoids the ~1 week turnaround:

    kaggle datasets download olgaparfenova/daisee -p <dest> --unzip

Verified complete against the official label files: Train 5358/5358, Validation
1429/1429, Test 1784/1784 clips matched, zero missing. Note that clips are split
across two container formats -- 8,232 `.avi` plus 836 `.mp4`, totalling the
official 9,068 -- so any integrity check that counts only `.avi` will wrongly
report ~9% of the data as missing.

The original request route remains the canonical source if the mirror is ever
withdrawn:

**Form:** https://docs.google.com/forms/d/e/1FAIpQLSeRIjWnqBNqhFaIMnmUshkQJ6gH_HWuN425JRK_WYTPJ1pSHQ/viewform?usp=sf_link

**Contact:** daisee-dataset@iith.ac.in (allow ~1 week)

**Size:** ~15 GB extracted. Check free disk before starting.

Terms to honour, from the dataset page: cite Gupta et al. (2018) and Kamath et
al. (2016); research use only; do not redistribute the images to third parties.
The last of these is why `data/raw/` stays in `.gitignore`.

After download, the tree must look like this for the existing scripts to run
unchanged (paths hardcoded in `eager/per_dimension_eval.py:37` and
`eager/daisee_ingest.py`):

    data/raw/daisee/
      Labels/
        TrainLabels.csv
        ValidationLabels.csv
        TestLabels.csv
      DataSet/
        Train/ Validation/ Test/

Then rebuild the feature caches (this is the slow step -- MediaPipe over ~9k
clips):

    python -m eager.run_extended_ingest

---

## 2. EngageNet (cross-dataset validation)

**To:** abhinav@iitrpr.ac.in
**Cc:** monisha.21csz0023@iitrpr.ac.in
**Subject:** EngageNet dataset access request -- cross-dataset evaluation of an explainable affect-adaptive interface

> Dear Dr. Dhall and Ms. [surname],
>
> I am [name], a [year] student at [institution], working under the supervision
> of [supervisor name, title]. I am writing to request access to the EngageNet
> dataset introduced in "Do I Have Your Attention: A Large Scale Engagement
> Prediction Dataset and Baselines" (ICMI 2023).
>
> We have built a real-time explainable affect-adaptive interface that estimates
> four cognitive-state dimensions from webcam video using MediaPipe facial
> blendshapes, and drives interface adaptation from the resulting predictions.
> Our models are currently trained and evaluated on DAiSEE alone, and a reviewer
> would reasonably ask whether the results generalise beyond that single
> dataset and recording setup.
>
> We would like to use EngageNet strictly as a held-out test set: applying our
> DAiSEE-trained engagement classifier to EngageNet clips with no fine-tuning
> and no training on EngageNet data, in order to report honest cross-dataset
> generalisation. EngageNet is well suited to this because its four engagement
> classes correspond closely to DAiSEE's four-level engagement scale, and
> because your baselines also derive MediaPipe landmarks, so the feature
> pipeline is directly comparable.
>
> We would of course cite the ICMI 2023 paper, use the data for academic
> research only, not redistribute it, and follow any additional terms or EULA
> you require. I am happy to provide a signed undertaking from my supervisor or
> institution.
>
> Thank you for considering this request.
>
> Sincerely,
> [name]
> [institution, department]
> [institutional email]

**Expected contents on approval:** ~11.3k 10-second clips, 127 subjects,
subject-independent splits (7983 train / 1071 validation / 2257 test), four
labels -- Highly-Engaged, Engaged, Barely-Engaged, Not-Engaged.

**Planned protocol once received** -- record this before running anything, so
the evaluation stays honest:

1. Extract the same 57-dim features (52 MediaPipe blendshapes + EAR/MAR/yaw/
   pitch/roll) used for DAiSEE. No re-tuning of the extractor.
2. Map EngageNet's four classes onto the binary high/low engagement target used
   in the paper: {Highly-Engaged, Engaged} -> high, {Barely-Engaged,
   Not-Engaged} -> low. Fix this mapping now, before seeing any results.
3. Apply the existing `results/eager/per_dimension_models/engagement.pkl`
   unchanged -- no fine-tuning, no re-calibration on EngageNet.
4. Report accuracy, macro-F1, ECE and Brier on EngageNet's test split, directly
   beside the DAiSEE numbers, and report the drop as-is.

A degradation is the expected outcome and is still a publishable, informative
result. It must not be tuned away after the fact.
