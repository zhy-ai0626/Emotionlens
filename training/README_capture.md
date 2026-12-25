# Recording new people

Three steps, all in `training/`:

```
python capture.py --subject user7 --mode candid --duration 600 --no-sound   # 1. record
python label_captures.py label --annotator 1                                # 2. two people label
python label_captures.py label --annotator 2
python label_captures.py import                                             # 3. into prelabels.csv
```

Pass `--help` for all options. Needs `opencv-python` and `numpy`
(`pip install -r requirements.txt`) and, on macOS, camera permission:
**System Settings -> Privacy & Security -> Camera**.

## Before anybody is recorded

- Ask the course supervisor whether the university wants an ethics approval for
  recording people. The consent text in `capture.py` is a draft by the project, not
  legal advice.
- Take adults only, and nobody who depends on you for a grade or a job.
- Each person gets the next free code (`user7`, `user8`, ...). Keep the list of
  names and codes, if you need one for deletion requests, outside this repository.

## Consent

`capture.py` prints the consent text (English and Chinese) before the camera
opens. The **participant** reads it and types `I AGREE`; anything else ends the
program and nothing is recorded. The version of the text and the time go into the
`consent` column, and `label_captures.py import` refuses photos without it. If you
change the text, change `CONSENT_VERSION` too.

Somebody wants their data deleted. Remove, for that `userN`:

- photos: `raw/<userN>/`, `raw_face*/<userN>/`;
- rows in `captures.csv`, its backups `captures_before_*.csv`, `prelabels.csv` and
  the merged `dataset*/*.csv`;
- `label_agreement.json`: run `label_captures.py import` again after deleting the
  rows, it is rebuilt from `captures.csv`;
- models and reports: `final_outputs/*/personalized_<userN>*`;
- the public-model comparison, if it was collected with this person:
  `final_outputs/public_models/photos.csv` (file names and labels),
  `predictions.npz` (one row per photo) and `summary.json` (scores per person)
  belong together, so either run `compare_public_models.py --collect` again without
  the person or go back to the last version from before in git;
- Google Drive: training bundles, unpacked copies, `results_*` folders (LOSO fold,
  `loso/plan.json`, logs) and the `meta.csv` and `.npz` files of
  `bench_public_models.py`.

What was pushed stays in the git history, and trained models cannot forget; the
consent text says so.

## Protocol

At least 15 people. Per person at least two sessions on different days, with
different light. In every session record spontaneous expressions first, then the
posed ones, so that the person does not yet know which emotions you are after.

### Spontaneous expressions (`--mode candid`, about 10 minutes)

1. Say: "You will watch some short clips, just watch as you normally would." Say
   that some may be sad, tense or unpleasant, and that they can skip a clip or
   stop. Do **not** name emotions and do not ask for expressions.
2. Play the clips on another screen or a tablet right next to the camera, face
   turned to the camera, lamp or window in front, not behind. The capture window
   stays with the operator (it needs the keyboard focus) and out of the person's
   sight: people who see themselves start posing. Always use `--no-sound`.
3. Use 7 or 8 clips of 45 to 90 seconds that aim at different emotions: one calm
   clip first, one or two funny ones, a surprising one, a sad one, an annoying or
   unfair one, a mildly disgusting one, a tense one. Nothing graphic or
   traumatic. 20 to 30 seconds of a calm picture between two clips. End with a
   funny one. Change the order from person to person.
4. The operator starts a clip and presses SPACE in the capture window at the same
   moment, for every clip including the first. The next picture follows 3 seconds
   later. Sit out of view and do not talk or laugh along.
5. One frame is taken every 2 seconds (`--interval`). Most will be neutral; that
   is how people look, do not delete them. What a clip was meant to cause is
   **not** a label, only what the annotators see is.

### Posed expressions (`--mode posed`)

```
python capture.py --subject user7 --mode posed --target 15 --countdown 3
```

Keys 1-8 choose an emotion and take a burst of 3 frames, SPACE repeats, `u` deletes
the last burst, `n` goes on, ESC ends. Let the person relax for at least 3 seconds
between two bursts and vary the strength of the expression: presses for the same
emotion with a pause of 2 seconds or less count as one burst later. Five separate
bursts per emotion are worth more than one long one. On exit a summary shows which emotions are missing.

## What is saved

`raw/<subject>/<session>/frame_NNNN.jpg`: the **whole camera frame**, also when no
face is found in it. Faces are cut later (`training.py face_crop`), so a better
detector can be used on the same photos. Blurry frames (`--blur-threshold`) are
skipped. The session name is the start time unless you pass `--session`; a session
folder that exists already is refused. If the camera delivers nothing for 5
seconds, the program stops.

One row per frame in `captures.csv` (not in git), written together with the photo,
so nothing is lost if the program is closed. Do not keep the file open in Excel
while recording or labelling: on Windows that locks it and the program stops.

| Column | Meaning |
|---|---|
| `filepath`, `subject`, `session`, `mode` | |
| `capture_label` | emotion asked for (posed); empty for candid |
| `timestamp` | milliseconds |
| `burst_id` | posed: one per key press. candid: one per clip, `c03` is the third clip, `c00` the time before the first. Bursts never get split between training and evaluation |
| `face_x`, `face_y`, `face_w`, `face_h` | largest face in the saved frame, in pixels (YuNet, the app's detector); empty if none was found |
| `consent` | version of the consent text and time of agreement |
| `annotator_1`, `annotator_2` | the two labels |

## Labels

Two people label every photo on their own, without talking about it. The window
shows the face only, in shuffled order, never the instructed emotion or the other
answer. Keys 1-8 for the emotion, `0` = unusable (no face, impossible to tell),
SPACE = same as before, `b` = back, ESC = stop and go on another day. Neither of
them should be the person in the picture. Both can label at the same time, and
somebody else can be recorded meanwhile.

`import` brings `prelabels.csv` in line with the labels: it adds the photos with two
equal labels (public: code, file name, time and labels) and writes the agreement,
overall and per person, to `label_agreement.json`. `--dry-run` shows it without
writing. Photos with two
different labels are left out. They are the difficult ones, so a score on the rest
is a little too good: always report how many were left out. Cohen's kappa below
about 0.6 means the two people do not mean the same thing by the emotions; agree
on examples and label again before training:

```
python label_captures.py label --annotator 1 --again --subject user7
python label_captures.py label --annotator 2 --again --subject user7
python label_captures.py import
```

`--again` first saves `captures.csv` as `captures_before_<time>.csv`, then removes
that person's answers and asks the photos anew. To go on after ESC leave `--again`
out. The next `import` updates changed labels in `prelabels.csv` and removes photos
the two no longer agree on; it refuses while photos that are already in
`prelabels.csv` still wait for an answer. Do not edit the rows of new people in
`prelabels.csv` by hand, `import` would undo it.

Then go on with "Adding people" in `README_training.md`.
