# Three-minute presentation script

Read the quoted paragraphs aloud. Bracketed directions are for the presenter. Allow about three minutes, including clicks. Presenter notes should remain off in the projected demo.

## Opening — about 15 seconds

[Open the existing demo in **Present** and press **Start demo**.]

“The model sometimes leaves visible damage out of its answer. We tested whether relevant information remained inside, whether the damaged pixels mattered, and whether an internal patch restored the report. These are saved experiments with the seven-billion-parameter model. No model is running now.”

## 1. Can we read what the answer left out? — about 50 seconds

[Before clicking **Show recorded result**, point to the separately trained reader.]

“First, we trained a separate reader of the model’s saved internal numbers. We asked whether it could distinguish cases where lamp damage was annotated but omitted from the answer, from cases without a lamp annotation.”

[Click **Show recorded result**. It reveals the ranking score, with its explanation.]

“The ranking score is 0.97. A score of 0.50 is the chance reference. This means lamp-positive states usually ranked above lamp-negative states. It does not mean the model answered 97 percent of photographs correctly.”

[Click **Compare gray blank**. Keep the original result visible.]

“With a uniform gray replacement, the score is about 0.48. That comparison checks sensitivity to image content. Readable information alone does not prove the model uses it to write its answer.”

[Click **Next**.]

## 2. Does hiding the damaged area change the answer? — about 55 seconds

[Before clicking the cover buttons, point to all three aligned views.]

“Next, we covered the annotated damage. We also covered a matched area that avoided the recorded damage annotations. The original image stays visible for comparison.”

[Click **Cover matched other area**, then **Cover annotated damage**. These reveal saved conditions, not new inference.]

“Across 134 matched photographs, the selected damage label was reported 66 percent of the time with the original image, 63 percent with the matched control, and 41 percent with the damage covered. These percentages average across question wordings and mask fills; they are not counts of photographs.”

“Covering the damage reduced reporting by about 22 percentage points beyond the matched control. This supports the damaged region supplying useful evidence. The control area was annotation-negative; we cannot promise it was completely healthy.”

[If photographs are available, identify them as one recorded case, separate from the cohort summary. In aggregate-only mode, the illustrations are labeled schematics. Click **Next**.]

## 3. Can an internal patch bring the report back? — about 50 seconds

[Before clicking **Show recorded result**, point to the patch schematic.]

“Finally, we used the original image as a privileged reference and patched one internal state while the damaged region remained covered. A layer is a processing stage inside the model. This experiment uses a different cohort.”

[Click **Show recorded result**. It reveals **0 of 48 eligible image–question pairs**.]

“No lamp reports were restored. These were cases where the original image reported lamp damage, covering it removed that report, and the patch passed the measurement checks.”

[Optional: click **Compare full-state replacement at this location**.]

“Full-state replacement restored zero of 51 eligible pairs. Eligibility differs, so these are not identical samples. We tested one layer and one token position. This does not rule out other patch locations, and it is not autonomous image repair.”

## Finish — about 10 seconds

[Click **Finish**. Leave the conclusion visible. Do not press **Start again** during the conclusion.]

“The three steps establish readable internal information, sensitivity to damaged pixels, and the limits of this particular patch. Detailed controls and earlier studies remain available in Explore.”
