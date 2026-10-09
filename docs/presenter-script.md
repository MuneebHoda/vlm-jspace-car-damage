# Three-minute presentation script

Read the quoted paragraphs aloud. Bracketed directions are for the presenter. Allow about three minutes, including clicks. Presenter notes should remain off in the projected demo.

## Opening — about 15 seconds

[Launch the existing demo with **Start Demo.command** or `./demo`, use the existing private login, and press **Start demo**. This local mode shows the saved photographs. The portable file uses labeled schematics when private photographs are unavailable.]

“The model sometimes leaves visible damage out of its answer. We tested whether relevant information remained inside, whether the damaged pixels mattered, and whether an internal patch restored the report. These are saved experiments with the seven-billion-parameter model. No model is running now.”

## 1. Can we read what the answer left out? — about 55 seconds

[Before clicking **Show recorded result**, point to the actual photograph and its reported damage labels on the left.]

“This photograph has annotated lamp damage, but the saved answer leaves that label out. We trained a separate reader of the model’s internal numbers to distinguish omitted lamp cases from cases without a lamp annotation.”

[Click **Show recorded result**. It reveals the cohort ranking score on the right. The photograph and its recorded labels stay visible.]

“Across the saved cases, the ranking score is 0.97; 0.50 is the chance reference. Lamp-positive states usually ranked above lamp-negative states. This is neither a score for this photograph nor the model’s answer accuracy.”

[Click **Compare gray blank**. Keep the original photograph, saved labels and cohort result visible.]

“With a uniform gray replacement, the score is about 0.48. That comparison checks sensitivity to image content. Readable information alone does not prove the model uses it to write its answer.”

[Click **Next**.]

## 2. Does hiding the damaged area change the answer? — about 55 seconds

[Before clicking the cover buttons, point to the original photograph.]

“Next, for this scratch example, we covered the annotated damage and a matched area that avoided recorded damage annotations. The photographs and labels on the left belong to one saved case. The percentages on the right describe the whole matched cohort.”

[Click **Cover matched other area**, then **Cover annotated damage**. Point to each actual saved mask and its reported damage labels. The original stays visible. Click a photograph to enlarge it if needed, then **Close photograph**.]

“Across 134 matched photographs, the selected damage label was reported 66 percent of the time with the original image, 63 percent with the matched control, and 41 percent with the damage covered. These percentages average across question wordings and mask fills; they are not counts of photographs.”

“Covering the damage reduced reporting by about 22 percentage points beyond the matched control. This supports the damaged region supplying useful evidence. The control area was annotation-negative; we cannot promise it was completely healthy.”

[Click **Next**.]

## 3. Can an internal patch bring the report back? — about 55 seconds

[Before clicking **Show recorded result**, point to the original reference photograph, the photograph with damage covered, and their saved reported labels.]

“Finally, we used the original image as a privileged reference and patched one internal state while the damage remained covered. These photographs show one recorded example from a different cohort. A layer is a processing stage inside the model.”

[Click **Show recorded result**. It reveals the case's labels after the component patch on the left and **0 of 48 eligible image–question pairs** on the right.]

“No lamp reports were restored. These were cases where the original image reported lamp damage, covering it removed that report, and the patch passed the measurement checks.”

[Optional: click **Compare full-state replacement at this location**.]

“Full-state replacement restored zero of 51 eligible pairs. Eligibility differs, so these are not identical samples. We tested one layer and one token position. This does not rule out other patch locations, and it is not autonomous image repair.”

## Finish — about 10 seconds

[Click **Finish**. Leave the conclusion visible. Do not press **Start again** during the conclusion.]

“The three steps establish readable internal information, sensitivity to damaged pixels, and the limits of this particular patch. Detailed controls and earlier studies remain available in Explore.”
