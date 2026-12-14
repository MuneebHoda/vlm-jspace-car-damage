# J-Space Studio — the eight-minute talk

Choose **Full screen** on the title. Use **Next** to reveal each cue. **Previous** takes you back. Italics are silent stage directions. The experiment comparisons and study details work on demand. The main story works with Next alone.

## 0:00 · A report on a CCC assessor’s desk

*Hold the title for a beat.*

Imagine you review vehicle damage at CCC. You have a photograph and an AI-written draft. If the draft missed a broken headlamp, what would make you look again before signing off?

## 0:17 · The idea from Anthropic

*Next. Let the title fall.*

We borrowed an idea called J-Space from Anthropic. It uses familiar words to read activity inside a model. Before we try it with a headlamp, try this.

## 0:34 · Ask the room

*Next. Leave four seconds of silence after the question.*

What animal barks? Hold your answer.

## 0:43 · Dog, fox, wolf

*Next. Give the three words a moment to land.*

Who thought of dog? Fox and wolf are plausible too. Here, dog has the strongest signal. The other two have weaker ones. Inside a model we’d only see numbers. How could we recognize that preference for dog?

## 1:04 · Follow a change

*Next. Trace the path from the early signal to the word score.*

A model gives each possible next word a score. Suppose we nudge an earlier signal. If the score for dog moves, we’ve found a connection we can measure. Let’s try one.

## 1:20 · Try the nudge

*Next. Optionally drag the slider. After touching it, click Next to continue.*

Watch the right side. A push on the left brings the response down. We can measure this for every pair of signals and collect their responses in a table. That table is a Jacobian. That’s the J.

## 1:39 · Average the connection

*Next. Follow the outlined square across the three examples.*

A dog can bark, guide someone, or chase a ball. The connection changes with context. Average the same square across examples and we get one reference map.

## 1:56 · Turn the word into an arrow

*Next. Point to dog. The next cue selects lamp automatically on the clicker path.*

Follow the average map backward from dog. You get an arrow telling you where to look in an earlier layer. We can build one for lamp the same way.

## 2:09 · Give the lamp direction a job

*Next. Follow the fitted arrow to its tip, then point to the dashed gap. Advance with the word lamp still on screen.*

The word direction explains the solid part. The dashed gap is the remainder. Keep that gap in mind. Could our direction for lamp help you review a real damage report?

## 2:25 · Give the room the photograph

*Next. Leave four seconds for the room to inspect the uncovered car before you advance.*

This is CarDD, a dataset of vehicle photos with damage marked by people. We asked Qwen to choose every visible type of damage from six labels. What would you report?

## 2:46 · See what the annotators marked

*Next. Let the audience compare its own answer with the boxed regions.*

CarDD marked dents, a scratch, and a broken lamp. Qwen saw the photo and the question. Here’s its answer.

## 2:59 · Read Qwen’s answer

*Next. Pause as the answer appears. Keep the optional vocabulary disclosure closed unless someone asks about wording.*

Dent, scratch, crack, glass shatter. What’s missing? You saw the broken lamp. The annotator marked it. Qwen left it out of its answer on the uncovered photo. Could we still pick up the word inside?

## 3:21 · Read the same photo inside Qwen

*Next. Point to the highest mark in the middle. The exact ranks are available under Reading details.*

Same photo, same question. Each pane is a layer. A higher mark puts lamp words closer to the front of the vocabulary. They ranked best in the middle, still far down the list.

## 3:39 · Widen the view

*Next. The panes now summarize a separate validation group.*

What about other cars? Each pane now shows the middle rank across validation photos with an annotated broken lamp. This time the prompt left the damage categories unnamed. The lamp words rose, then fell again. A ranking is a clue. We wanted to test what actually mattered.

## 4:06 · Put back the picture information

*Next. Follow the photograph into the image positions. Pause on the comparison.*

We covered lamps that Qwen had named. Qwen represents the picture with image tokens and the question with other tokens. When covering the lamp removed its label, we put back the early signals from the original run. Restoring just the image positions brought the lamp back eighty-five percent of the time. Restoring just the other positions brought it back zero percent. So what was in that visual change?

## 4:43 · Test the remainder

*Next. Point to the word-linked part and the remainder. The equal-strength comparison is available if asked.*

Remember the dashed gap? We tested each part on missed lamp or scratch labels. At its original size, the remainder brought back sixty-two percent. The word-linked part brought back two percent. The remainder was much larger, and at equal strength the comparison was inconclusive. Both experiments needed an uncovered copy. At a CCC review desk you have one photo and a draft. Could we spot a missing lamp there?

## 5:22 · Practice with an answer key

*Next. Start with the two headlamps. Trace a photo through Qwen, then trace its label directly to the small reader.*

Look at these practice examples. One has a broken lamp marked. The other has none marked. For each photo, we save the numbers inside Qwen just before it writes. That’s our snapshot. If the reader gives a marked lamp a low score, the answer key helps it adjust. Over many photos the reader learns. Qwen stays fixed. That little reader trained with human labels is a supervised probe.

## 6:00 · Hide the answer key

*Next. Leave the answer key closed. Give the room a few seconds to look and answer.*

Different car. Qwen wrote “dent.” The reader gets only the snapshot. Its lamp score clears the cutoff we fixed on other photos. What would you check before opening the answer key?

## 6:20 · Open the answer key

*Next. Keep your pointer on the same photo. Give the box a beat to appear, then point to the change in the report.*

CarDD marked that headlamp. The rule kept dent and added broken lamp, matching the human labels. Across all the broken lamps Qwen missed, how often did this work?

## 6:38 · Weigh the benefit and the cost

*Next. Point to the filled marks first, then to the trade-off underneath.*

We recovered seventy-three percent of the annotated broken lamps the original reports missed. Each dot is one such omission. Now consider everything the rule added. Nineteen percent of those additions had no matching annotation. A reviewer would have to inspect those photos to know why. We had examined these validation photos previously, so a fresh evaluation is still needed.

## 7:13 · Return to the CCC desk

*Next. Hold the review flag. The reference annotation is optional.*

Back at CCC, here’s our opening photo. The experiment added a label automatically. At the review desk we propose a flag instead. “Check for a missed broken lamp.” The assessor looks at the photo and decides what to sign.

---

## If the Studio illustration appears

*Use these lines in place of the photograph, annotation, and report narration. “This illustration shows the kind of car we asked Qwen to inspect. What would you include in its damage list? The illustrated answer mentions a scratch, yet the damaged lamp is visible. Where in the model would we look for lamp-related words?” The layer sequence then uses the validation group. At the close, call the flag a proposed review step.*

*The probe can switch to its own illustration independently. If it does, introduce it with “Here’s an illustrated example. Imagine the draft says dent and the reader’s lamp signal clears our cutoff. What would you check?” On the reveal say “The example answer key marks a broken lamp. Our rule would add it to the draft. Now let’s look at how often that worked on the real cases.”*

## Evidence for questions

- Wes Gurnee and colleagues at Anthropic, Verbalizable Representations Form a Global Workspace in Language Models, July 2026. https://transformer-circuits.pub/2026/workspace/
- The dog, fox and wolf signals are a qualitative teaching illustration. The nudge and word arrows come from the Laboratory’s two-dimensional example. No human responses or animal logits were measured for this riddle.
- CarDD training photo 000063 is the exact JPEG in the original closed_v1 Qwen2.5-VL-7B-Instruct baseline run. CarDD supplied the boxes and Qwen returned a list of labels. Crack and glass shatter were additional outputs without matching annotations for this photo. The first layer view shows its eight original, pre-generation Jacobian lamp-family readings with the same prompt. Its best rank is 50,515 at layer 11.
- The probe prediction and reveal use a different car, validation photo 003196. In the saved A12 scoring run its lamp score was 2.1814, above the locked cutoff of 0.1450. Qwen originally returned dent. The direct-add rule added lamp broken. Both labels appear in the CarDD annotation.
- The second layer view uses a separate, label-free prompt and shows median ranks for the lamp vocabulary family across 139 lamp-positive validation photos from a cohort of 810. Layer 11 is the strongest of the eight measured positions.
- A3 restored clean hidden states at block 0 in masked runs. Among 34 eligible photo–prompt pairs from 24 training photos, image-only restoration recovered 29/34 (85%). Non-image-only restoration recovered 0/34. The experiment used the original unobscured input as a reference.
- If someone asks where in the picture the evidence lived, open Study details on the image-token cue. In a separate A5 cohort of 24 training photos, copying clean signals at image positions overlapping the annotated lamp restored 34/40 eligible reports (85%). Copying the remaining image positions restored 3/40 (7.5%). The experiment used known lamp locations.
- A10 split the clean-to-masked change into its word-linked part and its remainder. At their natural sizes, the two parts recovered 1/53 (2%) and 33/53 (62%) eligible lamp-or-scratch omissions respectively. With matched strength they recovered 14/53 (26%) and 18/53 (34%). Across all 400 photo–prompt pairs, the primary equal-strength comparison was inconclusive.
- A12 fitted the lamp probe on training data, using block-22 activity at the last prompt position before generation. The threshold was calibrated on 405 photos and scored on 405 different, previously examined validation photos. Of 64 annotated lamp omissions, the rule recovered 47 (73%). Of 58 newly added labels, 11 (19%) had no matching lamp annotation. A fresh holdout and a study with CCC assessors would be needed to estimate reviewer workload and practical benefit.
