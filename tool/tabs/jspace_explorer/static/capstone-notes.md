# J-Space Studio — the eight-minute talk

Choose **Full screen** on the team slide. The talk runs on **Next**. **Previous** takes you back. Italics are silent stage directions.

## Before the clock starts · What did the AI miss?

*Leave the credits up while the room settles. Start the eight minutes when you press Next for the title.*

I’m Syed Muneeb Hoda. Chenxin Yan, Shang-Ming Wu and I worked together on this UIUC capstone. We’re grateful to our CCC mentors, Prateek Burman and Kasra Darvish. Special thanks to Brian Bailey, Matt Hebron and Gelareh Kalantari.

## 0:00 · A report on a CCC assessor’s desk

*Hold the title for a beat.*

Imagine you review vehicle damage at CCC. You saw the crack in that headlamp. The AI report says nothing about it. Would you sign it?

## 0:14 · The idea from Anthropic

*Next. Let the title fall.*

Could the model have picked up something it left out? We borrowed an idea from Anthropic called J-Space. It helps us read the model’s activity in familiar words.

## 0:30 · Follow the lamp through our three goals

*Next. Follow the light from the headlamp through the layers to the report.*

Our team asked three questions. Can we find a signal for a broken lamp? Does it appear across layers and photos? If we change that signal, does the report change? To see what a signal might be, try this.

## 0:51 · Ask the room

*Next. Leave four seconds of silence after the question.*

What animal barks? Hold your answer.

## 1:00 · Dog, fox, wolf

*Next. Give the three words a moment to land.*

Who thought of dog? Here, dog has a strong signal. Fox and wolf have weaker ones. Inside a model we’d see numbers. How could we recognize that preference for dog?

## 1:17 · Follow a change

*Next. Trace the path from the early signal to the word score.*

A model gives each possible next word a score. Suppose we nudge an earlier signal. If the score for dog moves, we’ve found a connection we can measure. Let’s try one.

## 1:34 · Try the nudge

*Next. Optionally drag the slider. After touching it, click Next to continue.*

Watch the right side. A push on the left brings the response down. We can measure this for every pair of signals and collect their responses in a table. That table is a Jacobian. That’s the J.

## 1:53 · Average the connection

*Next. Follow the outlined square across the three examples.*

A dog can bark, guide someone, or chase a ball. The connection changes with context. Average the same square across examples and we get one reference map.

## 2:09 · Turn the word into an arrow

*Next. Point to dog. The next cue selects lamp automatically on the clicker path.*

Follow the average map backward from dog. You get an arrow telling you where to look in an earlier layer. We can build one for lamp the same way.

## 2:23 · Give the lamp direction a job

*Next. Follow the fitted arrow to its tip, then point to the dashed gap. Advance with the word lamp still on screen.*

The green arrow is the part the word explains. The dashed gap is the remainder. Remember that gap. Now let’s take the word lamp into our experiment.

## 2:37 · From CarDD to a damage report

*Next. Follow the photo through Qwen to the six choices. These are the options the model received. Leave the answer for later.*

CarDD contains four thousand vehicle photos with damage marked by people. We give Qwen, our AI model, one photo and ask it to choose every label that fits.

## 2:54 · Give the room the photograph

*Next. Let the same photo expand. Give the room four seconds to look before you advance.*

Take a look at this car. What damage would you report?

## 3:04 · See what the annotators marked

*Next. Let the audience compare its own answer with the boxed regions.*

CarDD marked dents, a scratch, and a broken lamp. Qwen saw the photo and the question. Here’s its answer.

## 3:16 · Read Qwen’s answer

*Next. Pause as the answer appears. Keep the optional vocabulary disclosure closed unless someone asks about wording.*

Dent, scratch, crack, shattered glass. What’s missing? You saw the broken lamp. The annotator marked it. Qwen left it out of its answer on the uncovered photo. Could we still pick up the word inside?

## 3:39 · Read the same photo inside Qwen

*Next. Point to the highest mark in the middle. The exact ranks are available under Reading details.*

Same photo, same question. Each pane is a layer. A higher mark puts lamp words closer to the front of the vocabulary. They ranked best in the middle, still far down the list.

## 3:57 · Widen the view

*Next. The panes now summarize a separate validation group.*

What about other cars? Each pane now shows the middle rank across validation photos with a broken lamp. This time we left the categories out of the question. Lamp words rose and fell again. Could changing the signal change the report?

## 4:20 · Put back the picture information

*Next. Point to the illustrated grid, then the covered lamp. The two buttons let you replay the comparison.*

We switched to cars where Qwen did name the lamp. Then we covered it. When the label disappeared, we tried restoring signals from the uncovered picture. Restoring just the picture pieces, called image tokens, brought the label back eighty-five percent of the time. Restoring everything else alone brought it back zero percent.

## 4:50 · Try each part at its original size

*Next. Trace the illustrated car from left to right. Point to the cover in the last picture, then to the filled dots. The dots count results across the study.*

In this next experiment, the lamp stays covered. When “broken lamp” comes back in the report, we fill in a dot. Remember the green arrow and the dashed gap? We restored each part separately. The word-linked part recovered two percent of missing lamp or scratch labels. The remainder recovered sixty-two percent. But look at the sliders.

## 5:22 · Give both changes equal strength

*Next. Let the sliders line up. The outlines mark their original positions. Point to the two groups of filled dots.*

Think of strength like volume. It’s how much we change Qwen’s activity. Turn one up and the other down until they match. Now it’s twenty-six percent versus thirty-four percent. The full study showed no clear winner. We needed the uncovered photo to restore that signal. Could we spot a miss with just one photo and a draft report?

## 5:53 · Practice with an answer key

*Next. Compare the two lenses. Point to the human labels as you explain how the reader learns.*

One lamp is marked broken. The other has no such label. Just before Qwen writes, we save a snapshot of its activity. A little reader guesses the label from that snapshot. We use the human answer to correct its mistakes. Only the reader learns. That’s a supervised probe.

## 6:21 · Hide the answer key

*Next. Leave the answer key closed. Give the room a few seconds to look and answer.*

Different car. Qwen wrote “dent.” The reader gets only the snapshot. Its lamp score clears the cutoff we fixed on other photos. What would you check before opening the answer key?

## 6:41 · Open the answer key

*Next. Keep your pointer on the same photo. Give the box a beat to appear, then point to the change in the report.*

CarDD marked that lamp. When the score cleared the cutoff and the draft left the lamp out, our rule added it. How often did that recover a real omission?

## 6:56 · Weigh the benefit and the cost

*Next. Start with the missed lamps. Follow the same green dots into the second group, then point to the orange squares.*

We recovered seventy-three percent of the annotated broken lamps Qwen missed. Those are the green dots. Now look at everything we added. Nineteen percent had no matching annotation. A person needs to check those photos. We’d seen these validation photos before, so we need a fresh evaluation.

## 7:25 · Return to the CCC desk

*Next. Hold the review flag. The reference annotation is optional.*

Would you sign this report? In the experiment, the rule added the label automatically. At CCC, we propose a simple prompt. “Check the headlamp.” The assessor looks again and decides what belongs in the report.

---

## If the Studio illustration appears

*Use these lines in place of the photograph, annotation, and report narration. “This illustration shows the kind of car we asked Qwen to inspect. What would you include in its damage list? The illustrated answer mentions a scratch, yet the damaged lamp is visible. Where in the model would we look for lamp-related words?” The layer sequence then uses the validation group. At the close, call the flag a proposed review step.*

*The probe can switch to its own illustration independently. If it does, introduce it with “Here’s an illustrated example. Imagine the draft says dent and the reader’s lamp signal clears our cutoff. What would you check?” On the reveal say “The example answer key marks a broken lamp. Our rule would add it to the draft. Now let’s look at how often that worked on the real cases.”*

## Evidence for questions

- The opening headlamp is an illustration. The white car that returns at the end is the CarDD case. The masking study used other photos where Qwen originally named the lamp.
- CarDD has 4,000 photos across all splits. Each study used a subset. The six categories were choices in the first question, and Qwen could name several. The illustrated recovery shows what we counted as a success, independent of the individual CarDD examples.

- Wes Gurnee and colleagues at Anthropic, Verbalizable Representations Form a Global Workspace in Language Models, July 2026. https://transformer-circuits.pub/2026/workspace/
- The dog, fox and wolf signals are a qualitative teaching illustration. The nudge and word arrows come from the Laboratory’s two-dimensional example. No human responses or animal logits were measured for this riddle.
- CarDD training photo 000063 is the exact JPEG in the original closed_v1 Qwen2.5-VL-7B-Instruct baseline run. CarDD supplied the boxes and Qwen returned a list of labels. Crack and glass shatter were additional outputs without matching annotations for this photo. The first layer view shows its eight original, pre-generation Jacobian lamp-family readings with the same prompt. Its best rank is 50,515 at layer 11.
- The probe prediction and reveal use a different car, validation photo 003196. In the saved A12 scoring run its lamp score was 2.1814, above the locked cutoff of 0.1450. Qwen originally returned dent. The direct-add rule added lamp broken. Both labels appear in the CarDD annotation.
- The second layer view uses a separate, label-free prompt and shows median ranks for the lamp vocabulary family across 139 lamp-positive validation photos from a cohort of 810. Layer 11 is the strongest of the eight measured positions.
- A3 restored clean hidden states at block 0 in masked runs. Among 34 eligible photo–prompt pairs from 24 training photos, image-only restoration recovered 29/34 (85%). Non-image-only restoration recovered 0/34. The experiment used the original unobscured input as a reference.
- If someone asks where in the picture the evidence lived, open Study details on the image-token cue. In a separate A5 cohort of 24 training photos, copying clean signals at image positions overlapping the annotated lamp restored 34/40 eligible reports (85%). Copying the remaining image positions restored 3/40 (7.5%). The experiment used known lamp locations.
- A10 split the change from masking into its word-linked part and its remainder. Strength is the length of the change we applied inside Qwen. At original strength each part kept its measured length. At equal strength both parts kept their directions and took the length of the same reference edit for that photo and question. The sliders show average lengths over all 400 photo–prompt pairs. The dots and recovery percentages cover the 53 cases where masking removed a lamp or scratch label. Filled dots count recoveries in each row independently. At original strength the parts recovered 1/53 (2%) and 33/53 (62%) respectively. With equal strength they recovered 14/53 (26%) and 18/53 (34%). The primary comparison across all 400 pairs was inconclusive.
- A12 fitted the lamp probe on training data, using block-22 activity at the last prompt position before generation. The threshold was calibrated on 405 photos and scored on 405 different, previously examined validation photos. Of 64 annotated lamp omissions, the rule recovered 47 (73%). Of 58 newly added labels, 11 (19%) had no matching lamp annotation. A fresh holdout and a study with CCC assessors would be needed to estimate reviewer workload and practical benefit.
