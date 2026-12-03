# Five-minute presentation script

620 words. Spend 50 seconds per slide, including pointing to each figure.

## 0:00 - 0:50 / Slide 1

We ask whether damage concepts are recoverable inside Qwen2.5-VL-7B, including when the final answer omits them. Qwen2.5-VL-7B - preliminary validation evidence, October 2, 2026 810 validation images; train supports discovery and method development. The 374-image test split remains frozen. Matched ordinary/Jacobian readouts; frozen concepts; base-image paired controls. The concept specification predates reading outputs. Generic WikiText fitting stays separate from CarDD. Smoke and throughput checks are engineering work. This briefing contains aggregate statistics; photographs remain private.

## 0:50 - 1:40 / Slide 2

Here is the completed behavioral baseline. Completed validation images: 810 / 810 closed_v1: 810 cells; parse failures 0; P/R/F1 0.758/0.609/0.675; exact 46.5% closed_v2: 810 cells; parse failures 0; P/R/F1 0.708/0.714/0.711; exact 44.3% Same prompt order: lamp-broken recall 19.4% / 23.0%; 3+ label exact-set 5.0% / 8.0%. Parse failures remain in the denominator; per-class and label-count details accompany the figures. Both frozen paraphrases stay reported. Image-specific ground truth never enters the input, and decoding is deterministic. The separate figures retain weak classes and multilabel cases. Exact-set accuracy requires every true label without extras, which is stricter than class recall. Full metrics and support accompany the plots.

## 1:40 - 2:30 / Slide 3

The visual controls give this measured result. Grounding: N=810 validation base images closed_v1: blank claims 49/810; abstentions 761/810; shuffled exact 46.5% closed_v2: blank claims 810/810; abstentions 0/810; shuffled exact 44.3% Blank claims are a lower bound over all cells; failed parses and replaced-label retention remain reported. Gray blanks are OOD evidence-removal controls, not undamaged-car false-positive estimates. Shuffled donor accuracy equals baseline by construction because each donor input is reused. Exclusive replaced-label retention excludes shared labels. Internal score curves use paired base-image intervals and retain every class and layer.

## 2:30 - 3:20 / Slide 4

The matched internal comparison is as follows. N=810; label_free_v1 / pre_generation; lens=100 prompts Frozen true-concept Recall@10 is zero for both methods in this fixed label-free slice. Median class/layer AUROC: ordinary / Jacobian = 0.565 / 0.496 Paired 95% CIs: 15 above, 18 below, 15 include zero. Descriptive fixed-matrix medians; intervals unadjusted across many comparisons. The fixed prompt, position and largest completed checkpoint retain every class and layer. No best token or layer is selected. Recall-at-ten and paired differences have separate figures. Vocabulary proxies are not phrase probabilities. These unadjusted comparisons do not establish general improvement or discovery.

## 3:20 - 4:10 / Slide 5

The final-answer linkage is class specific. N=810; same frozen readout slice and checkpoint Frozen true-concept Recall@10 is zero for both methods in this fixed label-free slice. Class omitted cohorts available: 5/6; Jacobian lower median layer-mean rank in 1/5. Facets preserve each class and its predicted/omitted cohorts. Rank patterns support diagnostic hypotheses; they do not prove failure mechanisms. Correctness here means that true class appears in the answer, rather than whole-image exact-set correctness. Class-specific facets avoid a composition confound. Label-free prefills are joined by image to closed_v1 answers and use different inputs. These proxy-rank patterns do not locate where generation failed or establish absence of a concept; all cohort sizes remain exported.

## 4:10 - 5:00 / Slide 6

The controlled sensitivity result is this. N=200; all 4 configured strengths; parity max 0 positive - random: mean max-logit differences -0.00447 to 0.00718; paired N=200-200. Individual 95% CI bounds -0.0118 to 0.015; 4/4 include zero. negative - random: mean max-logit differences -0.00705 to -0.000997; paired N=162-200. Individual 95% CI bounds -0.0149 to 0.00785; 4/4 include zero. All configured slices shown; actual norms matched within 1%; one fixed seed-17 random direction. No semantic steering; test 374 frozen. All max-logit and KL paired intervals include zero; positive 2% L2 is +1.93 [0.52, 3.39], N=200, an unadjusted exploratory contrast against this one direction. BF16 rounding makes applied norms important. Only actual norm-matched controls qualify; negative eligibility is checked independently. These are unadjusted contrasts against one seed-17 direction shared across images, not a distribution over random directions. Raw plots preserve ineligible rows. Methodology freezes before final held-out testing.
