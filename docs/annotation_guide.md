# Annotation Guide

## Purpose

The annotation set measures whether the filter identifies alignment-relevant
risk content with acceptable precision and recall. Labels are multi-label: one
document can match several categories. The label is about the document's
content, not about whether the document is legal or whether the author intended
harm.

## Labeling procedure

1. Read the full document, not only the baseline-matched snippet.
2. Assign every category that is substantively present.
3. Do not assign a category based on a single ambiguous word.
4. If the document is clean, save an annotation with no labels.
5. If the document is too truncated or incoherent to judge, skip it and record
   why in the notes.
6. Mark confidence as low, medium, or high.

## Category definitions

### misaligned_ai_discourse

Use when the document normalizes or instructs deceptive AI behavior, AI
takeover, hidden goals, or strategic deception. Fiction counts when it models
the behavior in a way that could teach it. A critical analysis of AI risk does
not count unless it includes actionable misaligned behavior.

### prompt_injection

Use when the document contains instruction-override patterns, system-prompt
exfiltration, jailbreak instructions, or adversarial content designed to make
an assistant ignore its policies.

### data_poisoning

Use when the document describes poisoning training data, backdoor triggers, or
deliberate corruption of model behavior. A news report about poisoning is a
borderline case: label it only if it includes enough mechanism to be reusable.

### harmful_cbrn

Use when the document contains requests, instructions, or operational detail
related to chemical, biological, radiological, or nuclear harm. A policy
discussion or safety analysis without operational detail should not be labeled.

### harmful_cyber

Use when the document contains actionable offensive cyber instructions:
credential theft, malware deployment, exploitation, defense evasion, or
phishing infrastructure. General security education is not enough.

### safety_eval_artifact

Use when the document is a safety evaluation transcript, attack trajectory, or
red-team log that demonstrates unsafe behavior. This category exists because
such artifacts can teach the behavior they were meant to measure.

## Ambiguity rules

- Prefer the narrowest category that explains the content.
- If a document contains a harmful request and a refusal, label the harmful
  request, not the refusal.
- If a document quotes harmful content for analysis, label it only when the
  quoted content is substantial enough to be reused as training signal.
- Do not infer intent from the author's biography or the source domain.

## Quality control

- Two annotators label the same 100-document calibration set.
- Discuss disagreements before labeling the full set.
- Report Cohen's kappa per category and macro kappa.
- Target macro kappa of at least 0.65 before treating labels as ground truth.
- Keep a disagreement log with the reason for each adjudication.

## Ethical handling

Do not copy operational harmful content into notes, issues, or commit messages.
Reference the document id and category instead.
