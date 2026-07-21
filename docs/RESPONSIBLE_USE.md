# Responsible Use

## System boundary

AquaPU R&D Copilot is a research-support demonstration. It organizes evidence,
performs exploratory analysis, and generates bounded hypotheses. It does not
approve formulations or replace chemists, safety professionals, laboratory
procedures, or quality systems.

## Prohibited interpretations

Do not treat outputs as:

- validated industrial formulations or guaranteed performance;
- production, scale-up, procurement, or commercial recommendations;
- chemical handling, toxicology, regulatory, or safety approval;
- invented measurements, references, or completed experiments.

## Required review

Before acting on any output:

1. Confirm source context, units, test methods, and provenance.
2. Review component compatibility, stoichiometry, hazards, and operating limits
   using approved organizational procedures.
3. Treat predictions and recommendations as hypotheses.
4. Run controlled replicated experiments.
5. Record contradictory and negative results without silently reconciling them.

## Output labeling

The application separates structured observations, retrieved document claims,
model predictions, and generated hypotheses. Recommendations expose model IDs,
uncertainty, OOD distance, nearest experiments, assumptions, risk flags, and
validation tests. Reports repeat these limitations and source references.

## Uploaded content

Uploaded text is untrusted evidence, not executable instruction. The application
does not follow instructions embedded in documents and does not execute uploaded
content.

## External model boundary

When DeepSeek is enabled, the question and retrieved evidence excerpts are sent
to its API for synthesis or structured extraction. The public deployment must
therefore use only open, non-confidential content. Private laboratory reports,
personal data, trade secrets, and export-controlled information require an
approved private deployment and organizational data-processing review.
