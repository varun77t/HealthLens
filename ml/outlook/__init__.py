"""Looking ahead: sourced heads-ups and published future-risk equations.

Nothing in this package is trained here. The three HealthLens models describe a person at one
point in time and cannot say what happens later, so the "future" half of the Health Picture is
built from two things that come from outside the project and are cited on screen:

* :mod:`ml.outlook.headsup` — fixed rules that decide when to show a heads-up, and the facts
  each heads-up states, every one with its published source.
* :mod:`ml.outlook.prevent` and :mod:`ml.outlook.ckdpc` — peer-reviewed risk equations from
  long-term cohort studies, implemented exactly as published (coefficients are data files with
  their provenance, never typed from memory).

:mod:`ml.outlook.picture` puts them together from a person's saved results and health profile.
An equation is only run when every input it needs is present and inside the range it was built
for; otherwise the card says what is missing or why it does not apply. Nothing is imputed.
"""
