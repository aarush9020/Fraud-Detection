# PS-02 summary

We link loan applications that share a phone, SIM or payout account, or that re-use one identity with small changes, and
flag the groups that behave like rings. The detector is rule-based, explainable
and needs no training.

Our 5,000-application test set hides 13 rings from five attack families among honest look-alikes: family phones, kiosks
and reissued numbers.

| Score out of 100 | Starter baseline | Ours |
| :--- | ---: | ---: |
| Our test set | 44.9 | 93.7 |
| Second generator, 4 new seeds | 55.0 | 97.1 |
| Organiser sample | 100 | 100 |

The second generator informed one rule, so its score is optimistic. Our only blind test gave an earlier version 87.0.

We miss fraud that looks exactly like a web kiosk, and lose accuracy when identifiers are hidden. All data is synthetic.
