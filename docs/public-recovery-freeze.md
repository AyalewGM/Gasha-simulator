# Public recovery observation freeze

This additive offline reference consumes the pinned fictional mixed 2.3.0 source
only. The runner derives an independently digest-bound journey projection
from the same full manifest as the existing payment projection. Feature
construction receives only projected payment/group and journey bytes. No truth,
profile, seed, stratum or scenario input is needed. Account/customer/group and
session/device links are validated but are not predictors.

Each payment has four optional observation features: age of latest observed
credential/profile change, age of its matching observed session, elapsed time
from the change to the session, and whether those two observed devices differ.
The last two require strict occurrence and receipt ordering between the
observations. Both clocks must strictly precede the payment, within the prior
one-hour occurrence window. Missing observations and ambiguous latest ties
remain null, not a negative risk assertion or evidence of no recovery.
The window is a public diagnostic convention, not a Bank threshold.

The artifact binds the original payment freeze and separate journey projection;
the original four-feature and directional definitions are unchanged. All
partition event-keyed outputs stay inside the protected evaluator. The public
fixture's structural and observed journey patterns may be generator shortcuts;
this does not establish suitability to fit, authentic telemetry coverage, or
independent holdout isolation. No fitting, replay adapter or backend change.

The existing #145 strict receipt policy differs from the backend sealed-cutoff
inclusive policy on equal receipt timestamps. Do not treat these as equivalent
or silently reinterpret either version. The shared decision snapshot and
receipt-order contract still needs Backend/Fraud/Security coordination before
installed parity tests. Journey source availability must also be mapped to
authorized installed observations. This PR does not resolve either parity gate.

Run: python -m unittest discover -s tests -p 'test_offline_eval*.py' -v
Pinned generator checks use the existing workflow and source SHAs. No raw
artifact publication or bank-data use.
