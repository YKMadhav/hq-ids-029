# Dataset selection

No dataset was downloaded. "?" means not checked.

| Dataset | Track | Labels | Licence | Size | Fits pipeline | Decision |
|---|---|---|---|---|---|---|
| UNSW-NB15 (official) | flow | testbed ground truth; TTL artefact | publisher terms | ~48 MB | yes | keep, report TTL-removed |
| NetFlow v3, four sets | flow, timestamps | testbed; NF-UNSW TTL artefact | UQ terms, redistribution unclear | full files GBs | yes (samples) | keep; needed for time splits. Exclude BoT-IoT from false-alarm claims |
| CTU-13 | flow, real botnet | manual; Background is unlabelled, not benign | ? (cite Garcia et al. 2014) | 1.9 GB | needs a loader | **add first** |
| CIC-IDS2017 | flow | known label errors (?) | publisher terms | sample present | yes | use only a corrected version |
| MAWI / MAWILab | backbone | detector-generated | ? | large | needs a loader | later, for alarm volume only |
| BETH | host events | ? | ? | ? | no | separate track, not now |
| IoT-PRISM | IoT flow | rule-derived | ? | tens of millions of records | needs a loader | later |
| UGRansome, Edge-IIoTset, raw CICIoT2023, raw CSE-CIC-IDS2018, ADFA-LD, LANL, DARPA OpTC | mixed | - | ? | OpTC about 1 TB (?) | no | skip |

Before downloading CTU-13: confirm the licence on the official page or by mail; fix which scenarios are for training and testing; decide that Background flows are excluded from false-positive counts.
