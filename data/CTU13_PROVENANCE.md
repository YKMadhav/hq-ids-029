# CTU-13 Scenario 1 (Botnet-42) provenance and licence

- Dataset: CTU-13, Malware Capture Botnet-42 (Scenario 1, Neris)
- Publisher: Stratosphere IPS / Malware Capture Facility Project
- Authoritative source: <https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-42/detailed-bidirectional-flow-labels/capture20110810.binetflow>
- Dataset overview and licence: <https://www.stratosphereips.org/datasets-overview>
- License: Creative Commons Attribution 2.0 (`CC-BY 2.0`), <https://creativecommons.org/licenses/by/2.0/>
- Citation: Stratosphere (2015), *Stratosphere Laboratory Datasets*; CTU-13 also cites Sebastian Garcia, Martin Grill, Jan Stiborek and Alejandro Zunino, "An empirical comparison of botnet detection methods", Computers & Security 45 (2014), 100-123.
- Download date: 2026-12-27
- Downloaded file: `datasets/raw/ctu13/scenario42/capture20110810.binetflow`
- Downloaded size: 386,629,271 bytes
- SHA-256: `be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430`

The raw file is kept outside git under `datasets/raw/`, which is ignored by the
existing repository data policy. Only aggregate benchmark outputs and provenance
documentation are committed. Attribution and the dataset license apply to the
data and derived data artifacts; they do not change the MIT license of this
repository's source code or text.

## 13-capture archive staged by the user

- Archive: `datasets/raw/ctu13/CTU-13-Dataset.tar.bz2`
- Archive size: 1,997,547,391 bytes
- Archive SHA-256: `1f8daeca146131a368b432b2d8625de5e4429bce833f3e4cf4bea8312344ab7f`
- Extraction: detailed bidirectional `.binetflow` files only; PCAP and
  Biargus files were not extracted.
- Extracted `.binetflow` bytes: 2,728,325,603 bytes across 13 captures.
- The archive copy of Scenario 42 differs byte-for-byte from the previously
  staged Scenario 42 file; the benchmark uses the previously staged file
  with verified SHA-256 `be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430`.
  The archive copy is retained outside Git for provenance comparison.
