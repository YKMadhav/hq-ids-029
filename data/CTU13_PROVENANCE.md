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
- The official Stratosphere datasets overview lists
  `https://mega.nz/#F!vdRmBA6D!yMZXx74nnu8GjhdwSF54Sw` as a CTU-13 backup.
  The archive was staged locally by the user; its download transaction was not
  observed by this run and no publisher-provided archive checksum was found.
- Extraction: detailed bidirectional `.binetflow` files only; PCAP and
  Biargus files were not extracted.
- Extracted `.binetflow` bytes: 2,728,325,603 bytes across 13 captures.
- Scenario 42's archive member is
  `CTU-13-Dataset/1/capture20110810.binetflow`. Its extracted size is
  386,629,271 bytes and SHA-256 is
  `d5fafadc606100b3dc4080dbf851a40d78c522c222576a0bcc375cbf13e0c106`.
  The separately retained direct-download copy has the same byte size and
  SHA-256
  `be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430`.
  Both have 2,824,637 newline-terminated lines (including the header).
- An external bytewise sort of each complete file produced the identical
  SHA-256 `eeba5664ddebfb8243f9d507018d981f902bf04d40293be777428297e6715d12`.
  This verifies that the two copies have exactly the same rows and duplicate
  multiplicities, with only row ordering different. The direct-download copy
  remains untouched, and the archive copy is used for the new family- and
  scenario-held-out analyses so all 13 captures come from one archive
  extraction. The already-generated future-time results are preserved and
  were not regenerated or replaced.
- The archive is not claimed to have an independently verified download
  transaction or publisher checksum. The Scenario 42 row-multiset match
  corroborates its content for that capture only; it does not independently
  authenticate the other archive members.
