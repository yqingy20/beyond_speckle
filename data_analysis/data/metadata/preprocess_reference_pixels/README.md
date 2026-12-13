# CLAHE reference pixels v2

20 lossless uint8 grayscale PNGs: the E2 and E3 outputs of the 10 original images in the frozen smoke-train list. They were exported on 7 December 2026 on a Mac (ARM64); before export, the pixel SHA-256 of every output was confirmed to be identical to the unmodified `data/metadata/preprocess_reference.json`. The decoded pixel hashes of the PNGs remain bound to the original frozen hashes, so a new baseline must not be created from another platform's output.

`reference_pixels.json` records the checksum of the original reference JSON, the checksum and pixel hash of each PNG, the platform and actual dependency versions, and the old/new exact checksums of `src/data/verify.py`, the only frozen file allowed to change. The two new verification tools also have exact checksums. The other 1,250 frozen files are still checked strictly against the original freeze. This sidecar is a separate version record of the verifier patch, not a rewrite of the frozen data.

Fixed acceptance rule: E0/E1 hashes must match exactly. For E2/E3 the frozen hash is compared first; if it differs, the PNG in this folder is read, and the check passes only if the maximum absolute pixel difference is ≤2 gray levels and the fraction of differing pixels is ≤1%. A missing, corrupted or wrongly sized reference, or exceeding either limit, fails; the output lists the per-image differences. The thresholds do not use test data and are never relaxed automatically.

Generator: `python -m tools.create_reference_pixels_v2` from the project root, allowed only for the initial export; it refuses to overwrite an existing sidecar. Do not run it again — to check an installation, run `python -m src.data.verify`.
