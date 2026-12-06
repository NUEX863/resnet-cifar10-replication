# WRN implementation references

The release includes the original model (`wide-residual-networks/models/wide-resnet.lua`),
initialization helper (`wide-residual-networks/models/utils.lua`) and BSD license
(`wide-residual-networks/LICENSE`) from the author repository.

`manifest.json` retains the pinned URLs and SHA-256 hashes of all upstream files
consulted during preparation. Additional entries are provenance metadata and
can be accessed using their source URLs; they are not runtime dependencies or
necessarily files distributed in this release.

The maintained implementation is in `src/wide_resnet.py`, `src/wrn_data.py` and
the WRN training/reporting scripts. No Torch7 or Theano installation is required.
