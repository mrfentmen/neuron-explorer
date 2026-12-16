neuron-explorer runs archive
source: runs/ (411 MB, 195 files)
archive sha256: 7679dbb25a4a966c2dc7f6e7f2eb8a02381946c4cf89988cc562f3aaefe64672
archive bytes: 58897244
parts: 3 x 20 MB

Reassemble:
  cat runs_archive/neuron-explorer-runs.tar.gz.part-* > /tmp/neuron-explorer-runs.tar.gz
  tar -xzf /tmp/neuron-explorer-runs.tar.gz
