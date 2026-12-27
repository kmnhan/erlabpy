# ImageTool provenance measurements

Use the same environment for both revisions. Run the probes from the
repository root with the development and test dependencies installed.
Each process prints one JSON object on the last line. Keep Python
assertions enabled. They check the calculated values and the work performed.

The following commands reproduce the section 36 comparison on macOS.
The archives supply the source and test helpers for each revision.
Copy the same probes into both archives. The `-P` option keeps Python
from searching this checkout before the archive. Use a temporary
directory on a local volume with at least 1 GiB free.

```sh
results=$(mktemp -d)
export PYTHONHASHSEED=0 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export QT_API=pyqt6 PYTEST_QT_API=pyqt6 QT_QPA_PLATFORM=offscreen
export ITOOL_MANAGER_PORT=48971 ITOOL_MANAGER_PORT_WATCH=48972
first=9b62b1e34
second=aa69a2c8f
for rev in "$first" "$second"
do
    mkdir "$results/$rev"
    git archive "$rev" src tests scripts pyproject.toml | tar -x -C "$results/$rev"
    mkdir -p "$results/$rev/scripts/benchmarks/provenance"
    cp scripts/benchmarks/provenance/*.py "$results/$rev/scripts/benchmarks/provenance/"
    # The section 36 comparison used the former Manager index.
    git show 67dec70ff:scripts/benchmarks/provenance/graph.py > "$results/$rev/scripts/benchmarks/provenance/graph.py"
done

compare_provenance() {
    probe=$1
    label=$2
    shift 2
    for run in 1 2 3
    do
        for rev in "$first" "$second"
        do
            root="$results/$rev"
            PYTHONPATH="$root/src:$root" uv run python -P \
                -m "scripts.benchmarks.provenance.$probe" "$@" \
                > "$results/$label.$rev.$run.log" 2>&1 || return 1
        done
    done
}

for probe in graph extensions persistence arrays live
do
    compare_provenance "$probe" "$probe" || break
done
compare_provenance persistence long --cycles 18 --footprint

# Check the live and six-cycle measurements in the reverse order.
first=aa69a2c8f
second=9b62b1e34
compare_provenance live live-reverse
compare_provenance persistence persistence-reverse
```

- Run `uv run python -m scripts.benchmarks.provenance.graph` on the
  current branch for section 75. [Graph](graph.py) times registration and
  lookups for unopened results. It then restores unrelated entries with
  a checkpoint reader that fails if called. A separate update counts
  inputs and completed calculations before the timed updates.
- [Arrays](arrays.py) writes one plane of each chunked HDF5 volume. The
  large volume has a logical size of 32 GiB. The read guard stops a request
  outside the selected plane. The baseline must stop during capture because
  it loads the whole signal. A single Dask thread makes the read count
  deterministic. Rendering measures conversion to a Qt image.
- [Live updates](live.py) opens visible ImageTools on the offscreen Qt
  backend. It measures the interval between cursor moves and verifies each
  displayed result. Neither setting up the windows nor computing the expected
  answers contributes to the reported throughput.
- [Persistence](persistence.py) times the Manager with a new workspace
  file in each cycle. It discards one prepared snapshot, injects one failed
  publication and verifies the retry. Collection and compaction are outside
  the timers. The first cycle warms the process. Use the longer run to check
  memory after close.
- [Extensions](extensions.py) registers a local mean calculation in a
  temporary catalog. It checks each result and identifies the process
  that computed it. It times script validation, the first call and the next
  25 calls separately. The [memory helper](_memory.py) uses macOS `footprint` for the
  selected processes. On other platforms it sums resident sizes, which
  can count shared pages more than once.

Compare the median and range across processes. Keep the maximum
observed cursor gap as well. A single timing on a busy machine cannot
establish a regression. See the [redesign plan](../../../.agents/plans/provenance-redesign.md#performance-and-large-workspaces)
for the workloads and results.
