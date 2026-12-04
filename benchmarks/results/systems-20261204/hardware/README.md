# Hardware measurements

Each JSON file records one invocation of the hardware probe. The CSV reports the median, mean, sample standard deviation, range, and trial count. A blank standard deviation means only one trial contributed. Each CSV row names its source files. [Summary CSV](../analysis/hardware-summary.csv) · [Hardware chart](../analysis/hardware-overview.png)

The sequential test reads 4 MiB per call, with a one-second burst followed by a 16-second window. The reader loops over a fresh 2 GiB file. Random tests issue aligned reads at depths one and eight. Each worker has one outstanding call. The 2,764,800-byte read matches one packed expert from the tested Qwen checkpoint. Each random size and depth runs for one second. Trinity used separate trials to time calls. The cloud VMs timed calls during their throughput trials. Timestamp and histogram overhead can affect small reads.

The p50, p95, and p99 values time individual calls until the calling thread resumes. Where multiple trials include latency, the CSV summarizes their percentiles. It also gives the total number of calls. The operating system reports storage bytes for the process. Device and cloud caches can still serve reads. Each raw file records background load before the test.

CPU and GPU copy tests use 512 MiB per buffer. Payload GB/s counts each copied byte once. Logical read-plus-write GB/s counts the source read and destination write. CUDA host transfers use pinned buffers. Metal copies use shared buffers on the M4 Max. The rates describe the copies. A direct measurement of traffic at the memory controller requires hardware counters.

Each temporary VM uses a 100 GiB network-backed Balanced Persistent Disk (pd-balanced) for the operating system and test file. Storage results depend on disk class, provisioned size, VM, queue depth, and read size. The GPU copy test measures transfers between buffers.

The public cloud snapshots label the endpoint security process as `background security agent`. Each snapshot retains its measured CPU use.
