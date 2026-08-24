# The CAP Theorem

The CAP theorem, formalized by Eric Brewer in 2000 and later proven by Seth Gilbert
and Nancy Lynch, states that a distributed data store can only provide two of the
following three guarantees at the same time:

- **Consistency (C)**: every read receives the most recent write or an error. All
  nodes see the same data at the same time.
- **Availability (A)**: every request receives a (non-error) response, without the
  guarantee that it contains the most recent write.
- **Partition tolerance (P)**: the system continues to operate despite an arbitrary
  number of messages being dropped or delayed by the network between nodes.

In practice, network partitions are a fact of life in any system that spans more
than one machine, so partition tolerance is not really optional -- real systems must
choose how to trade off consistency against availability *when a partition occurs*.
This is why the theorem is often restated as "CP vs. AP": during a partition, a
system must choose to either reject/queue writes to preserve consistency (CP), or
keep serving requests with potentially stale data to preserve availability (AP).

Examples:
- **CP systems**: ZooKeeper, etcd, HBase. These refuse to serve reads/writes on the
  minority side of a partition to avoid returning stale or conflicting data.
- **AP systems**: Cassandra, DynamoDB (in its default configuration), Riak. These
  keep serving requests on both sides of a partition and reconcile divergent writes
  later, often using techniques like vector clocks or last-write-wins.

A common misconception is that CAP forces a binary, permanent choice. In reality,
most production systems are *tunable*: Cassandra, for instance, lets you choose
per-query consistency levels (ONE, QUORUM, ALL) that shift the system along the
consistency/availability spectrum on a request-by-request basis. CAP is best
understood as a lens for reasoning about failure modes, not a rigid classification
of databases.
