# Data Replication Strategies

Replication means keeping copies of the same data on multiple nodes, primarily to
improve availability (survive node loss) and read throughput (serve reads from
nearby replicas). There are three broad replication strategies.

## Single-leader replication

One node is designated the leader (primary); all writes go to the leader, which
then propagates changes to follower (replica) nodes. Reads can be served by the
leader or, for eventually-consistent reads, by followers. This is the most common
setup (PostgreSQL streaming replication, MySQL replication, MongoDB replica sets).
Its main weakness is the leader is a single point of write failure, and failover
(promoting a follower) is operationally tricky -- if done carelessly it can cause
split-brain, where two nodes both believe they are the leader.

## Multi-leader replication

Multiple nodes can accept writes, often one leader per datacenter, with changes
replicated asynchronously between leaders. This improves write availability and
latency across geographic regions but introduces write conflicts: two leaders may
accept conflicting writes to the same record before either has heard from the
other. Conflict resolution strategies include last-write-wins (simple but can
silently drop data), custom merge logic, or conflict-free replicated data types
(CRDTs), which are data structures mathematically designed so concurrent updates
always converge to the same result regardless of the order they're applied in.

## Leaderless replication

No node is distinguished; clients write to (and read from) multiple replicas
directly, typically using quorum reads/writes (e.g., write to W replicas, read from
R replicas, where W + R > N guarantees overlap). Dynamo, Cassandra, and Riak use
this model. Leaderless systems favor availability -- a client can still write even
if some replicas are down -- at the cost of needing read-repair or anti-entropy
background processes to converge replicas that missed writes.

## Synchronous vs. asynchronous replication

Synchronous replication waits for acknowledgment from replicas before confirming a
write to the client, guaranteeing durability across nodes at the cost of latency
and availability (if a replica is slow or down, writes stall). Asynchronous
replication confirms the write immediately and propagates in the background,
trading durability guarantees (a leader crash can lose recently acknowledged
writes) for lower latency. Most production systems use a hybrid: synchronous
replication to one nearby replica plus asynchronous replication further out.
