# Consensus Algorithms: Paxos and Raft

Consensus is the problem of getting a set of distributed nodes to agree on a single
value, even when some nodes may crash or messages may be delayed. Consensus
protocols underpin distributed databases, leader election, and replicated logs.

## Paxos

Paxos, introduced by Leslie Lamport, was the first widely analyzed consensus
protocol proven to be safe (never agrees on two different values) under
asynchronous network conditions with node failures. Paxos works in two phases:

1. **Prepare/Promise**: a proposer picks a proposal number and asks a majority of
   acceptors to promise not to accept any proposal with a lower number.
2. **Accept/Accepted**: if a majority promises, the proposer sends an "accept"
   request with a value; if a majority accepts, the value is chosen.

Paxos guarantees safety but is notoriously difficult to implement correctly and to
extend into a practical, replicated log (this is usually called Multi-Paxos, and the
details are famously underspecified in the original papers).

## Raft

Raft was designed explicitly for understandability, and it has since become the
default consensus algorithm for new systems (etcd, Consul, CockroachDB, TiKV). Raft
decomposes consensus into three sub-problems:

- **Leader election**: nodes use randomized election timeouts to reduce the chance
  of split votes; a candidate that gets votes from a majority becomes leader for a
  numbered "term."
- **Log replication**: the leader appends client commands to its own log and
  replicates them to followers; an entry is committed once a majority of nodes have
  it in their log.
- **Safety**: an election restriction ensures a candidate cannot become leader
  unless its log is at least as up to date as a majority of the cluster, which
  guarantees committed entries survive leader changes.

Both Paxos and Raft require a majority (quorum) of nodes to make progress, which is
why clusters are typically sized with an odd number of nodes (3, 5, 7) -- it
maximizes fault tolerance per node added. A 5-node cluster tolerates 2 failures
while still reaching quorum (3 of 5).
