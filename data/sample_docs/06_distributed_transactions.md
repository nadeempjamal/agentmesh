# Distributed Transactions

A distributed transaction spans multiple nodes (or services) and must satisfy
atomicity -- either every participant's change commits, or none do -- even though
no single node has full visibility into the others' state.

## Two-Phase Commit (2PC)

2PC is the classic protocol: a coordinator asks every participant to "prepare"
(lock resources and confirm they *can* commit); if all participants vote yes, the
coordinator sends "commit"; if any votes no (or times out), the coordinator sends
"abort." 2PC guarantees atomicity but has a serious weakness: if the coordinator
crashes after participants have voted "yes" but before sending the final
commit/abort decision, participants are stuck holding locks indefinitely, unable to
proceed independently ("in doubt" state). This makes 2PC blocking, which is a poor
fit for highly available systems -- a single coordinator failure can stall the whole
transaction.

## Three-Phase Commit (3PC) and its limits

3PC adds an extra phase and timeouts to make the protocol non-blocking under
certain failure assumptions, but it still cannot tolerate network partitions
correctly (a partitioned participant may independently decide to commit while
another aborts), so it never saw wide production adoption.

## Sagas

For long-running business transactions across microservices (e.g., an order that
touches inventory, payment, and shipping services), the Saga pattern is now the
dominant approach instead of distributed locking protocols. A saga breaks the
transaction into a sequence of local transactions, each with a corresponding
compensating action that undoes it. If step 3 fails, the saga runs the
compensating actions for steps 2 and 1 in reverse order (e.g., refund the payment,
release the reserved inventory). Sagas can be coordinated in two styles:

- **Choreography**: each service publishes events and reacts to others' events
  with no central coordinator; simple for a few steps but hard to reason about as
  complexity grows.
- **Orchestration**: a central saga orchestrator explicitly calls each step and
  invokes compensations on failure, trading a single point of coordination for much
  clearer observability and control flow.

The key tradeoff versus 2PC: sagas give up strict atomicity and isolation (other
transactions may observe intermediate states) in exchange for availability and no
long-held cross-service locks -- generally the right tradeoff for microservice
architectures where services are independently deployed and owned.
