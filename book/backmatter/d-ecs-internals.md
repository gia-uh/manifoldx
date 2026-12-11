# Appendix D. How the ManifoldX ECS works {#appendix-d .unnumbered}

Watch one entity outlive a system call and then be destroyed. Its identity, its physical slot, the data occupying that slot and the set of queries that match it have distinct lifetimes. Those distinctions explain both the convenience of component queries and the rules for structural changes.

**Storage and membership.** The Python reference store allocates a NumPy array for each registered component and a Boolean array recording which slots have it. Liveness belongs to the entity store. A zero velocity can belong to a live entity with a velocity component; the numeric value alone tells us nothing about membership. In the native core, the world owns typed columns and component membership. Its entity allocator tracks a slot and generation so an old native identity can be rejected after the slot is reused.

**A query by hand.** Suppose a fish and a stone both have a transform, and only the fish has velocity. A movement query requires a live slot with both components. It matches one row. Give the stone velocity and the next eligible query can match two. Update the velocity of the fish and the membership set stays the same. This is the distinction between writing component data and changing the structure of the world.

**From request to visible change.** In the reference store, allocation can reserve a slot before writing components and making the entity live. A deferred spawn therefore needs an identity before it is eligible for queries. Follow a spawn through reservation, command application and a subsequent query. Then destroy the entity and inspect the same query again. Which system observes each state depends on the application point and the system schedule.

**Reading the implementation.** Compare `src/manifoldx/ecs.py` (arrays and membership), `systems.py` (queries) and `commands.py` (queued changes) with `crates/manifoldx-core/src/ecs/entity_slots.rs` and `world.rs`. The native contract tests in `tests/core/test_store_contract.py` and `test_command_contract.py` document the observable behavior at the language boundary.
