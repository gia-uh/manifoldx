# Real-time architecture and the entity-component system

Two fish reach the last piece of food in the same frame. Which one eats? To answer, you need to know who owns the food, when positions change and when the feeding system reads them. You will learn to follow an action through a ManifoldX world, describe its entities, components and systems, and use a state trace to distinguish a scheduling error from a drawing error.

- Give objects identities, express state in components and operate on matching data through system queries. Compare composition with parent-child transforms.
- Follow input, events, simulation updates and presentation through a frame. Inspect array layout and the dependencies between systems.
- Exchange movement and feeding in the aquarium. Replay the same input at two display rates and locate the first divergent state.

Further reading: [Appendix E. Inside the runtime and its extension points](#appendix-e).
