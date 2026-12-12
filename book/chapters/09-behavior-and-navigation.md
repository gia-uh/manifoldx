# Autonomous behavior and navigation

A courier keeps walking toward a blocked corridor. Perhaps it has not seen the obstruction, perhaps its goal is stale, or perhaps its animation is still playing after its route changed. You will learn to inspect a character at each of these levels, select a decision model for competing intentions, and connect an abstract plan to motion a player can read.

- Distinguish observations, memory, goals and actions. Compare a state machine, a behavior tree and utility-based choice for the same conflict.
- Represent walkable space as a graph, use A* to find a route, and distinguish path following from local avoidance.
- Close a corridor during a run. Trace the first new observation through replanning and animation.
