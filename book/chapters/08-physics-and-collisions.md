# Simulation, physics and collisions

Two simulated pendulums start together and slowly drift apart. The divergence could come from their physical parameters, from the integrator or from the clock. You will learn to state a model in units, check it against a known case and separate numerical error from behavior that the model actually predicts. The same discipline applies when contact must both look credible and feel responsive under player control.

- Specify state, units, forces and a reference trajectory. Compare two integrators at two time steps and track energy as well as position.
- Separate the simulation clock from presentation. Examine particles, rigid bodies, constraints and the limits of a fixed step.
- Trace a contact through broad-phase detection, narrow-phase geometry and response. State what a user may infer from the simulation.

Further reading: [Appendix A. Making a simulation measurable](#appendix-a).

Further reading: [Appendix C. Vehicles as coupled simulations](#appendix-c).
