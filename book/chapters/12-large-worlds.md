# Driving through a world that will not fit in memory

Follow a car from a dense stretch of road to an open coast, turn around and drive back. The ground beneath the wheels must stay available while distant terrain can lose detail. A stand of trees may arrive later than its hillside. You will build a repeatable route through a world larger than the resident scene, choose separate budgets for terrain and vegetation, and tell whether a visible hole comes from the source mesh, the selected level of detail or a late upload.

- Tile the source data in world coordinates and build meshes in local coordinates. Distinguish the world position used to address a tile from its current render position. Start with fixed-size cells and a moving focus. Revisit a cell and check alignment, content identity and ground height.
- Replace a uniform neighborhood with a quadtree. Compare a distant coastal tile with the finer tiles that replace it. Vary screen-space error and inspect silhouettes, boundaries and overlapping surfaces. Keep usable coverage while finer geometry is being built.
- Replay the drive, a sharp turn and a jump to a new location. Track resident cells, outstanding builds, upload volume and frame-time spikes. Delay vegetation and terrain jobs independently. Check the image at each handover and the ground sampled by the vehicle.

Related reading: [Terrain residency and quadtree refinement](#terrain-streaming).
