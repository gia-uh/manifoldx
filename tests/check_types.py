"""Static checks against the installed package."""

from typing import assert_type

import manifoldx as mx


class Counter(mx.Component):
    count: int = 0


class Unit(mx.Entity):
    counter: Counter = Counter()
    speed: mx.Velocity = mx.Velocity()


class Update(mx.Event):
    count: int


scene = mx.Engine("Types").scene("demo")
unit = assert_type(scene.spawn(Unit(counter=Counter(3))), Unit)
assert_type(unit.counter.count, int)
assert_type(unit.speed * 0.1, mx.Vector3)
assert_type(scene.spawn(mx.Transform()), mx.Entity)
assert_type(Update(count=2).count, int)


@scene.system(frequency=30)
def measure(ctx: mx.Context) -> None:
    assert_type(ctx.dt, float)
    assert_type(ctx.input, mx.Input)
    assert_type(ctx.input.axis("Left", "Right"), float)
    assert_type(ctx.input.just_pressed("Enter"), bool)
    assert_type(mx.clamp(ctx.dt, 0, 1), float)
