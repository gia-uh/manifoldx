"""Compile scene collection systems into typed native instructions."""

import ast
import inspect
import math
import operator
import textwrap
from dataclasses import dataclass, replace

from manifoldx.compute.kernel import _COMPARISONS, _Compiler
from manifoldx.world import _Field

_BINARY = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow",
}


@dataclass(frozen=True, eq=False)
class _SceneSelection:
    scene: object
    component: type
    predicates: tuple = ()

    @property
    def column(self):
        engine = self.scene._engine
        return engine._world._column(engine._column_key(self.component))

    def where(self, predicate):
        """Compile a comparison of a component scalar with a numeric constant."""
        compiler = _SelectionCompiler(predicate, {})
        try:
            compiler.lines, compiler.start = inspect.getsourcelines(predicate)
            compiler.source = textwrap.dedent("".join(compiler.lines)).splitlines()
            (fn,) = [node for node in ast.walk(ast.parse("\n".join(compiler.source)))
                     if isinstance(node, ast.Lambda)]
        except (OSError, TypeError, ValueError, SyntaxError) as error:
            compiler.fail(None, f"expected one file-backed predicate lambda: {error}")
        (argument,) = compiler.arguments(fn, 1)
        expr = fn.body
        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
            compiler.fail(expr, "expected a comparison of a scalar field with a constant")
        field, value = expr.left, expr.comparators[0]
        if not isinstance(field, ast.Attribute) or compiler.name(field.value) != argument:
            compiler.fail(field, "expected a scalar field on the selected component")
        op = _COMPARISONS.get(type(expr.ops[0]))
        if op is None:
            compiler.fail(expr, "unsupported selection comparison")
        scalar = compiler.number(value)
        offset, width = compiler.layout(self.component, field.attr, field)
        if width != 1:
            compiler.fail(field, "where requires a scalar field")
        world = self.scene._engine._world
        _, kind, _, _ = world._metadata[self.column]
        if kind == "u32":
            try:
                scalar = operator.index(scalar)
            except TypeError:
                compiler.fail(value, "expected an unsigned integer constant")
            if not 0 <= scalar < 2**32:
                compiler.fail(value, "unsigned integer constant out of range")
        result = _Field(world, self.column, offset, width, kind)._compare(op, scalar)
        return replace(self, predicates=(*self.predicates, result.ir))

    def system(self, function):
        """Register a native system over this live collection."""
        if self.scene._engine._desktop_ran and not self.scene._setting_up:
            raise RuntimeError("scene system registration has closed")
        self.scene._selections.append((self, function))
        return function

    def _register(self, function):
        from manifoldx._core_native import _SelectionProgram

        namespace = inspect.getclosurevars(function).nonlocals
        compiler = _SelectionCompiler(function, namespace)
        queries, code, requirements = compiler.compile(self)
        program = _SelectionProgram(queries, code, requirements)
        self.scene._engine._world._systems.append(
            (function.__qualname__, None, sorted(compiler.reads), sorted(compiler.writes), program)
        )


class _SelectionCompiler(_Compiler):
    @staticmethod
    def name(node):
        return node.id if isinstance(node, ast.Name) else None

    def arguments(self, fn, count):
        args = fn.args
        if (len(args.args) != count or args.posonlyargs or args.kwonlyargs
                or args.vararg or args.kwarg or args.defaults):
            self.fail(fn, f"expected {count} positional arguments")
        return tuple(arg.arg for arg in args.args)

    def number(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if -3.4e38 <= node.value <= 3.4e38:
                return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return sign * self.number(node.operand)
        self.fail(node, "expected a finite numeric constant")

    def layout(self, component, name, node):
        from manifoldx.components import Transform

        if component is Transform:
            name = {"position": "pos", "rotation": "rot"}.get(name, name)
        field = component._layout.get(name)
        if field is None:
            self.fail(node, f"{component.__name__} has no field {name!r}", "type-error")
        return field

    def compile(self, selection):
        fn = self.parse()
        if not isinstance(fn, ast.FunctionDef):
            self.fail(fn, "expected a plain collection system function")
        self.collection, self.clock = self.arguments(fn, 2)
        self.selection = selection
        self.scene = selection.scene
        self.queries = []
        self.requirements = {}
        self.code = []
        self.rows = {}
        self.values = {}
        self.block(fn.body)
        return (
            [(query.column, query.predicates) for query in self.queries],
            self.code,
            [(*key, message) for key, message in self.requirements.items()],
        )

    def emit(self, op, a=0, b=0, c=0, d=0, value=0):
        self.code.append((op, a, b, c, d, value))

    def block(self, statements):
        for node in statements:
            if isinstance(node, ast.For) and not node.orelse and isinstance(node.target, ast.Name):
                name = self.name(node.iter)
                query = self.selection if name == self.collection else self.resolve(name)
                if (name is None or name in self.values or name in self.rows
                        or not isinstance(query, _SceneSelection) or query.scene is not self.scene):
                    self.fail(node.iter, "expected a selection from this scene")
                if query not in self.queries:
                    self.queries.append(query)
                index = self.queries.index(query)
                self.reads.add(query.column)
                self.reads.update(p[0] for p in query.predicates)
                row = len(self.rows)
                self.rows[node.target.id] = (row, index, query)
                start = len(self.code)
                self.emit("for")
                saved = self.values.copy()
                self.block(node.body)
                self.values = saved
                del self.rows[node.target.id]
                self.code[start] = ("for", index, row, len(self.code), 0, 0)
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                width = self.expr(node.value)
                if isinstance(target, ast.Name) and target.id not in self.rows:
                    slot = self.locals
                    self.locals += 1
                    self.values[target.id] = (slot, width)
                    self.emit("save", slot)
                    continue
                self.store(target, width)
                continue
            if isinstance(node, ast.AugAssign) and type(node.op) in _BINARY:
                left = self.expr(node.target)
                right = self.expr(node.value)
                width = self.binary(node, left, right)
                if isinstance(node.target, ast.Name):
                    slot, expected = self.values[node.target.id]
                    if width != expected:
                        self.fail(node, "augmented assignment changes local type")
                    self.emit("save", slot)
                else:
                    self.store(node.target, width)
                continue
            if not isinstance(node, ast.Pass):
                self.fail(node, "expected a loop or assignment")

    def field(self, node):
        parts = []
        base = node
        while isinstance(base, ast.Attribute):
            parts.append(base.attr)
            base = base.value
        parts.reverse()
        if not parts or self.name(base) not in self.rows:
            return None
        row, query_index, query = self.rows[base.id]
        component = query.component
        if parts[0] == "entity":
            if len(parts) < 3:
                self.fail(node, "expected entity.component.field")
            alias = parts[1]
            owners = [fields for fields in self.scene._owners.values() if component in fields.values()]
            candidates = {fields.get(alias) for fields in owners}
            if len(candidates) != 1 or None in candidates:
                self.fail(node, f"incompatible owner component {alias!r} for {component.__name__}",
                          "type-error")
            (component,) = candidates
            parts = parts[2:]
        offset, width = self.layout(component, parts[0], node)
        if len(parts) == 2 and parts[1] in ("x", "y", "z", "w"):
            lane = "xyzw".index(parts[1])
            if width == 1 or lane >= width:
                self.fail(node, "coordinate outside field")
            offset, width = offset + lane, 1
        elif len(parts) != 1:
            self.fail(node, "invalid field access")
        engine = self.scene._engine
        column = engine._world._column(engine._column_key(component))
        if engine._world._metadata[column][1] != "f32" or not 1 <= width <= 4:
            self.fail(node, "expected a float scalar or vector field", "type-error")
        line, col = self.span(node)[:2]
        self.requirements.setdefault(
            (query_index, column), f"{self.filename}:{line}:{col}: owner lacks {component.__name__}"
        )
        return row, column, offset, width

    def store(self, node, width):
        field = self.field(node)
        if field is None or field[-1] != width:
            self.fail(node, "assignment requires a component field of matching width", "type-error")
        self.writes.add(field[1])
        self.emit("store", *field)

    def binary(self, node, left, right):
        opcode = _BINARY.get(type(node.op))
        if opcode is None or (left != right and min(left, right) != 1):
            self.fail(node, "unsupported operand types", "type-error")
        self.emit(opcode)
        return max(left, right)

    def expr(self, node):
        if isinstance(node, ast.Constant):
            self.emit("constant", value=self.number(node))
            return 1
        if isinstance(node, ast.BinOp):
            return self.binary(node, self.expr(node.left), self.expr(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            width = self.expr(node.operand)
            if isinstance(node.op, ast.USub):
                self.emit("neg")
            return width
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = self.name(node.func.value)
            if (self.resolve(name) is math and node.func.attr in ("sqrt", "sin", "cos")
                    and len(node.args) == 1 and not node.keywords):
                if self.expr(node.args[0]) != 1:
                    self.fail(node, "math function requires a scalar")
                self.emit(node.func.attr)
                return 1
        if self.name(node) in self.values:
            slot, width = self.values[node.id]
            self.emit("load", slot)
            return width
        if isinstance(node, ast.Attribute):
            if self.name(node.value) == self.clock and node.attr in ("dt", "time"):
                self.emit(node.attr)
                return 1
            field = self.field(node)
            if field is not None:
                self.reads.add(field[1])
                self.emit("read", *field)
                return field[-1]
            if node.attr in ("x", "y", "z", "w"):
                width = self.expr(node.value)
                lane = "xyzw".index(node.attr)
                if width == 1 or lane >= width:
                    self.fail(node, "coordinate outside vector")
                self.emit("lane", lane)
                return 1
        self.fail(node, "unsupported selection expression")
