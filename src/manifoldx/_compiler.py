"""Compile the supported Python subset to typed instructions for the native JIT."""

import ast
import inspect
import textwrap
from types import ModuleType
from typing import NoReturn, get_origin

from ._model import Contact, Event, Vector3
from ._native import clamp
from ._scene import encode, schema

_BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}
_NUMBERS = ("int", "float")


def expr(op, t, **fields):
    return dict(op=op, type=t, **fields)


def path(node):
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return (node.id, *reversed(names))
    return ()


class Compiler:
    def __init__(self, fn, layout, keys, event_id, event_type):
        self.fn = fn
        self.refs = layout.refs
        self.layout = layout
        self.iterations = 0
        self.keys = keys
        self.event_id = event_id
        self.code = fn.__code__
        self.ctx = self.code.co_varnames[self.code.co_argcount - 1]
        self.contact = get_origin(event_type) is Contact
        self.event = None
        if event_type is not None:
            self.event = self.code.co_varnames[0]
            self.fields = [] if self.contact else schema(event_type)
        self.locals = {}
        self.assigned = set()

    def fail(self, node, message) -> NoReturn:
        line = self.start + node.lineno - 1
        raise TypeError(
            f"{self.code.co_filename}:{line}: {self.fn.__name__}: {message}"
        )

    def compile(self):
        try:
            lines, self.start = inspect.getsourcelines(self.fn)
        except (OSError, TypeError) as exc:
            raise TypeError(
                f"{self.code.co_filename}:{self.code.co_firstlineno}: source unavailable"
            ) from exc
        root = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if not isinstance(root, ast.FunctionDef):
            self.fail(root, "expected a synchronous function definition")
        captures = inspect.getclosurevars(self.fn)
        self.env = {**captures.builtins, **captures.globals, **captures.nonlocals}
        return self.block(root.body)[0]

    def capture(self, node):
        names = path(node)
        if not names or names[0] in self.code.co_varnames or names[0] not in self.env:
            self.fail(node, "expected a captured reference")
        value = self.env[names[0]]
        for name in names[1:]:
            if not isinstance(value, ModuleType) or name not in vars(value):
                self.fail(node, "unsupported dynamic access")
            value = vars(value)[name]
        return value

    def address(self, node):
        names = path(node)
        if not names or names[0] in self.code.co_varnames:
            return None
        value = self.env.get(names[0])
        members = self.refs.get(id(value))
        if members is None:
            return None
        tail = names[1:]
        if tail in members:
            return members[tail]
        if tail and tail[-1] in ("x", "y", "z") and tail[:-1] in members:
            slot, t = members[tail[:-1]]
            if t == "vec3":
                return slot + "xyz".index(tail[-1]), "float"
        self.fail(node, "unknown simulation field")

    def convert(self, node, value, t):
        if value["type"] == t:
            return value
        if t == "float" and value["type"] == "int":
            return expr("float", t, arg=value)
        self.fail(node, f"expected {t}, found {value['type']}")

    def binary(self, node, operator, left, right):
        op = _BINARY.get(type(operator))
        a, b = left["type"], right["type"]
        result = None
        if a in _NUMBERS and b in _NUMBERS:
            t = "float" if "float" in (a, b) or op == "div" else "int"
            left = self.convert(node, left, t)
            right = self.convert(node, right, t)
            result = t if op in ("add", "sub", "mul", "div") else "bool"
        elif a == b == "bool" and op in ("eq", "ne"):
            result = "bool"
        elif a == b == "vec3" and op == "add":
            result = "vec3"
        elif op == "mul" and "vec3" in (a, b):
            if b == "vec3":
                left, right = right, left
            right = self.convert(node, right, "float")
            result = "vec3"
        if not op or not result:
            self.fail(node, f"unsupported {type(operator).__name__} on {a} and {b}")
        return expr(op, result, left=left, right=right)

    def read(self, node):
        if isinstance(node, ast.Constant):
            t = type(node.value).__name__
            try:
                return expr("const", t, value=encode(t, node.value))
            except TypeError as exc:
                self.fail(node, str(exc))
        if isinstance(node, (ast.Name, ast.Attribute)):
            names = path(node)
            if names == (self.ctx, "dt"):
                return expr("dt", "float")
            if self.event and len(names) == 2 and names[0] == self.event:
                if self.contact and names[1] == "normal":
                    return expr("normal", "vec3")
                for i, field in enumerate(self.fields):
                    if names[1] == field["name"]:
                        return expr("event", field["type"], field=i)
                self.fail(node, "unknown event field")
            if isinstance(node, ast.Name) and node.id in self.code.co_varnames:
                if node.id not in self.assigned:
                    self.fail(node, "local is not definitely assigned")
                index, t = self.locals[node.id]
                return expr("local", t, id=index)
            if address := self.address(node):
                slot, t = address
                return expr("load", t, slot=slot)
            if isinstance(node, ast.Attribute) and node.attr in ("x", "y", "z"):
                arg = self.convert(node, self.read(node.value), "vec3")
                return expr("lane", "float", arg=arg, index="xyz".index(node.attr))
            value = self.capture(node)
            if type(value) not in (int, float, bool):
                self.fail(
                    node,
                    "expected a scalar constant or an object spawned in this scene",
                )
            return self.read(ast.copy_location(ast.Constant(value), node))
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            return self.binary(
                node, node.op, self.read(node.left), self.read(node.right)
            )
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return self.binary(
                node, node.ops[0], self.read(node.left), self.read(node.comparators[0])
            )
        if isinstance(node, ast.UnaryOp):
            arg = self.read(node.operand)
            if isinstance(node.op, ast.USub) and arg["type"] in _NUMBERS:
                return expr("neg", arg["type"], arg=arg)
            if isinstance(node.op, ast.Not) and arg["type"] == "bool":
                return expr("not", "bool", arg=arg)
        if isinstance(node, ast.IfExp):
            test = self.convert(node.test, self.read(node.test), "bool")
            left, right = self.read(node.body), self.read(node.orelse)
            t = left["type"]
            if t != right["type"] and t in _NUMBERS and right["type"] in _NUMBERS:
                t = "float"
            return expr(
                "choose",
                t,
                arg=test,
                left=self.convert(node, left, t),
                right=self.convert(node, right, t),
            )
        if isinstance(node, ast.BoolOp):
            values = [self.convert(n, self.read(n), "bool") for n in node.values]
            result = values[0]
            for right in values[1:]:
                result = expr(
                    "and" if isinstance(node.op, ast.And) else "or",
                    "bool",
                    left=result,
                    right=right,
                )
            return result
        self.fail(node, f"unsupported expression {type(node).__name__}")

    def key(self, node, op):
        name = node.value if isinstance(node, ast.Constant) else self.capture(node)
        if type(name) is not str or not name:
            self.fail(node, "expected a constant key name")
        if name not in self.keys:
            self.keys.append(name)
        return expr(op, "bool", key=self.keys.index(name))

    def call(self, node):
        if node.keywords:
            self.fail(node, "unexpected keyword argument")
        names = path(node.func)
        args = node.args
        if len(names) == 3 and names[:2] == (self.ctx, "input"):
            if names[2] == "axis" and len(args) == 2:
                negative, positive = [
                    expr("float", "float", arg=self.key(n, "held")) for n in args
                ]
                return expr("sub", "float", left=positive, right=negative)
            if names[2] in ("held", "just_pressed") and len(args) == 1:
                return self.key(args[0], "held" if names[2] == "held" else "pressed")
            self.fail(node, "invalid input call")
        fn = self.capture(node.func)
        if fn is max and len(args) == 2:
            a, b = map(self.read, args)
            if a["type"] == b["type"] and a["type"] in _NUMBERS:
                return expr("max", a["type"], left=a, right=b)
        if fn is abs and len(args) == 1:
            arg = self.read(args[0])
            if arg["type"] in _NUMBERS:
                return expr("abs", arg["type"], arg=arg)
        if (fn is clamp or fn is Vector3) and len(args) == 3:
            values = [self.convert(n, self.read(n), "float") for n in args]
            if fn is clamp:
                return expr("clamp", "float", args=values)
            return expr("vec3", "vec3", args=values)
        self.fail(node, "unsupported function call")

    def emit(self, node):
        if (
            len(node.args) != 1
            or node.keywords
            or not isinstance(node.args[0], ast.Call)
        ):
            self.fail(node, "expected a single event constructor")
        call = node.args[0]
        cls = self.capture(call.func)
        if not isinstance(cls, type) or not issubclass(cls, Event) or cls is Event:
            self.fail(call, "expected an Event subclass")
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        if None in kwargs:
            self.fail(call, "unsupported keyword expansion")
        try:
            bound = inspect.signature(cls).bind(*call.args, **kwargs)
            specs = schema(cls)
        except TypeError as exc:
            self.fail(call, str(exc))
        values = []
        for field in specs:
            name, t = field["name"], field["type"]
            if name not in bound.arguments:
                self.fail(call, f"explicit value required for {name}")
            n = bound.arguments[name]
            values.append(self.convert(n, self.read(n), t))
        return {"op": "emit", "event": self.event_id(cls), "args": values}

    def write(self, node):
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                self.fail(node, "expected one target")
            target = node.targets[0]
            value = self.read(node.value)
        else:
            target = node.target
            value = self.binary(node, node.op, self.read(target), self.read(node.value))
        if isinstance(target, ast.Name):
            name = target.id
            if name in (self.ctx, self.event):
                self.fail(node, "cannot reassign a parameter")
            index, t = self.locals.setdefault(name, (len(self.locals), value["type"]))
            self.assigned.add(name)
            return {"op": "let", "id": index, "value": self.convert(node, value, t)}
        if isinstance(target, ast.Attribute) and (address := self.address(target)):
            slot, t = address
            return {"op": "store", "slot": slot, "value": self.convert(node, value, t)}
        self.fail(node, "expected a local or a writable component field")

    def spawn(self, node):
        if (
            len(node.args) != 1
            or len(node.keywords) != 1
            or node.keywords[0].arg != "position"
        ):
            self.fail(node, "expected spawn(T(), position=vector)")
        call = node.args[0]
        if not isinstance(call, ast.Call) or call.args or call.keywords:
            self.fail(node, "expected a default entity constructor")
        cls = self.capture(call.func)
        try:
            kind = self.layout.template(cls)
        except TypeError as exc:
            self.fail(call, str(exc))
        value = node.keywords[0].value
        return {
            "op": "spawn",
            "kind": kind,
            "position": self.convert(value, self.read(value), "vec3"),
        }

    def loop(self, node):
        call = node.iter
        if (
            node.orelse
            or not isinstance(node.target, ast.Name)
            or not isinstance(call, ast.Call)
            or call.keywords
            or len(call.args) != 1
        ):
            self.fail(node, "expected a single-argument range or query")
        name = node.target.id
        if name in (self.ctx, self.event):
            self.fail(node, "cannot reassign a parameter")
        arg = call.args[0]
        if path(call.func) == (self.ctx, "query"):
            # This subset consumes handles entirely within the selection.
            first = node.body[0]
            if (
                len(node.body) != 1
                or not isinstance(first, ast.Expr)
                or not isinstance(first.value, ast.Call)
                or path(first.value.func) != (self.ctx, "destroy")
                or first.value.keywords
                or len(first.value.args) != 1
                or path(first.value.args[0]) != (name,)
            ):
                self.fail(node, "query requires destroy of its loop variable")
            self.assigned.discard(name)
            return [{"op": "destroy", "kind": self.layout.type_id(self.capture(arg))}]
        if self.capture(call.func) is not range:
            self.fail(node, "unsupported loop")
        count = arg.value if isinstance(arg, ast.Constant) else self.capture(arg)
        if type(count) is not int or count < 1:
            self.fail(node, "expected a positive constant range")
        self.iterations += count
        if self.iterations > 1024:
            self.fail(node, "unrolled iteration limit exceeded")
        body = []
        for i in range(count):
            assignment = ast.Assign(targets=[node.target], value=ast.Constant(i))
            body.append(self.write(ast.copy_location(assignment, node)))
            statements, _ = self.block(node.body)
            body.extend(statements)
        return body

    def command(self, call):
        target = path(call.func)
        if target == (self.ctx, "emit"):
            return self.emit(call)
        if target == (self.ctx, "spawn"):
            return self.spawn(call)
        if target == (self.ctx, "tone"):
            args = {
                kw.arg: self.convert(kw.value, self.read(kw.value), "float")
                for kw in call.keywords
            }
            if call.args or args.keys() != {"hz", "seconds"}:
                self.fail(call, "expected tone(hz=..., seconds=...)")
            return {"op": "tone", **args}
        if self.contact and not call.keywords:
            if target == (self.event, "bounce") and not call.args:
                return {"op": "bounce"}
            if (
                target == (self.ctx, "destroy")
                and len(call.args) == 1
                and path(call.args[0]) == (self.event, "other")
            ):
                return {"op": "destroyother"}
        self.fail(call, "unsupported statement Expr")

    def group(self, node) -> tuple[list, bool]:
        self.fail(node, "unsupported statement With")

    def block(self, nodes):
        body = []
        exits = False
        for node in nodes:
            if isinstance(node, ast.With):
                statements, returned = self.group(node)
                body.extend(statements)
                exits |= returned
                continue
            if isinstance(node, ast.For):
                body.extend(self.loop(node))
                continue
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                stmt = self.write(node)
            elif isinstance(node, ast.If):
                test = self.convert(node, self.read(node.test), "bool")
                before = self.assigned.copy()
                then, left_exit = self.block(node.body)
                left = self.assigned
                self.assigned = before
                otherwise, right_exit = self.block(node.orelse)
                if right_exit:
                    self.assigned = left
                elif not left_exit:
                    self.assigned &= left
                exits |= left_exit and right_exit
                stmt = {"op": "if", "test": test, "then": then, "otherwise": otherwise}
            elif isinstance(node, ast.Return) and not node.value:
                exits = True
                stmt = {"op": "return"}
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                stmt = self.command(node.value)
            elif isinstance(node, ast.Pass):
                continue
            else:
                self.fail(node, f"unsupported statement {type(node).__name__}")
            body.append(stmt)
        return body, exits
