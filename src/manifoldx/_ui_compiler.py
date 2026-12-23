"""Resolve UI groups, labels and bindings while the declaration is available."""

import ast
import inspect

from . import ui
from ._compiler import Compiler, expr, path


class UICompiler(Compiler):
    def compile(self):
        for key in ("Tab", "Enter", "Space", "Escape"):
            if key not in self.keys:
                self.keys.append(key)
        self.scope = {}
        self.serial = 0
        return super().compile()

    def site(self):
        # One declaration, no loops. Each site has a unique lexical group path.
        self.serial += 1
        return self.serial

    def arguments(self, node, fn):
        if any(kw.arg is None for kw in node.keywords):
            self.fail(node, "unsupported keyword expansion")
        try:
            return (
                inspect.signature(fn)
                .bind(*node.args, **{kw.arg: kw.value for kw in node.keywords})
                .arguments
            )
        except TypeError as exc:
            self.fail(node, str(exc))

    def literal(self, args, name, default):
        if name not in args:
            return default
        node = args[name]
        if not isinstance(node, ast.Constant) or type(node.value) is not type(default):
            self.fail(node, f"expected constant {type(default).__name__} for {name}")
        if type(node.value) is int and node.value < 0:
            self.fail(node, f"expected nonnegative {name}")
        return node.value

    def group(self, node):
        outer = self.scope
        self.scope = outer.copy()
        for item in node.items:
            call = item.context_expr
            if not isinstance(call, ast.Call):
                self.fail(call, "expected a UI group")
            fn = self.capture(call.func)
            if fn not in (ui.Anchor, ui.Column, ui.Panel) or fn in self.scope:
                self.fail(call, "unsupported or nested UI group")
            args = self.arguments(call, fn)
            target = item.optional_vars
            if target and (
                fn is not ui.Panel
                or not isinstance(target, ast.Name)
                or target.id == self.ctx
                or target.id in self.locals
            ):
                self.fail(target, "only a Panel can introduce a fresh local name")
            if fn is ui.Anchor:
                position = self.literal(args, "position", "")
                if position not in ("center", "top-left", "top-right"):
                    self.fail(call, "unsupported anchor position")
                self.scope[fn] = (position, self.literal(args, "padding", 0))
            elif fn is ui.Column:
                self.scope[fn] = self.literal(args, "gap", 0)
            else:
                self.scope[fn] = (
                    self.site(),
                    self.literal(args, "modal", False),
                    target.id if target else None,
                )
            self.scope["group"] = self.site()
        result = self.block(node.body)
        self.scope = outer
        return result

    def binding(self, node):
        if isinstance(node, ast.Call) and self.capture(node.func) is ui.bind:
            selector = self.arguments(node, ui.bind)["selector"]
            if isinstance(selector, ast.Lambda) and not any(
                ast.iter_child_nodes(selector.args)
            ):
                names = path(selector.body)
                if names and names[0] not in self.env:
                    # A global referenced only by the nested lambda isn't in co_names.
                    self.env[names[0]] = self.fn.__globals__.get(names[0])
                address = self.address(selector.body)
                if address and address[1] == "bool":
                    return address[0]
        self.fail(node, "expected bind(lambda: component.bool_field)")

    def widget(self, node, fn):
        args = self.arguments(node, fn)
        label = args["label"]
        if isinstance(label, ast.IfExp) and fn is ui.Text:
            # Compile both labels under the same control-flow rules as statements.
            def arm(value):
                return [
                    self.widget(
                        ast.copy_location(
                            ast.Call(func=node.func, args=[value], keywords=[]), node
                        ),
                        fn,
                    )
                ]

            return {
                "op": "if",
                "test": self.convert(label.test, self.read(label.test), "bool"),
                "then": arm(label.body),
                "otherwise": arm(label.orelse),
            }
        parts = [""]
        fields = []
        for n in label.values if isinstance(label, ast.JoinedStr) else [label]:
            if isinstance(n, ast.Constant) and type(n.value) is str:
                parts[-1] += n.value
            elif (
                isinstance(n, ast.FormattedValue)
                and n.conversion == -1
                and not n.format_spec
            ):
                value = self.read(n.value)
                if value["type"] not in ("int", "bool", "float"):
                    self.fail(n, "expected a scalar field")
                fields.append(value)
                parts.append("")
            else:
                self.fail(n, "expected literal text or plain formatted fields")
        anchor, padding = self.scope.get(ui.Anchor, ("center", 0))
        panel, modal, _ = self.scope.get(ui.Panel, (None, False, None))
        spec = {
            "kind": fn.__name__,
            "group": self.scope.get("group", 0),
            "anchor": anchor,
            "padding": padding,
            "panel": panel,
            "modal": modal,
            "gap": self.scope.get(ui.Column, 0),
            "parts": parts,
            "autofocus": self.literal(args, "autofocus", False),
            "binding": self.binding(args["checked"]) if fn is ui.Checkbox else None,
        }
        value = expr("widget", "bool", id=self.site(), value=spec, args=fields)
        return value if fn is ui.Button else {"op": "widget", "value": value}

    def call(self, node):
        if path(node.func)[:1] != (self.ctx,) and self.capture(node.func) is ui.Button:
            return self.widget(node, ui.Button)
        return super().call(node)

    def read(self, node):
        if path(node) == (self.ctx, "dt"):
            self.fail(node, "UIContext has no dt")
        if ui.Panel in self.scope:
            panel, _, name = self.scope[ui.Panel]
            if path(node) == (name, "dismissed"):
                return expr("activated", "bool", id=panel)
        return super().read(node)

    def command(self, call):
        if path(call.func) == (self.ctx, "emit"):
            return self.emit(call)
        fn = self.capture(call.func)
        if fn in (ui.Text, ui.Checkbox):
            return self.widget(call, fn)
        if fn is ui.Button:
            return {"op": "widget", "value": self.widget(call, fn)}
        self.fail(call, "unsupported UI command")

    def loop(self, node):
        self.fail(node, "unsupported UI loop")

    def write(self, node):
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        if not isinstance(target, ast.Name) or (
            ui.Panel in self.scope and target.id == self.scope[ui.Panel][2]
        ):
            self.fail(node, "expected a UI local, use a binding to edit state")
        return super().write(node)
