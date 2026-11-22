import ast
import copy

from swiftpack.transformation import Transformation

class ScalarReplacement(Transformation):
    """Replace repeated array reads in an assignment with local variables """

    def check_legality(self, tree: ast.AST, **kwargs) -> bool:
        if not isinstance(tree, (ast.Module, ast.FunctionDef)):
            return False
        return ScalarReplacementTransformer.has_candidates(tree)

    def apply(self, tree: ast.AST, **kwargs) -> ast.AST:
        transformed = ScalarReplacementTransformer(tree).visit(tree)
        ast.fix_missing_locations(transformed)
        return transformed


class ScalarReplacementTransformer(ast.NodeTransformer):
    """Perform scalar replacement within individual pure assignment RHSs."""

    def __init__(self, tree: ast.AST):
        self.used_names = {
            node.id if isinstance(node, ast.Name) else node.arg
            for node in ast.walk(tree)
            if isinstance(node, (ast.Name, ast.arg))
        }
        self.temp_counter = 0

    @classmethod
    def _is_safe_index(cls, node: ast.AST) -> bool:
        if isinstance(node, (ast.Name, ast.Constant)):
            return True
        if isinstance(node, ast.Tuple):
            return all(cls._is_safe_index(element) for element in node.elts)
        if isinstance(node, ast.BinOp):
            return (cls._is_safe_index(node.left)
                    and cls._is_safe_index(node.right))
        if isinstance(node, ast.UnaryOp):
            return cls._is_safe_index(node.operand)
        return False

    @classmethod
    def _is_safe_expression(cls, node: ast.AST) -> bool:
        if isinstance(node, (ast.Name, ast.Constant)):
            return True
        if isinstance(node, ast.Subscript):
            return (
                isinstance(node.value, ast.Name)
                and cls._is_safe_index(node.slice)
            )
        if isinstance(node, ast.BinOp):
            return (cls._is_safe_expression(node.left)
                    and cls._is_safe_expression(node.right))
        if isinstance(node, ast.UnaryOp):
            return cls._is_safe_expression(node.operand)
        return False

    @classmethod
    def _repeated_subscripts(cls, expression: ast.AST) -> dict[str, ast.Subscript]:
        first_occurrence = {}
        counts = {}

        class SubscriptCollector(ast.NodeVisitor):
            def visit_Subscript(self, node):
                if (isinstance(node.value, ast.Name) and cls._is_safe_index(node.slice)):
                    signature = ast.dump(node, include_attributes=False)
                    counts[signature] = counts.get(signature, 0) + 1
                    first_occurrence.setdefault(signature, node)
                self.generic_visit(node)

        SubscriptCollector().visit(expression)
        return {
            signature: first_occurrence[signature]
            for signature, count in counts.items()
            if count > 1
        }

    @classmethod
    def has_candidates(cls, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign)
                    and cls._is_safe_expression(node.value)
                    and cls._repeated_subscripts(node.value)):
                return True
        return False

    def _new_temp_name(self) -> str:
        while True:
            name = f"__temp_scalar_{self.temp_counter}"
            self.temp_counter += 1
            if name not in self.used_names:
                self.used_names.add(name)
                return name

    def visit_Assign(self, node):
        self.generic_visit(node)
        if not self._is_safe_expression(node.value):
            return node

        repeated = self._repeated_subscripts(node.value)
        if not repeated:
            return node

        replacements = {}
        prefix = []
        for signature, subscript in repeated.items():
            temp_name = self._new_temp_name()
            replacements[signature] = temp_name
            prefix.append(ast.copy_location(
                ast.Assign(
                    targets=[ast.Name(id=temp_name, ctx=ast.Store())],
                    value=copy.deepcopy(subscript),
                ),
                node,
            ))

        class SubscriptReplacer(ast.NodeTransformer):
            def visit_Subscript(self, subscript_node):
                signature = ast.dump(
                    subscript_node, include_attributes=False)
                if signature in replacements:
                    return ast.copy_location(
                        ast.Name(
                            id=replacements[signature],
                            ctx=ast.Load(),
                        ),
                        subscript_node,
                    )
                return self.generic_visit(subscript_node)

        node.value = SubscriptReplacer().visit(node.value)
        return prefix + [node]

