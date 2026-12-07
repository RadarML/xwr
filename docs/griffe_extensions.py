"""Griffe extensions for the documentation build."""

from typing import Any

import griffe


class InheritClassDocstrings(griffe.Extension):
    """Give classes without a docstring the docstring of their first base.

    The backend RSP classes (e.g. `xwr.rsp.numpy.AWRL6888EVM`) are documented
    by their backend-agnostic base in `xwr.rsp.abstract`, which must therefore
    come first in their bases. Unlike `griffe-inherited-docstrings`, which only
    covers class members, this applies to the class docstring itself.
    """

    def on_package(
        self, *, pkg: griffe.Module, **kwargs: Any
    ) -> None:
        """Inherit class docstrings once the whole package is loaded."""
        self._visit(pkg)

    def _visit(self, obj: griffe.Object) -> None:
        for member in obj.members.values():
            if isinstance(member, griffe.Alias):
                continue
            if isinstance(member, griffe.Class):
                if member.docstring is None:
                    self._inherit(member)
                self._visit(member)
            elif isinstance(member, griffe.Module):
                self._visit(member)

    @staticmethod
    def _inherit(obj: griffe.Class) -> None:
        for base in obj.mro():
            if base.docstring is not None:
                obj.docstring = griffe.Docstring(
                    base.docstring.value,
                    lineno=base.docstring.lineno,
                    endlineno=base.docstring.endlineno,
                    parent=obj,
                    parser=base.docstring.parser,
                    parser_options=base.docstring.parser_options)
                return
