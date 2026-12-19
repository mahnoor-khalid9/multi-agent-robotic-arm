"""Every name a function reads is defined: in the function, an enclosing function, the module, or Python's builtins.
Compiling does not check this; a missing name only fails when that line runs (a NameError in the simulator)."""
import builtins
import symtable
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FILES = [HERE / "run.py", HERE / "settings.py", *sorted((HERE / "robot").glob("*.py")), *sorted((HERE / "team").glob("*.py"))]


def undefined(path):
    module = symtable.symtable(path.read_text(), str(path), "exec")
    defined = {s.get_name() for s in module.get_symbols() if s.is_assigned() or s.is_imported()} | set(dir(builtins))
    defined |= {"__file__", "__name__"}
    missing = []

    def visit(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in defined:
                missing.append(f"{path.relative_to(HERE)}: {table.get_name()} (line {table.get_lineno()}) reads '{symbol.get_name()}'")
        for child in table.get_children():
            visit(child)
    visit(module)
    return missing


def test_no_undefined_names():
    missing = [problem for path in FILES for problem in undefined(path)]
    assert not missing, "\n".join(missing)
