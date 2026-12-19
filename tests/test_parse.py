"""The fixed answer forms, and exact names."""
from team import parse


def test_master_message_forms():
    m = parse.message("First the jello.\nto manipulation: Put the jell-o mix box on the red cheez-it box.")
    assert (m.to, m.text, m.best_effort, m.plan) == ("manipulation", "Put the jell-o mix box on the red cheez-it box.", False, "First the jello.")
    assert parse.message("to manipulation (best effort): Try the corner.").best_effort
    assert parse.message("master -> verification: Look at the tray.").to == "verification"  # the conversation's form, copied
    assert parse.message("done: Everything is in place.").to == "done"
    assert parse.message("Thinking about it.") is None
    assert parse.message("to user: Which tray?\nto manipulation: no").text == "Which tray?"  # only the first message


def test_plan_without_message():
    assert parse.plan_only("1. jello to the cheez-it\nto manipulation:") == "1. jello to the cheez-it"


def test_action_forms():
    a = parse.action("move: jell-o mix box (#7) -> red cheez-it box (#3)\nwhy: asked")
    assert (a.verb, a.source, a.target, a.on_table, a.complete) == ("move", "jell-o mix box (#7)", "red cheez-it box (#3)", False, True)
    a = parse.action("move: milk carton -> table by tan storage basket")
    assert (a.target, a.on_table) == ("tan storage basket", True)
    assert not parse.action("move: table by blue serving tray (#1)").complete  # no "->": a form error, reported as such
    for table in ("move: red steak (#4) -> table", "move: red steak -> the table."):  # the table itself, no object beside
        a = parse.action(table)
        assert (a.target, a.on_table, a.complete) == ("", True, True)
    a = parse.action("move: red steak -> table runner")  # a listed object whose name starts with "table" stays an object
    assert (a.target, a.on_table) == ("table runner", False)
    a = parse.action("pick up: milk carton")
    assert (a.verb, a.source) == ("pick", "milk carton")
    assert parse.action("report: the box is held, as asked").text == "the box is held, as asked"
    for gone in ("place: red cheez-it box", "release here", "lift", "I am not sure."):
        assert parse.action(gone) is None  # not an action any more: it goes to the master as the worker's words


def test_spot_forms():
    assert parse.line("move it: at the left end", "move it") == "at the left end"
    assert parse.line("fine: right place", "move it") is None
    assert parse.box("box: 100, 200, 300, 400 | left end") == (0.2, 0.1, 0.4, 0.3)
    assert parse.box("no box") is None


def test_exact_names_only():
    names, visible = {3: "red cheez-it box", 8: "milk carton", 9: "milk carton"}, {3: {}, 8: {}, 9: {}}
    assert parse.resolve("the red cheez-it box", names, visible) == 3
    assert parse.resolve("Red Cheez-It Box", names, visible) == 3
    assert parse.resolve("cheezit", names, visible) is None          # no word matching
    assert parse.resolve("milk carton", names, visible) is None      # two of them: the number is needed
    assert parse.resolve("milk carton (#9)", names, visible) == 9
    assert parse.resolve("#5", names, visible) is None               # not visible


def test_object_names():
    assert parse.object_name('"Red cracker box."') == "red cracker box"
    assert parse.object_name("unknown") is None
    assert parse.object_name("I cannot tell what this is") is None
