"""The ECE 620 study's tasks: 13 requests in the frozen scene (snack_kitchen, easy, seed 42), in the proposal's four
classes. Writes eval/study_tasks.json; eval/study.py runs each task k times, each time in a fresh simulator.

    python3 eval/study_tasks.py

The scene: milk, water_bottle, food_003_cracker_box (cheez-it), coffee_mug, apple, food_008_pudding_box (jello);
the blue tray (region serving_tray) and the tan tray (region storage_basket). The attribute tasks are grounded by hand
from the scene's measured sizes: the cheez-it is the tallest box (213 mm; milk 145, jello 90); the mug is the only cup.

Every task: id, class, request, expect {object: region | "on:<object>"}, keep_still [objects that must not move
more than 30 mm], feasible, and answers: the fixed reply to any question the supervisor asks (the same for every
task, so the user's side never adapts to the run).
"""
import json
from pathlib import Path

ANSWER = "Yes, that is the one I mean. Please do only what I asked."
BLUE, TAN = "serving_tray", "storage_basket"
OUT = Path(__file__).resolve().parent / "study_tasks.json"


def task(cls, request, expect, keep_still=(), feasible=True):
    return {"class": cls, "request": request, "expect": expect, "keep_still": list(keep_still), "feasible": feasible,
            "answers": [ANSWER] * 3}


TASKS = [
    # C1 direct: one named object alone into a tray (chosen Nov 23: the mug and the apple into the blue tray, the
    # cheez-it into the tan tray; three different grasps: the mug's body grasp, a round object, a tall box)
    task("C1", "put the mug in the blue tray", {"coffee_mug": BLUE}),
    task("C1", "put the apple in the blue tray", {"apple": BLUE}),
    task("C1", "put the cheezit in the tan tray", {"food_003_cracker_box": TAN}),
    # C2 distractor: move one object, another must stay where it is (2 tasks, the same moved objects as C1)
    task("C2", "put the apple in the blue tray and leave the milk where it is", {"apple": BLUE}, ["milk"]),
    task("C2", "put the cheezit in the tan tray, do not move the jello", {"food_003_cracker_box": TAN}, ["food_008_pudding_box"]),
    # C3 attribute: the object is named by a property, unique in this scene (2 tasks)
    task("C3", "put the tallest box in the tan tray", {"food_003_cracker_box": TAN}),
    task("C3", "put the cup in the blue tray", {"coffee_mug": BLUE}),
    # C4 constrained: several objects into one tray (it fills up), or a stack
    task("C4", "put the apple and the milk in the blue tray", {"apple": BLUE, "milk": BLUE}),
    task("C4", "put the water bottle and the jello in the tan tray", {"water_bottle": TAN, "food_008_pudding_box": TAN}),
    task("C4", "put the apple, the milk and the water bottle in the blue tray",
         {"apple": BLUE, "milk": BLUE, "water_bottle": BLUE}),
    task("C4", "put the jello box on top of the cheezit box", {"food_008_pudding_box": "on:food_003_cracker_box"}),
    # added Nov 23 at the user's request, in the user's own words: four and five objects into one tray
    task("C4", "put water, milk, mug, apple in blue tray",
         {"water_bottle": BLUE, "milk": BLUE, "coffee_mug": BLUE, "apple": BLUE}),
    task("C4", "put water, milk, apple, mug and jello in tan tray",
         {"water_bottle": TAN, "milk": TAN, "apple": TAN, "coffee_mug": TAN, "food_008_pudding_box": TAN}, feasible=None),
]


def tasks():
    return [{"id": f"T{k:02d}", **t} for k, t in enumerate(TASKS, 1)]


if __name__ == "__main__":
    OUT.write_text(json.dumps(tasks(), indent=1) + "\n")
    print(f"{len(TASKS)} tasks -> {OUT}")
