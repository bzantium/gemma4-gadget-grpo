"""Prompt for one task: world rules, scene, budget, schema, one worked example (not one of the 20)."""
import json

EXAMPLE_TASK = dict(
    id="EX", family="X", goal="The green ball rests on the floor. Push it right onto the blue tile.",
    scene=[dict(id="ball", shape="ball", x=1.5, y=0.6, r=0.2, fixed=False, role="green"),
           dict(id="goal", shape="box", x=4.3, y=0.45, w=1.0, h=0.1, angle=0, fixed=True, role="blue")],
    budget=dict(boxes=2, balls=1, joints=1, thrusters=0), scene_joints=[])
EXAMPLE_DESIGN = {
    "parts": [
        {"id": "post", "shape": "box", "x": 0.9, "y": 1.8, "w": 0.1, "h": 0.1, "fixed": True},
        {"id": "hammer", "shape": "box", "x": 0.9, "y": 1.15, "w": 0.2, "h": 1.2, "fixed": False}
    ],
    "joints": [
        {"a": "post", "b": "hammer", "x": 0.9, "y": 1.8, "motor": "ccw", "speed": 1.0}
    ],
    "thrusters": []
}
EXAMPLE_NOTE = ("A hammer hangs from a fixed post. Its motor turns it counter-clockwise, so the lower end "
                "swings to the right and hits the ball toward the blue tile.")

RULES = """You design gadgets for a 2D physics simulator. Gravity pulls down.
World: x runs from 0 (left wall) to 5 (right wall); y runs from 0.4 (top of the floor) to 5 (ceiling). Units are meters.
Angles are in degrees, counter-clockwise is positive (0 = pointing right, 90 = pointing up).
The simulation runs for 10 seconds. Every motor runs the whole time; every thruster fires the whole time.
The goal is reached when a green object touches a blue object. If a green object touches a red object first, the attempt fails.
You cannot move or change the scene objects, but joints and thrusters may attach to movable scene objects by their id.

Design format (JSON):
{
  "parts": [   // new objects you add
    {"id": "name", "shape": "box", "x": centre x, "y": centre y, "w": width, "h": height, "angle": degrees, "fixed": true or false},
    {"id": "name", "shape": "ball", "x": centre x, "y": centre y, "r": radius, "fixed": true or false}
  ],
  "joints": [  // a hinge pin that connects two parts (yours or scene objects) at world point (x, y)
    {"a": "part id", "b": "part id", "x": pin x, "y": pin y, "motor": "cw" or "ccw" or "none", "speed": 0.1 to 3}
  ],
  "thrusters": [  // a rocket attached to a movable part at world point (x, y), pushing that part toward push_angle
    {"part": "part id", "x": x, "y": y, "push_angle": degrees, "power": 0.1 to 3}
  ]
}
Notes:
- "fixed": true parts never move (use them for ramps, walls, shelves, hinge posts). "fixed": false parts fall and collide.
- A motor turns part b relative to part a: "cw" = clockwise, "ccw" = counter-clockwise. A wheel on the left or right side of a vehicle that turns "cw" drives the vehicle to the right.
- Parts must stay inside the world and must not overlap scene objects or each other, unless the two are joined by a joint.
- Sizes: w and h from 0.05 to 4.5, r from 0.05 to 1.0. Ramps are thin rotated boxes."""


def describe_scene(task):
    lines = []
    for o in task["scene"]:
        color = {"none": "gray", "green": "GREEN", "blue": "BLUE", "red": "RED"}[o.get("role", "none")]
        kind = "fixed" if o["fixed"] else "movable"
        if o["shape"] == "ball":
            geo = f"ball at x={o['x']}, y={o['y']}, r={o['r']}"
        else:
            geo = f"box at x={o['x']}, y={o['y']}, w={o['w']}, h={o['h']}" + (f", angle={o['angle']}" if o.get("angle") else "")
        lines.append(f"- id \"{o['id']}\": {color} {kind} {geo}")
    for j in task.get("scene_joints", []):
        lines.append(f"- a hinge joins \"{j['a']}\" and \"{j['b']}\" at x={j['x']}, y={j['y']}")
    return "\n".join(lines)


def budget_text(b):
    return (f"You may add at most {b['boxes']} boxes, {b['balls']} balls, {b['joints']} joints and "
            f"{b['thrusters']} thrusters.")


def task_block(task):
    return (f"Goal: {task['goal']}\nScene objects:\n{describe_scene(task)}\n{budget_text(task['budget'])}")


TIPS = """Tips:
- Never copy the scene objects into "parts"; they are already there. Refer to them by id in joints and thrusters.
- Nothing moves by itself: a movable part moves only by gravity, a motor, a thruster or a hit from another part.
- A falling object drops straight down from its start x. To send it sideways, put a fixed ramp under it.
- A ramp is a thin fixed box (h about 0.1). angle -30 slopes down to the right, angle 30 slopes down to the left.
- A ramp's ends are at x +- (w/2)*cos(angle) and y +- (w/2)*sin(angle) from its centre; make it start under the object and end above the target.
- A vehicle needs wheels (balls) joined to its body with motors; keep the wheels under the body.
- A swinging arm (a movable box hinged to a small fixed post) falls and hits things on its way down."""

# Skeletons for the "scaffold" variant: the gadget type is given, the model picks every number.
SCAFFOLD = {
    "A": ('a fixed ramp (and, if needed, a second ramp) that catches the falling green ball and guides it to the blue goal',
          '{"parts": [{"id": "ramp1", "shape": "box", "x": ?, "y": ?, "w": ?, "h": 0.1, "angle": ?, "fixed": true}], '
          '"joints": [], "thrusters": []}'),
    "B": ('two wheels (balls) under the vehicle body, each joined to the body by a motor that turns the right way',
          '{"parts": [{"id": "w1", "shape": "ball", "x": ?, "y": ?, "r": ?}, {"id": "w2", "shape": "ball", "x": ?, "y": ?, "r": ?}], '
          '"joints": [{"a": BODY, "b": "w1", "x": ?, "y": ?, "motor": ?, "speed": ?}, {"a": BODY, "b": "w2", "x": ?, "y": ?, "motor": ?, "speed": ?}], "thrusters": []}'),
    "C": ('a swinging arm: a small fixed post high up and a long movable arm hinged to it that swings down and hits the green object '
          '(add a fixed ramp if the green object must travel further)',
          '{"parts": [{"id": "post", "shape": "box", "x": ?, "y": ?, "w": 0.1, "h": 0.1, "fixed": true}, '
          '{"id": "arm", "shape": "box", "x": ?, "y": ?, "w": ?, "h": 0.15, "fixed": false}], '
          '"joints": [{"a": "post", "b": "arm", "x": ?, "y": ?, "motor": "none"}], "thrusters": []}'),
    "D": ('a thruster on the green object (add a fixed ramp or a dropped weight only if needed)',
          '{"parts": [], "joints": [], "thrusters": [{"part": GREEN, "x": ?, "y": ?, "push_angle": ?, "power": ?}]}'),
}


def scaffold_text(task):
    what, skel = SCAFFOLD[task["family"]]
    green = next(o["id"] for o in task["scene"] if o.get("role") == "green")
    body = '"body"' if task["id"] == "B5" else f'"{green}"'
    skel = skel.replace("BODY", body).replace("GREEN", f'"{green}"')
    if task["id"] == "B5":
        skel = skel.replace('{"parts": [', '{"parts": [{"id": "body", "shape": "box", "x": ?, "y": ?, "w": ?, "h": 0.25}, ')
    return (f"Use this gadget: {what}. Fill in every ? with a number (or \"cw\"/\"ccw\" for motor):\n{skel}")


def build_prompt(task, variant="base"):
    ex = (f"Example task.\n{task_block(EXAMPLE_TASK)}\nExample answer ({EXAMPLE_NOTE}):\n"
          f"{json.dumps(EXAMPLE_DESIGN, indent=1)}")
    ask = (f"Now your task.\n{task_block(task)}\n"
           "Think about which gadget would work, then answer with one JSON design in a ```json block.")
    if variant == "base":
        return f"{RULES}\n\n{ex}\n\n{ask}"
    if variant == "tips":
        return f"{RULES}\n{TIPS}\n\n{ex}\n\n{ask}"
    if variant == "scaffold":
        ask = (f"Now your task.\n{task_block(task)}\n{scaffold_text(task)}\n"
               "Work out the numbers from the scene coordinates, then answer with the complete JSON design in a ```json block.")
        return f"{RULES}\n{TIPS}\n\n{ex}\n\n{ask}"
    raise ValueError(variant)
