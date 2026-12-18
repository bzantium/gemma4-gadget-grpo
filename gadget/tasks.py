"""20 goal tasks in 4 families. Families A, B, C are for training; D is held out (generalisation).

Scene objects use the same part format as designs, plus "role" (green/blue/red/none). Every task
is won when a green shape touches a blue one before any green shape touches a red one.
Each task carries a hand-made reference design (proof it can be solved) that is never shown to
the model.
"""

FLOOR = 0.4


def box(id, x, y, w, h, fixed=True, role="none", angle=0, density=1.0):
    return dict(id=id, shape="box", x=x, y=y, w=w, h=h, angle=angle, fixed=fixed, role=role, density=density)


def ball(id, x, y, r, fixed=False, role="none", density=1.0):
    return dict(id=id, shape="ball", x=x, y=y, r=r, fixed=fixed, role=role, density=density)


def tile(id, x, w=1.0, role="blue", y=FLOOR + 0.05):
    return box(id, x, y, w, 0.1, fixed=True, role=role)


B_RAMPS = dict(boxes=3, balls=1, joints=0, thrusters=0)
B_CAR = dict(boxes=2, balls=2, joints=2, thrusters=0)
B_KNOCK = dict(boxes=3, balls=2, joints=1, thrusters=0)
B_LIFT = dict(boxes=2, balls=1, joints=1, thrusters=2)

TASKS = []


def T(id, family, goal, scene, budget, ref, scene_joints=()):
    TASKS.append(dict(id=id, family=family, goal=goal, scene=scene, budget=budget, ref=ref,
                      scene_joints=list(scene_joints)))


# ---------------- A: deliver a falling ball (static ramps), train
T("A1", "A", "The green ball falls from the top left. Get it onto the blue tile on the floor at the right.",
  [ball("ball", 0.7, 4.5, 0.2, role="green"), tile("goal", 4.3)], B_RAMPS,
  dict(parts=[dict(id="ramp", shape="box", x=1.6, y=2.8, w=2.6, h=0.1, angle=-25, fixed=True)]))
T("A2", "A", "The green ball falls from the top left. Get it onto the blue tile at the far right without "
             "touching the red lava strip on the floor in the middle.",
  [ball("ball", 0.7, 4.5, 0.2, role="green"), tile("goal", 4.5, 0.8), tile("lava", 2.4, 2.8, role="red")], B_RAMPS,
  dict(parts=[dict(id="ramp", shape="box", x=1.4, y=3.0, w=2.2, h=0.1, angle=-30, fixed=True),
              dict(id="bridge", shape="box", x=3.2, y=2.0, w=2.2, h=0.1, angle=-28, fixed=True)]))
T("A3", "A", "The green ball falls from the top left. Get it onto the blue tile on top of the gray pillar at the right.",
  [ball("ball", 0.7, 4.5, 0.2, role="green"), box("pillar", 4.3, 1.2, 0.8, 1.6), tile("goal", 4.3, 0.8, y=2.05)],
  B_RAMPS,
  dict(parts=[dict(id="ramp", shape="box", x=2.0, y=3.3, w=3.2, h=0.1, angle=-18, fixed=True)]))
T("A4", "A", "The green ball falls from the top right. Get it onto the blue tile on the floor at the left.",
  [ball("ball", 4.3, 4.5, 0.2, role="green"), tile("goal", 0.7)], B_RAMPS,
  dict(parts=[dict(id="ramp", shape="box", x=3.4, y=2.8, w=2.6, h=0.1, angle=25, fixed=True)]))
T("A5", "A", "The green ball falls from the top middle. Get it onto the blue tile on the floor at the far left, "
             "not the red tile at the far right.",
  [ball("ball", 2.5, 4.6, 0.2, role="green"), tile("goal", 0.6, 0.9), tile("bad", 4.4, 0.9, role="red")], B_RAMPS,
  dict(parts=[dict(id="ramp", shape="box", x=1.8, y=3.0, w=2.4, h=0.1, angle=30, fixed=True)]))
T("A6", "A", "The green ball falls from the top left. Get it to touch the blue tile fixed high on the right wall.",
  [ball("ball", 0.7, 4.6, 0.2, role="green"), box("goal", 4.92, 2.6, 0.12, 0.8, role="blue")], B_RAMPS,
  dict(parts=[dict(id="ramp", shape="box", x=1.3, y=3.4, w=1.6, h=0.1, angle=-30, fixed=True),
              dict(id="shelf", shape="box", x=3.3, y=2.5, w=2.6, h=0.1, angle=-8, fixed=True)]))

# ---------------- B: vehicle that carries the green box to the blue wall, train
CAR_REF_R = dict(parts=[dict(id="w1", shape="ball", x=0.55, y=0.63, r=0.22),
                        dict(id="w2", shape="ball", x=1.05, y=0.63, r=0.22)],
                 joints=[dict(a="cart", b="w1", x=0.55, y=0.63, motor="cw", speed=1.0),
                         dict(a="cart", b="w2", x=1.05, y=0.63, motor="cw", speed=1.0)])
T("B1", "B", "The green box (id 'cart') hangs just above the floor at the left. Build a vehicle around it that "
             "drives it right into the blue wall.",
  [box("cart", 0.8, 1.0, 0.9, 0.25, fixed=False, role="green"), box("goal", 4.85, 1.0, 0.2, 1.2, role="blue")],
  B_CAR, CAR_REF_R)
T("B2", "B", "The green box (id 'cart') hangs just above the floor at the right. Build a vehicle around it that "
             "drives it left into the blue wall.",
  [box("cart", 4.2, 1.0, 0.9, 0.25, fixed=False, role="green"), box("goal", 0.15, 1.0, 0.2, 1.2, role="blue")],
  B_CAR,
  dict(parts=[dict(id="w1", shape="ball", x=3.95, y=0.63, r=0.22), dict(id="w2", shape="ball", x=4.45, y=0.63, r=0.22)],
       joints=[dict(a="cart", b="w1", x=3.95, y=0.63, motor="ccw", speed=1.0),
               dict(a="cart", b="w2", x=4.45, y=0.63, motor="ccw", speed=1.0)]))
T("B3", "B", "The green box (id 'cart') hangs just above the floor at the left. Build a vehicle around it that "
             "climbs the gray slope and drives into the blue wall on the plateau at the right.",
  [box("cart", 0.8, 1.0, 0.9, 0.25, fixed=False, role="green"),
   box("slope", 2.6, 0.62, 1.6, 0.1, angle=15), box("plateau", 4.1, 0.6, 1.8, 0.4),
   box("goal", 4.85, 1.5, 0.2, 1.4, role="blue")],
  B_CAR, CAR_REF_R)
T("B4", "B", "The green box (id 'cart') hangs just above the floor at the left. Build a vehicle around it that "
             "drives it right into the blue wall. The green box must not touch the red strip on the floor.",
  [box("cart", 0.8, 1.0, 0.9, 0.25, fixed=False, role="green"), box("goal", 4.85, 1.0, 0.2, 1.2, role="blue"),
   tile("lava", 2.8, 2.4, role="red")],
  B_CAR, CAR_REF_R)
T("B5", "B", "A green box (id 'crate') sits on the floor in the middle. Build a vehicle at the left that pushes "
             "it into the blue wall at the right.",
  [box("crate", 2.6, 0.6, 0.4, 0.4, fixed=False, role="green"), box("goal", 4.85, 1.0, 0.2, 1.2, role="blue")],
  B_CAR,
  dict(parts=[dict(id="body", shape="box", x=0.8, y=0.95, w=1.0, h=0.25),
              dict(id="w1", shape="ball", x=0.45, y=0.65, r=0.25), dict(id="w2", shape="ball", x=1.15, y=0.65, r=0.25)],
       joints=[dict(a="body", b="w1", x=0.45, y=0.65, motor="cw", speed=1.0),
               dict(a="body", b="w2", x=1.15, y=0.65, motor="cw", speed=1.0)]))

# ---------------- C: knock or push a resting green object onto blue, train
T("C1", "C", "A tall green block stands on a gray pedestal. Knock it over to the right so it lands on the blue tile.",
  [box("pedestal", 2.0, 0.9, 0.6, 1.0), box("tower", 2.0, 2.0, 0.2, 1.2, fixed=False, role="green"),
   tile("goal", 3.5, 1.6)], B_KNOCK,
  dict(parts=[dict(id="post", shape="box", x=2.2, y=3.6, w=0.1, h=0.1, fixed=True), dict(id="arm", shape="box", x=1.35, y=3.6, w=1.7, h=0.15)],
       joints=[dict(a="post", b="arm", x=2.2, y=3.6, motor="none")]))
T("C2", "C", "A tall green block stands on a gray pedestal. Knock it over to the left so it lands on the blue tile.",
  [box("pedestal", 3.0, 0.9, 0.6, 1.0), box("tower", 3.0, 2.0, 0.2, 1.2, fixed=False, role="green"),
   tile("goal", 1.5, 1.6)], B_KNOCK,
  dict(parts=[dict(id="post", shape="box", x=2.8, y=3.6, w=0.1, h=0.1, fixed=True), dict(id="arm", shape="box", x=3.65, y=3.6, w=1.7, h=0.15)],
       joints=[dict(a="post", b="arm", x=2.8, y=3.6, motor="none")]))
T("C3", "C", "A green ball rests on a high gray shelf at the left. Get it off the shelf and onto the blue tile on "
             "the floor at the right.",
  [box("shelf", 1.4, 3.0, 1.6, 0.1), ball("ball", 1.2, 3.25, 0.15, role="green"), tile("goal", 4.2, 1.2)],
  B_KNOCK,
  dict(parts=[dict(id="post", shape="box", x=1.6, y=4.6, w=0.1, h=0.1, fixed=True), dict(id="arm", shape="box", x=0.875, y=4.6, w=1.45, h=0.12),
              dict(id="ramp", shape="box", x=3.2, y=1.4, w=2.4, h=0.1, angle=-25, fixed=True)],
       joints=[dict(a="post", b="arm", x=1.6, y=4.6, motor="none")]))
T("C4", "C", "A tall green block stands on the floor. Topple it to the right so it touches the blue tile.",
  [box("tower", 3.0, 1.0, 0.25, 1.2, fixed=False, role="green"), tile("goal", 4.35, 0.9)], B_KNOCK,
  dict(parts=[dict(id="post", shape="box", x=3.0, y=3.1, w=0.1, h=0.1, fixed=True), dict(id="arm", shape="box", x=2.15, y=3.1, w=1.7, h=0.15)],
       joints=[dict(a="post", b="arm", x=3.0, y=3.1, motor="none")]))
T("C5", "C", "A green box rests on a high gray shelf at the left. Push it off the shelf and get it onto the blue "
             "tile on the floor at the right.",
  [box("shelf", 1.0, 3.0, 1.6, 0.1), box("crate", 1.0, 3.25, 0.4, 0.4, fixed=False, role="green"),
   tile("goal", 4.2, 1.2)], B_KNOCK,
  dict(parts=[dict(id="post", shape="box", x=0.25, y=4.4, w=0.1, h=0.1, fixed=True),
              dict(id="arm", shape="box", x=0.25, y=3.8, w=0.15, h=1.2)],
       joints=[dict(a="post", b="arm", x=0.25, y=4.4, motor="ccw", speed=1.0)]))

# ---------------- D: lift or launch with thrusters / motors, held out
T("D1", "D", "A green box (id 'crate') sits on the floor in the middle. Make it touch the blue tile on the ceiling.",
  [box("crate", 2.5, 0.6, 0.5, 0.4, fixed=False, role="green"), box("goal", 2.5, 4.9, 1.2, 0.1, role="blue")],
  B_LIFT,
  dict(thrusters=[dict(part="crate", x=2.5, y=0.4, push_angle=90, power=1.0)]))
T("D2", "D", "A green box (id 'crate') sits on the floor at the left. Get it onto the blue tile on top of the "
             "tall gray pillar at the right.",
  [box("crate", 0.8, 0.6, 0.4, 0.4, fixed=False, role="green"), box("pillar", 4.3, 1.4, 0.8, 2.0),
   tile("goal", 4.3, 0.8, y=2.45)], B_LIFT,
  dict(parts=[dict(id="ramp", shape="box", x=2.45, y=1.4, w=3.48, h=0.1, angle=39.17, fixed=True)],
       thrusters=[dict(part="crate", x=0.8, y=0.6, push_angle=38, power=0.6)]))
T("D3", "D", "A green ball sits on the floor at the left. Make it touch the blue tile fixed high on the right wall.",
  [ball("ball", 0.6, 0.6, 0.2, role="green"), box("goal", 4.92, 3.2, 0.12, 1.0, role="blue")], B_LIFT,
  dict(thrusters=[dict(part="ball", x=0.6, y=0.6, push_angle=60, power=0.2)]))
T("D4", "D", "A green box sits on the long left arm of a hinged gray seesaw. Fling it up so it touches the "
             "blue tile fixed high above it.",
  [box("pivot", 2.0, 0.6, 0.2, 0.4), box("stop", 0.9, 0.6, 0.2, 0.4), box("plank", 1.5, 0.85, 2.0, 0.1, fixed=False),
   box("crate", 0.75, 1.05, 0.3, 0.3, fixed=False, role="green"), box("goal", 1.4, 3.7, 1.4, 0.1, role="blue")],
  B_LIFT,
  dict(parts=[dict(id="weight", shape="ball", x=2.45, y=2.5, r=0.5)]),
  scene_joints=[dict(a="pivot", b="plank", x=2.0, y=0.85)])

TRAIN_FAMILIES = ("A", "B", "C")
HELDOUT_FAMILIES = ("D",)
BY_ID = {t["id"]: t for t in TASKS}
