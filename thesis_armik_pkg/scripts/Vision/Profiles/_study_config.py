"""
THE STUDY'S SHARED CONSTANTS (study_human.py, study_robot.py)
=============================================================

Plain values only -- NO code -- so that nothing in here can change how either
profile moves. What both profiles must agree on lives here: which cube is
whose, where the Exchange Area and the put-away slots are, the participant's
pick-up delay, and how steady a cube must be seen. (Each profile has its own
idle pose: IDLE_ROBOT in study_robot.py, IDLE_HUMAN in study_human.py.)

Everything that may differ between the profiles -- the grasp offset, the
gripper values, heights, speeds, ... -- lives in each profile script.

Units: cm and degrees, robot frame.
"""

# -- the exchange -------------------------------------------------------------------
ROBOT_CUBE_IDS = (0, 1, 2)       # the robot's cubes (ArUco ID = cube); picked in ascending order
HUMAN_CUBE_IDS = (3, 4, 5)       # the participant's cubes; handed over in any order
ROBOT_FIRST = True               # True: the robot exchanges first; False: the participant does

# Exchange Area: two opposite corners (x, y) of an axes-aligned rectangle on the
# table. The robot leaves its cubes in its centre and picks the participant's
# cubes from it.
EXCHANGE_AREA_CM = [(16.0, -6.0), (24.0, 6.0)]

# Where the robot puts the participant's cubes: table-level (x, y), one slot per
# participant cube, USED IN THIS ORDER -- the first participant cube handed over
# (whatever its ID) goes to the first slot.
HUMAN_PUTAWAY_CM = [(8.0, -12.0), (8.0, -20.0), (15.0, -16.0)]

PICKUP_DELAY_S = 2.0             # participant's cube steady in the area this long -> robot reaches

# -- perception ----------------------------------------------------------------------
BASE_LOCK_FRAMES = 15            # base pose = average of the last N sightings while idle
STABLE_FRAMES = 10               # a cube estimate must be steady this many frames ...
STABLE_TOL_CM = 0.5              # ... within this radius
