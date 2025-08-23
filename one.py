import pybullet as p
import pybullet_data
import time
import math

# Connect to PyBullet GUI
physicsClient = p.connect(p.GUI)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load environment
plane_id = p.loadURDF("plane.urdf")
table_id = p.loadURDF("table/table.urdf", basePosition=[1.7, 0, 0])

# Load cube to pick (start under or near table)
cube_start_pos = [1.6, 0.3, 0.05]  # slightly near table leg, low height
cube_id = p.loadURDF("cube_small.urdf", basePosition=cube_start_pos)

# Load KUKA IIWA robot arm (fixed base)
robot_start_pos = [0.5, -0.5, 0]  # Start offset from table and cube
robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=robot_start_pos)

# Let things settle
for _ in range(240):
    p.stepSimulation()
    time.sleep(1./240.)

# Arm joint indices (KUKA 7 joints)
arm_joint_indices = [0, 1, 2, 3, 4, 5, 6]
gripper_link_index = 6  # end effector

# Table boundaries + safe margin (to avoid robot base collision)
table_x_min, table_x_max = 1.4, 2.0
table_y_min, table_y_max = -0.4, 0.4
safe_margin = 0.5

def is_position_safe(pos):
    x, y, _ = pos
    # If position inside expanded box around table, not safe
    if (table_x_min - safe_margin) < x < (table_x_max + safe_margin) and \
       (table_y_min - safe_margin) < y < (table_y_max + safe_margin):
        return False
    return True

def move_base_to_safe(new_pos, new_yaw=0):
    if is_position_safe(new_pos):
        quat = p.getQuaternionFromEuler([0, 0, new_yaw])
        p.resetBasePositionAndOrientation(robot_id, new_pos, quat)

def move_arm_to(target_xyz, max_iter=1000):
    table_height = 0.75
    min_z = table_height - 0.05
    target_xyz = list(target_xyz)
    if target_xyz[2] < min_z:
       target_xyz[2] = min_z

    for _ in range(max_iter):
        joint_angles = p.calculateInverseKinematics(robot_id, gripper_link_index, target_xyz)
        for i, joint_index in enumerate(arm_joint_indices):
            p.setJointMotorControl2(robot_id, joint_index, p.POSITION_CONTROL,
                                   targetPosition=joint_angles[i], force=500)
        p.stepSimulation()
        time.sleep(1./240.)

def grasp_cube():
    cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
    hover_pos = [cube_pos[0], cube_pos[1], cube_pos[2] + 0.15]  # hover above cube
    move_arm_to(hover_pos)

    # Lower slowly to grasp
    grasp_pos = [cube_pos[0], cube_pos[1], cube_pos[2] + 0.02]
    move_arm_to(grasp_pos)

    # Create fixed constraint to simulate grasp
    cid = p.createConstraint(robot_id, gripper_link_index, cube_id, -1,
                             p.JOINT_FIXED, [0,0,0], [0,0,0], [0,0,0])
    return cid

def release_cube(constraint_id):
    p.removeConstraint(constraint_id)

def place_cube_on_table_corner():
    # Place on front-left corner of table top (safe)
    place_pos = [1.5, -0.3, 0.85]  # adjust height to table top
    move_arm_to([place_pos[0], place_pos[1], place_pos[2] + 0.15])  # hover above

    # Lower slowly to place
    move_arm_to(place_pos)
    time.sleep(0.5)

def smooth_move_base(start_pos, end_pos, steps=500):
    for i in range(steps):
        interp_x = start_pos[0] + (end_pos[0] - start_pos[0]) * (i + 1) / steps
        interp_y = start_pos[1] + (end_pos[1] - start_pos[1]) * (i + 1) / steps
        new_pos = [interp_x, interp_y, start_pos[2]]
        move_base_to_safe(new_pos)
        p.stepSimulation()
        time.sleep(1./240.)

def pick_and_place():
    base_pos, _ = p.getBasePositionAndOrientation(robot_id)
    cube_pos, _ = p.getBasePositionAndOrientation(cube_id)

    # Step 1: Move base near cube but outside table collision area
    safe_approach_pos = [cube_pos[0] - 0.4, cube_pos[1], base_pos[2]]  # offset in x direction
    smooth_move_base(base_pos, safe_approach_pos)

    # Step 2: Grasp cube
    constraint_id = grasp_cube()

    # Step 3: Move base near table corner (safe position)
    table_place_base_pos = [1.2, -0.5, base_pos[2]]  # outside table safe area
    smooth_move_base(safe_approach_pos, table_place_base_pos)

    # Step 4: Place cube on table corner
    place_cube_on_table_corner()
    release_cube(constraint_id)

    # Step 5: Move arm to rest pose
    rest_pos = [0.5, 0, 0.7]
    move_arm_to(rest_pos)

# Run pick and place once


# Keep window open until manual close
while p.isConnected():
    pick_and_place()
    p.stepSimulation()
    print("Placement completed.")
    time.sleep(1./240.)

p.disconnect()
print("Simulation terminated cleanly.")
