import pybullet as p
import pybullet_data
import time
import random
import numpy as np

# Init
p.connect(p.GUI)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setRealTimeSimulation(0)

# Load plane, table
planeId = p.loadURDF("plane.urdf")
tableId = p.loadURDF("table/table.urdf", basePosition=[0, 0, 0])

# Table bounds & height
aabb_min, aabb_max = p.getAABB(tableId)
table_top_z = aabb_max[2]

# Load robot base near table (closer than before)
robotStartPos = [aabb_max[0] + 1, 0, 0]
robotId = p.loadURDF("kuka_iiwa/model.urdf", robotStartPos, p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=True)

ee_link_index = 6

arm_joint_indices = [0, 1, 2, 3, 4, 5, 6]
gripper_link_index = 6  

num_cubes = 5
cube_ids = []

def spawn_cube():
    margin = 0.5
    x = random.uniform(aabb_min[0] - margin, aabb_max[0] + margin)
    y = random.uniform(aabb_min[1] - margin, aabb_max[1] + margin)
    z = table_top_z - random.uniform(0.05, 0.1)
    return p.loadURDF("cube_small.urdf", basePosition=[x, y, z])

for _ in range(num_cubes):
    cube_ids.append(spawn_cube())

grip_constraint = None


def is_cube_on_table(cube_id):
    pos, _ = p.getBasePositionAndOrientation(cube_id)
    return (aabb_min[0] <= pos[0] <= aabb_max[0]) and \
           (aabb_min[1] <= pos[1] <= aabb_max[1]) and \
           (pos[2] >= (table_top_z - 0.01))

def interpolate_joint_motion(target_joint_positions, steps=120):
    current_positions = [p.getJointState(robotId, i)[0] for i in range(p.getNumJoints(robotId))]
    for step in range(steps):
        t = step / steps
        interp_positions = [(1 - t) * c + t * tgt for c, tgt in zip(current_positions, target_joint_positions)]
        for i in range(p.getNumJoints(robotId)):
            p.setJointMotorControl2(robotId, i, p.POSITION_CONTROL, interp_positions[i], force=500)
        p.stepSimulation()
        time.sleep(1./240.)

def move_arm_to(target_pos, target_orn, steps=100):
    # Get current end-effector pos
    state = p.getLinkState(robotId, gripper_link_index)
    start_pos = state[4]
    start_orn = state[5]

    for i in range(steps):
        alpha = (i+1)/steps
        interp_pos = [
            start_pos[0] + (target_pos[0] - start_pos[0]) * alpha,
            start_pos[1] + (target_pos[1] - start_pos[1]) * alpha,
            start_pos[2] + (target_pos[2] - start_pos[2]) * alpha,
        ]
        interp_orn = p.getQuaternionSlerp(start_orn, target_orn, alpha)
        joint_positions = p.calculateInverseKinematics(robotId, gripper_link_index, interp_pos, interp_orn)
        for j in arm_joint_indices:
            p.setJointMotorControl2(robotId, j, p.POSITION_CONTROL, joint_positions[j], force=500)
        p.stepSimulation()
        time.sleep(1./240.)

        # Collision check
        #contacts = check_collision()
        #if contacts:
         #   print("Collision detected during arm move, stopping!")
          #  break

        
safe_margin_xy = 0.2
safe_z_min = table_top_z + 0.1 

def check_collision():
    contacts = p.getContactPoints(bodyA=robotId)
    for contact in contacts:
        bodyA = contact[1]
        bodyB = contact[2]
        linkA = contact[3]
        linkB = contact[4]

        # Ignore contact with ground plane
        if bodyA == planeId or bodyB == planeId:
            continue
        
        # Ignore contact with table
        if bodyA == tableId or bodyB == tableId:
            continue
        
        # Ignore contact with currently gripped cube
        if grip_constraint is not None:
            # Get cube id from constraint
            # Note: grip_constraint is a constraint id
            # p.getConstraintInfo(grip_constraint) returns info including bodies involved
            constraint_info = p.getConstraintInfo(grip_constraint)
            # constraint_info: (id, parentBodyUniqueId, parentLinkIndex, childBodyUniqueId, childLinkIndex, ...)
            gripped_body = constraint_info[3]
            if bodyA == gripped_body or bodyB == gripped_body:
                continue
        
        # Ignore self-collisions between robot links
        if bodyA == robotId and bodyB == robotId:
            continue
        
        # Otherwise, unexpected collision detected
        return True
    
    return False


def clamp_base_position(pos):
    x, y, z = pos
    # Clamp x,y outside the table AABB + margin
    if aabb_min[0] - safe_margin_xy < x < aabb_max[0] + safe_margin_xy:
        if x < (aabb_min[0] + aabb_max[0]) / 2:
            x = aabb_min[0] - safe_margin_xy
        else:
            x = aabb_max[0] + safe_margin_xy
    if aabb_min[1] - safe_margin_xy < y < aabb_max[1] + safe_margin_xy:
        if y < (aabb_min[1] + aabb_max[1]) / 2:
            y = aabb_min[1] - safe_margin_xy
        else:
            y = aabb_max[1] + safe_margin_xy
    # Clamp z above safe minimum
    z = max(z, safe_z_min)
    return [x, y, z]

def move_base_smooth(start_pos, end_pos, steps=100):
    for i in range(steps):
        interp_pos = [
            start_pos[0] + (end_pos[0] - start_pos[0]) * (i+1) / steps,
            start_pos[1] + (end_pos[1] - start_pos[1]) * (i+1) / steps,
            start_pos[2]  # assume flat ground
        ]
        p.resetBasePositionAndOrientation(robotId, interp_pos, p.getQuaternionFromEuler([0,0,0]))
        p.stepSimulation()
        time.sleep(1./240.)
        # Check collision after moving base
        contacts = check_collision()
        if contacts:
            print("Collision detected during base move, stopping!")
            break


def grip_cube(cube_id):
    global grip_constraint
    grip_constraint = p.createConstraint(robotId, gripper_link_index, cube_id, -1, p.JOINT_FIXED,
                                         [0, 0, 0], [0, 0, 0], [0, 0, 0])
    p.changeDynamics(cube_id, -1, mass=10)

def get_next_place_pos(idx):
    # Spread cubes a bit around the table center
    spread = 0.1
    base_x = (aabb_min[0] + aabb_max[0]) / 2
    base_y = (aabb_min[1] + aabb_max[1]) / 2
    offset_x = (idx % 3 - 1) * spread
    offset_y = (idx // 3 - 1) * spread
    return [base_x + offset_x, base_y + offset_y, table_top_z + 0.05]  # 5cm above table top


def release_cube(cube_id):
    global grip_constraint
    if grip_constraint:
        p.removeConstraint(grip_constraint)
        grip_constraint = None
        p.changeDynamics(cube_id, -1, mass=1)

def find_nearest_off_table_cube():
    min_dist = float('inf')
    closest_index = None
    robot_pos, _ = p.getBasePositionAndOrientation(robotId)
    for i, cid in enumerate(cube_ids):
        if is_cube_on_table(cid):
            continue
        cube_pos, _ = p.getBasePositionAndOrientation(cid)
        dist = np.linalg.norm(np.array(cube_pos) - np.array(robot_pos))
        if dist < min_dist:
            min_dist = dist
            closest_index = i
    return closest_index

# Place position at table center
place_pos = [(aabb_min[0] + aabb_max[0]) / 2, (aabb_min[1] + aabb_max[1]) / 2, table_top_z + 0.1]
place_orn = p.getQuaternionFromEuler([0, np.pi, 0])

# --- Main Loop ---
completed = False
while p.isConnected():
    p.stepSimulation()
    time.sleep(1./240.)

    if completed:
        continue
        
    if all(is_cube_on_table(cid) for cid in cube_ids):
        print("✅ All cubes are on the table.")
        completed = True
        continue

    target_index = find_nearest_off_table_cube()
    if target_index is None:
        continue

    cube_id = cube_ids[target_index]
    cube_pos, cube_orn = p.getBasePositionAndOrientation(cube_id)

    # Step 1: Move base close to cube (offset a bit on X axis for safety)
    robot_pos, _ = p.getBasePositionAndOrientation(robotId)
    base_target_pos = [cube_pos[0] - 0.4, cube_pos[1], robot_pos[2]]
    move_base_smooth(robot_pos, base_target_pos)

    # Step 2: Hover above cube
    hover_pos = [cube_pos[0]-1, cube_pos[1]-0.3, cube_pos[2] + 0.55]
    move_arm_to(hover_pos, cube_orn)

    # Step 3: Lower slowly to grasp
    grasp_pos = [cube_pos[0], cube_pos[1], cube_pos[2] + 0.02]
    move_arm_to(grasp_pos, cube_orn)

    # Step 4: Grip cube (fixed constraint + zero mass)
    grip_cube(cube_id)
    print(f"Gripped cube {target_index}")

    # Step 5: Lift up after gripping
    #move_arm_to(hover_pos, cube_orn)

    # Step 6: Move base to table center to place
    base_current_pos, _ = p.getBasePositionAndOrientation(robotId)
    base_place_pos = [place_pos[0] - 0.8, place_pos[1], base_current_pos[2]]
    move_base_smooth(base_current_pos, base_place_pos)

    # Step 7: Hover above place pos
    place_hover_pos = [place_pos[0], place_pos[1], place_pos[2] + 0.5]
    move_arm_to(place_hover_pos, place_orn)

    # Step 8: Lower slowly to place
    move_arm_to(place_pos, place_orn)
    time.sleep(0.5)

    # Step 9: Release cube
    release_cube(cube_id)
    print(f"Released cube {target_index}")

    # Step 10: Lift arm up after placing
    move_arm_to(place_hover_pos, place_orn)
    
p.disconnect()
print("Simulation terminated cleanly.")
