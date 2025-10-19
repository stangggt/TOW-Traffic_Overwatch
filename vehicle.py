import math
import random
from collections import deque
import config


# --------------------------
# Vehicle class (unchanged)
# --------------------------
class Vehicle:
    _id_counter = 0
    def __init__(self, pos, route, group, is_moto=False):
        self.id = Vehicle._id_counter; Vehicle._id_counter += 1
        self.pos = list(pos)
        self.route = deque(route)
        self.lane = 0  # default, will be overwritten by spawner
        self.group = group
        self.is_moto = is_moto
        self.length = config.MOTO_LENGTH if is_moto else config.VEHICLE_LENGTH
        self.width = config.MOTO_WIDTH if is_moto else config.VEHICLE_WIDTH
        base = config.MEAN_SPEED_PPS * (1.1 if is_moto else 1.0) * random.uniform(0.85, 1.1)
        self.speed = base
        self.max_speed = base
        self.waiting_time = 0.0
        self.spawn_time = None
        self.exit_time = None
        self.stopped = False
        self.color = config.COLOR_MOTO if is_moto else config.COLOR_CAR
        self.current_target = None
        self.finished = False

    def update_target(self):
        if not self.route:
            self.current_target = None
            return
        self.current_target = self.route[0]

    def step(self, dt, sim):
        if self.spawn_time is None:
            self.spawn_time = sim.sim_time

        if self.current_target is None:
            self.update_target()
            if self.current_target is None:
                self.finished = True
                self.exit_time = sim.sim_time
                return

        tx, ty = self.current_target
        dx = tx - self.pos[0]
        dy = ty - self.pos[1]
        dist = math.hypot(dx, dy)

        # --- Traffic light obey logic ---
        if sim.should_stop_for_light(self):
            self.speed = 0
            self.waiting_time += dt
            return

        # --- Check if target is reached ---
        if dist < max(4.0, self.length * 0.5):
            if self.route:
                self.route.popleft()
                self.update_target()
            return

        # --- Car following logic ---
        lead = sim.find_lead_vehicle(self)
        safe_gap = 8 if self.is_moto else 18
        desired_speed = self.max_speed

        if lead:
            lx, ly = lead.pos
            dlead = math.hypot(lx - self.pos[0], ly - self.pos[1]) - lead.length
            gap_req = safe_gap * 0.5 if self.is_moto else safe_gap
            if dlead < gap_req:
                desired_speed = min(desired_speed, lead.speed * 0.7)

        # --- Update speed and position ---
        accel = (desired_speed - self.speed) * 1.5
        self.speed += accel * dt
        self.speed = config.clamp(self.speed, 0, desired_speed)

        if dist > 0:
            vx = (dx / dist) * self.speed
            vy = (dy / dist) * self.speed
            self.pos[0] += vx * dt
            self.pos[1] += vy * dt

        if self.speed < 0.5:
            self.waiting_time += dt

        # --- Despawn if off-screen ---
        if (self.pos[0] < -config.SPAWN_EDGE_BUFFER*2 or self.pos[0] > config.SCREEN_W + config.SPAWN_EDGE_BUFFER*2
            or self.pos[1] < -config.SPAWN_EDGE_BUFFER*2 or self.pos[1] > config.SCREEN_H + config.SPAWN_EDGE_BUFFER*2):
            self.finished = True
            self.exit_time = sim.sim_time
 