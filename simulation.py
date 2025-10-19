import pygame
import math
import random
import numpy as np
import config 
from vehicle import Vehicle 
from dqn_agent import DQNAgent, EPS_START, EPS_END, EPS_DECAY

# --------------------------
# Simulation class (DQN-integrated)
# --------------------------
class TrafficSim:
    def __init__(self, screen):
        self.screen = screen
        self.vehicles = []
        self.time_scale = config.TIME_SCALE
        self.sim_time = 7*3600 + 30*60  # start at 07:30 AM (seconds of day)
        self.last_spawn = 0.0
        self.spawn_accumulators = [0.0 for _ in config.SPAWN_POINTS]
        self.debug = True
        self.paused = False
        self.single_step = False
        self.training_enabled = True


        # DQN agents per intersection
        self.agents = {i: DQNAgent() for i in range(len(config.INTERSECTIONS))}
        # phase owner and timing (same as before)
        self.phase_owner = {i: {'passing': 1, 'coming': 0} for i in range(len(config.INTERSECTIONS))}
        self.phase_start = {i: 0.0 for i in range(len(config.INTERSECTIONS))}
        self.phase_stats = {i: {'passed': [], 'served': 0, 'last_state': None, 'last_action': None} for i in range(len(config.INTERSECTIONS))}

        # epsilon (shared, decayed globally)
        self.epsilon = EPS_START
        self.epsilon_end = EPS_END
        self.epsilon_decay = EPS_DECAY

        # Metrics
        self.total_served = 0
        self.completed_travel_times = []
        self.avg_waits = []

        # For spawn schedule
        self.spawn_profile = self._build_spawn_profile()

        # Step counter for training schedule
        self.global_step = 0
           

    def step(self, real_dt):
        sim_dt = real_dt * self.time_scale
        if self.paused and not self.single_step:
            return
        
        if self.single_step:
            sim_dt = 1.0
            self.single_step = False

        self.sim_time += sim_dt
        self.spawn_vehicles(sim_dt)

        for intr_idx, intr in enumerate(config.INTERSECTIONS):
            self._intersection_step(intr_idx, sim_dt)

        for v in self.vehicles:
            if not v.finished:
                v.step(sim_dt, self)

        for v in list(self.vehicles):
            if v.finished:
                if v.exit_time is None: v.exit_time = self.sim_time
                if v.spawn_time is not None and v.exit_time is not None:
                    travel_time = v.exit_time - v.spawn_time
                    self.completed_travel_times.append(travel_time)
                    self.avg_waits.append(v.waiting_time)
                    self.total_served += 1
                self.vehicles.remove(v)

        if int(self.sim_time) % 60 == 0 and int(self.sim_time - sim_dt) % 60 != 0:
            self._log_metrics()

    def draw(self):
        self.screen.fill(config.COLOR_BG)
        for r in config.ROADS:
            x1,y1,x2,y2,l = r
            road_w = 28 + (l-1)*8
            if x1 == x2:
                #Vertical rpad
                left = int(x1 - road_w//2)
                top = min(y1,y2)
                width = road_w
                height = abs(y2 - y1) if abs(y2 - y1) > 0 else config.SCREEN_H
                rect = pygame.Rect(left, top, width, height)
            elif y1 == y2:
                #Horizontal road
                left = min(x1, x2)
                top = int(y1 - road_w//2)
                width = abs(x2 - x1) if abs(x2 - x1) > 0 else config.SCREEN_W
                height = road_w
                rect = pygame.Rect(left, top, width, height)
            else:
                #Fallback for non-axis-aligned road: bounding rect with a thickness
                left = min(x1, x2)
                top = min(y1, y2) - road_w//2
                width = abs(x2 - x1) or road_w
                height = abs(y2 - y1) or road_w
                rect = pygame.Rect(left, top, width, height)
            pygame.draw.rect(self.screen, config.COLOR_ROAD, rect)
            pts = pygame.Rect(min(x1,x2), min(y1,y2) - road_w//2, abs(x2-x1) or road_w, abs(y2-y1) or road_w)
            pygame.draw.rect(self.screen, config.COLOR_ROAD, pts)
            

        for i, intr in enumerate(config.INTERSECTIONS):
            cx, cy = intr['pos']
            owner = self.phase_owner[i]
            #passing lens (left)
            color = config.COLOR_GREEN if owner['passing'] else config.COLOR_RED
            pygame.draw.circle(self.screen, color, (cx-10, cy), 6)
            #coming lens (right)
            color = config.COLOR_GREEN if owner['coming'] else config.COLOR_RED
            pygame.draw.circle(self.screen, color, (cx+10, cy), 6)
            font = pygame.font.SysFont(None, 18)
            txt = font.render(str(owner), True, config.COLOR_TEXT)
            self.screen.blit(txt, (cx-6, cy-26))

        for v in sorted(self.vehicles, key=lambda vv: vv.pos[1]):
            x,y = int(v.pos[0]), int(v.pos[1])
            w, h = int(v.width), int(v.length)
            rect = pygame.Rect(0,0,w,h)
            rect.center = (x,y)
            pygame.draw.rect(self.screen, v.color, rect)
            if self.debug:
                if v.current_target:
                    tx, ty = v.current_target
                    pygame.draw.line(self.screen, config.COLOR_DEBUG, (x,y), (int(tx), int(ty)), 1)

        font = pygame.font.SysFont(None, 20)
        lines = [
            f"Sim time: {self._fmt_time(self.sim_time)}",
            f"Vehicles active: {len(self.vehicles)}  Served: {self.total_served}",
            f"Time scale: {self.time_scale:.1f}x   Pause: {self.paused}   Training: {self.training_enabled}",
            f"Epsilon: {self.epsilon:.3f}"
        ]
        for i, line in enumerate(lines):
            surf = font.render(line, True, config.COLOR_TEXT)
            self.screen.blit(surf, (8, 8 + i*20))

        if self.debug:
            font = pygame.font.SysFont(None, 16)
            for i, intr in enumerate(config.INTERSECTIONS):
                cx, cy = intr['pos']
                # display raw counts discretized for quick glance
                cx0, cx1 = 0, 0
                for v in self.vehicles:
                    d = math.hypot(v.pos[0]-cx, v.pos[1]-cy)
                    if d < 160:
                        if v.group == 0: cx0 += 1
                        else: cx1 += 1
                txt = font.render(f"Q:{config.discretize_queue(cx0)}/{config.discretize_queue(cx1)}", True, config.COLOR_TEXT)
                self.screen.blit(txt, (cx+12, cy-12))

    def _observe_intersection(self, idx):
        cx, cy = config.INTERSECTIONS[idx]['pos']
        counts = [0, 0]
        for v in self.vehicles:
            if v.finished: continue
            d = math.hypot(v.pos[0]-cx, v.pos[1]-cy)
            if d < 160:
                counts[v.group] += 1
        # normalize counts reasonably for NN: clip at 20
        c0 = config.clamp(counts[0], 0, 20)/20.0
        c1 = config.clamp(counts[1], 0, 20)/20.0
        # FIX: Check the actual phase state, not a comparison to 0.
        # This now correctly reports which group has the green light.
        owner_flag = float(self.phase_owner[idx]['passing'] == 1)

        minute = int((self.sim_time % (24*3600)) / 60)
        minute_norm = minute / (24*60)
        return np.array([c0, c1, owner_flag, minute_norm], dtype=np.float32)
    

    def _intersection_step(self, idx, sim_dt):
        intr = config.INTERSECTIONS[idx]
        t_since = self.sim_time - self.phase_start[idx]
        agent = self.agents[idx]

        if t_since >= config.PHASE_DURATION:
            # 1. Observe current state and select a new action
            state = self._observe_intersection(idx)
            action = agent.select_action(state, self.epsilon)

            # 2. Compute reward for the *previous* phase
            reward = self._compute_phase_reward(idx)
            prev_state = self.phase_stats[idx].get('last_state')
            prev_action = self.phase_stats[idx].get('last_action')

            # 3. Apply the new action to the environment
            # FIX: Removed the incorrect `self.phase_owner[idx] = action` line.
            # The block below correctly translates the integer action to a phase dict.
            if action == 0:
                self.phase_owner[idx] = {'passing': 1, 'coming': 0}
            elif action == 1:
                self.phase_owner[idx] = {'passing': 0, 'coming': 1}
            elif action == 2:
                self.phase_owner[idx] = {'passing': 0, 'coming': 0}
            elif action == 3:
                self.phase_owner[idx] = {'passing': 1, 'coming': 1}
        
            self.phase_start[idx] = self.sim_time
            self.phase_stats[idx] = {'passed': [], 'served': 0, 'last_state': state, 'last_action': action}

            # 4. Store the completed transition and train
            if prev_state is not None and prev_action is not None and self.training_enabled:
                next_state = state
                done = False
                agent.store_transition(prev_state, prev_action, reward, next_state, done)
                agent.train_step()
                self.global_step += 1
                self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay)
        else:
            # During a phase, count vehicles that pass the intersection center.
            owner = self.phase_owner[idx]
            cx, cy = intr['pos']
            # FIX: The logic is now correctly placed inside the loop.
            for v in self.vehicles:
                if v.group == 0:
                    allowed = owner['coming'] == 1
                else:
                    allowed = owner['passing'] == 1

                if allowed and v.spawn_time is not None and not getattr(v, f'counted_in_phase_{idx}', False):
                    if math.hypot(v.pos[0] - cx, v.pos[1] - cy) < 24.0:
                        setattr(v, f'counted_in_phase_{idx}', True)
                        self.phase_stats[idx]['passed'].append(v)
                        self.phase_stats[idx]['served'] += 1


    def should_stop_for_light(self, vehicle):
        # Find the closest intersection ahead (within 40px)
        for idx, intr in enumerate(config.INTERSECTIONS):
            cx, cy = intr['pos']
            dx = cx - vehicle.pos[0]
            dy = cy - vehicle.pos[1]
            dist = math.hypot(dx, dy)
            # Only consider if vehicle is approaching intersection
            if dist < 40:
                owner = self.phase_owner[idx]
                # Group 0: 'coming', Group 1: 'passing'
                if vehicle.group == 0 and owner['coming'] == 0:
                    return True
                if vehicle.group == 1 and owner['passing'] == 0:
                    return True
        return False
    
    def _build_spawn_profile(self):
        profile = {}
        for m in range(24*60):
            profile[m] = 1.0
        for minute, mul in config.RUSH_PROFILE.items():
            for d in range(-12, 13):
                mm = minute + d
                if 0 <= mm < 24*60:
                    profile[mm] = max(profile[mm], mul * (1 - (abs(d)/13)*0.6))
        return profile
    
    def spawn_rate_for_minute(self, minute_of_day):
        return config.BASE_SPAWN_RATE * self.spawn_profile.get(minute_of_day, 1.0)

    def spawn_vehicles(self, dt):
        minute = int((self.sim_time % (24*3600)) / 60)
        rate = self.spawn_rate_for_minute(minute)

        for i, sp in enumerate(config.SPAWN_POINTS):
            p = rate * dt
            lam = p
            n = np.random.poisson(lam) if lam > 0 else 0
            for _ in range(n):
                if len(self.vehicles) >= config.MAX_VEHICLES: break
                is_moto = random.random() < config.MOTO_SHARE
                route = config.ROUTES[i].copy()
                v = Vehicle(sp['pos'], route, sp['group'], is_moto=is_moto)
                v.lane = sp.get('lane', 0)   # assign lane number
                self.vehicles.append(v)

    def find_lead_vehicle(self, vehicle):
        best = None
        min_dist = 1e9
        if vehicle.current_target is None:
            return None
        tx, ty = vehicle.current_target
        dx = tx - vehicle.pos[0]; dy = ty - vehicle.pos[1]
        heading = math.atan2(dy, dx)
        for other in self.vehicles:
            if other is vehicle or other.finished:
                continue
            if getattr(other, 'lane', 0) != getattr(vehicle, 'lane', 0):
                continue  # must be same lane
            odx = other.pos[0] - vehicle.pos[0]
            ody = other.pos[1] - vehicle.pos[1]
            dist = math.hypot(odx, ody)
            if dist > 140: continue
            if dist < 1e-6: continue
            angle = abs((math.atan2(ody, odx) - heading + math.pi) % (2*math.pi) - math.pi)
            if angle < math.pi/6:
                if (dist < min_dist and other.spawn_time is not None and vehicle.spawn_time is not None and other.spawn_time <= vehicle.spawn_time + 60):
                    min_dist = dist
                    best = other
        return best
    
    def _log_metrics(self):
        avg_travel = np.mean(self.completed_travel_times[-200:]) if self.completed_travel_times else 0.0
        avg_wait = np.mean(self.avg_waits[-200:]) if self.avg_waits else 0.0
        living = len(self.vehicles)
        print(f"[{self._fmt_time(self.sim_time)}] served={self.total_served} active={living} avg_travel_last200={avg_travel:.1f}s avg_wait_last200={avg_wait:.1f}s eps={self.epsilon:.3f}")

    def _fmt_time(self, t):
        s = int(t % (24*3600))
        hh = s//3600; mm = (s%3600)//60; ss = s%60
        return f"{hh:02d}:{mm:02d}:{ss:02d}"

    def _compute_phase_reward(self, idx):
        passed = self.phase_stats[idx].get('passed', [])
        if not passed:
            return -1.0
        vals = [p.waiting_time for p in passed]
        avg_wait = np.mean(vals) if vals else 0.0
        reward = -avg_wait
        return reward
       